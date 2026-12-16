"""Shared pieces: prompt template, answer parser, data loading, LoRA config, batched greedy eval.

The prompt template and the parser below are FIXED and are used identically for
training, validation and test inference.
"""
import os
import re
import math
import json
import random

import pandas as pd
import torch

MODEL_NAME = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
DATA_DIR = os.environ.get("DATA_DIR", "data")
MAX_NEW_TOKENS = 128
PARAM_LIMIT = 1_000_000
DEV = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------- prompt
SYSTEM_PROMPT = "You are a careful assistant who solves integer arithmetic problems."
# Prompt history (reported): v1 = instructions only (base val 21%: verbose LaTeX, truncated);
# v2 = + one worked example (base val 62.7%); v3 (final) = + a second worked example that
# splits a two-digit multiplication into tens and ones (both examples are from the handout).
PROMPT_VERSION = os.environ.get("PROMPT_VERSION", "v4")
_V2 = (
    "Solve the arithmetic problem. Use the order of operations (parentheses first, then "
    "multiplication, then addition and subtraction). Be brief: write each step as one short "
    "equation on its own line, with no explanations and no LaTeX. The last line must be "
    "'FINAL: <integer>'.\n\n"
    "Example:\nProblem: (43 - 17) * 6\n43 - 17 = 26\n26 * 6 = 156\nFINAL: 156\n\n"
    "Problem: {question}"
)
_V3 = (
    "Solve the arithmetic problem. Use the order of operations (parentheses first, then "
    "multiplication, then addition and subtraction). Be brief: write each step as one short "
    "equation on its own line, with no explanations and no LaTeX. To multiply by a two-digit "
    "number, split it into tens and ones. The last line must be 'FINAL: <integer>'.\n\n"
    "Example 1:\nProblem: (43 - 17) * 6\n43 - 17 = 26\n26 * 6 = 156\nFINAL: 156\n\n"
    "Example 2:\nProblem: 23 * 14 - 37\n23 * 10 = 230\n23 * 4 = 92\n230 + 92 = 322\n"
    "322 - 37 = 285\nFINAL: 285\n\n"
    "Problem: {question}"
)
_V4 = (
    "Solve the arithmetic problem. Use the order of operations (parentheses first, then "
    "multiplication, then addition and subtraction). Be brief: write each step as one short "
    "equation on its own line, with no explanations and no LaTeX. Never multiply two two-digit "
    "numbers in one step: split the second number into tens and ones, multiply by each part, "
    "then add. The last line must be 'FINAL: <integer>'.\n\n"
    "Example 1:\nProblem: (43 - 17) * 6\n43 - 17 = 26\n26 * 6 = 156\nFINAL: 156\n\n"
    "Example 2:\nProblem: 23 * 14 - 37\n23 * 14 = 23 * 10 + 23 * 4\n23 * 10 = 230\n23 * 4 = 92\n"
    "230 + 92 = 322\n322 - 37 = 285\nFINAL: 285\n\n"
    "Problem: {question}"
)
USER_TEMPLATE = {"v2": _V2, "v3": _V3, "v4": _V4}[PROMPT_VERSION]


def build_prompt(tokenizer, question: str) -> str:
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(question=str(question).strip())},
    ]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


# ---------------------------------------------------------------- parser
FINAL_RE = re.compile(r"FINAL:\s*\**\s*(-?\d[\d,]*)")
INT_RE = re.compile(r"-?\d+")


def parse_answer(text: str):
    """Fixed parser: integer after the last 'FINAL:'. Returns None if absent."""
    m = FINAL_RE.findall(text)
    if not m:
        return None
    try:
        return int(m[-1].replace(",", ""))
    except ValueError:
        return None


def is_well_formatted(text: str) -> bool:
    """Response ends with a separate line 'FINAL: <int>'."""
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    return bool(lines) and re.fullmatch(r"FINAL:\s*-?\d+", lines[-1]) is not None


# ---------------------------------------------------------------- data
def _qcol(df):
    for c in ["question", "problem", "prompt", "expression", "text", "input"]:
        if c in df.columns:
            return c
    raise KeyError(f"no question column in {list(df.columns)}")


def load_split(name: str) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(DATA_DIR, f"{name}.csv"))
    df = df.rename(columns={_qcol(df): "question"})
    if "answer" in df.columns:
        df["answer"] = df["answer"].astype(int)
    if "difficulty" not in df.columns:
        for c in ["level", "split_difficulty", "tier"]:
            if c in df.columns:
                df = df.rename(columns={c: "difficulty"})
    return df


# ---------------------------------------------------------------- model / lora
def lora_config():
    from peft import LoraConfig
    if os.environ.get("LORA_PRESET") == "mlp":
        # rank 2 on q,v + rank 2 on gate,up,down (MLP-heavy), all 24 layers -> 964,608 params
        return LoraConfig(r=2, lora_alpha=8, lora_dropout=0.0,
                          target_modules=["q_proj", "v_proj", "gate_proj", "up_proj", "down_proj"],
                          bias="none", task_type="CAUSAL_LM")
    # rank 4 on all attention projections + rank 3 on the MLP down projection,
    # all 24 layers -> 955,392 trainable params (< 1M).
    return LoraConfig(
        r=int(os.environ.get("LORA_R", 4)),
        lora_alpha=int(os.environ.get("LORA_ALPHA", 16)),
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "down_proj"],
        rank_pattern={"down_proj": int(os.environ.get("LORA_R_DOWN", 3))},
        alpha_pattern={"down_proj": int(os.environ.get("LORA_ALPHA_DOWN", 12))},
        bias="none",
        task_type="CAUSAL_LM",
    )


def count_trainable(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_base(dtype=torch.bfloat16):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=dtype).to(DEV)
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


def load_with_adapter(adapter_dir=None, trainable=False):
    from peft import PeftModel, get_peft_model
    tok, base = load_base()
    if adapter_dir:
        model = PeftModel.from_pretrained(base, adapter_dir, is_trainable=trainable)
    else:
        model = get_peft_model(base, lora_config()) if trainable else base
    n = count_trainable(model)
    if trainable:
        assert n <= PARAM_LIMIT, f"{n} trainable params exceeds limit"
    return tok, model


# ---------------------------------------------------------------- generation
@torch.no_grad()
def generate(model, tok, questions, batch_size=64, greedy=True, temperature=1.0,
             num_return_sequences=1, max_new_tokens=MAX_NEW_TOKENS):
    """Returns list (len = len(questions)*num_return_sequences) of completion strings."""
    model.eval()
    outs = []
    for i in range(0, len(questions), batch_size):
        qs = questions[i:i + batch_size]
        prompts = [build_prompt(tok, q) for q in qs]
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        kw = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id,
                  num_return_sequences=num_return_sequences)
        if greedy:
            kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        else:
            kw.update(do_sample=True, temperature=temperature, top_p=1.0, top_k=0)
        gen = model.generate(**enc, **kw)
        gen = gen[:, enc["input_ids"].shape[1]:]
        outs.extend(tok.batch_decode(gen, skip_special_tokens=True))
    return outs


def evaluate(model, tok, df, batch_size=100, return_outputs=False):
    outs = generate(model, tok, df["question"].tolist(), batch_size=batch_size)
    preds = [parse_answer(o) for o in outs]
    correct = [p is not None and p == a for p, a in zip(preds, df["answer"].tolist())]
    res = {"overall": float(sum(correct) / len(correct)),
           "format_rate": float(sum(p is not None for p in preds) / len(preds))}
    if "difficulty" in df.columns:
        for d, sub in pd.Series(correct).groupby(df["difficulty"].values):
            res[str(d)] = float(sub.mean())
    if return_outputs:
        return res, outs, preds, correct
    return res


def set_seed(s):
    random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
