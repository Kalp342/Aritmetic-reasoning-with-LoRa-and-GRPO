"""Minimal on-policy GRPO for LoRA adapters on Qwen2.5-0.5B-Instruct.

For each step: B training questions, G sampled completions each. Reward per completion,
group-normalised advantage, token-level policy-gradient loss + k3 KL to the frozen base
(reference = same model with the adapter disabled).

Usage:
  python grpo.py --out runs/grpo_main [--init_adapter runs/sft] [--epochs 2]
  python grpo.py --out runs/baseline --baseline      # supplied-baseline style config
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch

from common import (DEV, build_prompt, count_trainable, evaluate, is_well_formatted,
                    load_split, load_with_adapter, parse_answer, set_seed)

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--init_adapter", default=None)
p.add_argument("--baseline", action="store_true",
               help="starter config: LoRA r=8 on q,v; G=4; 64 completion tokens; reward 1/0.1/0")
p.add_argument("--epochs", type=float, default=2.0)
p.add_argument("--batch_q", type=int, default=16)
p.add_argument("--group", type=int, default=8)
p.add_argument("--max_new", type=int, default=128)
p.add_argument("--temp", type=float, default=1.0)
p.add_argument("--lr", type=float, default=5e-5)
p.add_argument("--beta", type=float, default=0.02)
p.add_argument("--micro", type=int, default=32)
p.add_argument("--eval_every", type=int, default=25)
p.add_argument("--hard_weight", type=float, default=1.0,
               help="oversampling weight for hard questions (curriculum/reweighting)")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--max_minutes", type=float, default=1e9)
p.add_argument("--step_reward", type=float, default=0.0, help="weight of the step-level reward (training only)")
p.add_argument("--filter", default=None, help="regex: train only on questions matching it (e.g. two-digit x two-digit)")
args = p.parse_args()

if args.baseline:
    os.environ["LORA_R"] = "8"
    os.environ["LORA_ALPHA"] = "16"
    args.group, args.max_new = 4, 64

set_seed(args.seed)
os.makedirs(args.out, exist_ok=True)

if args.baseline:
    from peft import LoraConfig, get_peft_model
    from common import load_base
    tok, base = load_base()
    model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0,
                                            target_modules=["q_proj", "v_proj"],
                                            task_type="CAUSAL_LM"))
else:
    tok, model = load_with_adapter(args.init_adapter, trainable=True)
n_params = count_trainable(model)
print("trainable params:", n_params, flush=True)
assert n_params <= 1_000_000

train = load_split("train")
if args.filter:
    train = train[train["question"].str.contains(args.filter)].reset_index(drop=True)
    print("training questions after filter:", len(train), flush=True)
val = load_split("validation")

opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad],
                        lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
steps_per_epoch = len(train) // args.batch_q
total_steps = int(steps_per_epoch * args.epochs)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / 10) * max(0.1, 1 - s / max(1, total_steps)))


def reward_fn(text, ans):
    pred = parse_answer(text)
    fmt = is_well_formatted(text)
    if pred is not None and pred == ans and (fmt or args.baseline):
        r = 1.0
    elif pred is not None:
        r = 0.1
    else:
        r = 0.0
    if args.step_reward > 0:
        from stepreward import step_stats
        ok, bad = step_stats(text)
        if ok + bad:
            r += args.step_reward * (ok - bad) / (ok + bad)
    return r


def sample_order():
    w = np.array([args.hard_weight if str(d).lower() == "hard" else 1.0
                  for d in train.get("difficulty", ["x"] * len(train))])
    idx = np.random.choice(len(train), size=total_steps * args.batch_q, replace=True, p=w / w.sum()) \
        if args.hard_weight != 1.0 else np.concatenate(
            [np.random.permutation(len(train)) for _ in range(int(np.ceil(args.epochs)) + 1)])
    return idx[: total_steps * args.batch_q]


order = sample_order()
log = []
best = -1.0
t0 = time.time()
r0 = evaluate(model, tok, val)
print("step 0 val:", r0, flush=True)
log.append({"step": 0, "val": r0})

for step in range(total_steps):
    rows = train.iloc[order[step * args.batch_q:(step + 1) * args.batch_q]]
    qs, ans = rows["question"].tolist(), rows["answer"].tolist()
    prompts = [build_prompt(tok, q) for q in qs]

    # ---- rollout
    model.eval()
    enc = tok(prompts, return_tensors="pt", padding=True).to(DEV)
    with torch.no_grad():
        gen = model.generate(**enc, do_sample=True, temperature=args.temp, top_p=1.0, top_k=0,
                             max_new_tokens=args.max_new, num_return_sequences=args.group,
                             pad_token_id=tok.pad_token_id)
    P = enc["input_ids"].shape[1]
    comp = gen[:, P:]
    texts = tok.batch_decode(comp, skip_special_tokens=True)
    rewards = torch.tensor([reward_fn(t, ans[i // args.group]) for i, t in enumerate(texts)],
                           dtype=torch.float32)
    rg = rewards.view(-1, args.group)
    adv = ((rg - rg.mean(1, keepdim=True)) / (rg.std(1, keepdim=True) + 1e-4)).view(-1)

    # completion mask: tokens up to and including first eos
    eos = tok.eos_token_id
    is_pad = (comp == tok.pad_token_id) | (comp == eos)
    first = torch.where(is_pad.any(1), is_pad.float().argmax(1), torch.full((comp.shape[0],), comp.shape[1], device=comp.device))
    ar = torch.arange(comp.shape[1], device=comp.device)[None]
    cmask = (ar <= first[:, None]).float()
    cmask[:, :] *= (ar < comp.shape[1]).float()
    attn = torch.cat([enc["attention_mask"].repeat_interleave(args.group, 0), cmask.long()], 1)

    keep = adv.abs() > 1e-6
    stats = {"step": step + 1, "reward": rewards.mean().item(),
             "acc": (rewards >= 1.0 - args.step_reward).float().mean().item(),
             "len": cmask.sum(1).mean().item(), "frac_active": keep.float().mean().item()}

    if keep.any():
        model.train()
        idx = keep.nonzero().view(-1)
        ntok = cmask[idx].sum()
        opt.zero_grad(set_to_none=True)
        kl_acc = 0.0
        for j in range(0, len(idx), args.micro):
            b = idx[j:j + args.micro]
            ids, am, m, a = gen[b], attn[b], cmask[b], adv[b].to(DEV)
            logits = model(input_ids=ids, attention_mask=am).logits[:, P - 1:-1].float()
            lp = torch.log_softmax(logits, -1).gather(-1, ids[:, P:, None]).squeeze(-1)
            del logits
            loss_tok = -(a[:, None] * lp)
            if args.beta > 0:
                with torch.no_grad(), model.disable_adapter():
                    rl = model(input_ids=ids, attention_mask=am).logits[:, P - 1:-1].float()
                    rlp = torch.log_softmax(rl, -1).gather(-1, ids[:, P:, None]).squeeze(-1)
                    del rl
                d = rlp - lp
                kl = torch.exp(d) - d - 1
                loss_tok = loss_tok + args.beta * kl
                kl_acc += (kl * m).sum().item()
            loss = (loss_tok * m).sum() / ntok
            loss.backward()
        torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.requires_grad], 1.0)
        opt.step()
        stats["kl"] = kl_acc / ntok.item()
    sched.step()
    stats["min"] = (time.time() - t0) / 60
    log.append(stats)
    if (step + 1) % 5 == 0:
        print(json.dumps(stats), flush=True)

    last = step + 1 == total_steps or stats["min"] > args.max_minutes
    if (step + 1) % args.eval_every == 0 or last:
        r = evaluate(model, tok, val)
        print(f"step {step+1} val: {r}", flush=True)
        log.append({"step": step + 1, "val": r})
        model.save_pretrained(os.path.join(args.out, "last"))
        if r["overall"] > best:
            best = r["overall"]
            model.save_pretrained(os.path.join(args.out, "best"))
            print("  new best", best, flush=True)
        with open(os.path.join(args.out, "log.json"), "w") as f:
            json.dump({"args": vars(args), "trainable_params": n_params, "log": log}, f)
    if last:
        break

print("done. best val", best, "minutes", (time.time() - t0) / 60)
