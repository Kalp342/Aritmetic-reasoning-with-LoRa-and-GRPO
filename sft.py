"""Optional SFT warm start via rejection sampling (self-distillation).

Uses ONLY the provided training questions and answers: the frozen base model samples K
completions per training question; completions whose parsed FINAL answer matches the
training label (and that are well formatted) are kept, and the LoRA adapter is trained
on them with a standard next-token loss on the completion tokens. No external data or
hand-written/programmatic reasoning traces are used.

Usage: python sft.py --out runs/sft
"""
import argparse
import json
import os
import random
import time

import torch

from common import (DEV, build_prompt, count_trainable, evaluate, generate, is_well_formatted,
                    load_split, load_with_adapter, parse_answer, set_seed)

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--k", type=int, default=8)
p.add_argument("--temp", type=float, default=0.8)
p.add_argument("--per_q", type=int, default=2, help="max kept completions per question")
p.add_argument("--epochs", type=int, default=2)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--bs", type=int, default=32)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--data", default=None, help="reuse a saved sft_data.jsonl instead of sampling")
args = p.parse_args()
set_seed(args.seed)
os.makedirs(args.out, exist_ok=True)

tok, model = load_with_adapter(None, trainable=True)
print("trainable params:", count_trainable(model), flush=True)
train, val = load_split("train"), load_split("validation")
t0 = time.time()

# ---- rejection sampling from the frozen base (adapter is zero-initialised => base model)
qs, ans = train["question"].tolist(), train["answer"].tolist()
samples = [] if args.data else generate(model, tok, qs, batch_size=64, greedy=False, temperature=args.temp,
                   num_return_sequences=args.k)
data, solved = [], 0
if args.data:
    data = [(d["question"], d["completion"]) for d in map(json.loads, open(args.data))]
    solved = len({q for q, _ in data})
for i, q in enumerate([] if args.data else qs):
    outs = samples[i * args.k:(i + 1) * args.k]
    good = []
    for o in outs:
        o = o.strip()
        if parse_answer(o) == ans[i] and is_well_formatted(o) and o not in good:
            good.append(o)
    # prefer traces that show more intermediate steps (e.g. split multiplications), then shorter
    good.sort(key=lambda o: (-len(o.splitlines()), len(o)))
    solved += bool(good)
    for o in good[: args.per_q]:
        data.append((q, o))
print(f"rejection sampling: {solved}/{len(qs)} questions solved, {len(data)} examples, "
      f"{(time.time()-t0)/60:.1f} min", flush=True)
with open(os.path.join(args.out, "sft_data.jsonl"), "w") as f:
    for q, o in data:
        f.write(json.dumps({"question": q, "completion": o}) + "\n")

# ---- SFT
tok.padding_side = "right"
opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=args.lr)
steps = args.epochs * ((len(data) + args.bs - 1) // args.bs)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 10) * max(0.0, 1 - s / max(1, steps)))
log, step = [], 0
best_val = -1.0
for ep in range(args.epochs):
    random.shuffle(data)
    model.train()
    for i in range(0, len(data), args.bs):
        batch = data[i:i + args.bs]
        prompts = [build_prompt(tok, q) for q, _ in batch]
        fulls = [pr + o + tok.eos_token for pr, (_, o) in zip(prompts, batch)]
        enc = tok(fulls, return_tensors="pt", padding=True).to(DEV)
        labels = enc["input_ids"].clone()
        for j, pr in enumerate(prompts):
            labels[j, : len(tok(pr)["input_ids"])] = -100
        labels[enc["attention_mask"] == 0] = -100
        loss = model(**enc, labels=labels).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.requires_grad], 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        step += 1
        log.append({"step": step, "loss": loss.item()})
        if step % 20 == 0:
            print(f"ep {ep} step {step}/{steps} loss {loss.item():.4f}", flush=True)
    tok.padding_side = "left"
    r = evaluate(model, tok, val)
    tok.padding_side = "right"
    print(f"epoch {ep} val: {r}", flush=True)
    log.append({"epoch": ep, "val": r})
    model.save_pretrained(os.path.join(args.out, f"ep{ep}"))
    if r["overall"] > best_val:
        best_val = r["overall"]
        model.save_pretrained(args.out)  # best epoch (selected on validation)
        print("  saved best", best_val, flush=True)

tok.padding_side = "left"
with open(os.path.join(args.out, "log.json"), "w") as f:
    json.dump({"args": vars(args), "n_examples": len(data), "solved": solved,
               "minutes": (time.time() - t0) / 60, "log": log}, f)
print("saved", args.out, "minutes", (time.time() - t0) / 60)
