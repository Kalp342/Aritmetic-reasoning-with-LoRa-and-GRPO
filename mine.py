"""Targeted rejection sampling for two-digit x two-digit multiplication questions.

The frozen base model samples K completions for each TRAINING question that contains a
two-digit by two-digit product. We keep completions that (a) reach the correct training
label with a well-formatted FINAL line and (b) split the multiplication into partial
products (at least one line of the form 'x * y = x * T + x * O' or >= 5 lines). Only the
model's own outputs and the training labels are used.

Usage: PROMPT_VERSION=v4 python mine.py --k 32 --out runs/mined_v4.jsonl [--limit 60]
"""
import argparse
import json
import re
import time

from common import generate, is_well_formatted, load_split, load_with_adapter, parse_answer, set_seed

p = argparse.ArgumentParser()
p.add_argument("--k", type=int, default=32)
p.add_argument("--temp", type=float, default=1.0)
p.add_argument("--limit", type=int, default=None)
p.add_argument("--out", required=True)
p.add_argument("--adapter", default=None)
p.add_argument("--strict", action="store_true", help="require the canonical a*b = a*T + a*O split line")
args = p.parse_args()
set_seed(1)

TWO_BY_TWO = re.compile(r"\d\d \* \d\d")
SPLIT = re.compile(r"\d+ \* \d+ = \d+ \* \d+ \+ \d+ \* \d+")

tok, model = load_with_adapter(args.adapter, trainable=False)
train = load_split("train")
sub = train[train["question"].str.contains(TWO_BY_TWO)]
if args.limit:
    sub = sub.head(args.limit)
qs, ans = sub["question"].tolist(), sub["answer"].tolist()
t0 = time.time()
outs = generate(model, tok, qs, batch_size=16, greedy=False, temperature=args.temp,
                num_return_sequences=args.k)
n_split = n_split_ok = n_ok = 0
kept, solved = [], set()
for i, q in enumerate(qs):
    seen = set()
    for o in outs[i * args.k:(i + 1) * args.k]:
        o = o.strip()
        ok = parse_answer(o) == ans[i] and is_well_formatted(o)
        split = bool(SPLIT.search(o)) or (not args.strict and len(o.splitlines()) >= 5)
        n_ok += ok
        n_split += split
        n_split_ok += ok and split
        if ok and split and o not in seen:
            seen.add(o)
            kept.append({"question": q, "completion": o})
            solved.add(q)
tot = len(qs) * args.k
print(f"{len(qs)} questions x {args.k}: correct {n_ok/tot:.3f}, split {n_split/tot:.3f}, "
      f"split&correct {n_split_ok/tot:.3f}, split-acc {n_split_ok/max(1,n_split):.3f}, "
      f"questions with a kept trace {len(solved)}, kept {len(kept)}, {(time.time()-t0)/60:.1f} min")
with open(args.out, "w") as f:
    for d in kept:
        f.write(json.dumps(d) + "\n")
for d in kept[:3]:
    print(d["question"], "|", d["completion"].replace("\n", " ; "))
