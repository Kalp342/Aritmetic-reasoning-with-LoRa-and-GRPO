"""Build the SFT set for an expert-iteration round.

base: rejection-sampled traces for all training questions (sft_data_v3.jsonl).
For questions with a two-digit x two-digit product we DROP the one-step traces and use only
the mined traces that split the multiplication (from mine.py), repeated --dup times.
All traces are the model's own outputs that reached the training label.
"""
import argparse
import json
import random
import re

p = argparse.ArgumentParser()
p.add_argument("--base", required=True)
p.add_argument("--mined", nargs="+", required=True)
p.add_argument("--out", required=True)
p.add_argument("--per_q", type=int, default=3)
p.add_argument("--dup", type=int, default=2)
args = p.parse_args()
random.seed(0)
TWO = re.compile(r"\d\d \* \d\d")

base = [json.loads(l) for l in open(args.base)]
keep = [d for d in base if not TWO.search(d["question"])]
mined = {}
for f in args.mined:
    for l in open(f):
        d = json.loads(l)
        mined.setdefault(d["question"], [])
        if d["completion"] not in mined[d["question"]]:
            mined[d["question"]].append(d["completion"])
extra = []
for q, cs in mined.items():
    cs = sorted(cs, key=len)[: args.per_q]
    extra += [{"question": q, "completion": c} for c in cs] * args.dup
data = keep + extra
random.shuffle(data)
with open(args.out, "w") as f:
    for d in data:
        f.write(json.dumps(d) + "\n")
print(f"{len(keep)} non-2x2 examples + {len(extra)} split examples ({len(mined)} questions) -> {args.out}")
