"""Exact inference script used for the submission.

One greedy completion per question, max 128 new tokens, fixed prompt template
(common.build_prompt) and fixed parser (common.parse_answer). No calculators or
post-hoc arithmetic: answers come only from the model's generated text.

Usage:
  python predict.py --adapter runs/final --split validation   # prints overall + per-difficulty acc
  python predict.py --adapter runs/final --split test --out submission.csv
  python predict.py --split validation                         # frozen base model
"""
import argparse
import json

import pandas as pd

from common import count_trainable, evaluate, generate, load_split, load_with_adapter, parse_answer, set_seed

p = argparse.ArgumentParser()
p.add_argument("--adapter", default=None)
p.add_argument("--split", default="test")
p.add_argument("--out", default="submission.csv")
p.add_argument("--dump", default=None, help="optional jsonl of raw generations")
args = p.parse_args()
set_seed(0)

tok, model = load_with_adapter(args.adapter, trainable=False)
if args.adapter:
    print("adapter params:", sum(p.numel() for n, p in model.named_parameters() if "lora_" in n))
df = load_split(args.split)

if "answer" in df.columns:
    res, outs, preds, correct = evaluate(model, tok, df, return_outputs=True)
    print(json.dumps(res, indent=2))
else:
    outs = generate(model, tok, df["question"].tolist(), batch_size=100)
    preds = [parse_answer(o) for o in outs]
    missing = sum(p is None for p in preds)
    print(f"{missing} / {len(preds)} completions had no parsable FINAL line")
    sub = pd.DataFrame({"id": df["id"], "answer": [p if p is not None else 0 for p in preds]})
    sub.to_csv(args.out, index=False)
    print("wrote", args.out, len(sub))

if args.dump:
    with open(args.dump, "w") as f:
        for i, (q, o, pr) in enumerate(zip(df["question"], outs, preds)):
            row = {"id": str(df["id"].iloc[i]) if "id" in df else i, "question": q, "output": o, "pred": pr}
            if "answer" in df.columns:
                row["answer"] = int(df["answer"].iloc[i])
            f.write(json.dumps(row) + "\n")
