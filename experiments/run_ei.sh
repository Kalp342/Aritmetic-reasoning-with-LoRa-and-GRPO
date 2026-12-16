#!/bin/bash
# Expert iteration for two-digit multiplication (prompt v4), then GRPO.
#   round r: sample K completions per 2x2 training question from the current model,
#            keep correct split traces, SFT a fresh adapter on (non-2x2 traces + all split traces).
set -x
cd "$(dirname "$0")/.."
source ./env.sh
export PROMPT_VERSION=v4
PREV=runs/sft2
MINED=""
for r in 1 2 3; do
  [ -s runs/mined_r$r.jsonl ] || python mine.py --k 64 --temp 0.7 --adapter $PREV --out runs/mined_r$r.jsonl > logs/mine_r$r.log 2>&1
  MINED="$MINED runs/mined_r$r.jsonl"
  python make_ei_data.py --base runs/sft_data_v3.jsonl --mined $MINED --out runs/ei_data_r$r.jsonl > logs/ei_data_r$r.log 2>&1
  python sft.py --out runs/ei_r$r --bs 16 --epochs 2 --data runs/ei_data_r$r.jsonl > logs/ei_sft_r$r.log 2>&1
  PREV=runs/ei_r$r
done
echo EI DONE
