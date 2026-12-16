#!/bin/bash
# Expert-iteration round 2 (stricter): sample from the GRPO-refined model, keep at most 2
# split traces per question (no duplication), SFT a fresh adapter for 1 epoch, then GRPO.
set -x
cd "$(dirname "$0")/.."
source ./env.sh
export PROMPT_VERSION=v4
python mine.py --k 32 --temp 0.7 --adapter runs/grpo_ei1b/best --out runs/mined_r2b.jsonl > logs/mine_r2b.log 2>&1
python make_ei_data.py --base runs/sft_data_v3.jsonl --mined runs/mined_r1.jsonl runs/mined_r2b.jsonl --per_q 2 --dup 1 --out runs/ei_data_r2b.jsonl > logs/ei_data_r2b.log 2>&1
python sft.py --out runs/ei_r2b --bs 16 --epochs 1 --data runs/ei_data_r2b.jsonl > logs/ei_sft_r2b.log 2>&1
python grpo.py --out runs/grpo_r2b --init_adapter runs/ei_r2b --epochs 2 --hard_weight 3.0 --temp 0.8 --lr 3e-5 --seed 1 --micro 16 --max_minutes 40 > logs/grpo_r2b.log 2>&1
echo R2B DONE
