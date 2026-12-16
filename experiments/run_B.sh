#!/bin/bash
# Variation B: canonical split format only (a*b = a*T + a*O), sampled from the final model, then SFT + GRPO.
set -x
cd "$(dirname "$0")/.."; source ./env.sh
export PROMPT_VERSION=v4
python mine.py --k 32 --temp 0.7 --strict --adapter runs/final_adapter --out runs/mined_B.jsonl > logs/mine_B.log 2>&1
python make_ei_data.py --base runs/sft_data_v3.jsonl --mined runs/mined_B.jsonl --per_q 2 --dup 1 --out runs/ei_data_B.jsonl > logs/ei_data_B.log 2>&1
python sft.py --out runs/B_sft --bs 16 --epochs 2 --data runs/ei_data_B.jsonl > logs/B_sft.log 2>&1
python grpo.py --out runs/B_grpo --init_adapter runs/B_sft --epochs 2 --hard_weight 3.0 --temp 0.8 --lr 3e-5 --seed 1 --micro 16 --max_minutes 25 > logs/B_grpo.log 2>&1
python grpo.py --out runs/B_2x2 --init_adapter runs/B_grpo/best --filter '[0-9][0-9] \* [0-9][0-9]' --epochs 4 --batch_q 8 --group 16 --temp 1.0 --lr 2e-5 --seed 2 --micro 16 --eval_every 15 --max_minutes 25 > logs/B_2x2.log 2>&1
echo B DONE
