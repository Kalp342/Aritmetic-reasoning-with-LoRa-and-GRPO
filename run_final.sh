#!/bin/bash
# Reproduces the final adapter (Kaggle v6: val 99.33%, private 0.99523) from scratch on one A100 (~2 GPU-hours).
# Sampling and GRPO are stochastic, so a re-run can differ from ours by about one validation question.
set -ex
cd "$(dirname "$0")"
source ./env.sh
mkdir -p logs runs

# 1) Rejection sampling from the frozen base (8 samples/question, T=0.8) + SFT (prompt v3)
#    -> runs/sft_data_v3.jsonl (2,347 self-generated correct traces) and runs/sft2
PROMPT_VERSION=v3 python sft.py --out runs/sft2 --bs 16 > logs/sft2.log 2>&1
cp runs/sft2/sft_data.jsonl runs/sft_data_v3.jsonl

export PROMPT_VERSION=v4   # final prompt for everything below and for inference

# 2) Expert iteration round 1: split-multiplication traces on the 300 two-digit x two-digit questions
python mine.py --k 64 --temp 0.7 --adapter runs/sft2 --out runs/mined_r1.jsonl > logs/mine_r1.log 2>&1
python make_ei_data.py --base runs/sft_data_v3.jsonl --mined runs/mined_r1.jsonl --out runs/ei_data_r1.jsonl
python sft.py --out runs/ei_r1 --bs 16 --epochs 2 --data runs/ei_data_r1.jsonl > logs/ei_sft_r1.log 2>&1   # v3: 98.33%

# 3) GRPO on all questions, hard x3 oversampling                                                          # v4: 99.00%
python grpo.py --out runs/grpo_ei1b --init_adapter runs/ei_r1 --epochs 2 --hard_weight 3.0 --temp 0.8 --lr 3e-5 --seed 1 --micro 16 --max_minutes 55 > logs/grpo_ei1b.log 2>&1

# 4) GRPO on two-digit x two-digit questions only                                                         # v5: 99.33%
python grpo.py --out runs/grpo_2x2 --init_adapter runs/grpo_ei1b/best --filter '[0-9][0-9] \* [0-9][0-9]' --epochs 4 --batch_q 8 --group 16 --temp 1.0 --lr 2e-5 --seed 2 --micro 16 --eval_every 15 --max_minutes 40 > logs/grpo_2x2.log 2>&1

# 5) Final round: strict split traces (a*b = a*T + a*O) sampled from the v5 model, fresh SFT, then GRPO     # v6: 99.33%
python mine.py --k 32 --temp 0.7 --strict --adapter runs/grpo_2x2/best --out runs/mined_B.jsonl > logs/mine_B.log 2>&1
python make_ei_data.py --base runs/sft_data_v3.jsonl --mined runs/mined_B.jsonl --per_q 2 --dup 1 --out runs/ei_data_B.jsonl > logs/ei_data_B.log 2>&1
python sft.py --out runs/B_sft --bs 16 --epochs 2 --data runs/ei_data_B.jsonl > logs/B_sft.log 2>&1         # 98.67%
python grpo.py --out runs/B_grpo --init_adapter runs/B_sft --epochs 2 --hard_weight 3.0 --temp 0.8 --lr 3e-5 --seed 1 --micro 16 --max_minutes 25 > logs/B_grpo.log 2>&1

rm -rf final_adapter && cp -r runs/B_grpo/best final_adapter
python predict.py --adapter final_adapter --split validation
python predict.py --adapter final_adapter --split test --out submission_final.csv

# Supplied-style baseline for comparison (r8 on q,v; G=4; 64 tokens; prompt v2)                           # 94.67%
PROMPT_VERSION=v2 python grpo.py --out runs/baseline --baseline --epochs 1 --max_minutes 40 > logs/baseline.log 2>&1
