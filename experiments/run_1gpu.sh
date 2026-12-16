#!/bin/bash
# Single-GPU order: most important results first.
set -x
cd "$(dirname "$0")/.."
mkdir -p logs runs
source ./env.sh
python predict.py --split validation --dump runs/base_val.jsonl > logs/base_eval.log 2>&1
python sft.py --out runs/sft > logs/sft.log 2>&1
python grpo.py --out runs/grpo_sft --init_adapter runs/sft --epochs 2 --max_minutes 75 > logs/grpo_sft.log 2>&1
python grpo.py --out runs/baseline --baseline --epochs 1 --max_minutes 35 > logs/baseline.log 2>&1
python grpo.py --out runs/grpo_nosft --epochs 1 --max_minutes 40 > logs/grpo_nosft.log 2>&1
echo ALL DONE
