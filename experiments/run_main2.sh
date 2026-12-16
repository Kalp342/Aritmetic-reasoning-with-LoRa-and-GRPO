#!/bin/bash
# Improved main run: SFT warm start keeping the best epoch on validation, then GRPO
# with hard questions oversampled 2x (reweighting).
set -x
cd "$(dirname "$0")/.."
mkdir -p logs runs
source ./env.sh
python sft.py --out runs/sft2 --bs 16 --data runs/sft_data_v3.jsonl > logs/sft2.log 2>&1
python grpo.py --out runs/grpo_sft2 --init_adapter runs/sft2 --epochs 2 --hard_weight 2.0 --max_minutes 60 --micro 16 > logs/grpo_sft2.log 2>&1
echo ALL DONE MAIN2
