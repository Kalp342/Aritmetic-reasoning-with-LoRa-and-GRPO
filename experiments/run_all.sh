#!/bin/bash
# Full pipeline on 2 GPUs. Logs go to logs/.
#   GPU0: frozen base eval -> SFT warm start (rejection sampling) -> GRPO from SFT (final method)
#   GPU1: supplied-style GRPO baseline (r=8 q,v; G=4; 64 tok) -> controlled variation: our GRPO without SFT
set -x
cd "$(dirname "$0")/.."
mkdir -p logs runs
source ./env.sh

(
  CUDA_VISIBLE_DEVICES=0 python predict.py --split validation --dump runs/base_val.jsonl > logs/base_eval.log 2>&1
  CUDA_VISIBLE_DEVICES=0 python sft.py --out runs/sft > logs/sft.log 2>&1
  CUDA_VISIBLE_DEVICES=0 python grpo.py --out runs/grpo_sft --init_adapter runs/sft --epochs 2 --max_minutes 80 > logs/grpo_sft.log 2>&1
) &

(
  CUDA_VISIBLE_DEVICES=1 python grpo.py --out runs/baseline --baseline --epochs 1 --max_minutes 40 > logs/baseline.log 2>&1
  CUDA_VISIBLE_DEVICES=1 python grpo.py --out runs/grpo_nosft --epochs 2 --max_minutes 70 > logs/grpo_nosft.log 2>&1
) &
wait
echo ALL DONE
