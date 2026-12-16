#!/bin/bash
# Variation A: MLP-heavy LoRA (964,608 params) trained on the same self-generated SFT data, then GRPO.
set -x
cd "$(dirname "$0")/.."; source ./env.sh
export PROMPT_VERSION=v4 LORA_PRESET=mlp
python sft.py --out runs/A_sft --bs 16 --epochs 2 --data runs/ei_data_r2b.jsonl > logs/A_sft.log 2>&1
python grpo.py --out runs/A_grpo --init_adapter runs/A_sft --epochs 2 --hard_weight 3.0 --temp 0.8 --lr 3e-5 --seed 1 --micro 16 --max_minutes 25 > logs/A_grpo.log 2>&1
python grpo.py --out runs/A_2x2 --init_adapter runs/A_grpo/best --filter '[0-9][0-9] \* [0-9][0-9]' --epochs 4 --batch_q 8 --group 16 --temp 1.0 --lr 2e-5 --seed 2 --micro 16 --eval_every 15 --max_minutes 25 > logs/A_2x2.log 2>&1
echo A DONE
