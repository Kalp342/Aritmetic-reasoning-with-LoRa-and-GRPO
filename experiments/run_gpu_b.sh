#!/bin/bash
# Second GPU: supplied-style baseline, then controlled variation (our GRPO without SFT warm start).
set -x
cd "$(dirname "$0")/.."
mkdir -p logs runs
source ./env.sh
python grpo.py --out runs/baseline --baseline --epochs 1 --max_minutes 40 > logs/baseline.log 2>&1
python grpo.py --out runs/grpo_nosft --epochs 1 --max_minutes 40 > logs/grpo_nosft.log 2>&1
echo ALL DONE B
