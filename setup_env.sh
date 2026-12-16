#!/bin/bash
# Environment used on NYU HPC burst (A100, Python 3.9). Venv + HF cache on /scratch.
set -e
cd "$(dirname "$0")"
VENV=/scratch/$USER/dlp2_venv
python3 -m venv $VENV
source $VENV/bin/activate
pip install -q --upgrade pip
pip install -q torch==2.5.1 transformers==4.46.3 peft==0.13.2 accelerate==1.1.1 pandas matplotlib
export HF_HOME=/scratch/$USER/hf
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen2.5-0.5B-Instruct'))"
python -c "import torch, transformers, peft; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count(), transformers.__version__, peft.__version__)"
pip freeze > requirements.lock.txt
echo SETUP OK
