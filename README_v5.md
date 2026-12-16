# Rishi Ajith's selected V5

This entry scored **299/300 (99.67%)** on the official validation set and **0.99444 public / 0.98571 private** on Kaggle. The validation counts were 100/100 easy, 100/100 medium, and 99/100 hard.

The frozen base is Qwen2.5-0.5B-Instruct at revision `7ae557604adf67be50417f59c2c2f167def9a775`. The selected adapter has **946,176 trainable parameters**, with rank 14, alpha 28, and zero dropout on the query and value projections of all 24 layers.

## Inference and verification

Run from the repository root. Download the course inputs into [`data/`](data/README.md). For GPU inference, use an environment with CUDA-enabled PyTorch and install `starterkit/requirements.txt`. The recorded run used Python 3.13, PyTorch 2.11.0+cu128, and BF16 on an RTX 5070 Ti Laptop GPU. The package requirements pin Transformers, TRL, PEFT, Accelerate, and Datasets.

```sh
python -m pip install -r starterkit/requirements.txt
python predict_v5.py --split validation
python predict_v5.py --split test
python verify_v5.py --replay runs/v5_test_replay.csv
```

`predict_v5.py` loads [`final_adapter_v5/`](final_adapter_v5/), uses the fixed `schoolbook_digits` prompt, and generates one greedy completion per expression with a 128-token cap and batch size 48. The course starter parser extracts the answer from a single `FINAL:` marker on the last nonempty line. The wrapper accepts `--data`, `--adapter`, and `--output` for local copies and retrained checkpoints. By default it writes replay artifacts under `runs/`.

`python verify_v5.py` uses only Python's standard library. It checks the LoRA weight count, prints overall and per-difficulty validation accuracy from the official labels, and checks that all 600 submitted answers agree with the saved test completions. An archived GPU replay matched [`submission_v5.csv`](submission_v5.csv) byte for byte. Its SHA-256 was `71148c9846aa0acbcc3f5d21aa7d6c8a753401f8db83fe4236d1fe80dfadd731`. The optional `--replay` compares a fresh CSV to the selected one.

## Training the selected adapter

The split puts 1,530 of the 1,800 original training rows in fit and 270 in an internal holdout. The two-digit multiplication-then-subtraction questions are grouped by unordered factor pair before splitting. Use the internal holdout for checkpoint comparison and the official validation set for evaluation.

```sh
python starterkit/split_training.py --data data/train.csv --output runs/digit-curriculum-data --seed 1049 --fraction 0.15
python starterkit/warm_start.py --data runs/digit-curriculum-data/fit.csv --output runs/digit-stage-base --prompt direct --epochs 7 --save-epochs 7 --batch 24 --rank 14 --lr 0.0003 --seed 42
python starterkit/warm_start.py --data runs/digit-curriculum-data/fit.csv --output runs/digit-stage-first --init-adapter runs/digit-stage-base/epoch-7 --prompt first_step --epochs 4 --save-epochs 4 --batch 24 --rank 14 --lr 0.0001 --linked-repeat 4 --seed 42
python starterkit/schoolbook_policy.py --data runs/digit-curriculum-data/fit.csv --adapter runs/digit-stage-first/epoch-4 --output runs/school-fit --epochs 16 --save 4 8 12 16 --seed 46
python starterkit/schoolbook_policy.py --data runs/digit-curriculum-data/fit.csv --adapter runs/school-fit/epoch-16 --output runs/school-adaptive --epochs 16 --save 4 8 16 --lr 0.00010 --prompt schoolbook_digits --adaptive --exploration 0 --temperature 1.1 --seed 46
python starterkit/schoolbook_policy.py --data runs/digit-curriculum-data/fit.csv --adapter runs/school-adaptive/epoch-8 --output runs/school-fixed --epochs 10 --save 4 7 10 --lr 0.00006 --prompt schoolbook_digits --adaptive --challenge --fixed-borrow --exploration 0 --temperature 1.1 --collect-batch 128 --seed 46
python starterkit/baseline.py train --data runs/digit-curriculum-data/fit.csv --init-adapter runs/school-fixed/epoch-10 --output runs/school-terminal --prompt schoolbook_digits --steps 96 --lr 0.000002 --reward starter --group-size 8 --micro-batch 8 --grad-accum 1 --temperature 1.25 --completion-tokens 112 --prompt-tokens 160 --beta 0 --product-repeat 6 --sum-product-repeat 2 --no-gradient-checkpointing --seed 42
python predict_v5.py --split validation --adapter runs/school-terminal/adapter --output runs/v5_retrained_validation.csv
```

The recorded selection used fixed-borrow epoch 10 after epochs 4 and 10 tied at 267/270 internally. The terminal 96-step GRPO run reached 268/270 internally and retained 299/300 on official validation. The published weights were copied from that run. Training samples can differ across GPU and software environments.

## Evidence and attribution

- [Full terminal GRPO history](results/v5/grpo-history.json) · [Plotted mean rewards](figures/v5-reward.csv) · [Reward figure](figures/v5-training.pdf)
- [Validation completions](results/v5/validation.jsonl) · [Validation predictions](results/v5/validation_predictions.csv) · [Test completions](results/v5/test.jsonl)

The course starter supplied the baseline, answer reward, and parser. Rishi's pipeline uses PyTorch, Hugging Face Transformers, PEFT, and TRL. OpenAI Codex assisted with implementation, debugging, local experiments, and reproduction checks. The training verifier derives intermediate targets only from supplied fit questions. It is used during training, while inference obtains the answer from the adapted Qwen model's output.
