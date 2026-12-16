# Arithmetic reasoning with LoRA and GRPO: Kalp Patel's V6

NYU Tandon Deep Learning, Fall 2026, Project 2 (Team RK: Kalp Patel and Rishi Ajith).

This repository holds both of Team RK's selected Kaggle entries: **Kalp Patel's V6** (`submission_v6.csv`, documented below) and **[Rishi Ajith's V5](README_v5.md)** (`submission_v5.csv`, with `final_adapter_v5` and `predict_v5.py`). The "earlier V5" mentioned in Kalp's sections below is a different, unselected experiment of Kalp's.

| Selected entry | Trainable params | Validation | Kaggle public | Kaggle private |
|---|---|---|---|---|
| Kalp Patel, V6 (`submission_v6.csv`) | 955,392 | **298/300 (99.33%)**: easy 100, medium 100, hard 98 | 0.98333 | **0.99523** |

![GRPO training reward and validation accuracy](figures/v6-training.png)

## Quick start: reproduce the selected submission

```bash
bash setup_env.sh          # Python 3.9 venv: torch 2.5.1, transformers 4.46.3, peft 0.13.2 (full pin list: requirements.lock.txt)
source env.sh              # edit the venv / HF cache paths in env.sh for your machine
# put train.csv, validation.csv and test.csv from Kaggle into data/
python predict.py --adapter final_adapter --split validation     # prints overall + per-difficulty accuracy
python predict.py --adapter final_adapter --split test --out submission_v6_replay.csv
```

`predict.py` is the exact inference script used for the submission. It produces one greedy completion per question, with at most 128 new tokens, a fixed prompt (prompt version 4, the default in `common.py`) and a fixed parser. On December 15, 2026, this command run on an NVIDIA A100-SXM4-40GB reproduced `submission_v6.csv` **byte for byte** (SHA-256 `1929ae46fdbed28917a88e6a5ca30f2afa8d629077bd9ad749f05759e642bca2`). It also reproduced all 600 test and 300 validation completions exactly. The replay outputs are in `results/replay/`.

`results_v6.ipynb` is an executed, CPU-only verification notebook. It prints the trainable-parameter count, the validation accuracy (overall and by difficulty) recomputed from the saved completions, the submission checks, the baselines and the training plot.

## Method

**Model.** Qwen/Qwen2.5-0.5B-Instruct (cached snapshot `7ae557604adf67be50417f59c2c2f167def9a775`) is kept frozen. A single LoRA adapter uses rank 4 (alpha 16) on `q_proj, k_proj, v_proj, o_proj` and rank 3 (alpha 12) on `down_proj` in all 24 layers, with dropout 0. That gives **955,392 trainable parameters**: 240 LoRA A/B tensors, checked against the 1M cap in code.

**Prompt.** The fixed chat prompt asks for one short equation per line, a tens-and-ones split of every two-digit by two-digit product, and a last line `FINAL: <integer>`. It contains two worked examples. The first, (43 − 17) × 6, is the handout's format example. The second applies a split trace that I wrote to the handout's example expression 23 × 14 − 37. Neither expression occurs in the train, validation or test data. The only row-specific input is the question string: no row id, no difficulty.

**Parser.** The parser returns the integer after the last `FINAL:` marker. In all 900 saved V6 completions (validation and test), there is exactly one marker, alone on the last line.

**SFT warm start on the model's own samples.** Every SFT target is a completion sampled from a model on an *original training question*, kept verbatim. A completion was kept only if its parsed answer matched the training label and its last line was well formed. No target was normalized, rewritten or computed with arithmetic.
- 2,199 general traces on 1,409 questions come from `results/training_data/sft_data_v3.jsonl`. That file holds 2,347 frozen-model samples on 1,534 questions (8 samples per question, temperature 0.8, prompt version 3).
- For the 300 training questions of the form a × b − c with two-digit factors, my earlier V5 adapter sampled 32 completions each (temperature 0.7). `mine.py --strict` kept 733 distinct correct traces containing a split line `a * b = a * T + a * O`, covering 203 questions (`mined_B.jsonl`). The two shortest per question gave 366 traces.
- The final SFT set (`ei_data_B.jsonl`) has 2,565 examples on 1,612 of the 1,800 training questions. A fresh adapter was trained for 2 epochs (learning rate 2e-4, batch 16), and validation selected epoch 0: **SFT-only 296/300 (100/100/96)**.

**GRPO** (`grpo.py`, my own on-policy implementation; run `B_grpo`).
- Sampling: 16 training questions per step, drawn with replacement with **hard rows weighted 3:1**, and G = 8 completions each at temperature 0.8, with at most 128 tokens.
- Reward: 1.0 for a correct answer on a well-formed last line, 0.1 for a parsable wrong answer, 0 otherwise.
- Update: advantages are (r − group mean) / (group std + 1e-4), and groups with equal rewards are skipped. The loss is the token-level advantage-weighted log-likelihood plus a k3 KL penalty (β = 0.02) to the adapter-disabled base. There is one AdamW update per batch (learning rate 3e-5, 10-step warm-up, linear decay to 10%, gradient clipping 1.0, seed 1).
- Run: 224 steps in 17.4 minutes on one A100. Validation every 25 steps selected **step 75: 298/300 (100/100/98)**.
- **GRPO contribution:** 296 → 298 correct on validation, both gains on hard questions.

`run_final.sh` reproduces the full lineage. The exact V6 stage is `experiments/run_B.sh`.

## Results (official validation, 300 questions)

| Model | Overall | Easy | Medium | Hard |
|---|---|---|---|---|
| Frozen base, prompt v1 (instructions only) | 21.00% | 31 | 12 | 20 |
| Frozen base, prompt v2 (one example) | 62.67% | 95 | 52 | 41 |
| Frozen base, prompt v3 | 76.33% | 81 | 73 | 75 |
| Frozen base, prompt v4 (final prompt) | 84.00% | 83 | 92 | 77 |
| Supplied-style GRPO baseline (r8 on q,v; G=4; 64 tokens; 112 steps, 4.6 min) | 94.67% | 100 | 99 | 85 |
| V6 SFT only | 98.67% | 100 | 100 | 96 |
| **V6 final (SFT + GRPO)** | **99.33%** | 100 | 100 | 98 |

My earlier Kaggle submissions (all in `submissions/`) were v1 0.93888 / 0.93095, v2 0.94444 / 0.93809, v3 0.96666 / 0.97142, v4 0.97777 / 0.97619 and v5 0.98333 / 0.97619 (public / private).

**Controlled variations** (from `results/run_logs/`):
- **LoRA placement:** on the same SFT data, an MLP-heavy layout (rank 2 on q, v, gate, up, down; 964,608 parameters) scored 98.33% after SFT and 98.67% after 25 GRPO steps. The V6 layout scored 98.67% and 99.00%. The MLP run stopped at 50 steps.
- **Expert-iteration data:** noisy traces (3 per question, duplicated) gave SFT 95.00%, against 98.67% with the strict selection.
- **Group size:** G = 16 vs G = 8 gave 95.33% vs 96.33%. Temperature and hard weighting also differed, so this is not a single-factor result.
- **Step-level reward** (`stepreward.py`, training only, checks the model's own equalities): tried only on continuations of my earlier V5. It never improved on their 99.33% start, and no submitted model uses it.

**Failures.** V6 misses two validation questions. In 57 × 79 − 22 (output 4581, answer 4481), the model writes 57 × 70 as 4090. In 78 × 97 − 68 (output 7298, answer 7498), it writes 78 × 90 as 6820. In both, the split is correct and a tens partial product is wrong.

## Repository layout

| Path | Contents |
|---|---|
| `final_adapter/` | selected V6 LoRA checkpoint (identical to `runs/B_grpo/best` on HPC, step 75) |
| `submission_v6.csv` | the selected Kaggle submission; `submissions/` holds all six of my submissions |
| `predict.py`, `common.py` | exact inference script, fixed prompt and parser, LoRA config, evaluation |
| `sft.py`, `mine.py`, `make_ei_data.py`, `grpo.py`, `stepreward.py` | training code |
| `run_final.sh`, `experiments/` | training commands, seeds and configurations |
| `results_v6.ipynb`, `make_notebook.py` | executed verification notebook and its generator |
| `results/run_logs/<run>.json` | per-step reward, fraction of informative groups, KL, length, validation evaluations |
| `results/stdout_logs/` | console logs of every run |
| `results/outputs/` | saved greedy completions: V6 validation and test, frozen-base validation for prompts v1–v4 |
| `results/training_data/` | the self-generated SFT data (`sft_data_v3.jsonl`, `mined_B.jsonl`, `ei_data_B.jsonl`) |
| `results/replay/` | GPU replay of the test and validation inference |
| `figures/` | training curves and the values behind them |
| `requirements.txt`, `requirements.lock.txt`, `setup_env.sh`, `env.sh` | environment |

The Kaggle CSVs are not redistributed (see `data/README.md`).

## Rules notes
- The base weights are frozen, only LoRA parameters are trained, and the adapter has 955,392 parameters, under the 1M cap.
- Training used only the training questions and labels. The SFT targets are the model's own samples, filtered by the labels. Validation was used only to select the SFT epoch and the GRPO checkpoint, and test was never used for training or selection.
- Inference uses one greedy completion, at most 128 new tokens, a fixed prompt and a fixed parser. There is no calculator, retrieval, other model, reranking or ensembling.
- The fixed prompt contains one hand-written demonstration trace based on a handout example. We have asked course staff to confirm that prompt demonstrations of this kind are acceptable.

## Rishi Ajith's selected V5

V5 scored **299/300 (99.67%)** on official validation, with 100 easy, 100 medium, and 99 hard answers correct. It scored **0.99444 public** and **0.98571 private** on Kaggle. The adapter contains **946,176 trainable parameters**.

- [V5 setup, training commands, seeds, and replay check](README_v5.md)
- [Inference script](predict_v5.py) · [Selected adapter](final_adapter_v5/) · [Selected CSV](submission_v5.csv)
- [Validation and parameter verification](verify_v5.py) · [Run evidence](results/v5/) · [Reward curve](figures/v5-training.pdf)
