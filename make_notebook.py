"""Builds results_v6.ipynb: a CPU-only verification notebook for the selected V6 submission.

It does not run the model. It recomputes everything that can be checked from the saved artifacts:
trainable-parameter count from the adapter file, validation accuracy (overall and by difficulty)
from the saved greedy completions using the exact parser in common.py, the CSV checks against
the GPU replay, and the training curves from the run logs.
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# Kalp Patel / V6: verification notebook

Selected Kaggle entry `submission_v6.csv`: **private 0.99523, public 0.98333**, validation **298/300**.

This notebook runs on a CPU. It recomputes, from files in this repository:
1. the number of trainable LoRA parameters in `final_adapter/`;
2. validation accuracy, overall and by difficulty, from the saved greedy completions, using the exact parser in `common.py`;
3. the checks that `submission_v6.csv` matches its saved completions and the GPU replay;
4. SFT-only vs GRPO results and the training-reward plot from the run logs;
5. representative successes and failures.

To regenerate the completions with the model, run on a GPU:
```
python predict.py --adapter final_adapter --split validation --dump val.jsonl
python predict.py --adapter final_adapter --split test --out submission_v6_replay.csv
```""")

code("""import hashlib, json, re
import pandas as pd
import matplotlib.pyplot as plt
from safetensors.numpy import load_file
from common import parse_answer, is_well_formatted, PARAM_LIMIT, MAX_NEW_TOKENS

def sha256(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()

def jl(path):
    return [json.loads(l) for l in open(path)]""")

md("## 1. Trainable parameters in the final adapter")
code("""w = load_file('final_adapter/adapter_model.safetensors')
cfg = json.load(open('final_adapter/adapter_config.json'))
n = sum(v.size for v in w.values())
print('base model      :', cfg['base_model_name_or_path'])
print('target modules  :', sorted(cfg['target_modules']))
print('rank / alpha    :', cfg['r'], '/', cfg['lora_alpha'], '| down_proj:', cfg['rank_pattern'], cfg['alpha_pattern'])
print('tensors         :', len(w), '(all lora_A / lora_B:', all(('lora_A' in k) or ('lora_B' in k) for k in w), ')')
print('TRAINABLE PARAMS:', f'{n:,}', '| limit', f'{PARAM_LIMIT:,}', '| within limit:', n <= PARAM_LIMIT)
print('adapter sha256  :', sha256('final_adapter/adapter_model.safetensors'))""")

md("""## 2. Validation accuracy (300 questions, greedy, at most 128 new tokens)
The difficulty of each question is read from `data/validation.csv` when it is present. Otherwise it is
recovered from the expression pattern, which matches the official labels exactly (easy: a±b; medium: a*b, a+b*c; hard: (a-b)*c, a*b-c).""")
code("""val = jl('results/outputs/sub6_val.jsonl')
def difficulty(q):
    s = re.sub(r'\\d+', 'n', q)
    return {'n + n': 'easy', 'n - n': 'easy', 'n * n': 'medium', 'n + n * n': 'medium'}.get(s, 'hard')
try:
    lab = pd.read_csv('data/validation.csv').set_index('id')['difficulty'].to_dict()
except FileNotFoundError:
    lab = {r['id']: difficulty(r['question']) for r in val}
df = pd.DataFrame([{'id': r['id'], 'difficulty': lab[r['id']], 'answer': r['answer'],
                    'pred': parse_answer(r['output']), 'well_formatted': is_well_formatted(r['output'])} for r in val])
df['correct'] = df['pred'] == df['answer']
print(f"VALIDATION ACCURACY: overall {df.correct.mean():.4f} ({df.correct.sum()}/{len(df)})")
print(df.groupby('difficulty').correct.agg(['sum', 'count', 'mean']).rename(columns={'sum': 'correct', 'mean': 'accuracy'}))
print('re-parsed preds equal stored preds:', all(p == r['pred'] for p, r in zip(df.pred, val)))
print('every completion ends with a FINAL line:', df.well_formatted.all())""")

md("## 3. Submission checks")
code("""sub = pd.read_csv('submission_v6.csv')
test = jl('results/outputs/sub6_test.jsonl')
rebuilt = 'id,answer\\n' + ''.join(f"{r['id']},{parse_answer(r['output'])}\\n" for r in test)
print('columns              :', list(sub.columns), '| rows', len(sub), '| unique ids', sub.id.nunique())
print('ids in test order    :', list(sub.id) == [f'test_{i:04d}' for i in range(600)])
print('rebuilt from outputs :', rebuilt.encode() == open('submission_v6.csv', 'rb').read())
print('submission sha256    :', sha256('submission_v6.csv'))
print('GPU replay sha256    :', sha256('results/replay/submission_v6_replay.csv'))
rep = jl('results/replay/sub6_test_replay.jsonl')
print('replay completions identical:', sum(a['output'] == b['output'] for a, b in zip(test, rep)), '/ 600')
markers = [r['output'].count('FINAL:') for r in test + val]
print('completions with exactly one FINAL marker:', sum(m == 1 for m in markers), '/', len(markers))""")

md("## 4. Baselines, SFT-only result and GRPO contribution (from run logs)")
code("""def best(run):
    L = json.load(open(f'results/run_logs/{run}.json'))
    v = [r for r in L['log'] if 'val' in r]
    b = max(v, key=lambda r: r['val']['overall'])
    return v[0]['val'], b, L
rows = []
for name, run in [('Supplied-style GRPO baseline (r8 q,v; G=4; 64 tok)', 'baseline'),
                  ('V6 SFT only (strict split traces)', 'B_sft'),
                  ('V6 final: SFT + GRPO (hard x3)', 'B_grpo')]:
    first, b, L = best(run)
    rows.append({'model': name, 'step/epoch': b.get('step', b.get('epoch')),
                 'overall': round(b['val']['overall'], 4), 'easy': b['val']['easy'],
                 'medium': b['val']['medium'], 'hard': b['val']['hard']})
for name, f in [('Frozen base, prompt v1', 'base_val_prompt_v1'), ('Frozen base, prompt v2', 'base_val'),
                ('Frozen base, prompt v3', 'base_val_v3'), ('Frozen base, prompt v4 (final prompt)', 'base_val_v4')]:
    o = jl(f'results/outputs/{f}.jsonl')
    d = pd.DataFrame([{'d': lab.get(r['id'], difficulty(r['question'])), 'c': r['pred'] == r['answer']} for r in o])
    rows.insert(0 if 'v1' in name else len(rows) - 3, {'model': name, 'step/epoch': '-', 'overall': round(d.c.mean(), 4),
                **{k: round(d[d.d == k].c.mean(), 2) for k in ['easy', 'medium', 'hard']}})
pd.DataFrame(rows)""")

md("## 5. Training reward and validation during GRPO")
code("""runs = {'baseline': 'Supplied-style baseline', 'grpo_sft': 'v1: rejection-SFT start',
        'grpo_ei1b': 'v4: expert-iteration start', 'B_grpo': 'selected v6'}
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for run, label in runs.items():
    L = json.load(open(f'results/run_logs/{run}.json'))['log']
    r = [x['reward'] for x in L if 'reward' in x]
    blocks = [(i + len(r[i:i + 10]), sum(r[i:i + 10]) / len(r[i:i + 10])) for i in range(0, len(r), 10)]
    v = [(x['step'], 100 * x['val']['overall']) for x in L if 'val' in x]
    kw = dict(lw=2.4, color='#087681') if run == 'B_grpo' else dict(lw=1.2, alpha=.6)
    ax[0].plot(*zip(*blocks), marker='o', ms=3, label=label, **kw)
    ax[1].plot(*zip(*v), marker='o', ms=3, label=label, **kw)
ax[0].set(title='Mean training reward (10-step blocks)', xlabel='GRPO step', ylabel='reward')
ax[1].set(title='Validation accuracy (%)', xlabel='GRPO step', ylim=(60, 100.5))
ax[1].legend(loc='lower right', fontsize=8)
for a in ax: a.grid(alpha=.3)
plt.tight_layout(); plt.savefig('figures/v6-training.png', dpi=150); plt.show()""")

md("## 6. Representative successes and failures (validation)")
code("""for r in val:
    if r['id'] in ('validation_0003', 'validation_0095', 'validation_0108'):
        tag = 'SUCCESS' if r['pred'] == r['answer'] else 'FAILURE'
        print(f"[{tag}] {r['id']}  {r['question']}  answer {r['answer']}  pred {r['pred']}")
        print('   ' + r['output'].replace('\\n', '\\n   ') + '\\n')""")

nb.cells = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, 'results_v6.ipynb')
print('wrote results_v6.ipynb')
