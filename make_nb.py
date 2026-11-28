import json
import sys

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": s.strip("\n")})


md("""
# Object describer — LoRA vs DoRA vs full finetuning on SmolVLM-500M

**Task:** given an image + one object's mask (rendered as design A/B/C/D), the model writes a
description of *only that object*. No text prompt, no system prompt — the image alone.

| Design | Model sees |
|---|---|
| A | segmented crop (object on grey) |
| B | full image, background dimmed |
| C | full image, red outline around object |
| D | two images: full image + segmented crop |

**Data:** Describe Anything (NVIDIA) LVIS subset — 3000 train / 500 test objects (test balanced by size).
**Seed:** 42 everywhere. **Precision:** fp16 (T4).

Before running: upload this repo to Google Drive at `MyDrive/object-describer/code/`.
""")

md("## 0. Setup")
code("""
from google.colab import drive
drive.mount('/content/drive')

ROOT     = '/content/drive/MyDrive/object-describer'
CODE     = f'{ROOT}/code'
DATA     = '/content/data'            # images on local disk (fast); splits copied to Drive too
RUNS     = f'{ROOT}/runs'
RESULTS  = f'{ROOT}/results'
import os; [os.makedirs(p, exist_ok=True) for p in (RUNS, RESULTS)]
""")
code("""
!pip install -q peft pycocoevalcap
!pip uninstall -y -q torchao   # Colab's old torchao breaks recent peft; we don't use it
!nvidia-smi --query-gpu=name,memory.total --format=csv
import torch, transformers, peft, sys
print('torch', torch.__version__, '| transformers', transformers.__version__, '| peft', peft.__version__)
sys.path.insert(0, CODE); os.chdir(CODE)
""")

md("""
## 1. Build the dataset
Downloads ~14 image shards (~700 MB) + the LVIS annotation file (~340 MB). About 5–10 min.
The image folder lives on the Colab disk; if the session resets, re-running this cell is enough
(the selection is deterministic with seed 42).
""")
code("""
if not os.path.exists(f'{DATA}/test.jsonl'):
    !python data_prep.py --out {DATA} --cache /content/cache
!cp {DATA}/train.jsonl {DATA}/test.jsonl {DATA}/prep_config.json {ROOT}/ 2>/dev/null; ls {DATA} | head
""")
code("""
!python preview_designs.py --data {DATA} --n 3 --out /content/preview.jpg
from IPython.display import Image as Show; Show('/content/preview.jpg')
""")

md("## 2. Model check: size rule (≤ 500M) and a 1-minute smoke test")
code("""
from common import load_model, count_params
m = load_model(); print(count_params(m)); del m; torch.cuda.empty_cache()
""")
code("""
# tiny run to catch errors before spending GPU time (deleted afterwards)
!python train.py --data {DATA} --design D --method dora --limit 32 --epochs 1 --out /content/smoke
!python evaluate.py --data {DATA} --design D --run /content/smoke --limit 16 --out /content/smoke_eval
!rm -rf /content/smoke /content/smoke_eval
""")

md("""
## 3. Zero-shot baselines
* image only (the setting we finetune for) — expected to be poor: the model was never told what to do
* with a text prompt — answers "would a prompt alone be enough?"
""")
code("""
PROMPTS = {'A': 'Describe this object.',
           'B': 'Describe the object that is not dimmed.',
           'C': 'Describe the object inside the red outline.',
           'D': 'The second image shows an object from the first image. Describe that object.'}
for d in 'ABCD':
    if not os.path.exists(f'{RESULTS}/zeroshot_{d}/metrics.json'):
        !python evaluate.py --data {DATA} --design {d} --out {RESULTS}/zeroshot_{d}
    if not os.path.exists(f'{RESULTS}/zeroshot_prompt_{d}/metrics.json'):
        !python evaluate.py --data {DATA} --design {d} --prompt "{PROMPTS[d]}" --out {RESULTS}/zeroshot_prompt_{d}
""")

md("""
## 4. Finetuning runs
Each run: ~375 optimizer steps (3000 ex × 2 epochs / batch 16). Runs already finished on Drive are skipped,
so after a disconnect just re-run this cell. LoRA/DoRA runs resume from their last checkpoint.

Order: the core comparison (design B, LoRA vs DoRA vs full) first, then the other designs.
""")
code("""
RUN_LIST = [
    # (design, method, rank)
    ('B', 'lora', 8), ('B', 'dora', 8), ('B', 'full', 0),
    ('A', 'lora', 8), ('A', 'dora', 8),
    ('C', 'lora', 8), ('C', 'dora', 8),
    ('D', 'lora', 8), ('D', 'dora', 8),
]
def run_name(d, m, r): return f'{d}_{m}' + (f'_r{r}' if m != 'full' else '')

for d, m, r in RUN_LIST:
    name = run_name(d, m, r)
    if not os.path.exists(f'{RUNS}/{name}/final'):
        extra = '--grad-ckpt' if m == 'full' else f'--rank {r}'
        !python train.py --data {DATA} --design {d} --method {m} {extra} --out {RUNS}/{name}
    if not os.path.exists(f'{RESULTS}/{name}/metrics.json'):
        !python evaluate.py --data {DATA} --design {d} --run {RUNS}/{name} --out {RESULTS}/{name}
""")

md("## 5. Results table")
code("""
import json, glob, pandas as pd
rows = []
for f in sorted(glob.glob(f'{RESULTS}/*/metrics.json')):
    m = json.load(open(f)); name = f.split('/')[-2]
    row = {'run': name}
    for b in ('all', 'small', 'medium', 'large'):
        if b in m and m[b]:
            row[f'hit_{b}'] = m[b]['hit_rate']
    a = m['all']
    row.update(name_hit=a['name_hit_rate'], CIDEr=a.get('CIDEr'), BLEU4=a.get('BLEU4'),
               ROUGE_L=a.get('ROUGE_L'), words=a['mean_words'], empty=a['empty_rate'])
    rows.append(row)
res = pd.DataFrame(rows).set_index('run').round(3)
res.to_csv(f'{ROOT}/results_table.csv'); res
""")

md("""
## 6. DoRA claim: magnitude vs direction updates
For every tracked layer: ΔD (x) vs ΔM (y) over training. The paper's claim: LoRA → positive correlation,
full FT and DoRA → negative. We also split by **vision encoder / text decoder / connector**.
""")
code("""
import matplotlib.pyplot as plt, numpy as np
def load_dmdd(name):
    df = pd.read_json(f'{RUNS}/{name}/dmdd.jsonl', lines=True)
    return df[df.step > 0]

runs = {'Full FT': 'B_full', 'LoRA': 'B_lora_r8', 'DoRA': 'B_dora_r8'}
parts = ['vision', 'text']
fig, ax = plt.subplots(len(parts), len(runs), figsize=(4.2 * len(runs), 3.6 * len(parts)), squeeze=False)
summary = []
for j, (label, name) in enumerate(runs.items()):
    if not os.path.exists(f'{RUNS}/{name}/dmdd.jsonl'): continue
    df = load_dmdd(name)
    for i, part in enumerate(parts):
        sub = df[df.part == part]
        a = ax[i, j]
        sc = a.scatter(sub.dD, sub.dM, c=sub.step, s=6, cmap='viridis')
        r = np.corrcoef(sub.dD, sub.dM)[0, 1]
        a.set_title(f'{label} — {part}  (r = {r:+.2f})'); a.set_xlabel('ΔD'); a.set_ylabel('ΔM')
        summary.append({'method': label, 'part': part, 'pearson_r': r})
        # per-step correlation (closer to the paper: one point per layer at a given step)
        for st, g in sub.groupby('step'):
            summary.append({'method': label, 'part': part, 'step': st,
                            'pearson_r_step': np.corrcoef(g.dD, g.dM)[0, 1]})
fig.colorbar(sc, ax=ax, label='step'); plt.savefig(f'{ROOT}/dmdd_B.png', dpi=150, bbox_inches='tight'); plt.show()
corr = pd.DataFrame(summary)
corr[corr.step.isna()][['method', 'part', 'pearson_r']].round(3)
""")
code("""
# correlation at each logged step, per method and part
corr.dropna(subset=['step']).pivot_table(index='step', columns=['method', 'part'], values='pearson_r_step').round(2)
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open(sys.argv[1], "w"), indent=1)
print("wrote", sys.argv[1])
