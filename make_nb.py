"""Builds pipeline.ipynb: every source file of the repo as a %%writefile cell, then the full experiment.

  python make_nb.py            # -> pipeline.ipynb

Running the notebook top to bottom rewrites the code, rebuilds the data (seed 42), runs every experiment
and prints the tables in the write-up. Finished runs are skipped, so it can be resumed.
"""
import json
from pathlib import Path

SOURCES = ["designs.py", "data_prep.py", "common.py", "metrics.py", "train.py", "evaluate.py",
           "preview_designs.py", "run_queue.py", "analysis.py",
           "smolvlm/__init__.py", "smolvlm/configuration_smolvlm.py", "smolvlm/modeling_smolvlm.py",
           "smolvlm/processing_smolvlm.py"]
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s, hide=False):
    meta = {"cellView": "form", "jupyter": {"source_hidden": True}} if hide else {}
    cells.append({"cell_type": "code", "metadata": meta, "execution_count": None, "outputs": [],
                  "source": s.strip("\n")})


md("""
# Object describer: LoRA vs DoRA vs full finetuning on SmolVLM-500M

Given an image and one object's mask, the model writes a description of **only that object**, with no
text prompt. The mask is shown to the model in one of four ways:

| Design | Model sees |
|---|---|
| A | segmented crop (object on grey) |
| B | full image, background dimmed |
| C | full image, red outline around the object |
| D | two images: full image + segmented crop |

The runs also test the DoRA paper's claim that DoRA's magnitude and direction updates are decoupled, like
full finetuning and unlike LoRA, here in a vision encoder.

**Everything is in this notebook.** Section 1 writes all source files (including an editable copy of the
SmolVLM model code in `smolvlm/`), so the notebook alone reproduces the results.
Data: Describe Anything (NVIDIA, LVIS subset), 2,968 train / 500 test objects, seed 42. fp16 (T4 or any
Turing GPU or newer). Full run: about 5 GPU-hours on a 16 GB card.
""")

md("## 0. Setup")
code("""
import os, sys
IN_COLAB = 'google.colab' in sys.modules
USE_DRIVE = False          # True on Colab: keep data, runs and results on Google Drive across sessions
if IN_COLAB and USE_DRIVE:
    from google.colab import drive; drive.mount('/content/drive')
    ROOT = '/content/drive/MyDrive/object-describer'
elif IN_COLAB:
    ROOT = '/content/object-describer'
else:
    ROOT = os.getcwd()     # run locally from the repo folder
os.makedirs(f'{ROOT}/smolvlm', exist_ok=True)
os.chdir(ROOT); sys.path.insert(0, ROOT)
DATA, RUNS, RESULTS = 'data', 'runs', 'results'   # relative to ROOT
""")
code("""
# versions the reported results were produced with (installed only if missing)
import importlib.metadata as md
def _v(p):
    try: return md.version(p)
    except md.PackageNotFoundError: return None
if (_v('transformers'), _v('peft'), _v('accelerate'), _v('pycocoevalcap')) != ('5.22.1', '0.21.2', '1.16.0', '1.2'):
    !pip install -q transformers==5.22.1 peft==0.21.2 accelerate==1.16.0 pycocoevalcap==1.2 pandas matplotlib
    !pip uninstall -y -q torchao   # an old torchao (Colab) breaks recent peft; it is not used here
import warnings; warnings.filterwarnings('ignore', message='IProgress not found')
import torch, transformers, peft
transformers.logging.set_verbosity_error(); transformers.logging.disable_progress_bar()
print('torch', torch.__version__, '| transformers', transformers.__version__, '| peft', peft.__version__)
!nvidia-smi --query-gpu=name,memory.total --format=csv
""")

md("""
## 1. Source code
Each cell writes one file. `smolvlm/modeling_smolvlm.py` is the model itself (copied from transformers
5.22.1); `common.load_model()` builds the model from this copy, so editing it changes the architecture.
The pretrained weights load into it as long as parameter names stay the same.
""")
for src in SOURCES:
    body = Path(src).read_text().rstrip("\n")
    md(f"### `{src}`")
    code(f"%%writefile {src}\n{body}", hide=src.startswith("smolvlm/"))

md("""
### Check: the local model copy gives the same outputs as the stock transformers model
""")
code("""
import importlib, common; importlib.reload(common)
from PIL import Image
proc = common.load_processor()
x = proc(text=[common.build_prompt(proc, 1)], images=[[Image.new('RGB', (512, 384), (120, 60, 30))]],
         return_tensors='pt').to('cuda')
outs = []
for local in (True, False):
    m = common.load_model(local=local).eval()
    with torch.no_grad(): outs.append(m(**x).logits.float().cpu())
    print(type(m).__module__, common.count_params(m)); del m; torch.cuda.empty_cache()
print('max |difference| in logits:', (outs[0] - outs[1]).abs().max().item())
""")

md("""
## 2. Dataset
Downloads 14 of the 305 LVIS image shards (~700 MB) and the annotation file (~340 MB), then picks
objects deterministically (seed 42). About 5 to 10 minutes.
""")
code("""
if not os.path.exists(f'{DATA}/test.jsonl'):
    !python data_prep.py --out {DATA} --cache cache && rm -rf cache
!python preview_designs.py --data {DATA} --n 3 --out preview_designs.jpg
from IPython.display import Image as Show; Show('preview_designs.jpg')
""")

md("""
## 3. All experiments
Zero-shot (image only, and with a text prompt) for every design, then 14 finetuning runs:

* design B: LoRA, DoRA (rank 8), full finetuning, each with two seeds (42, 7); LoRA and DoRA at rank 4
* designs A, C, D: LoRA and DoRA at rank 8

The queue skips anything already finished, so after a disconnect just run the cell again.
Shared settings: 2 epochs, batch 4 x 4 accumulation, cosine schedule, lr 2e-4 (adapters) / 1e-5 (full),
adapters on q, k, v, o and MLP projections of the vision encoder and the text decoder.
""")
code("""
JOBS = ['zs:A', 'zs:B', 'zs:C', 'zs:D', 'zsp:A', 'zsp:B', 'zsp:C', 'zsp:D',
        'train:B:lora:8', 'train:B:dora:8', 'train:B:full',
        'train:B:lora:8:s7', 'train:B:dora:8:s7', 'train:B:full:s7',
        'train:B:lora:4', 'train:B:dora:4',
        'train:A:lora:8', 'train:A:dora:8', 'train:C:lora:8', 'train:C:dora:8',
        'train:D:lora:8', 'train:D:dora:8']
!python run_queue.py --data {DATA} --runs {RUNS} --results {RESULTS} --jobs {' '.join(JOBS)}
!cat {RUNS}/queue_status.txt
""")
code("""
# finetuned weights are not needed for the analysis; set CLEAN = True to free the disk
CLEAN = False
if CLEAN:
    !rm -rf {RUNS}/*/final/*.safetensors {RUNS}/*/checkpoints
""")

md("## 4. Results")
code("""
import importlib, analysis; importlib.reload(analysis)
from pathlib import Path
import json, pandas as pd; pd.set_option('display.width', 200)
analysis.results_table(Path(RESULTS))
""")
code("""
import matplotlib.pyplot as plt
T = analysis.results_table(Path(RESULTS))
R = pd.DataFrame({name: [T.loc[f'zeroshot_{d}', 'hit_all'], T.loc[f'{d}_lora_r8', 'hit_all'], T.loc[f'{d}_dora_r8', 'hit_all']]
                  for d, name in zip('ABCD', ['A crop', 'B dimmed', 'C outline', 'D two images'])},
                 index=['zero-shot', 'LoRA r8', 'DoRA r8']).T
R.plot.bar(rot=0, figsize=(8, 3.6), ylim=(0.3, 0.7), ylabel='object hit rate', title='Hit rate by design (500 test objects)')
plt.tight_layout(); plt.show()
""")
md("Training loss (caption tokens): design B with two seeds, and every design at rank 8.")
code("""
def loss_curve(run):
    h = pd.DataFrame(json.load(open(f'{RUNS}/{run}/log_history.json')))
    return h[h['loss'].notna()] if 'loss' in h else h.iloc[:0]
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
for run, col in [('B_lora_r8', 'C0'), ('B_dora_r8', 'C1'), ('B_full', 'C2')]:
    for suffix, ls in [('', '-'), ('_s7', '--')]:
        h = loss_curve(run + suffix); ax[0].plot(h.step, h.loss, ls, color=col, label=run + (suffix or '_s42'))
ax[0].set_xlabel('step'); ax[0].set_ylabel('train loss'); ax[0].set_title('Design B (dashed: seed 7)'); ax[0].legend(fontsize=8)
for d, col in zip('ABCD', ['C0', 'C1', 'C2', 'C3']):
    for m, ls in [('lora', '-'), ('dora', '--')]:
        h = loss_curve(f'{d}_{m}_r8'); ax[1].plot(h.step, h.loss, ls, color=col, label=f'{d} {m}')
ax[1].set_xlabel('step'); ax[1].set_title('All designs, rank 8 (solid LoRA, dashed DoRA)'); ax[1].legend(fontsize=8, ncol=2)
plt.tight_layout(); plt.show()
""")
md("Paired differences in hit rate (b − a, same 500 test objects) with 95% bootstrap intervals (5,000 resamples).")
code("""
analysis.gap_table(Path(RESULTS))
""")

md("""
## 5. Magnitude and direction of the weight updates
For each layer W = m * V/||V||. ΔM = mean |m_t - m_0|, ΔD = mean (1 - cos(V_t, V_0)) over output
channels. Statistic: at each logged step, the correlation of ΔD and ΔM across the layers of one type
(q, k, v, ...), averaged over steps and types. High = magnitude and direction move together.
""")
code("""
analysis.coupling_table(Path(RUNS))
""")
code("""
# per layer type in the vision encoder (the paper measured query matrices)
pd.DataFrame({r: analysis.coupling_by_kind(Path(RUNS) / r) for r in ['B_lora_r8', 'B_dora_r8', 'B_full']})
""")
code("""
import matplotlib.pyplot as plt
fig, ax = plt.subplots(2, 3, figsize=(13, 7))
for j, (label, run) in enumerate({'LoRA': 'B_lora_r8', 'DoRA': 'B_dora_r8', 'Full FT': 'B_full'}.items()):
    df = pd.read_json(f'{RUNS}/{run}/dmdd.jsonl', lines=True); df = df[df.step > 0]
    for i, part in enumerate(['vision', 'text']):
        s = df[(df.part == part) & (df.kind == 'q_proj')]
        sc = ax[i, j].scatter(s.dD, s.dM, c=s.step, s=8, cmap='viridis')
        ax[i, j].set_title(f'{label}, {part} q_proj'); ax[i, j].set_xlabel('ΔD'); ax[i, j].set_ylabel('ΔM')
fig.colorbar(sc, ax=ax, label='step'); plt.savefig('dmdd_B.png', dpi=150, bbox_inches='tight'); plt.show()
""")

md("""
## 6. Why the hit rate stops near 0.6
How often the reference caption itself contains the category word, and seen vs unseen categories.
""")
code("""
analysis.ceiling(Path(RESULTS), Path(DATA))
""")
code("""
# examples of misses for the best run
import json
P = [json.loads(l) for l in open(f'{RESULTS}/C_lora_r8/predictions.jsonl')]
from metrics import category_hit
for p in [p for p in P if not category_hit(p['prediction'], p['category'])][:12]:
    print(f"[{p['category']} | {p['size_bucket']}]  {p['prediction'][:110]}")
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open("pipeline.ipynb", "w"), indent=1)
print("wrote pipeline.ipynb with", len(cells), "cells")
