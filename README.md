# object-describer

Finetune a small vision-language model (SmolVLM-500M) to describe **one marked object** in an image —
not the whole scene — with no text prompt at all. The longer-term aim is to generate descriptive
object names for scene graphs built from video frames.

It also tests a claim from the DoRA paper — that DoRA updates weights more like full finetuning than
LoRA does (magnitude and direction changes are decoupled) — and whether that carries over to a
vision encoder.

## How the object is shown to the model

| Design | Input |
|---|---|
| A | segmented crop (object on grey) |
| B | full image, background dimmed |
| C | full image, red outline around the object |
| D | two images: full image + segmented crop |

![designs](preview_designs.jpg)

## Data

Describe Anything (NVIDIA), LVIS subset: COCO images, LVIS masks, object-only captions.
2,968 train objects, 500 test objects (test balanced by object size). Seed 42.
The data is rebuilt deterministically by `data_prep.py` (not stored in the repo; NVIDIA non-commercial licence).

## Results (500 test objects)

"Object named" = the object's category (or its head noun) appears in the description.

| Design | Zero-shot | LoRA r=8 | DoRA r=8 | Small objects (LoRA) |
|---|---|---|---|---|
| A crop | 0.458 | 0.568 | 0.568 | 0.476 |
| B dimmed | 0.486 | 0.596 | 0.596 | 0.554 |
| C outline | 0.476 | **0.618** | **0.616** | **0.607** |
| D two images | 0.520 | 0.604 | 0.602 | 0.536 |

Full finetuning on B: 0.596 / 0.584 (two seeds). LoRA and DoRA tie at rank 4 and rank 8.

LoRA vs DoRA gaps are all within ±0.01, and every 95% paired-bootstrap interval contains zero.

Magnitude–direction coupling is the mean within-step correlation of ΔD and ΔM over layers of each type. In the
vision encoder it is LoRA 0.49–0.71, DoRA 0.15–0.60 and full finetuning 0.17–0.19. DoRA is less coupled than LoRA in
all 12 paired comparisons, and on design B its average matches full finetuning. Layer by layer it does not match:
on vision query/key matrices full finetuning is negative (−0.42, as in the DoRA paper), while DoRA is positive (+0.50).

Why ~0.6 and not higher:
- The reference captions themselves contain the category word only 86% of the time.
- Categories never seen in training score 0.26, against 0.63 for seen ones.
- The 2,968 training objects cover 424 of LVIS's 1,155 categories.

## Files

| File | What |
|---|---|
| `data_prep.py` | download shards + annotations, build size-balanced splits |
| `designs.py` | render designs A–D from image + mask |
| `common.py` | model/processor loading, dataset, collator, generation |
| `train.py` | LoRA / DoRA / full finetuning; logs ΔM, ΔD per layer (`dmdd.jsonl`) |
| `evaluate.py` | generate descriptions, score them |
| `metrics.py` | object hit rate, short-name extraction, CIDEr / BLEU / ROUGE |
| `run_queue.py` | resumable queue of train + eval jobs |
| `analysis.py` | results table, paired bootstrap gaps, ΔD–ΔM coupling, accuracy-ceiling checks |
| `smolvlm/` | editable copy of the SmolVLM model code (transformers 5.22.1), not used by default |
| `pipeline.ipynb` | **all code + every experiment in one notebook** (built by `make_nb.py`) |
| `results/`, `runs/` | metrics, predictions, training logs (weights are not tracked) |

```bash
python data_prep.py --out data --cache cache
python train.py --data data --design C --method dora --out runs/C_dora_r8
python evaluate.py --data data --design C --run runs/C_dora_r8 --out results/C_dora_r8
```

fp16 throughout (runs on a T4 / Turing GPU; no bf16). Pinned: transformers 5.22.1, peft 0.21.2, accelerate 1.16.0.

`pipeline.ipynb` was tested on a free Colab T4 (torch 2.14.1): it rebuilt the data, reran zero-shot C (0.476, identical)
and retrained LoRA C r8 in 20 minutes (0.620 vs 0.618). The other runs were loaded from `results/` and `runs/`.

## Changing the architecture

`smolvlm/modeling_smolvlm.py` is the full model:
- `SmolVLMVisionTransformer` is the SigLIP encoder.
- `SmolVLMConnector` does pixel shuffle and projection.
- `SmolVLMModel.inputs_merger` places image features into the text sequence.

`load_model(local=True)` builds from this copy (the default is the stock transformers model, which the notebook uses). It gives logits identical to the stock model
(max difference 0.0), and the pretrained weights load as long as parameter names are kept. New modules, such as
a mask embedding, start from their own initialisation.

## Dataset size

| Subset | Images | Size |
|---|---|---|
| this repo: 14 LVIS shards | 3,468 objects | ~0.7 GB |
| full LVIS subset | 90,613 images, 373,551 objects, 1,155 categories | 15.6 GB |
| whole Describe Anything set (LVIS, COCO-Stuff, Mapillary, OpenImages, PACO, SAM, SA-V) | — | ~471 GB |

`data_prep.py --n-shards 305 --train-size 90000` builds from all LVIS shards (one object per image, as now).
