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

Magnitude–direction coupling (mean within-step correlation of ΔD and ΔM over layers of each type):
LoRA 0.49–0.71 (vision), DoRA 0.15–0.60, full finetuning 0.17–0.19. DoRA is less coupled than LoRA in
all 12 paired comparisons, and on design B matches full finetuning.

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
| `pipeline.ipynb` | end-to-end notebook (built by `make_nb.py`) |
| `results/`, `runs/` | metrics, predictions, training logs (weights are not tracked) |

```bash
python data_prep.py --out data --cache cache
python train.py --data data --design C --method dora --out runs/C_dora_r8
python evaluate.py --data data --design C --run runs/C_dora_r8 --out results/C_dora_r8
```

fp16 throughout (runs on a T4 / Turing GPU; no bf16).
