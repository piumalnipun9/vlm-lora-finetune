"""Generate descriptions on the test split and score them.

  # zero-shot (untouched model, image only)
  python evaluate.py --data DATA --design B --out RESULTS/zeroshot_B
  # zero-shot with a text prompt (is a prompt alone enough?)
  python evaluate.py --data DATA --design B --prompt "Describe the highlighted object." --out ...
  # finetuned run (LoRA/DoRA adapter or full model, read from run_config.json)
  python evaluate.py --data DATA --design B --run RUNS/B_dora_r8 --out RESULTS/B_dora_r8
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from common import MODEL_ID, ObjectDescDataset, generate, load_model, load_processor
from metrics import evaluate_predictions, extract_name


def load_for_eval(run: str | None, model_id: str):
    if run is None:
        return load_model(model_id, torch.float16), load_processor(model_id)
    run = Path(run)
    cfg = json.load(open(run / "run_config.json"))
    model_id = cfg.get("model_id", model_id)
    if cfg["method"] == "full":
        return load_model(str(run / "final"), torch.float16), load_processor(model_id)
    from peft import PeftModel
    base = load_model(model_id, torch.float16)
    model = PeftModel.from_pretrained(base, str(run / "final")).merge_and_unload()
    return model, load_processor(model_id)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--design", choices=list("ABCD"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", default=None, help="training run dir; omit for zero-shot")
    ap.add_argument("--prompt", default=None, help="default: the prompt used in training ('' = none)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--model-id", default=MODEL_ID)
    args = ap.parse_args()

    prompt = args.prompt
    if prompt is None:
        prompt = json.load(open(Path(args.run) / "run_config.json")).get("prompt", "") if args.run else ""

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model, processor = load_for_eval(args.run, args.model_id)
    model.eval()
    ds = ObjectDescDataset(args.data, args.split, args.design, args.limit)

    rows, t0 = [], time.time()
    for s in range(0, len(ds), args.bs):
        items = [ds[i] for i in range(s, min(s + args.bs, len(ds)))]
        preds = generate(model, processor, [it["images"] for it in items], prompt, args.max_new_tokens)
        for it, p in zip(items, preds):
            r = it["row"]
            rows.append({"img_id": r["img_id"], "ann_id": r["ann_id"], "category": r["category"],
                         "size_bucket": r["size_bucket"], "area_frac": r["area_frac"],
                         "caption": r["caption"], "prediction": p, "pred_name": extract_name(p)})
        print(f"\r{len(rows)}/{len(ds)}  ({time.time() - t0:.0f}s)", end="", flush=True)
    print()

    metrics = evaluate_predictions(rows)
    metrics["config"] = {**vars(args), "prompt": prompt, "minutes": round((time.time() - t0) / 60, 1)}
    with open(out / "predictions.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    json.dump(metrics, open(out / "metrics.json", "w"), indent=2)

    print(f"{'bucket':<8} {'n':>4} {'hit':>6} {'name_hit':>8} {'CIDEr':>6} {'BLEU4':>6} {'ROUGE':>6} {'words':>6}")
    for b in ("all", "small", "medium", "large"):
        m = metrics.get(b) or {}
        if m:
            print(f"{b:<8} {m['n']:>4} {m['hit_rate']:>6.3f} {m['name_hit_rate']:>8.3f} "
                  f"{m.get('CIDEr', float('nan')):>6.3f} {m.get('BLEU4', float('nan')):>6.3f} "
                  f"{m.get('ROUGE_L', float('nan')):>6.3f} {m['mean_words']:>6.1f}")
    for r in rows[:3]:
        print(f"\n[{r['category']}] pred: {r['prediction'][:200]}\n  ref: {r['caption'][:200]}")


if __name__ == "__main__":
    main()
