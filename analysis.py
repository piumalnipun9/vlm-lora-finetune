"""Tables and statistics used in the write-up (all computed from results/ and runs/).

  python analysis.py --results results --runs runs --data data
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import category_hit


def results_table(results: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(results.glob("*/metrics.json")):
        m = json.load(open(f))
        row = {"run": f.parent.name}
        for b in ("all", "small", "medium", "large"):
            if m.get(b):
                row[f"hit_{b}"] = m[b]["hit_rate"]
        a = m["all"]
        row.update(name_hit=a["name_hit_rate"], CIDEr=a.get("CIDEr"), ROUGE_L=a.get("ROUGE_L"), words=a["mean_words"])
        rows.append(row)
    return pd.DataFrame(rows).set_index("run").round(3)


def coupling(run_dir: Path, parts=("vision", "text")) -> dict:
    """Magnitude-direction coupling of a run.

    At every logged step (> 0) and for every layer type (q/k/v/o/fc1/...), correlate ΔD with ΔM across the
    layers of that type; average those correlations. Positive = magnitude and direction move together
    (LoRA-like), around zero or negative = decoupled (the DoRA paper's full-finetuning pattern).
    """
    df = pd.read_json(run_dir / "dmdd.jsonl", lines=True)
    df = df[df.step > 0]
    out = {}
    for part in parts:
        rs = []
        for (_, _), g in df[df.part == part].groupby(["step", "kind"]):
            if len(g) >= 3 and g.dD.std() > 0 and g.dM.std() > 0:
                rs.append(np.corrcoef(g.dD, g.dM)[0, 1])
        out[part] = round(float(np.mean(rs)), 3) if rs else None
    return out


def coupling_by_kind(run_dir: Path, part="vision") -> pd.Series:
    df = pd.read_json(run_dir / "dmdd.jsonl", lines=True)
    df = df[(df.step > 0) & (df.part == part)]
    return df.groupby("kind").apply(
        lambda k: np.mean([np.corrcoef(g.dD, g.dM)[0, 1] for _, g in k.groupby("step") if g.dD.std() > 0])).round(3)


def coupling_table(runs: Path) -> pd.DataFrame:
    rows = []
    for d in sorted(runs.iterdir()):
        if (d / "dmdd.jsonl").exists():
            rows.append({"run": d.name, **coupling(d)})
    return pd.DataFrame(rows).set_index("run")


def ceiling(results: Path, data: Path, run="C_lora_r8") -> dict:
    """Why the hit rate stops near 0.6: how often the reference caption itself names the category,
    and seen vs unseen categories."""
    train_cats = {json.loads(l)["category"] for l in open(data / "train.jsonl")}
    preds = [json.loads(l) for l in open(results / run / "predictions.jsonl")]
    ref_hit = [category_hit(p["caption"], p["category"]) for p in preds]
    hit = [category_hit(p["prediction"], p["category"]) for p in preds]
    seen = [p["category"] in train_cats for p in preds]
    miss = [i for i, h in enumerate(hit) if not h]
    return {"run": run, "n": len(preds),
            "reference_names_category": round(float(np.mean(ref_hit)), 3),
            "hit_seen_category": round(float(np.mean([h for h, s in zip(hit, seen) if s])), 3),
            "hit_unseen_category": round(float(np.mean([h for h, s in zip(hit, seen) if not s])), 3),
            "n_unseen": int(len(seen) - sum(seen)),
            "misses": len(miss), "misses_where_reference_also_misses": int(sum(not ref_hit[i] for i in miss))}


def hits(results: Path, run: str) -> dict:
    return {(p["img_id"], p["ann_id"]): category_hit(p["prediction"], p["category"])
            for p in map(json.loads, open(results / run / "predictions.jsonl"))}


def paired_gap(results: Path, a: str, b: str, n_boot: int = 5000, seed: int = 0) -> dict:
    """Hit rate of b minus a on the same test objects, with a 95% paired-bootstrap interval."""
    ha, hb = hits(results, a), hits(results, b)
    keys = sorted(ha)
    d = np.array([hb[k] - ha[k] for k in keys], dtype=float)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    return {"gap": round(d.mean(), 3), "lo": round(float(np.percentile(boots, 2.5)), 3),
            "hi": round(float(np.percentile(boots, 97.5)), 3)}


GAPS = [("B_lora_r8", "B_dora_r8"), ("B_lora_r8_s7", "B_dora_r8_s7"), ("B_lora_r4", "B_dora_r4"),
        ("A_lora_r8", "A_dora_r8"), ("C_lora_r8", "C_dora_r8"), ("D_lora_r8", "D_dora_r8"),
        ("B_lora_r8", "B_full"), ("B_lora_r8", "B_lora_r8_s7"), ("A_lora_r8", "C_lora_r8"),
        ("B_lora_r8", "C_lora_r8"), ("zeroshot_C", "C_lora_r8")]


def gap_table(results: Path, pairs=GAPS) -> pd.DataFrame:
    return pd.DataFrame([{"a": a, "b": b, **paired_gap(results, a, b)} for a, b in pairs])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--data", default="data")
    a = ap.parse_args()
    pd.set_option("display.width", 200)
    print(results_table(Path(a.results)), "\n")
    print(coupling_table(Path(a.runs)), "\n")
    print(gap_table(Path(a.results)), "\n")
    if (Path(a.data) / "train.jsonl").exists():
        print(json.dumps(ceiling(Path(a.results), Path(a.data)), indent=2))


if __name__ == "__main__":
    main()
