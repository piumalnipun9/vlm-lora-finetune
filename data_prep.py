"""Build the object-description dataset from the Describe Anything (DAM) data.

Source : nvidia/describe-anything-dataset, LVIS subset
         (COCO train2017 images, LVIS instance masks, one detailed
          object-only caption per mask; NVIDIA non-commercial licence)
Output : <out>/images/<img_id>.jpg
         <out>/train.jsonl, <out>/test.jsonl   (one object per image)

Selection
  * a seeded random subset of image shards (300 images / ~51 MB each)
  * candidate objects: caption 8..90 words, mask area >= 1 % of the image
  * size bucket from mask area / image area:
        small < 5 %   medium 5-20 %   large >= 20 %
  * test  : size-balanced (~1/3 per bucket)
  * train : one random candidate per remaining image (natural distribution)
  * every image is used at most once, so train/test images are disjoint

Usage (Colab):
  python data_prep.py --out /content/drive/MyDrive/lora_p1/data
"""
from __future__ import annotations

import argparse
import json
import random
import tarfile
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

BASE = "https://huggingface.co/datasets/nvidia/describe-anything-dataset/resolve/main/LVIS"
BUCKETS = ("small", "medium", "large")


def download(url: str, dst: Path, retries: int = 4) -> Path:
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "dataset-download"})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            tmp.rename(dst)
            return dst
        except Exception as e:  # network hiccup: back off and retry
            print(f"  download failed ({e}); retry {attempt + 1}/{retries}")
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"could not download {url}")


def rle_area(rle: dict) -> int:
    """Mask pixel count straight from compressed RLE (no full decode)."""
    from designs import _rle_string_to_counts
    counts = rle["counts"]
    if isinstance(counts, str):
        counts = _rle_string_to_counts(counts)
    return int(sum(counts[1::2]))


def bucket_of(frac: float) -> str:
    return "small" if frac < 0.05 else "medium" if frac < 0.20 else "large"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=None, help="where shards/annotations go (default <out>/_cache)")
    ap.add_argument("--ann-path", default=None, help="use an already-downloaded annotations.json")
    ap.add_argument("--n-shards", type=int, default=14)
    ap.add_argument("--train-size", type=int, default=3000)
    ap.add_argument("--test-size", type=int, default=500)
    ap.add_argument("--min-words", type=int, default=8)
    ap.add_argument("--max-words", type=int, default=90)
    ap.add_argument("--min-area", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep-tars", action="store_true")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out)
    cache = Path(args.cache) if args.cache else out / "_cache"
    (out / "images").mkdir(parents=True, exist_ok=True)

    # 1. annotations ---------------------------------------------------------
    ann_path = Path(args.ann_path) if args.ann_path else download(
        f"{BASE}/annotations.json", cache / "annotations.json")
    print("loading annotations ...")
    ann = json.load(open(ann_path))
    shards_all = sorted({o["tar_file"] for objs in ann.values() for o in objs})
    shards = sorted(rng.sample(shards_all, min(args.n_shards, len(shards_all))))
    print(f"{len(ann)} images in {len(shards_all)} shards; using {len(shards)}: {shards}")

    # 2. candidate objects per image ----------------------------------------
    shard_set = set(shards)
    cands: dict[str, list[dict]] = {}
    for img_id, objs in ann.items():
        keep = []
        for o in objs:
            if o["tar_file"] not in shard_set:
                continue
            n_words = len(o["caption"].split())
            if not (args.min_words <= n_words <= args.max_words):
                continue
            h, w = o["mask_rle"]["size"]
            frac = rle_area(o["mask_rle"]) / (h * w)
            if frac < args.min_area:
                continue
            keep.append({
                "img_id": img_id, "ann_id": o["ann_id"], "tar_file": o["tar_file"],
                "category": o["category"], "caption": o["caption"].strip(),
                "mask_rle": o["mask_rle"], "area_frac": round(frac, 5),
                "size_bucket": bucket_of(frac), "n_objects_in_image": len(objs),
            })
        if keep:
            cands[img_id] = keep
    del ann
    img_ids = sorted(cands)
    rng.shuffle(img_ids)
    print(f"{len(img_ids)} images with >=1 candidate")

    # 3. size-balanced test split, then train --------------------------------
    per_bucket = {b: args.test_size // 3 for b in BUCKETS}
    per_bucket["small"] += args.test_size - sum(per_bucket.values())
    test, used = [], set()
    for b in sorted(BUCKETS, key=lambda b: sum(any(c["size_bucket"] == b for c in cands[i]) for i in img_ids)):
        for i in img_ids:  # rarest bucket first so it isn't starved
            if per_bucket[b] == 0:
                break
            if i in used:
                continue
            opts = [c for c in cands[i] if c["size_bucket"] == b]
            if opts:
                test.append(rng.choice(opts))
                used.add(i)
                per_bucket[b] -= 1
    train = [rng.choice(cands[i]) for i in img_ids if i not in used][: args.train_size]
    if len(train) < args.train_size:
        print(f"WARNING: only {len(train)} train examples; raise --n-shards")

    # 4. extract only the images we need -------------------------------------
    need: dict[str, set[str]] = defaultdict(set)
    for ex in train + test:
        need[ex["tar_file"]].add(f"{ex['img_id']}.jpg")
    for k, shard in enumerate(sorted(need), 1):
        todo = {n for n in need[shard] if not (out / "images" / n).exists()}
        if not todo:
            continue
        print(f"[{k}/{len(need)}] {shard}: {len(todo)} images")
        tar_path = download(f"{BASE}/images/{shard}", cache / shard)
        with tarfile.open(tar_path) as tf:
            for m in tf:
                name = Path(m.name).name  # never trust paths inside the archive
                if m.isfile() and name in todo:
                    (out / "images" / name).write_bytes(tf.extractfile(m).read())
        if not args.keep_tars:
            tar_path.unlink()

    # 5. write splits ---------------------------------------------------------
    for split, rows in (("train", train), ("test", test)):
        with open(out / f"{split}.jsonl", "w") as f:
            for r in rows:
                r = {k: v for k, v in r.items() if k != "tar_file"}
                r["image"] = f"images/{r['img_id']}.jpg"
                r["split"] = split
                f.write(json.dumps(r) + "\n")
        print(f"{split}: {len(rows)}  buckets={dict(Counter(r['size_bucket'] for r in rows))}"
              f"  categories={len({r['category'] for r in rows})}")
    json.dump(vars(args), open(out / "prep_config.json", "w"), indent=2)


if __name__ == "__main__":
    main()
