"""Save a grid showing the four input designs for a few examples.

python preview_designs.py --data <data dir> --split test --n 4 --out preview.jpg
"""
import argparse
import json
import random
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw

from designs import DESIGNS, decode_rle, render

CELL = 256


def fit(img: Image.Image, box: int = CELL) -> Image.Image:
    img = img.copy()
    img.thumbnail((box, box))
    canvas = Image.new("RGB", (box, box), "white")
    canvas.paste(img, ((box - img.width) // 2, (box - img.height) // 2))
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="preview.jpg")
    args = ap.parse_args()

    data = Path(args.data)
    rows = [json.loads(l) for l in open(data / f"{args.split}.jsonl")]
    by_bucket = {}
    for r in rows:
        by_bucket.setdefault(r["size_bucket"], []).append(r)
    rng = random.Random(args.seed)
    picks = [rng.choice(by_bucket[b]) for b in ("small", "medium", "large") if b in by_bucket]
    picks += rng.sample(rows, max(0, args.n - len(picks)))
    picks = picks[: args.n]

    cols = ["original", "A segmented", "B dimmed", "C outline", "D[0] context", "D[1] crop"]
    text_h, head_h = 90, 22
    grid = Image.new("RGB", (CELL * len(cols), head_h + len(picks) * (CELL + text_h)), "white")
    d = ImageDraw.Draw(grid)
    for j, c in enumerate(cols):
        d.text((j * CELL + 6, 5), c, fill="black")
    for i, r in enumerate(picks):
        img = Image.open(data / r["image"]).convert("RGB")
        mask = decode_rle(r["mask_rle"])
        cells = [img] + [im for des in DESIGNS for im in render(des, img, mask)]
        y = head_h + i * (CELL + text_h)
        for j, im in enumerate(cells):
            grid.paste(fit(im), (j * CELL, y))
        label = f"[{r['size_bucket']} {r['area_frac']:.1%}] {r['category']}: {r['caption']}"
        d.text((6, y + CELL + 4), "\n".join(textwrap.wrap(label, 200)[:5]), fill="black")
    grid.save(args.out, quality=90)
    print("saved", args.out)


if __name__ == "__main__":
    main()
