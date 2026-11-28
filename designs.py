"""Mask decoding and the four input designs (A/B/C/D) for object description.

A  segmented  : crop to the object's box (+pad), background replaced by grey
B  dimmed     : full image, everything outside the object darkened
C  outline    : full image, red contour drawn around the object
D  two images : [full image (context), segmented crop (detail)]

Every design returns a list of PIL images (length 1, or 2 for D) so the
training/eval code can treat them uniformly.
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage

DESIGNS = ("A", "B", "C", "D")
GREY = (128, 128, 128)


# --------------------------------------------------------------------------
# COCO compressed-RLE decoding (pure numpy, same output as pycocotools)
# --------------------------------------------------------------------------
def _rle_string_to_counts(s: str) -> list[int]:
    counts, p = [], 0
    while p < len(s):
        x, k, more = 0, 0, True
        while more:
            c = ord(s[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(counts) > 2:
            x += counts[-2]
        counts.append(x)
    return counts


def decode_rle(rle: dict) -> np.ndarray:
    """COCO RLE {'size': [h, w], 'counts': str | list} -> bool mask (h, w)."""
    h, w = rle["size"]
    counts = rle["counts"]
    if isinstance(counts, str):
        counts = _rle_string_to_counts(counts)
    flat = np.zeros(h * w, dtype=bool)
    pos, val = 0, False
    for c in counts:
        if val:
            flat[pos:pos + c] = True
        pos += c
        val = not val
    return flat.reshape(w, h).T  # COCO RLE is column-major


def mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Tight box (x0, y0, x1, y1), x1/y1 exclusive."""
    ys, xs = np.where(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _resize_long(img: Image.Image, long_side: int) -> Image.Image:
    w, h = img.size
    s = long_side / max(w, h)
    if abs(s - 1) < 1e-3:
        return img
    return img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)


def _padded_box(mask: np.ndarray, pad: float, min_side: int = 32):
    h, w = mask.shape
    x0, y0, x1, y1 = mask_bbox(mask)
    bw, bh = x1 - x0, y1 - y0
    px = max(pad * bw, (min_side - bw) / 2, 0)
    py = max(pad * bh, (min_side - bh) / 2, 0)
    return (max(0, int(x0 - px)), max(0, int(y0 - py)),
            min(w, int(np.ceil(x1 + px))), min(h, int(np.ceil(y1 + py))))


# --------------------------------------------------------------------------
# The four designs
# --------------------------------------------------------------------------
def design_a(img: np.ndarray, mask: np.ndarray, pad: float = 0.10) -> Image.Image:
    """Segmented crop: object only, background grey, object fills the frame."""
    out = img.copy()
    out[~mask] = GREY
    x0, y0, x1, y1 = _padded_box(mask, pad)
    return Image.fromarray(out[y0:y1, x0:x1])


def design_b(img: np.ndarray, mask: np.ndarray, dim: float = 0.35) -> Image.Image:
    """Dimmed background: context and scale kept, object stands out."""
    out = img.astype(np.float32)
    out[~mask] *= dim
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


def design_c(img: np.ndarray, mask: np.ndarray, color=(255, 0, 0),
             thickness: int | None = None) -> Image.Image:
    """Red contour drawn just outside the object; object pixels untouched."""
    h, w = mask.shape
    t = thickness or max(2, round(0.006 * max(h, w)))
    ring = ndimage.binary_dilation(mask, iterations=t) & ~mask
    out = img.copy()
    out[ring] = color
    return Image.fromarray(out)


def render(design: str, image: Image.Image, mask: np.ndarray,
           long_side: int = 512) -> list[Image.Image]:
    """Return the list of PIL images the model sees for this design."""
    img = np.asarray(image.convert("RGB"))
    if mask.shape != img.shape[:2]:
        raise ValueError(f"mask {mask.shape} != image {img.shape[:2]}")
    if design == "A":
        imgs = [design_a(img, mask)]
    elif design == "B":
        imgs = [design_b(img, mask)]
    elif design == "C":
        imgs = [design_c(img, mask)]
    elif design == "D":
        imgs = [Image.fromarray(img), design_a(img, mask)]
    else:
        raise ValueError(f"unknown design {design!r}, expected one of {DESIGNS}")
    return [_resize_long(i, long_side) for i in imgs]
