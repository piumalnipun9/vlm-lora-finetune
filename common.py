"""Model loading, dataset, batching and generation for SmolVLM object description.

Input  : image(s) from one of the designs A/B/C/D, optional text prompt
         (default: NO text at all, image only, no system prompt)
Target : the object's description + <end_of_utterance>
Loss   : only on the target tokens
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from designs import decode_rle, render

MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"
END = "<end_of_utterance>"
IMAGE_SIDE = 512  # one 512px tile per image, no splitting -> 64 visual tokens/image

# LoRA/DoRA targets, by part of the model
_VISION = r"model\.vision_model\.encoder\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|out_proj)|mlp\.(fc1|fc2))"
_TEXT = r"model\.text_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
_CONNECTOR = r"model\.connector\.modality_projection\.proj"
TARGETS = {
    "both": f"({_VISION}|{_TEXT}|{_CONNECTOR})",
    "vision": _VISION,
    "text": _TEXT,
}


def module_part(name: str) -> str:
    """'vision' / 'text' / 'connector' / 'other' for a module name."""
    if re.search(r"vision_model", name):
        return "vision"
    if re.search(r"text_model", name):
        return "text"
    if "connector" in name:
        return "connector"
    return "other"


# --------------------------------------------------------------------------
# Model + processor
# --------------------------------------------------------------------------
def load_processor(model_id: str = MODEL_ID):
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(model_id)
    ip = proc.image_processor
    ip.do_image_splitting = False
    ip.size = {"longest_edge": IMAGE_SIDE}
    if hasattr(ip, "max_image_size"):
        ip.max_image_size = {"longest_edge": IMAGE_SIDE}
    return proc


def load_model(model_id: str = MODEL_ID, dtype=torch.float16, device="cuda"):
    try:
        from transformers import AutoModelForImageTextToText as AutoVLM
    except ImportError:  # older transformers
        from transformers import AutoModelForVision2Seq as AutoVLM
    try:
        model = AutoVLM.from_pretrained(model_id, dtype=dtype)        # transformers >= 4.56
    except TypeError:
        model = AutoVLM.from_pretrained(model_id, torch_dtype=dtype)  # older versions
    return model.to(device)


def count_params(model) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "trainable_pct": 100 * trainable / total}


# --------------------------------------------------------------------------
# Prompt construction
# --------------------------------------------------------------------------
def build_prompt(processor, n_images: int, text: str = "") -> str:
    """User turn with n images and optional text; ends with 'Assistant:'."""
    content = [{"type": "image"} for _ in range(n_images)]
    if text:
        content.append({"type": "text", "text": text})
    msgs = [{"role": "user", "content": content}]
    return processor.apply_chat_template(msgs, add_generation_prompt=True)


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
def read_jsonl(path) -> list[dict]:
    with open(path) as f:
        return [json.loads(l) for l in f]


class ObjectDescDataset(Dataset):
    """Renders the chosen design on the fly from image + mask."""

    def __init__(self, data_dir, split: str, design: str, limit: int | None = None):
        self.data_dir = Path(data_dir)
        self.rows = read_jsonl(self.data_dir / f"{split}.jsonl")[:limit]
        self.design = design

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(self.data_dir / r["image"]).convert("RGB")
        mask = decode_rle(r["mask_rle"])
        return {"images": render(self.design, img, mask, IMAGE_SIDE),
                "target": r["caption"], "row": r}


# --------------------------------------------------------------------------
# Training collator: prompt tokens (masked) + target tokens (trained)
# --------------------------------------------------------------------------
class TrainCollator:
    def __init__(self, processor, prompt_text: str = "", max_target_tokens: int = 128):
        self.proc = processor
        self.tok = processor.tokenizer
        self.prompt_text = prompt_text
        self.max_target_tokens = max_target_tokens
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id

    def __call__(self, batch):
        prompts = [build_prompt(self.proc, len(b["images"]), self.prompt_text) for b in batch]
        enc = self.proc(text=prompts, images=[b["images"] for b in batch],
                        return_tensors="pt", padding=True)
        ids, labels = [], []
        for k, b in enumerate(batch):
            p_ids = enc["input_ids"][k][enc["attention_mask"][k].bool()]  # strip padding
            t_ids = self.tok(" " + b["target"].strip(), add_special_tokens=False)["input_ids"]
            t_ids = t_ids[: self.max_target_tokens] + self.tok(END, add_special_tokens=False)["input_ids"]
            t_ids = torch.tensor(t_ids, dtype=p_ids.dtype)
            ids.append(torch.cat([p_ids, t_ids]))
            labels.append(torch.cat([torch.full_like(p_ids, -100), t_ids]))
        L = max(len(x) for x in ids)
        input_ids = torch.full((len(ids), L), self.pad_id, dtype=ids[0].dtype)
        attn = torch.zeros((len(ids), L), dtype=torch.long)
        lab = torch.full((len(ids), L), -100, dtype=ids[0].dtype)
        for k, (x, y) in enumerate(zip(ids, labels)):  # right padding for training
            input_ids[k, : len(x)] = x
            attn[k, : len(x)] = 1
            lab[k, : len(y)] = y
        out = {"input_ids": input_ids, "attention_mask": attn, "labels": lab,
               "pixel_values": enc["pixel_values"]}
        if "pixel_attention_mask" in enc:
            out["pixel_attention_mask"] = enc["pixel_attention_mask"]
        return out


# --------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------
@torch.no_grad()
def generate(model, processor, batch_images: list[list[Image.Image]], prompt_text: str = "",
             max_new_tokens: int = 128) -> list[str]:
    tok = processor.tokenizer
    old_side = tok.padding_side
    tok.padding_side = "left"  # left-pad so every prompt ends at the same position
    prompts = [build_prompt(processor, len(imgs), prompt_text) for imgs in batch_images]
    enc = processor(text=prompts, images=batch_images, return_tensors="pt", padding=True)
    tok.padding_side = old_side
    enc = {k: v.to(model.device) for k, v in enc.items()}
    enc["pixel_values"] = enc["pixel_values"].to(model.dtype)
    end_id = tok.convert_tokens_to_ids(END)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
                         eos_token_id=[end_id, tok.eos_token_id],
                         pad_token_id=tok.pad_token_id or tok.eos_token_id)
    new = out[:, enc["input_ids"].shape[1]:]
    return [t.replace(END, "").strip() for t in tok.batch_decode(new, skip_special_tokens=True)]
