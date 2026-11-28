"""Finetune SmolVLM to describe the marked object: LoRA, DoRA or full finetuning.

  python train.py --data DATA --design B --method dora --out RUNS/B_dora_r8

While training it records the DoRA paper's weight-decomposition statistics
for every tracked linear layer (dmdd.jsonl), so the magnitude/direction
analysis needs no large checkpoints:
    M = per-output-row norm of W,  D = W / M
    dM = mean |M_t - M_0|,          dD = mean (1 - cos(W_t, W_0))
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import torch
from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed

from common import (MODEL_ID, TARGETS, ObjectDescDataset, TrainCollator, count_params,
                    load_model, load_processor, module_part)


# --------------------------------------------------------------------------
# Effective weights of tracked layers (works for full FT, LoRA and DoRA)
# --------------------------------------------------------------------------
def tracked_layers(model, pattern: str) -> dict[str, torch.nn.Module]:
    """name (in base-model naming) -> module, for linear layers matching pattern."""
    out = {}
    for name, mod in model.named_modules():
        clean = re.sub(r"^(base_model\.model\.)", "", name)
        if re.fullmatch(pattern, clean) and (hasattr(mod, "base_layer") or isinstance(mod, torch.nn.Linear)):
            out[clean] = mod
    return out


@torch.no_grad()
def effective_weight(mod) -> torch.Tensor:
    if not hasattr(mod, "base_layer"):  # plain nn.Linear (full finetuning)
        return mod.weight.float()
    w0 = mod.base_layer.weight.float()
    name = "default"
    delta = mod.get_delta_weight(name).float()
    use_dora = getattr(mod, "use_dora", {}).get(name, False)
    if not use_dora:
        return w0 + delta
    mv = mod.lora_magnitude_vector[name]
    m = (mv.weight if hasattr(mv, "weight") else mv).float().view(-1)
    v = w0 + delta
    return (m / v.norm(dim=1).clamp_min(1e-8)).unsqueeze(1) * v


class DecompositionCallback(TrainerCallback):
    """Logs dM / dD per tracked layer at a fixed set of optimizer steps."""

    def __init__(self, model, pattern: str, out_file: Path, steps: set[int]):
        self.layers = tracked_layers(model, pattern)
        self.out_file = out_file
        self.steps = steps
        # Reference W0 must be exact: the updates are tiny (1 - cos ~ 1e-6), so
        # fp16 rounding of a stored copy would swamp them.
        #  * LoRA/DoRA: W0 is the frozen base_layer weight, read in place.
        #  * full FT:   W0 is copied once to CPU in fp32 (~1.8 GB RAM).
        #  * M_0 is taken from the *effective* weight at step 0, so DoRA's fp16
        #    rounding of its initial magnitude vector doesn't show up as an update.
        self.w0_cpu, self.m0 = {}, {}
        for n, m in self.layers.items():
            if not hasattr(m, "base_layer"):
                self.w0_cpu[n] = m.weight.detach().float().cpu().clone()
            self.m0[n] = effective_weight(m).double().norm(dim=1)
        print(f"[dmdd] tracking {len(self.layers)} layers at steps {sorted(steps)}")

    def _w0(self, n, m, device):
        if hasattr(m, "base_layer"):
            return m.base_layer.weight.float()
        return self.w0_cpu[n].to(device, non_blocking=True)

    @torch.no_grad()
    def log_now(self, step: int):
        rows = []
        for n, m in self.layers.items():
            w = effective_weight(m).double()
            w0 = self._w0(n, m, w.device).double()
            norm, n0 = w.norm(dim=1), self.m0[n]
            u = w / norm.clamp_min(1e-12).unsqueeze(1)
            u0 = w0 / w0.norm(dim=1).clamp_min(1e-12).unsqueeze(1)
            one_minus_cos = 0.5 * ((u - u0) ** 2).sum(dim=1)  # = 1 - cos, numerically stable
            li = re.search(r"layers\.(\d+)", n)
            rows.append({"step": step, "module": n, "part": module_part(n),
                         "layer": int(li.group(1)) if li else -1,
                         "kind": n.split(".")[-1],
                         "dM": (norm - n0).abs().mean().item(),
                         "dD": one_minus_cos.mean().item()})
        with open(self.out_file, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    def on_train_begin(self, args, state, control, **kw):
        if state.global_step == 0 and not self.out_file.exists():
            self.log_now(0)

    def on_step_end(self, args, state, control, **kw):
        if state.global_step in self.steps:
            self.log_now(state.global_step)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--design", choices=list("ABCD"), required=True)
    ap.add_argument("--method", choices=["lora", "dora", "full"], required=True)
    ap.add_argument("--where", choices=list(TARGETS), default="both",
                    help="which parts get LoRA/DoRA (ignored for full)")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=None, help="default 2*rank")
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=None, help="default 2e-4 (lora/dora), 1e-5 (full)")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-target-tokens", type=int, default=128)
    ap.add_argument("--prompt", default="", help="text prompt (default: none, image only)")
    ap.add_argument("--limit", type=int, default=None, help="use only N train examples (debug)")
    ap.add_argument("--n-dmdd", type=int, default=8, help="how many times to log dM/dD")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model-id", default=MODEL_ID)
    args = ap.parse_args()

    set_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lr = args.lr or (1e-5 if args.method == "full" else 2e-4)
    alpha = args.alpha or 2 * args.rank

    processor = load_processor(args.model_id)
    # full FT keeps fp32 master weights; adapters train in fp32 on an fp16 base
    model = load_model(args.model_id, dtype=torch.float32 if args.method == "full" else torch.float16)

    if args.method == "full":
        for p in model.parameters():
            p.requires_grad = True
    else:
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=args.rank, lora_alpha=alpha, lora_dropout=args.dropout,
                         target_modules=TARGETS[args.where], use_dora=args.method == "dora",
                         bias="none")
        model = get_peft_model(model, cfg)
        for p in model.parameters():  # fp16 AMP needs fp32 trainable params
            if p.requires_grad and p.dtype != torch.float32:
                p.data = p.data.float()
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    params = count_params(model)
    print(f"params: {params}")

    train_ds = ObjectDescDataset(args.data, "train", args.design, args.limit)
    steps_per_epoch = math.ceil(len(train_ds) / (args.bs * args.grad_accum))
    total = math.ceil(steps_per_epoch * args.epochs)
    dmdd_steps = {max(1, round(total * k / args.n_dmdd)) for k in range(1, args.n_dmdd + 1)}

    targs = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.bs,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, round(0.03 * total)),  # 3 % warmup (warmup_ratio was removed in transformers 5)
        weight_decay=0.0,
        max_grad_norm=1.0,
        fp16=True,                     # T4: fp16 only, no bf16
        logging_steps=10,
        save_strategy="steps",
        save_steps=max(1, total // 4),
        save_total_limit=1 if args.method == "full" else 2,
        save_only_model=args.method == "full",  # full-FT optimizer state is ~4 GB
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=args.workers,
        dataloader_pin_memory=True,
        seed=args.seed,
        data_seed=args.seed,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds,
                      data_collator=TrainCollator(processor, args.prompt, args.max_target_tokens),
                      callbacks=[DecompositionCallback(model, TARGETS["both"], out / "dmdd.jsonl", dmdd_steps)])

    ckpts = sorted((out / "checkpoints").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    resume = str(ckpts[-1]) if ckpts and args.method != "full" else None
    if resume:
        print(f"resuming from {resume}")
    t0 = time.time()
    trainer.train(resume_from_checkpoint=resume)
    minutes = (time.time() - t0) / 60

    final = out / "final"
    if args.method == "full":
        model = model.to(torch.float16)  # 1 GB instead of 2 GB on Drive
    model.save_pretrained(final)   # adapter only for lora/dora, full weights for full
    processor.save_pretrained(final)
    meta = {**vars(args), "lr": lr, "alpha": alpha, "params": params, "total_steps": total,
            "train_examples": len(train_ds), "train_minutes": round(minutes, 1),
            "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "final_loss": next((h["loss"] for h in reversed(trainer.state.log_history) if "loss" in h), None)}
    json.dump(meta, open(out / "run_config.json", "w"), indent=2)
    json.dump(trainer.state.log_history, open(out / "log_history.json", "w"), indent=2)
    print(f"done in {minutes:.1f} min -> {final}")


if __name__ == "__main__":
    main()
