"""Discrete flow-matching training script, with optional CFG."""

import argparse
import os
import sys
import time

import numpy as np
import torch
from torch.amp import GradScaler
from tqdm import tqdm

from hydraflow.config import TrainConfig
from hydraflow.data import load_dictionary, build_dataloaders
from hydraflow.denoiser import build_denoiser
from hydraflow.flow import FlowMethod


# ── Train / Validate ─────────────────────────────────────────────────────────

def _amp_dtype(cfg: TrainConfig) -> torch.dtype:
    """Autocast dtype from config; bf16 avoids fp16 overflow NaNs (A100)."""
    return torch.bfloat16 if str(cfg.amp_dtype).lower() == "bf16" else torch.float16

def _maybe_drop_cond(cond: torch.Tensor | None, p_uncond: float) -> torch.Tensor | None:
    """Randomly drop conditioning for classifier-free guidance training."""
    if cond is None or cond.shape[-1] == 0 or p_uncond <= 0:
        return cond
    # per-sample drop: zero out condition with probability p_uncond
    drop = torch.rand(cond.shape[0], 1, device=cond.device) < p_uncond
    return cond * (~drop).float()


def save_checkpoint(path, denoiser, optimizer, scaler, epoch, global_step, best_val_loss, cfg, **extra):
    """Save a full (resume-capable) checkpoint: model + optimizer + scaler + step."""
    ckpt = {
        "epoch": epoch,
        "global_step": global_step,
        "model": denoiser.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "best_val_loss": best_val_loss,
        "config": vars(cfg),
    }
    ckpt.update(extra)
    torch.save(ckpt, path)


def train_one_epoch(denoiser, loader, method, optimizer, scaler, device, cfg, epoch, global_step, best_val_loss):
    denoiser.train()
    total_loss, n, nan_count = 0.0, 0, 0
    amp_dtype = _amp_dtype(cfg)
    accum = max(1, cfg.grad_accum)
    window_contrib = 0  # micro-batches that contributed grads in the current accumulation window
    optimizer.zero_grad(set_to_none=True)

    pbar = tqdm(loader, desc="train", leave=False)
    for micro_step, (x_1, cond) in enumerate(pbar):
        x_1 = x_1.to(device)
        cond = cond.to(device) if cond.shape[-1] > 0 else None
        s = method.sample(x_1, device)

        # CFG: randomly drop condition during training
        cond_input = _maybe_drop_cond(cond, cfg.p_uncond)

        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            logits = denoiser(s.x_t, s.t, cond_features=cond_input)
        loss = method.compute_loss(logits.float(), x_1, s.x_t, s.t)

        if torch.isfinite(loss):
            # scale by 1/accum so accumulated grads average over the window
            scaler.scale(loss / accum).backward()
            total_loss += loss.item()
            n += 1
            window_contrib += 1
            pbar.set_postfix(loss=f"{total_loss/n:.4f}", step=global_step)
        else:
            nan_count += 1

        # Release the autograd graph before the next iteration's forward. On the
        # NaN-skip path backward() is never called, so without this the skipped
        # batch's graph stays alive into the next forward, transiently doubling
        # activation memory and causing OOM on long fullseq batches.
        del logits, loss

        # optimizer step at the end of each accumulation window
        if (micro_step + 1) % accum == 0:
            if window_contrib > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(denoiser.parameters(), cfg.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            optimizer.zero_grad(set_to_none=True)
            window_contrib = 0
            global_step += 1

            if cfg.save_every_steps and global_step % cfg.save_every_steps == 0:
                save_checkpoint(
                    os.path.join(cfg.save_dir, "last.pt"),
                    denoiser, optimizer, scaler, epoch, global_step, best_val_loss, cfg,
                    train_loss_running=total_loss / max(n, 1),
                )
                pbar.write(f"  [ckpt] step {global_step} -> last.pt (running train={total_loss/max(n,1):.4f})")

    # flush a trailing partial accumulation window
    if window_contrib > 0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(denoiser.parameters(), cfg.max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        global_step += 1

    if nan_count > 0:
        print(f"  [warn] {nan_count} NaN loss steps skipped")
    return total_loss / max(n, 1), global_step


@torch.no_grad()
def validate(denoiser, loader, method, device, cfg):
    denoiser.eval()
    amp_dtype = _amp_dtype(cfg)
    total_loss, n, nan_count = 0.0, 0, 0
    for x_1, cond in loader:
        x_1 = x_1.to(device)
        cond = cond.to(device) if cond.shape[-1] > 0 else None
        s = method.sample(x_1, device)
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            logits = denoiser(s.x_t, s.t, cond_features=cond)
        loss = method.compute_loss(logits.float(), x_1, s.x_t, s.t)
        # skip non-finite batches; otherwise a single NaN poisons the whole mean
        if torch.isfinite(loss):
            total_loss += loss.item()
            n += 1
        else:
            nan_count += 1
    if nan_count > 0:
        print(f"  [warn] validate: {nan_count} NaN loss batches skipped")
    return total_loss / max(n, 1)


# ── Main ─────────────────────────────────────────────────────────────────────

def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Discrete generative training with HydraRNA")
    cfg = TrainConfig()
    for f in cfg.__dataclass_fields__.values():
        flag = f"--{f.name.replace('_', '-')}"
        if f.type is bool:
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=f.default)
        elif f.type == (str | None):
            parser.add_argument(flag, type=str, default=f.default)
        elif str(f.type) in ("list[str]", "list[str] | None"):
            parser.add_argument(flag, nargs="+", default=f.default)
        else:
            parser.add_argument(flag, type=f.type, default=f.default)
    args = parser.parse_args()
    return TrainConfig(**vars(args))


def main():
    cfg = parse_args()
    os.makedirs(cfg.save_dir, exist_ok=True)

    # save config as json
    import json
    with open(os.path.join(cfg.save_dir, "config.json"), "w") as f:
        json.dump(vars(cfg), f, indent=2)

    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # data
    dictionary = load_dictionary(cfg.dict_dir)
    binarize_cond = (
        {cfg.binarize_cond_col: cfg.binarize_cond_threshold} if cfg.binarize_cond_col else None
    )
    train_loader, val_loader = build_dataloaders(
        cfg.csv, dictionary, cfg.batch_size, cfg.val_ratio, cfg.seed,
        cond_cols=cfg.cond_cols,
        max_len=cfg.max_len or None,
        fixed_length=cfg.fixed_length or None,
        left_pad=cfg.left_pad,
        num_workers=cfg.num_workers,
        binarize_cond=binarize_cond,
    )

    # model
    weight_path = cfg.weight_path if cfg.weight_path not in (None, "none", "None") else None
    denoiser = build_denoiser(
        weight_path=weight_path, adaln=cfg.adaln,
        embed_dim=cfg.embed_dim, cond_dim=cfg.cond_dim,
        n_cond_features=cfg.n_cond_features,
    ).to(device)

    method = FlowMethod(cfg, mask_idx=dictionary.index("<mask>"))

    # optimizer with differential lr
    cond_keys = {"adaLN_modulation", "time_mlp", "cond_mlp"}
    cond_params, head_params, base_params = [], [], []
    for n, p in denoiser.named_parameters():
        if any(k in n for k in cond_keys):
            cond_params.append(p)
        elif "lm_head" in n:
            head_params.append(p)
        else:
            base_params.append(p)
    optimizer = torch.optim.Adam([
        {"params": base_params, "lr": cfg.lr},
        {"params": cond_params, "lr": cfg.lr_cond},
        {"params": head_params, "lr": cfg.lr_cond},
    ])
    scaler = GradScaler(enabled=(_amp_dtype(cfg) == torch.float16))
    start_epoch = 0
    global_step = 0
    best_val_loss = float("inf")

    # resume
    if cfg.resume:
        ckpt = torch.load(cfg.resume, map_location="cpu", weights_only=True)
        denoiser.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"]
        global_step = ckpt.get("global_step", 0)
        best_val_loss = ckpt.get("best_val_loss", float("inf"))
        print(f"Resumed from epoch {start_epoch}, step {global_step}, best_val_loss={best_val_loss:.4f}")

    # train
    for epoch in range(start_epoch, cfg.epochs):
        t0 = time.time()
        train_loss, global_step = train_one_epoch(
            denoiser, train_loader, method, optimizer, scaler, device, cfg,
            epoch, global_step, best_val_loss,
        )
        val_loss = validate(denoiser, val_loader, method, device, cfg)
        elapsed = time.time() - t0

        print(f"[Epoch {epoch+1}/{cfg.epochs}] train={train_loss:.4f}  val={val_loss:.4f}  ({elapsed:.0f}s)")
        sys.stdout.flush()

        ckpt = {
            "epoch": epoch + 1,
            "global_step": global_step,
            "model": denoiser.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "best_val_loss": min(best_val_loss, val_loss),
            "config": vars(cfg),
        }
        torch.save(ckpt["model"] if cfg.save_model_only_last else ckpt, os.path.join(cfg.save_dir, "last.pt"))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(ckpt["model"] if cfg.save_model_only_best else ckpt, os.path.join(cfg.save_dir, "best.pt"))
            print(f"  -> best model saved (val={val_loss:.4f})")

    print(f"Done. Best val_loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()
