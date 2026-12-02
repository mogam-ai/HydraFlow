"""Training script for target-conditional posterior-based guidance (Wan et al. 2026, §4.2 style)."""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.amp import GradScaler
from tqdm import tqdm

from hydraflow.guidance_config import GuidanceConfig
from hydraflow.guidance import FlowWithGuidance, ClassConditionalGuidanceLoss
from hydraflow.data import load_dictionary, build_dataloaders
from hydraflow.denoiser import build_denoiser


class ConditionalPathSampler:
    """Reusable conditional path sampler."""

    def __init__(self, scheduler_n: float, mask_idx: int):
        from flow_matching.path import MixtureDiscreteProbPath
        from flow_matching.path.scheduler import PolynomialConvexScheduler
        self.path = MixtureDiscreteProbPath(scheduler=PolynomialConvexScheduler(n=scheduler_n))
        self.mask_idx = mask_idx

    def sample(self, x1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        x0 = torch.full_like(x1, self.mask_idx)
        s = self.path.sample(t=t, x_0=x0, x_1=x1)
        return s.x_t


def train_one_epoch(model, loader, loss_fn, optimizer, scaler, device, cfg, path_sampler):
    model.train()
    total_loss, n, nan_count = 0.0, 0, 0

    for x1, cond in (pbar := tqdm(loader, desc="train", leave=False)):
        x1 = x1.to(device)
        cond = cond.to(device)
        B = x1.shape[0]

        t = torch.rand(B, device=device) * (1 - cfg.epsilon)
        x_t = path_sampler.sample(x1, t)

        optimizer.zero_grad()
        _, log_h = model(x_t, t)
        loss = loss_fn(log_h, x1, cond)

        if torch.isfinite(loss):
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], cfg.max_grad_norm
            )
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()
            n += 1
            pbar.set_postfix(loss=f"{total_loss/n:.4f}")
        else:
            nan_count += 1

    if nan_count > 0:
        print(f"  [warn] {nan_count} NaN loss steps skipped")
    return total_loss / max(n, 1)


@torch.no_grad()
def validate(model, loader, loss_fn, device, cfg, path_sampler):
    model.guidance_head.eval()
    total_loss, n = 0.0, 0

    for x1, cond in loader:
        x1 = x1.to(device)
        cond = cond.to(device)
        B = x1.shape[0]

        t = torch.rand(B, device=device) * (1 - cfg.epsilon)
        x_t = path_sampler.sample(x1, t)

        _, log_h = model(x_t, t)
        loss = loss_fn(log_h, x1, cond)
        total_loss += loss.item()
        n += 1

    return total_loss / n


def parse_args() -> GuidanceConfig:
    parser = argparse.ArgumentParser(description="Train target-conditional posterior guidance")
    cfg = GuidanceConfig()
    for f in cfg.__dataclass_fields__.values():
        flag = f"--{f.name.replace('_', '-')}"
        if f.type is bool:
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=f.default)
        elif f.type == (str | None):
            parser.add_argument(flag, type=str, default=f.default)
        elif str(f.type) in ("list[str]", "list[str] | None"):
            parser.add_argument(flag, nargs="+", default=f.default)
        elif str(f.type) in ("list[float]", "list[float] | None"):
            parser.add_argument(flag, nargs="+", type=float, default=f.default)
        else:
            parser.add_argument(flag, type=f.type, default=f.default)
    args = parser.parse_args()
    return GuidanceConfig(**vars(args))


def validate_config(cfg) -> None:
    if not cfg.cond_cols:
        raise ValueError("cond_cols must be specified (score as the first column).")


def collect_first_condition(loader) -> torch.Tensor:
    """Collect first conditioning column from a dataloader for fixed reward normalization."""
    return torch.cat([cond[:, 0].float() for _, cond in loader])


def main():
    cfg = parse_args()
    validate_config(cfg)
    os.makedirs(cfg.save_dir, exist_ok=True)

    with open(os.path.join(cfg.save_dir, "config.json"), "w") as f:
        json.dump(vars(cfg), f, indent=2)

    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Data
    dictionary = load_dictionary(cfg.dict_dir)
    mask_idx = dictionary.index("<mask>")

    train_loader, val_loader = build_dataloaders(
        cfg.csv, dictionary, cfg.batch_size, cfg.val_ratio, cfg.seed,
        cond_cols=cfg.cond_cols,
        left_pad=cfg.left_pad,
        max_len=cfg.max_len or None,
        fixed_length=cfg.fixed_length or None,
    )

    # Conditional path sampler
    path_sampler = ConditionalPathSampler(scheduler_n=cfg.scheduler_n, mask_idx=mask_idx)

    # Load pretrained denoiser
    pretrained_cfg = json.load(open(os.path.join(cfg.pretrained_dir, "config.json")))
    denoiser = build_denoiser(
        weight_path=pretrained_cfg["weight_path"],
        adaln=pretrained_cfg.get("adaln", True),
        embed_dim=pretrained_cfg.get("embed_dim", 1024),
        cond_dim=pretrained_cfg.get("cond_dim", 128),
        n_cond_features=pretrained_cfg.get("n_cond_features", 1),
    )
    state_dict = torch.load(os.path.join(cfg.pretrained_dir, "best.pt"), map_location="cpu", weights_only=True)
    if "model" in state_dict:
        state_dict = state_dict["model"]
    denoiser.load_state_dict(state_dict)
    print(f"Loaded pretrained denoiser from {cfg.pretrained_dir}")

    # Build model
    model = FlowWithGuidance(
        denoiser, guidance_hidden=cfg.guidance_hidden,
        head_blocks=cfg.head_blocks or ["ssm"], head_n_heads=cfg.head_n_heads,
    ).to(device)

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_trainable:,} trainable / {n_total:,} total")

    # Optimizer (phase 1: guidance head only)
    optimizer = torch.optim.AdamW(model.guidance_head.parameters(), lr=cfg.lr)
    scaler = GradScaler()
    loss_fn = ClassConditionalGuidanceLoss(
        threshold=cfg.class_conditional_threshold,
    ).to(device)
    train_scores = collect_first_condition(train_loader)
    loss_fn.set_mean_reward_from_labels(train_scores)
    print(
        "Class-conditional reward: "
        f"threshold={cfg.class_conditional_threshold}, "
        f"P(y=1)={loss_fn.mean_reward.item():.4f}"
    )

    best_val_loss = float("inf")
    start_epoch = 0
    unfrozen = False

    if cfg.resume:
        ckpt = torch.load(cfg.resume, map_location="cpu", weights_only=True)
        model.guidance_head.load_state_dict(ckpt["guidance_head"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"]
        best_val_loss = ckpt.get("best_val_loss", float("inf"))
        print(f"Resumed from epoch {start_epoch}, best_val_loss={best_val_loss:.4f}")

    for epoch in range(start_epoch, cfg.epochs):
        # Phase 2: unfreeze backbone after freeze_epochs
        if cfg.freeze_epochs > 0 and epoch >= cfg.freeze_epochs and not unfrozen:
            for p in model.denoiser.parameters():
                p.requires_grad = True
            optimizer = torch.optim.AdamW([
                {"params": model.guidance_head.parameters(), "lr": cfg.lr},
                {"params": model.denoiser.parameters(), "lr": cfg.backbone_lr},
            ])
            unfrozen = True
            n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"  [Phase 2] Backbone unfrozen, {n_train:,} trainable params, backbone_lr={cfg.backbone_lr}")

        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, scaler, device, cfg, path_sampler)
        val_loss = validate(model, val_loader, loss_fn, device, cfg, path_sampler)
        elapsed = time.time() - t0

        print(f"[Epoch {epoch+1}/{cfg.epochs}] train={train_loss:.4f}  val={val_loss:.4f}  ({elapsed:.0f}s)")
        sys.stdout.flush()

        ckpt = {
            "epoch": epoch + 1,
            "guidance_head": model.guidance_head.state_dict(),
            "optimizer": optimizer.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "best_val_loss": min(best_val_loss, val_loss),
            "config": vars(cfg),
        }
        if unfrozen:
            ckpt["denoiser"] = model.denoiser.state_dict()
        torch.save(ckpt, os.path.join(cfg.save_dir, "last.pt"))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_dict = {"guidance_head": model.guidance_head.state_dict()}
            if unfrozen:
                save_dict["denoiser"] = model.denoiser.state_dict()
            torch.save(save_dict, os.path.join(cfg.save_dir, "best.pt"))
            print(f"  -> best saved (val={val_loss:.4f})")

    print(f"Done. Best val_loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()
