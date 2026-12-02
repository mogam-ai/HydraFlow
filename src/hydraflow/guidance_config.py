"""Guidance training configuration."""

import os
from dataclasses import dataclass

DATA_ROOT = os.environ.get("HYDRAFLOW_DATA_ROOT", "./data")
OUTPUT_ROOT = os.environ.get("HYDRAFLOW_OUTPUT_ROOT", "./runs")


@dataclass
class GuidanceConfig:
    # paths (override via HYDRAFLOW_DATA_ROOT / HYDRAFLOW_OUTPUT_ROOT env vars, or pass explicitly)
    csv: str = f"{DATA_ROOT}/utr5_train.csv"
    pretrained_dir: str = f"{OUTPUT_ROOT}/flow/pretrained"
    dict_dir: str = f"{DATA_ROOT}/HydraRNA/dict/"
    save_dir: str = f"{OUTPUT_ROOT}/flow/guidance/run"
    resume: str | None = None

    # reward: r = y = 1{first cond_col >= threshold} (exact class-conditional reward)
    class_conditional_threshold: float = 6.6
    cond_cols: list[str] = None   # CSV columns for conditioning (score as the first column)

    # training
    epochs: int = 30
    batch_size: int = 128
    lr: float = 1e-4
    val_ratio: float = 0.1
    seed: int = 42
    max_grad_norm: float = 1.0
    epsilon: float = 5e-4       # flow time epsilon
    left_pad: bool = True       # right-align (left-pad) sequences; anchors the 3'-end-adjacent
                                # region to a fixed relative position across variable lengths
    max_len: int = 0            # max sequence length (nt) filter; 0 = no filter (match TrainConfig)
    fixed_length: int = 0       # force every batch to this token width (e.g. max_len+2); 0 = off

    # model
    guidance_hidden: int = 256  # MLP hidden dim
    head_blocks: list[str] = None  # guidance head block sequence, e.g. ["ssm"], ["ssm","ssm"], ["ssm","ssm","mha"]
    head_n_heads: int = 8       # attention heads for any "mha" block
    scheduler_n: float = 2.0   # PolynomialConvexScheduler exponent

    # backbone unfreeze schedule
    freeze_epochs: int = 0      # epochs with backbone frozen (0 = always frozen)
    backbone_lr: float = 1e-5   # backbone LR after unfreeze
