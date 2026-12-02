"""Training configuration."""

import os
from dataclasses import dataclass, field

DATA_ROOT = os.environ.get("HYDRAFLOW_DATA_ROOT", "./data")
OUTPUT_ROOT = os.environ.get("HYDRAFLOW_OUTPUT_ROOT", "./runs")


@dataclass
class TrainConfig:
    # paths (override via HYDRAFLOW_DATA_ROOT / HYDRAFLOW_OUTPUT_ROOT env vars, or pass explicitly)
    csv: str = f"{DATA_ROOT}/utr5_train.csv"
    weight_path: str = f"{DATA_ROOT}/HydraRNA/weights/HydraRNA_model.pt"
    dict_dir: str = f"{DATA_ROOT}/HydraRNA/dict/"
    save_dir: str = f"{OUTPUT_ROOT}/flow/run"
    save_model_only_best: bool = True   # best.pt: model only (~357MB)
    save_model_only_last: bool = False  # last.pt: full checkpoint for resume
    resume: str | None = None

    # training
    epochs: int = 50
    batch_size: int = 128
    lr: float = 1e-4
    lr_cond: float = 5e-4  # lr for conditioning layers (adaLN, time_mlp, cond_mlp, lm_head)
    val_ratio: float = 0.1
    seed: int = 42
    epsilon: float = 5e-4
    max_grad_norm: float = 1.0
    amp_dtype: str = "fp16"  # autocast dtype: "fp16" (needs GradScaler) or "bf16" (A100; no overflow NaN)

    # model
    adaln: bool = True
    embed_dim: int = 1024
    cond_dim: int = 128 # conditioning MLP hidden dim (time_mlp, cond_mlp)

    # flow matching
    scheduler_n: float = 2.0  # PolynomialConvexScheduler exponent (1=linear, 2=quadratic)

    # conditioning / classifier-free guidance
    n_cond_features: int = 3       # number of conditioning features (must match len(cond_cols))
    cond_cols: list[str] | None = None  # CSV columns for conditioning; None = unconditional
    p_uncond: float = 0.1          # probability of dropping condition during training (CFG)
    cfg_weight: float = 1.0        # guidance strength at inference (1.0 = no guidance)
    binarize_cond_col: str | None = None    # if set, replace this cond_col with 1{value >= threshold}
    binarize_cond_threshold: float = 0.0    # threshold for binarize_cond_col (e.g. MRL p90)

    # batching
    max_len: int = 0                  # max sequence length (nt) filter; 0 = no filter
    fixed_length: int = 0             # force every batch to this token width (e.g. max_len+2 for BOS/EOS); 0 = off (variable per-batch width)
    left_pad: bool = False            # right-align (left-pad) sequences; see data.py's build_dataloaders
    num_workers: int = 0              # DataLoader workers; >0 parallelizes tokenization
    grad_accum: int = 1               # gradient accumulation micro-steps (effective batch = batch_size * grad_accum)
    save_every_steps: int = 0         # step-based checkpoint interval (optimizer steps); 0 = epoch-only
