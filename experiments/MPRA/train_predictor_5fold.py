"""5-fold BiGRU predictor for the predictor-dependence check. Each fold
trains on 4/5 of the data and validates on 1/5 (stratified by target decile),
giving 5 independently fit predictors. score_pools_5fold.py then scores the
generated pools with all 5, so every reported number carries a fold-to-fold
error bar instead of resting on one particular fit.

Used for both ensembles:
    internal -- the paper's own annotated.csv (te, 50nt)
    external -- polysome_vl.csv (rl, 25-100nt), disjoint from annotated.csv

Model, hyperparameters and one-hot encoding match the paper's single-split
BiGRU (hydraflow.predictor.train_gru) exactly -- only the train/val split
procedure differs.

Usage:
    python train_predictor_5fold.py --csv annotated.csv \
        --seq-col sequence --target-col te --maxlen 50 \
        --save-dir ./runs/predictor_5fold_internal
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from hydraflow.predictor.gru_predictor import seq_to_onehot
from hydraflow.predictor.gru_predictor import BiGRUMRLPredictor

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def _metrics(model, dl):
    model.eval()
    preds, tgts = [], []
    with torch.no_grad():
        for seq, tgt, lengths in dl:
            seq, lengths = seq.to(DEVICE), lengths.to(DEVICE)
            preds.append(model(seq, lengths).cpu())
            tgts.append(tgt)
    p = torch.cat(preds).numpy()
    t = torch.cat(tgts).numpy()
    r2 = 1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum()
    r, _ = pearsonr(t, p)
    rho, _ = spearmanr(t, p)
    return float(r2), float(r), float(rho)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--seq-col", default="sequence")
    ap.add_argument("--target-col", default="te")
    ap.add_argument("--maxlen", type=int, default=50)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--n-strata-bins", type=int, default=10)
    ap.add_argument("--hidden-size", type=int, default=64)
    ap.add_argument("--num-layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    df = pd.read_csv(args.csv)[[args.seq_col, args.target_col]].dropna().reset_index(drop=True)

    seqs, lengths = [], []
    for s in tqdm(df[args.seq_col].tolist(), desc="one-hot"):
        arr, L = seq_to_onehot(s, args.maxlen)
        seqs.append(arr)
        lengths.append(L)
    seqs = torch.from_numpy(np.stack(seqs))                  # [N, maxlen, 4]
    lengths = torch.tensor(lengths, dtype=torch.long)        # [N]
    targets = torch.tensor(df[args.target_col].values, dtype=torch.float32)  # [N] raw TE/RL

    strata = pd.qcut(df[args.target_col], q=args.n_strata_bins, duplicates="drop", labels=False)
    skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)

    fold_metrics = []
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(df)), strata)):
        torch.manual_seed(args.seed + fold_idx)
        np.random.seed(args.seed + fold_idx)

        train_idx_t = torch.from_numpy(train_idx)
        val_idx_t = torch.from_numpy(val_idx)

        # StandardScaler fit on this fold's TRAIN targets only.
        tmean = float(targets[train_idx_t].mean())
        tstd = float(targets[train_idx_t].std().clamp_min(1e-6))
        targets_std = (targets - tmean) / tstd

        train_ds = TensorDataset(seqs[train_idx_t], targets_std[train_idx_t], lengths[train_idx_t])
        val_ds = TensorDataset(seqs[val_idx_t], targets_std[val_idx_t], lengths[val_idx_t])
        train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4)
        val_dl = DataLoader(val_ds, batch_size=args.batch_size, num_workers=4)

        model = BiGRUMRLPredictor(args.hidden_size, args.num_layers, args.dropout).to(DEVICE)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        loss_fn = nn.MSELoss()

        fold_dir = os.path.join(args.save_dir, f"fold{fold_idx}")
        os.makedirs(fold_dir, exist_ok=True)

        best_r2 = -1e9
        for epoch in range(args.epochs):
            model.train()
            running = 0.0
            for seq, tgt, lens in train_dl:
                seq, tgt, lens = seq.to(DEVICE), tgt.to(DEVICE), lens.to(DEVICE)
                opt.zero_grad()
                loss = loss_fn(model(seq, lens), tgt)
                loss.backward()
                opt.step()
                running += loss.item() * seq.size(0)
            val_r2, val_r, val_rho = _metrics(model, val_dl)
            print(f"[fold {fold_idx}][{epoch+1:03d}] train_mse={running/len(train_ds):.4f}  "
                  f"val_R2={val_r2:.4f} r={val_r:.4f} rho={val_rho:.4f}")
            if val_r2 > best_r2:
                best_r2 = val_r2
                torch.save(model.state_dict(), os.path.join(fold_dir, "best.pt"))

        model.load_state_dict(torch.load(os.path.join(fold_dir, "best.pt"), map_location=DEVICE, weights_only=True))
        val_r2, val_r, val_rho = _metrics(model, val_dl)
        print(f"=== fold {fold_idx} BEST  n_train={len(train_idx)} n_val={len(val_idx)}  "
              f"R2={val_r2:.4f} r={val_r:.4f} rho={val_rho:.4f}")

        with open(os.path.join(fold_dir, "scaler.json"), "w") as f:
            json.dump({"mean": tmean, "std": tstd, "target_col": args.target_col}, f)
        # Held-out indices for this fold, relative to --csv, for anyone who
        # wants to re-derive the exact train/val rows (the eval script itself
        # uses a separate CV-free holdout, not these indices).
        np.save(os.path.join(fold_dir, "val_idx.npy"), val_idx)

        fold_metrics.append({
            "fold": fold_idx, "n_train": len(train_idx), "n_val": len(val_idx),
            "r2": val_r2, "pearson": val_r, "spearman": val_rho,
        })

    summary = {
        "n_folds": args.n_folds,
        "r2_mean": float(np.mean([m["r2"] for m in fold_metrics])),
        "r2_std": float(np.std([m["r2"] for m in fold_metrics])),
        "pearson_mean": float(np.mean([m["pearson"] for m in fold_metrics])),
        "pearson_std": float(np.std([m["pearson"] for m in fold_metrics])),
        "spearman_mean": float(np.mean([m["spearman"] for m in fold_metrics])),
        "spearman_std": float(np.std([m["spearman"] for m in fold_metrics])),
        "folds": fold_metrics,
    }
    with open(os.path.join(args.save_dir, "fold_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.save_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    print("=" * 60)
    print(f"5-fold BiGRU: R2={summary['r2_mean']:.4f}+-{summary['r2_std']:.4f}  "
          f"r={summary['pearson_mean']:.4f}+-{summary['pearson_std']:.4f}  "
          f"rho={summary['spearman_mean']:.4f}+-{summary['spearman_std']:.4f}")


if __name__ == "__main__":
    main()
