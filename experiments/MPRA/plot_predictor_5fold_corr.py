"""Out-of-fold predicted-vs-actual MRL scatter for the 5-fold evaluation
ensemble that scores the main tables.

The five validation splits partition the library, so stacking each fold's
predictions on its own held-out rows covers every sequence exactly once and
every point is held out. That is the calibration of the thing that actually
scores Table 4, which the single-split figure of train_gru_predictor.sh is
not: that split keeps only the highest-read sequences, so its R2 is measured
on an easier set and the two numbers are not comparable.

Usage:
    python plot_predictor_5fold_corr.py --fold-dir <dir with fold0..fold4>
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr

from hydraflow.predictor.gru_predictor import seq_to_onehot
from hydraflow.predictor.gru_predictor import BiGRUMRLPredictor

EXP_ROOT = os.environ.get("HYDRAFLOW_OUTPUT_ROOT", "./runs") + "/MPRA"
CSV = os.path.join(EXP_ROOT, "data", "annotated.csv")

SEQ_COL, TARGET_COL = "sequence", "te"
MAXLEN = 50
HIDDEN, LAYERS, DROPOUT = 64, 2, 0.2


@torch.no_grad()
def predict(model, seqs, scaler, device, batch=2048):
    arrs, lens = zip(*(seq_to_onehot(s, MAXLEN) for s in seqs))
    arrs_t = torch.from_numpy(np.stack(arrs))
    lens_t = torch.tensor(lens, dtype=torch.long)
    out = []
    for i in range(0, len(seqs), batch):
        a = arrs_t[i:i + batch].to(device)
        l = lens_t[i:i + batch].to(device)
        out.append(model(a, l).cpu().numpy())
    return np.concatenate(out) * scaler["std"] + scaler["mean"]


def metrics(t, p):
    r2 = 1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum()
    return r2, pearsonr(t, p)[0], spearmanr(t, p)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold-dir", required=True)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    df = pd.read_csv(CSV)
    seqs, target = df[SEQ_COL].tolist(), df[TARGET_COL].to_numpy()

    oof = np.full(len(df), np.nan)
    per_fold = []
    for i in range(args.n_folds):
        d = os.path.join(args.fold_dir, f"fold{i}")
        m = BiGRUMRLPredictor(HIDDEN, LAYERS, DROPOUT)
        m.load_state_dict(torch.load(os.path.join(d, "best.pt"),
                                     map_location=args.device, weights_only=True))
        m.to(args.device).eval()
        scaler = json.load(open(os.path.join(d, "scaler.json")))
        idx = np.load(os.path.join(d, "val_idx.npy"))
        p = predict(m, [seqs[j] for j in idx], scaler, args.device)
        oof[idx] = p
        per_fold.append(metrics(target[idx], p))
        print(f"fold{i}: n={len(idx)}  R2={per_fold[-1][0]:.4f}")

    # A fold that never saw a row is the only thing allowed to predict it, so
    # an unfilled row would mean the splits do not partition the library.
    assert not np.isnan(oof).any(), f"{int(np.isnan(oof).sum())} rows uncovered"
    r2, r, rho = metrics(target, oof)
    print(f"pooled out-of-fold: n={len(oof)}  R2={r2:.4f}  r={r:.4f}  rho={rho:.4f}")

    # The per-fold numbers go beside this plot as a LaTeX table rather than a
    # second panel: five bars at 0.90 carry one column, and the table carries
    # all three metrics without an axis that exaggerates a 0.013 spread.
    print("\n% per-fold rows for the appendix table")
    for i, (f_r2, f_r, f_rho) in enumerate(per_fold):
        print(f"fold{i} & {f_r2:.4f} & {f_r:.4f} & {f_rho:.4f} \\\\")
    arr = np.array(per_fold)
    print("\\midrule")
    print("mean & " + " & ".join(
        f"${arr[:, c].mean():.4f} \\pm {arr[:, c].std():.4f}$" for c in range(3))
        + " \\\\")
    print(f"pooled & {r2:.4f} & {r:.4f} & {rho:.4f} \\\\\n")

    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    ax.scatter(target, oof, s=3, alpha=0.15, rasterized=True)
    # Equal limits keep y=x at 45 degrees, and robust ones keep a handful of
    # outliers from emptying the panel.
    lo = min(np.percentile(target, 0.05), np.percentile(oof, 0.05))
    hi = max(np.percentile(target, 99.95), np.percentile(oof, 99.95))
    pad = 0.03 * (hi - lo)
    ax.plot([lo, hi], [lo, hi], "r--", linewidth=1)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("measured MRL")
    ax.set_ylabel("out-of-fold predicted MRL")
    ax.set_title(f"pooled out-of-fold (n={len(oof)})\n"
                 f"$R^2$={r2:.4f}  $r$={r:.4f}  $\\rho$={rho:.4f}")

    fig.tight_layout()
    out = args.out or os.path.join(EXP_ROOT, "predictor_5fold_corr.png")
    fig.savefig(out, dpi=200)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
