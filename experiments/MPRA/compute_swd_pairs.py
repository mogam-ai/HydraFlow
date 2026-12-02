"""Pairwise and 3-way Sliced Wasserstein Distance over (MRL, MFE, GC), for the
joint-distribution check.

compute_nw1_sweep.py compares each metric's marginal independently, so a method
that matches all three marginals while getting their *dependence* wrong scores
perfectly. This script compares the joint distributions instead.

Normalization mirrors compute_nw1_sweep.py exactly, so the numbers read on the
same scale as the marginal nW1 table:

    nSWD = 100 * SWD(pool, real_target) / SWD(real_all, real_target)

100 = as far from the target distribution as the full real library is; 0 = an
exact match. The three metrics live on different scales (MRL ~6.5, MFE ~-9,
GC ~0.5), so every axis is z-scored against the real library *before* slicing;
otherwise MFE's numeric range would dominate every random projection.

Alongside each pair this also reports the within-pool Pearson correlation next
to the target's own, which is what actually says whether the dependence
structure was reproduced.

Usage:
    python compute_swd_pairs.py              # the n=5000 pools
    python compute_swd_pairs.py --n 2000
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import RNA
import torch
from scipy.stats import wasserstein_distance

from hydraflow.predictor.gru_predictor import BiGRUMRLPredictor, seq_to_onehot

EXP_ROOT = os.environ.get("HYDRAFLOW_OUTPUT_ROOT", "./runs") + "/MPRA"
ANNOTATED_CSV = os.path.join(EXP_ROOT, "data", "annotated.csv")
THRESHOLDS_JSON = os.path.join(EXP_ROOT, "data", "thresholds.json")
PREDICTOR_DIR = os.path.join(EXP_ROOT, "predictor_bigru_te")
COMPARE_DIR = os.path.join(EXP_ROOT, "compare")

METHODS = ["uncond", "cond", "pfg", "dcfg", "pg", "dgm_post"]
METHOD_LABELS = {"uncond": "uncond", "cond": "Logit-CFG", "pfg": "PFG", "dcfg": "D-CFG",
                 "pg": "PG-rate", "dgm_post": "DGM-post"}
GAMMAS = [1.0, 2.0, 3.0]
METRICS = ["te", "mfe", "gc"]
PAIRS = [("te", "gc"), ("mfe", "gc"), ("te", "mfe")]
PAIR_LABELS = {("te", "gc"): "mrl_gc", ("mfe", "gc"): "mfe_gc", ("te", "mfe"): "mrl_mfe"}


def load_seqs(path):
    seqs = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            seqs.append(line.split("\t")[0])
    return [s for s in seqs if len(s) == 50 and all(c in "ATGC" for c in s)]


def fold_mfe(seq):
    fc = RNA.fold_compound(seq.replace("T", "U"))
    _, mfe = fc.mfe()
    return mfe


def unit_directions(d, n_proj, seed):
    """Fixed set of random unit directions; every pool and the denominator
    must be projected onto the SAME directions for the ratio to mean anything."""
    dirs = np.random.default_rng(seed).normal(size=(n_proj, d))
    return dirs / np.linalg.norm(dirs, axis=1, keepdims=True)


def sliced_wasserstein(X, Y, dirs):
    """Mean 1-D Wasserstein over the given unit directions. X [n,d], Y [m,d]."""
    px, py = X @ dirs.T, Y @ dirs.T          # [n, n_proj], [m, n_proj]
    return float(np.mean([wasserstein_distance(px[:, j], py[:, j]) for j in range(dirs.shape[0])]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000, help="pool size in the filename")
    ap.add_argument("--nfe", type=int, default=50)
    ap.add_argument("--n-projections", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reference", choices=["measured", "predicted"], default="measured",
                    help="how the real reference clouds are scored on the MRL axis. "
                         "'measured' reproduces compute_nw1_sweep.py (and the paper's "
                         "tables); 'predicted' scores them with the same BiGRU used on "
                         "the generated pools, so the predictor's shrinkage cancels in "
                         "the ratio. MFE and GC are computed identically either way.")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    device = args.device

    thresholds = json.load(open(THRESHOLDS_JSON))
    te_thresh, mfe_thresh = thresholds["te_thresh"], thresholds["mfe_thresh"]

    df = pd.read_csv(ANNOTATED_CSV)
    df["gc"] = df["sequence"].apply(lambda s: sum(c in "GC" for c in s) / len(s))
    # The target SUBSET is always defined by the measured labels -- that is what
    # "target" means. --reference only changes how those sequences are SCORED.
    joint_mask = (df["te"] >= te_thresh) & (df["mfe"] >= mfe_thresh)

    gru = BiGRUMRLPredictor(64, 2, 0.2)
    gru.load_state_dict(torch.load(os.path.join(PREDICTOR_DIR, "best.pt"),
                                   map_location=device, weights_only=True))
    gru.to(device).eval()
    scaler = json.load(open(os.path.join(PREDICTOR_DIR, "scaler.json")))

    @torch.no_grad()
    def predict_te(seqs, maxlen=50, batch=2048):
        preds = []
        for i in range(0, len(seqs), batch):
            arrs, lens = zip(*(seq_to_onehot(s, maxlen) for s in seqs[i:i + batch]))
            arrs_t = torch.from_numpy(np.stack(arrs)).to(device)
            lens_t = torch.tensor(lens, dtype=torch.long, device=device)
            preds.append(gru(arrs_t, lens_t).cpu().numpy())
        return np.concatenate(preds) * scaler["std"] + scaler["mean"]

    if args.reference == "predicted":
        print(f"scoring the {len(df)} reference sequences with the same predictor ...")
        df["te"] = predict_te(df["sequence"].tolist())
    joint_df = df[joint_mask]

    # z-score every axis against the real library, so no axis dominates the
    # random projections just by having a larger numeric range.
    mu = np.array([df[m].mean() for m in METRICS])
    sd = np.array([df[m].std() for m in METRICS])

    def standardize(vals):   # vals: dict metric -> array
        return (np.column_stack([vals[m] for m in METRICS]) - mu) / sd

    real_all = standardize({m: df[m].to_numpy() for m in METRICS})
    real_target = standardize({m: joint_df[m].to_numpy() for m in METRICS})
    target_corr = {p: float(np.corrcoef(joint_df[p[0]], joint_df[p[1]])[0, 1]) for p in PAIRS}
    print(f"reference={args.reference}  target subset n={len(joint_df)}")
    print("target correlations: " + "  ".join(f"{PAIR_LABELS[p]}={target_corr[p]:+.3f}" for p in PAIRS))

    # Denominator: how far the full real library sits from the target subset.
    # Same reference for every pool, computed once.
    def cols(p):
        return [METRICS.index(p[0]), METRICS.index(p[1])]

    dirs2 = unit_directions(2, args.n_projections, args.seed)
    dirs3 = unit_directions(3, args.n_projections, args.seed)
    denom = {PAIR_LABELS[p]: sliced_wasserstein(real_all[:, cols(p)], real_target[:, cols(p)], dirs2)
             for p in PAIRS}
    denom["3d"] = sliced_wasserstein(real_all, real_target, dirs3)

    rows = []
    for m in METHODS:
        for g in GAMMAS:
            path = os.path.join(COMPARE_DIR, f"{m}_g{g}_n{args.n}_nfe{args.nfe}.txt")
            if not os.path.exists(path):
                continue
            seqs = load_seqs(path)
            vals = {"te": predict_te(seqs),
                    "mfe": np.array([fold_mfe(s) for s in seqs]),
                    "gc": np.array([sum(c in "GC" for c in s) / len(s) for s in seqs])}
            Z = standardize(vals)

            row = {"method": METHOD_LABELS[m], "gamma": g, "n": len(seqs)}
            for p in PAIRS:
                lab = PAIR_LABELS[p]
                swd = sliced_wasserstein(Z[:, cols(p)], real_target[:, cols(p)], dirs2)
                row[f"nswd_{lab}"] = 100.0 * swd / denom[lab]
                row[f"corr_{lab}"] = float(np.corrcoef(vals[p[0]], vals[p[1]])[0, 1])
                row[f"corr_{lab}_target"] = target_corr[p]
            row["nswd_3d"] = 100.0 * sliced_wasserstein(Z, real_target, dirs3) / denom["3d"]
            rows.append(row)

            print(f"{row['method']:10s} g={g}  n={row['n']}  "
                  f"nSWD(MRL-GC/MFE-GC/MRL-MFE/3D)="
                  f"{row['nswd_mrl_gc']:.0f}/{row['nswd_mfe_gc']:.0f}/"
                  f"{row['nswd_mrl_mfe']:.0f}/{row['nswd_3d']:.0f}  "
                  f"corr(MRL,GC)={row['corr_mrl_gc']:+.3f} (target {target_corr[('te','gc')]:+.3f})")

    out_df = pd.DataFrame(rows)
    suffix = "" if args.reference == "measured" else f"_{args.reference}ref"
    out_path = os.path.join(COMPARE_DIR, f"swd_pairs_summary_n{args.n}{suffix}.csv")
    out_df.to_csv(out_path, index=False)
    print(f"\nsaved -> {out_path}")


if __name__ == "__main__":
    main()
