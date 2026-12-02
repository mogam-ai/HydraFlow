"""Normalized-W1 (mean over MRL/MFE/GC) across the guidance-strength sweep,
for the compact main-body plot. Reuses the raw generation pools already on
disk (cond/pfg/dcfg/pg/dgm_post at gamma=1,2,3) -- no regeneration.

Usage:
    python compute_nw1_sweep.py             # the n=5000 pools
    python compute_nw1_sweep.py --n 2000    # the earlier, smaller pools
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import RNA
import torch
from scipy.stats import wasserstein_distance

from hydraflow.predictor.gru_predictor import seq_to_onehot
from hydraflow.predictor.gru_predictor import BiGRUMRLPredictor

EXP_ROOT = os.environ.get("HYDRAFLOW_OUTPUT_ROOT", "./runs") + "/MPRA"
ANNOTATED_CSV = os.path.join(EXP_ROOT, "data", "annotated.csv")
THRESHOLDS_JSON = os.path.join(EXP_ROOT, "data", "thresholds.json")
PREDICTOR_DIR = os.path.join(EXP_ROOT, "predictor_bigru_te")
COMPARE_DIR = os.path.join(EXP_ROOT, "compare")

METHODS = ["cond", "pfg", "dcfg", "pg", "dgm_post"]
METHOD_LABELS = {"cond": "Logit-CFG", "pfg": "PFG", "dcfg": "D-CFG",
                  "pg": "PG-rate", "dgm_post": "DGM-post"}
GAMMAS = [1.0, 2.0, 3.0]
METRICS = ["te", "mfe", "gc"]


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


def nw1(sample_vals, real_all_vals, real_target_vals):
    faithful = wasserstein_distance(real_all_vals, real_target_vals)
    w = wasserstein_distance(sample_vals, real_target_vals)
    return 100.0 * w / faithful


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000, help="pool size in the filename")
    ap.add_argument("--nfe", type=int, default=50)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    device = args.device
    thresholds = json.load(open(THRESHOLDS_JSON))
    te_thresh, mfe_thresh = thresholds["te_thresh"], thresholds["mfe_thresh"]

    df = pd.read_csv(ANNOTATED_CSV)
    joint_df = df[(df["te"] >= te_thresh) & (df["mfe"] >= mfe_thresh)].copy()
    df["gc"] = df["sequence"].apply(lambda s: sum(c in "GC" for c in s) / len(s))
    joint_df["gc"] = joint_df["sequence"].apply(lambda s: sum(c in "GC" for c in s) / len(s))
    real_all = {m: df[m].to_numpy() for m in METRICS}
    real_target = {m: joint_df[m].to_numpy() for m in METRICS}

    gru = BiGRUMRLPredictor(64, 2, 0.2)
    gru.load_state_dict(torch.load(os.path.join(PREDICTOR_DIR, "best.pt"), map_location=device, weights_only=True))
    gru.to(device).eval()
    scaler = json.load(open(os.path.join(PREDICTOR_DIR, "scaler.json")))

    @torch.no_grad()
    def predict_te(seqs, maxlen=50, batch=2048):
        preds = []
        for i in range(0, len(seqs), batch):
            chunk = seqs[i:i + batch]
            arrs, lens = [], []
            for s in chunk:
                arr, L = seq_to_onehot(s, maxlen)
                arrs.append(arr)
                lens.append(L)
            arrs_t = torch.from_numpy(np.stack(arrs)).to(device)
            lens_t = torch.tensor(lens, dtype=torch.long, device=device)
            preds.append(gru(arrs_t, lens_t).cpu().numpy())
        return np.concatenate(preds) * scaler["std"] + scaler["mean"]

    rows = []
    for m in METHODS:
        for g in GAMMAS:
            path = os.path.join(COMPARE_DIR, f"{m}_g{g}_n{args.n}_nfe{args.nfe}.txt")
            if not os.path.exists(path):
                print(f"  [skip] {m} g={g}: no file")
                continue
            seqs = load_seqs(path)
            te = predict_te(seqs)
            mfe = np.array([fold_mfe(s) for s in seqs])
            gc = np.array([sum(c in "GC" for c in s) / len(s) for s in seqs])
            vals = {"te": te, "mfe": mfe, "gc": gc}
            nw1s = {metric: nw1(vals[metric], real_all[metric], real_target[metric]) for metric in METRICS}
            mean_nw1 = float(np.mean(list(nw1s.values())))
            rows.append({"method": METHOD_LABELS[m], "gamma": g, "n": len(seqs),
                         "nw1_mrl": nw1s["te"], "nw1_mfe": nw1s["mfe"], "nw1_gc": nw1s["gc"],
                         "nw1_mean": mean_nw1})
            print(f"{METHOD_LABELS[m]:12s} g={g}  n={len(seqs)}  "
                  f"NW1(MRL/MFE/GC/mean)={nw1s['te']:.0f}/{nw1s['mfe']:.0f}/{nw1s['gc']:.0f}/{mean_nw1:.0f}")

    out_df = pd.DataFrame(rows)
    out_path = os.path.join(COMPARE_DIR, f"nw1_sweep_summary_n{args.n}.csv")
    out_df.to_csv(out_path, index=False)
    print(f"\nsaved -> {out_path}")


if __name__ == "__main__":
    main()
