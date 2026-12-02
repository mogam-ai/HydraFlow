"""Score generated pools with a 5-fold BiGRU ensemble, for the
predictor-dependence check.

Each of the 5 fold models scores every pool independently, so the reported
improvement carries a fold-to-fold error bar: if guided > uncond holds for
all 5 folds, the ranking does not depend on which predictor fit you happen
to train.

Run it twice with two ensembles and concatenate the CSVs:

  internal  -- 5-fold on the paper's own annotated.csv (te, 50nt)
  external  -- 5-fold on polysome_vl.csv (rl, 25-100nt), which shares ZERO
               sequences with annotated.csv, so it never saw anything the
               generator was trained on

The two targets are on different scales (te ~6.5+-1.6, rl ~5.3+-1.4), so raw
means are not comparable across ensembles. With --real-csv, each pool also
gets `nw1_mrl_mean`/`nw1_mrl_sd`: the paper's normalized W1, averaged over the
five folds with their spread. `delta_vs_real_sd` is kept as a secondary,
effect-size view of the same thing.

Which reference cloud that nW1 is measured against is a choice, and the two
answers differ by several points:

  --measured-ref-col te   reference is the measured MRL of the real library,
                          the convention of compute_nw1_sweep.py and of the
                          paper's main tables. Only available to the internal
                          ensemble, which predicts that same target.
  (default)               reference is this ensemble's own predictions, so the
                          units cancel. The external ensemble predicts a
                          differently scaled target (rl), so it has no other
                          option -- and that is the only convention in which
                          the two ensembles can be compared with each other.

Usage:
    python score_pools_5fold.py \
        --fold-dir ./runs/predictor_5fold_internal --predictor-name internal \
        --maxlen 50 --real-csv annotated.csv --real-seq-col sequence \
        --generated-txt compare/*.txt --out-csv scores_internal.csv
"""

import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd
import torch
from scipy.stats import wasserstein_distance

from hydraflow.predictor.gru_predictor import BiGRUMRLPredictor, seq_to_onehot

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def load_fold_models(fold_dir: str, n_folds: int, hidden_size: int, num_layers: int, dropout: float):
    models, scalers = [], []
    for i in range(n_folds):
        d = os.path.join(fold_dir, f"fold{i}")
        m = BiGRUMRLPredictor(hidden_size, num_layers, dropout)
        m.load_state_dict(torch.load(os.path.join(d, "best.pt"), map_location=DEVICE, weights_only=True))
        m.to(DEVICE).eval()
        models.append(m)
        with open(os.path.join(d, "scaler.json")) as f:
            scalers.append(json.load(f))
    return models, scalers


@torch.no_grad()
def predict_all_folds(seqs, models, scalers, maxlen: int, batch: int = 2048) -> np.ndarray:
    """Returns [n_folds, n_seqs] predictions in the target's raw units."""
    arrs, lens = zip(*(seq_to_onehot(s, maxlen) for s in seqs))
    arrs_t = torch.from_numpy(np.stack(arrs))
    lens_t = torch.tensor(lens, dtype=torch.long)

    out = np.zeros((len(models), len(seqs)), dtype=np.float64)
    for fi, (model, scaler) in enumerate(zip(models, scalers)):
        preds = []
        for i in range(0, len(seqs), batch):
            a = arrs_t[i:i + batch].to(DEVICE)
            l = lens_t[i:i + batch].to(DEVICE)
            preds.append(model(a, l).cpu().numpy())
        out[fi] = np.concatenate(preds) * scaler["std"] + scaler["mean"]
    return out


def read_pool(path: str, seqlen: int = 50):
    """One sequence per line; '#' header lines and blanks skipped.

    Sequences that did not decode to `seqlen` pure ATGC nucleotides are
    dropped, the same filter compute_nw1_sweep.py applies, so that a pool
    means the same set of sequences here as in the paper's main tables.
    Without it the gamma=3 classifier-free pools carry their ~10% invalid
    samples into the distance.
    """
    with open(path) as f:
        seqs = [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
    return [s for s in seqs if len(s) == seqlen and all(c in "ATGC" for c in s)]


def parse_pool_name(path: str):
    """`dgm_post_g2.0_n5000_nfe50.txt` -> ('dgm_post', 2.0)."""
    base = os.path.basename(path)
    m = re.match(r"(.+?)_g([\d.]+)_n\d+", base)
    return (m.group(1), float(m.group(2))) if m else (base, float("nan"))


def nw1_per_fold(pool_pf, all_pf, target_pf):
    """Normalized W1 per fold, in that fold's own output space.

    nW1 = 100 * W1(pool, target) / W1(real_all, target), the same convention
    as compute_nw1_sweep.py. Because numerator and denominator are both
    computed from one fold's predictions, the predictor's units cancel --
    which is what makes two ensembles trained on differently-scaled targets
    directly comparable.
    """
    out = []
    for f in range(pool_pf.shape[0]):
        faithful = wasserstein_distance(all_pf[f], target_pf[f])
        out.append(100.0 * wasserstein_distance(pool_pf[f], target_pf[f]) / faithful)
    return np.asarray(out)


def summarize(per_fold: np.ndarray) -> dict:
    """per_fold: [n_folds, n_seqs] -> pool-level stats."""
    pool_mean_per_fold = per_fold.mean(axis=1)          # [n_folds] each fold's verdict
    ensemble_per_seq = per_fold.mean(axis=0)            # [n_seqs]
    return {
        "n": int(per_fold.shape[1]),
        "ensemble_mean": float(ensemble_per_seq.mean()),
        "fold_std": float(pool_mean_per_fold.std(ddof=1)),
        "fold_min": float(pool_mean_per_fold.min()),
        "fold_max": float(pool_mean_per_fold.max()),
        "seq_sd": float(ensemble_per_seq.std()),
        "mean_fold_disagreement": float(per_fold.std(axis=0).mean()),
        **{f"fold{i}_mean": float(v) for i, v in enumerate(pool_mean_per_fold)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold-dir", required=True)
    ap.add_argument("--predictor-name", required=True, help="label for this ensemble, e.g. internal/external")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--maxlen", type=int, default=50)
    ap.add_argument("--hidden-size", type=int, default=64)
    ap.add_argument("--num-layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--generated-txt", nargs="+", required=True)
    ap.add_argument("--real-csv", default=None, help="real sequences to use as the reference row")
    ap.add_argument("--real-seq-col", default="sequence")
    ap.add_argument("--real-target-col", default=None, help="measured target, for a sanity correlation")
    ap.add_argument("--target-subset-col", default="joint_target",
                    help="0/1 column marking the target subset nW1 is measured against")
    ap.add_argument("--measured-ref-col", default=None,
                    help="column of measured MRL to use as the reference cloud "
                         "instead of this ensemble's own predictions. This is the "
                         "convention of compute_nw1_sweep.py and of the paper's "
                         "main tables, so it only makes sense for an ensemble "
                         "trained on that same measured target. The reference "
                         "then uses the whole library, not --real-sample.")
    ap.add_argument("--real-sample", type=int, default=20000, help="subsample the real set for speed")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-csv", required=True)
    args = ap.parse_args()

    models, scalers = load_fold_models(
        args.fold_dir, args.n_folds, args.hidden_size, args.num_layers, args.dropout
    )

    # --real-csv may be a glob-free path; --generated-txt may arrive unexpanded
    pools = sorted(p for pat in args.generated_txt for p in (glob.glob(pat) or [pat]))

    rows = []
    real_mean = real_sd = None
    all_pf = target_pf = None
    if args.real_csv:
        full = pd.read_csv(args.real_csv).dropna(subset=[args.real_seq_col])

        # nW1 needs both reference clouds scored by the SAME folds as the
        # pools, unless --measured-ref-col puts them on the measured scale.
        # Tiling the one measured cloud across folds keeps nw1_per_fold
        # unchanged: only the numerator then varies from fold to fold.
        n_f = len(models)
        if args.target_subset_col in full.columns:
            tgt = full[full[args.target_subset_col] == 1]
            target_pf = (np.tile(tgt[args.measured_ref_col].to_numpy(), (n_f, 1))
                         if args.measured_ref_col else
                         predict_all_folds(tgt[args.real_seq_col].tolist(), models, scalers, args.maxlen))
            print(f"target subset: n={len(tgt)} ({100*len(tgt)/len(full):.2f}% of {len(full)})")

        df = full.sample(n=args.real_sample, random_state=args.seed) if args.real_sample and len(full) > args.real_sample else full
        preds = predict_all_folds(df[args.real_seq_col].tolist(), models, scalers, args.maxlen)
        # The measured denominator needs no GPU, so it uses the whole library
        # exactly as compute_nw1_sweep.py does rather than the subsample the
        # prediction-space statistics below are drawn from.
        all_pf = (np.tile(full[args.measured_ref_col].to_numpy(), (n_f, 1))
                  if args.measured_ref_col else preds)
        stats = summarize(preds)
        real_mean, real_sd = stats["ensemble_mean"], stats["seq_sd"]
        if target_pf is not None:
            nw = nw1_per_fold(preds, all_pf, target_pf)
            stats["nw1_mrl_mean"], stats["nw1_mrl_sd"] = float(nw.mean()), float(nw.std(ddof=1))
        if args.real_target_col and args.real_target_col in df.columns:
            measured = df[args.real_target_col].to_numpy()
            stats["pearson_vs_measured"] = float(np.corrcoef(preds.mean(axis=0), measured)[0, 1])
            stats["measured_mean"] = float(measured.mean())
        rows.append({"predictor": args.predictor_name, "pool": "real", "method": "real",
                     "gamma": float("nan"), **stats})
        print(f"real: n={stats['n']} mean={real_mean:.4f} sd={real_sd:.4f} "
              f"fold_std={stats['fold_std']:.4f}")

    for path in pools:
        seqs = read_pool(path)
        if not seqs:
            print(f"  [skip] {os.path.basename(path)}: no sequences")
            continue
        method, gamma = parse_pool_name(path)
        pool_pf = predict_all_folds(seqs, models, scalers, args.maxlen)
        stats = summarize(pool_pf)
        if real_mean is not None:
            stats["delta_vs_real"] = stats["ensemble_mean"] - real_mean
            stats["delta_vs_real_sd"] = stats["delta_vs_real"] / real_sd
        if target_pf is not None:
            nw = nw1_per_fold(pool_pf, all_pf, target_pf)
            stats["nw1_mrl_mean"], stats["nw1_mrl_sd"] = float(nw.mean()), float(nw.std(ddof=1))
        rows.append({"predictor": args.predictor_name, "pool": os.path.basename(path),
                     "method": method, "gamma": gamma, **stats})
        nw1_txt = (f"  nW1={stats['nw1_mrl_mean']:.1f}+-{stats['nw1_mrl_sd']:.1f}"
                   if "nw1_mrl_mean" in stats else "")
        print(f"{method} g={gamma}: n={stats['n']} mean={stats['ensemble_mean']:.4f}"
              f"+-{stats['fold_std']:.4f}{nw1_txt}")

    out = pd.DataFrame(rows)
    out.to_csv(args.out_csv, index=False)
    print(f"\nsaved -> {args.out_csv}  ({len(out)} rows)")


if __name__ == "__main__":
    main()
