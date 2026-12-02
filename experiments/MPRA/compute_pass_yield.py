"""Throughput analysis for the MPRA experiment: joint/TE-only pass rate,
cost-corrected yield, and normalised-W1 on both the raw pool and the
pass-filtered subset.

Three analyses that a per-metric distribution comparison does not cover:

  1. Joint pass rate (TE>=p80 & MFE>=p80) and a TE-only pass rate, per
     method, at the real-data thresholds (not each method's own quantile).
     The TE-only column is a control: if predictor/posterior methods only
     win because there are two targets, their TE-only pass rate should not
     also beat CFG's -- it does, which rules that out.
  2. Cost-corrected yield = 100 * joint_pass_rate / forward_passes_per_step,
     where forward_passes_per_step is analytic (uncond=1, Logit-CFG/PFG/
     D-CFG/DGM-post=2, PG-rate=L+1=51 for L=50). This is the
     single number behind "guidance buys throughput, not fidelity, and only
     the 2-pass methods buy it at a profit."
  3. Normalised W1 (NW1) to the real joint-target subset, computed BOTH on
     the raw generated pool and on the subset that already passes the joint
     filter -- i.e. does guidance also improve the quality of what gets
     accepted, not just how much gets accepted.

Usage:
    python compute_pass_yield.py             # the n=5000 pools
    python compute_pass_yield.py --n 2000    # the earlier, smaller pools

uncond keeps its own --n-uncond because the joint pass rate it is there to
establish is a rare event at the baseline, and the 20k pool measures it with
far less noise than a 5k one would.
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

# (pool tag, forward passes per sampling step). L=50 -> PG-rate needs L+1=51.
# dgm_rate has no row of its own: it shares a network and a code path with
# pg and at gamma=1 is the same computation, so the paper reports one row.
METHOD_PASSES = [
    ("cond", 2), ("pfg", 2), ("dcfg", 2), ("pg", 51), ("dgm_post", 2),
]
METRICS = ["te", "mfe", "gc"]


def load_seqs(path):
    """Returns (valid, n_total). The pass rates below are fractions of the
    valid pool, so the discarded count has to travel with them; a method that
    passes often but emits mostly malformed sequences is not the same result."""
    seqs = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            seqs.append(line.split("\t")[0])
    valid = [s for s in seqs if len(s) == 50 and all(c in "ATGC" for c in s)]
    return valid, len(seqs)


def uaug_pct(seqs):
    """Total ATG occurrences / total 3-mer windows, pooled -- the same
    definition compute_uaug.py uses, duplicated here so a single pass can
    fill every column of the main table. A uniform-random sequence sits at
    100/64 = 1.5625%."""
    hits, windows = 0, 0
    for s in seqs:
        L = len(s)
        if L < 3:
            continue
        windows += L - 2
        hits += sum(1 for i in range(L - 2) if s[i:i + 3] == "ATG")
    return 100.0 * hits / windows if windows else float("nan")


def fold_mfe(seq):
    fc = RNA.fold_compound(seq.replace("T", "U"))
    _, mfe = fc.mfe()
    return mfe


def nw1(sample_vals, real_all_vals, real_target_vals):
    if len(sample_vals) < 2:
        return float("nan")
    faithful = wasserstein_distance(real_all_vals, real_target_vals)
    w = wasserstein_distance(sample_vals, real_target_vals)
    return 100.0 * w / faithful


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n", type=int, default=5000, help="pool size in the filename")
    ap.add_argument("--n-uncond", type=int, default=20000,
                    help="uncond pool size; larger because its pass rate is a rare event")
    ap.add_argument("--nfe", type=int, default=50)
    ap.add_argument("--gammas", type=float, nargs="+", default=[1.0],
                    help="guidance strengths to score; the pass rates are "
                         "only reported at gamma=1 in the main table, but the "
                         "sweep needs them at every strength")
    ap.add_argument("--fold-dir", default=None,
                    help="directory of fold0..fold{k-1} predictors. Given one, "
                         "every predictor-dependent column is computed once per "
                         "fold and reported as the fold mean, with its spread in "
                         "a parallel *_sd column. Omitted, the single fit in "
                         "PREDICTOR_DIR is used and the *_sd columns are 0.")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--only", nargs="+", default=None, metavar="TAG",
                    help="score only these method tags. The seed replicates "
                         "exist for one method at a time, so the sweep over "
                         "all of them has nothing to read for the others.")
    ap.add_argument("--pool-suffix", default="",
                    help="appended before .txt, e.g. _s43 for the seed-43 "
                         "replicate. The uncond pool keeps its own name.")
    args = ap.parse_args()
    device = args.device

    sfx = args.pool_suffix
    methods = [(t, p) for t, p in METHOD_PASSES
               if args.only is None or t in args.only]
    gen_files = ({} if args.only else
                 {"uncond": (f"uncond_g1.0_n{args.n_uncond}_nfe{args.nfe}.txt", 1)})
    for g in args.gammas:
        for tag, passes in methods:
            gen_files[f"{tag}_g{g:g}{sfx}"] = (
                f"{tag}_g{g}_n{args.n}_nfe{args.nfe}{sfx}.txt", passes)

    thresholds = json.load(open(THRESHOLDS_JSON))
    te_thresh, mfe_thresh = thresholds["te_thresh"], thresholds["mfe_thresh"]
    # The paper's target selects the least negative MFE; the reversed-MFE
    # target of Appendix E.4 selects the most negative, so thresholds.json
    # carries the direction and every MFE comparison goes through mfe_ok().
    mfe_direction = thresholds.get("mfe_direction", "high")
    if mfe_direction == "low":
        def mfe_ok(v): return v <= mfe_thresh
    else:
        def mfe_ok(v): return v >= mfe_thresh

    df = pd.read_csv(ANNOTATED_CSV)
    joint_df = df[(df["te"] >= te_thresh) & mfe_ok(df["mfe"])]
    df["gc"] = df["sequence"].apply(lambda s: sum(c in "GC" for c in s) / len(s))
    joint_df = joint_df.copy()
    joint_df["gc"] = joint_df["sequence"].apply(lambda s: sum(c in "GC" for c in s) / len(s))
    real_all = {m: df[m].to_numpy() for m in METRICS}
    real_target = {m: joint_df[m].to_numpy() for m in METRICS}
    target_label = ("real (target, joint p80)" if mfe_direction == "high"
                    else "real (target, te p80 & mfe p20)")
    print(f"real (all) n={len(df)}  {target_label} n={len(joint_df)}  "
          f"te_thresh={te_thresh:.4f}  mfe{'<=' if mfe_direction == 'low' else '>='}"
          f"{mfe_thresh:.4f}")

    # One entry per predictor fit. Without --fold-dir that is the single fit
    # the submission used, and every fold loop below runs exactly once.
    if args.fold_dir:
        fit_dirs = [os.path.join(args.fold_dir, f"fold{i}") for i in range(args.n_folds)]
    else:
        fit_dirs = [PREDICTOR_DIR]
    grus, scalers = [], []
    for d in fit_dirs:
        m = BiGRUMRLPredictor(64, 2, 0.2)
        m.load_state_dict(torch.load(os.path.join(d, "best.pt"), map_location=device, weights_only=True))
        m.to(device).eval()
        grus.append(m)
        scalers.append(json.load(open(os.path.join(d, "scaler.json"))))
    n_fits = len(grus)
    print(f"predictor fits: {n_fits} ({'5-fold ensemble' if args.fold_dir else 'single'})")

    @torch.no_grad()
    def predict_te_folds(seqs, maxlen=50, batch=2048):
        """Returns [n_fits, n_seqs] in the target's raw units.

        Each fit is kept separate rather than averaged: the table reports the
        mean of a metric over fits, not the metric of the mean prediction.
        Averaging first would shrink the predictions' spread and move every
        threshold-crossing count with it.
        """
        arrs, lens = zip(*(seq_to_onehot(s, maxlen) for s in seqs))
        arrs_t = torch.from_numpy(np.stack(arrs))
        lens_t = torch.tensor(lens, dtype=torch.long)
        out = np.zeros((n_fits, len(seqs)), dtype=np.float64)
        for fi, (gru, scaler) in enumerate(zip(grus, scalers)):
            preds = []
            for i in range(0, len(seqs), batch):
                a = arrs_t[i:i + batch].to(device)
                l = lens_t[i:i + batch].to(device)
                preds.append(gru(a, l).cpu().numpy())
            out[fi] = np.concatenate(preds) * scaler["std"] + scaler["mean"]
        return out

    def agg(values):
        """Fold mean and spread. ddof=1 is undefined for a single fit, so the
        single-predictor path reports a spread of 0 rather than nan."""
        a = np.asarray(values, dtype=np.float64)
        return float(a.mean()), float(a.std(ddof=1)) if a.size > 1 else 0.0

    # The two real pools, as the rows every generated row is read against.
    #
    # Reported on the measured TE, which is the assay's own answer and the
    # quantity both thresholds are quantiles of. So real (target) is 100%
    # joint by construction, and that is what these rows state.
    #
    # Scored a second time through the BiGRU into *_pred columns, because the
    # generated rows have no assay measurement and are scored by that
    # predictor instead. The two disagree sharply on this subset: the BiGRU
    # passes only ~71% of sequences the assay puts on target. real (all)
    # barely moves (6.37% vs 5.95%), which places the shrinkage in the
    # high-MRL tail the target subset consists of. Worth keeping in view when
    # reading a generated pool's pass rate, since that pool is scored by the
    # predictor rather than by the assay.
    rows = []
    for label, sub in (("real (all)", df), (target_label, joint_df)):
        mfe_r, gc_r = sub["mfe"].to_numpy(), sub["gc"].to_numpy()
        te_meas = sub["te"].to_numpy()
        te_pred_pf = predict_te_folds(sub["sequence"].tolist())
        mfe_pass_r = mfe_ok(mfe_r)
        jp_meas = (te_meas >= te_thresh) & mfe_pass_r
        mean_te_pred, mean_te_pred_sd = agg([t.mean() for t in te_pred_pf])
        joint_pred, joint_pred_sd = agg(
            [100.0 * ((t >= te_thresh) & mfe_pass_r).mean() for t in te_pred_pf])
        te_only_pred, te_only_pred_sd = agg(
            [100.0 * (t >= te_thresh).mean() for t in te_pred_pf])
        rows.append({
            "method": label, "n": len(sub), "n_total": len(sub),
            "mean_te": float(np.mean(te_meas)),
            "mean_te_pred": mean_te_pred, "mean_te_pred_sd": mean_te_pred_sd,
            "mean_mfe": float(np.mean(mfe_r)), "mean_gc": float(np.mean(gc_r)),
            "uaug_pct": uaug_pct(sub["sequence"].tolist()),
            "invalid_pct": 0.0, "forward_passes": float("nan"),
            "joint_pass_rate_pct": 100.0 * jp_meas.mean(),
            "te_only_pass_rate_pct": 100.0 * (te_meas >= te_thresh).mean(),
            "mfe_only_pass_rate_pct": 100.0 * mfe_pass_r.mean(),
            "joint_pass_rate_pct_pred": joint_pred,
            "joint_pass_rate_pct_pred_sd": joint_pred_sd,
            "te_only_pass_rate_pct_pred": te_only_pred,
            "te_only_pass_rate_pct_pred_sd": te_only_pred_sd,
            "n_pass": int(jp_meas.sum()), "yield": float("nan"),
            # NW1 keeps the measured TE here. The scale is defined by these
            # two rows -- real (all) is 100 and real (target) is 0 -- and
            # feeding the predictor's estimate in would move the anchors off
            # those values.
            **{f"raw_nw1_{m}": nw1(v, real_all[m], real_target[m])
               for m, v in zip(METRICS, (te_meas, mfe_r, gc_r))},
            **{f"filt_nw1_{m}": nw1(v[jp_meas], real_all[m], real_target[m])
               for m, v in zip(METRICS, (te_meas, mfe_r, gc_r))},
        })
        r = rows[-1]
        print(f"{label:24s} n={len(sub):6d}  "
              f"joint={r['joint_pass_rate_pct']:6.2f}% (BiGRU {r['joint_pass_rate_pct_pred']:6.2f}%)  "
              f"te_only={r['te_only_pass_rate_pct']:6.2f}% (BiGRU {r['te_only_pass_rate_pct_pred']:6.2f}%)  "
              f"mfe_only={r['mfe_only_pass_rate_pct']:6.2f}%  "
              f"MRL={r['mean_te']:.3f} (BiGRU {r['mean_te_pred']:.3f})  "
              f"uAUG={r['uaug_pct']:.2f}%")

    for name, (fname, forward_passes) in gen_files.items():
        path = os.path.join(COMPARE_DIR, fname)
        if not os.path.exists(path):
            print(f"  [skip] {name}: no file at {path}")
            continue
        seqs, n_total = load_seqs(path)
        invalid_pct = 100.0 * (n_total - len(seqs)) / max(n_total, 1)
        if not seqs:
            # Not a missing file: the method ran and emitted nothing usable.
            # On the reversed-MFE target the classifier-free methods leave
            # positions still masked at t=1 for every sample at gamma>=2, so
            # the row has to survive and say 100% invalid rather than vanish.
            rows.append({"method": name, "n": 0, "n_total": n_total,
                         "invalid_pct": invalid_pct,
                         "forward_passes": forward_passes})
            print(f"{name:16s} n={0:6d}/{n_total:6d} (invalid={invalid_pct:5.2f}%)  "
                  f"fwd={forward_passes:3d}  no valid sequence; all other "
                  f"columns undefined")
            continue
        te_pf = predict_te_folds(seqs)
        mfe = np.array([fold_mfe(s) for s in seqs])
        gc = np.array([sum(c in "GC" for c in s) / len(s) for s in seqs])

        # MFE and GC come from ViennaRNA and from the string itself, so they
        # are identical under every fit; only the TE-derived columns move.
        # MFE-only is the other half of the control. TE-only alone cannot say
        # whether a method gains on the joint target by moving MRL, by moving
        # MFE, or by moving both; the two marginals together do.
        mfe_only_pass = mfe_ok(mfe)
        mfe_only_pass_rate = 100.0 * mfe_only_pass.mean()

        per_fit = []
        for te in te_pf:
            joint_pass = (te >= te_thresh) & mfe_only_pass
            n_pass_f = int(joint_pass.sum())
            d = {
                "joint": 100.0 * joint_pass.mean(),
                "te_only": 100.0 * (te >= te_thresh).mean(),
                "mean_te": float(te.mean()),
                "n_pass": n_pass_f,
            }
            for m, v in zip(METRICS, (te, mfe, gc)):
                d[f"raw_nw1_{m}"] = nw1(v, real_all[m], real_target[m])
                d[f"filt_nw1_{m}"] = (nw1(v[joint_pass], real_all[m], real_target[m])
                                      if n_pass_f >= 10 else float("nan"))
            per_fit.append(d)

        def over_fits(key):
            return agg([d[key] for d in per_fit])

        joint_pass_rate, joint_sd = over_fits("joint")
        te_only_pass_rate, te_only_sd = over_fits("te_only")
        mean_te, mean_te_sd = over_fits("mean_te")
        yield_ = joint_pass_rate / forward_passes
        n_pass = int(round(np.mean([d["n_pass"] for d in per_fit])))

        nw1_cols = {}
        for key in [f"{kind}_nw1_{m}" for kind in ("raw", "filt") for m in METRICS]:
            nw1_cols[key], nw1_cols[f"{key}_sd"] = over_fits(key)

        row = {
            "method": name, "n": len(seqs), "n_total": n_total,
            "mean_te": mean_te, "mean_te_sd": mean_te_sd,
            "mean_mfe": float(np.mean(mfe)),
            "mean_gc": float(np.mean(gc)), "uaug_pct": uaug_pct(seqs),
            "invalid_pct": invalid_pct, "forward_passes": forward_passes,
            "joint_pass_rate_pct": joint_pass_rate,
            "joint_pass_rate_pct_sd": joint_sd,
            "te_only_pass_rate_pct": te_only_pass_rate,
            "te_only_pass_rate_pct_sd": te_only_sd,
            "mfe_only_pass_rate_pct": mfe_only_pass_rate,
            "n_pass": n_pass, "yield": yield_,
            **nw1_cols,
        }
        rows.append(row)
        print(f"{name:16s} n={len(seqs):6d}/{n_total:6d} (invalid={invalid_pct:5.2f}%)  fwd={forward_passes:3d}  "
              f"joint={joint_pass_rate:5.1f}+-{joint_sd:.1f}%  te_only={te_only_pass_rate:5.1f}+-{te_only_sd:.1f}%  "
              f"mfe_only={mfe_only_pass_rate:5.1f}%  "
              f"yield={yield_:6.2f}  raw_NW1(te/mfe/gc)="
              f"{nw1_cols['raw_nw1_te']:.1f}+-{nw1_cols['raw_nw1_te_sd']:.1f}/"
              f"{nw1_cols['raw_nw1_mfe']:.0f}/{nw1_cols['raw_nw1_gc']:.0f}  "
              f"MRL={mean_te:.3f}+-{mean_te_sd:.3f}")

    out_df = pd.DataFrame(rows)
    suffix = ("" if args.gammas == [1.0] else "_sweep") + sfx
    out_path = os.path.join(COMPARE_DIR, f"pass_yield_summary_n{args.n}{suffix}.csv")
    out_df.to_csv(out_path, index=False)
    print(f"\nsaved -> {out_path}")


if __name__ == "__main__":
    main()
