"""Self- and reference-diversity for the 50 nt pools.

self-diversity = min edit distance from a sequence to any *other* sequence in
the same pool, so it detects a method collapsing onto a few motifs.
ref-diversity = min edit distance to the real joint-target subset, so it
detects a method copying training sequences rather than designing new ones.

Both are O(n_query x n_pool) edit distances, which is why the pool is
subsampled. Self-diversity in particular is not comparable across different
subsample sizes -- min distance to a smaller set can only grow -- so every
method is scored with the same --n-query and --n-ref, and those sizes are
recorded in the output CSV.

Usage:
    python compute_diversity.py --n 5000
    python compute_diversity.py --n 5000 --n-query 1000     # faster pass
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

from hydraflow.analysis.validation import compute_diversity

EXP_ROOT = os.environ.get("HYDRAFLOW_OUTPUT_ROOT", "./runs") + "/MPRA"
ANNOTATED_CSV = os.path.join(EXP_ROOT, "data", "annotated.csv")
THRESHOLDS_JSON = os.path.join(EXP_ROOT, "data", "thresholds.json")
COMPARE_DIR = os.path.join(EXP_ROOT, "compare")

# (pool tag, display name). DGM-rate is absent by design: it shares a network
# and a code path with PG-rate, so at gamma=1 it is the same computation.
METHODS = [
    ("uncond", "uncond", [1.0]),
    ("cond", "Logit-CFG", [1.0, 2.0, 3.0]),
    ("pfg", "PFG", [1.0, 2.0, 3.0]),
    ("dcfg", "D-CFG", [1.0, 2.0, 3.0]),
    ("pg", "PG-rate / DGM-rate", [1.0, 2.0, 3.0]),
    ("dgm_post", "DGM-post", [1.0, 2.0, 3.0]),
]


def load_pool(tag, gamma, n, nfe, seed=None):
    suffix = "" if seed is None else f"_s{seed}"
    path = os.path.join(COMPARE_DIR, f"{tag}_g{gamma}_n{n}_nfe{nfe}{suffix}.txt")
    if not os.path.exists(path):
        return None, path, 0
    with open(path) as f:
        seqs = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    valid = [s for s in seqs if len(s) == 50 and all(c in "ATGC" for c in s)]
    return valid, path, len(seqs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000, help="pool size in the filename")
    ap.add_argument("--nfe", type=int, default=50)
    ap.add_argument("--n-query", type=int, default=2000,
                    help="sequences scored per pool; fixed across methods")
    ap.add_argument("--n-ref", type=int, default=2000,
                    help="real target sequences used as the reference set")
    ap.add_argument("--seed", type=int, default=0, help="subsampling seed")
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()
    rng = np.random.RandomState(args.seed)

    th = json.load(open(THRESHOLDS_JSON))
    df = pd.read_csv(ANNOTATED_CSV)
    target = df[(df["te"] >= th["te_thresh"]) & (df["mfe"] >= th["mfe_thresh"])]
    ref_all = target["sequence"].tolist()
    ref = [ref_all[i] for i in rng.choice(len(ref_all), min(args.n_ref, len(ref_all)),
                                          replace=False)]
    print(f"reference set: {len(ref)} of {len(ref_all)} real joint-target sequences")

    rows = []
    jobs = [(tag, name, g, None) for tag, name, gammas in METHODS for g in gammas]
    jobs.append(("dgm_post", "DGM-post (seed 43)", 1.0, 43))

    for tag, name, gamma, seed in jobs:
        pool, path, n_total = load_pool(tag, gamma, args.n, args.nfe, seed)
        if pool is None:
            print(f"  [skip] {os.path.basename(path)}: not found")
            continue
        if len(pool) < args.n_query:
            print(f"  [warn] {tag} g={gamma}: only {len(pool)} valid, "
                  f"scoring all of them (not comparable to the others)")
        idx = rng.choice(len(pool), min(args.n_query, len(pool)), replace=False)
        query = [pool[i] for i in idx]
        self_d, ref_d = compute_diversity(query, ref_seqs=ref,
                                          n_jobs=args.n_jobs, use_tqdm=False)
        row = {
            "method": name, "tag": tag, "gamma": gamma, "seed": seed or 42,
            "n_valid": len(pool), "n_total": n_total,
            "invalid_pct": 100.0 * (n_total - len(pool)) / max(n_total, 1),
            "n_query": len(query), "n_ref": len(ref),
            "self_diversity_mean": float(np.mean(self_d)),
            "self_diversity_sd": float(np.std(self_d, ddof=1)),
            "ref_diversity_mean": float(np.mean(ref_d)) if ref_d else float("nan"),
            "ref_diversity_sd": float(np.std(ref_d, ddof=1)) if ref_d else float("nan"),
        }
        rows.append(row)
        print(f"{name:22s} g={gamma}  self={row['self_diversity_mean']:5.2f}"
              f"  ref={row['ref_diversity_mean']:5.2f}  (n_valid={len(pool)})")

    # the real pools themselves, as the scale both metrics should be read against
    for label, seqs in (("real (all)", df["sequence"].tolist()),
                        ("real (target)", ref_all)):
        idx = rng.choice(len(seqs), min(args.n_query, len(seqs)), replace=False)
        query = [seqs[i] for i in idx]
        self_d, ref_d = compute_diversity(query, ref_seqs=ref,
                                          n_jobs=args.n_jobs, use_tqdm=False)
        rows.append({
            "method": label, "tag": "real", "gamma": np.nan, "seed": np.nan,
            "n_valid": len(seqs), "n_total": len(seqs), "invalid_pct": 0.0,
            "n_query": len(query), "n_ref": len(ref),
            "self_diversity_mean": float(np.mean(self_d)),
            "self_diversity_sd": float(np.std(self_d, ddof=1)),
            "ref_diversity_mean": float(np.mean(ref_d)) if ref_d else float("nan"),
            "ref_diversity_sd": float(np.std(ref_d, ddof=1)) if ref_d else float("nan"),
        })
        print(f"{label:22s}        self={rows[-1]['self_diversity_mean']:5.2f}"
              f"  ref={rows[-1]['ref_diversity_mean']:5.2f}")

    out = os.path.join(COMPARE_DIR, f"diversity_summary_n{args.n}.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
