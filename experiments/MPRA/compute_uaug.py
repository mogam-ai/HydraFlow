"""Upstream-AUG (uAUG) 3-mer frequency for the MPRA dual-target experiment.

uAUG = the "ATG" trinucleotide occurring anywhere in the 5'UTR (i.e. upstream
of the main ORF's own start codon). Upstream AUGs are known to suppress
initiation at the main ORF, so a well-designed high-translation-efficiency
UTR should be *depleted* in them relative to a random/full library. This axis
enters no training loss and no guidance head -- it's a predictor-independent
check on whether guidance moves sequences in the biologically correct
direction.

uAUG(%) = 100 * (total "ATG" occurrences across all sequences in a group) /
          (total 3-mer windows across all sequences in a group)
so a uniform-random 50nt sequence has an expected uAUG(%) of 100/64 = 1.5625%
(sanity check against the "real (all)" group, which should sit close to this
since the underlying library is a random synthetic MPRA library).

Uses every available sequence in each file (no subsampling -- uAUG needs no
model inference or folding, so there's no reason to throw away precision).

Usage:
    python compute_uaug.py
    python compute_uaug.py --compare-dir /path/to/compare
"""

import argparse
import glob
import json
import os

import pandas as pd

EXP_ROOT = os.environ.get("HYDRAFLOW_OUTPUT_ROOT", "./runs") + "/MPRA"
ANNOTATED_CSV = os.path.join(EXP_ROOT, "data", "annotated.csv")
THRESHOLDS_JSON = os.path.join(EXP_ROOT, "data", "thresholds.json")
COMPARE_DIR = os.path.join(EXP_ROOT, "compare")


def uaug_pct(seqs):
    """uAUG(%) over a list of same-or-varying-length sequences: total ATG
    occurrences / total 3-mer windows, pooled (not averaged per-sequence)."""
    hits, windows = 0, 0
    for s in seqs:
        L = len(s)
        if L < 3:
            continue
        windows += L - 2
        hits += sum(1 for i in range(L - 2) if s[i:i + 3] == "ATG")
    return 100.0 * hits / windows if windows else float("nan")


def load_seqs(path):
    seqs = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            # kozak_experiment.py files are "seq\thit"; plain generation
            # files are just "seq".
            seq = line.split("\t")[0]
            seqs.append(seq)
    return [s for s in seqs if len(s) == 50 and all(c in "ATGC" for c in s)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare-dir", default=COMPARE_DIR)
    args = ap.parse_args()

    thresholds = json.load(open(THRESHOLDS_JSON))
    te_thresh, mfe_thresh = thresholds["te_thresh"], thresholds["mfe_thresh"]
    df = pd.read_csv(ANNOTATED_CSV)
    joint_df = df[(df["te"] >= te_thresh) & (df["mfe"] >= mfe_thresh)]

    results = {}
    results["real (all)"] = {"n": len(df), "uaug_pct": uaug_pct(df["sequence"].tolist())}
    results["real (target, joint p80)"] = {"n": len(joint_df), "uaug_pct": uaug_pct(joint_df["sequence"].tolist())}

    txt_files = sorted(glob.glob(os.path.join(args.compare_dir, "*.txt")))
    for path in txt_files:
        name = os.path.basename(path)[:-4]
        seqs = load_seqs(path)
        if not seqs:
            print(f"  [skip] {name}: no valid sequences")
            continue
        results[name] = {"n": len(seqs), "uaug_pct": uaug_pct(seqs)}

    print(f"{'group':40s} {'n':>7s} {'uAUG(%)':>9s}")
    print("-" * 60)
    for name, r in results.items():
        print(f"{name:40s} {r['n']:7d} {r['uaug_pct']:9.4f}")

    out_path = os.path.join(args.compare_dir, "uaug_summary.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nsaved -> {out_path}")


if __name__ == "__main__":
    main()
