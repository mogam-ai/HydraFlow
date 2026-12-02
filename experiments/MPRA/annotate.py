"""Annotate the 50 nt MPRA dataset with MFE (ViennaRNA) and a
joint binary target y = 1{te >= te_p80} & {mfe >= mfe_p80} for a dual-property
(translation efficiency + looseness of secondary structure) class-conditional
generation experiment.  --mfe-direction low instead keeps the most structured
tail, giving the reversed-MFE target whose two criteria pull against each
other.

Usage:
    python annotate.py --in-tsv /path/to/mpra_raw.tsv
    python annotate.py --in-tsv /path/to/mpra_raw.tsv \
        --mfe-percentile 0.20 --mfe-direction low
"""

import argparse
import multiprocessing as mp

import numpy as np
import pandas as pd
import RNA


def fold_mfe(seq: str) -> float:
    fc = RNA.fold_compound(seq.replace("T", "U"))  # ViennaRNA expects RNA alphabet
    _, mfe = fc.mfe()
    return mfe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-tsv", required=True)
    ap.add_argument("--out-csv", default="annotated.csv")
    ap.add_argument("--te-percentile", type=float, default=0.80)
    ap.add_argument("--mfe-percentile", type=float, default=0.80)
    ap.add_argument("--mfe-direction", choices=["high", "low"], default="high",
                    help="which MFE tail the target selects. high (the paper's "
                         "target) keeps the least negative, least structured "
                         "sequences; low keeps the most structured, which makes "
                         "the two criteria pull against each other.")
    ap.add_argument("--n-workers", type=int, default=44)
    args = ap.parse_args()

    df = pd.read_csv(args.in_tsv, sep="\t")
    print(f"loaded {len(df)} rows from {args.in_tsv}")
    assert (df["utr5"].str.len() == 50).all(), "expected all sequences to be exactly 50nt"

    print(f"folding {len(df)} sequences with {args.n_workers} workers...")
    with mp.Pool(args.n_workers) as pool:
        mfe = pool.map(fold_mfe, df["utr5"].tolist(), chunksize=200)
    df["mfe"] = mfe
    print("folding done.")

    te_thresh = df["te"].quantile(args.te_percentile)
    mfe_thresh = df["mfe"].quantile(args.mfe_percentile)

    te_top = (df["te"] >= te_thresh)
    mfe_top = (df["mfe"] <= mfe_thresh if args.mfe_direction == "low"
               else df["mfe"] >= mfe_thresh)
    df["joint_target"] = (te_top & mfe_top).astype(int)

    print(f"\nte_thresh (p{args.te_percentile*100:.0f}) = {te_thresh:.4f}  "
          f"({te_top.mean()*100:.2f}% of data)")
    print(f"mfe_thresh (p{args.mfe_percentile*100:.0f}, keeping the "
          f"{'most' if args.mfe_direction == 'low' else 'least'}-structured tail) "
          f"= {mfe_thresh:.4f}  "
          f"({mfe_top.mean()*100:.2f}% of data)")
    print(f"joint_target==1: {df['joint_target'].sum()} / {len(df)} "
          f"({df['joint_target'].mean()*100:.3f}%)")
    print(f"corr(te, mfe) = {df['te'].corr(df['mfe']):.4f}")
    print(f"mfe describe:\n{df['mfe'].describe()}")

    df = df.rename(columns={"utr5": "sequence"})  # hydraflow.data hardcodes "sequence"
    df.to_csv(args.out_csv, index=False)
    print(f"\nsaved -> {args.out_csv}")

    thresholds = {
        "te_percentile": args.te_percentile, "te_thresh": float(te_thresh),
        "mfe_percentile": args.mfe_percentile, "mfe_thresh": float(mfe_thresh),
    }
    import json, os
    with open(os.path.join(os.path.dirname(args.out_csv) or ".", "thresholds.json"), "w") as f:
        json.dump(thresholds, f, indent=2)


if __name__ == "__main__":
    main()
