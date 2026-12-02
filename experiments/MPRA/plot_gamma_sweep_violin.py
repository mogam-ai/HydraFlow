"""Violin-panel view of the MPRA dual-target guidance-strength sweep
(Logit-CFG, PFG, D-CFG, PG-rate, DGM-post at gamma=1,2,3) on TE/MFE/GC,
mirroring plot_metric_comparison.py's compute/plot split and style, but
grouped by (method, gamma) instead of by method alone.

Usage:
    python plot_gamma_sweep_violin.py             # the n=5000 pools
    python plot_gamma_sweep_violin.py --n 2000    # the earlier pools
    python plot_gamma_sweep_violin.py --plot-only
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import RNA
import torch
from rapidfuzz import process as rf_process
from rapidfuzz.distance import Levenshtein

from hydraflow.predictor.gru_predictor import seq_to_onehot
from hydraflow.predictor.gru_predictor import BiGRUMRLPredictor

EXP_ROOT = os.environ.get("HYDRAFLOW_OUTPUT_ROOT", "./runs") + "/MPRA"
ANNOTATED_CSV = os.path.join(EXP_ROOT, "data", "annotated.csv")
THRESHOLDS_JSON = os.path.join(EXP_ROOT, "data", "thresholds.json")
PREDICTOR_DIR = os.path.join(EXP_ROOT, "predictor_bigru_te")
OUT_DIR = os.path.join(EXP_ROOT, "compare")

METHODS = ["cond", "pfg", "dcfg", "pg", "dgm_post"]
GAMMAS = [1.0, 2.0, 3.0]
METHOD_LABELS = {
    "cond": "Logit-CFG", "pfg": "PFG", "dcfg": "D-CFG",
    "pg": "PG-rate", "dgm_post": "DGM-post",
}
METHOD_BASE_COLORS = {
    "cond": "#DD8452", "pfg": "#937860", "dcfg": "#CCB974",
    "pg": "#55A868", "dgm_post": "#8172B2",
}
GAMMA_ALPHA = {1.0: 0.45, 2.0: 0.70, 3.0: 0.95}

def gen_files(n, nfe=50):
    return {f"{m}_g{g}": os.path.join(OUT_DIR, f"{m}_g{g}_n{n}_nfe{nfe}.txt")
            for m in METHODS for g in GAMMAS}

METRICS = ["TE", "mfe", "gc_ratio", "self_div", "ref_div"]
METRIC_LABELS = {"TE": "MRL (BiGRU)", "mfe": "MFE (folded)", "gc_ratio": "GC ratio",
                 "self_div": "self-diversity (edit)", "ref_div": "ref-diversity (edit)"}
# Axis limits from percentiles instead of min/max, for the two diversity
# panels only. Both are minima over thousands of candidates, so they
# concentrate in a narrow band, and the few extreme points come from
# near-duplicate pairs inside the real MPRA library rather than from any
# generated pool -- 2 to 4 sequences out of 68000 were stretching the axis
# over three times the range the distributions occupy. MRL/MFE/GC keep
# min/max, where the tails are part of what the panel is showing.
CLIP_PCT = {"self_div": (0.1, 99.9), "ref_div": (0.1, 99.9)}
REF_LABELS = {"data": "real (all)", "cond_data": "real (joint≥thresh)"}
REF_COLORS = {"data": "#888888", "cond_data": "#444444"}

REF_GROUPS = ["data", "cond_data"]
REF_TICKS = {"data": "all", "cond_data": "target"}
# The two real pools lead the axis so their full distributions, not just
# their means, can be compared against every generated group.
GROUP_ORDER = REF_GROUPS + [f"{m}_g{g}" for m in METHODS for g in GAMMAS]


def load_seqs(path, n, seed=42):
    with open(path) as f:
        lines = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    valid = [s for s in lines if len(s) == 50 and all(c in "ATGC" for c in s)]
    invalid_pct = 100.0 * (len(lines) - len(valid)) / max(len(lines), 1)
    rng = np.random.RandomState(seed)
    if len(valid) > n:
        idx = rng.choice(len(valid), n, replace=False)
        valid = [valid[i] for i in idx]
    return valid, invalid_pct


def min_edit_dists(query, pool, exclude_self):
    """Per-sequence minimum Levenshtein distance from each query to the pool.

    exclude_self=True masks the diagonal, so a sequence is not its own nearest
    neighbour; that is the self-diversity definition. A genuine duplicate
    elsewhere in the pool still scores 0, which is the collapse this metric is
    meant to catch.

    Both distances shrink as the pool grows -- a minimum over more candidates
    can only fall -- so they are comparable across groups only at a fixed pool
    size. The caller subsamples every group to the same size for that reason.
    """
    d = rf_process.cdist(query, pool, scorer=Levenshtein.distance,
                         workers=-1, dtype=np.int32)
    if exclude_self:
        np.fill_diagonal(d[:, :len(query)], np.iinfo(np.int32).max)
    return d.min(axis=1)


def fold_mfe(seq):
    fc = RNA.fold_compound(seq.replace("T", "U"))
    _, mfe = fc.mfe()
    return mfe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-group", type=int, default=2000,
                    help="sequences drawn per violin; fixed across groups")
    ap.add_argument("--n", type=int, default=5000, help="pool size in the filename")
    ap.add_argument("--nfe", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--div-n", type=int, default=4000,
                    help="pool size for both diversity metrics, fixed across "
                         "groups because a min distance is not comparable "
                         "across different pool sizes")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--fold-dir", default=None,
                    help="directory of fold0..fold{k-1} predictors. Given one, "
                         "the MRL panel pools every fit's prediction of every "
                         "sequence instead of reading a single fit, so the "
                         "panel means equal the fold means the tables report. "
                         "Pooling rather than averaging the fits per sequence "
                         "is deliberate: an average would shrink the spread "
                         "the violin exists to show.")
    ap.add_argument("--n-folds", type=int, default=5)
    args = ap.parse_args()
    device = args.device

    detail_path = os.path.join(OUT_DIR, f"gamma_sweep_violin_detail_n{args.n}.parquet")
    invalid_path = os.path.join(OUT_DIR, f"gamma_sweep_violin_invalid_pct_n{args.n}.json")

    if args.plot_only:
        long_df = pd.read_parquet(detail_path)
        invalid_pct = json.load(open(invalid_path))
        print(f"[plot-only] loaded {len(long_df)} rows, groups={sorted(long_df['group'].unique())}")
        write_outputs(long_df, invalid_pct, args.n)
        return

    thresholds = json.load(open(THRESHOLDS_JSON))
    te_thresh, mfe_thresh = thresholds["te_thresh"], thresholds["mfe_thresh"]

    df = pd.read_csv(ANNOTATED_CSV)
    rng = np.random.RandomState(args.seed)

    def sample_df(sub, n):
        idx = rng.choice(len(sub), min(n, len(sub)), replace=False)
        return sub.iloc[idx]

    data_df = sample_df(df, args.n_per_group)
    joint_df = sample_df(df[(df["te"] >= te_thresh) & (df["mfe"] >= mfe_thresh)], args.n_per_group)

    seqs_by_group = {
        "data": data_df["sequence"].tolist(),
        "cond_data": joint_df["sequence"].tolist(),
    }
    invalid_pct = {}
    for name, path in gen_files(args.n, args.nfe).items():
        if os.path.exists(path):
            seqs, pct = load_seqs(path, args.n_per_group, args.seed)
            seqs_by_group[name] = seqs
            invalid_pct[name] = pct
            print(f"  loaded {name}: {len(seqs)} (invalid={pct:.2f}%) from {path}")
        else:
            print(f"  [skip] {name}: no file at {path}")

    fit_dirs = ([os.path.join(args.fold_dir, f"fold{i}") for i in range(args.n_folds)]
                if args.fold_dir else [PREDICTOR_DIR])
    grus, scalers = [], []
    for d in fit_dirs:
        m = BiGRUMRLPredictor(64, 2, 0.2)
        m.load_state_dict(torch.load(os.path.join(d, "best.pt"), map_location=device, weights_only=True))
        m.to(device).eval()
        grus.append(m)
        scalers.append(json.load(open(os.path.join(d, "scaler.json"))))
    print(f"predictor fits: {len(grus)} "
          f"({'5-fold, pooled' if args.fold_dir else 'single'})")

    @torch.no_grad()
    def predict_te(seqs, maxlen=50, batch=2048):
        """Returns [n_fits, n_seqs] in raw MRL units."""
        out = np.zeros((len(grus), len(seqs)), dtype=np.float64)
        for fi, (gru, scaler) in enumerate(zip(grus, scalers)):
            preds = []
            for i in range(0, len(seqs), batch):
                chunk = seqs[i:i + batch]
                arrs, lens = [], []
                for s in chunk:
                    arr, L = seq_to_onehot(s, maxlen)
                    arrs.append(arr); lens.append(L)
                arrs_t = torch.from_numpy(np.stack(arrs)).to(device)
                lens_t = torch.tensor(lens, dtype=torch.long, device=device)
                preds.append(gru(arrs_t, lens_t).cpu().numpy())
            out[fi] = np.concatenate(preds) * scaler["std"] + scaler["mean"]
        return out

    # The reference set for ref-diversity is the real joint-target subset, held
    # fixed across every group so the metric answers one question: how far is
    # this pool from the sequences the assay already puts on target.
    #
    # Sequences that appear in either real group are removed from it first.
    # Both of those groups are drawn from this same table, so leaving the
    # overlap in would score roughly a quarter of the real target group
    # against copies of itself and report a diversity of zero that means
    # nothing. Every group is then measured against the same disjoint set, and
    # a zero is what it should be: a generated sequence reproducing a real one.
    target_all = df[(df["te"] >= te_thresh) & (df["mfe"] >= mfe_thresh)]["sequence"].tolist()
    in_ref_groups = set(seqs_by_group["data"]) | set(seqs_by_group["cond_data"])
    target_pool = [s for s in target_all if s not in in_ref_groups]
    print(f"ref set: {len(target_pool)} of {len(target_all)} target sequences "
          f"after removing those held by the two real groups")
    div_ref = [target_pool[i] for i in
               rng.choice(len(target_pool), min(args.div_n, len(target_pool)), replace=False)]
    div_n = min(args.div_n, min(len(v) for v in seqs_by_group.values()), len(div_ref))
    print(f"diversity: pool={div_n} per group, ref={len(div_ref)} real target sequences")

    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    for name, seqs in seqs_by_group.items():
        print(f"validating {name} (n={len(seqs)})...")
        te = predict_te(seqs)
        mfe = [fold_mfe(s) for s in seqs]
        gc = [sum(c in "GC" for c in s) / len(s) for s in seqs]

        # Diversity on a fixed-size slice of the group, not on all of it: the
        # groups differ in how many valid sequences they have (a classifier-free
        # pool at gamma=3 loses ~10%), and a smaller pool inflates every min
        # distance. Scored on the same sequences that lead the list, so the
        # slice is not an independent resample.
        div_idx = rng.choice(len(seqs), div_n, replace=False)
        div_seqs = [seqs[i] for i in div_idx]
        self_d = min_edit_dists(div_seqs, div_seqs, exclude_self=True)
        ref_d = min_edit_dists(div_seqs, div_ref[:div_n], exclude_self=False)
        self_map = dict(zip(div_idx.tolist(), self_d.tolist()))
        ref_map = dict(zip(div_idx.tolist(), ref_d.tolist()))
        print(f"    self-div mean={self_d.mean():.2f}  ref-div mean={ref_d.mean():.2f}")

        # One row per (fit, sequence). The predictor-independent columns are
        # repeated across fits, which leaves their densities and means
        # untouched while the MRL column becomes the pooled ensemble
        # prediction. With a single fit this is the original one row each.
        for fi in range(te.shape[0]):
            for i in range(len(seqs)):
                rows.append({"group": name, "sequence": seqs[i], "TE": te[fi, i],
                             "mfe": mfe[i], "gc_ratio": gc[i],
                             "self_div": self_map.get(i, np.nan),
                             "ref_div": ref_map.get(i, np.nan)})

    long_df = pd.DataFrame(rows)
    long_df.to_parquet(detail_path)
    json.dump(invalid_pct, open(invalid_path, "w"))
    print(f"saved -> {detail_path}")
    write_outputs(long_df, invalid_pct, args.n)


def write_outputs(long_df, invalid_pct, n):
    summary = long_df.groupby("group")[METRICS].mean()
    summary.to_csv(os.path.join(OUT_DIR, f"gamma_sweep_violin_summary_n{n}.csv"))
    print("\n=== summary (mean per group) ===")
    print(summary.to_string())

    present_groups = set(long_df["group"].unique())
    groups = [g for g in GROUP_ORDER if g in present_groups]

    def group_color(g):
        if g in REF_GROUPS:
            return REF_COLORS[g]
        return METHOD_BASE_COLORS[g.rsplit("_g", 1)[0]]

    def group_alpha(g):
        if g in REF_GROUPS:
            return 0.55
        return GAMMA_ALPHA[float(g.rsplit("_g", 1)[1])]

    def group_blocks(present):
        """Consecutive runs sharing one bottom label: the real pools, then
        each method's gamma triplet."""
        blocks, i = [], 0
        while i < len(present):
            if present[i] in REF_GROUPS:
                j = i
                while j < len(present) and present[j] in REF_GROUPS:
                    j += 1
                blocks.append(("real", i, j))
            else:
                m = present[i].rsplit("_g", 1)[0]
                j = i
                while j < len(present) and present[j].rsplit("_g", 1)[0] == m:
                    j += 1
                blocks.append((METHOD_LABELS[m], i, j))
            i = j
        return blocks

    # Metrics stacked vertically: 15 (method, gamma) groups across a single
    # row would give a ~7:1 figure, and shrinking that to \linewidth in the
    # paper scales every label down to ~14% of its drawn size.
    n_metrics = len(METRICS)
    # Shorter panels once there are more than three: at 2.2in each, five
    # panels give a figure taller than it is wide, which together with the
    # caption no longer fits on a page at \linewidth.
    panel_h = 2.2 if n_metrics <= 3 else 1.85
    # Wider canvas once the stack is this tall: at 8in the five-panel figure is
    # nearly square, and a square float plus its caption cannot both fit on a
    # page, which forces the figure down to a fraction of \linewidth and undoes
    # the point of drawing it large.
    fig_w = 8.0 if n_metrics <= 3 else 10.5
    fig, axes = plt.subplots(n_metrics, 1, figsize=(fig_w, panel_h * n_metrics),
                             sharex=True)
    axes = np.atleast_1d(axes)

    for idx, metric in enumerate(METRICS):
        ax = axes[idx]
        present = [g for g in groups if len(long_df[long_df["group"] == g][metric].dropna()) > 0]
        if not present:
            ax.set_visible(False)
            continue
        data_to_plot = [long_df[long_df["group"] == g][metric].dropna().values for g in present]
        col_vals = np.concatenate(data_to_plot)
        if metric in CLIP_PCT:
            lo, hi = np.percentile(col_vals, CLIP_PCT[metric])
        else:
            lo, hi = col_vals.min(), col_vals.max()
        pad = 0.08 * (hi - lo + 1e-9)
        ylim = (lo - pad, hi + pad)

        ax.yaxis.grid(True, linewidth=0.5, alpha=0.4, zorder=0)
        ax.set_axisbelow(True)
        parts = ax.violinplot(data_to_plot, showmeans=True, showextrema=False)
        for g, body in zip(present, parts["bodies"]):
            body.set_facecolor(group_color(g))
            body.set_alpha(group_alpha(g))
        parts["cmeans"].set_color("black")
        parts["cmeans"].set_linewidth(1.5)

        for ref_group in ["data", "cond_data"]:
            if ref_group in present_groups:
                ref_vals = long_df[long_df["group"] == ref_group][metric].dropna()
                if len(ref_vals) > 0:
                    ax.axhline(ref_vals.mean(), color=REF_COLORS[ref_group], linestyle="--",
                               linewidth=1.3, alpha=0.85, zorder=1, label=REF_LABELS[ref_group])

        # vertical separators at block boundaries
        blocks = group_blocks(present)
        for _, start, _end in blocks[1:]:
            ax.axvline(start + 0.5, color="gray", linestyle=":", linewidth=1.0, alpha=0.6)

        # Per-violin mean. Invalid-sequence rates are reported in their own
        # table in the paper, so they are not annotated here.
        for i, (g, d) in enumerate(zip(present, data_to_plot), start=1):
            ax.text(i, ylim[1] - 0.03 * (ylim[1] - ylim[0]), f"{d.mean():.3g}",
                    ha="center", va="top", fontsize=9.0, color="black")

        ax.set_ylim(ylim)
        ax.set_xticks(range(1, len(present) + 1))
        xlabels = [REF_TICKS[g] if g in REF_GROUPS
                   else f"γ={float(g.rsplit('_g', 1)[1]):g}" for g in present]
        ax.set_xticklabels(xlabels, rotation=0, ha="center", fontsize=11)
        ax.set_xlim(0.3, len(present) + 0.7)
        ax.tick_params(axis="y", labelsize=10)
        # method-name group labels under the bottom panel only (sharex keeps
        # the columns aligned, so one set of labels identifies all panels)
        if idx == n_metrics - 1:
            for label, start, end in blocks:
                mid = start + 1 + (end - start - 1) / 2
                ax.text(mid, -0.16, label, ha="center", va="top",
                        fontsize=11.5, fontweight="bold",
                        transform=ax.get_xaxis_transform())
        ax.set_ylabel(METRIC_LABELS[metric], fontsize=12)
        if idx == 0:
            ax.legend(fontsize=10, loc="lower left")

    # No suptitle: the paper's caption carries the title and the legend
    # already explains shade/dashed-line encoding.
    n_counts = long_df.groupby("group").size()
    print(f"n per group: {n_counts.min()}-{n_counts.max()}")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    out_path = os.path.join(OUT_DIR, f"gamma_sweep_violin_n{n}.png")
    fig.savefig(out_path, dpi=300)
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()
