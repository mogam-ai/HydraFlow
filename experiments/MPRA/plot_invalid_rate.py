"""Invalid-sequence-fraction vs. guidance strength, per method, for the
MPRA dual-target experiment. Reuses the invalid% values
plot_gamma_sweep_violin.py already computed and cached (no regeneration,
no GPU needed) -- just a dedicated, easier-to-read line plot pulled out of
that figure's per-panel annotations.

A pool that is missing from the cache is plotted as a gap, not as 0%. A
crashed generation run and a method that never emits an invalid sequence are
the same empty slot in the JSON, and defaulting it to zero would report the
crash as a perfect validity score.

Usage:
    python plot_invalid_rate.py             # the n=5000 cache
    python plot_invalid_rate.py --n 2000
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

EXP_ROOT = os.environ.get("HYDRAFLOW_OUTPUT_ROOT", "./runs") + "/MPRA"
OUT_DIR = os.path.join(EXP_ROOT, "compare")

METHODS = ["cond", "pfg", "dcfg", "pg", "dgm_post"]
GAMMAS = [1.0, 2.0, 3.0]
METHOD_LABELS = {
    "cond": "Logit-CFG", "pfg": "PFG", "dcfg": "D-CFG",
    "pg": "PG-rate", "dgm_post": "DGM-post",
}
METHOD_COLORS = {
    "cond": "#DD8452", "pfg": "#937860", "dcfg": "#CCB974",
    "pg": "#55A868", "dgm_post": "#8172B2",
}
METHOD_MARKERS = {
    "cond": "o", "pfg": "s", "dcfg": "^", "pg": "D", "dgm_post": "P",
}


def write_table(invalid_pct, n):
    """Emit the CSV of record and the LaTeX body for the paper's
    invalid-generation table. The table used to be transcribed by hand from
    this script's stdout, which is how the oracle tables ended up carrying
    pre-bugfix numbers; keeping a CSV next to the figure means a refreshed
    pool cannot leave a stale table behind.

    Resolution is 100/n percent, so a single malformed sequence reads as
    0.05% at n=2000 and 0.02% at n=5000. The column is printed with enough
    decimals to keep one sequence distinguishable from none.
    """
    dec = max(0, len(str(int(n))) - 2)
    rows = []
    for m in METHODS:
        row = {"method": METHOD_LABELS[m], "n": n}
        for g in GAMMAS:
            v = invalid_pct.get(f"{m}_g{g}")
            row[f"invalid_pct_g{g:g}"] = float("nan") if v is None else v
            row[f"n_invalid_g{g:g}"] = (
                float("nan") if v is None else round(v * n / 100.0))
        rows.append(row)
    csv_path = os.path.join(OUT_DIR, f"invalid_rate_summary_n{n}.csv")
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"saved -> {csv_path}")

    lines = [r"Method & " + " & ".join(rf"$\gs={g:g}$" for g in GAMMAS) + r" \\"]
    for m in METHODS:
        cells = []
        for g in GAMMAS:
            v = invalid_pct.get(f"{m}_g{g}")
            cells.append("--" if v is None else rf"{v:.{dec}f}\%")
        lines.append(f"{METHOD_LABELS[m]} & " + " & ".join(cells) + r" \\")
    tex_path = os.path.join(OUT_DIR, f"invalid_rate_table_n{n}.tex")
    with open(tex_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"saved -> {tex_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000, help="pool size in the cache filename")
    args = ap.parse_args()
    invalid_json = os.path.join(
        OUT_DIR, f"gamma_sweep_violin_invalid_pct_n{args.n}.json")
    invalid_pct = json.load(open(invalid_json))
    missing = [f"{m}_g{g}" for m in METHODS for g in GAMMAS
               if f"{m}_g{g}" not in invalid_pct]
    if missing:
        print(f"[warn] absent from the cache, plotted as gaps: {', '.join(missing)}")

    fig, ax = plt.subplots(figsize=(6.5, 5))
    for m in METHODS:
        ys = [invalid_pct.get(f"{m}_g{g}", float("nan")) for g in GAMMAS]
        ax.plot(GAMMAS, ys, marker=METHOD_MARKERS[m], color=METHOD_COLORS[m],
                 label=METHOD_LABELS[m], linewidth=2, markersize=7)

    ax.set_yscale("symlog", linthresh=0.1)
    ax.set_xticks(GAMMAS)
    ax.set_xlabel(r"guidance strength $\gamma$")
    ax.set_ylabel("invalid generated sequences (%)")
    ax.yaxis.grid(True, which="both", linewidth=0.5, alpha=0.4, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title("Fraction of invalid generations by method and $\\gamma$\n"
                 "(not length-50 pure-ATGC; symlog y-axis)")
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()

    out_path = os.path.join(OUT_DIR, f"invalid_rate_sweep_n{args.n}.png")
    fig.savefig(out_path, dpi=300)
    print(f"saved -> {out_path}")

    write_table(invalid_pct, args.n)

    print("\n=== invalid % by method x gamma ===")
    print(f"{'method':16s} " + "  ".join(f"g={g}" for g in GAMMAS))
    for m in METHODS:
        vals = [invalid_pct.get(f"{m}_g{g}") for g in GAMMAS]
        print(f"{METHOD_LABELS[m]:16s} " + "  ".join(
            "   --" if v is None else f"{v:5.2f}" for v in vals))


if __name__ == "__main__":
    main()
