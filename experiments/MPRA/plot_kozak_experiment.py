"""Plot the Kozak-scaffold generation experiment: per-condition TE/MFE
distribution (uncond vs Logit-CFG vs DGM-post, natural/non-clamped) plus the
Kozak-preservation rate, using the sequences kozak_experiment.py already
generated and saved.

kozak_experiment.py itself only prints/saves mean TE/MFE/GC + preserved rate
(no per-sequence values, no plot) -- this recomputes per-sequence TE (local
GRU) and MFE (ViennaRNA fold) from the saved .txt files and renders a
violin comparison.

Usage:
    python plot_kozak_experiment.py
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import RNA
import torch

from hydraflow.predictor.gru_predictor import seq_to_onehot
from hydraflow.predictor.gru_predictor import BiGRUMRLPredictor

EXP_ROOT = os.environ.get("HYDRAFLOW_OUTPUT_ROOT", "./runs") + "/MPRA"
PREDICTOR_DIR = os.path.join(EXP_ROOT, "predictor_bigru_te")
SAVE_DIR = os.path.join(EXP_ROOT, "compare", "kozak_experiment")

CONDITIONS = ["uncond_kozak_natural", "cond_kozak_natural", "dgm_post_kozak_natural"]
LABELS = {
    # "cond" is the pool tag; the method is Logit-CFG, which is what the
    # paper's tables and the sweep figure call it.
    "uncond_kozak_natural": "uncond", "cond_kozak_natural": "Logit-CFG",
    "dgm_post_kozak_natural": "DGM-post",
}
COLORS = {
    "uncond_kozak_natural": "#4C72B0", "cond_kozak_natural": "#DD8452",
    "dgm_post_kozak_natural": "#8172B2",
}


def load_condition(name, n, nfe):
    path = os.path.join(SAVE_DIR, f"{name}_n{n}_nfe{nfe}.txt")
    seqs, hits = [], []
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            seq, hit = line.rstrip("\n").split("\t")
            seqs.append(seq)
            hits.append(int(hit))
    return seqs, np.array(hits)


def fold_mfe(seq):
    fc = RNA.fold_compound(seq.replace("T", "U"))
    _, mfe = fc.mfe()
    return mfe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-samples", type=int, default=1000)
    ap.add_argument("--nfe", type=int, default=50)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--fold-dir", default=None,
                    help="directory of fold0..fold{k-1} predictors. Given one, "
                         "the MRL violin pools every fit's prediction of every "
                         "sequence, matching the convention of the tables and "
                         "of plot_gamma_sweep_violin.py.")
    ap.add_argument("--n-folds", type=int, default=5)
    args = ap.parse_args()
    device = args.device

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
        """Every fit's prediction of every sequence, flattened. Pooling rather
        than averaging the fits keeps the spread the violin exists to show."""
        out = []
        for gru, scaler in zip(grus, scalers):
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
            out.append(np.concatenate(preds) * scaler["std"] + scaler["mean"])
        return np.concatenate(out)

    data = {}
    for name in CONDITIONS:
        seqs, hits = load_condition(name, args.n_samples, args.nfe)
        te = predict_te(seqs)
        mfe = np.array([fold_mfe(s) for s in seqs])
        preserved_rate = hits.mean()
        data[name] = {"te": te, "mfe": mfe, "preserved_rate": preserved_rate, "n": len(seqs)}
        print(f"{name:28s} n={len(seqs)} TE_mean={te.mean():.3f} MFE_mean={mfe.mean():.3f} "
              f"kozak_preserved={preserved_rate*100:.1f}%")

    present = [c for c in CONDITIONS if c in data]
    # Sized so that scaling to \linewidth in the paper leaves labels
    # readable: 11in wide rendered every font at half its drawn size.
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))

    for ax, key, ylabel in zip(axes, ["te", "mfe"], ["predicted MRL (BiGRU)", "MFE (folded)"]):
        plot_vals = [data[c][key] for c in present]
        ax.yaxis.grid(True, linewidth=0.5, alpha=0.4, zorder=0)
        ax.set_axisbelow(True)
        parts = ax.violinplot(plot_vals, showmeans=True, showextrema=False)
        for c, body in zip(present, parts["bodies"]):
            body.set_facecolor(COLORS[c])
            body.set_alpha(0.75)
        parts["cmeans"].set_color("black")
        parts["cmeans"].set_linewidth(1.5)

        ylim = ax.get_ylim()
        for i, c in enumerate(present, start=1):
            d = data[c]
            label = f"{d[key].mean():.2f}"
            # motif retention is the point of this experiment, so keep it on
            # the panel; only on the MRL side to avoid repeating it twice
            if key == "te":
                label += f"\nkozak {d['preserved_rate']*100:.0f}%"
            ax.text(i, ylim[1] - 0.03 * (ylim[1] - ylim[0]), label,
                     ha="center", va="top", fontsize=9.5)

        ax.set_xticks(range(1, len(present) + 1))
        ax.set_xticklabels([LABELS[c] for c in present], fontsize=10)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.tick_params(axis="y", labelsize=9.5)

    # No suptitle: the paper caption carries the title.
    fig.tight_layout()
    out_path = os.path.join(SAVE_DIR, "kozak_experiment.png")
    fig.savefig(out_path, dpi=300)
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()
