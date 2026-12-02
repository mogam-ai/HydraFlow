"""Combine the per-model train/val loss curves (train_base.py, train_cond.py,
train_posterior.py, train_rate.py) saved by the convergence check into one
figure for the paper supplement.

Usage:
    python plot_training_curves.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = Path(__file__).resolve().parent
FIGS = _HERE / "figs"
LEVELS = ["clean", "soft", "coarse"]


def load(name):
    with open(FIGS / f"{name}.json") as f:
        return json.load(f)


def plot_pair(ax, hist, title):
    ax.plot(hist["epoch"], hist["train_loss"], label="train", lw=1.6)
    ax.plot(hist["epoch"], hist["val_loss"], label="val (held-out)", lw=1.6, ls="--")
    ax.set_title(title, fontsize=9)
    ax.tick_params(labelsize=7)
    ax.set_xlabel("epoch", fontsize=8)


def main():
    fig = plt.figure(figsize=(10, 10))
    gs = fig.add_gridspec(4, 3, hspace=0.6, wspace=0.35,
                          top=0.93, bottom=0.06, left=0.07, right=0.97)

    ax_base = fig.add_subplot(gs[0, :])
    plot_pair(ax_base, load("trainbase_loss_moons"),
              "base (uncond), env=moons -- shared across all noise levels")
    ax_base.set_ylabel("loss", fontsize=8)
    ax_base.legend(fontsize=8, loc="upper right")

    rows = [
        ("cond (CFG)", "traincond_loss_moons_{}"),
        ("posterior (DGM-post)", "trainposterior_loss_moons_{}"),
        ("rate (PG / DGM-rate)", "trainrate_loss_moons_{}"),
    ]
    for r, (label, fmt) in enumerate(rows, start=1):
        for c, level in enumerate(LEVELS):
            ax = fig.add_subplot(gs[r, c])
            hist = load(fmt.format(level))
            plot_pair(ax, hist, f"{label}: {level}")
            if c == 0:
                ax.set_ylabel("loss", fontsize=8)
            if r == 1 and c == 0:
                ax.legend(fontsize=7, loc="upper right")

    # No suptitle: the paper caption carries the title.
    out = FIGS / "training_curves_combined.png"
    fig.savefig(out, dpi=300)
    print("saved ->", out)


if __name__ == "__main__":
    main()
