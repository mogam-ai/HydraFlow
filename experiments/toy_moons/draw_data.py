# %% [markdown]
# Data density + c1/c2 field visualization for the toy datasets.
#
# One figure per dataset. Rows = noise level (clean/soft/coarse). Columns:
#   1. overall data density (count per grid cell)
#   2. mean c1 per grid cell
#   3. mean c2 per grid cell
#   4. data density restricted to c1=0
#   5. data density restricted to c1=1
# Density columns share one color scale per figure; density is per grid
# cell, not per raw scatter point, so overlapping samples are visible.
#
#   python draw_data.py

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from dataset.moons import inf_train_gen, grid_mean_field, GRID_SIZE  # noqa: E402

OUT_DIR = _HERE / "figs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TASKS = ["moons"]
LEVEL_ORDER = ["clean", "soft", "coarse"]
COL_TITLES = ["density (all)", "mean $c_1$", "mean $c_2$", "density | $c_1=0$", "density | $c_1=1$"]


def grid_count_field(data, mask=None, grid_size=GRID_SIZE):
    """Number of samples landing in each grid cell (optionally masked)."""
    if mask is not None:
        data = data[mask]
    field = np.zeros((grid_size, grid_size), dtype=np.float64)
    np.add.at(field, (data[:, 0], data[:, 1]), 1.0)
    return field


def draw_task(task, pool=200_000):
    rows = []
    ref_data = None
    for lv in LEVEL_ORDER:
        data, c1, c2, _ = inf_train_gen(task, batch_size=pool, level=lv, seed=0)
        c1 = c1.reshape(-1); c2 = c2.reshape(-1)
        if ref_data is None:
            ref_data = data
        elif not np.array_equal(ref_data, data):
            raise RuntimeError("level changes must not change the sampled data states")

        fields = [
            grid_count_field(data),
            grid_mean_field(data, c1),
            grid_mean_field(data, c2),
            grid_count_field(data, mask=(c1 == 0)),
            grid_count_field(data, mask=(c1 == 1)),
        ]
        corr = np.corrcoef(c1, c2)[0, 1]
        rows.append((lv, corr, fields))

    density_max = max(f.max() for _, _, fields in rows for f in (fields[0], fields[3], fields[4]))
    specs = [
        dict(cmap="viridis", vmin=0.0, vmax=density_max),
        dict(cmap="coolwarm", vmin=0.0, vmax=1.0),
        dict(cmap="coolwarm", vmin=-1.0, vmax=1.0),
        dict(cmap="viridis", vmin=0.0, vmax=density_max),
        dict(cmap="viridis", vmin=0.0, vmax=density_max),
    ]

    n_data_rows, nc = len(rows), len(COL_TITLES)
    nr = n_data_rows + 1                                    # extra row: colorbars only
    fig, axes = plt.subplots(nr, nc, figsize=(3 * nc, 3.2 * n_data_rows + 0.6),
                             gridspec_kw={"height_ratios": [1] * n_data_rows + [0.08]})
    dot_cols = {1, 2}                                       # mean c1, mean c2: scatter dots
    ims = [None] * nc
    for r, (lv, corr, fields) in enumerate(rows):
        for c, field in enumerate(fields):
            ax = axes[r, c]
            if c in dot_cols:
                xi, yi = np.where(~np.isnan(field))
                im = ax.scatter(xi, yi, c=field[xi, yi], s=18, **specs[c])
                ax.set_xlim(0, GRID_SIZE - 1); ax.set_ylim(0, GRID_SIZE - 1)
                ax.set_aspect("equal")
            else:
                im = ax.imshow(field.T, origin="lower", extent=[0, GRID_SIZE - 1, 0, GRID_SIZE - 1],
                               aspect="equal", **specs[c])
            ims[c] = im
            ax.set_xticks(range(0, GRID_SIZE, 8)); ax.set_yticks(range(0, GRID_SIZE, 8))
            if r == 0:
                ax.set_title(COL_TITLES[c], fontsize=13, weight="bold")
            if c == 0:
                ax.set_ylabel(f"{lv}\ncorr(c1,c2)={corr:+.2f}", fontsize=12, weight="bold")

    for c in range(nc):
        fig.colorbar(ims[c], cax=axes[n_data_rows, c], orientation="horizontal")

    fig.tight_layout()
    out = OUT_DIR / f"data_{task}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print(f"saved -> {out}")


def main():
    for task in TASKS:
        draw_task(task)


if __name__ == "__main__":
    main()
