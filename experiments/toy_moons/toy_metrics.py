"""Grid PMF and distortion metrics for the two-moon toy benchmark.

Separated from the upstream ``utils.py`` (see fetch_upstream.sh) so that file
can be dropped in unmodified.
"""

from __future__ import annotations

import numpy as np


def pmf_grid(coords: np.ndarray, grid_size: int) -> np.ndarray:
    """Empirical PMF of integer (x1, x2) coords over a grid_size x grid_size grid."""
    h, _, _ = np.histogram2d(coords[:, 0], coords[:, 1],
                             bins=[np.arange(grid_size + 1) - 0.5] * 2)
    return h / h.sum()


def tv_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Total variation distance between two PMFs of the same shape."""
    return 0.5 * float(np.abs(p - q).sum())


def c2_marginal(x1_values: np.ndarray, weights: np.ndarray = None, num_bins: int = None) -> np.ndarray:
    """Histogram of C2 over x1 (C2 is a deterministic function of x1)."""
    x1_values = x1_values.astype(int)
    if num_bins is None:
        num_bins = int(x1_values.max()) + 1
    hist = np.zeros(num_bins)
    np.add.at(hist, x1_values, 1.0 if weights is None else weights)
    return hist / hist.sum()


def d_c2_distortion(samples_x1: np.ndarray, true_c2_marginal: np.ndarray, num_bins: int) -> float:
    """D_C2^(m,c): 0.5 * L1 distance between two C2 marginals."""
    return 0.5 * float(np.abs(c2_marginal(samples_x1, num_bins=num_bins) - true_c2_marginal).sum())
