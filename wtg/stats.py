"""
stats.py: statistics shared by the scripts. NumPy only, so tables and figures can be made on a computer without PyTorch.
"""

import numpy as np


def paired_ci(a, b, level=0.95, n_boot=10_000, seed=0):
    """Mean of a - b over images and its percentile-bootstrap confidence interval (images resampled in pairs)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    lo, hi = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(d.mean()), float(lo), float(hi)
