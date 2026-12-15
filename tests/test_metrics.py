"""
test_metrics.py: KID, FID and the paired statistics against independent implementations, on random features.

Usage: python -m pytest -q tests        (CPU only; needs torchmetrics for the two comparisons, skipped without it)
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wtg import metrics                                          # noqa: E402
from wtg.stats import paired_ci                                  # noqa: E402


def features(n, d=32, shift=0.0, seed=0):
    """Random features with a known distribution, shape (n, d)."""
    return np.random.default_rng(seed).normal(shift, 1.0, (n, d)).astype(np.float32)


def test_kid_equals_torchmetrics():
    """The unbiased MMD with the cubic kernel, for sets of the same size (the only case torchmetrics computes)."""
    kid = pytest.importorskip("torchmetrics.image.kid")
    real, fake = features(400, seed=1), features(400, shift=0.2, seed=2)
    reference = kid.poly_mmd(torch.tensor(real, dtype=torch.float64), torch.tensor(fake, dtype=torch.float64)).item()
    assert metrics.KID(real)(fake) == pytest.approx(1e3 * reference, rel=1e-9)


def test_kid_of_equal_distributions_is_zero_on_average():
    """Unbiased: the mean over many small sets is zero although every set has only 50 images."""
    kid = metrics.KID(features(3000, seed=1))
    values = [kid(features(50, seed=10 + k)) for k in range(200)]
    assert abs(np.mean(values)) < 4 * np.std(values) / 200 ** 0.5
    assert np.std(values) > 0                                             # single values do vary, also below zero


def test_fid_equals_torchmetrics():
    """Our FID agrees with torchmetrics on the same features."""
    fid = pytest.importorskip("torchmetrics.image.fid")
    real, fake = features(2000, seed=1).astype(np.float64), features(1500, shift=0.3, seed=2).astype(np.float64)
    stats = [torch.tensor(f(x)) for x in (real, fake) for f in (lambda x: x.mean(0), lambda x: np.cov(x, rowvar=False))]
    assert metrics.fid(fake, real.mean(0), np.cov(real, rowvar=False)) == pytest.approx(fid._compute_fid(*stats).item(), rel=1e-6)


def test_kid_standard_error_of_a_paired_difference():
    """The spread of the KID difference of two policies over repeated experiments equals its estimated standard error."""
    kid = metrics.KID(features(2000, seed=1))
    rng = np.random.default_rng(3)
    differences, estimates = [], []
    for _ in range(150):
        shared = rng.normal(size=(200, 32))                               # same prompt and noise: correlated features
        a, b = shared + 0.3 * rng.normal(size=(200, 32)) + 0.1, shared + 0.3 * rng.normal(size=(200, 32))
        (va, ha), (vb, hb) = kid.terms(a), kid.terms(b)
        differences.append(va - vb)
        estimates.append((ha - hb).std(ddof=1) / 200 ** 0.5)
    assert np.mean(estimates) == pytest.approx(np.std(differences), rel=0.25)


def test_paired_bootstrap_interval():
    """Close to the normal interval for many images, and narrower than an unpaired one when the two policies correlate."""
    rng = np.random.default_rng(0)
    base = rng.normal(size=1000)
    a, b = base + 0.1 + 0.2 * rng.normal(size=1000), base + 0.2 * rng.normal(size=1000)
    mean, low, high = paired_ci(a, b)
    half = 1.96 * (a - b).std(ddof=1) / 1000 ** 0.5
    assert mean == pytest.approx((a - b).mean())
    assert (low, high) == (pytest.approx(mean - half, abs=0.003), pytest.approx(mean + half, abs=0.003))
    assert high - low < 0.5 * 2 * 1.96 * (2 / 1000) ** 0.5
