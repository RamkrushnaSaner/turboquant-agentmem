"""Stage 1 gate — Lemma 1 (coordinate distribution on the sphere)."""
import math

import numpy as np
import pytest
import torch
from scipy import integrate, stats

from turboquant import distributions as dist
from conftest import requires_cuda

DIMS = [3, 4, 8, 32, 128, 1536, 3072]


def _quad(fn, d, a=-1.0, b=1.0):
    sd = 1 / math.sqrt(d)
    pts = [p for p in (-5 * sd, 0.0, 5 * sd) if a < p < b]
    val, _ = integrate.quad(fn, a, b, points=pts or None, limit=500, epsabs=1e-14, epsrel=1e-12)
    return val


@pytest.mark.parametrize("d", DIMS)
def test_density_integrates_to_one(d):
    assert abs(_quad(lambda x: float(dist.pdf(x, d)), d) - 1.0) < 1e-9


@pytest.mark.parametrize("d", DIMS)
def test_variance_is_one_over_d(d):
    var = _quad(lambda x: x * x * float(dist.pdf(x, d)), d)
    assert abs(var - 1.0 / d) < 1e-9 * max(1.0, 1.0 / d) + 1e-12
    assert dist.variance(d) == 1.0 / d


@pytest.mark.parametrize("d", [3, 8, 128, 3072])
def test_cdf_matches_quadrature(d):
    for t in np.linspace(-0.9, 0.9, 13) / math.sqrt(d) * 3:
        num = _quad(lambda x: float(dist.pdf(x, d)), d, -1.0, float(t))
        assert abs(float(dist.cdf(t, d)) - num) < 1e-9


@pytest.mark.parametrize("d", [3, 8, 128, 3072])
def test_ppf_inverts_cdf(d):
    p = np.linspace(0.001, 0.999, 101)
    assert np.max(np.abs(dist.cdf(dist.ppf(p, d), d) - p)) < 1e-12


@pytest.mark.parametrize("d", [3, 5, 16, 128, 1536])
def test_closed_form_interval_moments(d):
    rng = np.random.default_rng(d)
    sd = 1 / math.sqrt(d)
    for _ in range(20):
        a, b = np.sort(rng.uniform(-4 * sd, 4 * sd, size=2).clip(-1, 1))
        m0, m1, m2 = dist.interval_moments(a, b, d)
        for k, m in enumerate((m0, m1, m2)):
            num, _ = integrate.quad(lambda x: x ** k * float(dist.pdf(x, d)), a, b,
                                    epsabs=1e-15, epsrel=1e-12, limit=200)
            assert abs(float(m) - num) < 1e-11, (k, a, b)


@pytest.mark.parametrize("d", [3, 8, 128, 4096])
def test_mean_abs_closed_form(d):
    # Relative tolerance: float64 evaluation of Gamma-function ratios loses ~1e-12 at d ~ 4096.
    _, m1, _ = dist.interval_moments(0.0, 1.0, d)
    assert abs(2 * float(m1) - dist.mean_abs(d)) / dist.mean_abs(d) < 1e-10


def test_mean_abs_large_d_limit():
    # paper: 1-bit centroids ±sqrt(2/(pi d)) for large d
    d = 4096
    assert abs(dist.mean_abs(d) * math.sqrt(d) - math.sqrt(2 / math.pi)) < 1e-3


def test_gaussian_limit():
    """Lemma 1: f_X -> N(0, 1/d). Sup-distance of the standardized density shrinks with d."""
    x = np.linspace(-5, 5, 2001)
    errs = [np.max(np.abs(dist.pdf(x / math.sqrt(d), d) / math.sqrt(d) - stats.norm.pdf(x)))
            for d in (16, 128, 1536, 4096)]
    assert all(e1 > e2 for e1, e2 in zip(errs, errs[1:]))
    assert errs[-1] < 1e-4


@pytest.mark.parametrize("d", [16, 128])
def test_sampled_coordinates_follow_lemma1(d, device):
    """Coordinates of uniform sphere points (generated on the GPU path) match f_X (KS test)."""
    x = dist.sample_sphere(20000, d, seed=1234, device=device).double().cpu().numpy()
    for j in (0, d // 2, d - 1):
        p = stats.kstest(x[:, j], lambda t: dist.cdf(t, d)).pvalue
        assert p > 1e-3, (j, p)


@requires_cuda
def test_sampling_is_device_independent():
    a = dist.sample_sphere(100, 64, seed=7, device="cpu")
    b = dist.sample_sphere(100, 64, seed=7, device="cuda").cpu()
    assert torch.equal(a, b)
