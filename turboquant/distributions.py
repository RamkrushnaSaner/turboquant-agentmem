"""Lemma 1: the distribution of one coordinate of a uniform point on the sphere S^{d-1}.

    f_X(x) = Γ(d/2) / (√π Γ((d-1)/2)) · (1 - x²)^((d-3)/2),   x ∈ [-1, 1]

Equivalently X² ~ Beta(1/2, (d-1)/2) with an independent random sign. Every quantity the
codebook solver needs (cell probability, first and second moments over an interval) has a
closed form through the regularized incomplete Beta function, so nothing here is sampled or
numerically integrated:

    P(X ≤ t)             = 1/2 + sign(t)/2 · I_{t²}(1/2, (d-1)/2)
    ∫_a^b x f_X(x) dx    = K/(d-1) · [(1-a²)^((d-1)/2) - (1-b²)^((d-1)/2)],   K = normalizer
    ∫_0^t x² f_X(x) dx   = sign(t) / (2d) · I_{t²}(3/2, (d-1)/2)

(the last uses E[W·1{W ≤ s}] = α/(α+β) · I_s(α+1, β) for W ~ Beta(α, β), α/(α+β) = 1/d.)

All functions here work in float64 NumPy (setup path, ASSUMPTIONS A10), except
``sample_sphere`` which returns torch tensors for the data path.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy import special

from .seeding import cpu_generator

__all__ = [
    "log_normalizer",
    "pdf",
    "cdf",
    "ppf",
    "interval_moments",
    "mean_abs",
    "variance",
    "sample_sphere",
]


def _check_dim(d: int) -> None:
    if int(d) != d or d < 2:
        raise ValueError(f"dimension d must be an integer >= 2, got {d}")


def log_normalizer(d: int) -> float:
    """log of Γ(d/2) / (√π Γ((d-1)/2))."""
    _check_dim(d)
    return float(special.gammaln(d / 2) - 0.5 * math.log(math.pi) - special.gammaln((d - 1) / 2))


def pdf(x, d: int) -> np.ndarray:
    """Exact density f_X of Lemma 1 (zero outside (-1, 1))."""
    x = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(x)
    inside = np.abs(x) < 1.0
    out[inside] = np.exp(log_normalizer(d) + 0.5 * (d - 3) * np.log1p(-x[inside] ** 2))
    return out


def cdf(t, d: int) -> np.ndarray:
    """P(X ≤ t)."""
    _check_dim(d)
    t = np.clip(np.asarray(t, dtype=np.float64), -1.0, 1.0)
    return 0.5 + 0.5 * np.sign(t) * special.betainc(0.5, 0.5 * (d - 1), t * t)


def ppf(p, d: int) -> np.ndarray:
    """Inverse CDF (quantile function)."""
    _check_dim(d)
    p = np.asarray(p, dtype=np.float64)
    if np.any((p < 0) | (p > 1)):
        raise ValueError("probabilities must lie in [0, 1]")
    q = np.abs(2.0 * p - 1.0)
    t = np.sqrt(special.betaincinv(0.5, 0.5 * (d - 1), q))
    return np.sign(p - 0.5) * t


def _first_moment_antiderivative(t: np.ndarray, d: int) -> np.ndarray:
    """F1(t) such that ∫_a^b x f_X(x) dx = F1(b) - F1(a);  F1(t) = -K/(d-1) (1-t²)^((d-1)/2)."""
    K = math.exp(log_normalizer(d))
    base = np.clip(1.0 - t * t, 0.0, None)
    return -K / (d - 1) * np.power(base, 0.5 * (d - 1))


def _second_moment_antiderivative(t: np.ndarray, d: int) -> np.ndarray:
    """F2(t) = ∫_0^t x² f_X(x) dx = sign(t)/(2d) · I_{t²}(3/2, (d-1)/2)."""
    return np.sign(t) / (2.0 * d) * special.betainc(1.5, 0.5 * (d - 1), t * t)


def interval_moments(a, b, d: int):
    """Return (m0, m1, m2) = ∫_a^b {1, x, x²} f_X(x) dx, vectorised over interval endpoints."""
    _check_dim(d)
    a = np.clip(np.asarray(a, dtype=np.float64), -1.0, 1.0)
    b = np.clip(np.asarray(b, dtype=np.float64), -1.0, 1.0)
    m0 = cdf(b, d) - cdf(a, d)
    m1 = _first_moment_antiderivative(b, d) - _first_moment_antiderivative(a, d)
    m2 = _second_moment_antiderivative(b, d) - _second_moment_antiderivative(a, d)
    return m0, m1, m2


def mean_abs(d: int) -> float:
    """E|X| = Γ(d/2) / (√π Γ((d+1)/2)); this is the exact 1-bit centroid. → √(2/(π d)) as d → ∞."""
    _check_dim(d)
    return float(math.exp(special.gammaln(d / 2) - 0.5 * math.log(math.pi) - special.gammaln((d + 1) / 2)))


def variance(d: int) -> float:
    """Var(X) = E[X²] = 1/d."""
    _check_dim(d)
    return 1.0 / d


def sample_sphere(n: int, d: int, seed: int, *, device=None, dtype=torch.float32) -> torch.Tensor:
    """n points uniform on S^{d-1}: normalised i.i.d. Gaussians, generated on CPU (A11)."""
    _check_dim(d)
    g = cpu_generator(seed)
    x = torch.randn(n, d, generator=g, dtype=torch.float64)
    x = x / x.norm(dim=1, keepdim=True)
    return x.to(device=device, dtype=dtype)
