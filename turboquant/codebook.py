"""Optimal scalar codebook of Algorithm 1 and the paper's distortion constants.

The paper defines the codebook as the solution of the continuous 1-D k-means problem

    C(f_X, b) = min_{-1 ≤ c_1 ≤ … ≤ c_{2^b} ≤ 1}  Σ_i ∫_{cell_i} |x - c_i|² f_X(x) dx,
    cell_i = [(c_{i-1}+c_i)/2, (c_i+c_{i+1})/2],

solved with the (Max-)Lloyd algorithm on the exact density f_X of Lemma 1 (not on samples).
Each Lloyd step here uses closed-form cell moments (see distributions.py), so the result
is limited only by float64 round-off. For d ≥ 3 the density is log-concave, hence the Lloyd
fixed point is the unique global optimum (ASSUMPTIONS A8).

The codebook depends only on (d, b): it is computed once and cached.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import torch
from scipy import integrate

from . import distributions as dist

__all__ = [
    "ScalarCodebook",
    "solve_codebook",
    "theorem1_mse_upper_bound",
    "theorem2_prod_upper_bound",
    "theorem3_mse_lower_bound",
    "theorem3_prod_lower_bound",
    "panter_dite_exact",
    "panter_dite_gaussian",
    "PAPER_MSE_VALUES",
    "PAPER_PROD_VALUES",
    "PAPER_CENTROIDS_B2",
]

# Constants printed in the paper (SPEC §3, §5). Keys are bit-widths.
PAPER_MSE_VALUES = {1: 0.36, 2: 0.117, 3: 0.03, 4: 0.009}           # D_mse = d · C(f_X, b)
PAPER_PROD_VALUES = {1: 1.57, 2: 0.56, 3: 0.18, 4: 0.047}           # d · D_prod / ||y||²
PAPER_CENTROIDS_B2 = (0.453, 1.51)                                  # × 1/√d, b = 2


@dataclass(frozen=True)
class ScalarCodebook:
    """Solution of the continuous k-means problem for one (d, b)."""

    d: int
    b: int
    centroids: np.ndarray = field(repr=False)      # (2^b,) float64, sorted ascending
    boundaries: np.ndarray = field(repr=False)     # (2^b - 1,) midpoints between centroids
    probabilities: np.ndarray = field(repr=False)  # (2^b,) P(X in cell_i)
    cost: float                                    # C(f_X, b), per coordinate
    iterations: int
    converged: bool

    @property
    def num_levels(self) -> int:
        return 2 ** self.b

    @property
    def unit_mse(self) -> float:
        """d · C(f_X, b): the D_mse of Algorithm 1 on a unit vector (Theorem 1)."""
        return self.d * self.cost

    def entropy_bits(self) -> float:
        """Shannon entropy of the index distribution (paper's entropy-coding remark)."""
        p = self.probabilities[self.probabilities > 0]
        return float(-(p * np.log2(p)).sum())

    def to_torch(self, device=None, dtype=torch.float32):
        """(centroids, boundaries) as tensors for the data path."""
        c = torch.as_tensor(self.centroids, dtype=dtype, device=device)
        t = torch.as_tensor(self.boundaries, dtype=dtype, device=device)
        return c, t


def _cell_edges(centroids: np.ndarray) -> np.ndarray:
    return np.concatenate([[-1.0], 0.5 * (centroids[:-1] + centroids[1:]), [1.0]])


def _cost(centroids: np.ndarray, d: int) -> tuple[float, np.ndarray]:
    edges = _cell_edges(centroids)
    m0, m1, m2 = dist.interval_moments(edges[:-1], edges[1:], d)
    cost = float(np.sum(m2 - 2.0 * centroids * m1 + centroids ** 2 * m0))
    return cost, m0


@lru_cache(maxsize=None)
def solve_codebook(d: int, b: int, tol: float = 1e-11, max_iter: int = 500_000) -> ScalarCodebook:
    """Continuous Lloyd–Max on f_X for dimension d and bit-width b.

    b = 0 returns the single centroid 0 (used by Algorithm 2 when its total bit-width is 1; A9).
    Convergence criterion: max |Δ(√d · c)| < tol (scale-free). ``converged`` reports whether
    it was met within ``max_iter`` iterations.
    """
    if int(d) != d or d < 3:
        raise ValueError("codebook requires an integer d >= 3 (log-concave case, ASSUMPTIONS A8)")
    if int(b) != b or b < 0:
        raise ValueError("bit-width b must be a non-negative integer")
    if b == 0:
        c = np.zeros(1)
        cost, p = _cost(c, d)
        return ScalarCodebook(d, 0, c, np.zeros(0), p, cost, 0, True)

    L = 2 ** b
    # Start at the quantiles of the true distribution (symmetric, inside the support).
    c = dist.ppf((np.arange(L) + 0.5) / L, d)
    scale = math.sqrt(d)
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        edges = _cell_edges(c)
        m0, m1, _ = dist.interval_moments(edges[:-1], edges[1:], d)
        new_c = m1 / m0                                  # centroid condition: c_i = E[X | cell_i]
        new_c = 0.5 * (new_c - new_c[::-1])              # f_X is symmetric: remove round-off asymmetry
        step = np.max(np.abs(new_c - c)) * scale
        c = new_c
        if step < tol:
            converged = True
            break
    cost, p = _cost(c, d)
    return ScalarCodebook(d, b, c, 0.5 * (c[:-1] + c[1:]), p, cost, it, converged)


# ----------------------------------------------------------------------------- paper constants
def theorem1_mse_upper_bound(b: int) -> float:
    """Theorem 1: D_mse ≤ (√3 π / 2) · 4^{-b}."""
    return math.sqrt(3) * math.pi / 2 * 4.0 ** (-b)


def theorem2_prod_upper_bound(b: int, d: int, y_norm_sq: float = 1.0) -> float:
    """Theorem 2: D_prod ≤ (√3 π² ||y||² / d) · 4^{-b}."""
    return math.sqrt(3) * math.pi ** 2 * y_norm_sq / d * 4.0 ** (-b)


def theorem3_mse_lower_bound(b: int) -> float:
    """Theorem 3: some unit input has D_mse ≥ 4^{-b} for ANY b-bit quantizer."""
    return 4.0 ** (-b)


def theorem3_prod_lower_bound(b: int, d: int, y_norm_sq: float = 1.0) -> float:
    """Theorem 3: D_prod ≥ (||y||² / d) · 4^{-b} for some unit y."""
    return y_norm_sq / d * 4.0 ** (-b)


def panter_dite_exact(d: int, b: int) -> float:
    """High-resolution approximation (1/12)(∫ f_X^{1/3})³ · 4^{-b} using the exact f_X (per coordinate)."""
    val, _ = integrate.quad(lambda x: float(dist.pdf(x, d)) ** (1.0 / 3.0), -1.0, 1.0, limit=500)
    return val ** 3 / 12.0 * 4.0 ** (-b)


def panter_dite_gaussian(d: int, b: int) -> float:
    """The paper's closed form (√3 π / (2d)) · 4^{-b} (Gaussian limit of the integral)."""
    return math.sqrt(3) * math.pi / (2 * d) * 4.0 ** (-b)
