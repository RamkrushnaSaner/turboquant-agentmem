"""Stage 1 gate — optimal scalar codebook of Algorithm 1 and the paper's constants."""
import math

import numpy as np
import pytest
import torch
from scipy import integrate

from turboquant import codebook as cb
from turboquant import distributions as dist

# Max (1960), optimal quantizer for N(0,1): positive centroids and MSE. Independent literature
# values; f_X -> N(0, 1/d), so √d·c and d·C must approach these as d grows.
MAX_1960 = {
    1: ((0.7979,), 0.3634),
    2: ((0.4528, 1.510), 0.1175),
    3: ((0.2451, 0.7560, 1.344, 2.152), 0.03454),
    4: ((0.1284, 0.3881, 0.6568, 0.9424, 1.256, 1.618, 2.069, 2.733), 0.009497),
}


def test_rejects_invalid_arguments():
    with pytest.raises(ValueError):
        cb.solve_codebook(2, 2)
    with pytest.raises(ValueError):
        cb.solve_codebook(128, -1)


@pytest.mark.parametrize("d", [16, 128])
def test_zero_bit_codebook(d):
    """Algorithm 2 with b = 1 uses a 0-bit MSE stage: one centroid at 0, cost E[X²] = 1/d (A9)."""
    c = cb.solve_codebook(d, 0)
    assert c.centroids.tolist() == [0.0] and abs(c.cost - 1.0 / d) < 1e-15


@pytest.mark.parametrize("d", [3, 16, 128, 1536])
def test_one_bit_centroid_is_mean_abs(d):
    # The exact 1-bit centroid is E|X|. Relative tolerance covers float64 Gamma-ratio round-off.
    c = cb.solve_codebook(d, 1)
    assert np.allclose(c.centroids, [-dist.mean_abs(d), dist.mean_abs(d)], atol=0, rtol=1e-10)


def test_paper_one_bit_centroid_large_d():
    d = 4096
    c = cb.solve_codebook(d, 1).centroids[1] * math.sqrt(d)
    assert abs(c - math.sqrt(2 / math.pi)) < 1e-3


def test_paper_two_bit_centroids():
    """Paper: b = 2 centroids {±0.453/√d, ±1.51/√d} (printed to 3 significant digits)."""
    d = 4096
    pos = cb.solve_codebook(d, 2).centroids[2:] * math.sqrt(d)
    assert abs(pos[0] - cb.PAPER_CENTROIDS_B2[0]) < 0.0005
    assert abs(pos[1] - cb.PAPER_CENTROIDS_B2[1]) < 0.005


def test_paper_mse_constants():
    """Paper: d·C(f_X,b) ≈ 0.36, 0.117, 0.03, 0.009. Checked to the paper's printed precision
    (one unit in the last printed digit) in the high-dimensional regime the paper describes."""
    tol = {1: 0.01, 2: 0.001, 3: 0.01, 4: 0.001}
    for b, ref in cb.PAPER_MSE_VALUES.items():
        val = cb.solve_codebook(4096, b).unit_mse
        assert abs(val - ref) <= tol[b], (b, val, ref)


@pytest.mark.parametrize("b", [1, 2, 3, 4])
def test_gaussian_limit_matches_max_1960(b):
    d = 65536
    c = cb.solve_codebook(d, b)
    pos = c.centroids[c.num_levels // 2:] * math.sqrt(d)
    ref_c, ref_mse = MAX_1960[b]
    assert np.max(np.abs(pos - np.array(ref_c))) < 2e-3
    assert abs(c.unit_mse - ref_mse) / ref_mse < 2e-3


@pytest.mark.parametrize("d", [3, 16, 128, 1536])
@pytest.mark.parametrize("b", [1, 2, 3, 4, 5])
def test_lloyd_max_optimality_conditions(d, b):
    c = cb.solve_codebook(d, b)
    assert c.converged
    x = c.centroids
    assert np.all(np.diff(x) > 0) and x[0] > -1 and x[-1] < 1           # sorted, inside support
    assert np.allclose(x, -x[::-1], atol=1e-15)                           # symmetric (f_X even)
    assert np.allclose(c.boundaries, 0.5 * (x[:-1] + x[1:]), atol=0)       # nearest-neighbour condition
    edges = np.concatenate([[-1.0], c.boundaries, [1.0]])
    m0, m1, _ = dist.interval_moments(edges[:-1], edges[1:], d)
    assert np.max(np.abs(x - m1 / m0)) * math.sqrt(d) < 1e-9             # centroid condition
    assert abs(c.probabilities.sum() - 1.0) < 1e-12


@pytest.mark.parametrize("d,b", [(16, 2), (128, 3), (1536, 4)])
def test_cost_matches_direct_integration(d, b):
    c = cb.solve_codebook(d, b)
    edges = np.concatenate([[-1.0], c.boundaries, [1.0]])
    total = 0.0
    for i, ci in enumerate(c.centroids):
        v, _ = integrate.quad(lambda x: (x - ci) ** 2 * float(dist.pdf(x, d)), edges[i], edges[i + 1],
                              epsabs=1e-16, epsrel=1e-12, limit=200)
        total += v
    assert abs(total - c.cost) / c.cost < 1e-8


@pytest.mark.parametrize("d,b", [(16, 2), (128, 3), (128, 4)])
def test_codebook_is_a_local_minimum(d, b):
    c = cb.solve_codebook(d, b)
    rng = np.random.default_rng(0)
    for _ in range(50):
        pert = np.sort(c.centroids + rng.normal(scale=1e-3 / math.sqrt(d), size=c.num_levels))
        cost, _ = cb._cost(pert, d)
        assert cost > c.cost


@pytest.mark.parametrize("d", [16, 128, 1536])
def test_theorem1_upper_and_theorem3_lower_bounds(d):
    for b in range(1, 7):
        mse = cb.solve_codebook(d, b).unit_mse
        assert cb.theorem3_mse_lower_bound(b) <= mse <= cb.theorem1_mse_upper_bound(b), (b, mse)


@pytest.mark.parametrize("d", [128, 4096])
def test_panter_dite_regime(d):
    """For b > 4 the paper bounds C(f_X,b) by the Panter–Dite value (√3π/(2d))·4^{-b}."""
    ratios = []
    for b in (5, 6):
        c = cb.solve_codebook(d, b)
        bound = cb.panter_dite_gaussian(d, b)
        assert c.cost <= bound
        ratios.append(c.cost / bound)
    assert ratios[0] < ratios[1] <= 1.0 and ratios[0] > 0.9          # approaches the formula from below
    assert abs(cb.panter_dite_exact(4096, 5) / cb.panter_dite_gaussian(4096, 5) - 1) < 2e-3


@pytest.mark.parametrize("d", [128, 4096])
def test_entropy_remark(d):
    """Paper: at b = 4 the index entropy is about 3.8 bits."""
    assert abs(cb.solve_codebook(d, 4).entropy_bits() - 3.8) < 0.05


@pytest.mark.parametrize("b", [1, 2, 3, 4])
def test_monte_carlo_scalar_mse(b, device):
    """Quantize sampled sphere coordinates with nearest-centroid lookup on the data path:
    the empirical d·E[(X - q(X))²] matches d·C(f_X,b) within 4 standard errors."""
    d = 128
    c = cb.solve_codebook(d, b)
    cen, bnd = c.to_torch(device=device, dtype=torch.float32)
    x = dist.sample_sphere(20000, d, seed=99, device=device)
    q = cen[torch.bucketize(x, bnd)]
    per_vec = ((x - q) ** 2).sum(dim=1).double()        # = d · mean over coordinates
    est, se = per_vec.mean().item(), per_vec.std().item() / math.sqrt(per_vec.numel())
    assert abs(est - c.unit_mse) < 4 * se + 1e-6, (est, c.unit_mse, se)


def test_codebook_is_cached():
    assert cb.solve_codebook(128, 3) is cb.solve_codebook(128, 3)
