"""Stage 4 gate — Algorithm 2 (TurboQuant_prod) and Theorem 2.

Theorem 2 is an expectation over the quantizer's randomness (Π and S) for fixed x and y, so the
statistical tests average over many independent quantizers. Predictions used (SPEC D3):
  E<y, x̃> = <y, x>
  D_prod  = [ (π/2)||y||² · D_mse(b−1) − E<y, r>² ] / d     (r = residual of the MSE stage)
  for y uniform on the sphere and independent of x:  d · D_prod = (π/2 − 1/d) · D_mse(b−1)
"""
import math

import pytest
import torch

from turboquant import codebook as cb
from turboquant import distributions as dist
from turboquant.qjl import QJL, QJLConfig
from turboquant.quant_mse import TurboQuantMSE, TurboQuantMSEConfig
from turboquant.quant_prod import ProdCode, TurboQuantProd, TurboQuantProdConfig
from turboquant.seeding import derive_seed
from conftest import requires_cuda

BITS = [1, 2, 3, 4]


def make(d, b, seed=0, device="cpu", **kw):
    return TurboQuantProd(TurboQuantProdConfig(d=d, b=b, seed=seed, **kw), device=device)


def unit_pair(d, cos, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(d, generator=g, dtype=torch.float64); x /= x.norm()
    z = torch.randn(d, generator=g, dtype=torch.float64); z -= (z @ x) * x; z /= z.norm()
    return x.float(), (cos * x + math.sqrt(1 - cos * cos) * z).float()


def mean_se(v):
    v = torch.as_tensor(v, dtype=torch.float64).flatten()
    return v.mean().item(), v.std().item() / math.sqrt(v.numel())


# --------------------------------------------------------------------------- structure
def test_config_validation():
    with pytest.raises(ValueError):
        TurboQuantProdConfig(d=64, b=0)


@pytest.mark.parametrize("b", BITS)
def test_code_layout_and_bits(b, device):
    q = make(32, b, device=device)
    code = q.quant(torch.randn(3, 5, 32))
    assert code.idx.shape == (3, 5, 32) and code.idx.dtype == torch.uint8 and int(code.idx.max()) < 2 ** (b - 1)
    assert code.qjl.shape == (3, 5, 32) and code.qjl.dtype == torch.int8
    assert code.gamma.shape == (3, 5, 1) and code.norm.shape == (3, 5, 1)
    assert q.dequant(code).shape == (3, 5, 32)
    assert q.mse.b == b - 1
    assert q.bits_per_vector() == 32 * (b - 1) + 32 + 2 * 32


def test_stage_components_use_independent_streams():
    """A3: Π (inside the MSE stage) and S come from different seed streams."""
    q = make(128, 3, seed=4)
    assert q.mse.config.seed == derive_seed(4, "turboquant_prod", "mse")
    assert q.qjl.config.seed == derive_seed(4, "turboquant_prod", "qjl")
    corr = torch.corrcoef(torch.stack([q.mse.Pi.double().flatten(), q.qjl.S.double().flatten()]))[0, 1]
    assert abs(corr.item()) < 4 / 128


def test_algorithm2_composition_exact():
    """DeQuant_prod = DeQuant_mse(idx) + (√(π/2)/d)·γ·Sᵀqjl with r = x − DeQuant_mse(idx), in float64."""
    d, b = 64, 3
    q = make(d, b, seed=2, compute_dtype=torch.float64)
    x = dist.sample_sphere(200, d, seed=3, dtype=torch.float64)
    idx, qjl, gamma = q.quant_unit(x)
    x_mse = q.mse.centroids[idx.long()] @ q.mse.Pi
    r = x - x_mse
    assert torch.equal(qjl.long(), torch.where(r @ q.qjl.S.T >= 0, 1, -1).long())
    assert torch.allclose(gamma, r.norm(dim=1, keepdim=True))
    ref = x_mse + math.sqrt(math.pi / 2) / d * gamma * (qjl.double() @ q.qjl.S)
    assert torch.allclose(q.dequant_unit(idx, qjl, gamma), ref, atol=1e-12)


def test_one_bit_is_pure_qjl():
    """A9: b = 1 ⇒ x̃_mse = 0, r = x, γ = ||x|| = 1, and DeQuant_prod = Q_qjl^{-1}(Q_qjl(x))."""
    d = 64
    q = make(d, 1, seed=5)
    x = dist.sample_sphere(100, d, seed=6)
    idx, qjl, gamma = q.quant_unit(x)
    assert int(idx.max()) == 0 and torch.allclose(gamma, torch.ones_like(gamma), atol=1e-6)
    assert torch.equal(qjl, q.qjl.quant_signs(x))
    assert torch.allclose(q.dequant_unit(idx, qjl, gamma), q.qjl.dequant_signs(q.qjl.quant_signs(x)), atol=1e-6)


# --------------------------------------------------------------------------- Theorem 2: unbiasedness
@pytest.mark.parametrize("b", BITS)
@pytest.mark.parametrize("cos", [0.0, 0.5, 0.9])
def test_theorem2_unbiased_over_quantizers(b, cos):
    d, K = 64, 2000
    x, y = unit_pair(d, cos, seed=10 + b + int(10 * cos))
    vals = torch.empty(K, dtype=torch.float64)
    for s in range(K):
        q = make(d, b, seed=100_000 * b + 10_000 * int(10 * cos) + s)
        vals[s] = (y @ q.dequant_unit(*q.quant_unit(x))).item()
    m, se = mean_se(vals)
    assert abs(m - cos) < 4 * se, (b, cos, m, se)


def test_unbiased_on_worst_case_sparse_input():
    d, K, b = 64, 2000, 2
    x = torch.zeros(d); x[0] = 1
    y = torch.zeros(d); y[0] = 0.8; y[5] = 0.6
    vals = torch.tensor([(y @ (q := make(d, b, seed=2_000_000 + s)).dequant_unit(*q.quant_unit(x))).item() for s in range(K)],
                        dtype=torch.float64)
    m, se = mean_se(vals)
    assert abs(m - 0.8) < 4 * se


def test_prod_removes_the_bias_that_mse_has():
    """Same total bits b = 2, <y,x> = 0.8: TurboQuant_mse is shrunk by (1 − D_mse(2)), TurboQuant_prod is not."""
    d, K, b, cos = 64, 2000, 2, 0.8
    x, y = unit_pair(d, cos, seed=77)
    prod = torch.empty(K, dtype=torch.float64)
    mse = torch.empty(K, dtype=torch.float64)
    for s in range(K):
        qp = make(d, b, seed=3_000_000 + s)
        qm = TurboQuantMSE(TurboQuantMSEConfig(d=d, b=b, seed=4_000_000 + s))
        prod[s] = (y @ qp.dequant_unit(*qp.quant_unit(x))).item()
        mse[s] = (y @ qm.dequant_unit(qm.quant_unit(x))).item()
    mp, sp = mean_se(prod)
    mm, sm = mean_se(mse)
    assert abs(mp - cos) < 4 * sp
    expected_mse_mean = (1 - cb.solve_codebook(d, b).unit_mse) * cos
    assert abs(mm - expected_mse_mean) < 4 * sm and (cos - mm) > 10 * sm


# --------------------------------------------------------------------------- Theorem 2: distortion
@pytest.mark.parametrize("b", BITS)
def test_theorem2_distortion_matches_d3_and_bounds(b, device):
    """Random unit x, independent random unit y: d·D_prod = (π/2 − 1/d)·D_mse(b−1), averaged over quantizers."""
    d, K, n = 128, 30, 4000
    x = dist.sample_sphere(n, d, seed=20 + b, device=device)
    y = dist.sample_sphere(n, d, seed=40 + b, device=device)
    per_q = torch.empty(K, dtype=torch.float64)
    for s in range(K):
        q = make(d, b, seed=5_000_000 + 1000 * b + s, device=device)
        e = ((y * q.dequant(q.quant(x))).sum(1) - (y * x).sum(1)).double()
        per_q[s] = d * (e ** 2).mean().item()
    m, se = mean_se(per_q)
    pred = (math.pi / 2 - 1 / d) * cb.solve_codebook(d, b - 1).unit_mse
    assert abs(m - pred) < 4 * se, (b, m, pred, se)
    assert cb.theorem3_prod_lower_bound(b, d) * d < m < cb.theorem2_prod_upper_bound(b, d) * d


def test_paper_distortion_values():
    """Paper (Thm 2): d·D_prod ≈ 1.57, 0.56, 0.18, 0.047 for b = 1..4.
    These are exactly (π/2) × the paper's own ROUNDED D_mse(b−1) values (1, 0.36, 0.117, 0.03),
    truncated to the printed digits (SPEC E5). Exact values from this implementation are
    (π/2 − 1/d)·D_mse(b−1) = 1.571, 0.571, 0.184, 0.054 (d → ∞): consistent with the paper's
    D_mse at its printed precision, and all below the Theorem 2 bound."""
    paper_mse_prev = {1: 1.0, 2: 0.36, 3: 0.117, 4: 0.03}
    digits = {1: 2, 2: 2, 3: 2, 4: 3}
    for b, ref in cb.PAPER_PROD_VALUES.items():
        derived = math.floor(math.pi / 2 * paper_mse_prev[b] * 10 ** digits[b]) / 10 ** digits[b]
        assert abs(derived - ref) < 1e-12, (b, derived, ref)
    d = 4096
    exact = {b: (math.pi / 2 - 1 / d) * cb.solve_codebook(d, b - 1).unit_mse for b in (1, 2, 3, 4)}
    for b, ref in ((1, 1.571), (2, 0.571), (3, 0.184), (4, 0.054)):
        assert abs(exact[b] - ref) < 1e-3, (b, exact[b])
        assert exact[b] < cb.theorem2_prod_upper_bound(b, d) * d


def test_variance_flat_in_inner_product_while_mse_bias_grows(device):
    """Paper Fig. 2 (b = 2): prod's error is roughly constant in <y,x>; mse's error grows with it."""
    d, b, n = 128, 2, 20000
    x = dist.sample_sphere(n, d, seed=61, device=device)
    z = dist.sample_sphere(n, d, seed=62, device=device)
    z = z - (z * x).sum(1, keepdim=True) * x
    z = z / z.norm(dim=1, keepdim=True)
    qp = make(d, b, seed=63, device=device)
    qm = TurboQuantMSE(TurboQuantMSEConfig(d=d, b=b, seed=64), device=device)
    xp, xm = qp.dequant(qp.quant(x)), qm.dequant(qm.quant(x))
    err = {}
    for c in (0.0, 0.9):
        y = c * x + math.sqrt(1 - c * c) * z
        err[("prod", c)] = (((y * xp).sum(1) - c) ** 2).mean().item()
        err[("mse", c)] = (((y * xm).sum(1) - c) ** 2).mean().item()
    assert abs(err[("prod", 0.9)] / err[("prod", 0.0)] - 1) < 0.2
    assert err[("mse", 0.9)] / err[("mse", 0.0)] > 5


# --------------------------------------------------------------------------- general vectors & numerics
def test_norm_handling_scale_free_and_zero(device):
    q = make(128, 3, seed=7, device=device)
    u = dist.sample_sphere(2000, 128, seed=8)
    s = torch.exp(torch.randn(2000, 1, generator=torch.Generator().manual_seed(9)) * 3)
    x = (u * s).to(device)
    xt = q.dequant(q.quant(x))
    rel = ((x - xt) ** 2).sum(1) / (x ** 2).sum(1)
    xt_u = q.dequant_unit(*q.quant_unit(u.to(device)))
    rel_u = ((u.to(device) - xt_u) ** 2).sum(1)
    assert torch.allclose(rel, rel_u, rtol=1e-3, atol=1e-6)
    zero = q.quant(torch.zeros(2, 128))
    assert torch.all(q.dequant(zero) == 0)


def test_inner_products_fast_path(device):
    q = make(128, 3, seed=10, device=device)
    keys, queries = torch.randn(400, 128) * 3, torch.randn(16, 128)
    code = q.quant(keys)
    direct = queries.to(device) @ q.dequant(code).T
    assert torch.allclose(q.inner_products(queries, code), direct, rtol=1e-4, atol=1e-3)


def test_float32_matches_float64(device):
    d, b = 128, 3
    x = dist.sample_sphere(5000, d, seed=11, dtype=torch.float64)
    y = dist.sample_sphere(5000, d, seed=12, dtype=torch.float64)
    q64 = make(d, b, seed=13, compute_dtype=torch.float64)
    q32 = make(d, b, seed=13, device=device)
    e64 = (y * q64.dequant(q64.quant(x))).sum(1)
    e32 = (y.to(device).float() * q32.dequant(q32.quant(x.float()))).sum(1).cpu().double()
    diff = (e64 - e32).abs()
    assert (diff > 1e-4).float().mean().item() < 1e-3          # only boundary/sign flips differ
    assert ((e64 - e32) ** 2).mean() / ((e64 - (y * x).sum(1)) ** 2).mean() < 1e-2


@requires_cuda
def test_cpu_and_gpu_agree():
    x = torch.randn(5000, 128)
    a, g = make(128, 3, seed=14), make(128, 3, seed=14, device="cuda")
    ca, cg = a.quant(x), g.quant(x.cuda())
    assert (ca.idx != cg.idx.cpu()).float().mean().item() < 1e-4
    assert (ca.qjl != cg.qjl.cpu()).float().mean().item() < 1e-3
