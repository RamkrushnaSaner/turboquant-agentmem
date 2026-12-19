"""Stage 3 gate — QJL (Definition 1) and Lemma 4.

Lemma 4 is a statement over the randomness of S for FIXED x, y, so the statistical tests draw
many independent S (one QJL instance per seed) and average.
Exact variance used below (SPEC D2): Var<y, x̃> = ((π/2)||y||² − <y,x>²) / d for unit x.
"""
import math

import pytest
import torch
from scipy import stats

from turboquant.qjl import QJL, QJLCode, QJLConfig
from turboquant.rotation import random_rotation
from turboquant.seeding import derive_seed
from conftest import requires_cuda


def make(d, seed=0, device="cpu", **kw):
    return QJL(QJLConfig(d=d, seed=seed, **kw), device=device)


def unit_pair(d, cos, seed):
    """Unit x and unit y with <y, x> = cos."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(d, generator=g, dtype=torch.float64); x /= x.norm()
    z = torch.randn(d, generator=g, dtype=torch.float64); z -= (z @ x) * x; z /= z.norm()
    return x.float(), (cos * x + math.sqrt(1 - cos * cos) * z).float()


def estimates(x, y, K, base_seed, **kw):
    d = x.numel()
    out = torch.empty(K, dtype=torch.float64)
    for s in range(K):
        q = make(d, seed=base_seed + s, **kw)
        out[s] = (y @ q.dequant_signs(q.quant_signs(x))).item()
    return out


# --------------------------------------------------------------------------- Definition 1
def test_matrix_is_standard_gaussian():
    """Definition 1: S_ij ~ N(0,1) i.i.d. (not Rademacher, not rescaled)."""
    S = make(256, seed=3).S.double().flatten()
    assert abs(S.mean().item()) < 4 / math.sqrt(S.numel())
    assert abs(S.var().item() - 1) < 0.01
    assert stats.kstest(S.numpy(), "norm").pvalue > 1e-3


def test_signs_and_shapes(device):
    q = make(32, device=device)
    x = torch.randn(4, 7, 32)
    z = q.quant_signs(x)
    assert z.shape == (4, 7, 32) and z.dtype == torch.int8
    assert set(torch.unique(z).tolist()) <= {-1, 1}
    assert q.dequant_signs(z).shape == (4, 7, 32)


def test_definition_one_formulas(device):
    """quant = sign(Sx), dequant = (√(π/2)/d) Sᵀ z, checked against direct float64 formulas."""
    d = 64
    q = make(d, seed=1, compute_dtype=torch.float64)
    x = torch.randn(10, d, dtype=torch.float64)
    S = q.S
    z_ref = torch.where(x @ S.T >= 0, 1, -1)
    assert torch.equal(q.quant_signs(x).long(), z_ref.long())
    assert torch.allclose(q.dequant_signs(z_ref), math.sqrt(math.pi / 2) / d * (z_ref.double() @ S))
    assert q.scale == math.sqrt(math.pi / 2) / d


def test_sign_of_zero_is_plus_one():
    """A7."""
    assert torch.all(make(16).quant_signs(torch.zeros(3, 16)) == 1)


def test_scale_invariance_and_norm_carrying_form(device):
    q = make(64, seed=2, device=device)
    x = torch.randn(50, 64)
    assert torch.equal(q.quant_signs(x), q.quant_signs(7.5 * x))
    code = q.quant(x)
    u = x / x.norm(dim=1, keepdim=True)
    assert torch.allclose(q.dequant(code).cpu(), (q.dequant_signs(q.quant_signs(u)) * x.norm(dim=1, keepdim=True).to(device)).cpu(), atol=1e-5)
    zero = q.quant(torch.zeros(2, 64))
    assert torch.all(q.dequant(zero) == 0)


def test_independent_stream_from_rotation():
    """A3: S and Π built from the same base seed come from different streams."""
    assert derive_seed(5, "qjl", "S") != derive_seed(5, "turboquant_mse", "rotation")
    S = make(128, seed=5).S.double()
    P = random_rotation(128, derive_seed(5, "turboquant_mse", "rotation"), dtype=torch.float64)
    corr = torch.corrcoef(torch.stack([S.flatten(), P.flatten()]))[0, 1].item()
    assert abs(corr) < 4 / 128


# --------------------------------------------------------------------------- Lemma 4
CASES = [(16, 0.0), (16, 0.7), (128, 0.0), (128, 0.6), (128, 1.0)]


@pytest.mark.parametrize("d,cos", CASES)
def test_lemma4_unbiased(d, cos):
    x, y = unit_pair(d, cos, seed=int(100 * cos) + d)
    v = estimates(x, y, 4000, base_seed=10_000 * d + int(1000 * cos))
    se = v.std().item() / math.sqrt(v.numel())
    assert abs(v.mean().item() - cos) < 4 * se + 1e-9, (d, cos, v.mean().item(), se)


@pytest.mark.parametrize("d,cos", CASES)
def test_lemma4_variance_exact_and_bound(d, cos):
    x, y = unit_pair(d, cos, seed=7 + d)
    v = estimates(x, y, 4000, base_seed=500_000 + 10_000 * d + int(1000 * cos))
    var = v.var().item()
    pred = ((math.pi / 2) - cos ** 2) / d                       # SPEC D2
    m4 = ((v - v.mean()) ** 4).mean().item()
    se_var = math.sqrt(max(m4 - var ** 2, 1e-30) / v.numel())
    assert abs(var - pred) < 5 * se_var, (d, cos, var, pred, se_var)
    assert pred <= math.pi / (2 * d) + 1e-15                     # Lemma 4 bound (||y|| = 1)


def test_lemma4_for_worst_case_sparse_input():
    """x = e1 (all mass on one coordinate) is still unbiased with Gaussian S."""
    d = 32
    x = torch.zeros(d); x[0] = 1
    y = torch.zeros(d); y[0] = 0.8; y[1] = 0.6
    v = estimates(x, y, 4000, base_seed=900_000)
    assert abs(v.mean().item() - 0.8) < 4 * v.std().item() / math.sqrt(4000)


def test_rademacher_would_be_biased_on_sparse_inputs():
    """Why the paper's Gaussian S matters: with ±1 entries and x = e1, sign(s_i·x) = s_i1, so the
    estimator's mean is √(π/2)·<y,x> ≈ 1.25·<y,x> (a 25 % bias). Gaussian S has no such bias."""
    d, K = 32, 4000
    x = torch.zeros(d); x[0] = 1
    y = torch.zeros(d); y[0] = 0.8; y[1] = 0.6
    g = torch.Generator().manual_seed(0)
    vals = []
    for _ in range(K):
        R = (torch.randint(0, 2, (d, d), generator=g) * 2 - 1).float()
        vals.append((y @ (math.sqrt(math.pi / 2) / d * (torch.sign(R @ x) @ R))).item())
    assert abs(sum(vals) / K / 0.8 - math.sqrt(math.pi / 2)) < 0.01


def test_missing_sqrt_pi_over_2_would_be_biased():
    """Regression guard: the factor √(π/2) is what removes the 2/π-type shrinkage of sign bits."""
    d = 128
    x, y = unit_pair(d, 0.6, seed=11)
    v = estimates(x, y, 3000, base_seed=1_200_000)
    ratio = v.mean().item() / 0.6
    assert abs(ratio - 1) < 0.02
    assert abs(ratio / math.sqrt(math.pi / 2) - math.sqrt(2 / math.pi)) < 0.02   # without factor: 0.798


def test_error_shrinks_like_one_over_sqrt_d():
    sds = {}
    for d in (64, 256):
        x, y = unit_pair(d, 0.0, seed=d)
        sds[d] = estimates(x, y, 2000, base_seed=2_000_000 + d).std().item()
    assert abs(sds[64] / sds[256] - 2.0) < 0.15


def test_non_square_projection_extension():
    """m ≠ d is an extension (not used in reproduction); the estimator stays unbiased with √(π/2)/m."""
    d, m, K = 32, 96, 3000
    x, y = unit_pair(d, 0.5, seed=3)
    vals = torch.empty(K, dtype=torch.float64)
    for s in range(K):
        q = make(d, seed=3_000_000 + s, m=m)
        vals[s] = (y @ q.dequant_signs(q.quant_signs(x))).item()
    assert abs(vals.mean().item() - 0.5) < 4 * vals.std().item() / math.sqrt(K)
    assert abs(vals.var().item() - (math.pi / 2 - 0.25) / m) < 0.15 * (math.pi / 2 - 0.25) / m


# --------------------------------------------------------------------------- numerics and helpers
def test_inner_products_helper_matches_dequant(device):
    q = make(128, seed=4, device=device)
    keys, queries = torch.randn(300, 128), torch.randn(16, 128)
    code = q.quant(keys)
    direct = queries.to(device) @ q.dequant(code).T
    assert torch.allclose(q.inner_products(queries, code), direct, rtol=1e-4, atol=1e-4)


def test_float32_signs_match_float64(device):
    d = 128
    x = torch.randn(20000, d, dtype=torch.float64)
    s64 = make(d, seed=6, compute_dtype=torch.float64).quant_signs(x)
    s32 = make(d, seed=6, device=device).quant_signs(x.float()).cpu()
    assert (s64 != s32).float().mean().item() < 1e-5


@requires_cuda
def test_cpu_and_gpu_agree():
    a, g = make(256, seed=8), make(256, seed=8, device="cuda")
    assert torch.equal(a.S, g.S.cpu())
    x = torch.randn(5000, 256)
    assert (a.quant_signs(x) != g.quant_signs(x.cuda()).cpu()).float().mean().item() < 1e-5


def test_chunked_processing_matches(device):
    x = torch.randn(2000, 64)
    a = make(64, seed=9, device=device)
    b = make(64, seed=9, device=device, max_chunk_elements=500)
    assert (a.quant_signs(x) != b.quant_signs(x)).float().mean().item() < 1e-5


def test_bit_accounting():
    assert make(128).bits_per_vector() == 128 + 32
    assert make(128, norm_dtype=torch.float16).bits_per_vector() == 128 + 16
