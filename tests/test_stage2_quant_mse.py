"""Stage 2 gate — Algorithm 1 (TurboQuant_mse) and Theorem 1.

Theorem 1 is a statement for EVERY fixed unit x, with the expectation over the quantizer's
randomness (Π). The tests therefore check both regimes:
  * many random inputs through one quantizer (how it is used in practice), and
  * fixed worst-case inputs averaged over many independent quantizers (what the theorem says).
"""
import math

import numpy as np
import pytest
import torch

from turboquant import codebook as cb
from turboquant import distributions as dist
from turboquant.quant_mse import MSECode, TurboQuantMSE, TurboQuantMSEConfig
from conftest import requires_cuda

BITS = [1, 2, 3, 4]


def make(d, b, seed=0, device="cpu", **kw):
    return TurboQuantMSE(TurboQuantMSEConfig(d=d, b=b, seed=seed, **kw), device=device)


def mean_and_se(v: torch.Tensor):
    v = v.double().flatten()
    return v.mean().item(), v.std().item() / math.sqrt(v.numel())


# --------------------------------------------------------------------------- structure
def test_config_validation():
    with pytest.raises(ValueError):
        TurboQuantMSEConfig(d=2, b=2)
    with pytest.raises(ValueError):
        TurboQuantMSEConfig(d=64, b=9)


@pytest.mark.parametrize("b", [0, 1, 2, 3, 4])
def test_output_types_shapes_and_ranges(b, device):
    q = make(32, b, device=device)
    x = torch.randn(2, 3, 5, 32)
    code = q.quant(x)
    assert code.idx.shape == (2, 3, 5, 32) and code.idx.dtype == torch.uint8
    assert code.norm.shape == (2, 3, 5, 1) and code.norm.dtype == torch.float32
    assert int(code.idx.max()) < 2 ** b
    assert q.dequant(code).shape == (2, 3, 5, 32)


def test_global_parameters_are_fixed_per_instance():
    """A2: same seed -> same Π and codebook; Π does not change between calls."""
    a, b = make(64, 3, seed=7), make(64, 3, seed=7)
    assert torch.equal(a.Pi, b.Pi) and torch.equal(a.centroids, b.centroids)
    assert not torch.equal(a.Pi, make(64, 3, seed=8).Pi)
    x = torch.randn(10, 64)
    assert torch.equal(a.quant(x).idx, a.quant(x).idx)


def test_bucketize_equals_bruteforce_argmin(device):
    """A6: idx_j = argmin_k |y_j - c_k|. Any disagreement must be a genuine float tie at a midpoint."""
    q = make(128, 4, device=device)
    y = dist.sample_sphere(20000, 128, seed=5, device=device)
    fast = q.assign(y).long()
    brute = (y.unsqueeze(-1) - q.centroids).abs().argmin(dim=-1)
    diff = fast != brute
    assert diff.float().mean().item() < 1e-6
    if diff.any():
        gap = (y[diff].unsqueeze(-1) - q.boundaries).abs().min(dim=-1).values
        assert gap.max().item() < 1e-6


def test_exact_ties_go_to_lower_cell():
    q = make(64, 3)
    idx = q.assign(q.boundaries.clone())
    assert idx.tolist() == list(range(len(q.boundaries)))


def test_zero_bits_is_single_centroid():
    q = make(64, 0)
    x = torch.randn(100, 64)
    assert int(q.quant(x).idx.max()) == 0
    assert q.dequant(q.quant(x)).abs().max().item() == 0.0     # centroid 0 -> x̃ = 0


# --------------------------------------------------------------------------- Theorem 1
@pytest.mark.parametrize("d", [64, 128, 1536])
@pytest.mark.parametrize("b", BITS)
def test_theorem1_random_inputs(d, b, device):
    """Empirical D_mse over random unit inputs equals d·C(f_X,b) and lies inside the bounds."""
    q = make(d, b, seed=11, device=device)
    n = 20000 if d <= 128 else 4000
    x = dist.sample_sphere(n, d, seed=12, device=device)
    err = ((x - q.dequant_unit(q.quant_unit(x))) ** 2).sum(dim=1)
    m, se = mean_and_se(err)
    pred = cb.solve_codebook(d, b).unit_mse
    assert abs(m - pred) < 4 * se + 1e-6, (m, pred, se)
    assert cb.theorem3_mse_lower_bound(b) < m < cb.theorem1_mse_upper_bound(b)


@pytest.mark.parametrize("kind", ["basis", "outliers", "constant", "alternating"])
def test_theorem1_fixed_worst_case_inputs(kind):
    """For each FIXED unit x, the average of ||x − x̃||² over independent quantizers equals d·C."""
    d, K = 64, 1500
    x = torch.ones(d, dtype=torch.float64)
    if kind == "basis":
        x = torch.zeros(d, dtype=torch.float64); x[0] = 1
    elif kind == "outliers":
        x[:2] = 50.0
    elif kind == "alternating":
        x[1::2] = -1.0
    x = (x / x.norm()).float()
    for b in BITS:
        errs = torch.empty(K)
        for s in range(K):
            q = make(d, b, seed=100_000 + s)
            errs[s] = ((x - q.dequant_unit(q.quant_unit(x))) ** 2).sum()
        m, se = mean_and_se(errs)
        pred = cb.solve_codebook(d, b).unit_mse
        assert abs(m - pred) < 4 * se, (kind, b, m, pred, se)
        assert m < cb.theorem1_mse_upper_bound(b)


def test_paper_values_at_paper_precision(device):
    """d·C at d = 1536 (the paper's §4.1 dimension) vs 0.36 / 0.117 / 0.03 / 0.009."""
    tol = {1: 0.01, 2: 0.001, 3: 0.01, 4: 0.001}
    for b, ref in cb.PAPER_MSE_VALUES.items():
        q = make(1536, b, seed=3, device=device)
        x = dist.sample_sphere(4000, 1536, seed=4, device=device)
        m, _ = mean_and_se(((x - q.dequant_unit(q.quant_unit(x))) ** 2).sum(dim=1))
        assert abs(m - ref) <= tol[b], (b, m, ref)


def test_data_oblivious_on_outlier_heavy_inputs(device):
    """KV-like inputs (a few huge channels plus a common offset, so all inputs point in similar
    directions) have the same expected D_mse as random ones — in expectation over Π, which is
    exactly what Theorem 1 promises. For ONE fixed Π the realised error on such concentrated data
    fluctuates by O(1/√d) (SPEC O1), so the test averages over independent quantizers."""
    d, b, K, n = 128, 3, 200, 256
    g = torch.Generator().manual_seed(21)
    scale = torch.ones(d); scale[torch.randperm(d, generator=g)[:8]] = 25.0
    x = torch.randn(n, d, generator=g) * scale + 3.0
    x = (x / x.norm(dim=1, keepdim=True)).to(device)
    per_quantizer = torch.empty(K)
    for s in range(K):
        q = make(d, b, seed=300_000 + s, device=device)
        per_quantizer[s] = ((x - q.dequant_unit(q.quant_unit(x))) ** 2).sum(dim=1).mean()
    m, se = mean_and_se(per_quantizer)
    pred = cb.solve_codebook(d, b).unit_mse
    assert abs(m - pred) < 4 * se, (m, pred, se)


# --------------------------------------------------------------------------- inner-product bias
@pytest.mark.parametrize("b", BITS)
def test_inner_product_bias_identity(b):
    """Derived identity (SPEC D1): E<y, x̃> = (1 − D_mse)<y, x> for unit x, any y.
    The paper states the b = 1, large-d case (factor 2/π) and that the bias shrinks with b."""
    d, K = 64, 3000
    g = torch.Generator().manual_seed(b)
    x = torch.randn(d, generator=g); x /= x.norm()
    z = torch.randn(d, generator=g); z -= (z @ x) * x; z /= z.norm()
    y = 0.8 * x + 0.6 * z
    vals = torch.empty(K)
    norms = torch.empty(K)
    for s in range(K):
        xt = make(d, b, seed=200_000 + s).dequant_unit(make(d, b, seed=200_000 + s).quant_unit(x))
        vals[s] = y @ xt
        norms[s] = xt @ xt
    m, se = mean_and_se(vals)
    D = cb.solve_codebook(d, b).unit_mse
    assert abs(m - (1 - D) * 0.8) < 4 * se, (b, m, (1 - D) * 0.8, se)
    m2, se2 = mean_and_se(norms)                       # E||x̃||² = 1 − D_mse
    assert abs(m2 - (1 - D)) < 4 * se2 + 1e-6


def test_paper_two_over_pi_bias_at_one_bit():
    """Paper §3.2: for b = 1 and large d, E<y, x̃> = (2/π)<y, x>."""
    factor = 1 - cb.solve_codebook(4096, 1).unit_mse
    assert abs(factor - 2 / math.pi) < 1e-3


# --------------------------------------------------------------------------- norms and dtypes
def test_norm_handling_and_scale_equivariance(device):
    q = make(128, 3, seed=1, device=device)
    g = torch.Generator().manual_seed(3)
    u = dist.sample_sphere(2000, 128, seed=8)
    s = torch.exp(torch.randn(2000, 1, generator=g) * 3)            # norms over ~8 orders of magnitude
    x = (u * s).to(device)
    xt = q.dequant(q.quant(x))
    rel = ((x - xt) ** 2).sum(1) / (x ** 2).sum(1)
    m, se = mean_and_se(rel)
    assert abs(m - cb.solve_codebook(128, 3).unit_mse) < 4 * se          # relative error is scale-free
    same = (q.quant(x).idx == q.quant_unit(u.to(device))).float().mean().item()
    assert same > 1 - 1e-4


def test_zero_vector(device):
    q = make(64, 2, device=device)
    x = torch.zeros(3, 64)
    code = q.quant(x)
    assert torch.all(code.norm == 0) and torch.all(q.dequant(code) == 0)


def test_norm_dtype_accounting():
    assert make(128, 4).bits_per_coordinate() == 4 + 32 / 128
    assert make(128, 4, norm_dtype=torch.float16).bits_per_coordinate() == 4 + 16 / 128


def test_half_precision_input_is_upcast(device):
    q = make(64, 3, device=device)
    x = torch.randn(50, 64).half()
    assert torch.equal(q.quant(x).idx, q.quant(x.float()).idx)


def test_float32_data_path_matches_float64(device):
    """A10: float32 changes an index only for coordinates within float error of a boundary."""
    d, b = 128, 4
    x = dist.sample_sphere(20000, d, seed=31, dtype=torch.float64)
    q64 = make(d, b, seed=5, compute_dtype=torch.float64)
    q32 = make(d, b, seed=5, device=device)
    i64, i32 = q64.quant_unit(x), q32.quant_unit(x.float()).cpu()
    assert (i64 != i32).float().mean().item() < 1e-4
    x64 = q64.dequant_unit(i64)
    x32 = q32.dequant_unit(i32.to(device)).cpu().double()
    quant_err = ((x - x64) ** 2).sum(1).mean()
    assert ((x32 - x64) ** 2).sum(1).mean() / quant_err < 1e-3


@requires_cuda
def test_cpu_and_gpu_agree():
    x = dist.sample_sphere(20000, 128, seed=41)
    a, g = make(128, 3, seed=9), make(128, 3, seed=9, device="cuda")
    assert torch.equal(a.Pi, g.Pi.cpu())
    assert (a.quant_unit(x) != g.quant_unit(x.cuda()).cpu()).float().mean().item() < 1e-5


def test_chunked_processing_matches(device):
    x = torch.randn(3000, 128)
    full = make(128, 3, seed=2, device=device)
    tiny = make(128, 3, seed=2, device=device, max_chunk_elements=1000)
    assert (full.quant(x).idx != tiny.quant(x).idx).float().mean().item() < 1e-5
    assert torch.allclose(full.dequant(full.quant(x)), tiny.dequant(full.quant(x)), atol=1e-5)


def test_inner_products_helper(device):
    q = make(128, 3, seed=4, device=device)
    keys, queries = torch.randn(500, 128), torch.randn(20, 128)
    code = q.quant(keys)
    direct = queries.to(device) @ q.dequant(code).T
    fast = q.inner_products(queries, code)
    assert torch.allclose(fast, direct, rtol=1e-4, atol=1e-4)
