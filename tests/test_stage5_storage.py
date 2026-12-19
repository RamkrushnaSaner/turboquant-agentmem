"""Stage 5 gate — exact storage (bit-packing), stored-float precision (A4), the paper's entropy
remark, and the Theorem 3 gap."""
import math

import pytest
import torch
from scipy import stats

import turboquant.packing as packing
from turboquant import codebook as cb
from turboquant import distributions as dist
from turboquant.entropy import huffman_average_length, huffman_code_lengths, index_entropy, index_probabilities
from turboquant.packing import pack_bits, pack_signs, packed_nbytes, unpack_bits, unpack_signs
from turboquant.quant_mse import TurboQuantMSE, TurboQuantMSEConfig
from turboquant.quant_prod import TurboQuantProd, TurboQuantProdConfig
from turboquant.storage import (compression_ratio, pack_mse_code, pack_prod_code, storage_bits_per_vector,
                                unpack_mse_code, unpack_prod_code)
from conftest import requires_cuda


def reference_pack(values, b):
    """Slow pure-Python reference of the documented layout (8 values → b bytes, little-endian)."""
    vals = list(values) + [0] * ((-len(values)) % 8)
    out = []
    for g in range(0, len(vals), 8):
        word = 0
        for k, v in enumerate(vals[g:g + 8]):
            word |= int(v) << (b * k)
        out += [(word >> (8 * j)) & 0xFF for j in range(b)]
    return out


# --------------------------------------------------------------------------- bit-packing
@pytest.mark.parametrize("b", range(1, 9))
@pytest.mark.parametrize("n", [1, 7, 8, 13, 128, 1536])
def test_pack_matches_reference_layout(b, n):
    g = torch.Generator().manual_seed(1000 * b + n)
    v = torch.randint(0, 2 ** b, (n,), generator=g)
    assert pack_bits(v, b).tolist() == reference_pack(v.tolist(), b)


@pytest.mark.parametrize("b", range(0, 9))
def test_roundtrip_and_length(b, device):
    g = torch.Generator().manual_seed(b)
    for n in (5, 8, 100, 128):
        v = torch.randint(0, max(2 ** b, 1), (2, 3, n), generator=g).to(torch.uint8).to(device)
        p = pack_bits(v, b)
        assert p.dtype == torch.uint8 and p.shape == (2, 3, packed_nbytes(n, b))
        assert torch.equal(unpack_bits(p, b, n), v)


def test_rejects_out_of_range_values():
    with pytest.raises(ValueError):
        pack_bits(torch.tensor([0, 8]), 3)
    with pytest.raises(ValueError):
        unpack_bits(torch.zeros(5, dtype=torch.uint8), 3, 16)


def test_sign_packing(device):
    s = (torch.randint(0, 2, (50, 128)) * 2 - 1).to(torch.int8).to(device)
    p = pack_signs(s)
    assert p.shape == (50, 16) and torch.equal(unpack_signs(p, 128), s)


def test_chunked_packing_matches(monkeypatch, device):
    v = torch.randint(0, 16, (500, 128), dtype=torch.uint8).to(device)
    full = pack_bits(v, 4)
    monkeypatch.setattr(packing, "_MAX_CHUNK_VALUES", 300)
    assert torch.equal(pack_bits(v, 4), full)
    assert torch.equal(unpack_bits(full, 4, 128), v)


@requires_cuda
def test_cpu_and_gpu_bytes_identical():
    v = torch.randint(0, 8, (1000, 1536), dtype=torch.uint8)
    assert torch.equal(pack_bits(v, 3), pack_bits(v.cuda(), 3).cpu())


# --------------------------------------------------------------------------- packed codes
@pytest.mark.parametrize("b", [1, 2, 3, 4])
def test_packed_mse_decodes_bit_exactly(b, device):
    q = TurboQuantMSE(TurboQuantMSEConfig(d=100, b=b, seed=1), device=device)
    code = q.quant(torch.randn(64, 100))
    back = unpack_mse_code(pack_mse_code(code, b))
    assert torch.equal(back.idx, code.idx) and torch.equal(q.dequant(back), q.dequant(code))


@pytest.mark.parametrize("b", [1, 2, 3, 4])
def test_packed_prod_decodes_bit_exactly(b, device):
    q = TurboQuantProd(TurboQuantProdConfig(d=100, b=b, seed=2), device=device)
    code = q.quant(torch.randn(64, 100))
    back = unpack_prod_code(pack_prod_code(code, b))
    assert torch.equal(back.idx, code.idx) and torch.equal(back.qjl, code.qjl)
    queries = torch.randn(5, 100)
    assert torch.equal(q.inner_products(queries, back), q.inner_products(queries, code))


@pytest.mark.parametrize("d", [100, 128, 1536])
@pytest.mark.parametrize("norm_dtype", [torch.float16, torch.float32])
def test_measured_bytes_equal_formula(d, norm_dtype):
    n = 37
    x = torch.randn(n, d)
    for b in (1, 2, 3, 4):
        qm = TurboQuantMSE(TurboQuantMSEConfig(d=d, b=b, seed=3, norm_dtype=norm_dtype))
        pm = pack_mse_code(qm.quant(x), b)
        assert pm.nbytes() * 8 == n * storage_bits_per_vector(d, b, "mse", norm_dtype)
        qp = TurboQuantProd(TurboQuantProdConfig(d=d, b=b, seed=4, norm_dtype=norm_dtype))
        pp = pack_prod_code(qp.quant(x), b)
        assert pp.nbytes() * 8 == n * storage_bits_per_vector(d, b, "prod", norm_dtype)


def test_rate_accounting_matches_paper_definition():
    """B = b·d bits per vector for the indices (paper), plus the stored floats; d = 128 has no padding."""
    d = 128
    for b in (2, 3, 4):
        assert storage_bits_per_vector(d, b, "mse", torch.float16) == b * d + 16
        assert storage_bits_per_vector(d, b, "prod", torch.float16) == b * d + 32
    assert abs(compression_ratio(128, 4, "mse", torch.float16) - 16 / 4.125) < 1e-12
    assert abs(compression_ratio(128, 4, "prod", torch.float16) - 16 / 4.25) < 1e-12


# --------------------------------------------------------------------------- stored-float precision (A4)
@pytest.mark.parametrize("variant", ["mse", "prod"])
def test_half_precision_norms_cost_almost_nothing(variant, device):
    """fp16 norms add a relative error ~2^-11 to the scale: < 0.1 % of the quantization error at b = 4."""
    d, b, n = 128, 4, 20000
    g = torch.Generator().manual_seed(5)
    x = dist.sample_sphere(n, d, seed=6) * torch.exp(torch.randn(n, 1, generator=g) * 2)
    x = x.to(device)
    errs = {}
    for nd in (torch.float32, torch.float16, torch.bfloat16):
        if variant == "mse":
            q = TurboQuantMSE(TurboQuantMSEConfig(d=d, b=b, seed=7, norm_dtype=nd), device=device)
        else:
            q = TurboQuantProd(TurboQuantProdConfig(d=d, b=b, seed=7, norm_dtype=nd), device=device)
        xt = q.dequant(q.quant(x))
        errs[nd] = (((x - xt) ** 2).sum(1) / (x ** 2).sum(1)).mean().item()
    assert abs(errs[torch.float16] / errs[torch.float32] - 1) < 1e-3
    assert abs(errs[torch.bfloat16] / errs[torch.float32] - 1) < 1e-2


def test_half_precision_overflow_and_bad_inputs_raise():
    q16 = TurboQuantMSE(TurboQuantMSEConfig(d=64, b=3, norm_dtype=torch.float16))
    with pytest.raises(ValueError):
        q16.quant(torch.full((2, 64), 1e4))                  # norm 8e4 > 65504
    q32 = TurboQuantMSE(TurboQuantMSEConfig(d=64, b=3))
    q32.quant(torch.full((2, 64), 1e4))                      # fine in float32
    bad = torch.randn(2, 64); bad[0, 0] = float("nan")
    with pytest.raises(ValueError):
        q32.quant(bad)
    p16 = TurboQuantProd(TurboQuantProdConfig(d=64, b=3, norm_dtype=torch.float16))
    with pytest.raises(ValueError):
        p16.quant(torch.full((2, 64), 1e4))


def test_half_precision_underflow_is_documented_behaviour():
    """A4: norms below the fp16 subnormal range flush to 0 and decode to zero (float32 avoids this)."""
    q16 = TurboQuantMSE(TurboQuantMSEConfig(d=64, b=3, norm_dtype=torch.float16))
    tiny = torch.full((1, 64), 1e-10)
    assert torch.all(q16.dequant(q16.quant(tiny)) == 0)
    q32 = TurboQuantMSE(TurboQuantMSEConfig(d=64, b=3))
    assert torch.all(q32.dequant(q32.quant(tiny)) != 0)


# --------------------------------------------------------------------------- entropy remark
def test_entropy_remark_of_the_paper():
    """Paper: entropy at b = 4 ≈ 3.8 bits; optimal prefix codes save about 5 %."""
    for d in (128, 1536):
        H = index_entropy(d, 4)
        L = huffman_average_length(index_probabilities(d, 4))
        assert abs(H - 3.8) < 0.05
        assert H <= L < H + 1
        assert 0.04 < 1 - L / 4 < 0.06


def test_huffman_is_a_valid_prefix_code():
    for b in (1, 2, 3, 4, 5):
        lengths = huffman_code_lengths(index_probabilities(128, b))
        assert abs(sum(2.0 ** -l for l in lengths) - 1) < 1e-12        # Kraft equality (full binary tree)


def test_empirical_index_frequencies_match_cell_probabilities(device):
    d, b = 128, 4
    q = TurboQuantMSE(TurboQuantMSEConfig(d=d, b=b, seed=8), device=device)
    idx = q.quant_unit(dist.sample_sphere(20000, d, seed=9, device=device)).flatten().cpu().long()
    counts = torch.bincount(idx, minlength=2 ** b).double().numpy()
    expected = index_probabilities(d, b) * counts.sum()
    # coordinates within a vector are only nearly independent, so use a conservative threshold
    assert stats.chisquare(counts, expected).pvalue > 1e-4


# --------------------------------------------------------------------------- Theorem 3 gap
def test_gap_to_theorem3_lower_bound():
    """Paper: the MSE upper bound is within √3π/2 ≈ 2.7 of the lower bound; at b = 1 the gap is ≈ 1.45."""
    ratios = [cb.solve_codebook(1536, b).unit_mse / cb.theorem3_mse_lower_bound(b) for b in range(1, 7)]
    assert abs(ratios[0] - 1.45) < 0.01
    assert all(r1 < r2 for r1, r2 in zip(ratios, ratios[1:]))
    assert ratios[-1] < math.sqrt(3) * math.pi / 2
