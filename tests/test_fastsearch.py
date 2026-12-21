"""B1 gate: the bit-plane layout, the Triton kernels (Triton's CPU interpreter without a GPU), the re-check and stage B1."""
import os
import sys

import torch

if not torch.cuda.is_available() and "triton" not in sys.modules:
    os.environ.setdefault("TRITON_INTERPRET", "1")            # must precede Triton's first import

import json
import shutil

import numpy as np
import pytest

from experiments import agentmem_eval as V
from experiments import stage_a4 as S4
from experiments import stage_a5 as S5
from experiments import stage_b1 as B1
from turboquant import fastsearch as FS
from turboquant.index import TurboQuantIndex
from turboquant.storage import unpack_mse_code

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
CUDA = torch.cuda.is_available()
KERNELS_OK = FS.triton_available() and (CUDA or os.environ.get("TRITON_INTERPRET") == "1")
requires_kernels = pytest.mark.skipif(not KERNELS_OK, reason="needs Triton (GPU, or its interpreter set at start-up)")
DEV = "cuda" if CUDA else "cpu"


def index_of(n=500, d=64, b=2, seed=0, device="cpu", unit=False):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, d, generator=g) * (torch.rand(n, 1, generator=g) + 0.5)
    if unit:
        X = X / X.norm(dim=1, keepdim=True)
    idx = TurboQuantIndex(d, b, "mse", seed=seed + 1, device=device, max_chunk_elements=64 * d)   # several chunks
    idx.add(X.to(device))
    return idx, X


def rel_err(s, ref, Q, X) -> float:
    """Largest |score − float64| / (‖q‖·‖x‖). The protocol's limit of 2e-5 is stated for the real, unit-length
    embeddings (scores ≤ 1); scaled by ‖q‖·‖x‖ it means the same for test vectors of any length."""
    scale = Q.double().cpu().norm(dim=1)[:, None] * X.double().cpu().norm(dim=1)[None, :]
    return float(((s.double().cpu() - ref) / scale.clamp_min(1e-30)).abs().max())


def float64_reference(idx, Q):
    codes = [unpack_mse_code(c) for c in idx._chunks]
    I = torch.cat([c.idx for c in codes]).long().cpu()
    nrm = torch.cat([c.norm.reshape(-1) for c in codes]).double().cpu()
    qr = Q.double().cpu() @ idx.quantizer.Pi.double().cpu().T
    return (qr @ idx.quantizer.centroids.double().cpu()[I].T) * nrm


# ---------------------------------------------------------------------------------- layout
@pytest.mark.parametrize("b", [1, 2, 3, 4, 8])
def test_bit_planes_round_trip_and_bit_order(b):
    g = torch.Generator().manual_seed(b)
    idx = torch.randint(0, 2 ** b, (1000, 96), generator=g, dtype=torch.int64).to(torch.uint8)
    P = FS.to_planes(idx, b)
    assert P.shape == (b, 3, 1000) and P.dtype == torch.int32
    assert torch.equal(FS.from_planes(P), idx) and torch.equal(FS.from_planes(P, 10, 20), idx[10:20])
    i, w, t, k = 7, 2, 31, b - 1                                   # bit k of coordinate 32w + t of memory i
    assert ((int(P[k, w, i]) & 0xFFFFFFFF) >> t) & 1 == (int(idx[i, 32 * w + t]) >> k) & 1
    with pytest.raises(ValueError):
        FS.to_planes(idx[:, :40], b)


@pytest.mark.parametrize("b", [1, 2, 3, 4])
def test_codes_from_an_index_are_its_codes_and_bytes_match_the_formula(b):
    idx, _ = index_of(b=b)
    C = FS.from_index(idx)
    lib = torch.cat([unpack_mse_code(c).idx for c in idx._chunks])
    assert torch.equal(FS.from_planes(C.planes), lib) and C.n == idx.ntotal
    assert C.nbytes_per_memory() == b * 64 // 8 + 4
    assert torch.equal(C.Pi, idx.quantizer.Pi.float()) and torch.equal(C.centroids, idx.quantizer.centroids.float())


# ---------------------------------------------------------------------------------- scores
@pytest.mark.parametrize("b", [1, 2, 3, 4])
def test_pytorch_scores_equal_the_library_and_float64(b):
    idx, X = index_of(b=b, seed=b)
    Q = torch.randn(5, 64, generator=torch.Generator().manual_seed(9))
    C = FS.from_index(idx)
    s = FS.scores(C, Q, backend="torch")
    assert torch.allclose(s, idx.scores(Q), atol=1e-5)
    assert rel_err(s, float64_reference(idx, Q), Q, X) <= 2e-5


@requires_kernels
@pytest.mark.parametrize("b", [1, 2, 3, 4])
@pytest.mark.parametrize("m", [1, 3, 16, 37])
def test_triton_kernels_equal_float64(b, m):
    idx, X = index_of(n=333, b=b, seed=10 + b, device=DEV)             # n not a multiple of any block
    C = FS.from_index(idx)
    Q = torch.randn(m, 64, generator=torch.Generator().manual_seed(m)).to(DEV)
    ref = float64_reference(idx, Q)
    for bn, nw in ((64, 2), (128, 4)):
        s = FS.scores(C, Q, backend="triton", block_n=bn, num_warps=nw)     # m < 16: one question per program
        assert s.shape == (m, 333) and rel_err(s, ref, Q, X) <= 2e-5, (b, m, bn)


@requires_kernels
def test_batches_fall_back_to_one_row_per_program_if_the_batch_kernel_cannot_compile(monkeypatch):
    idx, X = index_of(n=200, b=2, seed=3, device=DEV)
    C = FS.from_index(idx)
    Q = torch.randn(17, 64, generator=torch.Generator().manual_seed(4)).to(DEV)
    monkeypatch.setattr(FS, "GEMM_ERROR", "simulated")
    assert rel_err(FS.scores(C, Q, backend="triton"), float64_reference(idx, Q), Q, X) <= 2e-5


@requires_kernels
def test_search_returns_the_top_k_by_score():
    idx, _ = index_of(n=400, b=3, seed=4, device=DEV)
    C = FS.from_index(idx)
    Q = torch.randn(4, 64, generator=torch.Generator().manual_seed(2)).to(DEV)
    vals, ids = FS.search(C, Q, 10, backend="triton")
    ref = float64_reference(idx, Q)
    for r in range(4):
        order = torch.argsort(ref[r], descending=True)
        assert set(ids[r].cpu().tolist()) == set(order[:10].tolist())
        assert torch.all(vals[r][:-1] >= vals[r][1:])


# ---------------------------------------------------------------------------------- re-check and the disk copy
def test_recheck_equals_a5s_recheck_and_the_disk_copy_reads_rows(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((300, 32)).astype(np.float16)
    X[41] = X[40]                                                     # a tie: lower row first
    Q = rng.standard_normal((4, 32)).astype(np.float32)
    cand = np.stack([rng.permutation(300)[:25] for _ in range(4)]).astype(np.int64)
    cand[0, :2], cand[1, 3] = [41, 40], -1
    labels = {L: [np.array([0])] * 4 for L in V.LABELS}
    ctx = V.make_context([f"t{i}" for i in range(300)], ["r"] * 300, ["r"] * 4, labels, 32)
    ctx.Xexact, ctx.Qexact = X, Q
    ref = V.recheck(ctx, np.arange(4), cand)
    assert np.array_equal(FS.recheck(X, Q.astype(np.float64), cand), ref)
    path = str(tmp_path / "copy.f16")
    B1.DiskCopy.write(path, X)
    dc = B1.DiskCopy(path, *X.shape)
    assert np.array_equal(dc[np.array([5, 0, 299, 5])], X[[5, 0, 299, 5]])
    dc.warm()
    dc.drop_cache()
    assert np.array_equal(FS.recheck(dc, Q.astype(np.float64), cand), ref)
    assert B1.copy_matches(dc, X, rng)
    dc.close()


def test_candidates_break_ties_by_the_lower_row():
    vals = torch.tensor([[0.5, 0.9, 0.5, 0.9, 0.1]])
    ids = torch.tensor([[7, 9, 3, 2, 1]])
    assert B1.candidates(vals, ids, 4).tolist() == [[2, 9, 3, 7]]


# ---------------------------------------------------------------------------------- the stage (generated data)
@pytest.fixture(scope="module")
def a5_synthetic(tmp_path_factory):
    from experiments import agentmem_embed as E
    from experiments import stage_a3 as S3

    root = tmp_path_factory.mktemp("res_b1")
    mp = pytest.MonkeyPatch()
    for mod in (S3, S4, S5):
        mp.setattr(mod, "RESULTS", str(root))
        mp.setattr(mod, "FIGS", str(root / "figures"))
    mp.setattr(E, "device_info", lambda: {"device": "cpu", "name": "cpu", "memory_gb": 0.0, "bf16_native": False,
                                          "capability": None})
    mp.setattr(torch.cuda, "is_available", lambda: False)
    assert S3.run(synthetic=True, log=lambda *a: None) == 0
    assert S4.run(synthetic=True, log=lambda *a: None, quick=True) == 0
    assert S5.run(synthetic=True, log=lambda *a: None, quick=True) == 0
    mp.undo()
    return root


@pytest.fixture
def results(a5_synthetic, tmp_path, monkeypatch):
    for d in ("a3_synthetic", "a4_synthetic", "a5_synthetic"):
        shutil.copytree(a5_synthetic / d, tmp_path / d)
    monkeypatch.setattr(B1, "RESULTS", str(tmp_path))
    monkeypatch.setenv("TQ_B1_COPY_DIR", str(tmp_path / "copies"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    return tmp_path


def _units(root):
    out = {}
    for k in B1.MODELS:
        p = root / "b1_synthetic" / k / "manifest.jsonl"
        out[k] = [json.loads(l)["unit"] for l in open(p)] if p.exists() else []
    return out


def test_stage_passes_reproduces_a5_and_a_rerun_repeats_nothing(results, capsys):
    a5_before = {p: p.stat().st_mtime_ns for p in (results / "a5_synthetic").rglob("*") if p.is_file()}
    assert B1.run(synthetic=True, log=lambda *a: None) == 0
    assert "ALL CHECKS PASS" in capsys.readouterr().out
    rep = json.load(open(results / "b1_synthetic" / "report.json"))
    assert rep["all_pass"] and len(rep["units"]) == 8
    assert all(u["reproduction"]["ok"] and u["info"]["roundtrip"] for u in rep["units"].values())
    assert {"B1-S", "G2 as written", "G2 with re-check"} <= set(rep["criteria"])
    u1 = _units(results)
    assert all(len(v) == 4 for v in u1.values())
    assert B1.run(synthetic=True, log=lambda *a: None) == 0
    assert _units(results) == u1
    assert {p: p.stat().st_mtime_ns for p in (results / "a5_synthetic").rglob("*") if p.is_file()} == a5_before


def test_answers_that_differ_from_a5_fail_the_check(results):
    z = results / "a5_synthetic" / S5.PRIMARY / "units" / "tq2b-r0.npz"
    d = dict(np.load(z))
    d["d40__recall5"] = d["d40__recall5"].copy()
    d["d40__recall5"][:] = 0.123
    np.savez_compressed(z, **d)
    assert B1.run(synthetic=True, log=lambda *a: None) == 1
    rep = json.load(open(results / "b1_synthetic" / "report.json"))
    assert not rep["units"][f"{S5.PRIMARY}/2"]["reproduction"]["ok"]
    assert rep["units"][f"{S5.PRIMARY}/3"]["reproduction"]["ok"]


def test_missing_a5_is_refused(results):
    shutil.rmtree(results / "a5_synthetic" / S5.PRIMARY / "units")
    assert B1.run(synthetic=True, log=lambda *a: None) == 1
    assert _units(results) == {k: [] for k in B1.MODELS}


def test_a_real_run_needs_a_gpu_and_the_expected_versions(results, monkeypatch):
    with pytest.raises(SystemExit):
        B1.run(synthetic=False, log=lambda *a: None)


def realistic_size_check(device, n=50_000):
    """d = 1,024 like Qwen3. Unit-length vectors, as the real embeddings: the protocol's absolute limit, against
    float64. Then vectors of any length: the same limit relative to ‖q‖·‖x‖ (2026-12-21: an absolute limit on
    vectors ~1,000× longer failed on plain float32 rounding, 9.3e-5 on scores up to 75 — the PyTorch path differs from
    float64 by as much)."""
    for unit in (True, False):
        idx, X = index_of(n=n, d=1024, b=3, seed=7, device=device, unit=unit)
        C = FS.from_index(idx)
        Q = torch.randn(20, 1024, generator=torch.Generator().manual_seed(1)).to(device)
        if unit:
            Q = Q / Q.norm(dim=1, keepdim=True)
        ref = float64_reference(idx, Q)
        for m in (1, 20):
            s = FS.scores(C, Q[:m], backend="triton")
            if unit:
                assert (s.double().cpu() - ref[:m]).abs().max() <= 2e-5
            assert rel_err(s, ref[:m], Q[:m], X) <= 2e-5


@requires_cuda
def test_kernels_on_this_gpu_at_a_realistic_size():
    realistic_size_check("cuda")
