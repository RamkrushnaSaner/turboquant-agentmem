"""B2's CPU kernel (turboquant/cpu_search.c): scores from bit-plane codes = float64, any width, rows, buffer views."""
import numpy as np
import pytest
import torch

from turboquant import cpu_search as CS
from turboquant import fastsearch as FS
from turboquant.index import TurboQuantIndex

pytestmark = pytest.mark.skipif(not CS.available(), reason=f"no C compiler here: {CS.build_error()}")


def codes(n, d, b, seed=0, unit=True):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, d, generator=g)
    if unit:
        X /= X.norm(dim=1, keepdim=True)
    else:
        X *= torch.rand(n, 1, generator=g) * 9 + 0.5
    idx = TurboQuantIndex(d, b, "mse", seed=seed + 1)
    idx.add(X)
    return FS.from_index(idx)


def reference(c, qrot):
    Y = c.centroids.double()[FS.from_planes(c.planes).long()]
    return (torch.from_numpy(qrot).double() @ Y.T * c.norms.double()).numpy()


@pytest.mark.parametrize("b", [1, 2, 3, 4])
@pytest.mark.parametrize("d", [32, 96, 768])
def test_scores_equal_float64(b, d):
    c = codes(1500, d, b, seed=b)
    q = torch.randn(5, d, generator=torch.Generator().manual_seed(9))
    q /= q.norm(dim=1, keepdim=True)
    qrot = FS.rotate(c, q).numpy()
    got = CS.scores(c.planes.numpy(), c.norms.numpy(), c.centroids.numpy(), qrot, b)
    ref = reference(c, qrot)
    assert got.dtype == np.float32 and got.shape == (5, 1500)
    assert np.abs(got - ref).max() <= 2e-5 * max(1.0, np.abs(ref).max())
    rows = np.sort(np.random.default_rng(b).choice(1500, 333, replace=False))
    sub = CS.scores(c.planes.numpy(), c.norms.numpy(), c.centroids.numpy(), qrot, b, rows=rows)
    assert np.array_equal(sub, got[:, rows])
    for t in (1, 3):
        assert np.array_equal(CS.scores(c.planes.numpy(), c.norms.numpy(), c.centroids.numpy(), qrot, b, threads=t), got)


def test_relative_error_on_long_vectors():
    c = codes(800, 256, 3, unit=False)
    qrot = FS.rotate(c, torch.randn(3, 256) * 4).numpy()
    got = CS.scores(c.planes.numpy(), c.norms.numpy(), c.centroids.numpy(), qrot, 3)
    ref = reference(c, qrot)
    scale = np.linalg.norm(qrot, axis=1)[:, None] * c.norms.numpy()[None, :]
    assert (np.abs(got - ref) / scale).max() <= 1e-6


def test_views_of_larger_buffers_and_odd_counts():
    c = codes(1000, 64, 2)
    buf = np.full((2, 2, 4096), -1, np.int32)
    buf[:, :, :1000] = c.planes.numpy()
    q = FS.rotate(c, torch.randn(2, 64)).numpy()
    a = CS.scores(c.planes.numpy(), c.norms.numpy(), c.centroids.numpy(), q, 2)
    assert np.array_equal(CS.scores(buf[:, :, :1000], c.norms.numpy(), c.centroids.numpy(), q, 2), a)
    for n in (1, 255, 257):
        sub = CS.scores(np.ascontiguousarray(c.planes.numpy()[:, :, :n]), c.norms.numpy()[:n], c.centroids.numpy(), q, 2)
        assert np.array_equal(sub, a[:, :n])
    with pytest.raises(ValueError):
        CS.scores(c.planes.numpy(), c.norms.numpy(), c.centroids.numpy(), q, 3)
    with pytest.raises(ValueError):
        CS.scores(c.planes.numpy(), c.norms.numpy(), c.centroids.numpy(), q[:, :32], 2)
    with pytest.raises(IndexError):
        CS.scores(c.planes.numpy(), c.norms.numpy(), c.centroids.numpy(), q, 2, rows=np.array([0, 1000]))


@pytest.mark.parametrize("b", [1, 2, 3, 4])
def test_both_implementations_give_the_same_bits(b):
    i = CS.info()
    if not i.get("avx2"):
        pytest.skip("AVX2 not compiled in here")
    c = codes(3000, 256, b, seed=7)
    q = FS.rotate(c, torch.randn(4, 256, generator=torch.Generator().manual_seed(2))).numpy()
    rows = np.sort(np.random.default_rng(1).choice(3000, 777, replace=False))
    for r in (None, rows):
        a = CS.scores(c.planes.numpy(), c.norms.numpy(), c.centroids.numpy(), q, b, rows=r, impl=0)
        v = CS.scores(c.planes.numpy(), c.norms.numpy(), c.centroids.numpy(), q, b, rows=r, impl=1)
        assert np.array_equal(a, v)
    buf = np.zeros((b, 8, 4000), np.int32)
    buf[:, :, :2999] = c.planes.numpy()[:, :, :2999]                # a view, a tail that is not a multiple of 16
    a = CS.scores(buf[:, :, :2999], c.norms.numpy(), c.centroids.numpy(), q, b, impl=0)
    assert np.array_equal(a, CS.scores(buf[:, :, :2999], c.norms.numpy(), c.centroids.numpy(), q, b, impl=1))


@pytest.mark.parametrize("b", [1, 2, 3, 4])
@pytest.mark.parametrize("d", [32, 96, 768, 1024])
def test_memory_wise_scores_are_bit_identical(b, d):
    n = 1003                                                         # not a multiple of 16 or 64
    c = codes(n, d, b, seed=b + d)
    P, nr, cent = c.planes.numpy(), c.norms.numpy(), c.centroids.numpy()
    M = CS.to_memory_wise(P)
    assert M.shape == (n, b * d // 32) and np.array_equal(CS.to_plane_wise(M, b), P)
    q = FS.rotate(c, torch.randn(3, d, generator=torch.Generator().manual_seed(3))).numpy()
    rng = np.random.default_rng(d)
    picks = [None, np.sort(rng.choice(n, 333, replace=False)), rng.choice(n, 50), np.arange(5), np.zeros(0, np.int64)]
    for impl in ((0, 1) if CS.info().get("avx2") else (0,)):
        for rows in picks:
            ref = CS.scores(P, nr, cent, q, b, rows=rows, impl=impl)
            for t in (1, 3):
                assert np.array_equal(CS.scores(M, nr, cent, q, b, rows=rows, impl=impl, threads=t, layout="memory"), ref)
    with pytest.raises(IndexError):
        CS.scores(M, nr, cent, q, b, rows=np.array([n]), layout="memory")
    with pytest.raises(ValueError):
        CS.scores(M, nr, cent, q, b, layout="diagonal")


@pytest.mark.parametrize("b", [1, 2, 3, 4])
def test_rotation_and_table_equal_float64(b, monkeypatch):
    d = 256
    c = codes(64, d, b)
    PiT, cent = np.ascontiguousarray(c.Pi.numpy().T), c.centroids.numpy()
    q = np.random.default_rng(b).standard_normal((3, d)).astype(np.float32)
    ref = q.astype(np.float64) @ PiT.astype(np.float64)
    qrot = CS.rotate(q, PiT)
    assert qrot.dtype == np.float32 and np.abs(qrot - ref).max() <= 2 ** -23 * np.abs(ref).max()
    g = CS.group_size(b)
    lref = qrot[0].astype(np.float64).reshape(-1, g) @ cent.astype(np.float64)[CS._codes_table(b)].T
    lut = CS.build_lut(qrot[0], cent, b)
    assert lut.shape == (d // g, 1 << (g * b)) and np.abs(lut - lref).max() <= 2 ** -23 * np.abs(lref).max()
    monkeypatch.setattr(CS, "_load", lambda: None)                 # no compiler: the same values without BLAS
    assert np.abs(CS.rotate(q, PiT) - qrot).max() <= 2 ** -23 * np.abs(ref).max()
    assert np.abs(CS.build_lut(qrot[0], cent, b) - lut).max() <= 2 ** -23 * np.abs(lref).max()


def test_recheck_from_files_equals_float64(tmp_path):
    """Every finite float16 value (subnormals and signed zeros too), both conversions (vector and one by one), several
    files, one and two threads."""
    h = np.arange(65536, dtype=np.uint16).view(np.float16)
    h = h[np.isfinite(h)]
    q1 = np.ones((1, 1), np.float32)
    (tmp_path / "all").write_bytes(h.tobytes())
    with open(tmp_path / "all", "rb") as f:
        got = CS.rescore(np.full((1, len(h)), f.fileno()), 2 * np.arange(len(h))[None], q1)
        assert np.array_equal(got[0], h.astype(np.float64))                          # d = 1: the plain conversion
        n = len(h) // 8
        one = np.zeros((8, 8), np.float32)
        np.fill_diagonal(one, 1)
        at = np.broadcast_to(16 * np.arange(n), (8, n))
        got = CS.rescore(np.full((8, n), f.fileno()), at, one)
        assert np.array_equal(got.T.ravel(), h[:8 * n].astype(np.float64))           # d = 8: the vector conversion
    rng = np.random.default_rng(0)
    for d in (32, 100, 768):
        X = rng.standard_normal((50, d)).astype(np.float16)
        X[7] = X[33]
        Q = rng.standard_normal((3, d)).astype(np.float32)
        (tmp_path / "a").write_bytes(X[:20].tobytes()), (tmp_path / "b").write_bytes(X[20:].tobytes())
        with open(tmp_path / "a", "rb") as a, open(tmp_path / "b", "rb") as b:
            c = np.stack([rng.permutation(50) for _ in Q])
            fds, at = np.where(c < 20, a.fileno(), b.fileno()), np.where(c < 20, c, c - 20) * 2 * d
            ref = np.einsum("mcd,md->mc", X[c].astype(np.float64), Q.astype(np.float64))
            one = CS.rescore(fds, at, Q, threads=1)
            assert np.allclose(one, ref, rtol=0, atol=1e-11) and np.array_equal(one, CS.rescore(fds, at, Q, threads=2))
            assert np.array_equal(one[c == 7], one[c == 33])                         # equal vectors tie exactly
            with pytest.raises(OSError):
                CS.rescore(fds, at + 2 * d * 30, Q)                                  # past the end of a file
            with pytest.raises(ValueError):
                CS.rescore(fds[:2], at[:2], Q)


def test_the_recheck_uses_one_thread_unless_asked(monkeypatch):
    """A second one saves a fraction of a millisecond, and costs about ten when other programs keep the cores busy."""
    asked = []

    class Lib:
        @staticmethod
        def tq_rescore(*args):
            asked.append(args[-1])
            return 0

    monkeypatch.setattr(CS, "_load", lambda: Lib)
    at = np.zeros((1, 3), np.int64)
    CS.rescore(at, at, np.zeros((1, 8), np.float32))
    CS.rescore(at, at, np.zeros((1, 8), np.float32), threads=2)
    assert asked == [1, 2]


def test_build_details():
    assert [CS.group_size(b) for b in (1, 2, 3, 4)] == [8, 4, 2, 2]
    i = CS.info()
    assert "-O3" in CS.flags() and CS.build_error() is None and i["impl"] in ("portable", "avx2")
