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


def test_build_details():
    assert [CS.group_size(b) for b in (1, 2, 3, 4)] == [8, 4, 2, 2]
    i = CS.info()
    assert "-O3" in CS.flags() and CS.build_error() is None and i["impl"] in ("portable", "avx2")
