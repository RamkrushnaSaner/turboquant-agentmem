"""AgentMem memory store (protocols P2 §2 and P3 §2): answers, the rule, re-encoding, deleting, one memory per task,
forgetting, reopening, checksums, locking, and a failure injected at every file operation of every change."""
import os
import sys

import torch

if not torch.cuda.is_available() and "triton" not in sys.modules:
    os.environ.setdefault("TRITON_INTERPRET", "1")            # must precede Triton's first import

import json
import shutil

import numpy as np
import pytest

from agentmem import rule as AR
from agentmem.store import BudgetError, ChecksumError, FileOps, InjectedFailure, MemoryStore, StoreError
from turboquant import cpu_search as CS
from turboquant import fastsearch as FS
from turboquant.index import TurboQuantIndex

D = 128
SEED = 11


@pytest.fixture(autouse=True, params=["plane", "memory"])
def layout(request, monkeypatch):
    """Every test runs with the codes held plane-wise and memory-wise in RAM (B2b, protocol P2 §3, check 6)."""
    monkeypatch.setattr("agentmem.store.DEFAULT_CPU_LAYOUT", request.param)
    return request.param


def data(n=3000, d=D, seed=0, n_repos=6):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    repos = [f"owner/repo{int(r)}" for r in rng.integers(0, n_repos, n)]
    Q = (X[rng.choice(n, 24, replace=False)] + 0.3 * rng.standard_normal((24, d))).astype(np.float32)
    return X, repos, Q


def budget_for(n, d, b):
    """The smallest budget at which the rule picks b bits (0 = fp16) for n memories."""
    return AR.fp16_bytes(n, d) if b == 0 else AR.tq_bytes(n, d, b)


def build(path, X, repos, budget, batches, device="cpu", seed=SEED, meta=True, tasks=None, when_full="refuse"):
    s = MemoryStore.create(path, X.shape[1], budget, seed=seed, device=device, when_full=when_full)
    for lo, hi in batches:
        s.add(X[lo:hi], repos[lo:hi], meta=[{"i": int(i)} for i in range(lo, hi)] if meta else None,
              tasks=None if tasks is None else tasks[lo:hi])
    return s


def some_tasks(n, n_tasks=40, seed=3):
    """A task label per memory; every 50th memory has none."""
    t = np.random.default_rng(seed).integers(0, n_tasks, n)
    return [None if i % 50 == 7 else f"bug-{int(t[i])}" for i in range(n)]


def even(n, k):
    e = np.linspace(0, n, k + 1).astype(int)
    return list(zip(e[:-1], e[1:]))


def reference(X, repos, Q, b, k, depth, repo=None, dead=()):
    """Independent answers: one-shot TurboQuantIndex codes on the float16 vectors, float64 scores decoded from them,
    top `depth` (ties to the lower row), float64 re-check against the float16 vectors. Also returns, per question,
    the score gap at the depth boundary (where float32 rounding could change the candidates)."""
    X16 = X.astype(np.float16)
    idx = TurboQuantIndex(X.shape[1], b, "mse", seed=SEED)
    idx.add(torch.from_numpy(X16.astype(np.float32)))
    c = FS.from_index(idx)
    Y = c.centroids.double()[FS.from_planes(c.planes).long()]
    s = (torch.from_numpy(Q).double() @ c.Pi.double().T) @ Y.T * c.norms.double()
    s = s.numpy()
    ok = np.ones(len(X), bool)
    if repo is not None:
        ok &= np.array([r == repo for r in repos])
    ok[list(dead)] = False
    s[:, ~ok] = -np.inf
    rows = np.arange(len(X))
    o = np.lexsort((np.broadcast_to(rows, s.shape), -s), axis=1)
    pool = int(ok.sum())
    depth = min(depth, pool)
    cand = o[:, :depth]
    srt = np.take_along_axis(s, o, axis=1)
    gap = srt[:, depth - 1] - (srt[:, depth] if depth < pool else -np.inf)
    ex = np.einsum("mcd,md->mc", X16[cand].astype(np.float64), Q.astype(np.float64))
    oo = np.lexsort((cand, -ex), axis=1)
    return np.take_along_axis(cand, oo, axis=1)[:, :k], gap


# ---------------------------------------------------------------------------------- the rule
def test_rule_is_phase_1s_rule():
    from experiments import agentmem_rule as ER

    for d in (128, 768, 1024):
        for n in (0, 1, 1000, 50_000, 617_892):
            for ram in np.geomspace(1e4, 3e9, 40):
                a, e = AR.choose(n, d, ram), ER.choose_format(n, d, ram)
                if e["keeps_all"]:
                    assert (a["mode"], a["bits"], a["recheck"]) == ("fp16" if e["case"] == "fp16" else "tq", e["bits"],
                                                                    e["recheck"])
                else:
                    assert a["mode"] is None
    assert AR.RECHECK_DEPTH == ER.RECHECK_DEPTH


# ---------------------------------------------------------------------------------- answers
@pytest.mark.parametrize("b", [1, 2, 3, 4])
def test_answers_equal_an_independent_reference(tmp_path, b):
    X, repos, Q = data()
    n = len(X)
    s = build(str(tmp_path / "s"), X, repos, budget_for(n, D, b), even(n, 5))
    assert (s.mode, s.bits, s.recheck_depth) == ("tq", b, AR.RECHECK_DEPTH[b])
    for repo in (None, "owner/repo2"):
        for depth in (0, s.recheck_depth):
            got = s.search(Q, k=10, repo=repo, recheck=depth)
            if depth:
                ref, gap = reference(X, repos, Q, b, 10, depth, repo)
                sure = gap > 1e-5
                assert sure.mean() >= 0.9
                assert np.array_equal(got.ids[sure], ref[sure])
                exact = np.einsum("mkd,md->mk", X.astype(np.float16)[got.ids].astype(np.float64), Q.astype(np.float64))
                assert np.allclose(got.scores, exact, rtol=0, atol=1e-12)
            if repo is not None:
                assert all(repos[i] == repo for i in got.ids.ravel() if i >= 0)
    s.close()


def test_fp16_mode_is_exact_search(tmp_path):
    X, repos, Q = data(800)
    s = build(str(tmp_path / "s"), X, repos, 1e9, even(800, 3))
    assert s.mode == "fp16" and s.bits == 0
    got = s.search(Q, k=7)
    ex = Q.astype(np.float64) @ X.astype(np.float16).astype(np.float64).T
    ref = np.argsort(-ex, axis=1, kind="stable")[:, :7]
    assert np.array_equal(got.ids, ref)
    s.close()


def test_batches_equal_one_shot_codes(tmp_path):
    X, repos, _ = data()
    b = 3
    s = build(str(tmp_path / "s"), X, repos, budget_for(len(X), D, b), even(len(X), 7))
    idx = TurboQuantIndex(D, b, "mse", seed=SEED)
    idx.add(torch.from_numpy(X.astype(np.float16).astype(np.float32)))
    one = FS.from_index(idx)
    a, o = FS.from_planes(torch.from_numpy(np.ascontiguousarray(s._planes.view()))), FS.from_planes(one.planes)
    assert (a != o).float().mean() <= 1e-4                     # CPU float32 rounding can differ with the batch size
    assert np.allclose(s._norms.view(), one.norms.numpy(), rtol=1e-6, atol=0)
    s.close()


def test_layouts_hold_the_same_codes_and_answer_alike(tmp_path):
    X, repos, Q = data()
    p = str(tmp_path / "s")
    build(p, X, repos, budget_for(len(X), D, 3), even(len(X), 4)).close()
    a = MemoryStore.open(p, device="cpu", readonly=True, layout="plane")
    b = MemoryStore.open(p, device="cpu", readonly=True, layout="memory")
    assert a._planes.raw().shape == (3, D // 32, len(X)) and b._planes.raw().shape == (len(X), 3 * D // 32)
    assert a._planes.raw().nbytes == b._planes.raw().nbytes
    assert np.array_equal(a._planes.view(), b._planes.view()) and np.array_equal(a._planes.view(7, 99), b._planes.view(7, 99))
    for repo in (None, "owner/repo3"):
        for depth in (0, None):
            x, y = a.search(Q, k=10, repo=repo, recheck=depth), b.search(Q, k=10, repo=repo, recheck=depth)
            assert np.array_equal(x.ids, y.ids) and np.array_equal(x.scores, y.scores)
    a.close(), b.close()
    with pytest.raises(ValueError):
        MemoryStore.open(p, device="cpu", readonly=True, layout="diagonal")


class _NoBLAS(np.ndarray):
    """An array that refuses NumPy's matrix products."""

    def __array_ufunc__(self, ufunc, method, *inputs, **kw):
        if ufunc is np.matmul:
            raise AssertionError("a BLAS product before the CPU kernel (its helper threads hold cores: B2b)")
        return getattr(ufunc, method)(*[np.asarray(x) for x in inputs], **kw)

    def __array_function__(self, func, types, args, kwargs):
        if func in (np.dot, np.inner, np.tensordot, np.vdot):
            raise AssertionError("a BLAS product before the CPU kernel")
        return func(*[np.asarray(x) if isinstance(x, _NoBLAS) else x for x in args], **kwargs)


def test_the_cpu_search_never_calls_blas(tmp_path):
    """B2 lost about 8 ms per question to OpenBLAS's helper thread after q @ Πᵀ (docs/RESULTS.md, B2)."""
    X, repos, Q = data(1000)
    s = build(str(tmp_path / "s"), X, repos, budget_for(1000, D, 3), [(0, 1000)])
    before = s.search(Q, k=5)
    PiT, cent = s._cpu_quant(3)
    with pytest.raises(AssertionError):
        Q @ PiT.view(_NoBLAS)
    s._cpu_q[3] = (PiT.view(_NoBLAS), cent.view(_NoBLAS))
    assert np.array_equal(s.search(Q, k=5).ids, before.ids)
    s.close()


def test_small_pools_and_unknown_repos(tmp_path):
    X, repos, Q = data(300)
    repos = ["solo"] + repos[1:]
    s = build(str(tmp_path / "s"), X, repos, budget_for(300, D, 2), [(0, 300)])
    r = s.search(Q, k=5, repo="solo")
    assert (r.ids[:, 0] == 0).all() and (r.ids[:, 1:] == -1).all() and np.isinf(r.scores[:, 1:]).all()
    r = s.search(Q, k=5, repo="nobody")
    assert (r.ids == -1).all()
    e = MemoryStore.create(str(tmp_path / "e"), D, 1e6, device="cpu")
    assert (e.search(Q, k=3).ids == -1).all()
    s.close(), e.close()


def test_cpu_kernel_and_pytorch_fallback_agree(tmp_path, monkeypatch):
    if not CS.available():
        pytest.skip(f"no C compiler here: {CS.build_error()}")
    X, repos, Q = data()
    s = build(str(tmp_path / "s"), X, repos, budget_for(len(X), D, 3), even(len(X), 3))
    a = [s.search(Q, k=10, repo=r) for r in (None, "owner/repo1")]
    monkeypatch.setattr(CS, "available", lambda: False)
    b = [s.search(Q, k=10, repo=r) for r in (None, "owner/repo1")]
    for x, y in zip(a, b):
        assert np.array_equal(x.ids, y.ids) and np.allclose(x.scores, y.scores, rtol=0, atol=1e-14)
    s.close()


KERNELS_OK = FS.triton_available() and (torch.cuda.is_available() or os.environ.get("TRITON_INTERPRET") == "1")


@pytest.mark.skipif(not KERNELS_OK, reason="needs Triton (GPU, or its interpreter set at start-up)")
def test_fastsearch_engine_agrees_with_the_cpu_kernel(tmp_path):
    """B1's kernels on the store's codes (a GPU, or Triton's interpreter here): device copies that grow with adds,
    the repository filter and deletions."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    X, repos, Q = data(2000)
    s = build(str(tmp_path / "s"), X, repos, budget_for(2000, D, 3), [(0, 900)], device=dev)
    if dev == "cpu":
        s.gpu_config = {"backend": "triton"}
    runs = []
    for step in range(3):
        for repo in (None, "owner/repo5"):
            f = s.search(Q, k=10, repo=repo, device=dev, engine="fastsearch")
            c = s.search(Q, k=10, repo=repo, device="cpu", engine="torch")
            runs.append(float((f.ids == c.ids).all(1).mean()))
            assert np.allclose(f.scores[f.ids == c.ids], c.scores[f.ids == c.ids])
        if step == 0:
            s.add(X[900:1500], repos[900:1500])                   # appended to the device copy
        elif step == 1:
            s.delete(s.search(Q[:4], k=2).ids.ravel())
            s.add(X[1500:], repos[1500:])
    assert min(runs) >= 0.95
    assert not np.isin(s.search(Q, k=10, device=dev, engine="fastsearch").ids, s.ids(True)[s._dead]).any()
    s.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_gpu_and_cpu_answers_agree(tmp_path):
    X, repos, Q = data(20_000)
    s = build(str(tmp_path / "s"), X, repos, budget_for(len(X), D, 3), even(len(X), 4), device="cuda",
              tasks=some_tasks(len(X), 8))
    for repo in (None, "owner/repo3"):
        for how in ({"k": 10}, {"k": 5, "distinct": True}, {"k": 8, "distinct": True, "recheck": 8}):   # the last goes deeper
            g, c = s.search(Q, repo=repo, device="cuda", **how), s.search(Q, repo=repo, device="cpu", **how)
            assert (g.ids == c.ids).all(1).mean() >= 0.95 and (g.ids >= 0).all()
    s.delete(s.ids()[:50])
    g, c = s.search(Q, k=10, device="cuda"), s.search(Q, k=10, device="cpu")
    assert not np.isin(g.ids, np.arange(50)).any() and (g.ids == c.ids).all(1).mean() >= 0.95
    s.forget(keep=0.5)
    s.set_budget(budget_for(s.n // 2, D, 1), when_full="forget")
    g, c = (s.search(Q, k=5, distinct=True, device=dev) for dev in ("cuda", "cpu"))
    assert s.bits == 1 and np.isin(g.ids, s.ids()).all() and (g.ids == c.ids).all(1).mean() >= 0.95
    s.close()


# ---------------------------------------------------------------------------------- the rule in the store
def test_widths_follow_the_rule_as_the_store_grows(tmp_path):
    X, repos, Q = data(6000)
    budget = 6000 * D * 4 / 8
    s = MemoryStore.create(str(tmp_path / "s"), D, budget, seed=SEED, device="cpu")
    seen = []
    for lo, hi in even(6000, 12):
        s.add(X[lo:hi], repos[lo:hi])
        t = AR.choose(hi, D, budget)
        assert (s.mode, s.bits, s.recheck_depth) == (t["mode"], t["bits"], t["recheck"])
        seen.append((s.mode, s.bits))
    assert len(set(seen)) >= 3                                   # fp16 → wider → narrower codes along the way
    # a store re-encoded on the way = a fresh store built with the same batches at the final width
    f = build(str(tmp_path / "f"), X, repos, budget_for(6000, D, s.bits), even(6000, 12), meta=False)
    assert f.bits == s.bits and np.array_equal(f._planes.view(), s._planes.view())
    assert np.array_equal(f._norms.view(), s._norms.view())
    assert np.array_equal(f.search(Q, k=10).ids, s.search(Q, k=10).ids)
    s.close(), f.close()


def test_set_budget_reencodes_like_a_fresh_store(tmp_path):
    X, repos, Q = data()
    batches = even(len(X), 4)
    s = build(str(tmp_path / "s"), X, repos, budget_for(len(X), D, 4), batches)
    for b in (1, 3, 0, 2):
        s.set_budget(budget_for(len(X), D, b))
        f = build(str(tmp_path / f"f{b}"), X, repos, budget_for(len(X), D, b), batches, meta=False)
        assert (s.mode, s.bits) == (f.mode, f.bits)
        if b:
            assert np.array_equal(s._planes.view(), f._planes.view()) and np.array_equal(s._norms.view(), f._norms.view())
        for repo in (None, "owner/repo4"):
            assert np.array_equal(s.search(Q, k=10, repo=repo).ids, f.search(Q, k=10, repo=repo).ids)
        f.close()
        r = MemoryStore.open(str(tmp_path / "s"), device="cpu", verify="full", readonly=True)
        assert np.array_equal(r.search(Q, k=10).ids, s.search(Q, k=10).ids)
        r.close()
    s.close()


def test_budget_error_changes_nothing(tmp_path):
    X, repos, _ = data(1000)
    s = build(str(tmp_path / "s"), X, repos, budget_for(1000, D, 1), [(0, 1000)])
    before = open(tmp_path / "s" / "MANIFEST", "rb").read()
    with pytest.raises(BudgetError):
        s.add(X[:10], repos[:10])
    with pytest.raises(BudgetError):
        s.set_budget(1000)
    assert open(tmp_path / "s" / "MANIFEST", "rb").read() == before and s.n == 1000
    s.close()


# ---------------------------------------------------------------------------------- deleting
def test_delete_and_compact(tmp_path):
    X, repos, Q = data()
    s = build(str(tmp_path / "s"), X, repos, budget_for(len(X), D, 2), even(len(X), 6))
    gone = np.random.default_rng(1).choice(len(X), 300, replace=False)
    gone = np.union1d(gone, s.search(Q, k=3).ids.ravel())           # some answers certainly change
    assert s.delete(gone) == len(gone) and s.delete(gone) == 0
    assert s.n_live == len(X) - len(gone)
    before = {}
    for repo in (None, "owner/repo0"):
        r = s.search(Q, k=10, repo=repo)
        assert not np.isin(r.ids, gone).any()
        ref, gap = reference(X, repos, Q, 2, 10, s.recheck_depth, repo, dead=gone)
        sure = gap > 1e-5
        assert sure.mean() >= 0.9 and np.array_equal(r.ids[sure], ref[sure])
        before[repo] = r
    assert s.get(gone[:3]) == [None] * 3
    with pytest.raises(KeyError):
        s.get_vectors(gone[:1])
    assert s.compact() == len(gone) and s.n == len(X) - len(gone) and s.compact() == 0
    for repo in (None, "owner/repo0"):
        r = s.search(Q, k=10, repo=repo)
        assert np.array_equal(r.ids, before[repo].ids) and np.array_equal(r.scores, before[repo].scores)
    keep = np.setdiff1d(np.arange(len(X)), gone)
    assert np.array_equal(s.ids(), keep)
    assert [m["i"] for m in s.get(keep[:5])] == keep[:5].tolist()
    assert np.array_equal(s.get_vectors(keep[:4]), X[keep[:4]].astype(np.float16))
    s.close()
    r = MemoryStore.open(str(tmp_path / "s"), device="cpu", verify="full")
    assert np.array_equal(r.search(Q, k=10).ids, before[None].ids)
    assert not os.listdir(tmp_path / "s" / "tomb")
    r.close()


def test_deleted_ids_stay_deleted_across_reopen_and_adds(tmp_path):
    X, repos, Q = data(2000)
    s = build(str(tmp_path / "s"), X, repos, budget_for(4000, D, 3), [(0, 1000)])
    s.delete(np.arange(0, 1000, 3))
    s.close()
    s = MemoryStore.open(str(tmp_path / "s"), device="cpu")
    s.add(X[1000:], repos[1000:])
    assert not np.isin(s.search(Q, k=20).ids, np.arange(0, 1000, 3)).any()
    with pytest.raises(ValueError):
        s.add(X[:1], repos[:1], ids=[3])                            # a deleted id is not new
    s.close()


# ---------------------------------------------------------------------------------- one memory per task
def one_per_task(X, Q, tasks, k, ok):
    """Exact search in plain Python: down each question's complete ranking, the first memory of every task."""
    ex = Q.astype(np.float64) @ X.astype(np.float16).astype(np.float64).T
    out = np.full((len(Q), k), -1)
    for q in range(len(Q)):
        got, seen = [], set()
        for i in np.lexsort((np.arange(len(X)), -ex[q])):
            if not ok[i] or (tasks[i] is not None and tasks[i] in seen):
                continue
            seen.add(tasks[i])
            got.append(i)
        out[q, :min(k, len(got))] = got[:k]
    return out


@pytest.mark.parametrize("b", [0, 1, 3])
def test_distinct_shows_one_memory_per_task(tmp_path, b):
    X, repos, Q = data()
    tasks = some_tasks(len(X))
    s = build(str(tmp_path / "s"), X, repos, budget_for(len(X), D, b), even(len(X), 5), tasks=tasks)
    s.delete(np.arange(0, len(X), 9))
    live = np.arange(len(X)) % 9 != 0
    for repo in (None, "owner/repo2"):
        ok = live & np.array([repo is None or r == repo for r in repos])
        ref = one_per_task(X, Q, tasks, 5, ok)
        r = s.search(Q, k=5, repo=repo, distinct=True)
        full = s.search(Q, k=5, repo=repo, distinct=True, recheck=len(X))
        assert np.array_equal(full.ids, ref)                           # every memory re-checked: exact
        assert (r.ids == ref).mean() >= (1.0 if b == 0 else 0.9)
        for row in r.ids:
            named = [tasks[i] for i in row if tasks[i] is not None]
            assert len(named) == len(set(named)) and (row >= 0).all()
        assert (np.diff(r.scores, axis=1) <= 0).all()
        exact = np.einsum("mkd,md->mk", X.astype(np.float16)[r.ids].astype(np.float64), Q.astype(np.float64))
        assert np.allclose(r.scores, exact, rtol=0, atol=1e-12)
    with pytest.raises(ValueError):
        s.search(Q, distinct=True, recheck=0)
    s.close()


def test_distinct_goes_deeper_until_enough_tasks_are_found(tmp_path):
    """A task whose memories fill the whole first re-check hides the others: D doubles until k tasks are there."""
    X, _, _ = data(3000)
    q = X[0]
    X[:2990] = q + 0.05 * X[:2990]                                      # 2,990 near copies, all of one task
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    tasks = ["big"] * 2990 + [f"small-{i // 2}" for i in range(10)]
    for b in (0, 1):
        s = build(str(tmp_path / f"s{b}"), X, ["r"] * 3000, budget_for(3000, D, b), [(0, 3000)], tasks=tasks)
        r = s.search(q[None], k=5, distinct=True)
        assert np.array_equal(r.ids, one_per_task(X, q[None], tasks, 5, np.ones(3000, bool)))
        r = s.search(q[None], k=8, distinct=True)                       # only six tasks exist
        assert (r.ids[0, :6] >= 0).all() and (r.ids[0, 6:] == -1).all() and np.isinf(r.scores[0, 6:]).all()
        s.close()


def test_tasks_survive_every_change_and_old_segments_have_none(tmp_path):
    X, repos, Q = data()
    tasks, p = some_tasks(len(X)), str(tmp_path / "s")
    s = build(p, X, repos, budget_for(len(X), D, 3), [(0, 1000)])       # as before C2: no task file
    assert "task" not in s.man["segments"][0]["files"]
    s.add(X[1000:2000], repos[1000:2000], tasks=tasks[1000:2000])
    s.add(X[2000:], repos[2000:], tasks=[None] * 1000)
    want = {i: tasks[i] if 1000 <= i < 2000 else None for i in range(len(X))}

    def check():
        h = dict(zip(s.ids(True).tolist(), s._read_tasks(np.arange(s.n)).tolist()))
        groups = {}
        for i, v in h.items():
            assert (v == 0) == (want[i] is None)
            if v:
                groups.setdefault(v, set()).add(want[i])
        assert all(len(g) == 1 for g in groups.values()) and len(groups) == len({want[i] for i in h} - {None})

    check()
    s.set_budget(budget_for(len(X), D, 1))
    check()
    s.delete(np.arange(0, len(X), 4))
    s.compact()
    check()
    s.forget(keep=0.5)
    check()
    a = s.search(Q, k=5, distinct=True)
    s.close()
    s = MemoryStore.open(p, device="cpu", verify="full")
    check()
    b = s.search(Q, k=5, distinct=True)
    assert np.array_equal(a.ids, b.ids) and np.array_equal(a.scores, b.scores)
    s.close()


def test_a_store_written_before_phase_3_still_opens(tmp_path):
    from agentmem.store import _manifest_checksum

    X, repos, Q = data()
    p = str(tmp_path / "s")
    s = build(p, X, repos, budget_for(len(X), D, 1), even(len(X), 2))
    a = s.search(Q, k=5).ids
    s.close()
    man = json.load(open(os.path.join(p, "MANIFEST")))
    del man["when_full"], man["forgotten"]
    man["checksum"] = _manifest_checksum(man)
    json.dump(man, open(os.path.join(p, "MANIFEST"), "w"))
    s = MemoryStore.open(p, device="cpu", verify="full")
    assert s.when_full == "refuse" and s.stats()["forgotten"] == 0
    assert np.array_equal(s.search(Q, k=5).ids, a)                       # and without tasks, distinct changes nothing:
    assert np.array_equal(s.search(Q, k=5, distinct=True, recheck=80).ids, s.search(Q, k=5, recheck=80).ids)
    with pytest.raises(BudgetError):
        s.add(X[:9], repos[:9])
    s.set_budget(s.ram_budget, when_full="forget")
    s.add(X[:9], repos[:9])
    assert s.n == int(AR.FORGET_TO * AR.capacity(D, s.ram_budget)) and s.when_full == "forget"
    s.close()


# ---------------------------------------------------------------------------------- forgetting
def priority(i, seed):
    """`keep_priority` again, in plain Python integers."""
    import hashlib

    mask = (1 << 64) - 1
    z = (int.from_bytes(hashlib.blake2b(b"forget %d" % seed, digest_size=8).digest(), "little")
         + i * 0x9E3779B97F4A7C15) & mask
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    return z ^ (z >> 31)


def highest(ids, n, seed=SEED):
    return sorted(sorted(ids, key=lambda i: priority(i, seed))[len(ids) - n:])


def test_priorities_are_uniform_and_differ_between_seeds():
    from agentmem.store import keep_priority

    ids = np.arange(20_000)
    p = keep_priority(ids, SEED)
    assert p[:50].tolist() == [priority(i, SEED) for i in range(50)] and len(np.unique(p)) == len(p)
    u = p / 2.0**64
    assert np.abs(np.histogram(u, 20, (0, 1))[0] - 1000).max() < 150
    assert abs(np.corrcoef(u[:-1], u[1:])[0, 1]) < 0.03 and abs(np.corrcoef(ids, u)[0, 1]) < 0.03
    assert abs(np.corrcoef(u, keep_priority(ids, SEED + 1) / 2.0**64)[0, 1]) < 0.03


def test_forget_keeps_a_random_sample_and_answers_from_it(tmp_path):
    X, repos, Q = data()
    p = str(tmp_path / "s")
    s = build(p, X, repos, budget_for(len(X), D, 1), even(len(X), 4))
    s.delete(np.arange(0, 600, 2))
    live = s.ids().tolist()
    n = len(live)
    assert s.forget(1.0) == 0 and s.forget(n + 5) == 0 and s.n == len(X)
    assert s.forget(keep=0.5) == n - n // 2
    keep = highest(live, n // 2)
    assert s.ids(True).tolist() == keep and s.stats()["forgotten"] == n - n // 2   # the deleted ones left as well
    t = AR.choose(n // 2, D, s.ram_budget)
    assert (s.mode, s.bits) == (t["mode"], t["bits"]) and s.bits > 1               # room for wider codes
    dead = np.setdiff1d(np.arange(len(X)), keep)
    for repo in (None, "owner/repo1"):
        r = s.search(Q, k=5, repo=repo)
        ref, gap = reference(X, repos, Q, s.bits, 5, s.recheck_depth, repo, dead=dead)
        assert np.array_equal(r.ids[gap > 1e-5], ref[gap > 1e-5])
    assert [m["i"] for m in s.get(keep[:5])] == keep[:5] and s.get([int(dead[1])]) == [None]
    assert s.forget(keep=100) == n // 2 - 100 and s.ids().tolist() == highest(keep, 100)
    s.close()
    s = MemoryStore.open(p, device="cpu", verify="full")
    assert s.n == 100
    assert s.forget(keep=0) == 100 and s.n == 0 and (s.search(Q, k=5).ids == -1).all()
    s.add(X[:50], repos[:50])
    assert s.ids().tolist() == list(range(len(X), len(X) + 50)) and s.search(X[:1], k=1).ids[0, 0] == len(X)
    for bad in (0.0, 1.5, -1, True, "half", None):
        with pytest.raises(ValueError):
            s.forget(bad)
    s.close()


def test_a_full_store_forgets_within_its_budget_whatever_the_batches(tmp_path):
    X, repos, Q = data(6000)
    tasks = some_tasks(6000)
    budget = budget_for(2500, D, 1)
    room, cap = int(AR.FORGET_TO * AR.capacity(D, budget)), AR.capacity(D, budget)
    assert cap == 2500 and room == 2250
    stores = []
    for name, batches in (("a", even(6000, 20)), ("b", even(6000, 7)), ("c", [(0, 6000)])):
        s = MemoryStore.create(str(tmp_path / name), D, budget, seed=SEED, device="cpu", when_full="forget")
        have = []
        for lo, hi in batches:
            got = s.add(X[lo:hi], repos[lo:hi], tasks=tasks[lo:hi], meta=[{"i": i} for i in range(lo, hi)])
            assert got.tolist() == list(range(lo, hi))
            have += got.tolist()
            if len(have) > cap:
                have = highest(have, room)
                assert have == highest(range(hi), room)                 # = the sample of everything ever added
            assert s.ids(True).tolist() == have
            t = AR.choose(len(have), D, budget)
            assert (s.mode, s.bits) == (t["mode"], t["bits"]) and s.stats()["ram_bytes_rule"] <= budget
            assert s.stats()["forgotten"] == hi - len(have)
        assert s.bits == 1
        s.forget(keep=2000)
        assert s.ids().tolist() == highest(range(6000), 2000)
        assert [m["i"] for m in s.get(s.ids()[-3:])] == s.ids()[-3:].tolist()
        stores.append(s)
    for s in stores[1:]:
        assert np.array_equal(s._planes.view(), stores[0]._planes.view())
        assert np.array_equal(s._norms.view(), stores[0]._norms.view())
        assert np.array_equal(s.search(Q, k=5, distinct=True).ids, stores[0].search(Q, k=5, distinct=True).ids)
    for s in stores:
        s.close()


def test_forgetting_when_the_budget_is_cut_or_deleted_memories_fill_it(tmp_path):
    X, repos, _ = data()
    s = build(str(tmp_path / "s"), X, repos, budget_for(3000, D, 1), even(2900, 3), when_full="forget")
    s.delete(np.arange(1500))
    s.add(X[2900:], repos[2900:])                                       # fits beside the deleted ones
    assert s.n == 3000 and s.stats()["forgotten"] == 0
    s.add(X[:100], repos[:100])                                         # fits once they are gone: nothing forgotten
    assert s.n == s.n_live == 1600 and s.stats()["forgotten"] == 0 and s.man["tombstones"] is None
    ids = s.ids().tolist()
    s.set_budget(budget_for(1000, D, 1))
    assert s.ids().tolist() == highest(ids, 900) and s.stats()["forgotten"] == 700
    before = s.man["generation"]
    with pytest.raises(BudgetError):
        s.set_budget(AR.tq_fixed(D, 1))                                 # not even one memory
    with pytest.raises(BudgetError):
        s.set_budget(budget_for(100, D, 1), when_full="refuse")
    assert s.man["generation"] == before and s.n == 900 and s.when_full == "forget"
    s.close()
    with pytest.raises(ValueError):
        MemoryStore.create(str(tmp_path / "t"), D, 1e6, when_full="maybe")


# ---------------------------------------------------------------------------------- reopening, checksums, locking
def test_reopen_gives_identical_answers_and_detects_corruption(tmp_path):
    X, repos, Q = data()
    p = str(tmp_path / "s")
    s = build(p, X, repos, budget_for(len(X), D, 3), even(len(X), 3), tasks=some_tasks(len(X)))
    a = s.search(Q, k=10)
    s.close()
    for verify in ("none", "quick", "full"):
        r = MemoryStore.open(p, device="cpu", verify=verify, readonly=True)
        b = r.search(Q, k=10)
        assert np.array_equal(a.ids, b.ids) and np.array_equal(a.scores, b.scores)
        r.close()
    man = json.load(open(os.path.join(p, "MANIFEST")))
    seg = man["segments"][1]
    for key, verify in (("planes", "quick"), ("norms", "quick"), ("task", "quick"), ("copy", "full")):
        f = os.path.join(p, "segments", seg["name"], seg["files"][key])
        raw = bytearray(open(f, "rb").read())
        raw[len(raw) // 2] ^= 0x10
        open(f, "wb").write(bytes(raw))
        with pytest.raises(ChecksumError):
            MemoryStore.open(p, device="cpu", verify=verify)
        raw[len(raw) // 2] ^= 0x10
        open(f, "wb").write(bytes(raw))
    MemoryStore.open(p, device="cpu", verify="full").close()
    raw = open(os.path.join(p, "MANIFEST"), "rb").read()
    open(os.path.join(p, "MANIFEST"), "wb").write(raw.replace(b'"next_id": 3000', b'"next_id": 3001'))
    with pytest.raises(ChecksumError):
        MemoryStore.open(p, device="cpu")
    open(os.path.join(p, "MANIFEST"), "wb").write(raw)
    os.remove(os.path.join(p, "segments", seg["name"], seg["files"]["ids"]))
    with pytest.raises(ChecksumError):
        MemoryStore.open(p, device="cpu", verify="none")


def test_one_writer_at_a_time(tmp_path):
    X, repos, Q = data(500)
    p = str(tmp_path / "s")
    s = build(p, X, repos, 1e9, [(0, 500)])
    with pytest.raises(StoreError):
        MemoryStore.open(p, device="cpu")
    r = MemoryStore.open(p, device="cpu", readonly=True)
    assert np.array_equal(r.search(Q, k=3).ids, s.search(Q, k=3).ids)
    with pytest.raises(StoreError):
        r.add(X[:1], repos[:1])
    s.close()
    MemoryStore.open(p, device="cpu").close()
    r.close()
    with pytest.raises(StoreError):
        MemoryStore.create(p, D, 1e9)
    with pytest.raises(StoreError):
        r.search(Q, k=3)                                         # closed


def test_input_checks(tmp_path):
    X, repos, _ = data(100)
    s = MemoryStore.create(str(tmp_path / "s"), D, 1e9, device="cpu")
    with pytest.raises(ValueError):
        s.add(X[:, :64], repos)
    with pytest.raises(ValueError):
        s.add(np.full((2, D), np.inf), repos[:2])
    with pytest.raises(ValueError):
        s.add(X[:2], repos[:1])
    s.add(X[:2], repos[:2], ids=[10, 20])
    with pytest.raises(ValueError):
        s.add(X[:2], repos[:2], ids=[30, 30])
    assert s.add(X[2:3], repos[2:3]).tolist() == [21]
    with pytest.raises(ValueError):
        MemoryStore.create(str(tmp_path / "t"), 100, 1e9)
    s.close()


# ---------------------------------------------------------------------------------- check 8: crashes everywhere
def state(path, Q):
    """What a reopened store holds and answers (None: it does not open)."""
    s = MemoryStore.open(path, device="cpu", verify="full")
    try:
        out = {"ids": s.ids().tolist(), "all": s.ids(include_deleted=True).tolist(), "mode": s.mode, "bits": s.bits,
               "budget": s.ram_budget, "planes": None if s._planes is None else s._planes.view().tobytes(),
               "norms": s._norms.view().tobytes(), "answers": s.search(Q, k=8).ids.tolist(),
               "repo": s.search(Q, k=8, repo="owner/repo1").ids.tolist(), "meta": s.get(s.ids()[:20]),
               "distinct": s.search(Q, k=5, distinct=True).ids.tolist(), "tasks": s._read_tasks(np.arange(s.n)).tolist(),
               "forgotten": s.stats()["forgotten"], "when_full": s.when_full}
    finally:
        s.close()
    listed = set()
    man = json.load(open(os.path.join(path, "MANIFEST")))
    for seg in man["segments"]:
        listed |= {os.path.join("segments", seg["name"], f) for f in seg["files"].values()}
    if man["tombstones"]:
        listed.add(os.path.join("tomb", man["tombstones"]["file"]))
    on_disk = {os.path.relpath(os.path.join(r, f), path) for r, _, fs in os.walk(path) for f in fs} - {"MANIFEST", "LOCK"}
    assert on_disk == listed, on_disk ^ listed                       # nothing unlisted is left behind
    return out


CHANGES = {
    "add": lambda s, X, R: s.add(X[2400:2600], R[2400:2600], meta=[{"i": i} for i in range(2400, 2600)]),
    "add with re-encoding": lambda s, X, R: s.add(X[2400:3000], R[2400:3000]),
    "add of the first memories": None,
    "delete": lambda s, X, R: s.delete(np.arange(0, 2400, 7)),
    "compact": lambda s, X, R: s.compact(),
    "re-encoding (new budget)": lambda s, X, R: s.set_budget(budget_for(2400, D, 1)),
    "forget": lambda s, X, R: s.forget(keep=0.6),
    "add that forgets": lambda s, X, R: s.add(X[2400:3000], R[2400:3000], tasks=some_tasks(600),
                                              meta=[{"i": i} for i in range(2400, 3000)]),
    "budget cut that forgets": lambda s, X, R: s.set_budget(budget_for(1500, D, 1), when_full="forget"),
}
FULL = {"add that forgets"}                                               # start from a store with no room left


@pytest.mark.parametrize("change", list(CHANGES))
def test_a_crash_at_every_file_operation_leaves_before_or_after(tmp_path, change):
    X, repos, Q = data()
    base = str(tmp_path / "base")
    budget = budget_for(2600, D, 3) if change != "add with re-encoding" else budget_for(2400, D, 3)
    if change == "add of the first memories":
        MemoryStore.create(base, D, budget, seed=SEED, device="cpu").close()
        fn = lambda s, X, R: s.add(X[:400], R[:400])           # noqa: E731
    else:
        s = build(base, X, repos, budget_for(2500, D, 1) if change in FULL else budget, [(0, 1200), (1200, 2400)],
                  tasks=some_tasks(2400), when_full="forget" if change in FULL else "refuse")
        if change == "compact":
            s.delete(np.arange(0, 2400, 5))
        s.close()
        fn = CHANGES[change]
    before = state(base, Q)
    work = str(tmp_path / "after")
    shutil.copytree(base, work)
    ops = FileOps()
    s = MemoryStore.open(work, device="cpu", ops=ops)
    start = ops.count
    fn(s, X, repos)
    total = ops.count - start
    s.close()
    after = state(work, Q)
    assert after != before
    seen = {"before": 0, "after": 0}
    for i in range(1, total + 1):
        shutil.rmtree(work)
        shutil.copytree(base, work)
        ops = FileOps()
        s = MemoryStore.open(work, device="cpu", ops=ops)
        ops.fail_at = ops.count + i
        with pytest.raises(InjectedFailure):
            fn(s, X, repos)
        if s._broken:
            with pytest.raises(StoreError):
                s.delete([0])
        s.close()
        got = state(work, Q)
        assert got in (before, after), f"operation {i} ({ops.log[-1]}) left a third state"
        seen["before" if got == before else "after"] += 1
    assert seen["before"] >= 1 and seen["after"] >= 1               # the commit point lies inside the change
    assert total >= 7                                                 # write, fsync, folder fsync; manifest: 4
