"""A4 gate: formats, budgets, search, metrics, statistics, decisions and the stage (offline; one test needs a GPU)."""
import json
import os

import numpy as np
import pytest
import torch

from experiments import agentmem_eval as V
from experiments import agentmem_formats as F
from experiments import stage_a4 as S4

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def unit_vectors(n, d, seed=0, offset=0.0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d)) + offset
    return torch.as_tensor(X / np.linalg.norm(X, axis=1, keepdims=True), dtype=torch.float32)


# ---------------------------------------------------------------------------------- units and formats
def test_units_order_names_and_counts():
    u = F.units_for(1024, extras=True)
    assert [x.key for x in u[:7]] == ["exact-r0", "sq8b-r0", "sq8b-r1", "sq8b-r2", "tq3b-r0", "tq3b-r1", "tq3b-r2"]
    assert len(u) == 60 and len(F.units_for(768, extras=False)) == 50 and len({x.key for x in u}) == 60
    assert all(x.family == "rabitq" for x in u[38:50]) and all(x.dim == 512 for x in u[50:])
    assert F.Unit("exact").formats == ["fp32", "fp16"] and F.Unit("tq", 3, 1).formats == ["tq3", "tq3+rc"]
    assert F.Unit("tq", 4).formats == ["tq4"] and F.Unit("tq", 2, dim=512).formats == ["tq2@512"]
    assert F.Unit("sq", 8).formats == ["int8"] and F.Unit("pq", 3, 2).formats == ["pq3"]


@pytest.mark.parametrize("b,qt", [(8, "QT_8bit"), (4, "QT_4bit")])
def test_scalar_quantizer_is_faiss(b, qt):
    import faiss

    X = unit_vectors(3000, 48, 1)
    built = F.build(F.Unit("sq", b, 0), X)
    idx = faiss.IndexScalarQuantizer(48, getattr(faiss.ScalarQuantizer, qt), faiss.METRIC_INNER_PRODUCT)
    idx.train(X.numpy()[F.sample_rows(3000, 0)])
    idx.add(X.numpy())
    assert np.abs(idx.reconstruct_n(0, 3000) - built.recon.numpy()).max() < 1e-5
    name = built.unit.formats[0]
    assert built.measured[name]["array_bytes"] == built.measured[name]["formula"] == 3000 * 48 * b // 8
    assert built.costs[name] == {"fixed": 2 * 48 * 4, "per_memory": 48 * b // 8 + 8}


def test_binary_turboquant_and_mean_removal():
    X = unit_vectors(2000, 64, 2, offset=0.4)
    Q = unit_vectors(30, 64, 3, offset=0.4)
    bn = F.build(F.Unit("binary"), X)
    assert set(np.unique(bn.recon.numpy())) == {-1.0, 1.0} and bn.measured["binary"]["array_bytes"] == 2000 * 8
    tq = F.build(F.Unit("tq", 3, 0), X)
    ref = tq.info["index"].scores(Q)
    assert (Q @ tq.recon.T - ref).abs().max() < 1e-5
    assert tq.costs["tq3"] == tq.costs["tq3+rc"] == {"fixed": 64 * 64 * 4 + 8 * 4, "per_memory": 64 * 3 // 8 + 12}
    tc = F.build(F.Unit("tqc", 3, 0), X)
    mu = X[torch.as_tensor(F.sample_rows(2000, 0))].double().mean(0).float()
    idx = F.tq_index(64, 3, 0, "cpu")
    idx.add(X - mu)
    assert torch.allclose(tc.recon, idx.reconstruct_all() + mu, atol=1e-6)
    assert tc.costs["tqc3"]["fixed"] == tq.costs["tq3"]["fixed"] + 64 * 4
    e_plain = ((tq.recon - X) ** 2).sum(1).mean()
    e_cent = ((tc.recon - X) ** 2).sum(1).mean()
    assert e_cent < e_plain                                  # a shared offset (ρ > 0) costs plain TurboQuant accuracy
    other = F.build(F.Unit("tq", 3, 1), X)
    assert not torch.equal(other.recon, tq.recon)            # runs = different rotations


def test_matryoshka_truncation():
    X = unit_vectors(500, 64, 4)
    b = F.build(F.Unit("tq", 4, 0, dim=32), X)
    assert b.recon.shape == (500, 32) and b.costs["tq4@32"]["per_memory"] == 32 * 4 // 8 + 12
    t = F.truncate(X, 32)
    assert torch.allclose(t.norm(dim=1), torch.ones(500)) and torch.allclose(t, X[:, :32] / X[:, :32].norm(dim=1, keepdim=True))


def test_pq_three_bit_layout_and_adc():
    X = unit_vectors(3000, 32, 5)
    b = F.build(F.Unit("pq", 3, 0), X)
    pq = b.info["quantizer"]
    assert (pq.M, pq.dsub, pq.ksub, pq.code_bits()) == (16, 2, 64, 6)
    assert b.measured["pq3"]["array_bytes"] == b.measured["pq3"]["formula"] == 3000 * 3 * 32 // 8
    codes = pq.encode(X)
    Q = unit_vectors(10, 32, 6)
    lut = torch.einsum("qmd,mkd->qmk", Q.view(10, pq.M, pq.dsub), pq.centroids)
    adc = lut.gather(2, codes.long().T[None].expand(10, -1, -1)).sum(1)
    assert (Q @ b.recon.T - adc).abs().max() < 1e-5
    for bits, M in ((1, 4), (2, 8), (4, 16)):
        assert F.pq_quantizer(32, bits, 0, "cpu").M == M     # Stage 7's LUT256 layout unchanged


def test_pq_three_bit_quality_matches_faiss():
    import faiss

    X = unit_vectors(4000, 32, 7)
    b = F.build(F.Unit("pq", 3, 0), X)
    ours = float(((b.recon - X) ** 2).sum(1).mean())
    fx = faiss.IndexPQ(32, 16, 6)
    fx.train(X.numpy())
    fx.add(X.numpy())
    theirs = float(((fx.reconstruct_n(0, 4000) - X.numpy()) ** 2).sum(1).mean())
    assert ours < theirs * 1.05


def test_rabitq_scoring_and_ties():
    X = unit_vectors(1500, 32, 8)
    X[700] = X[300]                                          # identical vectors must tie → lower id first
    Q = unit_vectors(12, 32, 9)
    b = F.build(F.Unit("rabitq", 2, 0), X)
    assert b.measured["rabitq2"]["array_bytes"] == 1500 * b.faiss["code_size"]
    rows = np.sort(np.random.default_rng(0).choice(1500, 300, replace=False))
    blk = F.block_scores(b, Q, rows).numpy()
    D, I = b.faiss["index"].search(Q.numpy(), 1500)
    full = np.full((12, 1500), np.nan, np.float32)
    np.put_along_axis(full, I, D, 1)
    assert np.abs(blk - full[:, rows]).max() == 0
    ids, complete = F.whole_ranked(b, X[300:301], depth=1500)
    s = full[0]
    lst = ids[0].numpy()
    assert complete and lst.tolist().index(300) < lst.tolist().index(700)
    sc = b.faiss["index"].search(X[300:301].numpy(), 1500)[0][0]
    assert np.all(np.diff(sc) <= 0) and s is not None


def test_exact_ranking_ties_and_block_scores():
    X = unit_vectors(400, 16, 10)
    X[5] = X[200] = X[399] = X[17]
    b = F.build(F.Unit("exact"), X)
    ids, complete = F.whole_ranked(b, X[17:18])
    assert complete and ids[0, :4].tolist() == [5, 17, 200, 399]
    rows = np.array([3, 5, 17, 200])
    assert torch.allclose(F.block_scores(b, X[:2], rows), X[:2] @ X[rows].T)


# ---------------------------------------------------------------------------------- budgets and answers
def small_context(n_att=12, steps=5, m=6, d=16, seed=0):
    rng = np.random.default_rng(seed)
    traj = [f"t{a:03d}" for a in range(n_att) for _ in range(steps)]
    n = len(traj)
    mem_repo = ["A" if a % 2 == 0 else "B" for a in range(n_att) for _ in range(steps)]
    q_repo = ["A", "B", "A", "B", "A", "C"][:m]
    labels = {L: [np.sort(rng.choice(np.flatnonzero(np.array(mem_repo) == r), 3, replace=False)) if r != "C"
                  else np.zeros(0, np.int64) for r in q_repo] for L in V.LABELS}
    ctx = V.make_context(traj, mem_repo, q_repo, labels, d)
    X = unit_vectors(n, d, seed + 1)
    Q = unit_vectors(m, d, seed + 2)
    ctx.Xexact, ctx.Qexact = X.numpy().astype(np.float16), Q.numpy()
    return ctx, X.half(), Q


def test_budget_prefix_fits_and_is_nested():
    ctx, _, _ = small_context()
    assert ctx.total_bytes == 60 * (4 * 16 + 8)
    for cost in ({"fixed": 0, "per_memory": 72}, {"fixed": 0, "per_memory": 40}, {"fixed": 500, "per_memory": 14},
                 {"fixed": 10_000, "per_memory": 14}):
        T = V.kept_attempts(ctx, cost)
        used = V.bytes_used(ctx, cost, T)
        caps = np.array(V.BUDGETS) * ctx.total_bytes
        assert (used <= caps[None, :]).all() and (np.diff(T, axis=1) >= 0).all()
        for o in range(V.N_ORDERS):                          # one more attempt would not fit
            for j, cap in enumerate(caps):
                if T[o, j] < 12:
                    assert cost["fixed"] + cost["per_memory"] * ctx.cumsteps[o, T[o, j]] > cap
    T = V.kept_attempts(ctx, {"fixed": 0, "per_memory": 72})
    assert (T[:, -1] == 12).all() and (T[:, 2] == 1).all()   # fp32: everything at 1, 1/8 of it at ⅛
    T = V.kept_attempts(ctx, {"fixed": 10_000, "per_memory": 14})
    assert (T[:, :3] == 0).all()                             # the fixed overhead alone exceeds the small budgets
    assert len({tuple(ctx.order_rank[o]) for o in range(5)}) == 5     # five different orders


def test_first_kept_and_the_prefix_shortcut():
    rng = np.random.default_rng(1)
    n, m = 5000, 7
    rank = torch.as_tensor(rng.integers(0, 100, n), dtype=torch.int32)
    ids = torch.as_tensor(np.stack([rng.permutation(n) for _ in range(m)]))
    for T, k in ((3, 10), (50, 20), (100, 10), (0, 10)):
        top, found = V.first_kept(ids, rank, T, k)
        fast, ffound = V.first_kept_fast(ids, rank, T, k, prefix=64)
        for i in range(m):
            want = [int(r) for r in ids[i] if rank[r] < T][:k]
            assert top[i, :len(want)].tolist() == want and (top[i, len(want):] == -1).all() and found[i] == len(want)
        assert np.array_equal(top, fast) and np.array_equal(found, ffound)


def test_metrics_on_a_known_case():
    ctx, _, _ = small_context()
    q = 0
    rel = ctx.labels["L1"][q]
    other = np.setdiff1d(np.arange(ctx.n), np.concatenate([rel, ctx.labels["L2"][q], ctx.labels["L3"][q]]))
    top = np.array([[other[0], rel[0], other[1], other[2], rel[1], other[3], other[4], other[5], other[6], -1]])
    got = V.metrics(ctx, np.array([q]), top, np.array([True]))[0]
    dcg = 1 / np.log2(3) + 1 / np.log2(6)
    idcg = 1 + 1 / np.log2(3) + 1 / np.log2(4)
    want = {"hit1": 0, "hit5": 1, "hit10": 1, "mrr10": 0.5, "ndcg10": dcg / idcg, "covered": 1}
    for k, v in want.items():
        assert got[V.M_IDX[k]] == pytest.approx(v)
    none = V.metrics(ctx, np.array([5]), np.full((1, 10), -1), np.array([False]))[0]
    assert (none == 0).all()                                 # a question without relevant memories scores 0


def naive_answer(ctx, X, Q, q, rows, T_o, rank_o, k=10):
    s = X[rows].double() @ Q[q].double()
    order = sorted(range(len(rows)), key=lambda i: (-float(s[i]), rows[i]))
    return [int(rows[i]) for i in order if rank_o[rows[i]] < T_o][:k]


def test_evaluate_equals_a_naive_reimplementation():
    ctx, X, Q = small_context(n_att=30, steps=6, m=6, d=24, seed=3)
    V.exact_reference(ctx, X, Q)
    b = F.build(F.Unit("exact"), X)
    res = V.evaluate(ctx, b, Q, torch.device("cpu"))
    Xd = X.double()
    for f in ("fp32", "fp16"):
        T = V.kept_attempts(ctx, b.costs[f])
        for scope in ("repo", "whole"):
            for o in (0, 3):
                for j in (1, 3, 5):
                    for q in range(ctx.m):
                        rows = (np.flatnonzero(ctx.mem_repo == ctx.q_repo[q]) if scope == "repo" else np.arange(ctx.n))
                        if len(rows) == 0:
                            assert (res[f][scope][o, j, q] == 0).all()
                            continue
                        ans = naive_answer(ctx, Xd, Q, q, rows, T[o, j], ctx.order_rank[o])
                        top = np.array([ans + [-1] * (10 - len(ans))])
                        cov = ctx.minrank[o, q] < T[o, j]
                        want = V.metrics(ctx, np.array([q]), top, np.array([cov]))[0]
                        assert np.allclose(res[f][scope][o, j, q], want), (f, scope, o, j, q)
    assert np.allclose(res["fp32"]["recall5"], 1.0)          # exact search at budget 1 finds the exact top 5


def test_recheck_and_recall_with_ties():
    ctx, X, Q = small_context(n_att=30, steps=6, m=6, d=24, seed=4)
    V.exact_reference(ctx, X, Q)
    cand = np.array([[7, 3, 11, -1] + list(range(20, 36))])
    out = V.recheck(ctx, np.array([0]), cand)
    s = V.exact64(ctx, np.array([0]), out)[0]
    assert np.all(np.diff(s[np.isfinite(s)]) <= 0) and out.shape == (1, 10)
    ctx.Xexact[40] = ctx.Xexact[41]                         # a tie at the 5th place counts either way
    ex = np.argsort(-V.exact64(ctx, np.array([1]), np.arange(ctx.n)[None])[0], kind="stable")[:5]
    assert V.recall5(ctx, np.array([1]), ex[None])[0] == 1.0
    assert V.recall5(ctx, np.array([1]), np.array([[-1, -1, -1, -1, -1]]))[0] == 0.0


def test_rabitq_whole_memory_deeper_search_is_exact(monkeypatch):
    ctx, X, Q = small_context(n_att=40, steps=6, m=6, d=24, seed=5)
    V.exact_reference(ctx, X, Q)
    b = F.build(F.Unit("rabitq", 3, 0), X)
    ref = V.evaluate(ctx, b, Q, torch.device("cpu"))
    monkeypatch.setattr(V, "WHOLE_DEPTH", 4)                 # far too shallow: answers must still be complete
    got = V.evaluate(ctx, b, Q, torch.device("cpu"))
    for part in ("repo", "whole", "recall5"):
        assert np.array_equal(ref["rabitq3"][part], got["rabitq3"][part])


def test_tq_recheck_beats_plain_tq_against_exact():
    ctx, X, Q = small_context(n_att=60, steps=8, m=6, d=32, seed=6)
    V.exact_reference(ctx, X, Q)
    res = V.evaluate(ctx, F.build(F.Unit("tq", 2, 0), X), Q, torch.device("cpu"))
    assert res["tq2+rc"]["recall5"].mean() >= res["tq2"]["recall5"].mean()


# ---------------------------------------------------------------------------------- zero calibration (§15 D2)
class _Wrapped:
    def __init__(self, q, fn):
        self.q, self.fn, self.Pi, self.boundaries = q, fn, q.Pi, q.boundaries

    def quant(self, x):
        return self.q.quant(self.fn(x))


def test_zero_calibration_check_separates_rounding_from_data_dependence():
    X = unit_vectors(400, 256, 11).half()
    ok, detail = S4.zero_calibration_check(X, "cpu")
    assert ok and "float64: 0 differing codes" in detail
    g = torch.Generator().manual_seed(1)

    def gpu_like(x):           # another batch size on a GPU: float32 products and sums rounded differently
        if x.shape[0] > 1 and x.dtype == torch.float32:
            return x * (1 + 1e-7 * torch.randn(x.shape, generator=g))
        return x

    ok, detail = S4.zero_calibration_check(X, "cpu", lambda dt: _Wrapped(S4.tq_quantizer(256, dt, "cpu"), gpu_like))
    assert ok, detail
    ok, detail = S4.zero_calibration_check(X, "cpu", lambda dt: _Wrapped(S4.tq_quantizer(256, dt, "cpu"),
                                                                       lambda x: x - 0.3 * x.mean(0, keepdim=True)))
    assert not ok and "float64: 0 differing" not in detail          # really uses the other memories → fails
    big = lambda x: x + (1e-2 * torch.randn(x.shape, generator=g) * x.abs().mean() if x.shape[0] > 1 and
                         x.dtype == torch.float32 else 0)
    assert not S4.zero_calibration_check(X, "cpu", lambda dt: _Wrapped(S4.tq_quantizer(256, dt, "cpu"), big))[0]
    assert S4.norm_rtol(1024) == pytest.approx(2.38e-6, rel=1e-2)


def test_supervisor_does_not_restart_after_a_failed_check(tmp_path):
    from experiments import supervise

    counter = tmp_path / "n"
    script = tmp_path / "s.py"
    script.write_text(f"import sys\nopen({str(counter)!r}, 'a').write('x')\nprint('[FAIL] something\\nSOME CHECKS FAILED')"
                      "\nsys.exit(1)\n")
    count = lambda: len(counter.read_text()) if counter.exists() else 0
    r = supervise.run_supervised([__import__("sys").executable, str(script)], count, wait_s=0, out=lambda s: None)
    assert not r["ok"] and r["checks_failed"] and len(r["attempts"]) == 1      # saved something, still not restarted


# ---------------------------------------------------------------------------------- statistics and decisions
def test_bootstrap():
    rng = np.random.default_rng(0)
    a = rng.random(2000) < 0.6
    b = rng.random(2000) < 0.5
    m = np.ones(2000, bool)
    r = V.bootstrap_diff(a.astype(float), b.astype(float), m)
    assert r["lo"] < r["diff"] < r["hi"] and r["lo"] > 0 and r == V.bootstrap_diff(a.astype(float), b.astype(float), m)
    z = V.bootstrap_diff(a.astype(float), a.astype(float), m)
    assert z["diff"] == z["lo"] == z["hi"] == 0
    assert V.bootstrap_mean(np.ones(10), np.ones(10, bool))["diff"] == 1


def fake_aggs(hits: dict, m=400, seed=0):
    """format → Hit@5 rate per budget (len 6) → per-question arrays."""
    rng = np.random.default_rng(seed)
    out = {}
    for f, rates in hits.items():
        a = np.zeros((6, m, len(V.METRICS)), np.float32)
        for j, p in enumerate(rates):
            a[j, :, V.M_IDX["hit5"]] = rng.random(m) < p
        out[f] = {"repo": a, "whole": a, "recall5": np.full(m, 0.97, np.float32), "runs": 3}
    return out


def fake_ctx(m=400):
    labels = {L: [np.array([q]) for q in range(m)] for L in V.LABELS}
    return V.make_context([f"t{i}" for i in range(m)], ["r"] * m, ["r"] * m, labels, 8)


def test_decisions_follow_the_preregistered_rules():
    base = {"fp32": [0.2] * 5 + [0.60], "fp16": [0.3] * 5 + [0.60], "int8": [0.4] * 5 + [0.6],
            "tq3": [0.6] * 6, "tq3+rc": [0.6] * 6, "tq2": [0.5] * 6, "tqc2": [0.5] * 6, "tqc3": [0.6] * 6,
            "pq3": [0.6] * 6, "rabitq3": [0.62] * 6}
    aggs = {"qwen3-0.6b": fake_aggs(base), "gte-modernbert": fake_aggs(base, seed=1)}
    ctxs = {k: fake_ctx() for k in aggs}
    meas = {"measured": {"tq3": {"array_bytes": 100, "formula": 100}, "fp32": {"array_bytes": 1000, "formula": 1000}}}
    lines = {k: {"tq3": [meas], "fp32": [meas]} for k in aggs}
    crit, extra = S4.decisions(aggs, ctxs, {"gpu": {"tq3_index_batch1": {"median_ms": 4.0}}, "gpu_name": "T4"}, lines)
    c = {x["id"]: x for x in crit}
    assert c["P1-G"]["met"] and c["P1-R"]["met"] and c["G2"]["met"] and c["G3"]["met"]
    assert c["H3"]["met"]                                    # within 0.02 of the best trained quantizer
    worse = dict(base, tq3=[0.3] * 6)
    aggs2 = {"qwen3-0.6b": fake_aggs(worse), "gte-modernbert": fake_aggs(worse, seed=1)}
    c2 = {x["id"]: x for x in S4.decisions(aggs2, ctxs, None, lines)[0]}
    assert not c2["P1-G"]["met"] and not c2["P1-R"]["met"] and not c2["P1-U"]["met"] and not c2["G2"]["met"]
    assert "X1" in extra and extra["X1"]["qwen3-0.6b"]["questions"] == 400


# ---------------------------------------------------------------------------------- the stage (generated data)
@pytest.fixture(scope="module")
def a3_synthetic(tmp_path_factory):
    """A3's synthetic outputs, made once in a temporary results folder."""
    from experiments import agentmem_embed as E
    from experiments import stage_a3 as S3

    root = tmp_path_factory.mktemp("res")
    mp = pytest.MonkeyPatch()
    mp.setattr(S3, "RESULTS", str(root))
    mp.setattr(S3, "FIGS", str(root / "figures"))
    mp.setattr(E, "device_info", lambda: {"device": "cpu", "name": "cpu", "memory_gb": 0.0, "bf16_native": False,
                                          "capability": None})
    assert S3.run(synthetic=True, log=lambda *a: None) == 0
    mp.undo()
    return root


@pytest.fixture
def results(a3_synthetic, tmp_path, monkeypatch):
    import shutil

    shutil.copytree(a3_synthetic / "a3_synthetic", tmp_path / "a3_synthetic")
    monkeypatch.setattr(S4, "RESULTS", str(tmp_path))
    monkeypatch.setattr(S4, "FIGS", str(tmp_path / "figures"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    return tmp_path


def _lines(root):
    return {k: sum(1 for _ in open(root / "a4_synthetic" / k / "manifest.jsonl")) for k in S4.MODELS}


def test_stage_passes_and_a_rerun_repeats_nothing(results, capsys):
    assert S4.run(synthetic=True, log=lambda *a: None, quick=True) == 0
    assert "ALL CHECKS PASS" in capsys.readouterr().out
    rep = json.load(open(results / "a4_synthetic" / "report.json"))
    assert rep["all_pass"] and {c["id"] for c in rep["criteria"]} >= {"P1-G", "P1-R", "P1-U", "G2", "G3", "H3", "§13"}
    assert set(rep["tables"]) == set(S4.MODELS) and "X2" in rep["extras"] and "X1" in rep["extras"]
    assert os.path.exists(results / "figures" / "a4_synthetic_overview.png")
    n1, p1 = _lines(results), S4.progress_count(True)
    assert S4.run(synthetic=True, log=lambda *a: None, quick=True) == 0
    assert _lines(results) == n1 and S4.progress_count(True) == p1


def test_a_crash_repeats_only_unfinished_units(results, monkeypatch):
    real, n = V.evaluate, {"calls": 0}

    def flaky(*a, **k):
        n["calls"] += 1
        if n["calls"] == 9:
            raise RuntimeError("runtime disconnected")
        return real(*a, **k)

    monkeypatch.setattr(V, "evaluate", flaky)
    with pytest.raises(RuntimeError):
        S4.run(synthetic=True, log=lambda *a: None, quick=True)
    saved = S4.progress_count(True)
    calls = []
    monkeypatch.setattr(V, "evaluate", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    assert S4.run(synthetic=True, log=lambda *a: None, quick=True) == 0
    total = sum(len({json.loads(l)["unit"] for l in open(results / "a4_synthetic" / k / "manifest.jsonl")})
                for k in S4.MODELS)
    assert len(calls) == total - 8 and S4.progress_count(True) > saved     # 8 units were saved before the crash
    for k in S4.MODELS:                                     # every unit written exactly once
        units = [json.loads(l)["unit"] for l in open(results / "a4_synthetic" / k / "manifest.jsonl")]
        assert len(units) == len(set(units))


def test_a_failing_check_stops_before_any_compressed_score(results, monkeypatch):
    monkeypatch.setattr(S4, "prerun_checks", lambda inp, device, log=print: [{"check": "x", "pass": False, "detail": "forced"}])
    assert S4.run(synthetic=True, log=lambda *a: None, quick=True) == 1
    assert not any((results / "a4_synthetic" / k).exists() for k in S4.MODELS)


def test_a_broken_int8_baseline_stops_the_run(results, monkeypatch):
    monkeypatch.setattr(S4, "INT8_RECALL_MIN", 1.01)
    assert S4.run(synthetic=True, log=lambda *a: None, quick=True) == 1
    units = [json.loads(l)["unit"] for l in open(results / "a4_synthetic" / S4.PRIMARY / "manifest.jsonl")]
    assert units == ["exact-r0", "sq8b-r0", "sq8b-r1", "sq8b-r2"]       # nothing after the sanity check
    assert not (results / "a4_synthetic" / "gte-modernbert").exists()


def test_altered_a3_embeddings_are_refused(results):
    d = results / "a3_synthetic" / "emb" / "qwen3-0.6b" / "memory" / "shards"
    p = sorted(d.iterdir())[0]
    a = np.load(p)
    a[0, 0] += 1
    np.save(p, a)
    with pytest.raises(ValueError, match="differs"):
        S4.run(synthetic=True, log=lambda *a: None, quick=True)


@requires_cuda
def test_evaluation_on_this_gpu_equals_the_cpu():
    ctx, X, Q = small_context(n_att=40, steps=6, m=6, d=32, seed=7)
    V.exact_reference(ctx, X, Q)
    cpu = V.evaluate(ctx, F.build(F.Unit("tq", 3, 0), X), Q, torch.device("cpu"))
    gpu = V.evaluate(ctx, F.build(F.Unit("tq", 3, 0), X.cuda()), Q.cuda(), torch.device("cuda"))
    for f in ("tq3", "tq3+rc"):
        for part in ("repo", "whole"):
            assert np.mean(cpu[f][part] == gpu[f][part]) > 0.99
