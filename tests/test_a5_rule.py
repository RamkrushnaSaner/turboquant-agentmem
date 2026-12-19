"""A5 gate: the deployment rule, the re-check sweep, the re-analysis of A4 and the stage (offline; one test needs a GPU)."""
import json
import os
import shutil

import numpy as np
import pytest
import torch

from experiments import agentmem_eval as V
from experiments import agentmem_formats as F
from experiments import agentmem_rule as R
from experiments import stage_a4 as S4
from experiments import stage_a5 as S5

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def unit_vectors(n, d, seed=0, offset=0.0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d)) + offset
    return torch.as_tensor(X / np.linalg.norm(X, axis=1, keepdims=True), dtype=torch.float32)


def small_context(n_att=40, steps=6, m=6, d=24, seed=0):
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


# ---------------------------------------------------------------------------------- primitives
def test_recheck_from_precomputed_scores_equals_a4_recheck():
    ctx, X, Q = small_context(seed=1)
    ctx.Xexact[41] = ctx.Xexact[40]                          # a tie: lower row first
    rng = np.random.default_rng(0)
    qids = np.arange(ctx.m)
    cand = np.stack([rng.permutation(ctx.n)[:30] for _ in qids]).astype(np.int64)
    cand[:, 3], cand[0, 5], cand[0, 7] = -1, 40, 41
    s = V.exact64(ctx, qids, cand)
    for k in (10, 20, 30):
        assert np.array_equal(S5.recheck_scored(cand[:, :k], s[:, :k]), V.recheck(ctx, qids, cand[:, :k]))


def test_distinct_attempts_in_the_top_five():
    ctx, _, _ = small_context(n_att=10, steps=6)
    top = np.array([[0, 1, 2, 3, 4, 50], [0, 6, 12, 18, 24, 1], [0, 1, -1, -1, -1, -1], [-1] * 6])
    assert S5.distinct5(ctx, top).tolist() == [1, 5, 1, 0]


def naive_top(ctx, X, Q, q, rows, k, L=10):
    """Rank rows by the format's score (ties: lower row); k = 0 → first 10; else re-rank the first k by exact float64."""
    s = (X[rows].double() @ Q[q].double()).numpy()
    ranked = [int(rows[i]) for i in sorted(range(len(rows)), key=lambda i: (-float(s[i]), rows[i]))]
    if k == 0:
        top = ranked[:L]
    else:
        ex = ctx.Xexact[ranked[:k]].astype(np.float64) @ ctx.Qexact[q].astype(np.float64)
        top = [ranked[i] for i in sorted(range(min(k, len(ranked))), key=lambda i: (-ex[i], ranked[i]))][:L]
    return top + [-1] * (L - len(top))


def test_sweep_equals_a_naive_reimplementation_and_a4():
    ctx, X, Q = small_context(n_att=40, steps=6, m=6, d=24, seed=3)
    V.exact_reference(ctx, X, Q)
    b = F.build(F.Unit("tq", 2, 0), X)
    depths = (0, 10, 20, 40)
    res = S5.evaluate_sweep(ctx, b, Q, depths)
    cov = ctx.minrank[0] < len(ctx.sizes)
    for k in depths:
        for scope in ("repo", "whole"):
            for q in range(ctx.m):
                rows = np.flatnonzero(ctx.mem_repo == ctx.q_repo[q]) if scope == "repo" else np.arange(ctx.n)
                if len(rows) == 0:
                    assert (res[k][scope][q] == 0).all()
                    continue
                top = np.array([naive_top(ctx, b.recon, Q, q, rows, k)])
                assert np.allclose(res[k][scope][q], V.metrics(ctx, np.array([q]), top, cov[[q]])[0]), (k, scope, q)
                assert res[k]["div_" + scope][q] == S5.distinct5(ctx, top)[0]
                if scope == "whole":
                    assert res[k]["recall5"][q] == pytest.approx(V.recall5(ctx, np.array([q]), top)[0])
    a4 = V.evaluate(ctx, b, Q, torch.device("cpu"))             # A4's own evaluation at budget 1
    for f, k in (("tq2", 0), ("tq2+rc", 20)):
        for scope in ("repo", "whole"):
            assert np.array_equal(res[k][scope], a4[f][scope][0, -1])
        assert np.array_equal(res[k]["recall5"], a4[f]["recall5"])


def test_recall_never_falls_as_the_depth_grows():
    ctx, X, Q = small_context(n_att=60, steps=8, m=6, d=32, seed=6)
    V.exact_reference(ctx, X, Q)
    res = S5.evaluate_sweep(ctx, F.build(F.Unit("tq", 1, 0), X), Q)
    rec = np.stack([res[k]["recall5"] for k in S5.DEPTHS])
    assert (np.diff(rec, axis=0) >= -1e-9).all() and rec[-1].mean() >= rec[0].mean()


# ---------------------------------------------------------------------------------- the rule
N = 617_892


@pytest.mark.parametrize("d,picks", [(1024, ["tq1", "tq1", "tq3", "tq4", "tq4", "fp16"]),
                                     (768, ["tq1", "tq1", "tq3", "tq4", "tq4", "fp16"])])
def test_rule_at_a4s_budgets(d, picks):
    got = [R.choose_format(N, d, B * N * (4 * d + 8)) for B in V.BUDGETS]
    assert [g["format"] for g in got] == picks
    assert not got[0]["keeps_all"] and 0.8 < got[0]["share"] < 0.9 and got[0]["case"] == "fallback"
    assert all(g["keeps_all"] for g in got[1:]) and all(g["ram_used"] <= B * N * (4 * d + 8) for g, B in zip(got, V.BUDGETS))
    assert got[4]["format"] == "tq4" and R.fp16_bytes(N, d) > 0.5 * N * (4 * d + 8)    # fp16 misses ½ by its 8-byte id


def test_rule_cases_and_options():
    d, n = 1024, 100_000
    assert R.choose_format(n, d, R.fp16_bytes(n, d))["format"] == "fp16"
    just = R.tq_bytes(n, d, 2)
    assert R.choose_format(n, d, just)["format"] == "tq2" and R.choose_format(n, d, just - 1)["format"] == "tq1"
    m = R.choose_format(n, d, just, matryoshka=True, matryoshka_depth=40)
    assert m["format"] == "tq4@512" and m["recheck"] == 40 and m["ram_used"] <= just
    assert R.choose_format(n, d, R.tq_bytes(n, d, 3), matryoshka=True)["format"] == "tq3"     # only replaces 2 bits
    assert R.choose_format(n, d, just, disk_copy=False)["recheck"] == 0
    assert R.choose_format(n, d, just, depths={1: 5, 2: 7, 3: 9, 4: 11})["recheck"] == 7
    tiny = R.choose_format(n, d, 1000)
    assert tiny["share"] == 0.0 and tiny["ram_used"] == 0 and not tiny["keeps_all"]
    for b in (1, 2, 3, 4):        # the rule's bytes are A4's measured formulas
        c = S4.cost_formula(F.Unit("tq", b), d)[f"tq{b}"]
        assert (R.tq_fixed(d, b), R.tq_per_memory(d, b)) == (c["fixed"], c["per_memory"])
    assert R.fp16_bytes(n, d) == n * S4.cost_formula(F.Unit("exact"), d)["fp16"]["per_memory"]


# ---------------------------------------------------------------------------------- analysis on constructed data
def test_choose_depths_takes_the_smallest_depth_reaching_the_target_on_every_model():
    def sw(curve):
        return {f: {k: {"recall5": np.full(10, v)} for k, v in zip(S5.DEPTHS, c)} for f, c in curve.items()}
    sweeps = {"a": sw({"tq2": [0.8, 0.95, 0.991, 1, 1, 1], "tq1": [0.7, 0.8, 0.9, 0.95, 0.97, 0.98]}),
              "b": sw({"tq2": [0.8, 0.95, 0.985, 0.995, 1, 1], "tq1": [0.7, 0.8, 0.9, 0.95, 0.97, 0.99]})}
    got = S5.choose_depths(sweeps)
    assert got["tq2"]["depth"] == 40 and got["tq2"]["reached"]
    assert got["tq1"]["depth"] == 160 and not got["tq1"]["reached"]           # model a never reaches 0.99


def test_split_half_regret():
    rng = np.random.default_rng(0)
    m = 600
    mask = np.ones(m, bool)
    rule = (rng.random(m) < 0.4).astype(float)
    same = S5.split_half({"a": rule.copy(), "b": rule.copy()}, rule, mask, n=200)
    assert same["mean"] == same["lo"] == same["hi"] == 0
    better = np.maximum(rule, rng.random(m) < 0.3).astype(float)
    r = S5.split_half({"a": better, "b": rule.copy()}, rule, mask, n=200)
    assert r["mean"] > 0.1 and r["lo"] > 0


def test_bootstrap_gap():
    rng = np.random.default_rng(1)
    g = rng.random(1000) < 0.3
    dh = np.where(g, 0.5, 0.0) + rng.normal(0, 0.1, 1000)
    r = S5.bootstrap_gap(dh, g, np.ones(1000, bool))
    assert r["lo"] < r["diff"] < r["hi"] and r["lo"] > 0.4 and r["n_group"] == int(g.sum())
    assert np.isnan(S5.bootstrap_gap(dh, np.ones(1000, bool), np.ones(1000, bool))["diff"])


def fake_inputs(m=400, seed=0, tq_gain=0.0, diverse=False):
    rng = np.random.default_rng(seed)
    labels = {L: [np.array([q]) for q in range(m)] for L in V.LABELS}
    ctx = V.make_context([f"t{i}" for i in range(m)], ["r"] * m, ["r"] * m, labels, 8)
    nb = len(V.BUDGETS)

    def arr(rates):
        a = np.zeros((nb, m, len(V.METRICS)), np.float32)
        for j, p in enumerate(rates):
            a[j, :, V.M_IDX["hit5"]] = rng.random(m) < p
        return a

    agg = {}
    for f, r in {"fp32": [0.1, 0.2, 0.3, 0.4, 0.45, 0.5], "fp16": [0.2, 0.3, 0.4, 0.45, 0.5, 0.5],
                 "int8": [0.3, 0.4, 0.45, 0.5, 0.5, 0.5], "binary": [0.5] * 6, "tq1": [0.5 + tq_gain] * 6,
                 "tq2": [0.5 + tq_gain] * 6, "tq3": [0.5 + tq_gain] * 6, "tq4": [0.5 + tq_gain] * 6,
                 "tq2+rc": [0.5] * 6, "tq3+rc": [0.5] * 6}.items():
        a = arr(r)
        agg[f] = {"repo": a, "whole": a, "recall5": np.full(m, 0.9, np.float32), "runs": 3}
    agg["fp32"]["repo"][-1] = agg["fp16"]["repo"][-1] = agg["int8"]["repo"][-1]        # one exact ranking at budget 1
    ex_hit = agg["fp32"]["repo"][-1][:, V.M_IDX["hit5"]]
    sweep = {"exact": {0: {"repo": agg["fp32"]["repo"][-1], "whole": agg["fp32"]["repo"][-1],
                           "recall5": np.ones(m), "div_repo": np.full(m, 2.0), "div_whole": np.full(m, 2.0), "runs": 1}}}
    for b in (1, 2, 3, 4):
        sweep[f"tq{b}"] = {}
        for k in S5.DEPTHS:
            rep = agg["fp32"]["repo"][-1].copy()
            div = np.full(m, 2.0)
            if k == 0 and diverse:                   # more distinct attempts exactly where the hit is new
                more = rng.random(m) < 0.4
                rep[:, V.M_IDX["hit5"]] = np.where(more, 1.0, ex_hit)
                div = np.where(more, 4.0, 2.0)
            sweep[f"tq{b}"][k] = {"repo": rep, "whole": rep, "recall5": np.full(m, min(1.0, 0.9 + k / 1000)),
                                  "div_repo": div, "div_whole": div, "runs": 3}
    return ctx, agg, sweep


def test_analysis_readings_follow_the_written_rules():
    ctx, agg, sweep = fake_inputs(tq_gain=0.15, diverse=True)
    an = S5.analyse({"qwen3-0.6b": agg}, {"qwen3-0.6b": sweep}, {"qwen3-0.6b": ctx}, {"qwen3-0.6b": 8})
    assert an["exact_vs_compressed"]["qwen3-0.6b"]["reading"].startswith("compressed search finds")
    assert an["diagnostic"]["qwen3-0.6b"]["reading"] == "supported"
    assert an["depths"]["tq2"]["depth"] == 160 and an["depths"]["tq2"]["reached"]      # 0.98 at 80, 1.0 at 160
    rows = an["rule"]["qwen3-0.6b"]
    assert len(rows) == 6 and all("vs_fp16" in r and "vs_best" in r for r in rows)
    assert set(an["split_half"]["qwen3-0.6b"]) == set(V.BUDGET_NAMES)
    ctx, agg, sweep = fake_inputs(tq_gain=0.0, diverse=False, seed=2)
    an = S5.analyse({"qwen3-0.6b": agg}, {"qwen3-0.6b": sweep}, {"qwen3-0.6b": ctx}, {"qwen3-0.6b": 8})
    assert an["exact_vs_compressed"]["qwen3-0.6b"]["reading"] == "no difference shown"
    assert an["diagnostic"]["qwen3-0.6b"]["reading"] == "not supported"
    json.dumps(S5._jsonable(an))                              # the report can be written


# ---------------------------------------------------------------------------------- the stage (generated data)
@pytest.fixture(scope="module")
def a4_synthetic(tmp_path_factory):
    """A3's and A4's synthetic outputs (A4: its quick subset), made once in a temporary results folder."""
    from experiments import agentmem_embed as E
    from experiments import stage_a3 as S3

    root = tmp_path_factory.mktemp("res5")
    mp = pytest.MonkeyPatch()
    for mod in (S3, S4):
        mp.setattr(mod, "RESULTS", str(root))
        mp.setattr(mod, "FIGS", str(root / "figures"))
    mp.setattr(E, "device_info", lambda: {"device": "cpu", "name": "cpu", "memory_gb": 0.0, "bf16_native": False,
                                          "capability": None})
    mp.setattr(torch.cuda, "is_available", lambda: False)
    assert S3.run(synthetic=True, log=lambda *a: None) == 0
    assert S4.run(synthetic=True, log=lambda *a: None, quick=True) == 0
    mp.undo()
    return root


@pytest.fixture
def results(a4_synthetic, tmp_path, monkeypatch):
    for d in ("a3_synthetic", "a4_synthetic"):
        shutil.copytree(a4_synthetic / d, tmp_path / d)
    monkeypatch.setattr(S5, "RESULTS", str(tmp_path))
    monkeypatch.setattr(S5, "FIGS", str(tmp_path / "figures"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    return tmp_path


def _units(root):
    out = {}
    for k in S5.MODELS:
        p = root / "a5_synthetic" / k / "manifest.jsonl"
        out[k] = [json.loads(l)["unit"] for l in open(p)] if p.exists() else []
    return out


def test_stage_passes_and_a_rerun_repeats_nothing(results, capsys):
    a4_before = {p: p.stat().st_mtime_ns for p in (results / "a4_synthetic").rglob("*") if p.is_file()}
    assert S5.run(synthetic=True, log=lambda *a: None, quick=True) == 0
    assert "ALL CHECKS PASS" in capsys.readouterr().out
    rep = json.load(open(results / "a5_synthetic" / "report.json"))
    assert rep["all_pass"] and set(rep["analysis"]["rule"]) == set(S5.MODELS)
    assert {"depths", "split_half", "exact_vs_compressed", "sweep", "diagnostic", "matryoshka"} <= set(rep["analysis"])
    assert os.path.exists(results / "figures" / "a5_synthetic_rule.png")
    z = np.load(results / "a5_synthetic" / "per_question.npz")
    assert any(k.endswith("/sweep/tq3/d20/recall5") for k in z.files)
    u1 = _units(results)
    assert len(u1[S5.PRIMARY]) == 2 + 3 + 1 and len(u1["gte-modernbert"]) == 2 + 3     # quick: run 0 only
    assert S5.run(synthetic=True, log=lambda *a: None, quick=True) == 0
    assert _units(results) == u1
    assert {p: p.stat().st_mtime_ns for p in (results / "a4_synthetic").rglob("*") if p.is_file()} == a4_before


def test_a_crash_repeats_only_unfinished_units(results, monkeypatch):
    real, n = S5.evaluate_sweep, {"calls": 0}

    def flaky(*a, **k):
        n["calls"] += 1
        if n["calls"] == 4:
            raise RuntimeError("runtime disconnected")
        return real(*a, **k)

    monkeypatch.setattr(S5, "evaluate_sweep", flaky)
    with pytest.raises(RuntimeError):
        S5.run(synthetic=True, log=lambda *a: None, quick=True)
    assert len(_units(results)[S5.PRIMARY]) == 3
    calls = []
    monkeypatch.setattr(S5, "evaluate_sweep", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    assert S5.run(synthetic=True, log=lambda *a: None, quick=True) == 0
    u = _units(results)
    assert len(calls) == len(u[S5.PRIMARY]) + len(u["gte-modernbert"]) - 3
    assert all(len(v) == len(set(v)) for v in u.values())


def test_a_sweep_that_does_not_reproduce_a4_stops_early(results, monkeypatch):
    monkeypatch.setattr(S5, "REPRO_SHARE", 1.01)
    assert S5.run(synthetic=True, log=lambda *a: None, quick=True) == 1
    u = _units(results)
    assert u[S5.PRIMARY] == ["exact-r0", "tq3b-r0"] and u["gte-modernbert"] == []


def test_a_missing_or_altered_a4_is_refused(results):
    z = results / "a4_synthetic" / S5.PRIMARY / "units" / "tq3b-r0.npz"
    d = dict(np.load(z))
    d["tq3__repo"] = d["tq3__repo"].copy()
    d["tq3__repo"][:, -1, :, V.M_IDX["hit5"]] += 0.5            # any change shows in the rebuilt tables
    np.savez_compressed(z, **d)
    assert S5.run(synthetic=True, log=lambda *a: None, quick=True) == 1
    ck = json.load(open(results / "a5_synthetic" / "checks.json"))["checks"]
    assert not next(c for c in ck if c["check"].startswith("A4's tables"))["pass"]
    assert _units(results) == {k: [] for k in S5.MODELS}                       # nothing computed
    os.remove(results / "a4_synthetic" / "report.json")
    assert S5.run(synthetic=True, log=lambda *a: None, quick=True) == 1


def test_a_real_run_requires_a4s_version(results, monkeypatch):
    rep, _, c = S5.load_a4(True)
    assert c["pass"]
    monkeypatch.setattr(S5, "RESULTS", str(results / "nowhere"))
    assert not S5.load_a4(False)[2]["pass"]
    real = dict(rep, synthetic=False, version="0000")
    os.makedirs(results / "nowhere" / "a4", exist_ok=True)
    json.dump(real, open(results / "nowhere" / "a4" / "report.json", "w"))
    assert not S5.load_a4(False)[2]["pass"]
    json.dump(dict(real, version=S5.EXPECTED_A4), open(results / "nowhere" / "a4" / "report.json", "w"))
    assert S5.load_a4(False)[2]["pass"]


@requires_cuda
def test_sweep_on_this_gpu_equals_the_cpu():
    ctx, X, Q = small_context(n_att=40, steps=6, m=6, d=32, seed=7)
    V.exact_reference(ctx, X, Q)
    cpu = S5.evaluate_sweep(ctx, F.build(F.Unit("tq", 3, 0), X), Q)
    gpu = S5.evaluate_sweep(ctx, F.build(F.Unit("tq", 3, 0), X.cuda()), Q.cuda())
    for k in S5.DEPTHS:
        for part in ("repo", "whole"):
            assert np.mean(cpu[k][part] == gpu[k][part]) > 0.99
