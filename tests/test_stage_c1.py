"""Stage C1 on generated data (A3 → A4 → A5 synthetic): the pipeline passes, a rerun repeats nothing, a lost step is
redone with the same numbers, A3–A5 stay untouched; peeking, wrong labels, a wrong A4 curve and a wrong budget are each
caught by their check; the choice and the criteria follow protocol P3 §1."""
import json
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from experiments import agentmem_embed as E
from experiments import agentmem_forget as G
from experiments import stage_a3 as S3
from experiments import stage_a4 as S4
from experiments import stage_a5 as S5
from experiments import stage_c1 as C1

QUIET = {"log": lambda *a: None}
CPU = {"device": "cpu", "name": "cpu", "memory_gb": 0.0, "bf16_native": False, "capability": None}


def _shared_fix(make):
    """A3's generated data, with the same bug patch in tasks of two repositories: one group across repositories."""
    def made(d):
        traj, files, expected = make(d)
        tables = {name: pq.read_table(p) for name, p in files.items()}
        patch = {r["instance_id"]: r["patch"] for t in tables.values() for r in t.to_pylist()}
        source, target = (next(i for i in sorted(patch) if i.startswith(r) and i.endswith("0004")) for r in ("alpha", "gamma"))
        for name, t in tables.items():
            rows = [{**r, "patch": patch[source]} if r["instance_id"] == target else r for r in t.to_pylist()]
            pq.write_table(pa.Table.from_pylist(rows, schema=t.schema), files[name])
        return traj, files, expected
    return made


@pytest.fixture(scope="module")
def a5_synthetic(tmp_path_factory):
    root = tmp_path_factory.mktemp("res_c1")
    mp = pytest.MonkeyPatch()
    mp.setattr(S3, "make_synthetic", _shared_fix(S3.make_synthetic))
    for mod in (S3, S4, S5):
        mp.setattr(mod, "RESULTS", str(root))
        mp.setattr(mod, "FIGS", str(root / "figures"))
    mp.setattr(E, "device_info", lambda: dict(CPU))
    mp.setattr(torch.cuda, "is_available", lambda: False)
    assert S3.run(synthetic=True, **QUIET) == 0
    assert S4.run(synthetic=True, quick=True, **QUIET) == 0
    assert S5.run(synthetic=True, quick=True, **QUIET) == 0
    mp.undo()
    return root


@pytest.fixture
def results(a5_synthetic, tmp_path, monkeypatch):
    for d in ("a3_synthetic", "a4_synthetic", "a5_synthetic"):
        shutil.copytree(a5_synthetic / d, tmp_path / d)
    monkeypatch.setattr(C1, "RESULTS", str(tmp_path))
    monkeypatch.setattr(E, "device_info", lambda: dict(CPU))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(C1, "policy_tests", lambda: {"ok": True, "summary": "stub", "tail": ""})
    return tmp_path


def _failed(root):
    rep = json.load(open(root / "c1_synthetic" / "report.json"))
    return {c["check"].split(" · ")[0] for c in rep["checks"] if not c["pass"]}


def _numbers(rep):
    return {k: {x: v[x] for x in ("all", "arms", "forgetting", "questions")} for k, v in rep["models"].items()}


def test_stage_passes_and_a_rerun_repeats_nothing(results, capsys, monkeypatch):
    before = {p: p.stat().st_mtime_ns for d in ("a3", "a4", "a5") for p in (results / f"{d}_synthetic").rglob("*") if p.is_file()}
    assert C1.progress_count(synthetic=True) == 0
    assert C1.run(synthetic=True, **QUIET) == 0
    assert "ALL CHECKS PASS" in capsys.readouterr().out
    d = results / "c1_synthetic"
    rep = json.load(open(d / "report.json"))
    assert rep["all_pass"] and {c["check"].split(" · ")[0] for c in rep["checks"]} == {str(i) for i in range(1, 10)}
    assert rep["n_folds"] == 3 and set(rep["models"]) == set(C1.MODELS)
    assert rep["counts"]["groups_across_repositories"] == 1 and rep["counts"]["their_memories_in_another_repository"] > 0
    for r in rep["models"].values():
        assert set(r["arms"]) == set(G.ARMS) and set(r["forgetting"]) == set(G.FRACTION_NAMES)
        for f in r["forgetting"].values():
            assert set(f["policies"]) == {*C1.CANDIDATES, *C1.RANDOM, "solved-first"}
            assert f["random"]["L1"] == max(f["policies"][a]["hit5"] for a in C1.RANDOM)      # the better of the two
            assert f["policies"][f["better_random"]["L1"]]["minus_random"]["diff"] == 0
    assert (results / "figures" / "c1_synthetic_forgetting.png").stat().st_size > 10_000
    z = np.load(d / "per_question.npz")
    has = z["has_L1"]
    key = C1.MODELS[0]
    pol = rep["criteria"]["P3-F"]["policy"]
    assert z[f"{key}/policy/{pol}"][C1.JUDGE][has, C1.H5].mean() == pytest.approx(
        rep["models"][key]["forgetting"]["1/4"]["policies"][pol]["hit5"])
    assert C1.progress_count(synthetic=True) == 1 + 2 * 7 + 2 * 5 + 1
    # a rerun computes no step; a lost step is redone and gives the same numbers
    called = []
    for name in ("build_corpus", "embed_reports", "compute_features", "tuning", "one_fold", "verify"):
        real = getattr(C1, name)
        monkeypatch.setattr(C1, name, lambda *a, _r=real, _n=name, **k: (called.append(_n), _r(*a, **k))[1])
    assert C1.run(synthetic=True, **QUIET) == 0 and called == []
    p = d / C1.MODELS[1] / "steps.json"
    s = json.load(open(p))
    del s["fold-1"]
    p.write_text(json.dumps(s))
    (d / C1.MODELS[1] / "fold-1.npz").unlink()
    assert C1.run(synthetic=True, **QUIET) == 0 and called == ["one_fold"]
    assert _numbers(json.load(open(d / "report.json"))) == _numbers(rep)
    assert before == {p: p.stat().st_mtime_ns for p in before}


def test_after_a_fix_in_the_code_only_the_embedded_reports_are_kept(results, monkeypatch):
    """What a rerun with corrected code does: every step again, except the bug reports that are already embedded."""
    stop = RuntimeError("the first version of the code stops here")
    real = C1.compute_features

    def crash(*a, **k):
        raise stop

    monkeypatch.setattr(C1, "code_version", lambda: "before-the-fix")
    monkeypatch.setattr(C1, "compute_features", crash)
    with pytest.raises(RuntimeError, match="stops here"):
        C1.run(synthetic=True, **QUIET)
    monkeypatch.setattr(C1, "code_version", lambda: "after-the-fix")
    monkeypatch.setattr(C1, "compute_features", real)
    rebuilt = []
    build = C1.build_corpus
    monkeypatch.setattr(C1, "build_corpus", lambda *a: (rebuilt.append(1), build(*a))[1])
    assert C1.run(synthetic=True, **QUIET) == 0 and rebuilt == [1]
    rep = json.load(open(results / "c1_synthetic" / "report.json"))
    first, second = (rep["models"][k]["embed"]["shards_new"] for k in C1.MODELS)
    assert rep["version"] == "after-the-fix" and first == 0 and second > 0


def test_a_policy_that_peeks_is_caught(results, monkeypatch):
    real = G.policy_values

    def peeking(mem, col, model):
        v = real(mem, col, model)
        gone = ~col["in"]                                            # the memories of the fold's own tasks
        v["use"] = v["use"] + np.bincount(mem.kind[gone], minlength=6)[mem.kind] * 100.0
        return v

    monkeypatch.setattr(G, "policy_values", peeking)
    assert C1.run(synthetic=True, **QUIET) == 1 and _failed(results) == {"6"}


def test_wrong_saved_labels_stop_the_stage(results, capsys):
    from experiments import agentmem_data as D

    p = D.paths(str(results / "a3_synthetic"))["labels"]
    lab = D.load_labels(p)
    i = next(i for i, r in enumerate(lab["L1"]) if len(r))
    lab["L1"][i] = lab["L1"][i][1:]
    D.save_labels(p, lab)
    out = []
    assert C1.run(synthetic=True, log=out.append) == 1
    assert any("[FAIL] 3 · the label code" in x for x in out) and not (results / "c1_synthetic" / "report.json").exists()


def test_another_a4_curve_and_a_wrong_budget_fail_their_checks(results, monkeypatch):
    p = results / "a5_synthetic" / "per_question.npz"
    z = dict(np.load(p))
    k = f"{C1.MODELS[0]}/a4/fp32/hit5_repo"
    z[k] = z[k].copy()
    z[k][3, 0] = 1 - z[k][3, 0]
    np.savez_compressed(p, **z)
    real = G.keep_order

    def one_more(mem, inside, value, scope, name):
        o = real(mem, inside, value, scope, name)
        if name == "report" and scope == "repo":
            o[np.argmax(np.where(inside, o, -1))] = 0                  # two memories share the first place
        return o

    monkeypatch.setattr(G, "keep_order", one_more)
    assert C1.run(synthetic=True, **QUIET) == 1 and _failed(results) == {"5", "7"}


def test_missing_inputs_are_refused(results):
    shutil.rmtree(results / "a5_synthetic")
    assert C1.run(synthetic=True, **QUIET) == 1
    assert not (results / "c1_synthetic" / "corpus").exists()


def _tuning(arm5, useful, pol5):
    m = 1000
    M = len(G.MEASURES)
    arms, pol = np.zeros((len(G.ARMS), m, M)), np.zeros((len(C1.CANDIDATES) + len(C1.SEEDS), 4, m, M))
    for a, v in arm5.items():
        arms[G.ARMS.index(a), : int(v * m), C1.H5] = 1
        arms[G.ARMS.index(a), :, C1.USEFUL] = useful.get(a, 1)
    for a, v in pol5.items():
        pol[C1.CANDIDATES.index(a), C1.JUDGE, : int(v * m), C1.H5] = 1
        pol[C1.CANDIDATES.index(a), 0, :, C1.H5] = 1 - v               # other fractions have no say
    return {"arms": arms, "pol": pol, "has": np.ones((3, m), bool)}


def test_the_choice_averages_both_models_and_breaks_near_ties_by_useful_attempts():
    a = _tuning({"plain": 0.44, "att1": 0.470, "att2": 0.4705, "mmr70": 0.46}, {"att1": 2.0, "att2": 1.5, "mmr70": 5}, {
        "use/att": 0.41, "kind/all": 0.36})
    b = _tuning({"plain": 0.42, "att1": 0.450, "att2": 0.4505, "mmr70": 0.449}, {"att1": 2.0, "att2": 1.5, "mmr70": 5}, {
        "use/att": 0.30, "kind/all": 0.37})
    c = C1.choose({"x": a, "y": b})
    assert c["arm"] == "att1" and set(c["arms_within_tie"]) == {"att1", "att2"}
    assert c["policy"] == "kind/all" and c["policy_hit5"]["use/att"] == pytest.approx(0.355)


def test_above_zero_needs_both_intervals():
    assert C1.above_zero({"lo": 0.01, "lo_repo": 0.001})
    assert not C1.above_zero({"lo": 0.01, "lo_repo": -0.001}) and not C1.above_zero({"lo": 0.0, "lo_repo": 0.1})
