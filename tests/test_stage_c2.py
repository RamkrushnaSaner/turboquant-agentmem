"""Stage C2 on generated data (A3 → A4 → A5 → B2 and C1 synthetic): the pipeline passes, a rerun repeats nothing, lost
stores are filled again identically, a store that cannot be reproduced restarts its model; a leak, a forgetting rule that
goes wrong and changed plain answers are each caught; the choice of the depths and the criteria follow protocol P3 §2."""
import json
import shutil

import numpy as np
import pytest
import torch

from experiments import agentmem_embed as E
from experiments import stage_a3 as S3
from experiments import stage_a4 as S4
from experiments import stage_a5 as S5
from experiments import stage_b2 as B2
from experiments import stage_c1 as C1
from experiments import stage_c2 as C2

QUIET = {"log": lambda *a: None}
CPU = {"device": "cpu", "name": "cpu", "memory_gb": 0.0, "bf16_native": False, "capability": None}
INPUTS = ("a3_synthetic", "a4_synthetic", "a5_synthetic", "b2_synthetic", "c1_synthetic")


@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    root = tmp_path_factory.mktemp("res_c2")
    mp = pytest.MonkeyPatch()
    for mod in (S3, S4, S5):
        mp.setattr(mod, "RESULTS", str(root))
        mp.setattr(mod, "FIGS", str(root / "figures"))
    for mod in (B2, C1):
        mp.setattr(mod, "RESULTS", str(root))
    mp.setenv("TQ_B2_STORE_DIR", str(root / "stores"))
    mp.setattr(E, "device_info", lambda: dict(CPU))
    mp.setattr(torch.cuda, "is_available", lambda: False)
    mp.setattr(B2, "crash_tests", lambda: {"ok": True, "summary": "stub", "tail": ""})
    mp.setattr(C1, "policy_tests", lambda: {"ok": True, "summary": "stub", "tail": ""})
    mp.setattr(B2.KL, "kill_loop", lambda *a, **k: {"kills": 0, "kills_ok": 0, "completed_rounds": 0, "ok": True,
                                                    "kills_with_unfinished_files": 0, "kills_that_changed_nothing": 0, "seconds": 0.0,
                                                    "final": {"same_codes_as_unkilled": True}, "records": []})
    assert S3.run(synthetic=True, **QUIET) == 0
    assert S4.run(synthetic=True, quick=True, **QUIET) == 0
    assert S5.run(synthetic=True, quick=True, **QUIET) == 0
    assert B2.run(synthetic=True, **QUIET) == 0
    assert C1.run(synthetic=True, **QUIET) == 0
    mp.undo()
    return root


@pytest.fixture
def results(inputs, tmp_path, monkeypatch):
    for d in INPUTS:
        shutil.copytree(inputs / d, tmp_path / d)
    monkeypatch.setattr(C2, "RESULTS", str(tmp_path))
    monkeypatch.setenv("TQ_C2_STORE_DIR", str(tmp_path / "stores"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(C2, "KILL", {**C2.KILL, "max_delay": 0.4})
    monkeypatch.setattr(B2, "crash_tests", lambda: {"ok": True, "summary": "stub", "tail": ""})
    return tmp_path


@pytest.fixture
def no_kills(monkeypatch):
    monkeypatch.setattr(C2, "kill_check", lambda *a, **k: {"kills": 0, "kills_ok": 0, "kills_after_forgetting": 0, "ok": True,
                                                           "final": {"same_codes_as_unkilled": True}, "records": []})


def _report(root):
    return json.load(open(root / "c2_synthetic" / "report.json"))


def _failed(root):
    return {c["check"].split(" · ")[0] for c in _report(root)["checks"] if not c["pass"]}


def _numbers(rep):
    return {k: {x: v[x] for x in ("answers", "exact", "margins", "distinct_minus_plain", "share_held")}
            for k, v in rep["models"].items()}


def _snapshot(root, dirs):
    return {str(p): (p.stat().st_mtime_ns, p.stat().st_size) for d in dirs for p in (root / d).rglob("*") if p.is_file()}


def test_stage_passes_and_a_rerun_repeats_nothing(results, capsys):
    before = _snapshot(results, INPUTS)
    assert C2.run(synthetic=True, **QUIET) == 0
    out = capsys.readouterr().out
    assert "ALL CHECKS PASS" in out and "GENERATED DATA" in out and all(f"C2-{x} (" in out for x in "ADEFRS")
    assert _snapshot(results, INPUTS) == before                             # earlier stages are only read
    rep = _report(results)
    kill = rep["kill_loop"]
    assert kill["kills"] == 4 and kill["ok"] and rep["criteria"]["C2-F"]["met"] and rep["criteria"]["C2-R"]["met"]
    n = rep["counts"]["memories"]
    for key, r in rep["models"].items():
        assert r["answers"]["full-1/distinct"]["bits"] == 1 and r["answers"]["full-4/distinct"]["bits"] == 4
        assert 0.7 < r["share_held"]["f32"] < 0.88 and 0.3 < r["share_held"]["f64"] < 0.42
        for a in C2.SMALL:
            f = r["forgetting"][a]
            assert f["stats"]["memories"] + f["stats"]["forgotten"] == n and f["one_shot"]["same_ids"]
        assert r["exact"]["1/32/distinct"]["hit5"] <= r["exact"]["all/distinct"]["hit5"]
        assert all(v["recall5"] > 0.9 for v in r["answers"].values())
    z = np.load(results / "c2_synthetic" / "per_question.npz")
    has = z["has_L1"]
    a = rep["models"][C2.PRIMARY]["answers"]["f64/distinct"]["hit5"]
    assert abs(z[f"{C2.PRIMARY}/f64/distinct"][has, 0].mean() - a) < 1e-6
    # again: nothing is repeated and nothing changes, with the stores lost as after a disconnect
    shutil.rmtree(results / "stores")
    saved = _snapshot(results, ["c2_synthetic"])
    assert C2.run(synthetic=True, **QUIET) == 0
    again = _snapshot(results, ["c2_synthetic"])
    assert {p for p in again if again[p] != saved.get(p)} == {str(results / "c2_synthetic" / f) for f in ("report.json",
                                                                                                          "per_question.npz")}
    assert _numbers(_report(results)) == _numbers(rep)
    s = C2.status(synthetic=True)
    assert all(len(v) == s["steps"][k] for k, v in s["models"].items()) and s["report"] == "ALL CHECKS PASS"
    # a lost step and lost stores: filled again, the same numbers
    p = results / "c2_synthetic" / C2.PRIMARY / "steps.json"
    steps = json.load(open(p))
    del steps["fold-1"], steps["f64"], steps["reopen"]
    json.dump(steps, open(p, "w"))
    assert C2.run(synthetic=True, **QUIET) == 0
    assert _numbers(_report(results)) == _numbers(rep)


def test_a_store_that_cannot_be_reproduced_restarts_its_model(results, no_kills):
    """Another GPU can round a few codes differently: the saved steps of that model then belong to no store."""
    assert C2.run(synthetic=True, **QUIET) == 0
    first = _report(results)
    other = [k for k in C2.MODELS if k != C2.PRIMARY][0]
    p = results / "c2_synthetic" / other / "steps.json"
    steps = json.load(open(p))
    steps["build"]["store_fp"] = "0" * 16
    del steps["fold-2"]
    json.dump(steps, open(p, "w"))
    shutil.rmtree(results / "stores")
    lines = []
    assert C2.run(synthetic=True, log=lines.append) == 0
    assert any("start again" in x for x in lines)
    assert json.load(open(p))["build"]["store_fp"] != "0" * 16
    assert _numbers(_report(results)) == _numbers(first)


GPU = torch.cuda.is_available()                                            # before any test hides it


@pytest.mark.skipif(not GPU, reason="needs a CUDA GPU")
def test_every_step_runs_on_a_gpu(results, no_kills, monkeypatch):
    """The real run's own path: B1's kernels, the reference and the timing on the GPU. The inputs were made on the CPU and
    are nearly identical vectors, so only what does not depend on rounding is judged."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert C2.run(synthetic=True, **QUIET) in (0, 1)
    rep = _report(results)
    assert rep["device"] != "cpu" and not _failed(results) & {"3", "4", "8"}
    assert all(f["one_shot"]["same_ids"] for r in rep["models"].values() for f in r["forgetting"].values())
    assert rep["latency"]["1"]["config"] and all(v["recall5"] > 0.5 for r in rep["models"].values() for v in r["answers"].values())


def test_wrong_answers_are_caught(results, no_kills, monkeypatch):
    """The fold's own memories left in the store (2, 3), a store that keeps the wrong memories (5) and a plain search
    that no longer gives B2's answers (1)."""
    from agentmem import store as ST

    real_open = C2.Model.open
    monkeypatch.setattr(C2.Model, "open", lambda self, name, without=None: real_open(self, name))
    real = ST.keep_priority
    monkeypatch.setattr(ST, "keep_priority", lambda ids, seed: real(np.asarray(ids) // 2, seed))
    b2 = results / "b2_synthetic" / C2.PRIMARY / "answers_3.npz"
    z = dict(np.load(b2))
    z["d20__top_repo"] = z["d20__top_repo"][:, ::-1]
    np.savez(b2, **z)
    assert C2.run(synthetic=True, **QUIET) == 1
    assert _failed(results) >= {"1", "3", "5"}


def test_missing_inputs_are_refused(results):
    (results / "b2_synthetic" / C2.PRIMARY / "answers_3.npz").unlink()
    assert C2.run(synthetic=True, **QUIET) == 1
    assert not (results / "c2_synthetic" / "report.json").exists()
    shutil.rmtree(results / "c1_synthetic")
    assert C2.run(synthetic=True, **QUIET) == 1
    with pytest.raises(SystemExit):
        C2.run(synthetic=False, **QUIET)                                   # a real run needs a GPU


def test_the_smallest_depth_that_reaches_the_target_everywhere():
    good = {"repo": 0.999, "whole": 0.999}
    tune = {m: {b: {k: dict(good) for k in C2.depths(b)} for b in C2.WIDTHS} for m in ("x", "y")}
    tune["x"][1][80]["whole"] = tune["y"][1][160]["repo"] = 0.9949
    for k in C2.depths(2):
        tune["y"][2][k]["repo"] = 0.99
    c = C2.choose_depths(tune)
    assert [c[b]["depth"] for b in (1, 2, 3, 4)] == [320, 40 * 32, 20, 10]
    assert [c[b]["reached"] for b in (1, 2, 3, 4)] == [True, False, True, True]


def test_the_real_budgets_do_what_the_protocol_says():
    for d in (768, 1024):
        b = C2.budgets(617_892, d, synthetic=False)
        assert not b["scaled"] and b["full"] == 617_892 * d / 4
        assert 0.76 < 0.9 * C2.AR.capacity(d, b["f32"]) / 617_892 < 0.79
        assert 0.36 < 0.9 * C2.AR.capacity(d, b["f64"]) / 617_892 < 0.38


def test_repeated_tasks_are_counted():
    task = np.array([5, 5, 6, 7])
    assert C2.repeats(np.array([[0, 2, 3], [0, 1, 3], [2, -1, -1], [-1, -1, -1]]), task) == 1
