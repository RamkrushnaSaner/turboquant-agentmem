"""Stage B2 on generated data (A3 → A4 → A5 synthetic): the pipeline passes, a rerun repeats nothing, A5's files stay
untouched, a lost store is rebuilt identically, answers that differ from A5 fail their check, missing A5 is refused."""
import functools
import json
import os
import shutil

import numpy as np
import pytest
import torch

from experiments import stage_a4 as S4
from experiments import stage_a5 as S5
from experiments import stage_b2 as B2


# the crash tests are the same at every call (tests/test_agentmem_store.py runs them as well): really run once
crash_tests_once = functools.lru_cache(maxsize=None)(B2.crash_tests)


@pytest.fixture(scope="module")
def a5_synthetic(tmp_path_factory):
    from experiments import agentmem_embed as E
    from experiments import stage_a3 as S3

    root = tmp_path_factory.mktemp("res_b2")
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
    monkeypatch.setattr(B2, "RESULTS", str(tmp_path))
    monkeypatch.setenv("TQ_B2_STORE_DIR", str(tmp_path / "stores"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(B2, "KILL", {**B2.KILL, "max_delay": 0.4})
    monkeypatch.setattr(B2, "crash_tests", crash_tests_once)
    return tmp_path


def _steps(root):
    return {k: sorted(json.load(open(p))) if (p := root / "b2_synthetic" / k / "steps.json").exists() else []
            for k in B2.MODELS}


def test_stage_passes_a_rerun_repeats_nothing_and_a5_is_untouched(results, capsys):
    a5_before = {p: p.stat().st_mtime_ns for p in (results / "a5_synthetic").rglob("*") if p.is_file()}
    assert B2.run(synthetic=True, log=lambda *a: None) == 0
    assert "ALL CHECKS PASS" in capsys.readouterr().out
    rep = json.load(open(results / "b2_synthetic" / "report.json"))
    # B2-S (≤ 10 ms) is judged in the real run only: here it would time a toy store on a machine that may be busy
    assert rep["all_pass"] and rep["criteria"]["B2-A"]["met"] and rep["criteria"]["B2-R"]["met"]
    assert rep["criteria"]["B2-S"]["cpu_repo_median_ms"] > 0
    nos = {int(c["check"].split(" · ")[0]) for c in rep["checks"]}
    assert set(range(1, 9)) <= nos                                   # every check of protocol §2 is in the report
    assert rep["kill_loop"]["kills"] == 4 and rep["kill_loop"]["ok"]
    s1, kl = _steps(results), os.path.getmtime(results / "b2_synthetic" / "kill_loop.json")
    assert s1[B2.PRIMARY] == sorted(B2.STEPS[B2.PRIMARY])
    # the stores vanish (a new runtime): a rerun repeats no step and needs no store
    shutil.rmtree(results / "stores")
    assert B2.run(synthetic=True, log=lambda *a: None) == 0
    assert _steps(results) == s1 and os.path.getmtime(results / "b2_synthetic" / "kill_loop.json") == kl
    assert {p: p.stat().st_mtime_ns for p in (results / "a5_synthetic").rglob("*") if p.is_file()} == a5_before


def test_a_lost_store_is_rebuilt_identically_for_the_remaining_steps(results):
    p = results / "b2_synthetic" / B2.PRIMARY / "steps.json"
    assert B2.run(synthetic=True, log=lambda *a: None) == 0
    steps = json.load(open(p))
    for name in ("reopen", "reencode", "delete"):                   # as if the runtime died after "latency"
        steps.pop(name)
    json.dump(steps, open(p, "w"))
    shutil.rmtree(results / "stores" / B2.PRIMARY)
    logs = []
    assert B2.run(synthetic=True, log=logs.append) == 0
    assert any("rebuilt store identical" in str(x) for x in logs)
    assert set(json.load(open(p))) >= set(B2.STEPS[B2.PRIMARY])


def test_answers_that_differ_from_a5_fail_the_check(results):
    z = results / "a5_synthetic" / S5.PRIMARY / "units" / "tq3b-r0.npz"
    d = dict(np.load(z))
    d["d20__repo"] = d["d20__repo"].copy()
    d["d20__repo"][:, 1] = 1 - d["d20__repo"][:, 1]
    np.savez_compressed(z, **d)
    assert B2.run(synthetic=True, log=lambda *a: None) == 1
    rep = json.load(open(results / "b2_synthetic" / "report.json"))
    bad = [c for c in rep["checks"] if not c["pass"]]
    assert bad and all(c["check"].startswith(f"3 · {S5.PRIMARY}: the same answers as A5 at 3") for c in bad)
    assert not rep["criteria"]["B2-A"]["met"] and rep["criteria"]["B2-R"]["met"]


def test_missing_a5_is_refused(results):
    shutil.rmtree(results / "a5_synthetic" / S5.PRIMARY / "units")
    assert B2.run(synthetic=True, log=lambda *a: None) == 1
    assert _steps(results) == {k: [] for k in B2.MODELS}


def test_a_real_run_needs_a_gpu(results):
    with pytest.raises(SystemExit):
        B2.run(synthetic=False, log=lambda *a: None)
