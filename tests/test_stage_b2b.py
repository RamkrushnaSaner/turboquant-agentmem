"""Stage B2b on generated data (A3 → A4 → A5 → B2 synthetic): the pipeline passes, a rerun repeats nothing, B2's files
stay untouched, a wrong B2 answer fails its check, missing B2 is refused; the arms, the layout rule and the removal of
thread variables behave as protocol P2 §3 says."""
import json
import os
import shutil

import numpy as np
import pytest
import torch

from experiments import stage_a4 as S4
from experiments import stage_a5 as S5
from experiments import stage_b2 as B2
from experiments import stage_b2b as BB
from turboquant import cpu_search as CS

pytestmark = pytest.mark.skipif(not CS.available(), reason="needs a C compiler")
QUIET = {"log": lambda *a: None}


@pytest.fixture(scope="module")
def b2_synthetic(tmp_path_factory):
    from experiments import agentmem_embed as E
    from experiments import stage_a3 as S3

    root = tmp_path_factory.mktemp("res_b2b")
    mp = pytest.MonkeyPatch()
    for mod in (S3, S4, S5):
        mp.setattr(mod, "RESULTS", str(root))
        mp.setattr(mod, "FIGS", str(root / "figures"))
    mp.setattr(B2, "RESULTS", str(root))
    mp.setattr(E, "device_info", lambda: {"device": "cpu", "name": "cpu", "memory_gb": 0.0, "bf16_native": False,
                                          "capability": None})
    mp.setattr(torch.cuda, "is_available", lambda: False)
    mp.setenv("TQ_B2_STORE_DIR", str(root / "stores"))
    mp.setattr(B2, "crash_tests", lambda: {"ok": True, "summary": "stub", "tail": ""})
    mp.setattr(B2.KL, "kill_loop", lambda *a, **k: {"kills": 0, "kills_ok": 0, "completed_rounds": 0, "ok": True,
                                                    "kills_with_unfinished_files": 0, "final": {}, "records": [], "seconds": 0})
    assert S3.run(synthetic=True, **QUIET) == 0
    assert S4.run(synthetic=True, quick=True, **QUIET) == 0
    assert S5.run(synthetic=True, quick=True, **QUIET) == 0
    assert B2.run(synthetic=True, **QUIET) == 0
    mp.undo()
    return root


@pytest.fixture
def results(b2_synthetic, tmp_path, monkeypatch):
    for d in ("a3_synthetic", "a4_synthetic", "a5_synthetic", "b2_synthetic"):
        shutil.copytree(b2_synthetic / d, tmp_path / d)
    monkeypatch.setattr(BB, "RESULTS", str(tmp_path))
    monkeypatch.setenv("TQ_B2B_STORE_DIR", str(tmp_path / "stores"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(BB, "PAUSE_S", 0.0)
    monkeypatch.setattr(BB, "store_tests", lambda: {"ok": True, "summary": "stub", "tail": ""})
    return tmp_path


def _steps(root):
    return {k: sorted(json.load(open(p))) if (p := root / "b2b_synthetic" / k / "steps.json").exists() else []
            for k in BB.MODELS}


def test_stage_passes_a_rerun_repeats_nothing_and_b2_is_untouched(results, capsys):
    before = {p: p.stat().st_mtime_ns for p in (results / "b2_synthetic").rglob("*") if p.is_file()}
    assert BB.run(synthetic=True, **QUIET) == 0
    assert "ALL CHECKS PASS" in capsys.readouterr().out
    rep = json.load(open(results / "b2b_synthetic" / "report.json"))
    assert rep["all_pass"] and rep["criteria"]["B2b-A"]["met"]
    assert set(range(1, 7)) <= {int(c["check"].split(" · ")[0]) for c in rep["checks"]}
    lat = rep["models"][BB.PRIMARY]["latency"]
    assert set(lat["repo"]) == set(lat["whole"]) == set(lat["fixed"]) == set(BB.ARMS)
    assert all(len(v["round_medians_ms"]) == BB.ROUNDS for v in lat["repo"].values())
    assert lat["ram_bytes"]["plane"] == lat["ram_bytes"]["memory"]
    s1 = _steps(results)
    assert s1 == {k: sorted(v) for k, v in BB.STEPS.items()}
    shutil.rmtree(results / "stores")                                 # a new runtime
    assert BB.run(synthetic=True, **QUIET) == 0 and _steps(results) == s1
    # the runtime died after "answers": the store is built again, with the same contents, for the rest
    p = results / "b2b_synthetic" / BB.PRIMARY / "steps.json"
    steps = {k: v for k, v in json.load(open(p)).items() if k not in ("widths", "changes")}
    json.dump(steps, open(p, "w"))
    assert BB.run(synthetic=True, **QUIET) == 0 and _steps(results) == s1
    assert {p: p.stat().st_mtime_ns for p in (results / "b2_synthetic").rglob("*") if p.is_file()} == before


def test_wrong_b2_answers_fail_check_4(results):
    z = results / "b2_synthetic" / BB.PRIMARY / "answers_3.npz"
    d = dict(np.load(z))
    d["d20__top_repo"] = d["d20__top_repo"][:, ::-1].copy()
    np.savez_compressed(z, **d)
    assert BB.run(synthetic=True, **QUIET) == 1
    rep = json.load(open(results / "b2b_synthetic" / "report.json"))
    assert [c["check"][:1] for c in rep["checks"] if not c["pass"]] == ["4"] and not rep["criteria"]["B2b-A"]["met"]


def test_a_store_unlike_b2s_stops_the_stage(results):
    p = results / "b2_synthetic" / "report.json"
    rep = json.load(open(p))
    rep["models"][BB.PRIMARY]["build"]["store_fp"] = "0" * 16
    json.dump(rep, open(p, "w"))
    assert BB.run(synthetic=True, **QUIET) == 1
    assert _steps(results)[BB.PRIMARY] == ["build"] and not (results / "b2b_synthetic" / "report.json").exists()


def test_missing_b2_is_refused_and_a_real_run_needs_a_gpu(results):
    os.remove(results / "b2_synthetic" / BB.PRIMARY / "answers_3.npz")
    assert BB.run(synthetic=True, **QUIET) == 1 and _steps(results) == {k: [] for k in BB.MODELS}
    with pytest.raises(SystemExit):
        BB.run(synthetic=False, **QUIET)


def test_the_b2_arm_runs_b2s_code_and_puts_the_fix_back():
    rot, lut = CS.rotate, CS.build_lut
    q = np.random.default_rng(0).standard_normal((2, 64)).astype(np.float32)
    Pi = np.linalg.qr(np.random.default_rng(1).standard_normal((64, 64)))[0].astype(np.float32)
    cent = np.linspace(-1, 1, 8).astype(np.float32)
    with pytest.raises(RuntimeError):
        with BB.arm("b2"):
            assert CS.rotate is BB._b2_rotate and CS.build_lut is BB._b2_build_lut
            a, t = CS.rotate(q, Pi), CS.build_lut(q[0], cent, 3)
            raise RuntimeError
    assert CS.rotate is rot and CS.build_lut is lut
    assert np.allclose(a, rot(q, Pi), atol=1e-6) and np.allclose(t, lut(q[0], cent, 3), atol=1e-6)
    with BB.arm("fix-mem"):
        assert CS.rotate is rot


def _lat(fix, mem, whole=(100, 100)):
    f = lambda m, p: {"median_ms": m, "p95_ms": p}                    # noqa: E731
    return {"repo": {"fix": f(*fix), "fix-mem": f(*mem)}, "whole": {"fix": f(whole[0], 0), "fix-mem": f(whole[1], 0)}}


@pytest.mark.parametrize("lat, keep", [
    (_lat((4, 20), (2, 10)), "memory"), (_lat((4, 20), (4.2, 16)), "memory"), (_lat((4, 20), (2, 16.1)), "plane"),
    (_lat((4, 20), (4.3, 10)), "plane"), (_lat((4, 20), (2, 10), (100, 106)), "plane")])
def test_layout_rule(lat, keep):
    assert BB.keep_rule(lat)["keep"] == keep


def test_main_starts_again_without_thread_variables(monkeypatch, capsys):
    seen = {}

    def execve(exe, args, env):
        seen.update(args=args, env=env)
        raise SystemExit(0)

    monkeypatch.setattr(os, "execve", execve)
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    monkeypatch.setenv("TQ_KEPT", "yes")
    with pytest.raises(SystemExit):
        BB.main(["--synthetic"])
    assert not set(BB.THREAD_VARS) & set(seen["env"]) and seen["env"]["TQ_KEPT"] == "yes"
    assert seen["args"][-2:] == ["experiments.stage_b2b", "--synthetic"] and "removing" in capsys.readouterr().out
