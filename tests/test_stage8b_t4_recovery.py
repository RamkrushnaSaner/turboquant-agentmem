"""Stage 8b on a T4 and recovery — offline, with tiny stand-in models.

Checked: the T4 settings (fp16, needle prompts to 32k, own files) and the L4 settings unchanged; the memory plan
(exact cache kept in CPU RAM while each configuration decodes) gives caches and answers identical to keeping it on
the GPU and to `from_exact`; the decision when to use it; one retry after an out-of-memory error; non-finite logits
stop decoding; saved answers survive a cut-off line and are never counted twice; state files are replaced in one
move; one run at a time; finished steps are reused under the same version and redone under another; a changed
LongBench sample stops the run; the progress status; the result tables; the supervisor restarts only when a failed
attempt saved something and never leaves a run behind when interrupted.
"""
import csv
import json
import os
import subprocess
import sys
import types

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("rouge")
pytest.importorskip("fuzzywuzzy")
pytest.importorskip("jieba")

from experiments import checkpoint as ck                                     # noqa: E402
from experiments import llm                                                  # noqa: E402
from experiments import longbench as lb                                      # noqa: E402
from experiments import stage8b_report as S                                  # noqa: E402
from experiments import supervise                                            # noqa: E402
from experiments.standins import IM_END, ByteTokenizer, tiny_llama, tiny_smollm3   # noqa: E402
from turboquant.kvcache import KVCacheConfig, KVQuantSpec, TurboQuantKVCache   # noqa: E402

CFGS = [KVCacheConfig(None, None, name="full"),
        KVCacheConfig(KVQuantSpec(3, "mse", 64, 4, center=True), KVQuantSpec(3, "mse", 64, 4, center=True), name="c"),
        KVCacheConfig(KVQuantSpec(2, "prod", 32, 3), KVQuantSpec(2, "mse", 32, 3), name="p")]


def prompt(tok, n=40):
    return llm.chat_ids(tok, "You answer briefly.", "Rotations spread outliers evenly. " * n, "cpu")


# ---------------------------------------------------------------------------------- profiles
def test_t4_and_l4_settings(monkeypatch):
    t4, l4 = S.PROFILES["t4"], S.PROFILES["l4"]
    assert t4["dtype"] == "float16" and t4["lengths"] == (4000, 8000, 16000, 24000, 32000) and t4["suffix"] == "_t4"
    assert l4["dtype"] == "bfloat16" and l4["lengths"] == S.LENGTHS and max(l4["lengths"]) == 48000 and l4["suffix"] == ""
    a, b = S.paths("llama-3.2-3b", "l4"), S.paths("llama-3.2-3b", "t4")
    assert a["niah"].endswith(os.path.join("results", "stage8b", "niah_llama-3.2-3b.jsonl"))
    assert a["report"].endswith("stage8b_report.json") and b["report"].endswith("stage8b_t4_report.json")
    assert not set(a.values()) & set(b.values())                                  # never the same files
    v4, v16 = S.run_version("llama-3.2-3b", "l4", False), S.run_version("llama-3.2-3b", "t4", False)
    assert v4 != v16 and "-bfloat16-0cb88a4f" in v4 and "-float16-0cb88a4f" in v16
    monkeypatch.setenv("TQ_PROFILE", "t4")
    assert S.settings() == ("llama-3.2-3b", "t4")
    monkeypatch.setenv("TQ_PROFILE", "a100")
    with pytest.raises(ValueError, match="TQ_PROFILE"):
        S.settings()


def test_t4_gpu_requirements(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="T4 GPU"):
        S._gpu_ok("t4")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a: types.SimpleNamespace(total_memory=8 * 2 ** 30))
    with pytest.raises(RuntimeError, match="≥ 14"):
        S._gpu_ok("t4")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a: types.SimpleNamespace(total_memory=15_828_320_256))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "Tesla T4")
    assert S._gpu_ok("t4") == "Tesla T4"
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (7, 5))
    with pytest.raises(RuntimeError, match="TQ_PROFILE = 't4'"):
        S._gpu_ok("l4")                                                          # the L4 settings point to the T4 ones


# ---------------------------------------------------------------------------------- memory plan
@pytest.mark.parametrize("make", [tiny_llama, tiny_smollm3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_cpu_ram_plan_gives_identical_caches_and_answers(make, dtype):
    tok, m = ByteTokenizer(), make(dtype=dtype)
    ids = prompt(tok)
    exact, first = llm.prefill(m, ids)
    keep, f1 = llm.ExactStore.prefill(m, ids, max_new=6, offload=False)
    moved, f2 = llm.ExactStore.prefill(m, ids, max_new=6, offload=True)
    assert int(f1) == int(f2) == int(first) and moved.offloaded and not keep.offloaded
    assert all(k.device.type == "cpu" for _, k, _ in moved.layers) and keep.tokens == ids.shape[1]
    for cfg in CFGS:
        ref = TurboQuantKVCache.from_exact(exact, cfg)
        for store in (keep, moved):
            got = store.build(cfg)
            for x, y in zip(ref.layers, got.layers):
                assert torch.equal(x.keys, y.keys) and torch.equal(x.values, y.values) and y.keys.dtype == dtype
            assert ref.centers.keys() == got.centers.keys() and all(torch.equal(ref.centers[k], got.centers[k]) for k in ref.centers)
            assert ref.outliers.keys() == got.outliers.keys() and all(torch.equal(ref.outliers[k], got.outliers[k]) for k in ref.outliers)
        a = keep.answer(m, cfg, first, 6, [IM_END])
        assert a == moved.answer(m, cfg, first, 6, [IM_END]) == llm.decode(m, TurboQuantKVCache.from_exact(exact, cfg), first, 6, [IM_END])
    for _, k, v in moved.layers + keep.layers:                                   # decoding never touches the source
        assert k.shape[-2] == ids.shape[1] and v.shape[-2] == ids.shape[1]


def test_when_the_exact_cache_goes_to_cpu_ram():
    tok, m = ByteTokenizer(), tiny_llama()
    store, _ = llm.ExactStore.prefill(m, prompt(tok), max_new=10, offload=False)
    assert not store.needs_offload(10, 10 ** 12)                                 # on the CPU: never
    store.device = torch.device("cuda")                                          # the rule itself (no GPU used)
    per_layer = store.nbytes / len(store.layers)
    need = store.nbytes * (1 + 10 / store.tokens) + llm.BUILD_LAYERS * per_layer + llm.RESERVE
    assert store.needs_offload(10, int(need) - 1) and not store.needs_offload(10, int(need) + 1)
    assert not store.needs_offload(10, None)
    # the T4 case: Llama-3.2-3B at 32k (115 kB per token) with 4.9 GiB left after the prefill → CPU RAM
    big = types.SimpleNamespace(nbytes=114_688 * 32_000, tokens=32_000, layers=[None] * 28, device=torch.device("cuda"))
    assert llm.ExactStore.needs_offload(big, 50, int(4.9 * llm.GiB))
    small = types.SimpleNamespace(nbytes=114_688 * 16_000, tokens=16_000, layers=[None] * 28, device=torch.device("cuda"))
    assert not llm.ExactStore.needs_offload(small, 50, int(6.7 * llm.GiB))


def test_out_of_memory_moves_the_exact_cache_and_retries_once(monkeypatch):
    tok, m = ByteTokenizer(), tiny_llama()
    ids = prompt(tok)
    store, first = llm.ExactStore.prefill(m, ids, max_new=5, offload=False)
    ref = store.answer(m, CFGS[1], first, 5, [IM_END])
    build, calls = llm.ExactStore.build, []

    def flaky(self, cfg):
        calls.append(self.offloaded)
        if not self.offloaded:
            raise torch.OutOfMemoryError("CUDA out of memory (simulated)")
        return build(self, cfg)

    monkeypatch.setattr(llm.ExactStore, "build", flaky)
    assert store.answer(m, CFGS[1], first, 5, [IM_END]) == ref
    assert calls == [False, True] and store.offloaded and store.retried == 1
    monkeypatch.setattr(llm.ExactStore, "build", lambda self, cfg: (_ for _ in ()).throw(torch.OutOfMemoryError("x")))
    with pytest.raises(torch.OutOfMemoryError):                                  # already in CPU RAM: no second retry
        store.answer(m, CFGS[1], first, 5, [IM_END])


def test_non_finite_logits_stop_decoding():
    class NaNModel:
        def __call__(self, **kw):
            return types.SimpleNamespace(logits=torch.full((1, 1, 8), float("nan")))
    with pytest.raises(FloatingPointError, match="decoding"):
        llm.decode(NaNModel(), None, torch.tensor([[3]]), 4, [7])


def test_fp16_check_on_a_standin():
    tok = ByteTokenizer()
    f = llm.fp16_vs_fp32(lambda dt: tiny_llama(dtype=dt), tok, S.FP16_PROMPTS[:2], "cpu", log=lambda *a: None)
    assert f["fp16_finite"] and f["top1_agreement"] >= 0.95 and f["positions"] > 50 and f["max_rel_logit_diff"] < 0.05


# ---------------------------------------------------------------------------------- saving
def test_a_cut_line_is_repaired_skipped_and_never_glued_to_the_next(tmp_path):
    p = str(tmp_path / "a.jsonl")
    ck.append_jsonl(p, {"k": 1, "v": "a"})
    with open(p, "a") as f:
        f.write('{"k": 2, "v": "hal')                                            # the disconnect
    assert ck.repair_jsonl(p) and not ck.repair_jsonl(p)
    ck.append_jsonl(p, {"k": 2, "v": "b"})
    ck.append_jsonl(p, {"k": 1, "v": "duplicate"})
    rows, bad = ck.read_jsonl(p, key=lambda r: r["k"])
    assert rows == [{"k": 1, "v": "a"}, {"k": 2, "v": "b"}] and bad == 1
    assert ck.read_jsonl(str(tmp_path / "none.jsonl")) == ([], 0)
    assert len(ck.read_jsonl(p, keep=lambda r: r["v"] != "a")[0]) == 2


def test_state_files_are_replaced_in_one_move(tmp_path):
    p = str(tmp_path / "s.json")
    ck.write_json_atomic(p, {"a": 1})

    class Boom:
        pass
    with pytest.raises(TypeError):
        ck.write_json_atomic(p, {"a": Boom()})                                   # fails half-way
    assert ck.read_json(p) == {"a": 1} and os.listdir(tmp_path) == ["s.json"]    # old file intact, no leftovers
    assert ck.read_json(str(tmp_path / "x.json"), {}) == {}


def test_one_run_at_a_time():
    with ck.RunLock("tq_test_lock"):
        with pytest.raises(RuntimeError, match="still active"):
            with ck.RunLock("tq_test_lock"):
                pass
    with ck.RunLock("tq_test_lock"):                                             # released afterwards
        pass


def test_code_fingerprint(tmp_path):
    for sub in ("turboquant", "experiments", "tests"):
        os.makedirs(tmp_path / sub / "__pycache__")
        (tmp_path / sub / "a.py").write_text("x = 1\n")
        (tmp_path / sub / "__pycache__" / "a.pyc").write_bytes(b"junk")
    a = ck.code_fingerprint(str(tmp_path))
    (tmp_path / "experiments" / "__pycache__" / "a.pyc").write_bytes(b"other junk")
    assert ck.code_fingerprint(str(tmp_path)) == a
    (tmp_path / "tests" / "a.py").write_text("x = 2\n")
    assert ck.code_fingerprint(str(tmp_path)) != a


# ---------------------------------------------------------------------------------- steps and recovery
@pytest.fixture
def fast_run(monkeypatch, tmp_path):
    """The real orchestration (S.run) with the long steps replaced by quick fakes; results in a temporary folder."""
    monkeypatch.setattr(S, "RESULTS", str(tmp_path / "results"))
    monkeypatch.setattr(S, "FIGS", str(tmp_path / "results" / "figures"))
    monkeypatch.setenv("TQ_PROFILE", "t4")
    monkeypatch.setenv("TQ_MODEL", "llama-3.2-3b")
    calls = {"prompt_checks": 0, "niah": [], "longbench": []}
    real_pc = S.prompt_checks

    def pc(*a, **k):
        calls["prompt_checks"] += 1
        return real_pc(*a, **k)

    def niah_fake(model, tok, hay, cfgs, lengths, depths, path, version, max_new, log=print, chat_kwargs=None, offload="auto"):
        calls["niah"].append(offload)
        return [{"config": c.name, "length": L, "depth": d, "recall": 1.0, "offloaded": offload is True}
                for c in cfgs for L in lengths for d in depths]

    def lb_fake(model, tok, data, cfgs, path, version, max_length=0, chat_kwargs=None, gen_cap=None, log=print, offload="auto"):
        calls["longbench"].append(offload)
        return [{"config": c.name, "task": t, "id": ex["_id"], "bucket": lb.bucket(ex["length"]), "score": 0.5,
                 "prompt_tokens": 100, "offloaded": False} for t in data for ex in data[t] for c in cfgs]

    monkeypatch.setattr(S, "prompt_checks", pc)
    monkeypatch.setattr(S, "run_niah", niah_fake)
    monkeypatch.setattr(S.lb, "run_longbench", lb_fake)
    return calls


def test_finished_steps_are_reused_and_redone_after_a_code_change(fast_run, monkeypatch):
    R1 = S.run(synthetic=True, log=lambda *a: None)
    assert fast_run["prompt_checks"] == 1 and "fp16_check" in R1 and R1["profile"] == "t4"
    assert fast_run["niah"] == [True] and fast_run["longbench"] == [True]        # synthetic T4: CPU-RAM path
    P = S.paths("llama-3.2-3b", "t4", True)
    st = ck.read_json(P["state"])
    assert set(st["steps"]) == {"fp16_check", "prompt_checks", "longbench_sample", "a15"} and len(st["sessions"]) == 1
    assert st["sessions"][0]["end"]
    msgs = []
    R2 = S.run(synthetic=True, log=msgs.append)                                   # a later session
    assert fast_run["prompt_checks"] == 1 and any("earlier session (kept)" in m for m in msgs)
    assert R2["fp16_check"] == R1["fp16_check"] and len(ck.read_json(P["state"])["sessions"]) == 2
    monkeypatch.setattr(S, "code_version", lambda: "changedcode00000")
    msgs = []
    S.run(synthetic=True, log=msgs.append)
    assert fast_run["prompt_checks"] == 2 and any("another code version" in m for m in msgs)
    assert ck.read_json(P["state"])["version"].startswith("changedcode00000")


def test_a_changed_longbench_sample_stops_the_run(fast_run):
    S.run(synthetic=True, log=lambda *a: None)
    P = S.paths("llama-3.2-3b", "t4", True)
    st = ck.read_json(P["state"])
    st["steps"]["longbench_sample"]["qasper"] = ["someone-else"]
    ck.write_json_atomic(P["state"], st)
    with pytest.raises(RuntimeError, match="sample differs"):
        S.run(synthetic=True, log=lambda *a: None)


def test_status_and_saved_answers(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "RESULTS", str(tmp_path))
    v = S.run_version("llama-3.2-3b", "t4", False)
    P = S.paths("llama-3.2-3b", "t4")
    os.makedirs(P["dir"])
    for i in range(30):
        ck.append_jsonl(P["niah"], {"version": v, "length": 4000, "depth": i, "config": "full", "recall": 1,
                                    "prefill_s": 2.0, "decode_s": 3.0})
    ck.append_jsonl(P["niah"], {"version": "old", "length": 4000, "depth": 0, "config": "full", "prefill_s": 1, "decode_s": 1})
    ck.append_jsonl(P["longbench"], {"version": v, "task": "qasper", "id": "a", "config": "full", "prefill_s": 4.0,
                                     "decode_s": 6.0})
    ck.write_json_atomic(P["state"], {"version": v, "steps": {"prompt_checks": {}, "fp16_check": {}}, "sessions": [{}]})
    st = S.status("llama-3.2-3b", "t4")
    assert st["steps"]["niah"] == (30, 5 * 10 * 13) and st["steps"]["longbench"] == (1, 390 * 6)
    assert st["steps"]["prompt_checks"] == "done" and st["steps"]["fp16_check"] == "done" and st["steps"]["report"] == "to do"
    assert st["hours_done"] == pytest.approx((30 * 5 + 10) / 3600)
    assert st["hours_left"] == pytest.approx((5.0 * (650 - 30) + 10.0 * (2340 - 1)) / 3600)
    assert S.saved_answers("llama-3.2-3b", "t4") == 31
    assert S.progress_count("llama-3.2-3b", "t4") == 31 + 2                         # + the two finished steps
    S.print_status(st)
    assert S.status("llama-3.2-3b", "l4")["steps"]["niah"] == (0, 7 * 10 * 13)


def _stage8b_tests():
    """test_stage8b_longbench.py, loaded by its path: on Colab another installed package is also called `tests`,
    so `from tests.… import …` would find that one instead of this folder."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_stage8b_longbench_helpers", os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_stage8b_longbench.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_result_tables(tmp_path):
    fake_report = _stage8b_tests().fake_report
    R = fake_report({"3.5b 64/64 Kmse/Vmse": 0.9}, {"full": 50.0, S.EXT[0]: 49.0})
    rep = {"run": R, "longbench_summary": lb.summarize(R["longbench"], R["longbench_configs"])}
    rep["longbench_ci"] = {n: lb.paired_bootstrap(R["longbench"], "full", n) for n in R["longbench_configs"] if n != "full"}
    a, b = S.export_csv(rep, str(tmp_path / "x"))
    rows = list(csv.DictReader(open(a)))
    assert len(rows) == 13 and float([r for r in rows if r["configuration"] == "3.5b 64/64 Kmse/Vmse"][0]["mean_recall"]) == 0.9
    rows = list(csv.DictReader(open(b)))
    c = {r["configuration"]: r for r in rows}
    assert len(rows) == 6 and float(c["full"]["average"]) == 50.0 and float(c[S.EXT[0]]["delta_vs_full"]) == -1.0
    assert set(lb.TASKS) <= set(rows[0]) and set(lb.CATEGORIES) <= set(rows[0])


# ---------------------------------------------------------------------------------- the supervisor
def script(tmp_path, body):
    p = tmp_path / "child.py"
    p.write_text(body)
    return [sys.executable, str(p)]


def test_supervisor_restarts_only_while_attempts_save_something(tmp_path):
    counter = tmp_path / "n.txt"
    count = lambda: len(counter.read_text().splitlines()) if counter.exists() else 0
    cmd = script(tmp_path, f"""
import sys
p = {str(counter)!r}
n = len(open(p).read().splitlines()) if __import__('os').path.exists(p) else 0
open(p, 'a').write('x\\n')
if n < 2:
    print('saved one, then crashed'); sys.exit(1)
print('ALL CHECKS PASS')
""")
    out = []
    r = supervise.run_supervised(cmd, count, max_attempts=4, wait_s=0, out=out.append)
    assert r["ok"] and [a["exit_code"] for a in r["attempts"]] == [1, 1, 0] and count() == 3
    assert any("restarting" in s for s in out)
    r = supervise.run_supervised(script(tmp_path, "import sys; print('boom'); sys.exit(3)"), count, wait_s=0, out=out.append)
    assert not r["ok"] and len(r["attempts"]) == 2 and any("not restarting" in s for s in out)   # twice nothing: stop
    flaky = tmp_path / "flaky.txt"
    r = supervise.run_supervised(script(tmp_path, f"""
import os, sys
p = {str(flaky)!r}
if not os.path.exists(p):
    open(p, 'w').write('1'); print('network hiccup'); sys.exit(1)     # fails once before saving anything
print('ALL CHECKS PASS')
"""), count, wait_s=0, out=out.append)
    assert r["ok"] and [a["exit_code"] for a in r["attempts"]] == [1, 0]                       # one more try helped
    r = supervise.run_supervised(script(tmp_path, f"""
import sys
open({str(counter)!r}, 'a').write('x\\n'); sys.exit(1)
"""), count, max_attempts=3, wait_s=0, out=out.append)
    assert not r["ok"] and len(r["attempts"]) == 3 and any("no attempts left" in s for s in out)
    r = supervise.run_supervised(script(tmp_path, "print('SOME CHECKS FAILED — do not proceed')"), count, wait_s=0,
                                 out=out.append)
    assert not r["ok"] and r["checks_failed"] and len(r["attempts"]) == 1


def test_supervisor_stops_the_child_when_interrupted(tmp_path, monkeypatch):
    pidfile = tmp_path / "pid"
    cmd = script(tmp_path, f"import os, time; open({str(pidfile)!r}, 'w').write(str(os.getpid())); print('started', flush=True); time.sleep(120)")
    seen = []

    def out(s):
        seen.append(s)
        if "started" in s:
            raise KeyboardInterrupt                                               # the user presses stop
    with pytest.raises(KeyboardInterrupt):
        supervise.run_supervised(cmd, lambda: 0, out=out)
    pid = int(pidfile.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)                                                           # the child is gone


def test_child_environment(monkeypatch):
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    e = supervise.child_env(TQ_PROFILE="t4")
    assert e["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True" and e["TQ_PROFILE"] == "t4"
    assert e["TOKENIZERS_PARALLELISM"] == "false"


def test_status_command_line(tmp_path):
    r = subprocess.run([sys.executable, "-m", "experiments.stage8b_report", "--status"], capture_output=True, text=True,
                       cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       env={**os.environ, "TQ_PROFILE": "t4"})
    assert r.returncode == 0 and "Needle-In-A-Haystack" in r.stdout and "T4 settings" in r.stdout
