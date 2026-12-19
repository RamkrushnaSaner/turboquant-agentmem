"""A3 gate: the memory set, the questions, the labels and the embedding pipeline (offline: generated data, tiny
random models with the real architectures; one test needs a GPU)."""
import json
import os
import random

import numpy as np
import pytest
import torch

from experiments import agentmem_data as D
from experiments import agentmem_embed as E
from experiments import agentmem_tiny as T
from experiments import stage_a3 as S

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


# ---------------------------------------------------------------------------------- one step → one memory
def test_memory_text():
    s = {"thought": "", "action": "look\r\n<function=bash>\n<parameter=command>ls</parameter>\n</function>",
         "observation": "OBSERVATION:\r\n" + "x" * 2000}
    t = D.memory_text(s)
    assert t.startswith("look\n<function=bash>") and "\r" not in t
    assert t.count("OBSERVATION") == 1                       # the xml prefix is not doubled
    assert len(t.split("\n</function>\n", 1)[1]) == D.OBS_CHARS  # observation cut at 1,000 characters
    t2 = D.memory_text({"thought": "think", "action": "act", "observation": "result"})
    assert t2 == "think\nact\nOBSERVATION: result"
    assert D.memory_text({"thought": "", "action": "<function=submit>\n</function>", "observation": ""}) == \
        "<function=submit>\n</function>"


def test_files_a_step_touches_are_bug_patch_files_only():
    tf = ["pkg/a.py", "pkg/b.py"]
    view = "<function=str_replace_editor>\n<parameter=command>view</parameter>\n<parameter=path>/testbed/pkg/a.py</parameter>\n</function>"
    edit = "<function=str_replace_editor>\n<parameter=command>str_replace</parameter>\n<parameter=path>/testbed/pkg/b.py</parameter>\n</function>"
    other = view.replace("pkg/a.py", "pkg/c.py")
    named = "<function=bash>\n<parameter=command>grep -n x /testbed/pkg/b.py</parameter>\n</function>"
    assert D.step_task_files({"action": view}, tf) == ["pkg/a.py"]
    assert D.step_task_files({"action": edit}, tf) == ["pkg/b.py"]
    assert D.step_task_files({"action": other}, tf) == []
    assert D.step_task_files({"action": named}, tf) == ["pkg/b.py"]
    assert D.step_task_files({"thought": "the bug is in pkg/a.py", "action": "ls"}, tf) == ["pkg/a.py"]
    assert D.step_task_files({"action": view}, []) == []
    assert D.step_task_files({"action": "", "observation": "pkg/a.py appears only in the output"}, tf) == []


def _part(keys, steps_per_key):
    att = {c: [] for c in D.ATT_COLS}
    st = {c: [] for c in D.STEP_COLS}
    for i, k in enumerate(keys):
        row = {"key": k, "traj_id": f"t{k}", "instance_id": "r.1a2b3c4d.x", "repo": "r", "resolved": True,
               "in_tasks": True, "parse_ok": True, "n_steps": steps_per_key, "report": "r", "report_sha": "s",
               "file": "f", "row": i}
        for c in D.ATT_COLS:
            att[c].append(row[c])
        for s in range(steps_per_key):
            for c, v in zip(D.STEP_COLS, (k, s, [], 3, f"{k}-{s}")):
                st[c].append(v)
    return {"attempts": att, "steps": st}


def test_merge_keeps_the_first_copy_of_each_conversation():
    att, steps, c = D.merge([_part(["a", "b", "a"], 2), _part(["b", "c"], 2)])
    assert att["key"] == ["a", "b", "c"] and att["file"] == ["f"] * 3 and att["row"] == [0, 1, 1]
    assert c == {"rows": 5, "conversations": 3, "steps": 6, "parse_failures": 0, "copies_removed": 2}
    assert sorted(zip(steps["key"], steps["step"])) == [(k, s) for k in "abc" for s in (0, 1)]


def _att(rows):
    """rows: (instance_id, traj_id, report, in_tasks)"""
    att = {c: [] for c in D.ATT_COLS}
    for iid, tid, rep, ok in rows:
        r = {"key": tid, "traj_id": tid, "instance_id": iid, "repo": iid.split(".")[0], "resolved": True, "in_tasks": ok,
             "parse_ok": True, "n_steps": 1, "report": rep, "report_sha": D.hashlib.sha1(D.norm(rep).encode()).hexdigest()[:16]
             if D.norm(rep) else "", "file": "f", "row": 0}
        for c in D.ATT_COLS:
            att[c].append(r[c])
    return att


def _task(repo, files, patch_sha):
    return {"repo": repo, "files": files, "patch_sha": patch_sha}


def test_groups_join_identical_reports_and_identical_patches_only():
    tasks = {"r.a": _task("r", ["x.py"], "p1"), "r.b": _task("r", ["x.py"], "p1"),      # identical patch
             "r.c": _task("r", ["y.py"], "p3"), "r.d": _task("r", ["z.py"], "p4"),      # identical report
             "r.e": _task("r", [], "empty"), "r.f": _task("r", [], "empty"),            # empty patches never join
             "r.g": _task("r", ["g.py"], "p7"), "r.h": _task("r", ["h.py"], "p8")}      # empty reports never join
    att = _att([("r.a", "1", "report a long enough", True), ("r.b", "2", "report b long enough", True),
                ("r.c", "3", "same   report text", True), ("r.d", "4", "same report text", True),
                ("r.e", "5", "e long enough report", True), ("r.f", "6", "f long enough report", True),
                ("r.g", "7", "", True), ("r.h", "8", "  ", True)])
    g = D.group_tasks(att, tasks)
    assert g["r.a"] == g["r.b"] == "r.a" and g["r.c"] == g["r.d"] == "r.c"
    assert len({g["r.e"], g["r.f"], g["r.g"], g["r.h"]}) == 4


def test_questions_one_per_group_whole_groups_held_out_seeded():
    tasks = {f"r.t{i:02d}": _task("r", [f"f{i % 3}.py"], f"p{i}") for i in range(30)}
    tasks["r.t01"]["patch_sha"] = tasks["r.t00"]["patch_sha"]           # t00 + t01 one group
    tasks["r.t05"]["files"] = []                                       # no file: never a question
    rows = [(f"r.t{i:02d}", f"r.t{i:02d}.b", f"bug report number {i} " * 2, True) for i in range(30)]
    rows += [(f"r.t{i:02d}", f"r.t{i:02d}.a", f"first attempt report {i} " * 2, True) for i in range(30)]  # smaller id
    rows[7] = ("r.t07", "r.t07.b", "short", True)
    rows[37] = ("r.t07", "r.t07.a", "tiny", True)                      # t07: report too short → never a question
    att = _att(rows)
    g = D.group_tasks(att, tasks)
    q1, held1 = D.choose_queries(att, tasks, g, 1000, 3)
    q2, held2 = D.choose_queries(att, tasks, g, 1000, 3)
    assert [q["instance_id"] for q in q1] == [q["instance_id"] for q in q2] and held1 == held2
    ids = {q["instance_id"] for q in q1}
    assert "r.t05" not in ids and "r.t07" not in ids and len({q["group"] for q in q1}) == len(q1)
    assert not ({"r.t00", "r.t01"} <= ids)                             # one question per group …
    assert ("r.t00" in held1) == ("r.t01" in held1)                    # … and the group is held out whole
    assert all(q["text"].startswith("first attempt report") for q in q1)
    q3, _ = D.choose_queries(att, tasks, g, 5, 3)
    q4, _ = D.choose_queries(att, tasks, g, 5, 4)
    assert len(q3) == 5 and [q["instance_id"] for q in q3] == [q["instance_id"] for q in q1[:5]]
    assert [q["instance_id"] for q in q3] != [q["instance_id"] for q in q4]


def _mem(rows):
    """rows: (repo, instance_id, solved, task_files touched)"""
    m = {"repo": [], "instance_id": [], "solved": [], "task_files": []}
    for r, i, s, f in rows:
        m["repo"].append(r), m["instance_id"].append(i), m["solved"].append(s), m["task_files"].append(f)
    return m


def test_labels_on_a_known_case():
    tasks = {"R.q": _task("R", ["a.py", "b.py"], "q"), "R.t1": _task("R", ["a.py"], "1"),
             "R.t2": _task("R", ["b.py"], "2"), "R.t3": _task("R", ["c.py"], "3"), "S.t5": _task("S", ["a.py"], "5"),
             "R.t4": _task("R", ["a.py", "c.py"], "4")}
    mem = _mem([("R", "R.t1", True, ["a.py"]),       # 0: L1 L2 L3
                ("R", "R.t1", True, []),             # 1: L2 (step touches no file)
                ("R", "R.t2", False, ["b.py"]),      # 2: L3 (unsolved)
                ("R", "R.t3", True, ["c.py"]),       # 3: none (no shared file)
                ("S", "S.t5", True, ["a.py"]),       # 4: none (other repository)
                ("R", "R.t4", True, ["c.py"])])      # 5: L2 (touches its own file, not a shared one)
    q = {"repo": "R", "files": ["a.py", "b.py"]}
    want = {"L1": [0], "L2": [0, 1, 5], "L3": [0, 2]}
    fast = D.labels_fast([q], mem, tasks)
    slow = D.labels_rowwise(q, mem, tasks)
    for L, v in want.items():
        assert fast[L][0].tolist() == v and slow[L].tolist() == v


def test_fast_labels_equal_row_by_row_labels_on_random_data():
    rng = random.Random(0)
    files = [f"f{i}.py" for i in range(8)]
    tasks = {f"{r}.t{i}": _task(r, rng.sample(files, rng.randint(1, 3)), str(i)) for r in "RS" for i in range(20)}
    rows = []
    for _ in range(600):
        t = rng.choice(sorted(tasks))
        rows.append((tasks[t]["repo"], t, rng.random() < 0.6, sorted(rng.sample(tasks[t]["files"], rng.randint(0, 1)))))
    mem = _mem(rows)
    qs = [{"repo": r, "files": rng.sample(files, rng.randint(1, 3))} for r in "RSRSR" * 6]
    fast = D.labels_fast(qs, mem, tasks)
    for i, q in enumerate(qs):
        slow = D.labels_rowwise(q, mem, tasks)
        for L in D.LABELS:
            assert np.array_equal(fast[L][i], slow[L])
    assert sum(len(x) for x in fast["L1"]) > 0


def test_labels_save_and_load(tmp_path):
    lab = {L: [np.array([3, 1], dtype=np.int32), np.array([], dtype=np.int32), np.array([7], dtype=np.int32)]
           for L in D.LABELS}
    D.save_labels(str(tmp_path / "l.npz"), lab)
    back = D.load_labels(str(tmp_path / "l.npz"))
    assert all([x.tolist() for x in back[L]] == [[3, 1], [], [7]] for L in D.LABELS)


# ---------------------------------------------------------------------------------- the corpus on generated data
@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    d = tmp_path_factory.mktemp("a3c")
    traj, task, expected = S.make_synthetic(str(d / "data"))
    meta = D.build_corpus(str(d / "out"), traj, task, 10, log=lambda *a: None, expected=expected)
    return {"dir": str(d / "out"), "meta": meta, "traj": traj, "task": task, "expected": expected}


def test_corpus_on_generated_data(corpus):
    import pyarrow.parquet as pq

    m = corpus["meta"]
    assert all(c["pass"] for c in m["checks"]), m["checks"]
    c = m["counts"]
    assert (c["conversations"], c["steps"]) == (corpus["expected"]["conversations"], corpus["expected"]["steps"])
    assert c["copies_removed"] == 1 and c["attempts_not_in_tasks"] == 3 and c["groups_with_several_tasks"] == 2
    P = D.paths(corpus["dir"])
    mem = pq.read_table(P["memory"]).to_pydict()
    q = pq.read_table(P["queries"]).to_pydict()
    assert len(q["text"]) == 10 and not any("reported again" in t for t in q["text"])   # first attempt's report
    assert not any(i.startswith("zeta") for i in mem["instance_id"])                    # unknown tasks left out
    assert "gamma__gamma.9c0d1e2f.func_pm_ctrl_shuffle__00000003" not in q["instance_id"]  # empty report
    assert not set(q["instance_id"]) & set(mem["instance_id"])
    keys = list(zip(mem["traj_id"], mem["step"]))
    assert keys == sorted(keys) and mem["mem_id"] == list(range(len(keys)))
    assert m["memory_sha"] == D.texts_sha(mem["text"]) and max(mem["chars"]) <= 1500
    lab = D.load_labels(P["labels"])
    assert len(lab["L1"]) == 10 and m["labels"]["L1"]["coverage"] >= 0.6


def test_corpus_crash_repeats_only_unfinished_files(corpus, tmp_path, monkeypatch):
    real, calls = D.parse_file, []

    def crashing(path, fname, tasks):
        if len(calls) == 3:
            raise RuntimeError("disconnect")
        calls.append(fname)
        return real(path, fname, tasks)

    monkeypatch.setattr(D, "parse_file", crashing)
    with pytest.raises(RuntimeError):
        D.build_corpus(str(tmp_path), corpus["traj"], corpus["task"], 10, log=lambda *a: None, expected=corpus["expected"])
    calls.clear()
    monkeypatch.setattr(D, "parse_file", lambda *a: (calls.append(a[1]), real(*a))[1])
    meta = D.build_corpus(str(tmp_path), corpus["traj"], corpus["task"], 10, log=lambda *a: None,
                          expected=corpus["expected"])
    assert len(calls) == 5                                   # 3 files were saved before the crash
    assert meta["memory_sha"] == corpus["meta"]["memory_sha"] and meta["queries_sha"] == corpus["meta"]["queries_sha"]
    a = D.load_labels(D.paths(str(tmp_path))["labels"])
    b = D.load_labels(D.paths(corpus["dir"])["labels"])
    assert all(np.array_equal(x, y) for L in D.LABELS for x, y in zip(a[L], b[L]))


def test_corpus_checks_fail_when_they_should(corpus):
    m = json.loads(json.dumps(corpus["meta"]))
    m["expected"]["steps"] += 1
    m["label_check"]["n_mismatch"] = 2
    m["split_integrity"]["no_task_on_both_sides"] = False
    m["a1_sha"] = {"traj/x": "aaa"}
    m["data_sha"] = {"traj/x": "bbb"}
    failed = [c["check"] for c in D.corpus_checks(m) if not c["pass"]]
    assert len(failed) == 4, failed
    m["data_sha"] = {"traj/x": "aaa"}
    assert "data files identical to those audited in A1b" not in [c["check"] for c in D.corpus_checks(m) if not c["pass"]]


# ---------------------------------------------------------------------------------- the encoder
@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    texts = [f"def f{i}(x):\n    return x * {i}  # " + "tok " * (i * 3 % 50) for i in range(80)]
    return {"specs": T.build(str(tmp_path_factory.mktemp("tiny")), texts), "texts": texts}


def test_batching_rules():
    lens = [100, 90, 50, 50, 10, 10, 10]
    assert E.take_batch(lens, 0, 250) == 2 and E.take_batch(lens, 2, 250) == 5 and E.take_batch(lens, 0, 50) == 1
    assert E.take_batch(lens, 4, 10_000, max_batch=2) == 2 and E.take_batch(lens, 6, 10_000) == 1
    assert E.order_by_length([3, 9, 9, 1]).tolist() == [1, 2, 0, 3]


def test_pooling():
    h = torch.arange(2 * 4 * 1, dtype=torch.float32).reshape(2, 4, 1)
    left = torch.tensor([[0, 1, 1, 1], [0, 0, 1, 1]])
    right = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])
    assert E.pool(h, left, "last").flatten().tolist() == [3.0, 7.0]
    assert E.pool(h, right, "last").flatten().tolist() == [2.0, 5.0]
    assert E.pool(h, right, "cls").flatten().tolist() == [0.0, 4.0]
    with pytest.raises(AssertionError):
        E.ModelSpec("x", "r", None, "cls", "left", 4)


@pytest.mark.parametrize("key", ["qwen3-0.6b", "gte-modernbert"])
def test_tiny_models_match_the_model_card_code(tiny, key):
    sp = tiny["specs"][key]
    enc = E.HFEncoder(sp, "cpu", "fp32", budget=400, log=lambda *a: None)
    for prefix in ("", sp.query_prefix):
        ours = enc.encode(tiny["texts"], prefix)
        ref = E.reference_embed(sp, enc.tok, enc.model, tiny["texts"], "cpu", prefix)
        ag = E.agreement(ours, ref)
        assert ag["finite"] and ag["min"] >= E.REFERENCE_MIN, ag
        assert np.allclose(np.linalg.norm(ours, axis=1), 1, atol=1e-5)
    assert enc.stats["truncated"] > 0                       # the short limit of the tiny models is reached
    assert enc.appends_eos() == (key == "qwen3-0.6b")
    one = np.stack([enc.encode([t])[0] for t in tiny["texts"][:12]])  # alone vs in a batch
    assert E.agreement(one, enc.encode(tiny["texts"][:12]))["min"] > 0.99999
    if sp.query_prefix:
        assert E.agreement(enc.encode(tiny["texts"][:5], sp.query_prefix), enc.encode(tiny["texts"][:5]))["min"] < 0.9999


def test_out_of_memory_halves_the_budget_and_finishes(tiny):
    sp = tiny["specs"]["qwen3-0.6b"]
    enc = E.HFEncoder(sp, "cpu", "fp32", budget=4000, log=lambda *a: None)
    want = enc.encode(tiny["texts"])
    real = enc._forward

    def picky(model, seqs):
        if len(seqs) * max(map(len, seqs)) > 300:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (simulated)")
        return real(model, seqs)

    enc._forward = picky
    got = enc.encode(tiny["texts"])
    assert enc.budget <= 300 and enc.stats["oom_events"] >= 3
    assert E.agreement(want, got)["min"] > 0.99999
    enc._forward = lambda model, seqs: (_ for _ in ()).throw(torch.cuda.OutOfMemoryError("CUDA out of memory"))
    with pytest.raises(torch.cuda.OutOfMemoryError):
        E.HFEncoder.encode(enc, tiny["texts"][:1])            # one text that does not fit: no way out
    enc._forward = lambda model, seqs: (_ for _ in ()).throw(RuntimeError("an unrelated error"))
    with pytest.raises(RuntimeError, match="unrelated"):
        enc.encode(tiny["texts"][:3])


def test_non_finite_rows_are_recomputed_in_float32(tiny):
    sp = tiny["specs"]["gte-modernbert"]
    enc = E.HFEncoder(sp, "cpu", "fp32", budget=4000, log=lambda *a: None)
    want = enc.encode(tiny["texts"][:20])
    real = enc._forward

    def overflow(model, seqs):
        v = real(model, seqs)
        if model is enc.model:
            v = v.clone()
            v[::3] = float("inf")
        return v

    enc._forward = overflow
    got = enc.encode(tiny["texts"][:20])
    assert np.isfinite(got).all() and enc.stats["fallback_rows"] == 7 and enc.fp32 is not None
    assert E.agreement(want, got)["min"] > 0.99999


def test_precision_choice():
    texts = ["a"] * 4
    base = np.eye(4, dtype=np.float32)

    def fn(good):
        def encode(p, tx):
            calls.append(p)
            return base if p == "fp32" or p in good else base + 0.2 * np.roll(base, 1, axis=1)
        return encode

    gpu = {"device": "cuda", "name": "T4", "bf16_native": False}
    l4 = {"device": "cuda", "name": "L4", "bf16_native": True}
    calls = []
    assert E.choose_precision(fn({"fp16"}), l4, texts, log=lambda *a: None)["precision"] == "fp16"
    assert calls == ["fp32", "fp16"]
    assert E.choose_precision(fn({"bf16"}), l4, texts, log=lambda *a: None)["precision"] == "bf16"
    assert E.choose_precision(fn(set()), l4, texts, log=lambda *a: None)["precision"] == "fp32"
    calls = []
    r = E.choose_precision(fn({"bf16"}), gpu, texts, log=lambda *a: None)
    assert r["precision"] == "fp32" and calls == ["fp32", "fp16"]       # a T4 never tries bf16
    calls = []
    assert E.choose_precision(fn({"fp16"}), {"device": "cpu"}, texts)["precision"] == "fp32" and calls == []
    assert E.runnable("fp16", gpu) and not E.runnable("bf16", gpu) and E.runnable("bf16", l4)
    assert E.runnable("fp32", {"device": "cpu"}) and not E.runnable("fp16", {"device": "cpu"})


def test_agreement_and_norms():
    a = np.eye(3)
    assert E.agreement(a, a)["min"] == pytest.approx(1)
    assert not E.agreement(a, a * np.nan)["finite"]
    x = np.tile(np.array([[1.0, 0.0]], dtype=np.float16), (10, 1))
    assert E.norms_and_offset(x)["rho"] == pytest.approx(1)
    y = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=np.float16)
    r = E.norms_and_offset(y)
    assert r["rho"] == pytest.approx(0) and r["max_norm_deviation"] == 0 and r["finite"]
    assert E.norms_and_offset(y * 1.01)["max_norm_deviation"] > E.NORM_TOL
    assert not E.norms_and_offset(np.array([[np.inf, 0]], dtype=np.float16))["finite"]


# ---------------------------------------------------------------------------------- shards
class FakeEncoder:
    """Deterministic unit vectors from a text's hash; can crash after a number of calls."""

    def __init__(self, dim=8, crash_after=None):
        self.dim, self.crash_after, self.calls, self.precision, self.budget = dim, crash_after, 0, "fp16", 100
        self.stats = {"texts": 0, "tokens": 0, "truncated": 0, "fallback_rows": 0, "oom_events": 0}

    def encode(self, texts, prefix=""):
        if self.crash_after is not None and self.calls >= self.crash_after:
            raise RuntimeError("runtime disconnected")
        self.calls += 1
        out = np.stack([np.random.default_rng(abs(hash(prefix + t)) % 2**32).standard_normal(self.dim) for t in texts])
        self.stats["texts"] += len(texts)
        return (out / np.linalg.norm(out, axis=1, keepdims=True)).astype(np.float32)

    def close(self):
        pass


def test_shards_resume_without_repeating_and_never_mix(tmp_path):
    texts = [f"text {i} " * (i % 7 + 1) for i in range(50)]
    plan = E.order_by_length([len(t) for t in texts])
    d = str(tmp_path / "store")
    st = E.ShardStore(d, 50, 8, 8, "fpA", log=lambda *a: None)
    with pytest.raises(RuntimeError):
        E.embed_store(st, texts, plan, lambda: FakeEncoder(crash_after=3), log=lambda *a: None)
    assert len(st.done()) == 3
    enc = FakeEncoder()
    E.embed_store(E.ShardStore(d, 50, 8, 8, "fpA", log=lambda *a: None), texts, plan, lambda: enc, log=lambda *a: None)
    assert enc.calls == 4                                    # 7 shards, 3 saved before the crash
    st = E.ShardStore(d, 50, 8, 8, "fpA", log=lambda *a: None)
    X = st.load(plan).astype(np.float32)
    ref = FakeEncoder().encode(texts)
    assert np.abs(X - ref).max() < 1e-3                      # row order restored, float16 storage
    made = []
    E.embed_store(st, texts, plan, lambda: made.append(1), log=lambda *a: None)
    assert not made                                          # nothing left: the model is not even loaded
    # a cut-off shard file is redone; a line cut by a disconnect does not break the manifest
    with open(st.path(2), "r+b") as f:
        f.truncate(100)
    with open(st.manifest, "a") as f:
        f.write('{"shard": 99, "fingerp')
    st = E.ShardStore(d, 50, 8, 8, "fpA", log=lambda *a: None)
    assert 2 not in st.done() and len(st.done()) == 6
    enc = FakeEncoder()
    E.embed_store(st, texts, plan, lambda: enc, log=lambda *a: None)
    assert enc.calls == 1 and np.abs(st.load(plan).astype(np.float32) - ref).max() < 1e-3
    # another recipe or other texts: the old store is moved aside, never mixed
    st2 = E.ShardStore(d, 50, 8, 8, "fpB", log=lambda *a: None)
    assert st2.done() == {} and any(n.startswith("store.stale-") for n in os.listdir(tmp_path))


def test_altered_shard_content_is_detected(tmp_path):
    texts = [f"t{i}" for i in range(20)]
    plan = E.order_by_length([len(t) for t in texts])
    st = E.ShardStore(str(tmp_path / "s"), 20, 8, 8, "fp", log=lambda *a: None)
    E.embed_store(st, texts, plan, lambda: FakeEncoder(), log=lambda *a: None)
    a = np.load(st.path(1))
    a[0, 0] += 1
    np.save(st.path(1), a)
    with pytest.raises(ValueError, match="differs"):
        st.load(plan)


# ---------------------------------------------------------------------------------- the whole stage (generated data)
CPU = {"device": "cpu", "name": "cpu", "memory_gb": 0.0, "bf16_native": False, "capability": None}


@pytest.fixture
def results(tmp_path, monkeypatch):
    """Stage tests in a temporary results folder, on the CPU on every runtime (so they test the same thing
    everywhere); the GPU path of the whole stage has its own test below."""
    monkeypatch.setattr(S, "RESULTS", str(tmp_path / "results"))
    monkeypatch.setattr(S, "FIGS", str(tmp_path / "results" / "figures"))
    monkeypatch.setattr(E, "device_info", lambda: dict(CPU))
    return tmp_path / "results"


def _manifest_lines(results):
    out = {}
    for k in E.ORDER:
        for part in ("queries", "memory"):
            p = results / "a3_synthetic" / "emb" / k / part / "manifest.jsonl"
            out[(k, part)] = sum(1 for _ in open(p)) if p.exists() else 0
    return out


def test_synthetic_stage_passes_and_a_rerun_repeats_nothing(results, capsys):
    assert S.run(synthetic=True, log=lambda *a: None) == 0
    out = capsys.readouterr().out
    assert "ALL CHECKS PASS" in out
    rep = json.load(open(results / "a3_synthetic" / "report.json"))
    assert rep["all_pass"] and set(rep["models"]) == set(E.ORDER)
    assert os.path.exists(results / "figures" / "a3_synthetic_overview.png")
    n1 = _manifest_lines(results)
    assert all(v > 0 for v in n1.values())
    p1 = S.progress_count(True)
    assert S.run(synthetic=True, log=lambda *a: None) == 0
    assert _manifest_lines(results) == n1 and S.progress_count(True) == p1
    s = S.status(True)
    assert s["corpus_ready"] and s["report"] == "ALL CHECKS PASS"
    assert all(m["final"] and m["precision"] == "fp32" for m in s["models"].values())


def test_a_crash_during_embedding_resumes_where_it_stopped(results, monkeypatch):
    real, n = E.HFEncoder.encode, {"calls": 0}

    def flaky(self, texts, prefix=""):
        n["calls"] += 1
        if n["calls"] == 12:
            raise RuntimeError("runtime disconnected")
        return real(self, texts, prefix)

    monkeypatch.setattr(E.HFEncoder, "encode", flaky)
    with pytest.raises(RuntimeError):
        S.run(synthetic=True, log=lambda *a: None)
    p_mid = S.progress_count(True)
    assert p_mid > 0
    monkeypatch.setattr(E.HFEncoder, "encode", real)
    assert S.run(synthetic=True, log=lambda *a: None) == 0
    assert S.progress_count(True) > p_mid
    for (k, part), lines in _manifest_lines(results).items():  # every shard written exactly once
        st = json.load(open(results / "a3_synthetic" / "emb" / k / part / "state.json"))
        assert lines == -(-st["n"] // st["shard"])


def test_a_failing_corpus_check_blocks_the_embeddings(results, monkeypatch):
    monkeypatch.setattr(D, "corpus_checks", lambda meta: [{"check": "x", "pass": False, "detail": "forced"}])
    assert S.run(synthetic=True, log=lambda *a: None) == 1
    assert not os.path.exists(results / "a3_synthetic" / "emb")


def test_a_reference_mismatch_stops_that_model(results, monkeypatch):
    monkeypatch.setattr(E, "reference_embed", lambda spec, tok, model, texts, device, prefix="":
                        np.random.default_rng(0).standard_normal((len(texts), spec.dim)))
    assert S.run(synthetic=True, models=["qwen3-0.6b"], log=lambda *a: None) == 1
    ms = json.load(open(results / "a3_synthetic" / "emb" / "qwen3-0.6b" / "model.json"))
    assert not ms["reference"]["pass"] and "precision" not in ms
    assert not os.path.exists(results / "a3_synthetic" / "emb" / "qwen3-0.6b" / "memory")


def test_embeddings_in_a_precision_this_gpu_cannot_run_stop_with_advice(results, monkeypatch):
    assert S.run(synthetic=True, models=["gte-modernbert"], corpus_only=False, log=lambda *a: None) == 0
    p = results / "a3_synthetic" / "emb" / "gte-modernbert" / "model.json"
    ms = json.load(open(p))
    ms["precision"]["precision"] = "bf16"
    json.dump(ms, open(p, "w"))
    with pytest.raises(SystemExit, match="L4 or A100"):
        S.run(synthetic=True, models=["gte-modernbert"], log=lambda *a: None)


@requires_cuda
def test_synthetic_stage_on_this_gpu(tmp_path, monkeypatch, capsys):
    """The whole stage on this GPU (generated data, tiny models): precision chosen against float32 and runnable here,
    every shard in that precision, all checks pass, a rerun repeats nothing."""
    monkeypatch.setattr(S, "RESULTS", str(tmp_path / "results"))
    monkeypatch.setattr(S, "FIGS", str(tmp_path / "results" / "figures"))
    assert S.run(synthetic=True, log=lambda *a: None) == 0
    assert "ALL CHECKS PASS" in capsys.readouterr().out
    rep = json.load(open(tmp_path / "results" / "a3_synthetic" / "report.json"))
    dev = E.device_info()
    for k, ms in rep["models"].items():
        p = ms["precision"]["precision"]
        assert p in E.candidates(dev) + ["fp32"] and E.runnable(p, dev), (k, p)
        assert ms["final"]["memory"]["precisions"] == [p] == ms["final"]["queries"]["precisions"]
        assert ms["precision"]["gpu"] == dev["name"]
    n1 = _manifest_lines(tmp_path / "results")
    assert S.run(synthetic=True, log=lambda *a: None) == 0 and _manifest_lines(tmp_path / "results") == n1


@requires_cuda
def test_cuda_float16_path_on_this_gpu(tiny):
    for key, sp in tiny["specs"].items():
        ref = E.HFEncoder(sp, "cuda", "fp32", budget=2000, log=lambda *a: None).encode(tiny["texts"])
        enc = E.HFEncoder(sp, "cuda", "fp16", budget=2000, log=lambda *a: None)
        got = enc.encode(tiny["texts"])
        ag = E.agreement(ref, got)
        assert ag["finite"] and ag["min"] > 0.999, (key, ag)
        enc.close()
