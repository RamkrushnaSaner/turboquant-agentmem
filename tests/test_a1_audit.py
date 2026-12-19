"""AgentMem A1 / A1b gate — the SWE-smith reader and the data audit, offline (generated Parquet files with the real
schemas).

Checked: pinned revisions and file names; instance ids, task repositories and patch file lists parsed as defined;
message parsing for structured tool calls and plain-text formats (thought, action, observation; demonstration turns
skipped; observations before the first action ignored; unreadable lists rejected, never guessed); the task text
inside <pr_description>; per-file audit records, a seeded reservoir and parsed examples; the label count on a case
with known answers; the overlap of splits; the checks pass on good data and fail on unparsable data or changed
files; a crash in the middle repeats only the unfinished file and the final report equals an uninterrupted run.
A1b: files an action opens with the editor (command-line, XML and JSON forms); repeated trajectory ids classified as
exact copies or different conversations, copies counted once; the label check fails when solved attempts do not
edit their bug files.
"""
import json
import os
import re

import pytest

pytest.importorskip("pyarrow")

from experiments import stage_a1_audit as A                                     # noqa: E402
from experiments import swesmith as sw                                          # noqa: E402
from experiments.checkpoint import read_json, write_json_atomic                 # noqa: E402


# ---------------------------------------------------------------------------------- pinned data
def test_pinned_revisions_and_files():
    assert re.fullmatch(r"[0-9a-f]{40}", sw.TRAJ_REV) and re.fullmatch(r"[0-9a-f]{40}", sw.TASK_REV)
    assert sw.TRAJ_SPLITS == ("tool", "xml", "ticks", "train")
    assert sum(len(v) for v in sw.TRAJ_FILES.values()) == 32 and len(sw.TASK_FILES) == 11
    assert sw.TRAJ_FILES["tool"][0] == "data/tool-00000-of-00008.parquet"
    assert sw.TASK_FILES[-1] == "data/train-00010-of-00011.parquet"
    assert set(sw.TASK_COLUMNS) == {"instance_id", "repo", "patch", "problem_statement"}   # never the huge test lists


# ---------------------------------------------------------------------------------- identifiers and patches
def test_instance_ids_and_repositories():
    p = sw.parse_instance_id("django-money__django-money.835c1ab8.func_pm_ctrl_shuffle__viqnyl9u")
    assert p == {"repo": "django-money__django-money", "commit": "835c1ab8",
                 "variant": "func_pm_ctrl_shuffle__viqnyl9u", "bug_type": "func_pm_ctrl_shuffle"}
    assert sw.parse_instance_id("a.b__c.d.0a1b2c3d.lm_rewrite__x1")["repo"] == "a.b__c.d"         # dots in a name
    assert sw.parse_instance_id("oauthlib__oauthlib.1fd52536.combine_file__09vlzwgc")["bug_type"] == "combine_file"
    assert sw.parse_instance_id("not-an-id")["repo"] is None and sw.parse_instance_id(None)["repo"] is None
    assert sw.repo_of_task("swesmith/oauthlib__oauthlib.1fd52536") == "oauthlib__oauthlib"
    assert sw.repo_of_task("swesmith/odd_name") == "odd_name" and sw.repo_of_task(None) is None


def test_patch_files():
    two = ("diff --git a/src/a.py b/src/a.py\n--- a/src/a.py\n+++ b/src/a.py\n@@ -1 +1 @@\n-x\n+y\n"
           "diff --git a/lib/b.py b/lib/b.py\n--- a/lib/b.py\n+++ b/lib/b.py\n")
    assert sw.patch_files(two) == ["lib/b.py", "src/a.py"]
    assert sw.patch_files("diff --git a/new.py b/new.py\nnew file mode 100644\n--- /dev/null\n+++ b/new.py\n") == ["new.py"]
    assert sw.patch_files("diff --git a/old.py b/old.py\ndeleted file mode 100644\n--- a/old.py\n+++ /dev/null\n") == ["old.py"]
    assert sw.patch_files("--- a/x/y.py\n+++ b/x/y.py\n@@ -1 +1 @@\n") == ["x/y.py"]                  # no git header
    assert sw.patch_files("") == [] and sw.patch_files(None) == []


# ---------------------------------------------------------------------------------- messages
def test_content_and_task_text():
    assert sw.content_text("abc") == "abc" and sw.content_text(None) == ""
    assert sw.content_text([{"type": "text", "text": "a"}, {"type": "image", "url": "u"}, {"type": "text", "text": "b"}]) == "a\nb"
    assert sw.content_text({"text": "z"}) == "z"
    with pytest.raises(sw.ParseError):
        sw.content_text(42)
    assert sw.task_text("<uploaded_files>/t</uploaded_files>\n<pr_description>\n Fix it \n</pr_description> more") == "Fix it"
    assert sw.task_text("plain task") == "plain task"


def tool_conversation():
    return [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": [{"type": "text", "text": "<pr_description>Bug X</pr_description>"}]},
        {"role": "user", "content": "extra instructions before the first action"},
        {"role": "assistant", "content": "I will look.", "thought": "look at a.py", "action": "",
         "tool_calls": [{"id": "1", "type": "function", "function": {"name": "bash", "arguments": "{\"command\": \"cat a.py\"}"}}]},
        {"role": "tool", "content": [{"type": "text", "text": "line 1"}], "tool_call_ids": ["1"]},
        {"role": "tool", "content": [{"type": "text", "text": "line 2"}], "tool_call_ids": ["1"]},
        {"role": "assistant", "content": "Edit now.", "thought": "", "action": "str_replace a.py",
         "tool_calls": [{"id": "2", "type": "function", "function": {"name": "edit", "arguments": "{}"}}]},
        {"role": "tool", "content": "ok"},
    ]


def test_parse_steps_structured_tool_calls():
    p = sw.parse_steps(json.dumps(tool_conversation()))
    assert p["format"] == "tool_calls" and sw.task_text(p["task"]) == "Bug X" and len(p["steps"]) == 2
    assert p["steps"][0] == {"thought": "look at a.py", "action": 'bash {"command": "cat a.py"}',
                             "observation": "line 1\nline 2"}
    assert p["steps"][1] == {"thought": "Edit now.", "action": "str_replace a.py", "observation": "ok"}
    assert p["n_messages"] == 8 and p["demo_messages"] == 0


def test_parse_steps_text_format_and_demonstrations():
    msgs = [{"role": "system", "content": "sys"},
            {"role": "user", "content": "demo task", "is_demo": True},
            {"role": "assistant", "content": "demo action", "is_demo": True},
            {"role": "user", "content": "<pr_description>Real bug</pr_description>"},
            {"role": "assistant", "content": "THOUGHT: check\n```\nls\n```"},
            {"role": "user", "content": "OBSERVATION: a.py"}]
    p = sw.parse_steps(msgs)
    assert p["format"] == "text" and sw.task_text(p["task"]) == "Real bug" and p["demo_messages"] == 2
    assert p["steps"] == [{"thought": "", "action": "THOUGHT: check\n```\nls\n```", "observation": "OBSERVATION: a.py"}]


@pytest.mark.parametrize("bad, msg", [("{not json", "not valid JSON"), (json.dumps({"a": 1}), "not a list"),
                                      (json.dumps([{"role": "assistant", "content": "x"}]), "no task"),
                                      (json.dumps([{"role": "user", "content": "t"}, {"role": "robot"}]), "unknown role")])
def test_unreadable_conversations_are_rejected(bad, msg):
    with pytest.raises(sw.ParseError, match=msg):
        sw.parse_steps(bad)


@pytest.mark.parametrize("action, edited, viewed", [
    ("str_replace_editor view /testbed/djmoney/forms/widgets.py", set(), {"djmoney/forms/widgets.py"}),
    ("str_replace_editor str_replace /testbed/a/b.py   --old_str x --new_str y", {"a/b.py"}, set()),
    ("Fix.\n<function=str_replace_editor>\n<parameter=command>str_replace</parameter>\n"
     "<parameter=path>/testbed/channels/security/websocket.py</parameter>\n</function>",
     {"channels/security/websocket.py"}, set()),
    ("<function=str_replace_editor>\n<parameter=path>/testbed/x.py</parameter>\n<parameter=command>view</parameter>",
     set(), {"x.py"}),                                                                    # order swapped, no close tag
    ("```\nstr_replace_editor create /testbed/reproduce.py --file_text 'x'\n```", {"reproduce.py"}, set()),
    ('str_replace_editor {"command": "insert", "path": "/testbed/a/c.py", "insert_line": 3}', {"a/c.py"}, set()),
    ("sed -i 's/a/b/' /testbed/a/b.py", set(), set()),                                     # shell edits: not seen
    ("", set(), set()),
])
def test_files_an_action_opens(action, edited, viewed):
    assert sw.action_files(action) == {"edited": edited, "viewed": viewed}


def test_repeated_ids_are_classified_and_copies_counted_once():
    rows = [{"traj_id": "a", "content_sha": "1", "file": "f", "row": 0},
            {"traj_id": "a", "content_sha": "1", "file": "f", "row": 1},                  # exact copy
            {"traj_id": "b", "content_sha": "2", "file": "f", "row": 2},
            {"traj_id": "b", "content_sha": "3", "file": "f", "row": 3},                  # same id, other conversation
            {"traj_id": "c", "content_sha": "4", "file": "f", "row": 4}]
    assert A.classify_repeats(rows) == {"repeated_ids": 2, "repeated_ids_identical": 1, "repeated_ids_different": 1,
                                        "extra_rows": 2}
    assert [r["row"] for r in A.unique_conversations(rows)] == [0, 2, 3, 4]


# ---------------------------------------------------------------------------------- audit pieces
@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("swesmith"))
    traj, task = A.make_synthetic(d)
    tasks, counts = A.read_tasks([task[f] for f in sw.TASK_FILES])
    return traj, task, tasks, counts


def test_task_table(synth):
    _, task, tasks, counts = synth
    assert counts["rows"] == 18 == len(tasks) and counts["duplicate_ids"] == 0 and sum(counts["rows_per_file"]) == 18
    t = tasks["alpha__alpha.1a2b3c4d.func_pm_ctrl_shuffle__00000000"]
    assert t["repo"] == "alpha__alpha" and t["files"] == ["src/a.py"] and t["ps_head"].startswith("Bug 0 in alpha__alpha")


def test_audit_file_records_sample_and_examples(synth, monkeypatch):
    traj, _, tasks, _ = synth
    f = sw.TRAJ_FILES["tool"][0]
    a, b = A.audit_file(traj[f], "tool", f, tasks, 1), A.audit_file(traj[f], "tool", f, tasks, 1)
    assert a == b and a["rows"] == sw.num_rows(traj[f]) == len(a["records"])
    assert all(r["parse_ok"] and r["format"] == "tool_calls" and r["task_matches"] for r in a["records"])
    assert a["steps_seen"] == sum(r["n_steps"] for r in a["records"]) and len(a["sample"]) == a["steps_seen"]
    assert len(a["examples"]) == min(2, a["rows"]) and a["examples"][0]["steps"][0]["action"].startswith("str_replace_editor view /testbed/")
    monkeypatch.setattr(A, "SAMPLE_PER_FILE", 3)
    c, d = A.audit_file(traj[f], "tool", f, tasks, 1), A.audit_file(traj[f], "tool", f, tasks, 2)
    assert len(c["sample"]) == 3 and c["sample"] == A.audit_file(traj[f], "tool", f, tasks, 1)["sample"]
    assert c["steps_seen"] == d["steps_seen"]


def test_label_count_on_a_known_case():
    tasks = {"r1.t1": {"repo": "r1", "files": ["a.py"], "patch_sha": "p1"},
             "r1.t2": {"repo": "r1", "files": ["a.py", "b.py"], "patch_sha": "p2"},
             "r1.t3": {"repo": "r1", "files": ["c.py"], "patch_sha": "p3"},
             "r1.t4": {"repo": "r1", "files": ["b.py"], "patch_sha": "p2"},           # identical patch to t2
             "r2.t5": {"repo": "r2", "files": ["a.py"], "patch_sha": "p5"},           # same file name, other repo
             "r1.t6": {"repo": "r1", "files": ["a.py"], "patch_sha": "p6"}}           # never solved
    recs = [{"instance_id": i, "resolved": i != "r1.t6", "parse_ok": True, "in_tasks": True} for i in tasks]
    L = A.label_feasibility(recs, tasks)
    # t1 ↔ {t2}; t2 ↔ {t1, t4}; t3 ↔ {}; t4 ↔ {t2}; t5 ↔ {} (other repo); t6 not solved
    assert L["tasks"] == 5 and L["repos"] == 2 and L["with_relevant"] == pytest.approx(3 / 5)
    assert L["relevant"]["max"] == 2 and L["tasks_with_identical_patch_relevant"] == 2
    assert L["share_given_same_repo"] == pytest.approx((1 / 3 + 2 / 3 + 0 + 1 / 3) / 4)


# ---------------------------------------------------------------------------------- the whole run
@pytest.fixture
def results(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "RESULTS", str(tmp_path / "results"))
    monkeypatch.setattr(A, "FIGS", str(tmp_path / "results" / "figures"))
    return tmp_path


def comparable(rep):
    return {k: rep[k] for k in ("splits", "overlap", "label", "tasks", "lengths", "examples")}


def test_full_synthetic_run_passes_and_reports_known_overlaps(results):
    rep = A.run(synthetic=True, log=lambda *a: None)
    assert rep["all_pass"], [c for c in rep["checks"] if not c["pass"]]
    assert rep["splits"]["tool"]["formats"] == {"tool_calls": 23} and rep["splits"]["xml"]["formats"] == {"text": 18}
    x = rep["splits"]["xml"]
    assert x["rows"] == 19 and x["distinct_conversations"] == 18 and x["repeated_ids_identical"] == 1
    assert x["steps_total"] == rep["splits"]["ticks"]["steps_total"]                    # the copy is not counted twice
    assert x["edited_task_file_resolved"] == 1.0 and x["edited_task_file_unresolved"] == 0.0
    assert rep["identical_conversations"]["train|xml"]["share_of_train"] == 1.0          # train rows are xml rows
    assert rep["overlap"]["tool|xml"]["shared_instances"] == 18 and rep["overlap"]["tool|train"]["shared_instances"] == 6
    assert rep["splits"]["tool"]["resolved_patch_empty"] > 0                     # generated empty patches are seen
    figs = A.make_figures(rep, A.paths(True)["partials"], A.paths(True)["fig"])
    assert all(os.path.exists(f) for f in figs)


def test_a_crash_repeats_only_the_unfinished_file(results, monkeypatch):
    ref = A.run(synthetic=True, log=lambda *a: None)
    import shutil
    shutil.rmtree(A.paths(True)["dir"])
    real, calls = A.audit_file, []

    def crashing(*a, **k):
        calls.append(a[2])
        if len(calls) == 6:
            raise KeyboardInterrupt("runtime disconnected")
        return real(*a, **k)

    monkeypatch.setattr(A, "audit_file", crashing)
    with pytest.raises(KeyboardInterrupt):
        A.run(synthetic=True, log=lambda *a: None)
    assert A.status(True)["files_done"] == 5
    calls.clear()
    monkeypatch.setattr(A, "audit_file", lambda *a, **k: (calls.append(a[2]), real(*a, **k))[1])
    msgs = []
    rep = A.run(synthetic=True, log=msgs.append)
    assert len(calls) == 32 - 5 and sum("done earlier (kept)" in m for m in msgs) == 5
    assert comparable(rep) == comparable(ref) and rep["all_pass"] and rep["sessions"] == 2


def test_a_changed_data_file_fails_its_check(results):
    A.run(synthetic=True, log=lambda *a: None)
    st = read_json(A.paths(True)["state"])
    k = next(iter(st["sha"]))
    st["sha"][k] = "0" * 64                                                         # as if the file had changed
    write_json_atomic(A.paths(True)["state"], st)
    rep = A.run(synthetic=True, log=lambda *a: None)                                # same code version
    assert {c["check"] for c in rep["checks"] if not c["pass"]} == {
        "data files identical to those audited in earlier sessions"}


def test_unreadable_conversations_fail_their_check(results, monkeypatch):
    real = sw.parse_steps
    n = {"i": 0}

    def flaky(m):
        n["i"] += 1
        if n["i"] % 10 == 0:
            raise sw.ParseError("simulated unreadable conversation")
        return real(m)

    monkeypatch.setattr(sw, "parse_steps", flaky)
    rep = A.run(synthetic=True, log=lambda *a: None)
    assert {c["check"] for c in rep["checks"] if not c["pass"]} == {"conversations split into steps (every split)"}
    assert any("simulated" in e for v in rep["splits"].values() for e in v["parse_errors"])


def test_label_check_fails_when_solved_attempts_do_not_edit_their_bug_files(results, monkeypatch):
    monkeypatch.setattr(sw, "action_files", lambda a: {"edited": {"elsewhere.py"}, "viewed": set()})
    rep = A.run(synthetic=True, log=lambda *a: None)
    assert {c["check"] for c in rep["checks"] if not c["pass"]} == {
        "solved attempts edit a file of their task's bug patch (label check, M2)"}


def test_hashes_survive_a_code_change_for_real_data_only(results, monkeypatch):
    A.run(synthetic=True, log=lambda *a: None)
    st = read_json(A.paths(True)["state"])
    k = next(iter(st["sha"]))
    st["sha"][k] = "0" * 64                                  # an older generator's file
    write_json_atomic(A.paths(True)["state"], st)
    monkeypatch.setattr(A, "code_version", lambda: "new-generator")
    rep = A.run(synthetic=True, log=lambda *a: None)
    assert rep["all_pass"]                                    # generated data: compared within one version only
    import inspect
    assert 'st.get("sha", {})' in inspect.getsource(A._run)   # real data: hashes carried across versions


def test_status_and_progress(results):
    assert A.status(True)["files_done"] == 0 and A.status(True)["report"] == "to do"
    A.main(["--synthetic"])
    s = A.status(True)
    assert s["files_done"] == 32 and s["report"] == "ALL CHECKS PASS" and A.progress_count(True) == 32
    A.print_status(s)
