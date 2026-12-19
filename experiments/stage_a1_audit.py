"""AgentMem Phase 1 · A1 — audit of the SWE-smith data before any experiment is designed on it.

Reads every pinned file of SWE-smith-trajectories (4 splits × 8 files) and SWE-smith (11 files) and answers:
  1. Can every agent conversation be split into steps?             (parse rate — a gate)
  2. How much do the splits repeat the same tasks?                  (instance overlap between splits)
  3. Can every attempt be joined to its task, and does its task text match the task's bug report?
  4. For a new bug, how often does a useful past fix exist?        (label feasibility: other resolved tasks in the
     same repository whose bug-introducing patch touches a shared file)
  5. How long are steps and bug reports?                            (for the embedding models' input limits)
  6. How often is the agent's own patch empty, or about other files? (why labels come from the task dataset)
A1b (after the first run found 4,510 repeated trajectory ids and agent patches that are mostly about other files):
  7. Are repeated trajectory ids exact copies? Is one split a copy of another?    (content hash per conversation)
  8. Do solved attempts edit the files of their task's bug patch?                  (validates the label — a gate)
  9. Which steps touch those files? Do attempts of one task share one bug report?  (step-level label, queries)
No GPU. Each data file's results are saved the moment the file is done (results/a1/partials/); a new run reuses
them under the same code version and data revision, so a disconnect repeats at most one file.

    python -m experiments.stage_a1_audit              # the real data (downloads ≈ 9 GB to local disk)
    python -m experiments.stage_a1_audit --synthetic  # offline pipeline check on generated files (NOT a result)
    python -m experiments.stage_a1_audit --status     # what is done (reads saved files only)
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import random
import sys
import time

import numpy as np

from . import swesmith as sw
from .checkpoint import RunLock, read_json, write_json_atomic

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
FIGS = os.path.join(RESULTS, "figures")
SAMPLE_PER_FILE = 4000          # step-length samples kept per data file (seeded reservoir)
SEED = 20261211
HEAD = 200                      # characters of the normalised bug report used to match task texts


def code_version() -> str:
    h = hashlib.sha256()
    for rel in ("experiments/swesmith.py", "experiments/stage_a1_audit.py"):
        with open(os.path.join(ROOT, rel), "rb") as f:
            h.update(f.read())
    h.update(f"{sw.TRAJ_REV}{sw.TASK_REV}".encode())
    return h.hexdigest()[:16]


def paths(synthetic: bool) -> dict:
    d = os.path.join(RESULTS, "a1_synthetic" if synthetic else "a1")
    return {"dir": d, "partials": os.path.join(d, "partials"), "state": os.path.join(d, "state.json"),
            "tasks": os.path.join(d, "tasks.jsonl"), "report": os.path.join(d, "report.json"),
            "fig": "a1" + ("_synthetic" if synthetic else "")}


def norm(s: str) -> str:
    return " ".join((s or "").split())


# ---------------------------------------------------------------------------------- step A: the task table
def read_tasks(files: list) -> tuple[dict, dict]:
    """instance_id → {repo, files, ps_head, ps_len, patch_sha}; plus counts (rows, rows per file, duplicate ids)."""
    tasks, rows, dup, per_file = {}, 0, 0, []
    for path in files:
        n0 = rows
        for r in sw.iter_rows(path, sw.TASK_COLUMNS):
            rows += 1
            iid = r["instance_id"]
            if iid in tasks:
                dup += 1
                continue
            ps = norm(r.get("problem_statement"))
            tasks[iid] = {"repo": sw.repo_of_task(r.get("repo")) or sw.parse_instance_id(iid)["repo"],
                          "files": sw.patch_files(r.get("patch")), "ps_head": ps[:HEAD], "ps_len": len(ps),
                          "patch_sha": hashlib.sha1((r.get("patch") or "").encode()).hexdigest()[:16]}
        per_file.append(rows - n0)
    return tasks, {"rows": rows, "duplicate_ids": dup, "rows_per_file": per_file}


# ---------------------------------------------------------------------------------- step B: one trajectory file
EXAMPLES = 2            # parsed trajectories kept per file for inspection by eye (first steps, truncated)
CUT = 300


def _example(r: dict, p: dict) -> dict:
    cut = lambda x: x if len(x) <= CUT else x[:CUT] + f" … [{len(x) - CUT} more chars]"
    return {"traj_id": r.get("traj_id"), "resolved": bool(r.get("resolved")), "format": p["format"],
            "n_steps": len(p["steps"]), "task": cut(sw.task_text(p["task"])),
            "steps": [{k: cut(v) for k, v in s.items()} for s in p["steps"][:3]],
            "last_step": {k: cut(v) for k, v in p["steps"][-1].items()} if p["steps"] else None}


def audit_file(path: str, split: str, fname: str, tasks: dict, seed: int) -> dict:
    """Per-trajectory records, a seeded reservoir of step lengths, and two parsed examples for one Parquet file."""
    rng = random.Random(f"{seed}:{split}:{fname}")
    records, sample, seen, examples = [], [], 0, []
    for i, r in enumerate(sw.iter_rows(path, sw.TRAJ_COLUMNS, batch_size=64)):
        iid = r.get("instance_id")
        t = tasks.get(iid)
        tfiles = set(t["files"]) if t else set()
        own = sw.patch_files(r.get("patch"))
        raw = r.get("messages")
        rec = {"split": split, "file": fname, "row": i, "instance_id": iid, "traj_id": r.get("traj_id"),
               "content_sha": hashlib.sha1((raw if isinstance(raw, str) else json.dumps(raw)).encode()).hexdigest()[:16],
               "resolved": bool(r.get("resolved")), "model": r.get("model"), "in_tasks": t is not None,
               "patch_empty": not (r.get("patch") or "").strip(), "patch_files": own,
               "patch_overlaps_task": (bool(set(own) & tfiles) if own and t else None)}
        try:
            p = sw.parse_steps(r.get("messages"))
        except sw.ParseError as e:
            rec.update(parse_ok=False, error=str(e)[:200], n_steps=0)
            records.append(rec)
            continue
        if len(examples) < EXAMPLES:
            examples.append(_example(r, p))
        task = norm(sw.task_text(p["task"]))
        edited, viewed, on_task = set(), set(), 0
        for s in p["steps"]:
            f = sw.action_files(s["action"])
            edited |= f["edited"]
            viewed |= f["viewed"]
            on_task += bool(tfiles and ((f["edited"] | f["viewed"]) & tfiles or any(x in s["action"] for x in tfiles)))
        rec.update(parse_ok=True, format=p["format"], n_messages=p["n_messages"], n_steps=len(p["steps"]),
                   demo_messages=p["demo_messages"],
                   task_chars=len(task), task_sha=hashlib.sha1(task.encode()).hexdigest()[:12],
                   task_matches=(t["ps_head"] in task if t and t["ps_head"] else None),
                   edited_files=sorted(edited)[:30], n_edited=len(edited),
                   edited_task_file=(bool(edited & tfiles) if t else None),
                   viewed_task_file=(bool((viewed | edited) & tfiles) if t else None),
                   steps_on_task_files=on_task,
                   patch_vs_own_edits=(bool(set(own) & edited) if own and edited else None),
                   step_chars_total=0)
        for s in p["steps"]:
            a, o, th = len(s["action"]), len(s["observation"]), len(s["thought"])
            rec["step_chars_total"] += a + o + th
            seen += 1
            item = (th, a, o)
            if len(sample) < SAMPLE_PER_FILE:
                sample.append(item)
            else:
                j = rng.randrange(seen)
                if j < SAMPLE_PER_FILE:
                    sample[j] = item
        records.append(rec)
    return {"records": records, "sample": sample, "rows": len(records), "steps_seen": seen, "examples": examples}


# ---------------------------------------------------------------------------------- step C: aggregation
def q(v, qs=(0.5, 0.9, 0.99)) -> dict:
    v = np.asarray(v, dtype=float)
    if v.size == 0:
        return {"n": 0}
    return {"n": int(v.size), "mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()),
            **{f"p{int(x * 100)}": float(np.quantile(v, x)) for x in qs}}


def label_feasibility(recs: list, tasks: dict) -> dict:
    """For each task with ≥ 1 resolved, parsed attempt: how many OTHER such tasks are in the same repository and
    touch a shared file (bug-introducing patch) — the candidate 'useful past fix' label."""
    ok = {r["instance_id"] for r in recs if r["resolved"] and r["parse_ok"] and r["in_tasks"]}
    by_repo = collections.defaultdict(list)
    for iid in ok:
        by_repo[tasks[iid]["repo"]].append(iid)
    rel, same_repo, identical, share_rate = [], [], 0, []
    for repo, iids in by_repo.items():
        by_file = collections.defaultdict(set)
        for iid in iids:
            for f in tasks[iid]["files"]:
                by_file[f].add(iid)
        for iid in iids:
            r = set().union(*(by_file[f] for f in tasks[iid]["files"])) - {iid} if tasks[iid]["files"] else set()
            rel.append(len(r))
            same_repo.append(len(iids) - 1)
            if len(iids) > 1:
                share_rate.append(len(r) / (len(iids) - 1))
            identical += any(tasks[j]["patch_sha"] == tasks[iid]["patch_sha"] for j in r)
    rel = np.asarray(rel)
    return {"tasks": len(ok), "repos": len(by_repo),
            "with_relevant": float((rel >= 1).mean()) if rel.size else float("nan"),
            "with_relevant_3": float((rel >= 3).mean()) if rel.size else float("nan"),
            "relevant": q(rel), "same_repo_others": q(same_repo),
            "share_given_same_repo": float(np.mean(share_rate)) if share_rate else float("nan"),
            "tasks_with_identical_patch_relevant": int(identical),
            "no_files": int(sum(1 for i in ok if not tasks[i]["files"]))}


def classify_repeats(rows: list) -> dict:
    """Trajectory ids that occur more than once: exact copies (one conversation) or different conversations."""
    by_id = collections.defaultdict(set)
    count = collections.Counter(r["traj_id"] for r in rows)
    for r in rows:
        by_id[r["traj_id"]].add(r.get("content_sha"))
    rep = {k: by_id[k] for k, c in count.items() if c > 1}
    return {"repeated_ids": len(rep), "repeated_ids_identical": sum(1 for v in rep.values() if len(v) == 1),
            "repeated_ids_different": sum(1 for v in rep.values() if len(v) > 1),
            "extra_rows": len(rows) - len(count)}


def unique_conversations(rows: list) -> list:
    """First row of each distinct conversation (exact copies counted once)."""
    seen, out = set(), []
    for r in rows:
        k = r.get("content_sha") or (r["traj_id"], r["file"], r["row"])
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def aggregate(parts: dict, tasks: dict, task_counts: dict, meta: dict) -> dict:
    recs = [r for p in parts.values() for r in p["records"]]
    splits = sorted({r["split"] for r in recs}, key=lambda s: sw.TRAJ_SPLITS.index(s) if s in sw.TRAJ_SPLITS else 9)
    out = {"splits": {}, "overlap": {}, "label": {}, "tasks": {}, "lengths": {}}
    inst = {}
    for s in splits:
        rs_all = [r for r in recs if r["split"] == s]
        rs = unique_conversations(rs_all)                  # every statistic below counts a conversation once
        ok = [r for r in rs if r["parse_ok"]]
        res = [r for r in ok if r["resolved"]]
        per_inst = collections.Counter(r["instance_id"] for r in rs)
        inst[s] = set(per_inst)
        tm = [r["task_matches"] for r in ok if r.get("task_matches") is not None]
        nonempty = [r for r in res if not r["patch_empty"] and r["in_tasks"]]
        ov = [r["patch_overlaps_task"] for r in nonempty if r["patch_overlaps_task"] is not None]
        reps = classify_repeats(rs_all)
        tasks_text = collections.defaultdict(set)
        for r in ok:
            tasks_text[r["instance_id"]].add(r.get("task_sha"))
        multi = [i for i, c in collections.Counter(r["instance_id"] for r in ok).items() if c > 1]
        jr = [r for r in res if r["in_tasks"]]
        ju = [r for r in ok if r["in_tasks"] and not r["resolved"]]
        frac_steps = [r["steps_on_task_files"] / r["n_steps"] for r in jr if r["n_steps"]]
        pv = [r["patch_vs_own_edits"] for r in res if r.get("patch_vs_own_edits") is not None]
        out["splits"][s] = {
            "rows": len(rs_all), "trajectories": len({r["traj_id"] for r in rs_all}),
            "duplicate_traj_ids": reps["extra_rows"], "repeated_ids": reps["repeated_ids"],
            "repeated_ids_identical": reps["repeated_ids_identical"],
            "repeated_ids_different": reps["repeated_ids_different"],
            "distinct_conversations": len(rs),
            "edited_task_file_resolved": float(np.mean([r["edited_task_file"] for r in jr])) if jr else float("nan"),
            "edited_task_file_unresolved": float(np.mean([r["edited_task_file"] for r in ju])) if ju else float("nan"),
            "viewed_task_file_resolved": float(np.mean([r["viewed_task_file"] for r in jr])) if jr else float("nan"),
            "no_edits_resolved": float(np.mean([r["n_edited"] == 0 for r in jr])) if jr else float("nan"),
            "steps_on_task_files_resolved": q(frac_steps),
            "agent_patch_matches_own_edits": float(np.mean(pv)) if pv else float("nan"),
            "tasks_with_several_attempts": len(multi),
            "tasks_with_differing_bug_reports": sum(1 for i in multi if len(tasks_text[i]) > 1),
            "instances": len(per_inst), "attempts_per_instance": q(list(per_inst.values())),
            "resolved_rate": float(np.mean([r["resolved"] for r in rs])) if rs else float("nan"),
            "resolved_instances": len({r["instance_id"] for r in res}),
            "models": dict(collections.Counter(r["model"] for r in rs)),
            "parse_rate": len(ok) / len(rs) if rs else float("nan"),
            "parse_errors": dict(collections.Counter(r.get("error", "")[:60] for r in rs if not r["parse_ok"]).most_common(5)),
            "formats": dict(collections.Counter(r.get("format") for r in ok)),
            "zero_step": sum(1 for r in ok if r["n_steps"] == 0),
            "with_demo_messages": sum(1 for r in ok if r.get("demo_messages")),
            "steps": q([r["n_steps"] for r in ok]), "steps_total": int(sum(r["n_steps"] for r in ok)),
            "steps_resolved_total": int(sum(r["n_steps"] for r in res)),
            "joined_to_tasks": float(np.mean([r["in_tasks"] for r in rs])) if rs else float("nan"),
            "instance_id_parses": float(np.mean([sw.parse_instance_id(r["instance_id"])["repo"] is not None for r in rs])) if rs else float("nan"),
            "task_text_matches": float(np.mean(tm)) if tm else float("nan"),
            "resolved_patch_empty": float(np.mean([r["patch_empty"] for r in res])) if res else float("nan"),
            "resolved_patch_overlaps_task": float(np.mean(ov)) if ov else float("nan"),
            "resolved_patch_disjoint": float(np.mean([not x for x in ov])) if ov else float("nan"),
            "repos": len({tasks[r["instance_id"]]["repo"] for r in rs if r["in_tasks"]}),
        }
        out["label"][s] = label_feasibility(rs, tasks)
        sample = [x for (sp, _), p in parts.items() if sp == s for x in p["sample"]]
        if sample:
            a = np.asarray(sample, dtype=float)
            tot = a.sum(1)
            ta = a[:, 0] + a[:, 1]
            ta1k = ta + np.minimum(a[:, 2], 1000)
            out["lengths"][s] = {"step_chars": q(tot), "thought_chars": q(a[:, 0]), "action_chars": q(a[:, 1]),
                                 "thought_action_chars": q(ta), "thought_action_obs1000_chars": q(ta1k),
                                 "ta_obs1000_over_2000": float((ta1k > 2000).mean()),
                                 "ta_obs1000_over_4000": float((ta1k > 4000).mean()),
                                 "observation_chars": q(a[:, 2]), "over_2000": float((tot > 2000).mean()),
                                 "over_8000": float((tot > 8000).mean()),
                                 "task_chars": q([r["task_chars"] for r in ok])}
    for a in splits:
        for b in splits:
            if a < b:
                both = len(inst[a] & inst[b])
                out["overlap"][f"{a}|{b}"] = {"shared_instances": both, f"share_of_{a}": both / max(1, len(inst[a])),
                                              f"share_of_{b}": both / max(1, len(inst[b]))}
    shas = {s: {r.get("content_sha") for r in recs if r["split"] == s} for s in splits}
    out["identical_conversations"] = {f"{a}|{b}": {f"share_of_{a}": len(shas[a] & shas[b]) / max(1, len(shas[a])),
                                                   f"share_of_{b}": len(shas[a] & shas[b]) / max(1, len(shas[b]))}
                                      for a in splits for b in splits if a < b}
    ps = collections.Counter(t["ps_head"] for t in tasks.values() if t["ps_head"])
    pa = collections.Counter(t["patch_sha"] for t in tasks.values())
    out["tasks"] = {**task_counts, "instances": len(tasks), "repos": len({t["repo"] for t in tasks.values()}),
                    "empty_problem_statement": sum(1 for t in tasks.values() if not t["ps_head"]),
                    "duplicate_statement_groups": sum(1 for c in ps.values() if c > 1),
                    "tasks_in_duplicate_statements": sum(c for c in ps.values() if c > 1),
                    "duplicate_patch_groups": sum(1 for c in pa.values() if c > 1),
                    "files_per_task": q([len(t["files"]) for t in tasks.values()]),
                    "no_files": sum(1 for t in tasks.values() if not t["files"]),
                    "statement_chars": q([t["ps_len"] for t in tasks.values()])}
    out["examples"] = {s: next((p["examples"] for (sp, _), p in sorted(parts.items()) if sp == s and p.get("examples")), [])
                       for s in splits}
    out["meta"] = meta
    return out


def build_checks(rep: dict, meta: dict) -> list:
    checks = []

    def check(name, ours, ref, ok, note=""):
        checks.append({"check": name, "ours": ours, "expected": ref, "pass": bool(ok), "note": note})

    n_tr = meta["traj_files_expected"]
    check("every pinned trajectory file audited", f"{meta['traj_files_done']}/{n_tr}", f"{n_tr}", meta["traj_files_done"] == n_tr)
    check("every pinned task file read", f"{meta['task_files_done']}/{meta['task_files_expected']}",
          f"{meta['task_files_expected']}", meta["task_files_done"] == meta["task_files_expected"])
    bad = [f for f, (got, want) in meta["rows_vs_metadata"].items() if got != want]
    check("rows read = rows in each file's metadata", "all equal" if not bad else ", ".join(bad), "all equal", not bad)
    worst = min(v["parse_rate"] for v in rep["splits"].values())
    check("conversations split into steps (every split)", f"{worst:.5f}", "≥ 0.999", worst >= 0.999,
          "lowest split; failures are counted with their error, never guessed")
    dups = sum(v["duplicate_traj_ids"] for v in rep["splits"].values())
    diff = sum(v["repeated_ids_different"] for v in rep["splits"].values())
    check("repeated trajectory ids are exact copies (identical conversation)", f"{diff} ids with different content",
          "0", diff == 0, f"{dups} repeated rows in all; exact copies are counted once downstream (A1 first run: "
          f"'ids unique' failed with 4,510 — A1b)")
    worst = min(v["edited_task_file_resolved"] for v in rep["splits"].values())
    check("solved attempts edit a file of their task's bug patch (label check, M2)", f"{worst:.3f}", "≥ 0.8",
          worst >= 0.8, "lowest split; files edited with the editor tool, shell edits not seen")
    worst = min(v["instance_id_parses"] for v in rep["splits"].values())
    check("instance ids parse into repo / commit / variant", f"{worst:.5f}", "≥ 0.999", worst >= 0.999)
    check("task ids unique in the task dataset", rep["tasks"]["duplicate_ids"], 0, rep["tasks"]["duplicate_ids"] == 0)
    changed = [f for f, (a, b) in meta["sha_vs_earlier"].items() if a != b]
    check("data files identical to those audited in earlier sessions", "identical" if not changed else ", ".join(changed),
          "identical", not changed, f"{len(meta['sha_vs_earlier'])} files compared")
    return checks


# ---------------------------------------------------------------------------------- synthetic data
def make_synthetic(d: str) -> tuple[dict, dict]:
    """Small Parquet files with the real schemas: 3 repositories, 18 tasks, every split and file name, both message
    formats (structured tool calls in 'tool', plain text elsewhere)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    os.makedirs(os.path.join(d, "data"), exist_ok=True)
    rng = random.Random(7)
    repos = {"alpha__alpha": "1a2b3c4d", "beta__beta": "5e6f7a8b", "gamma__gamma": "9c0d1e2f"}
    files = {"alpha__alpha": ["src/a.py", "src/b.py", "src/c.py"], "beta__beta": ["lib/x.py", "lib/y.py"],
             "gamma__gamma": ["g/main.py"]}
    tasks = []
    for repo, commit in repos.items():
        for k in range(6):
            f = files[repo][k % len(files[repo])]
            iid = f"{repo}.{commit}.func_pm_ctrl_shuffle__{k:08d}"
            ps = f"Bug {k} in {repo}: function in {f} returns the wrong value when the input is empty."
            tasks.append({"instance_id": iid, "repo": f"swesmith/{repo}.{commit}",
                          "patch": f"diff --git a/{f} b/{f}\n--- a/{f}\n+++ b/{f}\n@@ -1 +1 @@\n-ok\n+bug{k}\n",
                          "FAIL_TO_PASS": ["t1"], "PASS_TO_PASS": ["t2"], "image_name": "img", "problem_statement": ps})
    tfiles = {}
    for i, name in enumerate(sw.TASK_FILES):
        part = tasks[i::len(sw.TASK_FILES)]
        p = os.path.join(d, name)
        pq.write_table(pa.Table.from_pylist(part, schema=pa.schema([
            ("instance_id", pa.string()), ("patch", pa.string()), ("FAIL_TO_PASS", pa.list_(pa.string())),
            ("PASS_TO_PASS", pa.list_(pa.string())), ("image_name", pa.string()), ("repo", pa.string()),
            ("problem_statement", pa.string())])), p)
        tfiles[name] = p

    def editor(fmt, cmd, path):
        if fmt == "tool_calls":
            return f"str_replace_editor {cmd} /testbed/{path}"
        if fmt == "xml":
            return (f"<function=str_replace_editor>\n<parameter=command>{cmd}</parameter>\n"
                    f"<parameter=path>/testbed/{path}</parameter>\n</function>")
        return f"```\nstr_replace_editor {cmd} /testbed/{path}\n```"

    def conversation(t, fmt, n, solved):
        """Step 0 views the bug file; the last step edits it (solved) or edits a scratch file (unsolved)."""
        f = sw.patch_files(t["patch"])[0]
        msgs = [{"role": "system", "content": "You are a helpful assistant.", "message_type": "system_prompt"},
                {"role": "user", "content": [{"type": "text", "text": f"<uploaded_files>/testbed</uploaded_files>\n"
                                              f"<pr_description>\n{t['problem_statement']}\n</pr_description>"}]}]
        for s in range(n):
            cmd, path = ("view", f) if s == 0 else (("str_replace", f if solved else "scratch.py") if s == n - 1
                                                    else ("view", f"other{s}.py"))
            if fmt == "tool_calls":
                msgs.append({"role": "assistant", "content": f"Let me look ({s}).", "thought": f"thinking {s}",
                             "action": editor(fmt, cmd, path), "tool_calls": [{"id": f"c{s}", "type": "function",
                             "function": {"name": "str_replace_editor",
                                          "arguments": json.dumps({"command": cmd, "path": f"/testbed/{path}"})}}]})
                msgs.append({"role": "tool", "content": [{"type": "text", "text": f"output {s} " * (s + 1)}],
                             "tool_call_ids": [f"c{s}"]})
            else:
                msgs.append({"role": "assistant", "content": f"THOUGHT: step {s}\n" + editor(fmt, cmd, path)})
                msgs.append({"role": "user", "content": f"OBSERVATION: output {s}"})
        return json.dumps(msgs)

    trows = {}
    for split in sw.TRAJ_SPLITS:
        fmt = {"tool": "tool_calls", "xml": "xml", "train": "xml"}.get(split, "ticks")
        rows = []
        for j, t in enumerate(tasks):
            if split == "train" and j % 3:
                continue
            for a in range(1 if split != "tool" or j % 4 else 2):
                resolved = (j + a) % 5 != 0
                f = sw.patch_files(t["patch"])[0]
                patch = "" if j % 7 == 0 else f"diff --git a/{f} b/{f}\n--- a/{f}\n+++ b/{f}\n@@ -1 +1 @@\n-bug\n+ok\n"
                rows.append({"messages": conversation(t, fmt, 2 + (j + a) % 4, resolved), "instance_id": t["instance_id"],
                             "resolved": resolved, "model": "claude-3-7-sonnet-20250219",
                             "traj_id": f"{t['instance_id']}.{split}{a}", "patch": patch})
        if split in ("xml", "train"):
            rows.append(dict(rows[0]))                    # an exact copy under the same id, as in the real data
        rng.shuffle(rows)
        for i, name in enumerate(sw.TRAJ_FILES[split]):
            p = os.path.join(d, name)
            pq.write_table(pa.Table.from_pylist(rows[i::8], schema=pa.schema([
                ("messages", pa.string()), ("instance_id", pa.string()), ("resolved", pa.bool_()),
                ("model", pa.string()), ("traj_id", pa.string()), ("patch", pa.string())])), p)
            trows[name] = p
    return trows, tfiles


# ---------------------------------------------------------------------------------- run
def run(synthetic: bool, log=print) -> dict:
    with RunLock(f"tq_a1_{os.getuid() if hasattr(os, 'getuid') else 0}"):
        return _run(synthetic, log)


def _run(synthetic: bool, log) -> dict:
    t0 = time.time()
    P, version = paths(synthetic), code_version()
    os.makedirs(P["partials"], exist_ok=True)
    st = read_json(P["state"], {}) or {}
    if st.get("version") != version:
        if st:
            log(f"Saved audit parts are from another code version ({st.get('version')}): redone.")
        # real data is pinned: its hashes are compared across code versions too. Generated data depends on the
        # generator's code, so its hashes are only compared within one version.
        st = {"version": version, "files": {}, "sha": {} if synthetic else st.get("sha", {}), "sessions": []}
    st["sessions"].append({"start": time.strftime("%Y-%m-%d %H:%M:%S")})
    save = lambda: write_json_atomic(P["state"], st, indent=1)
    save()

    # -- data
    if synthetic:
        traj, task = make_synthetic(os.path.join(P["dir"], "data"))
    else:
        cache = os.environ.get("TQ_LOCAL_DATA") or ("/content/hf_data" if os.path.isdir("/content") else
                                                    os.path.join(ROOT, "data_local"))
        log(f"Downloading the pinned files to {cache} (local disk; reused within a session) …")
        task = sw.download(sw.TASK_REPO, sw.TASK_FILES, sw.TASK_REV, cache, log=log)
        traj = {}
        for s in sw.TRAJ_SPLITS:
            traj.update(sw.download(sw.TRAJ_REPO, sw.TRAJ_FILES[s], sw.TRAJ_REV, cache, log=log))
    sha_now = {}
    for name, p in {**{f"tasks/{k}": v for k, v in task.items()}, **{f"traj/{k}": v for k, v in traj.items()}}.items():
        sha_now[name] = sw.sha256_file(p)
    sha_vs = {k: (st["sha"].get(k, v), v) for k, v in sha_now.items()}
    st["sha"] = {**st["sha"], **sha_now}
    save()

    # -- step A: tasks (cheap: always read)
    log("Step A · task table …")
    tasks, tcounts = read_tasks([task[f] for f in sw.TASK_FILES])
    rows_meta = {f"tasks/{f}": (n, sw.num_rows(task[f])) for f, n in zip(sw.TASK_FILES, tcounts["rows_per_file"])}

    # -- step B: trajectories, one file at a time, saved as done
    parts = {}
    todo = [(s, f) for s in sw.TRAJ_SPLITS for f in sw.TRAJ_FILES[s]]
    for k, (s, f) in enumerate(todo, 1):
        key = f"{s}/{os.path.basename(f)}"
        out = os.path.join(P["partials"], os.path.basename(f).replace(".parquet", ".json"))
        done = st["files"].get(key)
        if done and os.path.exists(out) and done.get("sha") == sha_now[f"traj/{f}"]:
            parts[(s, f)] = read_json(out)
            log(f"Step B · {key}: done earlier (kept) — {done['rows']} trajectories")
            continue
        t = time.time()
        res = audit_file(traj[f], s, f, tasks, SEED)
        write_json_atomic(out, res)
        st["files"][key] = {"rows": res["rows"], "steps": res["steps_seen"], "sha": sha_now[f"traj/{f}"],
                            "seconds": round(time.time() - t, 1)}
        save()
        parts[(s, f)] = res
        log(f"Step B · {key} ({k}/{len(todo)}): {res['rows']} trajectories, {res['steps_seen']:,} steps, "
            f"{time.time() - t:.0f} s")
    for (s, f), p in parts.items():
        rows_meta[f"traj/{f}"] = (p["rows"], sw.num_rows(traj[f]))

    meta = {"traj_files_expected": len(todo), "traj_files_done": len(parts),
            "task_files_expected": len(sw.TASK_FILES), "task_files_done": len(task),
            "rows_vs_metadata": rows_meta, "sha_vs_earlier": sha_vs, "version": version,
            "revisions": {"trajectories": sw.TRAJ_REV, "tasks": sw.TASK_REV}, "synthetic": synthetic}
    log("Step C · aggregation …")
    rep = aggregate(parts, tasks, tcounts, meta)
    rep["checks"] = build_checks(rep, meta)
    rep["all_pass"] = all(c["pass"] for c in rep["checks"])
    rep["seconds"] = round(time.time() - t0, 1)
    rep["sessions"] = len(st["sessions"])
    st["sessions"][-1]["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save()
    return rep


def status(synthetic: bool = False) -> dict:
    P = paths(synthetic)
    st = read_json(P["state"], {}) or {}
    same = st.get("version") == code_version()
    n = len(sw.TRAJ_SPLITS) * 8
    rep = read_json(P["report"], {}) or {}
    return {"files_done": len(st.get("files", {})) if same else 0, "files": n, "version": code_version(),
            "report": ("ALL CHECKS PASS" if rep.get("all_pass") else "SOME CHECKS FAILED")
            if rep.get("meta", {}).get("version") == code_version() else "to do",
            "sessions": len(st.get("sessions", [])) if same else 0}


def print_status(s: dict | None = None) -> None:
    s = status() if s is None else s
    print(f"A1 data audit · version {s['version']}: trajectory files audited {s['files_done']} / {s['files']} · "
          f"report: {s['report']} · sessions so far: {s['sessions']}")


def progress_count(synthetic: bool = False) -> int:
    return status(synthetic)["files_done"]


# ---------------------------------------------------------------------------------- figures and report
def make_figures(rep: dict, parts_dir: str, prefix: str) -> list:
    from .plotting import INK2, SERIES, plt, style

    os.makedirs(FIGS, exist_ok=True)
    tag = "  ·  SYNTHETIC" if rep["meta"]["synthetic"] else ""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.2))
    recs = []
    for f in sorted(os.listdir(parts_dir)):
        recs += [r for r in read_json(os.path.join(parts_dir, f), {}).get("records", []) if r["parse_ok"]]
    for c, s in enumerate(rep["splits"]):
        v = [r["n_steps"] for r in recs if r["split"] == s]
        if v:
            a1.hist(v, bins=np.arange(0, max(v) + 2) if max(v) < 60 else 60, histtype="step", lw=1.6,
                    color=SERIES[c % len(SERIES)], label=f"{s} (median {np.median(v):.0f})")
    style(a1, "Steps per trajectory" + tag, "steps (assistant actions)", "trajectories")
    a1.legend(frameon=False, fontsize=9)
    s0 = next(iter(rep["label"]))
    lab = rep["label"][s0]
    a2.bar(["0", "≥ 1", "≥ 3"], [1 - lab["with_relevant"], lab["with_relevant"], lab["with_relevant_3"]],
           color=[INK2, SERIES[0], SERIES[1]], width=0.6)
    for x, y in enumerate([1 - lab["with_relevant"], lab["with_relevant"], lab["with_relevant_3"]]):
        a2.text(x, y + 0.01, f"{y:.2f}", ha="center", fontsize=9, color=INK2)
    style(a2, f"Split '{s0}': other solved tasks that share a file{tag}", "number of such tasks",
          "share of solved tasks")
    a2.set_ylim(0, 1.08)
    fig.tight_layout()
    path = os.path.join(FIGS, f"{prefix}_overview.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return [path]


def print_report(rep: dict) -> None:
    m = rep["meta"]
    print(f"\nA1 data audit — {'SYNTHETIC files: pipeline check only, not a result' if m['synthetic'] else 'real data'}"
          f" · {rep['seconds']} s this session · {rep['sessions']} session(s)")
    summary_f = os.path.join(RESULTS, "last_test_summary.txt")
    if os.path.exists(summary_f):
        print("Tests:", open(summary_f).read().strip())
    print(f"Data: {sw.TRAJ_REPO} @ {sw.TRAJ_REV} · {sw.TASK_REPO} @ {sw.TASK_REV} · code version {m['version']}\n")
    w = max(len(c["check"]) for c in rep["checks"])
    for c in rep["checks"]:
        note = f"  ({c['note']})" if c["note"] else ""
        print(f"[{'PASS' if c['pass'] else 'FAIL'}] {c['check']:<{w}}  ours={c['ours']}  expected={c['expected']}{note}")

    T = rep["tasks"]
    print(f"\n1 · Task dataset: {T['instances']:,} tasks in {T['repos']} repositories · empty bug reports "
          f"{T['empty_problem_statement']} · identical bug reports: {T['duplicate_statement_groups']} groups "
          f"({T['tasks_in_duplicate_statements']} tasks) · identical bug patches: {T['duplicate_patch_groups']} groups · "
          f"files per bug patch median {T['files_per_task'].get('p50', 0):.0f}, p90 {T['files_per_task'].get('p90', 0):.0f}, "
          f"none {T['no_files']}")

    print("\n2 · Trajectory splits")
    cols = ("rows", "instances", "resolved_rate", "parse_rate", "joined_to_tasks", "task_text_matches", "steps_total",
            "resolved_patch_empty", "resolved_patch_disjoint", "repos")
    print(f"  {'split':<6} " + " ".join(f"{c[:13]:>13}" for c in cols))
    for s, v in rep["splits"].items():
        cells = []
        for c in cols:
            x = v[c]
            cells.append(f"{x:>13,}" if isinstance(x, int) else f"{x:>13.3f}")
        print(f"  {s:<6} " + " ".join(cells))
    for s, v in rep["splits"].items():
        print(f"  {s}: steps per trajectory median {v['steps'].get('p50', 0):.0f} (p90 {v['steps'].get('p90', 0):.0f}, "
              f"max {v['steps'].get('max', 0):.0f}); attempts per task mean {v['attempts_per_instance'].get('mean', 0):.2f}; "
              f"formats {v['formats']}; zero-step {v['zero_step']}; with demonstration turns {v['with_demo_messages']}; "
              f"models {v['models']}"
              + (f"; parse errors {v['parse_errors']}" if v["parse_errors"] else ""))

    print("\n3 · Same tasks in different splits (shared task ids) · identical conversations")
    for k, v in rep["overlap"].items():
        a, b = k.split("|")
        ic = rep["identical_conversations"][k]
        print(f"  {a} ∩ {b}: {v['shared_instances']:,} tasks = {v[f'share_of_{a}']:.3f} of {a}, {v[f'share_of_{b}']:.3f} of {b}"
              f" · identical conversations {ic[f'share_of_{a}']:.3f} of {a}, {ic[f'share_of_{b}']:.3f} of {b}")

    print("\n3b · Repeated trajectory ids, bug reports, and what solved attempts edit (A1b)")
    for s, v in rep["splits"].items():
        sf = v["steps_on_task_files_resolved"]
        print(f"  {s}: repeated ids {v['repeated_ids']:,} ({v['repeated_ids_identical']:,} exact copies, "
              f"{v['repeated_ids_different']:,} different) · distinct conversations {v['distinct_conversations']:,} of "
              f"{v['rows']:,} rows · tasks with several attempts {v['tasks_with_several_attempts']:,}, of which with "
              f"differing bug reports {v['tasks_with_differing_bug_reports']:,}")
        print(f"      solved attempts that edit a bug-patch file {v['edited_task_file_resolved']:.3f} (unsolved "
              f"{v['edited_task_file_unresolved']:.3f}) · view or edit it {v['viewed_task_file_resolved']:.3f} · no edit "
              f"at all {v['no_edits_resolved']:.3f} · share of a solved attempt's steps on those files median "
              f"{sf.get('p50', 0):.2f} · agent patch = own edits {v['agent_patch_matches_own_edits']:.3f}")

    print("\n4 · Label feasibility — for a solved task, other solved tasks in the same repository whose bug patch "
          "touches a shared file")
    for s, v in rep["label"].items():
        print(f"  {s}: {v['tasks']:,} solved tasks in {v['repos']} repos · ≥ 1 such task {v['with_relevant']:.3f} · "
              f"≥ 3 {v['with_relevant_3']:.3f} · count median {v['relevant'].get('p50', 0):.0f} "
              f"(p90 {v['relevant'].get('p90', 0):.0f}) · same-repo others median {v['same_repo_others'].get('p50', 0):.0f} · "
              f"P(shares a file | same repo) {v['share_given_same_repo']:.3f} · with an identical bug patch among them "
              f"{v['tasks_with_identical_patch_relevant']}")

    print("\n5 · Lengths (characters; ≈ 3–4 characters per token for code and logs)")
    for s, v in rep["lengths"].items():
        sc, ob = v["step_chars"], v["observation_chars"]
        ta = v["thought_action_obs1000_chars"]
        print(f"  {s}: step median {sc.get('p50', 0):,.0f}, p90 {sc.get('p90', 0):,.0f}, p99 {sc.get('p99', 0):,.0f} · "
              f"observation median {ob.get('p50', 0):,.0f} · steps > 2,000 chars {v['over_2000']:.3f}, > 8,000 "
              f"{v['over_8000']:.3f} · bug report median {v['task_chars'].get('p50', 0):,.0f}")
        print(f"      thought + action + first 1,000 chars of the observation: median {ta.get('p50', 0):,.0f}, p90 "
              f"{ta.get('p90', 0):,.0f}, p99 {ta.get('p99', 0):,.0f} · > 2,000 {v['ta_obs1000_over_2000']:.3f}, > 4,000 "
              f"{v['ta_obs1000_over_4000']:.3f}")
    print("\n6 · Parsed examples, to check the parser by eye (first file of each split; truncated)")
    for s, exs in rep["examples"].items():
        for e in exs[:1]:
            print(f"  [{s}] {e['traj_id']} · {e['format']} · {e['n_steps']} steps · resolved {e['resolved']}")
            print(f"      task: {e['task'][:160]!r}")
            for i, st in enumerate(e["steps"][:2]):
                print(f"      step {i}: thought {st['thought'][:100]!r}")
                print(f"              action  {st['action'][:100]!r}")
                print(f"              observ. {st['observation'][:100]!r}")
    print("\nALL CHECKS PASS" if rep["all_pass"] else "\nSOME CHECKS FAILED — do not proceed")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    synthetic = "--synthetic" in argv
    if "--status" in argv:
        print_status(status(synthetic))
        return None
    rep = run(synthetic)
    P = paths(synthetic)
    rep["figures"] = make_figures(rep, P["partials"], P["fig"])
    write_json_atomic(P["report"], rep, indent=1, default=float)
    print_report(rep)
    print(f"Saved: {os.path.relpath(P['report'], ROOT)}")
    return rep


if __name__ == "__main__":
    main()
