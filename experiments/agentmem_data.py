"""AgentMem Phase 1 · A3, part 1 — the memory set, the questions and the labels.

Built exactly as pre-registered in docs/AGENTMEM_P1_PROTOCOL.md (§2–§5, with the clarifications of §12):
* data: the `xml` split of SWE-smith-trajectories, each conversation counted once (SHA-1 of its message list), attempts
  whose task is not in the SWE-smith task dataset left out;
* memory unit: one step — thought, action and the first 1,000 characters of the observation;
* questions: tasks grouped (union–find) by identical bug report or identical bug patch; groups drawn with a fixed
  seed; one question per drawn group (its eligible task with the smallest id); every task of a drawn group is held
  out of the memory; question text = the bug report of the task's attempt with the smallest traj_id;
* labels (per question q with bug-patch files F(q)): a memory step m of attempt a of task t is
  L1 — relevant: a solved, same repository, F(t) ∩ F(q) ≠ ∅, and m views, edits or names a file of F(t) ∩ F(q);
  L2 — any step of such a solved attempt;  L3 — as L1 but unsolved attempts count too.
Labels are computed twice — through a task index (fast) and row by row (independent) — and must agree.

No GPU. Each trajectory file is parsed and saved on its own (results/a3/corpus/parts/), so a disconnect repeats at
most one file; the merged outputs are written atomically.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import random
import time

import numpy as np

from . import swesmith as sw
from .checkpoint import read_json, write_json_atomic
from .stage_a1_audit import norm, read_tasks

CORPUS_VERSION = "a3-corpus-1"        # change when the meaning of any corpus output changes
SPLIT = "xml"
SEED = 20261211
N_QUERIES = 1500
OBS_CHARS = 1000
MIN_REPORT_CHARS = 20                 # shorter bug reports are not used as questions (their task stays in memory)
LABEL_SAMPLE = 200                    # questions whose labels are recomputed independently, row by row
EXPECTED_A1B = {"conversations": 23821, "steps": 721566}   # xml after removing copies (A1b, RESULTS.md)
LABELS = ("L1", "L2", "L3")


# ---------------------------------------------------------------------------------- one step → one memory
def memory_text(step: dict) -> str:
    """Thought, action and the first 1,000 characters of the observation, one per line. The observation is
    prefixed with 'OBSERVATION: ' unless it already starts with that word (the xml format does)."""
    obs = (step.get("observation") or "").replace("\r\n", "\n")[:OBS_CHARS]
    if obs and not obs.lstrip()[:11].upper().startswith("OBSERVATION"):
        obs = "OBSERVATION: " + obs
    parts = [(step.get("thought") or "").replace("\r\n", "\n"), (step.get("action") or "").replace("\r\n", "\n"), obs]
    return "\n".join(p for p in parts if p)


def step_task_files(step: dict, task_files) -> list:
    """Files of the task's bug patch that the step opens with the editor (view or edit) or names in its thought or
    action (a shell command, a test run, a plan). Sorted."""
    tf = set(task_files)
    if not tf:
        return []
    f = sw.action_files(step.get("action") or "")
    hit = (f["edited"] | f["viewed"]) & tf
    words = (step.get("thought") or "") + "\n" + (step.get("action") or "")
    hit |= {x for x in tf if x in words}
    return sorted(hit)


# ---------------------------------------------------------------------------------- one trajectory file
ATT_COLS = ("key", "traj_id", "instance_id", "repo", "resolved", "in_tasks", "parse_ok", "n_steps", "report",
            "report_sha", "file", "row")
STEP_COLS = ("key", "step", "task_files", "chars", "text")


def parse_file(path: str, fname: str, tasks: dict) -> dict:
    """Attempts and steps of one Parquet file (every row; copies are removed later, at the merge)."""
    att = {c: [] for c in ATT_COLS}
    st = {c: [] for c in STEP_COLS}
    errors = collections.Counter()
    for i, r in enumerate(sw.iter_rows(path, ("instance_id", "traj_id", "resolved", "messages"), batch_size=64)):
        raw = r.get("messages")
        key = hashlib.sha1((raw if isinstance(raw, str) else json.dumps(raw)).encode()).hexdigest()[:16]
        iid = r.get("instance_id")
        t = tasks.get(iid)
        try:
            p = sw.parse_steps(raw)
            ok = True
        except sw.ParseError as e:
            p, ok = {"task": "", "steps": []}, False
            errors[str(e)[:80]] += 1
        report = sw.task_text(p["task"]).replace("\r\n", "\n").strip()
        row = {"key": key, "traj_id": r.get("traj_id"), "instance_id": iid,
               "repo": (t["repo"] if t else sw.parse_instance_id(iid or "")["repo"]), "resolved": bool(r.get("resolved")),
               "in_tasks": t is not None, "parse_ok": ok, "n_steps": len(p["steps"]), "report": report,
               "report_sha": hashlib.sha1(norm(report).encode()).hexdigest()[:16] if norm(report) else "",
               "file": fname, "row": i}
        for c in ATT_COLS:
            att[c].append(row[c])
        tf = t["files"] if t else []
        for k, s in enumerate(p["steps"]):
            text = memory_text(s)
            st["key"].append(key)
            st["step"].append(k)
            st["task_files"].append(step_task_files(s, tf))
            st["chars"].append(len(text))
            st["text"].append(text)
    return {"attempts": att, "steps": st, "errors": dict(errors)}


def _write_part(part: dict, base: str) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    for name in ("attempts", "steps"):
        tmp = f"{base}.{name}.parquet.tmp"
        pq.write_table(pa.table(part[name]), tmp, compression="zstd")
        os.replace(tmp, f"{base}.{name}.parquet")


def _read_part(base: str) -> dict:
    import pyarrow.parquet as pq

    return {name: pq.read_table(f"{base}.{name}.parquet").to_pydict() for name in ("attempts", "steps")}


# ---------------------------------------------------------------------------------- merge, groups, questions
def merge(parts: list) -> tuple[dict, dict, dict]:
    """Concatenate the files' parts (in file order) and keep the first copy of each conversation."""
    att = {c: [] for c in ATT_COLS}
    steps = {c: [] for c in STEP_COLS}
    seen, rows, parse_fail = set(), 0, 0
    for p in parts:
        a, s = p["attempts"], p["steps"]
        keep = []
        for j, k in enumerate(a["key"]):
            rows += 1
            if k in seen:
                continue
            seen.add(k)
            keep.append(j)
            parse_fail += not a["parse_ok"][j]
        for c in ATT_COLS:
            col = a[c]
            att[c].extend(col[j] for j in keep)
        kept = {a["key"][j] for j in keep}
        done = set()
        for j, k in enumerate(s["key"]):
            if k in kept and (k, s["step"][j]) not in done:
                done.add((k, s["step"][j]))
                for c in STEP_COLS:
                    steps[c].append(s[c][j])
    counts = {"rows": rows, "conversations": len(att["key"]), "steps": len(steps["key"]),
              "parse_failures": parse_fail, "copies_removed": rows - len(att["key"])}
    return att, steps, counts


class _UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def group_tasks(att: dict, tasks: dict) -> dict:
    """task id → group id (the smallest task id of the group). Tasks are joined when one of their attempts carries
    the same (normalised, non-empty) bug report, or when their bug-introducing patches are identical (non-empty)."""
    uf = _UF()
    by_key = {}
    ids = sorted({iid for iid, ok in zip(att["instance_id"], att["in_tasks"]) if ok})
    for iid in ids:
        uf.find(iid)
        ps = tasks[iid].get("patch_sha")
        if ps and tasks[iid]["files"]:
            by_key.setdefault("p:" + ps, []).append(iid)
    for iid, ok, rs in zip(att["instance_id"], att["in_tasks"], att["report_sha"]):
        if ok and rs:
            by_key.setdefault("r:" + rs, []).append(iid)
    for members in by_key.values():
        for m in members[1:]:
            uf.union(members[0], m)
    return {iid: uf.find(iid) for iid in ids}


def first_attempts(att: dict) -> dict:
    """task id → index of its attempt with the smallest traj_id (in_tasks attempts only)."""
    out = {}
    for j, (iid, ok, tid) in enumerate(zip(att["instance_id"], att["in_tasks"], att["traj_id"])):
        if ok and (iid not in out or tid < att["traj_id"][out[iid]]):
            out[iid] = j
    return out


def choose_queries(att: dict, tasks: dict, groups: dict, n: int, seed: int,
                   min_chars: int = MIN_REPORT_CHARS) -> tuple[list, set]:
    """Draw groups in a seeded order; each drawn group with an eligible task gives one question and is held out
    whole. Eligible: the first attempt's bug report has ≥ min_chars characters and the task's patch names a file."""
    first = first_attempts(att)
    members = collections.defaultdict(list)
    for iid, g in groups.items():
        members[g].append(iid)
    order = sorted(members)
    random.Random(seed).shuffle(order)
    queries, held = [], set()
    for g in order:
        if len(queries) >= n:
            break
        elig = sorted(t for t in members[g] if len(att["report"][first[t]]) >= min_chars and tasks[t]["files"])
        if not elig:
            continue
        q = elig[0]
        j = first[q]
        queries.append({"qid": len(queries), "instance_id": q, "repo": tasks[q]["repo"], "files": list(tasks[q]["files"]),
                        "traj_id": att["traj_id"][j], "group": g, "text": att["report"][j]})
        held.update(members[g])
    return queries, held


# ---------------------------------------------------------------------------------- the memory and the labels
def build_memory(att: dict, steps: dict, tasks: dict, held: set) -> dict:
    """Steps of every attempt (in_tasks, not held out), ordered by (traj_id, step). Columns as lists."""
    info = {k: j for j, k in enumerate(att["key"])}
    rows = []
    for j, k in enumerate(steps["key"]):
        a = info[k]
        iid = att["instance_id"][a]
        if not att["in_tasks"][a] or iid in held:
            continue
        rows.append((att["traj_id"][a], steps["step"][j], j, a))
    rows.sort()
    mem = {"mem_id": [], "traj_id": [], "instance_id": [], "repo": [], "step": [], "solved": [], "task_files": [],
           "chars": [], "text": []}
    for m, (tid, k, j, a) in enumerate(rows):
        mem["mem_id"].append(m)
        mem["traj_id"].append(tid)
        mem["instance_id"].append(att["instance_id"][a])
        mem["repo"].append(tasks[att["instance_id"][a]]["repo"])
        mem["step"].append(k)
        mem["solved"].append(bool(att["resolved"][a]))
        mem["task_files"].append(list(steps["task_files"][j]))
        mem["chars"].append(steps["chars"][j])
        mem["text"].append(steps["text"][j])
    return mem


def labels_fast(queries: list, mem: dict, tasks: dict) -> dict:
    """{label: [np.int32 array of memory rows, per question]} through an index repository → task → rows."""
    by_repo = collections.defaultdict(lambda: collections.defaultdict(list))
    for m, (repo, iid) in enumerate(zip(mem["repo"], mem["instance_id"])):
        by_repo[repo][iid].append(m)
    out = {L: [] for L in LABELS}
    for q in queries:
        fq = set(q["files"])
        got = {L: [] for L in LABELS}
        for iid, rows in by_repo.get(q["repo"], {}).items():
            shared = fq & set(tasks[iid]["files"])
            if not shared:
                continue
            for m in rows:
                touch = bool(shared & set(mem["task_files"][m]))
                if mem["solved"][m]:
                    got["L2"].append(m)
                    if touch:
                        got["L1"].append(m)
                if touch:
                    got["L3"].append(m)
        for L in LABELS:
            out[L].append(np.array(sorted(got[L]), dtype=np.int32))
    return out


def labels_rowwise(q: dict, mem: dict, tasks: dict, repo_arr=None) -> dict:
    """The same labels for one question, written independently: every memory row is tested on its own."""
    fq = set(q["files"])
    out = {L: [] for L in LABELS}
    repo = np.asarray(mem["repo"], dtype=object) if repo_arr is None else repo_arr
    for m in np.flatnonzero(repo == q["repo"]):
        ft = set(tasks[mem["instance_id"][m]]["files"])
        s = fq.intersection(ft)
        if len(s) == 0:
            continue
        on_file = any(f in s for f in mem["task_files"][m])
        solved = bool(mem["solved"][m])
        if solved:
            out["L2"].append(int(m))
        if on_file and solved:
            out["L1"].append(int(m))
        if on_file:
            out["L3"].append(int(m))
    return {L: np.array(v, dtype=np.int32) for L, v in out.items()}


def save_labels(path: str, labels: dict) -> None:
    arrs = {}
    for L, per_q in labels.items():
        arrs[f"{L}_offsets"] = np.cumsum([0] + [len(x) for x in per_q]).astype(np.int64)
        arrs[f"{L}_idx"] = (np.concatenate(per_q) if per_q else np.zeros(0)).astype(np.int32)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **arrs)
    os.replace(tmp, path)


def load_labels(path: str) -> dict:
    z = np.load(path)
    out = {}
    for L in LABELS:
        off, idx = z[f"{L}_offsets"], z[f"{L}_idx"]
        out[L] = [idx[off[i]:off[i + 1]] for i in range(len(off) - 1)]
    return out


def texts_sha(texts) -> str:
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode())
        h.update(b"\x00")
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------------- the whole corpus step
def paths(root: str) -> dict:
    d = os.path.join(root, "corpus")
    return {"dir": d, "parts": os.path.join(d, "parts"), "state": os.path.join(d, "state.json"),
            "memory": os.path.join(d, "memory.parquet"), "queries": os.path.join(d, "queries.parquet"),
            "labels": os.path.join(d, "labels.npz"), "meta": os.path.join(d, "meta.json")}


def corpus_ready(root: str) -> bool:
    P = paths(root)
    meta = read_json(P["meta"], {}) or {}
    return meta.get("version") == CORPUS_VERSION and all(os.path.exists(P[k]) for k in ("memory", "queries", "labels"))


def build_corpus(root: str, traj_files: dict, task_files: dict, n_queries: int, log=print,
                 expected: dict | None = None, a1_sha: dict | None = None, file_sha: dict | None = None) -> dict:
    """Parse (per file, resumable), merge, split, label, check, save. Returns the corpus meta (also saved)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    t0 = time.time()
    P = paths(root)
    os.makedirs(P["parts"], exist_ok=True)
    st = read_json(P["state"], {}) or {}
    if st.get("version") != CORPUS_VERSION:
        st = {"version": CORPUS_VERSION, "files": {}}
    log("Corpus · task table …")
    tasks, _ = read_tasks([task_files[f] for f in sw.TASK_FILES])
    parts = []
    names = list(sw.TRAJ_FILES[SPLIT])
    for k, f in enumerate(names, 1):
        base = os.path.join(P["parts"], os.path.basename(f).replace(".parquet", ""))
        sha = (file_sha or {}).get("traj/" + f)
        done = st["files"].get(f)
        if done and done.get("sha") == sha and all(os.path.exists(f"{base}.{n}.parquet") for n in ("attempts", "steps")):
            parts.append(_read_part(base))
            log(f"Corpus · {f}: parsed earlier (kept) — {done['rows']} conversations")
            continue
        t = time.time()
        part = parse_file(traj_files[f], f, tasks)
        _write_part(part, base)
        st["files"][f] = {"rows": len(part["attempts"]["key"]), "steps": len(part["steps"]["key"]), "sha": sha,
                          "errors": part["errors"], "seconds": round(time.time() - t, 1)}
        write_json_atomic(P["state"], st, indent=1)
        parts.append({"attempts": part["attempts"], "steps": part["steps"]})
        log(f"Corpus · {f} ({k}/{len(names)}): {len(part['attempts']['key'])} conversations, "
            f"{len(part['steps']['key']):,} steps, {time.time() - t:.0f} s")

    log("Corpus · merge, groups, questions, memory, labels …")
    att, steps, counts = merge(parts)
    del parts
    in_tasks = sum(att["in_tasks"])
    groups = group_tasks(att, tasks)
    queries, held = choose_queries(att, tasks, groups, n_queries, SEED)
    queries2, held2 = choose_queries(att, tasks, group_tasks(att, tasks), n_queries, SEED)
    mem = build_memory(att, steps, tasks, held)
    labels = labels_fast(queries, mem, tasks)

    # independent recomputation on a seeded sample of questions
    rng = random.Random(SEED + 1)
    sample = sorted(rng.sample(range(len(queries)), min(LABEL_SAMPLE, len(queries))))
    mismatch = []
    repo_arr = np.asarray(mem["repo"], dtype=object)
    for i in sample:
        ref = labels_rowwise(queries[i], mem, tasks, repo_arr)
        for L in LABELS:
            if not np.array_equal(ref[L], labels[L][i]):
                mismatch.append((i, L))

    # integrity of the split
    mem_tasks = set(mem["instance_id"])
    q_tasks = {q["instance_id"] for q in queries}
    group_of_mem = {groups[t] for t in mem_tasks}
    split_ok = {"no_task_on_both_sides": not (held & mem_tasks),
                "no_group_on_both_sides": not ({q["group"] for q in queries} & group_of_mem),
                "one_question_per_group": len({q["group"] for q in queries}) == len(queries),
                "questions_held_out": q_tasks <= held,
                "seeded_redraw_identical": [q["instance_id"] for q in queries] == [q["instance_id"] for q in queries2]
                and held == held2}
    n_rel = {L: np.array([len(x) for x in labels[L]]) for L in LABELS}
    meta = {"version": CORPUS_VERSION, "split": SPLIT, "seed": SEED, "n_queries_target": n_queries, "revisions": {"trajectories": sw.TRAJ_REV,
            "tasks": sw.TASK_REV}, "counts": {**counts, "attempts_in_tasks": in_tasks,
            "attempts_not_in_tasks": counts["conversations"] - in_tasks, "tasks": len(groups),
            "groups": len(set(groups.values())), "groups_with_several_tasks": sum(
                1 for c in collections.Counter(groups.values()).values() if c > 1),
            "held_out_tasks": len(held), "questions": len(queries), "memory_rows": len(mem["mem_id"]),
            "memory_attempts": len(set(mem["traj_id"])), "memory_tasks": len(mem_tasks),
            "memory_repos": len(set(mem["repo"])), "memory_rows_solved": int(sum(mem["solved"]))},
            "expected": expected, "split_integrity": split_ok,
            "labels": {L: {"coverage": float((n_rel[L] > 0).mean()) if len(queries) else 0.0,
                           "median_per_question": float(np.median(n_rel[L])) if len(queries) else 0.0,
                           "p90_per_question": float(np.quantile(n_rel[L], 0.9)) if len(queries) else 0.0,
                           "total": int(n_rel[L].sum())} for L in LABELS},
            "label_check": {"questions_recomputed": len(sample), "mismatches": mismatch[:20], "n_mismatch": len(mismatch)},
            "memory_chars": {"p50": float(np.median(mem["chars"])), "p90": float(np.quantile(mem["chars"], 0.9)),
                             "p99": float(np.quantile(mem["chars"], 0.99)), "max": int(max(mem["chars"]))},
            "query_chars": {"p50": float(np.median([len(q["text"]) for q in queries])),
                            "p99": float(np.quantile([len(q["text"]) for q in queries], 0.99))},
            "identical_memory_texts": len(mem["text"]) - len(set(mem["text"])),
            "memory_sha": texts_sha(mem["text"]), "queries_sha": texts_sha(q["text"] for q in queries),
            "parse_errors": {f: st["files"][f].get("errors", {}) for f in names},
            "data_sha": file_sha or {}, "a1_sha": a1_sha or {}}

    log("Corpus · saving …")
    for path, cols in ((P["memory"], mem), (P["queries"], {k: [q[k] for q in queries] for k in
                                                          ("qid", "instance_id", "repo", "files", "traj_id", "group", "text")})):
        tmp = path + ".tmp"
        pq.write_table(pa.table(cols), tmp, compression="zstd")
        os.replace(tmp, path)
    save_labels(P["labels"], labels)
    meta["seconds"] = round(time.time() - t0, 1)
    meta["checks"] = corpus_checks(meta)
    write_json_atomic(P["meta"], meta, indent=1)
    return meta


def corpus_checks(meta: dict) -> list:
    c, exp = meta["counts"], meta.get("expected") or {}
    chk = []

    def add(name, ok, detail):
        chk.append({"check": name, "pass": bool(ok), "detail": detail})

    same = {k: v for k, v in (meta.get("data_sha") or {}).items()}
    a1 = meta.get("a1_sha") or {}
    if a1:
        diff = [k for k, v in same.items() if a1.get(k) not in (None, v)]
        missing = [k for k in same if k not in a1]
        add("data files identical to those audited in A1b", not diff and not missing,
            f"{len(same) - len(diff) - len(missing)} / {len(same)} files identical" + (f"; differ: {diff}" if diff else "")
            + (f"; not in A1b: {missing}" if missing else ""))
    add("conversations and steps as counted in A1b",
        c["conversations"] == exp.get("conversations") and c["steps"] == exp.get("steps"),
        f"{c['conversations']:,} conversations, {c['steps']:,} steps (A1b: {exp.get('conversations')}, {exp.get('steps')})")
    add("every conversation parses", c["parse_failures"] == 0, f"{c['parse_failures']} failures")
    add(f"questions drawn: {meta.get('n_queries_target', c['questions'])}", c["questions"] == meta.get(
        "n_queries_target", c["questions"]), f"{c['questions']} questions, {c['held_out_tasks']} tasks held out")
    si = meta["split_integrity"]
    add("split integrity (no task or group on both sides; one question per group; seeded redraw identical)",
        all(si.values()), ", ".join(f"{k}={v}" for k, v in si.items()))
    lc = meta["label_check"]
    add("labels recomputed row by row agree", lc["n_mismatch"] == 0 and lc["questions_recomputed"] > 0,
        f"{lc['questions_recomputed']} questions × 3 labels, {lc['n_mismatch']} mismatches")
    cov = meta["labels"]["L1"]["coverage"]
    add("label sanity: ≥ 60 % of questions have a relevant memory (L1)", cov >= 0.6, f"coverage {cov:.3f}")
    return chk
