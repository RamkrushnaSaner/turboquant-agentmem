"""AgentMem Phase 3 · C1 — what to forget, and showing different attempts (protocol docs/AGENTMEM_P3_PROTOCOL.md §1).

    python -m experiments.stage_c1               # real run (reads A3–A5, never changes them; a GPU for the bug reports)
    python -m experiments.stage_c1 --synthetic   # offline pipeline check on A3–A5's synthetic outputs (NOT a result)
    python -m experiments.stage_c1 --status

Steps, each saved when done under results/c1/ (a restart repeats at most the step it was in):
  1. corpus — the new questions, their folds and labels; every memory's kind of step, text id, attempt, bug report;
  per model: 2. embed (every distinct bug report) → 3. features (nearest earlier memory, closeness to its report, past
  use) → 4. tuning (every arm and policy on A3's 1,500 questions);
  5. the choice (arm, policy) from both models' tuning, before any new question is scored;
  per model: 6. fold-0 … fold-9 (every arm and policy on the new questions, each fold with its own store) →
  7. verify (no peeking; a plain re-implementation);
  8. unit tests of the policies, report, figure, per-question file.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

from . import agentmem_data as D
from . import agentmem_embed as E
from . import agentmem_forget as G
from . import stage_a3 as S3
from . import stage_a4 as S4
from . import stage_b2 as B2
from . import swesmith as sw
from .checkpoint import RunLock, read_json, write_json_atomic
from .stage_a1_audit import read_tasks

ROOT = S4.ROOT
RESULTS = os.path.join(ROOT, "results")
MODELS = S4.MODELS
EXPECTED_A4, EXPECTED_A5 = B2.EXPECTED_A4, B2.EXPECTED_A5
EVAL_VERSION = "c1-eval-1"
JUDGE = G.FRACTIONS.index(1 / 4)            # the fraction that decides
SHARD = 1024
N_REPEAT, REPEAT_MIN = 250, 0.9999
N_RELABEL, N_PLAIN = 200, 100
REPRO_SHARE, REPRO_MEAN = 0.995, 1e-3
P3D_GAIN, P3F_SHARE, ARM_TIE = 0.02, 0.5, 1e-3
VERIFY_FOLD = 0
H5, H5_L2, H5_L3, USEFUL = (G.MEASURES.index(x) for x in ("hit5", "hit5_L2", "hit5_L3", "useful_attempts"))
CANDIDATES = [f"{p}/{s}" for p in G.POLICIES for s in G.SCOPES]
RANDOM = ("random-attempts", "random-steps")
SEEDS = [f"{r}#{o}" for r in RANDOM for o in range(G.N_RANDOM)]


def paths(synthetic: bool) -> dict:
    sfx = "_synthetic" if synthetic else ""
    d = os.path.join(RESULTS, "c1" + sfx)
    return {"dir": d, "a3": os.path.join(RESULTS, "a3" + sfx), "a5": os.path.join(RESULTS, "a5" + sfx),
            "corpus": os.path.join(d, "corpus"), "emb": os.path.join(d, "emb"), "report": os.path.join(d, "report.json"),
            "choice": os.path.join(d, "choice.json"), "per_question": os.path.join(d, "per_question.npz"),
            "fig": os.path.join(RESULTS, "figures", f"c1{sfx}_forgetting.png")}


def code_version() -> str:
    h = hashlib.sha256()
    for rel in ("experiments/agentmem_forget.py", "experiments/stage_c1.py", "experiments/agentmem_data.py",
                "experiments/agentmem_embed.py", "experiments/swesmith.py"):
        with open(os.path.join(ROOT, rel), "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


def steps_of(n_folds: int) -> list:
    return ["embed", "features", "tuning"] + [f"fold-{k}" for k in range(n_folds)] + ["verify"]


# ---------------------------------------------------------------------------------- 1 · corpus
def read_attempts(root: str) -> dict:
    """A3's parsed attempts, each conversation once (the first copy in file order), as agentmem_data.merge."""
    import pyarrow.parquet as pq

    att, seen = {c: [] for c in D.ATT_COLS}, set()
    for f in sw.TRAJ_FILES[D.SPLIT]:
        a = pq.read_table(os.path.join(D.paths(root)["parts"], os.path.basename(f).replace(".parquet", "")
                                       + ".attempts.parquet")).to_pydict()
        for j, k in enumerate(a["key"]):
            if k not in seen:
                seen.add(k)
                for c in D.ATT_COLS:
                    att[c].append(a[c][j])
    return att


def task_table(synthetic: bool, P: dict, meta: dict, log) -> tuple:
    if synthetic:
        files = {f: os.path.join(P["a3"], "data", f) for f in sw.TASK_FILES}
    else:
        cache = os.environ.get("TQ_LOCAL_DATA") or ("/content/hf_data" if os.path.isdir("/content") else
                                                    os.path.join(ROOT, "data_local"))
        log(f"  downloading the pinned task files (bug patches) to {cache} (local disk) …")
        files = sw.download(sw.TASK_REPO, sw.TASK_FILES, sw.TASK_REV, cache, log=lambda *a: None)
    want = meta.get("data_sha") or {}
    same = [sw.sha256_file(files[f]) == want.get(f"tasks/{f}") for f in sw.TASK_FILES]
    tasks, _ = read_tasks([files[f] for f in sw.TASK_FILES])
    return tasks, all(same), f"{sum(same)} / {len(same)} files identical"


def build_corpus(synthetic: bool, P: dict, fp: str, log) -> dict:
    """Everything that does not depend on an embedding. Saved under results/c1/corpus/."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    t0 = time.time()
    os.makedirs(P["corpus"], exist_ok=True)
    A = D.paths(P["a3"])
    meta = read_json(A["meta"], {})
    checks = []
    add = lambda no, name, ok, detail: checks.append({"check": f"{no} · {name}", "pass": bool(ok), "detail": detail})  # noqa: E731
    tasks, same, detail = task_table(synthetic, P, meta, log)
    add(1, "the task files (bug patches) are the ones A3 used", same, detail)
    att = read_attempts(P["a3"])
    log("  reading the memories …")
    mem = pq.read_table(A["memory"], columns=["traj_id", "instance_id", "repo", "step", "solved", "task_files", "chars",
                                              "text"]).to_pydict()
    old = pq.read_table(A["queries"]).to_pydict()
    old = [{k: old[k][i] for k in old} for i in range(len(old["qid"]))]
    n = len(mem["traj_id"])

    # questions, groups, folds
    in_memory = set(mem["instance_id"])
    n_groups = len({g for t, g in D.group_tasks(att, tasks).items() if t in in_memory})
    n_folds = G.N_FOLDS if n_groups >= 100 else 3
    qs, fold_of_group, groups = G.new_questions(att, tasks, in_memory, n_folds=n_folds)
    again, _ = D.choose_queries(att, tasks, groups, meta["n_queries_target"], D.SEED)
    same_old = [(q["instance_id"], q["traj_id"], q["text"]) for q in again] == [(q["instance_id"], q["traj_id"], q["text"])
                                                                                for q in old]
    # columns of the memories
    log(f"  {len(qs):,} new questions in {n_folds} folds; reading what each of {n:,} steps did …")
    attempts, attempt = np.unique(np.asarray(mem["traj_id"], dtype=object), return_inverse=True)
    repos = sorted(set(mem["repo"]) | {q["repo"] for q in old})
    rcode = {r: i for i, r in enumerate(repos)}
    tnames, task = np.unique(np.asarray(mem["instance_id"], dtype=object), return_inverse=True)
    fold_of_task = np.array([fold_of_group[groups[t]] for t in tnames], np.int8)
    order = np.lexsort((np.arange(n), attempt))
    start = np.r_[0, np.flatnonzero(np.diff(attempt[order])) + 1]
    size = np.diff(np.r_[start, n])
    step, n_steps, kind = np.empty(n, np.int32), np.empty(n, np.int32), np.empty(n, np.int8)
    step[order] = np.arange(n) - np.repeat(start, size)
    n_steps[order] = np.repeat(size, size)
    for a, s in zip(start, size):
        rows = order[a:a + s]
        kind[rows] = G.attempt_kinds([mem["text"][r] for r in rows])
    first = {}
    for j, (tid, ok) in enumerate(zip(att["traj_id"], att["in_tasks"])):
        if ok:
            first.setdefault(tid, j)
    text_of_attempt = [att["report"][first[t]] for t in attempts]
    reports, report_of_attempt = np.unique(np.asarray(text_of_attempt, dtype=object), return_inverse=True)
    reports = [str(r) for r in reports]
    rep_code = {r: i for i, r in enumerate(reports)}
    cols = {"attempt": attempt.astype(np.int32), "repo": np.array([rcode[r] for r in mem["repo"]], np.int32),
            "task": task.astype(np.int32), "fold": fold_of_task[task], "step": step, "n_steps": n_steps,
            "chars": np.asarray(mem["chars"], np.int32), "text_id": G.text_codes(mem["text"]), "kind": kind,
            "report": report_of_attempt[attempt].astype(np.int32), "solved": np.asarray(mem["solved"], bool)}

    # labels of the new questions, and the code's check against A3's
    log("  labels …")
    lab_mem = {k: mem[k] for k in ("repo", "instance_id", "solved", "task_files")}
    mine = D.labels_fast(old, lab_mem, tasks)
    saved = D.load_labels(A["labels"])
    diff = sum(not np.array_equal(mine[L][i], saved[L][i]) for L in D.LABELS for i in range(len(old)))
    add(3, "the label code gives A3's saved labels on A3's questions", diff == 0,
        f"{len(old):,} questions × 3 labels, {diff} different")
    labels = D.labels_fast(qs, lab_mem, tasks)
    rng = np.random.default_rng(D.SEED + 3)
    pick = np.sort(rng.choice(len(qs), min(N_RELABEL, len(qs)), replace=False))
    repo_arr = np.asarray(mem["repo"], dtype=object)
    bad = 0
    for i in pick:
        ref = D.labels_rowwise(qs[i], lab_mem, tasks, repo_arr)
        bad += any(not np.array_equal(ref[L], labels[L][i]) for L in D.LABELS)
    add(3, "new questions labelled again, row by row, by independent code", bad == 0 and len(pick) > 0,
        f"{len(pick)} questions × 3 labels, {bad} different")

    # integrity of questions and folds, from the tasks' own names
    members = {}
    for t, g in groups.items():
        members.setdefault(g, set()).add(t)
    leak = 0
    for k in range(n_folds):
        gone = set().union(*[members[g] for g, f in fold_of_group.items() if f == k])
        kept = {str(t) for t in tnames[np.unique(task[cols["fold"] != k])]}
        leak += len(gone & kept)
    q_fold = np.array([q["fold"] for q in qs], np.int8)
    q_task_in_store = sum(q["instance_id"] in {str(t) for t in tnames[fold_of_task != q["fold"]]} for q in qs[:200])
    old_groups = {q["group"] for q in old}
    text_ok = sum(q["text"] == att["report"][first[q["traj_id"]]] for q in qs)
    add(2, "no group of a fold has a memory in that fold's store; every group in exactly one fold",
        leak == 0 and q_task_in_store == 0 and set(fold_of_group) == {groups[t] for t in in_memory},
        f"{len(fold_of_group):,} groups, folds of {np.bincount(list(fold_of_group.values())).tolist()}, {leak} leaks")
    add(2, "A3's questions redrawn exactly; none of their groups is among the new ones; one question per group",
        same_old and not old_groups & set(fold_of_group) and len({q["group"] for q in qs}) == len(qs),
        f"redrawn {same_old}; {len(old_groups & set(fold_of_group))} shared groups; {len(qs):,} new questions")
    add(2, "a question's text is its attempt's bug report", text_ok == len(qs), f"{text_ok:,} / {len(qs):,}")

    group_code = {g: i for i, g in enumerate(sorted(fold_of_group))}
    g_of_row = np.array([group_code[groups[t]] for t in tnames])[task]
    o = np.argsort(g_of_row, kind="stable")
    cut = np.searchsorted(g_of_row[o], np.arange(len(group_code) + 1))
    own = [o[cut[group_code[q["group"]]]:cut[group_code[q["group"]] + 1]] for q in qs]
    elsewhere = [int((cols["repo"][rows] != rcode[q["repo"]]).sum()) for q, rows in zip(qs, own)]
    arrs = {**cols, "q_repo": np.array([rcode[q["repo"]] for q in qs], np.int32), "q_fold": q_fold,
            "q_report": np.array([rep_code[q["text"]] for q in qs], np.int32),
            "own_offsets": np.cumsum([0] + [len(x) for x in own]), "own_rows": np.concatenate(own).astype(np.int32),
            "old_repo": np.array([rcode[q["repo"]] for q in old], np.int32)}
    tmp = os.path.join(P["corpus"], "columns.tmp.npz")
    np.savez_compressed(tmp, **arrs)
    os.replace(tmp, os.path.join(P["corpus"], "columns.npz"))
    D.save_labels(os.path.join(P["corpus"], "labels.npz"), labels)
    for name, table in (("reports", {"text": reports}),
                        ("questions", {k: [q[k] for q in qs] for k in ("qid", "instance_id", "repo", "files", "traj_id",
                                                                       "group", "fold", "text")})):
        tmp = os.path.join(P["corpus"], name + ".parquet.tmp")
        pq.write_table(pa.table(table), tmp, compression="zstd")
        os.replace(tmp, os.path.join(P["corpus"], name + ".parquet"))
    kinds = np.bincount(kind, minlength=6)
    info = {"fingerprint": fp, "n_folds": n_folds, "attempts": [str(a) for a in attempts], "repos": repos, "checks": checks,
            "counts": {"memories": n, "attempts": len(attempts), "tasks": len(tnames), "repositories": len(set(mem["repo"])),
                       "groups": len(fold_of_group), "questions_new": len(qs), "questions_tuning": len(old),
                       "distinct_reports": len(reports), "attempts_without_report": sum(not t for t in text_of_attempt),
                       "identical_texts": int(n - len(np.unique(cols["text_id"]))),
                       "largest_repository": int(np.bincount(cols["repo"]).max()),
                       "groups_across_repositories": sum(x > 0 for x in elsewhere),
                       "their_memories_in_another_repository": sum(elsewhere),
                       "kinds": {str(k): int(c) for k, c in enumerate(kinds)}},
            "kind_by_solved": {str(k): round(float(cols["solved"][kind == k].mean()), 4) if c else None
                               for k, c in enumerate(kinds)},
            "seconds": round(time.time() - t0, 1)}
    write_json_atomic(os.path.join(P["corpus"], "info.json"), info, indent=1)
    return info


def load_corpus(P: dict) -> dict:
    import pyarrow.parquet as pq

    info = read_json(os.path.join(P["corpus"], "info.json"), {})
    z = np.load(os.path.join(P["corpus"], "columns.npz"))
    c = {k: z[k] for k in z.files}
    mem = G.Memory(**{k: c[k] for k in ("attempt", "repo", "task", "fold", "step", "n_steps", "chars", "text_id", "kind",
                                        "report", "solved")}, attempts=np.asarray(info["attempts"], dtype=object),
                   repos=info["repos"]).finish(info["n_folds"])
    reports = pq.read_table(os.path.join(P["corpus"], "reports.parquet")).to_pydict()["text"]
    own = [c["own_rows"][a:b] for a, b in zip(c["own_offsets"][:-1], c["own_offsets"][1:])]
    full = D.load_labels(os.path.join(P["corpus"], "labels.npz"))
    return {"info": info, "mem": mem, "F": info["n_folds"], "reports": reports,
            "report_ok": np.array([len(t) > 0 for t in reports]), "q_repo": c["q_repo"], "q_fold": c["q_fold"],
            "q_report": c["q_report"], "own": own, "old_repo": c["old_repo"],
            "new": G.Judge(G.drop_fold(full, c["q_fold"], mem.fold), mem.n), "full_L1": full["L1"],
            "old_labels": D.load_labels(D.paths(P["a3"])["labels"])}


# ---------------------------------------------------------------------------------- 2 · embed the bug reports
def report_store(P: dict, key: str, spec, reports: list, synthetic: bool, log):
    shard = 16 if synthetic else SHARD
    fp = E.spec_fingerprint(spec, D.texts_sha(reports), shard)
    return (E.ShardStore(os.path.join(P["emb"], key), len(reports), spec.dim, shard, fp, log),
            E.order_by_length([len(t) for t in reports]))


def embed_reports(P: dict, key: str, e: dict, C: dict, old_texts: list, dev: dict, synthetic: bool, log) -> dict:
    spec, prec = e["spec"], e["precision"]
    if not E.runnable(prec, dev):
        raise SystemExit(f"{key}: A3's embeddings use {prec}, which needs a GPU (this runtime: {dev['name']}). "
                         "Runtime → Change runtime type → T4 GPU, then Run all; everything saved is kept.")
    store, plan = report_store(P, key, spec, C["reports"], synthetic, log)
    make = lambda: E.HFEncoder(spec, dev["device"], prec, E.default_budget(dev), os.environ.get("TQ_MODEL_CACHE"), log)  # noqa: E731
    run = E.embed_store(store, C["reports"], plan, make, spec.query_prefix, log, f"{key} bug reports")
    R = store.load(plan)
    norm = E.norms_and_offset(R)
    pick = S3.spread_sample(np.asarray([len(t) for t in old_texts]), min(N_REPEAT, len(old_texts)), 8)
    enc = make()
    again = enc.encode([old_texts[i] for i in pick], spec.query_prefix)
    enc.close()
    rep = E.agreement(e["Q"][pick], again)
    tot = E.manifest_totals(store)
    ok = bool(rep["finite"] and rep["min"] >= REPEAT_MIN and norm["finite"] and norm["max_norm_deviation"] <= E.NORM_TOL
              and tot["rows"] == len(C["reports"]) == R.shape[0])
    log(f"    {len(C['reports']):,} distinct bug reports embedded; {len(pick)} of A3's questions again: minimum cosine "
        f"{rep['min']:.6f}")
    return {"reports": len(C["reports"]), "rows_stored": int(tot["rows"]), "repeat_min": rep["min"], "repeat_n": len(pick),
            "max_norm_deviation": norm["max_norm_deviation"], "gpu": dev["name"], "precision": prec, "ok": ok,
            **{k: v for k, v in run.items() if k in ("shards_new", "seconds", "tokens", "fallback_rows")}}


# ---------------------------------------------------------------------------------- 3 · features
def compute_features(C: dict, X, R, Q, device, only=None) -> G.Features:
    return G.Features(C["mem"], C["F"]).compute(X, R, C["report_ok"], Q, C["q_repo"], C["own"], C["q_fold"], device,
                                                only=only)


def load_features(P: dict, key: str, C: dict) -> G.Features:
    a = B2.load_arrays(P, key, "features")
    f = G.Features(C["mem"], C["F"])
    f.neighbour, f.report, f.use, f.no_report = a["neighbour"], a["report"], a["use"], a["no_report"]
    return f


# ---------------------------------------------------------------------------------- 4–6 · orders and answers
def orders(C: dict, feats: G.Features, k: int | None, rel: list, q_repo_rel: np.ndarray) -> tuple:
    """Keep orders of every candidate for the store S_k. rel: the tuning questions' relevant rows the learned value may
    use. Returns ({name: position}, the fitted model)."""
    mem = C["mem"]
    col = feats.store(k)
    model = G.fit_value(G.feature_matrix(mem, col), col["in"], mem.repo, q_repo_rel, rel)
    return G.policy_orders(mem, col, model), model


def answers(C: dict, X, Q, q_repo, qids, judge: G.Judge, fold: int | None, positions: dict, device) -> np.ndarray:
    """(names, fractions, questions, measures) — the plain top 10 of what each order keeps."""
    mem = C["mem"]
    got = G.ranked_pools(X, Q, mem, q_repo, fold, positions, G.FRACTIONS, device, G.TAKE, everything=False)
    out = np.zeros((len(positions), len(G.FRACTIONS), len(Q), len(G.MEASURES)), np.float32)
    for i, a in enumerate(positions):
        for j, f in enumerate(G.FRACTIONS):
            top = got[(a, f)][0]
            depth = np.where(top >= 0, np.arange(1, G.TAKE + 1), 0)
            out[i, j] = judge.measure(qids, top, depth, mem.attempt)
    return out


def arm_answers(C: dict, X, Q, q_repo, qids, judge, fold, device, arms=G.ARMS, position=None) -> np.ndarray:
    """(arms, questions, measures) with nothing forgotten, or (arms, fractions, questions, measures) of one policy."""
    mem = C["mem"]
    pos = {} if position is None else {"p": position}
    got = G.ranked_pools(X, Q, mem, q_repo, fold, pos, G.FRACTIONS, device, G.POOL, everything=position is None)
    res = []
    for arm in arms:
        one = [judge.measure(qids, *G.take(arm, pool, score, mem, X), mem.attempt) for pool, score in got.values()]
        res.append(one[0] if position is None else np.stack(one))
    return np.stack(res)


def kept_counts(positions: dict, size: int) -> dict:
    """Memories kept by every order at every fraction, against ⌊f·|S|⌋ (whole attempts: at most, by less than one)."""
    want = [int(np.floor(f * size + 1e-9)) for f in G.FRACTIONS]
    bad = 0
    short = 0
    for a, p in positions.items():
        for w in want:
            c = int((p < w).sum())
            if a.startswith("random-attempts"):
                short = max(short, w - c)
                bad += c > w
            else:
                bad += c != w
    return {"wrong": bad, "largest_shortfall_whole_attempts": short, "store": size, "limits": want}


def order_sha(p: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(p).tobytes()).hexdigest()[:16]


def tuning(C: dict, feats: G.Features, X, Q, device, log) -> tuple:
    """Every arm and candidate on A3's questions; the learned value never scores a question it was fitted to."""
    mem, lab, qr = C["mem"], C["old_labels"], C["old_repo"]
    m = len(qr)
    judge, qids = G.Judge(lab, mem.n), np.arange(m)
    part = np.random.default_rng(G.derive_seed(G.SEED, "c1-crossfit")).permutation(m) % G.N_CV
    arms = arm_answers(C, X, Q, qr, qids, judge, None, device)
    inside = np.ones(mem.n, bool)
    names = CANDIDATES + SEEDS
    pol = np.zeros((len(names), len(G.FRACTIONS), m, len(G.MEASURES)), np.float32)
    base = G.random_orders(mem, inside)
    pos, _ = orders(C, feats, None, [lab["L1"][q] for q in range(m)], qr)
    fixed = {a: pos[a] for a in CANDIDATES if not a.startswith("learned/")} | {a: base[a] for a in SEEDS}
    budget = kept_counts(fixed, mem.n)
    got = answers(C, X, Q, qr, qids, judge, None, fixed, device)
    for i, a in enumerate(fixed):
        pol[names.index(a)] = got[i]
    for p in range(G.N_CV):
        train, test = np.flatnonzero(part != p), np.flatnonzero(part == p)
        if not len(test):
            continue
        pos, _ = orders(C, feats, None, [lab["L1"][q] for q in train], qr[train])
        mine = {a: v for a, v in pos.items() if a.startswith("learned/")}
        budget["wrong"] += kept_counts(mine, mem.n)["wrong"]
        got = answers(C, X, Q[test], qr[test], test, judge, None, mine, device)
        for i, a in enumerate(mine):
            pol[names.index(a)][:, test] = got[i]
    log(f"    tuning: exact Hit@5 {mean(arms[0][:, H5], judge.has['L1']):.4f}")
    top6 = G.ranked_pools(X, Q, mem, qr, None, {}, G.FRACTIONS, device, 6)[("everything", 1.0)][1]
    gap = np.where(np.isfinite(top6[:, 5]), top6[:, 4] - np.where(np.isfinite(top6[:, 5]), top6[:, 5], 0), np.inf)
    return {"arms": arms, "pol": pol, "has": np.stack([judge.has[L] for L in D.LABELS]), "gap_5_6": gap}, {"budget": budget}


def mean(v: np.ndarray, mask: np.ndarray) -> float:
    return float(np.asarray(v, np.float64)[mask].mean()) if mask.any() else 0.0


def choose(tunings: dict) -> dict:
    """The arm and the policy, from the tuning questions of both models (protocol §1.3, §1.4)."""
    arm_h = {a: float(np.mean([mean(t["arms"][i][:, H5], t["has"][0]) for t in tunings.values()]))
             for i, a in enumerate(G.ARMS)}
    arm_u = {a: float(np.mean([mean(t["arms"][i][:, USEFUL], t["has"][0]) for t in tunings.values()]))
             for i, a in enumerate(G.ARMS)}
    top = max(arm_h.values())
    near = [a for a in G.ARMS if arm_h[a] >= top - ARM_TIE]
    arm = max(near, key=lambda a: arm_u[a])
    pol_h = {a: float(np.mean([mean(t["pol"][i][JUDGE][:, H5], t["has"][0]) for t in tunings.values()]))
             for i, a in enumerate(CANDIDATES)}
    return {"arm": arm, "policy": max(CANDIDATES, key=lambda a: pol_h[a]), "arm_hit5": arm_h, "arm_useful": arm_u,
            "policy_hit5": pol_h, "arms_within_tie": near}


def fold_orders(C: dict, feats: G.Features, k: int, policy: str) -> tuple:
    mem, lab = C["mem"], C["old_labels"]
    pos, model = orders(C, feats, k, lab["L1"], C["old_repo"])
    inside = mem.fold != k
    base = G.random_orders(mem, inside)
    pos = {**{a: pos[a] for a in CANDIDATES}, **{a: base[a] for a in SEEDS}}
    pos["solved-first"] = G.solved_first(mem, pos[policy], inside)
    return pos, model, inside


def one_fold(C: dict, feats: G.Features, X, Q, k: int, choice: dict, device) -> tuple:
    qids = np.flatnonzero(C["q_fold"] == k)
    pos, model, inside = fold_orders(C, feats, k, choice["policy"])
    judge, qr = C["new"], C["q_repo"][qids]
    arms = arm_answers(C, X, Q[qids], qr, qids, judge, k, device)
    pol = answers(C, X, Q[qids], qr, qids, judge, k, pos, device)
    combo = arm_answers(C, X, Q[qids], qr, qids, judge, k, device, arms=(choice["arm"],), position=pos[choice["policy"]])[0]
    info = {"questions": len(qids), "store": int(inside.sum()), "budget": kept_counts(pos, int(inside.sum())),
            "orders": {a: order_sha(p) for a, p in pos.items()},
            "learned": {"weights": dict(zip(G.FEATURES, np.round(model["beta"], 4).tolist())), "questions": model["questions"]}}
    return {"qids": qids, "arms": arms, "pol": pol, "combo": combo}, info


# ---------------------------------------------------------------------------------- 7 · verify
def noisy(C: dict, k: int, X, R, Q, seed: int = 99) -> tuple:
    """The corpus with everything of fold k replaced by noise: its memories (vectors, texts, kinds, lengths), its bug
    reports and its questions."""
    rng = np.random.default_rng(seed)
    mem = C["mem"]
    out = mem.fold == k
    unit = lambda n, d: (lambda v: v / np.linalg.norm(v, axis=1, keepdims=True))(rng.standard_normal((n, d)))  # noqa: E731
    X2, R2, Q2 = X.copy(), R.copy(), Q.copy()
    X2[out] = unit(int(out.sum()), X.shape[1])
    mine = np.unique(mem.report[out])
    only_k = np.setdiff1d(mine, np.unique(mem.report[~out]))
    R2[only_k] = unit(len(only_k), R.shape[1])
    qk = C["q_fold"] == k
    Q2[qk] = unit(int(qk.sum()), Q.shape[1])
    text, kind, chars = mem.text_id.copy(), mem.kind.copy(), mem.chars.copy()
    text[out] = mem.text_id.max() + 1 + rng.integers(0, max(1, out.sum() // 2), int(out.sum()))
    kind[out], chars[out] = rng.integers(0, 6, int(out.sum())), rng.integers(1, 10_000, int(out.sum()))
    m2 = G.Memory(mem.attempt, mem.repo, mem.task, mem.fold, mem.step, mem.n_steps, chars, text, kind, mem.report, mem.solved,
                  mem.attempts, mem.repos).finish(C["F"])
    return {**C, "mem": m2}, X2, R2, Q2, {"memories": int(out.sum()), "reports": len(only_k), "reports_shared": int(
        len(mine) - len(only_k)), "questions": int(qk.sum())}


def plain_ranking(C: dict, X, q: np.ndarray, repo: int, k: int) -> list:
    """One question's repository in S_k, best first: [(−score, row)], written plainly with NumPy."""
    mem = C["mem"]
    rows = [int(r) for r in np.flatnonzero(mem.repo == repo) if mem.fold[r] != k]
    s = np.round(X[rows].astype(np.float64) @ q.astype(np.float64) * 2.0**40) / 2.0**40
    return sorted(zip((-s).tolist(), rows))


def plain_take(C: dict, X, ranked: list, arm: str) -> tuple:
    """The memories an arm shows, by walking the ranked list in plain Python. Returns (rows, a near-tie may decide)."""
    mem = C["mem"]
    near = any(0 < b[0] - a[0] < 1e-10 for a, b in zip(ranked[:G.POOL], ranked[1:G.POOL + 1]))
    got = []
    if arm.startswith("mmr"):
        lam = int(arm[3:]) / 100
        left = [(r, -v) for v, r in ranked[:G.MMR_POOL]]
        vec = {r: X[r].astype(np.float64) / np.linalg.norm(X[r].astype(np.float64)) for r, _ in left}
        while left and len(got) < G.TAKE:
            val = [lam * v - (1 - lam) * (max(float(vec[r] @ vec[t]) for t in got) if got else 0.0) for r, v in left]
            i = max(range(len(left)), key=lambda j: (val[j], -j))
            near |= sum(abs(x - val[i]) < 1e-10 for x in val) > 1
            got.append(left.pop(i)[0])
        return got, near
    for _, r in ranked[:G.POOL]:
        if len(got) == G.TAKE:
            break
        if arm != "plain" and any(mem.text_id[r] == mem.text_id[t] for t in got):
            continue
        if arm in ("att2", "att1") and sum(mem.attempt[r] == mem.attempt[t] for t in got) >= int(arm[-1]):
            continue
        if arm == "task1" and any(mem.task[r] == mem.task[t] for t in got):
            continue
        got.append(r)
    return got, near


def verify(C: dict, feats: G.Features, X, R, Q, choice: dict, saved: dict, device, log) -> dict:
    """Checks 6 and 8 for one model."""
    k = VERIFY_FOLD
    pos, _, _ = fold_orders(C, feats, k, choice["policy"])
    same = sum(order_sha(p) == saved["orders"][a] for a, p in pos.items())
    # both sides computed now, on this device: another GPU after a disconnect rounds the saved features differently
    clean, _, _ = fold_orders(C, compute_features(C, X, R, Q, device, only=k), k, choice["policy"])
    C2, X2, R2, Q2, replaced = noisy(C, k, X, R, Q)
    noise, _, _ = fold_orders(C2, compute_features(C2, X2, R2, Q2, device, only=k), k, choice["policy"])
    peek = [a for a in clean if not np.array_equal(clean[a], noise[a])]
    del X2, R2, Q2, C2
    log(f"    no peeking: fold {k} replaced by noise — {len(clean) - len(peek)} / {len(clean)} orders identical")
    # the plain re-implementation: arms on questions of all folds, orders on questions of one fold
    rng = np.random.default_rng(G.derive_seed(G.SEED, "c1-plain"))
    mem, judge = C["mem"], C["new"]
    m = len(C["q_repo"])
    some = np.sort(rng.choice(m, min(N_PLAIN, m), replace=False))
    bad, excused, compared = [], 0, 0

    def compare(name, q, fast, arm, ranked):
        nonlocal excused, compared
        ref, near = plain_take(C, X, ranked, arm)
        compared += 1
        useful = [r for r in ref[:5] if r in relevant[q]]
        meas = judge.measure(np.array([q]), np.asarray(fast)[None, :], np.zeros((1, G.TAKE), np.int64), mem.attempt)[0]
        if [int(r) for r in fast if r >= 0] == ref:
            if meas[H5] != float(bool(useful)) or meas[USEFUL] != len({int(mem.attempt[r]) for r in useful}):
                bad.append(f"{name}/q{q}/measures")
        elif near:
            excused += 1
        else:
            bad.append(f"{name}/q{q}")

    here = np.flatnonzero(C["q_fold"] == k)
    here = np.sort(rng.choice(here, min(N_PLAIN, len(here)), replace=False))
    relevant = {int(q): {int(r) for r in C["full_L1"][q] if mem.fold[r] != C["q_fold"][q]} for q in np.union1d(some, here)}
    for f in range(C["F"]):
        qq = some[C["q_fold"][some] == f]
        if not len(qq):
            continue
        pool, score = G.ranked_pools(X, Q[qq], mem, C["q_repo"][qq], f, {}, G.FRACTIONS, device, G.POOL)[("everything", 1.0)]
        rank = {int(q): plain_ranking(C, X, Q[q], C["q_repo"][q], f) for q in qq}
        for arm in G.ARMS:
            top, _ = G.take(arm, pool, score, mem, X)
            for j, q in enumerate(qq):
                compare(arm, int(q), top[j], arm, rank[int(q)])
    names = [choice["policy"], "random-attempts#0", "random-steps#0"]
    got = G.ranked_pools(X, Q[here], mem, C["q_repo"][here], k, {a: pos[a] for a in names}, G.FRACTIONS, device, G.TAKE,
                         everything=False)
    w = int(np.floor(G.FRACTIONS[JUDGE] * (mem.fold != k).sum() + 1e-9))
    for j, q in enumerate(here):
        rank = plain_ranking(C, X, Q[q], C["q_repo"][q], k)
        for a in names:
            compare(a, int(q), got[(a, G.FRACTIONS[JUDGE])][0][j], "plain", [x for x in rank if pos[a][x[1]] < w])
    log(f"    plain re-implementation: {compared - len(bad) - excused} / {compared} lists identical, {excused} near-ties")
    return {"replaced": replaced, "orders": len(pos), "orders_changed_by_noise": peek,
            "orders_equal_to_the_saved_ones": same, "plain_compared": compared, "plain_different": bad[:20],
            "plain_near_ties": excused, "peek_ok": not peek,
            "plain_ok": not bad and excused <= 0.02 * compared}


def policy_tests() -> dict:
    """Check 9: the unit tests of the policies, arms and folds."""
    r = subprocess.run([sys.executable, "-m", "pytest", "tests/test_agentmem_forget.py", "-q", "--color=no", "-p",
                        "no:cacheprovider"], capture_output=True, text=True, cwd=ROOT)
    line = ([x for x in r.stdout.splitlines() if " passed" in x or " failed" in x][-1:] or ["no summary"])[0]
    return {"ok": r.returncode == 0, "summary": line, "tail": "" if r.returncode == 0 else r.stdout[-3000:]}


# ---------------------------------------------------------------------------------- the run
def run(synthetic: bool = False, log=print) -> int:
    with RunLock(f"tq_c1_{os.getuid() if hasattr(os, 'getuid') else 0}"):
        return _run(synthetic, log)


def _run(synthetic: bool, log) -> int:
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    S3.quiet_libraries()
    t0 = time.time()
    P = paths(synthetic)
    os.makedirs(P["dir"], exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = E.device_info()
    checks = []

    def add(name, ok, detail):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})
        log(f"  [{'PASS' if ok else 'FAIL'}] {name} — {detail}")

    log("0 · inputs …")
    code4 = S4.code_version()
    add("1 · A4's code (it makes the random orders) is version " + EXPECTED_A4 if not synthetic else "1 · A4's code present",
        synthetic or code4 == EXPECTED_A4, f"A4 code here {code4}")
    rep5 = read_json(os.path.join(P["a5"], "report.json"), None)
    pq5 = os.path.join(P["a5"], "per_question.npz")
    add(f"1 · A5's report passes{'' if synthetic else ', is version ' + EXPECTED_A5}, and its per-question file is there",
        bool(rep5) and rep5.get("all_pass") and rep5.get("synthetic") == synthetic and os.path.exists(pq5)
        and (synthetic or rep5.get("version") == EXPECTED_A5),
        "missing" if not rep5 else f"version {rep5.get('version')}, all checks passed {rep5.get('all_pass')}, "
        f"per_question.npz {'found' if os.path.exists(pq5) else 'MISSING'}")
    meta3 = read_json(D.paths(P["a3"])["meta"], None)
    add("1 · A3's corpus is there", bool(meta3), "missing" if not meta3 else f"memory {meta3['memory_sha']}")
    if not all(c["pass"] for c in checks):
        log("\nSOME CHECKS FAILED — C1 needs A3–A5's results in this project folder.")
        return 1
    vers = code_version()
    fpc = hashlib.sha256(json.dumps({"code": vers, "mem": meta3["memory_sha"], "q": meta3["queries_sha"],
                                     "synthetic": synthetic}, sort_keys=True).encode()).hexdigest()[:16]
    info = read_json(os.path.join(P["corpus"], "info.json"), {}) or {}
    log("1 · corpus: the new questions, their folds and labels, what each step did …")
    if info.get("fingerprint") != fpc:
        info = build_corpus(synthetic, P, fpc, log)
    else:
        log("  saved earlier (kept)")
    for c in info["checks"]:
        add(c["check"], c["pass"], c["detail"])
    saved = S4.RESULTS, S4.FIGS
    try:
        S4.RESULTS, S4.FIGS = RESULTS, os.path.join(RESULTS, "figures")
        inp = S4.load_inputs(synthetic, log)
    finally:
        S4.RESULTS, S4.FIGS = saved
    for c in inp["checks"]:
        add("1 · " + c["check"], c["pass"], c["detail"])
    if not all(c["pass"] for c in checks):
        log("\nSOME CHECKS FAILED (inputs or questions).")
        return 1
    import pyarrow.parquet as pq

    old_texts = pq.read_table(D.paths(P["a3"])["queries"], columns=["text"]).to_pydict()["text"]
    C = load_corpus(P)
    n = C["info"]["counts"]
    log(f"  {n['questions_new']:,} new questions, {n['questions_tuning']:,} for tuning, {n['groups']:,} groups in {C['F']} "
        f"folds; steps by kind (0–5) {list(n['kinds'].values())}; largest repository {n['largest_repository']:,}; "
        f"{n['groups_across_repositories']:,} groups span repositories ({n['their_memories_in_another_repository']:,} "
        "memories outside their question's repository)")
    done = {}

    def prepare(key):
        """Fingerprint, saved steps and loaders of one model."""
        e = inp["emb"][key]
        fp = hashlib.sha256(json.dumps({"eval": EVAL_VERSION, "corpus": fpc, "a3": e["fingerprint"]},
                                       sort_keys=True).encode()).hexdigest()[:16]
        return fp, B2.load_steps(P, key, fp)

    def step(key, fp, name, fn):
        if name in done[key]:
            return
        log(f"  {key} · {name} …")
        t = time.time()
        res = fn()
        res["seconds_step"] = round(time.time() - t, 1)
        B2.save_step(P, key, name, res, fp)
        done[key][name] = read_json(B2.steps_path(P, key), {})[name]

    def reports_of(key):
        store, plan = report_store(P, key, inp["emb"][key]["spec"], C["reports"], synthetic, log)
        return store.load(plan)

    # 2–4 per model
    fps = {}
    for key in MODELS:
        fps[key], done[key] = prepare(key)
        e = inp["emb"][key]
        todo = [s for s in steps_of(C["F"]) if s not in done[key]]
        log(f"{key}: {len(steps_of(C['F'])) - len(todo)} / {len(steps_of(C['F']))} steps saved earlier")
        step(key, fps[key], "embed", lambda: embed_reports(P, key, e, C, old_texts, dev, synthetic, log))

        def do_features():
            R = reports_of(key)
            f = compute_features(C, e["X"], R, R[C["q_report"]].astype(np.float32), device)
            B2.save_arrays(P, key, "features", neighbour=f.neighbour, report=f.report, use=f.use, no_report=f.no_report)
            return {"mean_cosine_to_own_report": float(f.report[~f.no_report].mean()),
                    "share_with_a_copy_above_0.99": float((f.neighbour.max(1) > 0.99).mean()),
                    "share_never_used": float((f.use[:, -1] == 0).mean())}

        step(key, fps[key], "features", do_features)

        def do_tuning():
            arrs, r = tuning(C, load_features(P, key, C), e["X"], e["Q"], device, log)
            B2.save_arrays(P, key, "tuning", **arrs)
            return r

        step(key, fps[key], "tuning", do_tuning)

    # 5 the choice, from the tuning questions only
    tunings = {key: B2.load_arrays(P, key, "tuning") for key in MODELS}
    choice = {**choose(tunings), "fingerprints": fps}
    before = read_json(P["choice"], None)
    if before is None or before.get("fingerprints") != fps:
        write_json_atomic(P["choice"], choice, indent=1)
    elif (before["arm"], before["policy"]) != (choice["arm"], choice["policy"]):
        raise RuntimeError("the saved choice differs from the one the saved tuning gives")
    log(f"5 · chosen on the tuning questions: arm {choice['arm']}, policy {choice['policy']} (kept 1/4: Hit@5 "
        f"{choice['policy_hit5'][choice['policy']]:.4f})")

    # 6–7 per model
    for key in MODELS:
        e = inp["emb"][key]
        if all(s in done[key] for s in steps_of(C["F"])):
            continue
        feats = load_features(P, key, C)
        R = reports_of(key)
        Q = R[C["q_report"]].astype(np.float32)
        for k in range(C["F"]):
            def do_fold():
                arrs, r = one_fold(C, feats, e["X"], Q, k, choice, device)
                B2.save_arrays(P, key, f"fold-{k}", **arrs)
                return r

            step(key, fps[key], f"fold-{k}", do_fold)
        step(key, fps[key], "verify", lambda: verify(C, feats, e["X"], R, Q, choice, done[key][f"fold-{VERIFY_FOLD}"],
                                                     device, log))
        del feats, R, Q
        if device.type == "cuda":
            torch.cuda.empty_cache()
    log("unit tests of the policies …")
    ut = policy_tests()
    log(f"  {ut['summary']}")
    log("report …")
    rep = report(P, C, done, tunings, choice, ut, checks, np.load(pq5), synthetic, vers, code4, rep5, device, t0)
    write_json_atomic(P["report"], rep, indent=1, default=float)
    print_report(rep)
    return 0 if rep["all_pass"] else 1


# ---------------------------------------------------------------------------------- the report
def gather(P: dict, C: dict, key: str) -> dict:
    """The folds' arrays in question order: arms (arms, m, measures), pol (names, fractions, m, measures), combo."""
    m = len(C["q_repo"])
    names = CANDIDATES + SEEDS + ["solved-first"]
    M, B = len(G.MEASURES), len(G.FRACTIONS)
    arms, pol, combo = np.full((len(G.ARMS), m, M), np.nan, np.float32), np.full((len(names), B, m, M), np.nan, np.float32), \
        np.full((B, m, M), np.nan, np.float32)
    for k in range(C["F"]):
        a = B2.load_arrays(P, key, f"fold-{k}")
        q = a["qids"]
        arms[:, q], pol[:, :, q], combo[:, q] = a["arms"], a["pol"], a["combo"]
    rnd = {r: pol[[names.index(f"{r}#{o}") for o in range(G.N_RANDOM)]].mean(0) for r in RANDOM}
    return {"arms": arms, "pol": {**{a: pol[names.index(a)] for a in CANDIDATES + ["solved-first"]}, **rnd}, "combo": combo,
            "seeds": {a: pol[names.index(a)] for a in SEEDS}}


def above_zero(b: dict) -> bool:
    return b["lo"] > 0 and b["lo_repo"] > 0


def model_results(A: dict, C: dict, choice: dict) -> dict:
    has, repo = C["new"].has, C["q_repo"]
    col = {"L1": H5, "L2": H5_L2, "L3": H5_L3}
    h1 = has["L1"]
    plain = A["arms"][0]
    out = {"questions": {L: int(has[L].sum()) for L in D.LABELS}, "all": {L: mean(plain[:, col[L]], has[L]) for L in D.LABELS}}
    full = lambda v: {**{x: mean(v[:, j], h1) for j, x in enumerate(G.MEASURES) if x not in ("hit5_L2", "hit5_L3")},  # noqa: E731
                      "hit5_L2": mean(v[:, H5_L2], has["L2"]), "hit5_L3": mean(v[:, H5_L3], has["L3"])}
    depth = lambda v: {"depth5_median": float(np.median(v[h1, -1])), "depth5_p95": float(np.quantile(v[h1, -1], 0.95)),  # noqa: E731
                       "fewer_than_5": float((v[h1, -1] == 0).mean())}
    out["arms"] = {a: {**full(A["arms"][i]), **depth(A["arms"][i]),
                       "minus_plain": G.boot((A["arms"][i] - plain)[h1, H5], repo[h1])} for i, a in enumerate(G.ARMS)}
    out["forgetting"] = {}
    for j, f in enumerate(G.FRACTION_NAMES):
        better = {L: max(RANDOM, key=lambda r: mean(A["pol"][r][j][:, col[L]], has[L])) for L in D.LABELS}
        rnd = {L: A["pol"][better[L]][j][:, col[L]] for L in D.LABELS}
        rows = {}
        for a in CANDIDATES + ["solved-first"] + list(RANDOM):
            v = A["pol"][a][j]
            rows[a] = {**full(v), "minus_random": G.boot((v[:, H5] - rnd["L1"])[h1], repo[h1])}
        v = A["pol"][choice["policy"]][j]
        out["forgetting"][f] = {
            "better_random": better, "random": {L: mean(rnd[L], has[L]) for L in D.LABELS}, "policies": rows,
            "seeds_hit5": {a: mean(A["seeds"][a][j][:, H5], h1) for a in SEEDS},
            "chosen_share_recovered": G.boot_share(v[h1, H5], rnd["L1"][h1], plain[h1, H5], repo[h1]),
            "chosen_minus_random_L2": G.boot((v[:, H5_L2] - rnd["L2"])[has["L2"]], repo[has["L2"]]),
            "chosen_minus_random_L3": G.boot((v[:, H5_L3] - rnd["L3"])[has["L3"]], repo[has["L3"]]),
            "chosen_with_arm": {**full(A["combo"][j]), "minus_plain": G.boot((A["combo"][j] - v)[h1, H5], repo[h1])}}
    return out


def reproduction(tun: dict, a5: dict, key: str) -> dict:
    """Check 5: exact search over everything and A4's random orders, on A3's questions."""
    from . import agentmem_eval as V

    ref = a5[f"{key}/a4/fp32/hit5_repo"]
    has = tun["has"][0]
    names = CANDIDATES + SEEDS
    mine = {1.0: tun["arms"][0][:, H5]}
    for j, f in enumerate(G.FRACTIONS):
        mine[f] = tun["pol"][[names.index(f"random-attempts#{o}") for o in range(G.N_RANDOM)], j][:, :, H5].mean(0)
    rows = {}
    for f, v in mine.items():
        r = ref[V.BUDGETS.index(f)]
        differ = np.flatnonzero(np.abs(v - r) >= 1e-6)
        rows[str(f)] = {"share_identical": 1 - len(differ) / len(v), "mean": mean(v, has), "a4_mean": mean(r, has),
                        "different": differ[:50].tolist(),              # with everything kept: is it a tie at rank 5?
                        "different_with_ranks_5_6_tied": int((tun["gap_5_6"][differ] < 1e-6).sum())}
    ok = all(r["share_identical"] >= REPRO_SHARE and abs(r["mean"] - r["a4_mean"]) <= REPRO_MEAN for r in rows.values())
    return {"rows": rows, "ok": bool(ok)}


def report(P: dict, C: dict, done: dict, tunings: dict, choice: dict, ut: dict, checks: list, a5: dict, synthetic: bool,
           vers: str, code4: str, rep5: dict, device, t0: float) -> dict:
    import torch

    def add(no, name, ok, detail):
        checks.append({"check": f"{no} · {name}", "pass": bool(ok), "detail": detail})

    arrs = {"q_repo": C["q_repo"], "q_fold": C["q_fold"], **{f"has_{L}": C["new"].has[L] for L in D.LABELS}}
    res, tune = {}, {}
    folds = [f"fold-{k}" for k in range(C["F"])]
    for key in MODELS:
        d = done[key]
        e = d["embed"]
        add(4, f"{key}: every distinct bug report embedded once; {e['repeat_n']} of A3's questions embedded again agree",
            e["ok"], f"{e['rows_stored']:,} / {e['reports']:,}; minimum cosine {e['repeat_min']:.6f} (≥ {REPEAT_MIN}); norms "
            f"within {e['max_norm_deviation']:.1e}")
        t = tunings[key]
        r = reproduction(t, a5, key)
        add(5, f"{key}: exact search and random forgetting give A4's answers on A3's questions", r["ok"],
            "; ".join(f"{f}: {x['share_identical']:.4f} identical, {x['mean']:.4f} vs {x['a4_mean']:.4f}"
                      for f, x in r["rows"].items()))
        v = d["verify"]
        add(6, f"{key}: no peeking — fold {VERIFY_FOLD}'s questions, bug reports and memories replaced by noise change "
            "nothing that is kept", v["peek_ok"],
            f"{v['orders'] - len(v['orders_changed_by_noise'])} / {v['orders']} orders identical (replaced "
            f"{v['replaced']['memories']:,} memories, {v['replaced']['reports']:,} reports, {v['replaced']['questions']:,} "
            f"questions; {v['replaced']['reports_shared']} reports shared with the store)")
        wrong = d["tuning"]["budget"]["wrong"] + sum(d[f]["budget"]["wrong"] for f in folds)
        longest = int(C["mem"].n_steps.max())
        short = max(d[f]["budget"]["largest_shortfall_whole_attempts"] for f in folds)
        add(7, f"{key}: every policy keeps exactly ⌊f·|S|⌋ memories (whole attempts: at most, by less than one attempt)",
            wrong == 0 and short < longest, f"{wrong} wrong; whole attempts at most {short} short (longest attempt {longest})")
        add(8, f"{key}: a plain re-implementation gives the same lists and measures", v["plain_ok"],
            f"{v['plain_compared']} lists, {len(v['plain_different'])} different, {v['plain_near_ties']} near-ties")
        A = gather(P, C, key)
        whole = not np.isnan(A["arms"]).any() and all(not np.isnan(x).any() for x in A["pol"].values())
        add(2, f"{key}: every new question answered in exactly one fold", whole and sum(d[f]["questions"] for f in folds)
            == len(C["q_repo"]), f"{sum(d[f]['questions'] for f in folds):,} answers for {len(C['q_repo']):,} questions")
        res[key] = {**model_results(A, C, choice), "features": d["features"], "embed": e, "verify": v,
                    "learned": {f: d[f]["learned"] for f in folds}, "reproduction": r["rows"]}
        tune[key] = {"questions": int(t["has"][0].sum()),
                     "arms": {a: {"hit5": mean(t["arms"][i][:, H5], t["has"][0]),
                                  "useful_attempts": mean(t["arms"][i][:, USEFUL], t["has"][0])} for i, a in enumerate(G.ARMS)},
                     "policies": {a: {f: mean(t["pol"][i][j][:, H5], t["has"][0]) for j, f in enumerate(G.FRACTION_NAMES)}
                                  for i, a in enumerate(CANDIDATES + SEEDS)}}
        arrs[f"{key}/arms"] = A["arms"]
        arrs[f"{key}/combo"] = A["combo"]
        for a, x in A["pol"].items():
            arrs[f"{key}/policy/{a}"] = x
    add(9, "the unit tests of the policies, arms and folds", ut["ok"], ut["summary"])
    tmp = P["per_question"] + ".tmp.npz"
    np.savez_compressed(tmp, **arrs)
    os.replace(tmp, P["per_question"])
    checks.sort(key=lambda c: int(c["check"].split(" · ")[0]))
    f = G.FRACTION_NAMES[JUDGE]
    arm, policy = choice["arm"], choice["policy"]
    pd_, pf = {}, {}
    for key in MODELS:
        b = res[key]["arms"][arm]["minus_plain"]
        pd_[key] = {"gain": b["diff"], "interval_above_0": above_zero(b), "ok": bool(b["diff"] >= P3D_GAIN and above_zero(b))}
        x = res[key]["forgetting"][f]
        s, b, l2 = x["chosen_share_recovered"]["share"], x["policies"][policy]["minus_random"], x["chosen_minus_random_L2"]
        pf[key] = {"share_recovered": s, "a": bool(s >= P3F_SHARE), "b": above_zero(b), "c": bool(l2["diff"] >= 0),
                   "gain": b["diff"], "gain_L2": l2["diff"]}
        pf[key]["ok"] = pf[key]["a"] and pf[key]["b"] and pf[key]["c"]
    crit = {"P3-D": {"met": all(v["ok"] for v in pd_.values()), "arm": arm, "models": pd_},
            "P3-F": {"met": all(v["ok"] for v in pf.values()), "policy": policy, "kept": f, "models": pf}}
    out = {"choice": {k: v for k, v in choice.items() if k != "fingerprints"}, "criteria": crit, "models": res, "tuning": tune,
           "counts": C["info"]["counts"], "kind_by_solved": C["info"]["kind_by_solved"], "n_folds": C["F"], "unit_tests": ut,
           "checks": checks, "synthetic": synthetic, "version": vers, "a4_code": code4, "a5_version": rep5.get("version"),
           "device": torch.cuda.get_device_name(0) if getattr(device, "type", "") == "cuda" else "cpu",
           "seconds": round(time.time() - t0, 1), "seconds_steps": {key: {s: done[key][s]["seconds_step"] for s in done[key]}
                                                                    for key in MODELS}}
    out["all_pass"] = all(c["pass"] for c in checks)
    out["figure"] = os.path.relpath(make_figure(out, P["fig"]), ROOT)
    return out


NICE = {"qwen3-0.6b": "Qwen3-Embedding-0.6B", "gte-modernbert": "gte-modernbert-base"}
POLICY_NAMES = {"copies": "copies first", "kind": "kind of step", "report": "closeness to own bug report", "use": "past use",
                "learned": "learned value", "solved-first": "solved attempts first"}
SCOPE_NAMES = {"all": "whole store", "repo": "per repository", "att": "per attempt"}


def nice(policy: str) -> str:
    p, _, s = policy.partition("/")
    return POLICY_NAMES.get(p, p.replace("-", " ")) + (f" ({SCOPE_NAMES[s]})" if s else "")


def make_figure(rep: dict, path: str) -> str:
    """Useful finds against the share of memories kept, one panel per model: everything kept, the two random versions,
    the chosen policy (all three with 95 % intervals over repositories where it is judged), the best scope of the others."""
    from .plotting import GRID, INK, INK2, plt

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "legend.fontsize": 8})
    keys = [k for k in MODELS if k in rep["models"]]
    fig, axes = plt.subplots(1, len(keys), figsize=(7.2, 3.9), sharey=True, squeeze=False)
    x = np.arange(len(G.FRACTIONS))[::-1]                                   # 1/16 on the left
    chosen = rep["choice"]["policy"]
    fam = lambda a: a.split("/")[0]  # noqa: E731
    tune = {a: rep["choice"]["policy_hit5"][a] for a in CANDIDATES}
    others = [max((a for a in CANDIDATES if fam(a) == p), key=tune.get) for p in G.POLICIES if p != fam(chosen)]
    marks = {"copies": "v", "kind": "D", "report": "s", "use": "^", "learned": "P"}
    for ax, key in zip(axes[0], keys):
        r = rep["models"][key]
        F = [r["forgetting"][f] for f in G.FRACTION_NAMES]
        get = lambda a: np.array([y["policies"][a]["hit5"] for y in F])  # noqa: E731
        ax.axhline(r["all"]["L1"], color=INK2, lw=1, ls=(0, (4, 3)), label="everything kept")
        for a in others:
            ax.plot(x, get(a), color="#9a9a9a", lw=1, marker=marks[fam(a)], ms=4, label=nice(a))
        ax.plot(x, get("random-attempts"), color="#f47230", lw=1.4, ls="--", marker="x", ms=5, label="random, whole attempts")
        ax.plot(x, get("random-steps"), color="#f47230", lw=1.4, ls=":", marker="+", ms=6, label="random, single steps")
        y = get(chosen)
        base = np.array([z["random"]["L1"] for z in F])
        b = [z["policies"][chosen]["minus_random"] for z in F]
        lo, hi = base + [v["lo_repo"] for v in b], base + [v["hi_repo"] for v in b]
        ax.errorbar(x, y, yerr=np.clip([y - lo, hi - y], 0, None), color="#257de0", lw=2, marker="o", ms=5, capsize=2.5,
                    elinewidth=1.2, label="chosen: " + nice(chosen))
        ax.set_xticks(x, [f"{100 * f:.3g} %" for f in G.FRACTIONS])
        ax.set_xlabel("memories kept")
        ax.set_title(NICE.get(key, key), loc="left", color=INK)
        ax.grid(True, axis="y", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        ax.margins(x=0.08, y=0.08)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0][0].set_ylabel("bug reports with a useful past fix\nin the top 5 (Hit@5)")
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, frameon=False, columnspacing=1.5, handlelength=2.6)
    rows = (len(lab) + 1) // 2
    fig.tight_layout(rect=(0, 0.05 * rows + 0.02, 1, 1))
    if rep["synthetic"]:
        fig.text(0.995, 0.995, "GENERATED DATA — not a result", ha="right", va="top", fontsize=7, color="#b00020")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def print_report(rep: dict) -> None:
    c, ch = rep["counts"], rep["choice"]
    print("\n================ C1 · what to forget, and different attempts (protocol P3 §1) ================")
    print(f"device {rep['device']}" + ("   (GENERATED DATA — a pipeline check, not a result)" if rep["synthetic"] else ""))
    print(f"{c['questions_new']:,} new questions in {rep['n_folds']} folds, {c['memories']:,} memories; chosen on "
          f"{c['questions_tuning']:,} other questions: arm {ch['arm']}, policy {ch['policy']}")
    print("Hit@5 = share of bug reports whose top 5 holds a useful past fix (exact search within the repository)")
    for key, r in rep["models"].items():
        print(f"\n{key} — {r['questions']['L1']:,} questions with a relevant memory; everything kept: {r['all']['L1']:.4f}")
        print("  different attempts        Hit@5   vs plain [95 % over questions; repositories]       useful  attempts  depth of 5th")
        for a, v in r["arms"].items():
            b = v["minus_plain"]
            print(f"   {'→' if a == ch['arm'] else ' '} {a:<20} {v['hit5']:.4f}  {b['diff']:+.4f} [{b['lo']:+.4f}, {b['hi']:+.4f}; "
                  f"{b['lo_repo']:+.4f}, {b['hi_repo']:+.4f}]   {v['useful_attempts']:.3f}   {v['attempts']:.2f}     "
                  f"{v['depth5_median']:.0f} (p95 {v['depth5_p95']:.0f})")
        print("  forgetting: Hit@5 when kept  " + "  ".join(f"{f:>6}" for f in G.FRACTION_NAMES)
              + "   L2 at 1/4   1/4 vs random [repositories]")
        F = r["forgetting"]
        for a in list(RANDOM) + CANDIDATES + ["solved-first"]:
            b = F["1/4"]["policies"][a]["minus_random"]
            print(f"   {'→' if a == ch['policy'] else ' '} {a:<24} " + "  ".join(f"{F[f]['policies'][a]['hit5']:.4f}"
                  for f in G.FRACTION_NAMES) + f"     {F['1/4']['policies'][a]['hit5_L2']:.4f}     {b['diff']:+.4f} "
                  f"[{b['lo_repo']:+.4f}, {b['hi_repo']:+.4f}]")
        print("     chosen policy + arm      " + "  ".join(f"{F[f]['chosen_with_arm']['hit5']:.4f}" for f in G.FRACTION_NAMES)
              + "   (reported, not judged)")
        s = {f: F[f]["chosen_share_recovered"] for f in G.FRACTION_NAMES}
        print("     share of the loss recovered " + "  ".join(f"{f}: {v['share']:.2f} [{v['lo_repo']:.2f}, {v['hi_repo']:.2f}]"
              for f, v in s.items()))
    d, f = rep["criteria"]["P3-D"], rep["criteria"]["P3-F"]
    print(f"\nP3-D (different attempts, ≥ +{P3D_GAIN} Hit@5 on both models): {'MET' if d['met'] else 'NOT MET'} — {d['arm']}: "
          + ", ".join(f"{k} {v['gain']:+.4f}{'' if v['interval_above_0'] else ' (interval reaches 0)'}" for k, v in d["models"].items()))
    print(f"P3-F (forgetting, keeping {f['kept']}: ≥ {P3F_SHARE:.0%} of the loss recovered on both models): "
          f"{'MET' if f['met'] else 'NOT MET'} — {f['policy']}: " + ", ".join(
              f"{k} {v['share_recovered']:.0%} (a {v['a']}, b {v['b']}, c {v['c']})" for k, v in f["models"].items()))
    print("\nChecks:")
    for x in rep["checks"]:
        print(f"  [{'PASS' if x['pass'] else 'FAIL'}] {x['check']} — {x['detail']}")
    print("\nALL CHECKS PASS" if rep["all_pass"] else "\nSOME CHECKS FAILED")


def status(synthetic: bool = False) -> dict:
    P = paths(synthetic)
    info = read_json(os.path.join(P["corpus"], "info.json"), {}) or {}
    F = info.get("n_folds", G.N_FOLDS)
    out = {"corpus": bool(info), "models": {}, "shards": {}, "steps": len(steps_of(F)), "report": "to do"}
    for key in MODELS:
        s = read_json(B2.steps_path(P, key), {}) or {}
        out["models"][key] = [k for k in steps_of(F) if k in s]
        d = os.path.join(P["emb"], key, "shards")
        out["shards"][key] = len([f for f in os.listdir(d) if f.endswith(".npy")]) if os.path.isdir(d) else 0
    rep = read_json(P["report"], None)
    if rep:
        out["report"] = "ALL CHECKS PASS" if rep.get("all_pass") else "SOME CHECKS FAILED"
    return out


def print_status(s: dict) -> None:
    print(f"C1 · corpus: {'saved' if s['corpus'] else 'to do'}")
    for k, v in s["models"].items():
        print(f"C1 · {k}: {len(v)} / {s['steps']} steps saved ({', '.join(v) or 'none'}); {s['shards'][k]} shards of bug reports")
    print(f"  report: {s['report']}")


def progress_count(synthetic: bool = False) -> int:
    s = status(synthetic)
    return int(s["corpus"]) + sum(len(v) for v in s["models"].values()) + sum(s["shards"].values()) + int(s["report"] != "to do")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    syn = "--synthetic" in argv
    if "--status" in argv:
        print_status(status(syn))
        return 0
    return run(syn)


if __name__ == "__main__":
    sys.exit(main())
