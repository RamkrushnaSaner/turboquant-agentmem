"""AgentMem Phase 1 · A3 — the memory set, the questions, the labels and their embeddings (two models).

    python -m experiments.stage_a3                  # real data and models (corpus on CPU; embeddings need a GPU)
    python -m experiments.stage_a3 --corpus-only    # only the corpus (any runtime; no GPU needed)
    python -m experiments.stage_a3 --synthetic      # offline pipeline check: generated data, tiny random models (NOT a result)
    python -m experiments.stage_a3 --status         # what is done (reads saved files only)

Steps, each saved when done (results/a3/ on Drive), so a disconnect repeats at most one shard of 4,096 texts:
  1. corpus (CPU, ≈ 10 min): parse the 8 xml files (one saved part each), merge, split, label, check, save;
  2. per model, Qwen3-Embedding-0.6B first (the primary model), then gte-modernbert-base:
     a. reference check — our batched pipeline vs the model card's own code, float32;
     b. precision — float16 (or bfloat16) vs float32 on 2,000 texts; the choice is saved and kept;
     c. questions (1,500) and memories (≈ 600,000), shard by shard, longest texts first;
     d. final checks — completeness, finite unit vectors, repeatability, overflow share; ρ (offset share);
  3. report and figure: results/a3/report.json, results/figures/a3_overview.png.
Nothing here compares compression formats: that is A4.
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

from . import agentmem_data as D
from . import agentmem_embed as E
from . import swesmith as sw
from .checkpoint import RunLock, read_json, read_jsonl, write_json_atomic

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
FIGS = os.path.join(RESULTS, "figures")
SYN = {"n_queries": 10, "shard": 16}


def paths(synthetic: bool) -> dict:
    d = os.path.join(RESULTS, "a3_synthetic" if synthetic else "a3")
    return {"dir": d, "emb": os.path.join(d, "emb"), "report": os.path.join(d, "report.json"),
            "models": os.path.join(d, "tiny_models"), "data": os.path.join(d, "data"),
            "fig": "a3" + ("_synthetic" if synthetic else "")}


def code_version() -> str:
    h = hashlib.sha256()
    for rel in ("experiments/swesmith.py", "experiments/agentmem_data.py", "experiments/agentmem_embed.py",
                "experiments/stage_a3.py"):
        with open(os.path.join(ROOT, rel), "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


def quiet_libraries():
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:
        import transformers

        transformers.utils.logging.set_verbosity_error()
        transformers.utils.logging.disable_progress_bar()
    except Exception:                                        # noqa: BLE001 — cosmetic only
        pass


# ---------------------------------------------------------------------------------- synthetic data
def make_synthetic(d: str) -> tuple[dict, dict, dict]:
    """xml trajectory files and task files with the real schemas: 4 repositories × 15 tasks; tasks with two files,
    an identical-patch pair, an identical-report pair, an empty bug report, attempts whose task is unknown, an exact
    copy, several attempts per task (the later one with an edited report), solved and unsolved attempts, editor
    views, shell commands that name a file, long observations with Windows line ends. Returns (traj, tasks, expected)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    os.makedirs(os.path.join(d, "data"), exist_ok=True)
    repos = {"alpha__alpha": "1a2b3c4d", "beta__beta": "5e6f7a8b", "gamma__gamma": "9c0d1e2f", "delta__delta": "3a4b5c6d"}
    tasks = []
    for repo, commit in repos.items():
        fl = [f"{repo[0]}/mod{i}.py" for i in range(4)]
        for k in range(15):
            fs = [fl[k % 4]] + ([fl[(k + 1) % 4]] if k % 5 == 0 else [])
            patch = "".join(f"diff --git a/{f} b/{f}\n--- a/{f}\n+++ b/{f}\n@@ -1 +1 @@\n-ok\n+bug{k}\n" for f in fs)
            ps = f"Bug {k} in {repo}: {fs[0]} returns the wrong value when the input is empty."
            tasks.append({"instance_id": f"{repo}.{commit}.func_pm_ctrl_shuffle__{k:08d}", "repo": f"swesmith/{repo}.{commit}",
                          "patch": patch, "FAIL_TO_PASS": ["t1"], "PASS_TO_PASS": ["t2"], "image_name": "img",
                          "problem_statement": ps})
    tasks[7]["patch"] = tasks[6]["patch"]                   # alpha 6 and 7: identical bug patch → one group
    tasks[15 + 8]["problem_statement"] = tasks[15 + 9]["problem_statement"]   # beta 8 and 9: identical report
    tasks[30 + 3]["problem_statement"] = ""                 # gamma 3: empty report → never a question
    task_paths = {}
    for i, name in enumerate(sw.TASK_FILES):
        p = os.path.join(d, name)
        pq.write_table(pa.Table.from_pylist(tasks[i::len(sw.TASK_FILES)], schema=pa.schema([
            ("instance_id", pa.string()), ("patch", pa.string()), ("FAIL_TO_PASS", pa.list_(pa.string())),
            ("PASS_TO_PASS", pa.list_(pa.string())), ("image_name", pa.string()), ("repo", pa.string()),
            ("problem_statement", pa.string())])), p)
        task_paths[name] = p

    def fn(name, **params):
        body = "".join(f"<parameter={k}>{v}</parameter>\n" for k, v in params.items())
        return f"<function={name}>\n{body}</function>"

    def conversation(t, a, solved, report):
        f0 = sw.patch_files(t["patch"])[0]
        other = f0.replace("mod", "util")
        msgs = [{"role": "system", "content": "You are a helpful assistant.", "message_type": "system_prompt"},
                {"role": "user", "content": [{"type": "text", "text": f"<uploaded_files>\n/testbed\n</uploaded_files>\n"
                                              f"<pr_description>\n{report}\n</pr_description>\nPlease fix it."}]}]
        long_obs = "".join(f"{i:6d}\tline {i} of the file with some code = value({i})\r\n" for i in range(40 + 10 * a))
        steps = [(f"Let me look at the file.\n\n" + fn("str_replace_editor", command="view", path=f"/testbed/{f0}"),
                  f"OBSERVATION:\r\nHere's the result of running `cat -n` on /testbed/{f0}:\r\n{long_obs}"),
                 ("Search for the function.\n\n" + fn("bash", command=f"grep -n value /testbed/{f0}"),
                  "OBSERVATION:\r\n3:    return value\r\n"),
                 ("And the helper module.\n\n" + fn("str_replace_editor", command="view", path=f"/testbed/{other}"),
                  "OBSERVATION:\r\nhelper code\r\n")]
        if a % 2 == 0:
            steps.append(("Reproduce the bug.\n\n" + fn("bash", command="python reproduce.py"), "OBSERVATION:\r\nTraceback …\r\n"))
        target = f0 if solved else "scratch.py"
        steps.append(("Fix it.\n\n" + fn("str_replace_editor", command="str_replace", path=f"/testbed/{target}",
                                         old_str="ok", new_str="fixed"), "OBSERVATION:\r\nThe file has been edited.\r\n"))
        for act, obs in steps:
            msgs.append({"role": "assistant", "content": act})
            msgs.append({"role": "user", "content": obs})
        msgs.append({"role": "assistant", "content": fn("submit")})
        return json.dumps(msgs), len(steps) + 1

    rows, convs = [], {}
    for j, t in enumerate(tasks):
        for a in range(1 + (j % 3 == 0) + (j % 7 == 0)):
            solved = (j + a) % 4 != 0
            report = t["problem_statement"] + (" (reported again, with more detail)" if a else "")
            msg, n = conversation(t, a, solved, report)
            rows.append({"messages": msg, "instance_id": t["instance_id"], "resolved": solved,
                         "model": "claude-3-7-sonnet-20250219", "traj_id": f"{t['instance_id']}.xml{a}", "patch": ""})
            convs[msg] = n
    for k in range(3):                                      # attempts whose task is not in the task dataset
        t = dict(tasks[k], instance_id=f"zeta__zeta.0a0b0c0d.func_pm_remove__{k:08d}", patch=tasks[k]["patch"])
        msg, n = conversation(t, 5 + k, True, f"Unknown task {k}: something is wrong in zeta.")
        rows.append({"messages": msg, "instance_id": t["instance_id"], "resolved": True, "model": "m",
                     "traj_id": f"{t['instance_id']}.xml0", "patch": ""})
        convs[msg] = n
    rows.append(dict(rows[4]))                              # an exact copy under the same id, as in the real data
    random.Random(5).shuffle(rows)
    traj = {}
    for i, name in enumerate(sw.TRAJ_FILES["xml"]):
        p = os.path.join(d, name)
        pq.write_table(pa.Table.from_pylist(rows[i::8], schema=pa.schema([
            ("messages", pa.string()), ("instance_id", pa.string()), ("resolved", pa.bool_()),
            ("model", pa.string()), ("traj_id", pa.string()), ("patch", pa.string())])), p)
        traj[name] = p
    return traj, task_paths, {"conversations": len(convs), "steps": sum(convs.values())}


# ---------------------------------------------------------------------------------- data for the corpus
def get_data(synthetic: bool, P: dict, log) -> tuple:
    if synthetic:
        traj, task, expected = make_synthetic(P["data"])
        a1 = {}
    else:
        cache = os.environ.get("TQ_LOCAL_DATA") or ("/content/hf_data" if os.path.isdir("/content") else
                                                    os.path.join(ROOT, "data_local"))
        log(f"Downloading the pinned xml split and the task files to {cache} (local disk) …")
        task = sw.download(sw.TASK_REPO, sw.TASK_FILES, sw.TASK_REV, cache, log=log)
        traj = sw.download(sw.TRAJ_REPO, sw.TRAJ_FILES[D.SPLIT], sw.TRAJ_REV, cache, log=log)
        expected = dict(D.EXPECTED_A1B)
        a1 = (read_json(os.path.join(RESULTS, "a1", "state.json"), {}) or {}).get("sha", {})
    sha = {**{f"traj/{k}": sw.sha256_file(v) for k, v in traj.items()},
           **{f"tasks/{k}": sw.sha256_file(v) for k, v in task.items()}}
    return traj, task, expected, {k: a1[k] for k in sha if k in a1}, sha


def load_corpus(root: str) -> dict:
    import pyarrow.parquet as pq

    P = D.paths(root)
    mem = pq.read_table(P["memory"], columns=["mem_id", "repo", "chars", "text"]).to_pydict()
    q = pq.read_table(P["queries"]).to_pydict()
    return {"mem_text": mem["text"], "mem_chars": np.asarray(mem["chars"], dtype=np.int64),
            "mem_repo": np.asarray(mem["repo"], dtype=object), "q_text": q["text"],
            "q_repo": np.asarray(q["repo"], dtype=object), "meta": read_json(P["meta"], {})}


# ---------------------------------------------------------------------------------- one model
def spread_sample(chars: np.ndarray, n: int, seed: int, longest: int = 0) -> list:
    """`longest` longest rows plus a seeded random sample, sorted (row indices)."""
    order = E.order_by_length(chars)
    top = list(order[:longest])
    rest = np.setdiff1d(np.arange(len(chars)), top)
    rng = np.random.default_rng(seed)
    pick = rng.choice(rest, size=min(n, len(rest)), replace=False) if n else []
    return sorted(int(i) for i in list(top) + list(pick))


def st_agreement(spec, texts: list, ours: np.ndarray, device: str, cache_dir) -> dict:
    """sentence-transformers (the model's own pooling config) vs our float32 vectors — information only."""
    try:
        import torch
        from sentence_transformers import SentenceTransformer

        st = SentenceTransformer(spec.repo, revision=spec.revision, device=device, cache_folder=cache_dir,
                                 model_kwargs={"dtype": torch.float32})
        st.max_seq_length = spec.max_tokens
        v = st.encode(texts, batch_size=4, normalize_embeddings=True, convert_to_numpy=True)
        del st
        E.free_memory()
        return {"available": True, **E.agreement(ours, v)}
    except Exception as e:                                   # noqa: BLE001 — information only
        return {"available": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}


def run_model(spec, C: dict, root_emb: str, dev: dict, shard: int, log, cache_dir=None, synthetic=False) -> dict:
    meta = C["meta"]
    d = os.path.join(root_emb, spec.key)
    os.makedirs(d, exist_ok=True)
    fp_m = E.spec_fingerprint(spec, meta["memory_sha"], shard)
    fp_q = E.spec_fingerprint(spec, meta["queries_sha"], shard)
    ms_path = os.path.join(d, "model.json")
    ms = read_json(ms_path, {}) or {}
    if ms.get("fingerprint") != fp_m + fp_q:
        if ms:
            log(f"{spec.key}: saved checks are from another recipe or other texts — redone")
        ms = {"fingerprint": fp_m + fp_q, "spec": {k: getattr(spec, k) for k in spec.__dataclass_fields__}}
    save = lambda: write_json_atomic(ms_path, ms, indent=1)
    budget0 = E.default_budget(dev)
    mk = lambda p, b=None: E.HFEncoder(spec, dev["device"], p, b or budget0, cache_dir, log)

    # a · reference check (float32)
    if "reference" not in ms:
        log(f"{spec.key} · a · reference check: batched pipeline vs the model card's code, float32 …")
        mi = spread_sample(C["mem_chars"], E.REFERENCE_SAMPLE["memory"] - 4, 1, longest=4)
        qi = spread_sample(np.asarray([len(t) for t in C["q_text"]]), E.REFERENCE_SAMPLE["queries"], 2)
        enc = mk("fp32")
        ours = np.concatenate([enc.encode([C["mem_text"][i] for i in mi], spec.doc_prefix),
                               enc.encode([C["q_text"][i] for i in qi], spec.query_prefix)])
        ref = np.concatenate([E.reference_embed(spec, enc.tok, enc.model, [C["mem_text"][i] for i in mi], dev["device"],
                                                spec.doc_prefix),
                              E.reference_embed(spec, enc.tok, enc.model, [C["q_text"][i] for i in qi], dev["device"],
                                                spec.query_prefix)])
        ag = E.agreement(ours, ref)
        ms["reference"] = {**ag, "pass": bool(ag["finite"] and ag["min"] >= E.REFERENCE_MIN),
                           "appends_eos": enc.appends_eos(), "truncated_in_sample": enc.stats["truncated"]}
        enc.close()
        if not synthetic:
            texts = [spec.doc_prefix + C["mem_text"][i] for i in mi] + [spec.query_prefix + C["q_text"][i] for i in qi]
            ms["reference"]["sentence_transformers"] = st_agreement(spec, texts, ours, dev["device"], cache_dir)
        save()
        r = ms["reference"]
        log(f"  minimum cosine {r['min']:.7f} over {r['n']} texts → {'PASS' if r['pass'] else 'FAIL'}; "
            f"end-of-text token appended by the tokenizer: {r['appends_eos']}")
    if not ms["reference"]["pass"]:
        return ms

    # b · precision
    if "precision" not in ms:
        log(f"{spec.key} · b · precision: lower precision vs float32 on 2,000 texts …")
        k = E.PRECISION_SAMPLE
        mi = spread_sample(C["mem_chars"], k["memory"], 3, longest=k["longest"])
        qi = spread_sample(np.asarray([len(t) for t in C["q_text"]]), k["queries"], 4)
        texts = [spec.doc_prefix + C["mem_text"][i] for i in mi] + [spec.query_prefix + C["q_text"][i] for i in qi]

        def encode_fn(p, tx):
            enc = mk(p)
            try:
                return enc.encode(tx)
            finally:
                enc.close()

        ms["precision"] = {**E.choose_precision(encode_fn, dev, texts, log), "gpu": dev["name"], "n_texts": len(texts)}
        save()
        log(f"  → {ms['precision']['precision']} ({ms['precision']['reason']})")
    prec = ms["precision"]["precision"]
    if not E.runnable(prec, dev):
        raise SystemExit(f"{spec.key}: its embeddings use {prec}, which this GPU ({dev['name']}) cannot run natively. "
                         f"Continue on an L4 or A100, or delete results/a3/emb/{spec.key} to restart on this GPU.")

    # c · questions, then memories
    sq = E.ShardStore(os.path.join(d, "queries"), len(C["q_text"]), spec.dim, shard, fp_q, log)
    qplan = E.order_by_length([len(t) for t in C["q_text"]])
    sm = E.ShardStore(os.path.join(d, "memory"), len(C["mem_text"]), spec.dim, shard, fp_m, log)
    plan = E.order_by_length(C["mem_chars"])
    budgets = [r.get("budget") for r in list(sm.done().values()) + list(sq.done().values()) if r.get("budget")]
    budget = min([budget0] + budgets)
    if budget < budget0:
        log(f"  token budget {budget} (reduced after an out-of-memory event in an earlier session)")
    log(f"{spec.key} · c · questions ({len(C['q_text']):,}) and memories ({len(C['mem_text']):,}) in {prec} on "
        f"{dev['name']}, shards of {shard} …")
    run = {"queries": E.embed_store(sq, C["q_text"], qplan, lambda: mk(prec, budget), spec.query_prefix, log,
                                    f"{spec.key} questions")}
    run["memory"] = E.embed_store(sm, C["mem_text"], plan, lambda: mk(prec, budget), spec.doc_prefix, log,
                                  f"{spec.key} memories", chars=C["mem_chars"])
    ms.setdefault("runs", []).append({"when": time.strftime("%Y-%m-%d %H:%M"), "gpu": dev["name"], **{
        k: {kk: vv for kk, vv in v.items() if kk in ("shards_new", "seconds", "tokens", "oom_events", "fallback_rows")}
        for k, v in run.items()}})
    save()

    # d · final checks
    if "final" not in ms or run["memory"].get("shards_new") or run["queries"].get("shards_new"):
        log(f"{spec.key} · d · final checks …")
        t = time.time()
        Xm = sm.load(plan)
        Xq = sq.load(qplan)
        nm, nq = E.norms_and_offset(Xm), E.norms_and_offset(Xq)
        tot_m, tot_q = E.manifest_totals(sm), E.manifest_totals(sq)
        mi = spread_sample(C["mem_chars"], E.REPEAT_SAMPLE["memory"], 5)
        qi = spread_sample(np.asarray([len(t) for t in C["q_text"]]), E.REPEAT_SAMPLE["queries"], 6)
        enc = mk(prec, budget)
        again = np.concatenate([enc.encode([C["mem_text"][i] for i in mi], spec.doc_prefix),
                                enc.encode([C["q_text"][i] for i in qi], spec.query_prefix)])
        enc.close()
        rep = E.agreement(np.concatenate([Xm[mi], Xq[qi]]).astype(np.float32), again)
        ms["final"] = {"memory": {**nm, **tot_m, "rows_expected": len(C["mem_text"]), "rows_stored": int(Xm.shape[0])},
                       "queries": {**nq, **tot_q, "rows_expected": len(C["q_text"]), "rows_stored": int(Xq.shape[0])},
                       "repeat": {**rep, "gpu": dev["name"], "min_needed": E.REPEAT_MIN[prec]},
                       "signal": retrieval_signal(Xm, Xq, C, D.load_labels(D.paths(os.path.dirname(root_emb))["labels"])),
                       "seconds": round(time.time() - t, 1)}
        save()
        f = ms["final"]
        log(f"  memories: {f['memory']['rows_stored']:,} rows, largest |norm − 1| {f['memory']['max_norm_deviation']:.1e}, "
            f"ρ = {f['memory']['rho']:.3f}; repeat: minimum cosine {f['repeat']['min']:.6f}")
    return ms


def retrieval_signal(Xm, Xq, C, labels, n_random: int = 50, seed: int = 7) -> dict:
    """Information only (not a compression result): mean cosine of a question with its relevant memories (L1)
    vs with random memories of the same repository — relevant memories should be closer."""
    rng = np.random.default_rng(seed)
    by_repo = collections.defaultdict(list)
    for i, r in enumerate(C["mem_repo"]):
        by_repo[r].append(i)
    rel, rnd = [], []
    for qi, rows in enumerate(labels["L1"]):
        if len(rows) == 0:
            continue
        q = Xq[qi].astype(np.float32)
        rel.append(float((Xm[rows].astype(np.float32) @ q).mean()))
        pool = by_repo[C["q_repo"][qi]]
        pick = rng.choice(pool, size=min(n_random, len(pool)), replace=False)
        rnd.append(float((Xm[pick].astype(np.float32) @ q).mean()))
    rel, rnd = np.array(rel), np.array(rnd)
    return {"questions": int(len(rel)), "relevant_mean": float(rel.mean()) if len(rel) else None,
            "random_same_repo_mean": float(rnd.mean()) if len(rnd) else None,
            "share_relevant_closer": float((rel > rnd).mean()) if len(rel) else None}


# ---------------------------------------------------------------------------------- checks, report, status
def model_checks(key: str, ms: dict) -> list:
    out = []

    def add(name, ok, detail):
        out.append({"check": f"{key}: {name}", "pass": bool(ok), "detail": detail})

    r = ms.get("reference")
    if r is None:
        add("reference check done", False, "not run")
        return out
    add("batched pipeline = model card's code (float32, min cosine ≥ 0.9999)", r["pass"],
        f"min {r['min']:.7f} over {r['n']} texts")
    p = ms.get("precision")
    if p is None:
        add("precision chosen", False, "not run")
        return out
    tried = "; ".join(f"{k}: mean {v['mean']:.6f}, min {v['min']:.6f}" for k, v in p.get("tried", {}).items()) or "—"
    add(f"precision {p['precision']} agrees with float32", p["precision"] == "fp32" or p["tried"][p["precision"]]["pass"],
        f"{p['reason']} ({tried})")
    f = ms.get("final")
    if f is None:
        add("all texts embedded", False, "embedding not finished")
        return out
    m, q = f["memory"], f["queries"]
    add("every memory and question embedded exactly once",
        m["rows_stored"] == m["rows_expected"] == m["rows"] and q["rows_stored"] == q["rows_expected"] == q["rows"],
        f"memories {int(m['rows']):,} / {m['rows_expected']:,}, questions {int(q['rows']):,} / {q['rows_expected']:,}")
    add("all vectors finite, |norm − 1| ≤ 1e-3", m["finite"] and q["finite"] and max(
        m["max_norm_deviation"], q["max_norm_deviation"]) <= E.NORM_TOL,
        f"largest deviation {max(m['max_norm_deviation'], q['max_norm_deviation']):.1e}")
    add("one precision for all shards", len(m["precisions"]) == 1 and m["precisions"] == q["precisions"],
        f"memories {m['precisions']}, questions {q['precisions']}")
    rp = f["repeat"]
    add(f"re-embedding 250 texts gives the same vectors (min cosine ≥ {rp['min_needed']})",
        rp["finite"] and rp["min"] >= rp["min_needed"], f"min {rp['min']:.6f} (on {rp['gpu']})")
    share = (m["fallback_rows"] + q["fallback_rows"]) / max(1, m["rows"] + q["rows"])
    add("rows recomputed in float32 after overflow ≤ 0.1 %", share <= E.MAX_FALLBACK_SHARE,
        f"{int(m['fallback_rows'] + q['fallback_rows'])} rows ({100 * share:.3f} %)")
    return out


def make_figure(C: dict, labels: dict, models: dict, name: str) -> str:
    from .plotting import SERIES, plt, style

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ch = np.maximum(C["mem_chars"], 1)
    ax[0].hist(ch, bins=np.logspace(0, np.log10(ch.max() + 1), 50), color=SERIES[0])
    ax[0].set_xscale("log")
    style(ax[0], "Memory length (characters)", "characters (log)", "memories")
    n1 = np.array([len(x) for x in labels["L1"]])
    ax[1].hist(np.maximum(n1, 0.5), bins=np.logspace(-0.3, np.log10(max(n1.max(), 1) + 1), 40), color=SERIES[1])
    ax[1].set_xscale("log")
    style(ax[1], f"Relevant memories per question (L1); none: {(n1 == 0).mean():.1%}", "relevant memories (log)",
          "questions")
    keys = [k for k in models if models[k].get("final")]
    x = np.arange(len(keys))
    for j, (lab, fld) in enumerate((("relevant (L1)", "relevant_mean"), ("random, same repository", "random_same_repo_mean"))):
        vals = [models[k]["final"]["signal"][fld] or 0 for k in keys]
        ax[2].bar(x + (j - 0.5) * 0.38, vals, 0.36, color=SERIES[j * 2], label=lab)
        for xi, v in zip(x + (j - 0.5) * 0.38, vals):
            ax[2].text(xi, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax[2].set_xticks(x, keys)
    ax[2].legend(frameon=False, fontsize=8)
    style(ax[2], "Mean cosine: question vs memories", None, "cosine")
    fig.tight_layout()
    os.makedirs(FIGS, exist_ok=True)
    out = os.path.join(FIGS, f"{name}_overview.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def print_report(rep: dict) -> None:
    c = rep["corpus"]["counts"]
    L = rep["corpus"]["labels"]
    print("\n================ A3 · memory set, questions, labels, embeddings ================")
    print(f"Corpus: {c['conversations']:,} conversations ({c['copies_removed']} copies removed), {c['steps']:,} steps; "
          f"{c['attempts_not_in_tasks']} attempts without a known task left out")
    print(f"  tasks {c['tasks']:,} in {c['groups']:,} groups ({c['groups_with_several_tasks']} with several tasks); "
          f"questions {c['questions']:,} (tasks held out {c['held_out_tasks']:,})")
    print(f"  memory: {c['memory_rows']:,} steps from {c['memory_attempts']:,} attempts of {c['memory_tasks']:,} tasks "
          f"in {c['memory_repos']} repositories ({c['memory_rows_solved']:,} from solved attempts)")
    for k in D.LABELS:
        print(f"  label {k}: {L[k]['coverage']:.1%} of questions have ≥ 1 relevant memory; median "
              f"{L[k]['median_per_question']:.0f}, p90 {L[k]['p90_per_question']:.0f} per question")
    mc = rep["corpus"]["memory_chars"]
    print(f"  memory length (chars): median {mc['p50']:.0f}, p90 {mc['p90']:.0f}, p99 {mc['p99']:.0f}; "
          f"identical memory texts: {rep['corpus']['identical_memory_texts']:,}")
    for key, ms in rep["models"].items():
        print(f"\n{key}:")
        if ms.get("precision"):
            p = ms["precision"]
            print(f"  precision {p['precision']} on {p.get('gpu')} — {p['reason']}")
        r = ms.get("reference", {})
        if r.get("sentence_transformers"):
            s = r["sentence_transformers"]
            print("  sentence-transformers agreement (information): " + (
                f"mean {s['mean']:.6f}, min {s['min']:.6f}" if s.get("available") and s.get("finite") else s.get("error", "—")))
        f = ms.get("final")
        if f:
            m = f["memory"]
            tr = m["truncated"] / max(1, m["rows"])
            mt = (ms.get("spec") or {}).get("max_tokens", E.MAX_TOKENS)
            print(f"  memories {int(m['rows']):,}: {m['tokens'] / max(1, m['rows']):.0f} tokens on average, "
                  f"{tr:.2%} cut at {mt} tokens; {m['seconds'] / 3600:.2f} GPU hours; ρ = {m['rho']:.3f} "
                  f"(questions ρ = {f['queries']['rho']:.3f})")
            s = f["signal"]
            if s["questions"]:
                print(f"  signal (information): question·relevant {s['relevant_mean']:.3f} vs question·random same-repo "
                      f"{s['random_same_repo_mean']:.3f}; relevant closer for {s['share_relevant_closer']:.1%} of questions")
    print("\nChecks:")
    for ch in rep["checks"]:
        print(f"  [{'PASS' if ch['pass'] else 'FAIL'}] {ch['check']} — {ch['detail']}")
    print("\nALL CHECKS PASS" if rep["all_pass"] else "\nSOME CHECKS FAILED")


def run(synthetic: bool = False, models=None, corpus_only: bool = False, log=print) -> int:
    with RunLock(f"tq_a3_{os.getuid() if hasattr(os, 'getuid') else 0}"):
        return _run(synthetic, models, corpus_only, log)


def _run(synthetic, models, corpus_only, log) -> int:
    import torch

    quiet_libraries()
    torch.backends.cuda.matmul.allow_tf32 = False             # float32 means float32 (reference, precision check)
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.time()
    P = paths(synthetic)
    root = P["dir"]
    os.makedirs(root, exist_ok=True)
    nq = SYN["n_queries"] if synthetic else D.N_QUERIES
    shard = SYN["shard"] if synthetic else E.SHARD

    # 1 · corpus
    if D.corpus_ready(root):
        log("1 · corpus: built earlier (kept)")
    else:
        log("1 · corpus …")
        traj, task, expected, a1, sha = get_data(synthetic, P, log)
        D.build_corpus(root, traj, task, nq, log=log, expected=expected, a1_sha=a1, file_sha=sha)
    C = load_corpus(root)
    meta = C["meta"]
    checks = list(meta["checks"])
    for ch in checks:
        log(f"  [{'PASS' if ch['pass'] else 'FAIL'}] corpus: {ch['check']} — {ch['detail']}")
    if not all(ch["pass"] for ch in checks):
        log("\nSOME CHECKS FAILED (corpus) — no embedding is computed on a corpus that fails its checks.")
        return 1
    dev = E.device_info()
    if corpus_only or (dev["device"] == "cpu" and not synthetic):
        log("\nCORPUS READY — " + ("corpus-only run finished." if corpus_only else
                                   "embeddings need a GPU: switch the runtime to a GPU (T4, L4 or A100) and Run all."))
        return 0

    # 2 · models
    if synthetic:
        from . import agentmem_tiny

        specs = agentmem_tiny.build(P["models"], C["mem_text"][:400] + C["q_text"])
        cache = None
    else:
        specs = dict(E.MODELS)
        cache = os.environ.get("TQ_MODEL_CACHE") or ("/content/hf_models" if os.path.isdir("/content") else None)
    keys = list(models or E.ORDER)
    out = {}
    for k in keys:
        log(f"\n2 · {k} on {dev['name']} ({dev['memory_gb']} GB) …")
        out[k] = run_model(specs[k], C, P["emb"], dev, shard, log, cache, synthetic)
        checks += model_checks(k, out[k])
    labels = D.load_labels(D.paths(root)["labels"])
    rep = {"corpus": {k: v for k, v in meta.items() if k not in ("checks",)}, "models": out, "checks": checks,
           "all_pass": all(c["pass"] for c in checks), "synthetic": synthetic, "version": code_version(),
           "device": dev, "seconds": round(time.time() - t0, 1)}
    rep["figures"] = [os.path.relpath(make_figure(C, labels, out, P["fig"]), ROOT)]
    write_json_atomic(P["report"], rep, indent=1, default=str)
    print_report(rep)
    return 0 if rep["all_pass"] else 1


def status(synthetic: bool = False) -> dict:
    P = paths(synthetic)
    root = P["dir"]
    st = read_json(D.paths(root)["state"], {}) or {}
    out = {"corpus_parts": len(st.get("files", {})) if st.get("version") == D.CORPUS_VERSION else 0,
           "corpus_ready": D.corpus_ready(root), "models": {}}
    for k in E.ORDER:
        d = os.path.join(P["emb"], k)
        ms = read_json(os.path.join(d, "model.json"), {}) or {}
        n = {}
        for part in ("queries", "memory"):
            s = read_json(os.path.join(d, part, "state.json"), None)
            if s:
                fp = s["fingerprint"]
                rows, _ = read_jsonl(os.path.join(d, part, "manifest.jsonl"),
                                     keep=lambda r, fp=fp: r.get("fingerprint") == fp)
                n[part] = (len({r["shard"] for r in rows}), -(-s["n"] // s["shard"]))
        out["models"][k] = {"reference": "reference" in ms, "precision": (ms.get("precision") or {}).get("precision"),
                            "shards": n, "final": "final" in ms}
    rep = read_json(P["report"], {}) or {}
    out["report"] = ("ALL CHECKS PASS" if rep.get("all_pass") else "SOME CHECKS FAILED") if rep else "to do"
    return out


def print_status(s: dict | None = None) -> None:
    s = status() if s is None else s
    corpus = "ready" if s["corpus_ready"] else "%d / 8 files parsed" % s["corpus_parts"]
    print(f"A3 · corpus: {corpus}")
    for k, m in s["models"].items():
        sh = ", ".join(f"{p} {a}/{b} shards" for p, (a, b) in m["shards"].items()) or "not started"
        print(f"  {k}: reference {'done' if m['reference'] else '—'} · precision {m['precision'] or '—'} · {sh} · "
              f"final checks {'done' if m['final'] else '—'}")
    print(f"  report: {s['report']}")


def progress_count(synthetic: bool = False) -> int:
    s = status(synthetic)
    n = s["corpus_parts"] + int(s["corpus_ready"])
    for m in s["models"].values():
        n += int(m["reference"]) + int(bool(m["precision"])) + int(m["final"]) + sum(a for a, _ in m["shards"].values())
    return n


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    syn = "--synthetic" in argv
    if "--status" in argv:
        print_status(status(syn))
        return 0
    models = None
    for a in argv:
        if a.startswith("--models="):
            models = a.split("=", 1)[1].split(",")
    return run(syn, models, "--corpus-only" in argv)


if __name__ == "__main__":
    sys.exit(main())
