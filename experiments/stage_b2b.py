"""AgentMem Phase 2 · B2b — the CPU search without the thread clash (protocol docs/AGENTMEM_P2_PROTOCOL.md §3).

    python -m experiments.stage_b2b               # real run (a Colab T4 runtime; reads A3, A4's code and B2, never changes them)
    python -m experiments.stage_b2b --synthetic   # offline pipeline check on B2's synthetic outputs (NOT a result)
    python -m experiments.stage_b2b --status

Three arms search the same store on the CPU: `b2` (B2's own path: NumPy's matrix product for the rotation and the
lookup table), `fix` (both computed in C) and `fix-mem` (the same with memory-wise codes). Steps, each saved when done
under results/b2b/ (a restart repeats none; a store lost with the runtime is rebuilt with the same codes):
  build (= B2's store, check 2) → latency (the arms) → scores (check 3) → answers (check 4: = B2's saved GPU answers);
  Qwen3 also: widths (check 5: 4, 2 and 1 bits) → changes (check 6: delete and compact in the memory-wise layout);
  then the store's unit tests in both layouts and the report.

The process runs without thread variables (THREAD_VARS): one of them hides the clash. `main` removes them and says so.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

from agentmem import rule as AR
from turboquant import cpu_search as CS
from turboquant import fastsearch as FS

from . import agentmem_eval as V
from . import stage_a4 as S4
from . import stage_b1 as B1
from . import stage_b2 as B2
from .checkpoint import RunLock, read_json, write_json_atomic

ROOT = S4.ROOT
RESULTS = os.path.join(ROOT, "results")
MODELS, PRIMARY = S4.MODELS, S4.PRIMARY
EXPECTED_A4 = "bc0476cb59f5eac9"
EXPECTED_B2 = "7e66b60cc9cefde2"
THREAD_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OMP_WAIT_POLICY", "GOMP_SPINCOUNT",
               "OPENBLAS_THREAD_TIMEOUT", "OMP_PROC_BIND", "OMP_PLACES")
ARMS = {"b2": "plane", "fix": "plane", "fix-mem": "memory"}          # arm → layout of the codes
ROUNDS = 3
PAUSE_S = 0.3                                                        # between arms: helper threads of one arm go to sleep
N_REPO, N_WHOLE, N_FIXED, FIXED_SIZE = 500, 50, 200, 50
N_SCORE, N_CHANGE_Q = 200, 200
WIDTHS = (4, 2, 1)
SCORE_TOL, SHARE = 2e-5, 0.995
LATENCY_MS = 10.0
KEEP_P95_GAIN, KEEP_MEDIAN_SLACK = 0.20, 0.05
CONFIRM_RATIO = 0.5
CHUNK = 32
EVAL_VERSION = "b2b-eval-1"
STEPS = {PRIMARY: ("build", "latency", "scores", "answers", "widths", "changes"),
         **{k: ("build", "latency", "scores", "answers") for k in MODELS if k != PRIMARY}}


def paths(synthetic: bool) -> dict:
    sfx = "_synthetic" if synthetic else ""
    d = os.path.join(RESULTS, "b2b" + sfx)
    return {"dir": d, "b2": os.path.join(RESULTS, "b2" + sfx), "report": os.path.join(d, "report.json"),
            "stores": os.environ.get("TQ_B2B_STORE_DIR", os.path.join("/tmp", "tq_b2b_stores" + sfx))}


def code_version() -> str:
    h = hashlib.sha256()
    for rel in ("agentmem/store.py", "agentmem/rule.py", "turboquant/cpu_search.c", "turboquant/cpu_search.py",
                "turboquant/fastsearch.py", "turboquant/quant_mse.py", "experiments/stage_b2b.py",
                "experiments/stage_b2.py"):
        with open(os.path.join(ROOT, rel), "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------------- the arms
def _b2_rotate(q, PiT):
    return np.ascontiguousarray(q @ PiT)                              # B2: NumPy's (BLAS) product on every core


def _b2_build_lut(qrot, centroids, b):
    g = CS.group_size(b)
    Cv = np.asarray(centroids, np.float64)[CS._codes_table(b)]
    return np.ascontiguousarray((np.asarray(qrot, np.float64).reshape(-1, g) @ Cv.T).astype(np.float32))


@contextlib.contextmanager
def arm(name: str):
    """`b2` puts B2's rotation and lookup table back for the duration; the other arms run the current code."""
    if name not in ARMS:
        raise ValueError(name)
    saved = CS.rotate, CS.build_lut
    if name == "b2":
        CS.rotate, CS.build_lut = _b2_rotate, _b2_build_lut
    try:
        yield
    finally:
        CS.rotate, CS.build_lut = saved


def open_readers(path: str) -> dict:
    """The same files opened read-only on the CPU, once per layout."""
    from agentmem.store import MemoryStore

    return {lay: MemoryStore.open(path, device="cpu", verify="none", readonly=True, layout=lay)
            for lay in ("plane", "memory")}


def close_all(readers: dict):
    for s in readers.values():
        s.close()


def summary(rounds: list) -> dict:
    a = np.concatenate([np.asarray(r, float) for r in rounds])
    return {"median_ms": float(np.median(a)), "p95_ms": float(np.quantile(a, 0.95)), "n_timings": int(a.size),
            "questions": len(rounds[0]), "round_medians_ms": [float(np.median(r)) for r in rounds]}


def time_arms(readers: dict, Q: np.ndarray, plan: list, warm: list, arms, rounds: int = ROUNDS) -> tuple:
    """plan, warm: lists of (question, repository key or None). Every arm answers the plan once per round, one question
    at a time, after the warm-up; round r starts with arm r. Returns ({arm: summary}, {arm: (rounds, questions)})."""
    arms = list(arms)
    t = {a: [] for a in arms}
    for r in range(rounds):
        for a in arms[r % len(arms):] + arms[:r % len(arms)]:
            s = readers[ARMS[a]]
            time.sleep(PAUSE_S)
            with arm(a):
                for q, repo in warm:
                    s.search(Q[q:q + 1], k=V.K, repo=repo)
                ts = []
                for q, repo in plan:
                    x = time.perf_counter()
                    s.search(Q[q:q + 1], k=V.K, repo=repo)
                    ts.append((time.perf_counter() - x) * 1e3)
            t[a].append(ts)
    return {a: summary(v) for a, v in t.items()}, {a: np.asarray(v) for a, v in t.items()}


def latency(readers: dict, names: np.ndarray, m: int, Q: np.ndarray, primary: bool, log=print) -> tuple:
    sets = B1.question_sets(m)
    timed, warm = sets["timed"], sets["warmup"]
    for s in readers.values():                                       # each repository's row list, built once, as in B2
        for r in set(names):
            s.repo_rows(r)
    arms = list(ARMS) if primary else ["fix", "fix-mem"]
    out, arrays = {}, {}
    out["repo"], a = time_arms(readers, Q, [(q, names[q]) for q in timed[:N_REPO]], [(q, names[q]) for q in warm], arms)
    arrays.update({f"repo__{k}": v for k, v in a.items()})
    sizes = [len(readers["plane"].repo_rows(names[q])) for q in timed[:N_REPO]]
    out["repo_sizes"] = {"median": float(np.median(sizes)), "p95": float(np.quantile(sizes, 0.95))}
    arrays["repo_sizes"] = np.asarray(sizes)
    if primary:
        out["whole"], a = time_arms(readers, Q, [(q, None) for q in timed[:N_WHOLE]], [(q, None) for q in warm[:3]], arms)
        arrays.update({f"whole__{k}": v for k, v in a.items()})
        rng = np.random.default_rng(B2.DELETE_SEED + 2)
        n = readers["plane"].n
        qs = [int(timed[i % len(timed)]) for i in range(N_FIXED + 10)]
        for i in range(N_FIXED + 10):                                # random sets of 50 memories, posing as repositories
            rows = np.sort(rng.choice(n, min(FIXED_SIZE, n), replace=False)).astype(np.int64)
            for s in readers.values():
                s._repo_rows[f"\0fixed{i}"] = rows
        plan = [(qs[i], f"\0fixed{i}") for i in range(N_FIXED + 10)]
        out["fixed"], a = time_arms(readers, Q, plan[10:], plan[:10], arms)
        arrays.update({f"fixed__{k}": v for k, v in a.items()})
    for scope in ("repo", "whole", "fixed"):
        for k, v in out.get(scope, {}).items():
            log(f"    {scope:5s} {k:7s}: median {v['median_ms']:7.2f} ms (p95 {v['p95_ms']:.2f}; rounds "
                f"{' / '.join(f'{x:.2f}' for x in v['round_medians_ms'])})")
    out["ram_bytes"] = {lay: int(s._planes.raw().nbytes) for lay, s in readers.items()}
    out["cpu"] = {"cores": os.cpu_count(), "model": B2._cpu_model(), "kernel": CS.info()}
    out["thread_variables"] = {k: os.environ[k] for k in THREAD_VARS if k in os.environ}
    out["blas"] = blas_info()
    return out, arrays


def blas_info() -> dict:
    try:
        cfg = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
        return {k: cfg.get(k) for k in ("name", "version", "openblas configuration") if k in cfg} | {"numpy": np.__version__}
    except Exception:                                                # noqa: BLE001 — a record only
        return {"numpy": np.__version__}


# ---------------------------------------------------------------------------------- answers
def top10(store, Q: np.ndarray, names: np.ndarray, scope: str, qids: np.ndarray, device="cpu", engine="c") -> np.ndarray:
    """(m, 10) re-checked top-10 memory ids (rows not in qids: −1), in batches of CHUNK as B2's `answers`."""
    out = np.full((len(names), V.K), -1, np.int64)
    if scope == "whole":
        for s in range(0, len(qids), CHUNK):
            qq = qids[s:s + CHUNK]
            out[qq] = store.search(Q[qq], k=V.K, device=device, engine=engine).ids
        return out
    for r in sorted(set(names[qids])):
        qr = qids[names[qids] == r]
        for s in range(0, len(qr), CHUNK):
            qq = qr[s:s + CHUNK]
            out[qq] = store.search(Q[qq], k=V.K, repo=r, device=device, engine=engine).ids
    return out


def share_same(a: np.ndarray, b: np.ndarray, qids: np.ndarray) -> float:
    has = qids[(b[qids] >= 0).any(1)]
    return float((a[has] == b[has]).all(1).mean()) if len(has) else 1.0


def scores_check(readers: dict, gpu_store, names: np.ndarray, Q: np.ndarray, qs: np.ndarray, device, log=print) -> dict:
    """Check 3: `fix` = float64 (whole memory, qs); `fix-mem` = `fix` bit for bit (whole memory, qs; and every question
    within its repository)."""
    import torch

    codes = gpu_store._device_codes(device)
    P, M = readers["plane"], readers["memory"]
    b = P.bits
    PiT, cent = P._cpu_quant(b)
    same_q = bool(np.array_equal(PiT, codes.Pi.cpu().numpy().T) and np.array_equal(cent, codes.centroids.cpu().numpy()))
    ref = B1.reference_scores(codes, torch.as_tensor(Q, device=device), qs)
    err, whole_same = 0.0, 0
    for j, q in enumerate(qs):
        qr = CS.rotate(Q[q:q + 1], PiT)
        a = CS.scores(P._planes.raw(), P._norms.view(), cent, qr, b)
        c = CS.scores(M._planes.raw(), M._norms.view(), cent, qr, b, layout="memory")
        err = max(err, float(np.abs(a[0].astype(np.float64) - ref[j].cpu().numpy()).max()))
        whole_same += int(np.array_equal(a, c))
    del ref
    repo_same, n_repo = 0, 0
    for q in range(len(names)):
        rows = P.repo_rows(names[q])
        if not len(rows):
            continue
        qr = CS.rotate(Q[q:q + 1], PiT)
        a = CS.scores(P._planes.raw(), P._norms.view(), cent, qr, b, rows=rows)
        c = CS.scores(M._planes.raw(), M._norms.view(), cent, qr, b, rows=rows, layout="memory")
        n_repo, repo_same = n_repo + 1, repo_same + int(np.array_equal(a, c))
    out = {"score_err": err, "questions_whole": len(qs), "whole_bit_identical": whole_same, "questions_repo": n_repo,
           "repo_bit_identical": repo_same, "same_quantizer_on_cpu_and_gpu": same_q}
    out["ok"] = bool(err <= SCORE_TOL and whole_same == len(qs) and repo_same == n_repo and same_q)
    log(f"    fix vs float64: {err:.1e}; fix-mem = fix bit for bit: {whole_same} / {len(qs)} whole, {repo_same} / {n_repo} "
        f"repository")
    return out


def answers_check(readers: dict, names: np.ndarray, Q: np.ndarray, b2: dict, depth: int, qs: np.ndarray, log=print) -> dict:
    """Check 4: each layout's top 10 = B2's saved GPU answers."""
    out, every = {"depth": depth, "whole_questions": len(qs), "repo_questions": len(names)}, np.arange(len(names))
    for a in ("fix", "fix-mem"):
        s = readers[ARMS[a]]
        out[a] = {"repo": share_same(top10(s, Q, names, "repo", every), b2[f"d{depth}__top_repo"], every),
                  "whole": share_same(top10(s, Q, names, "whole", qs), b2[f"d{depth}__top_whole"], qs)}
        log(f"    {a}: = B2's GPU answers for {out[a]['repo']:.4f} (repository, {len(every)}) and {out[a]['whole']:.4f} "
            f"(whole memory, {len(qs)})")
    out["ok"] = all(v >= SHARE for a in ("fix", "fix-mem") for v in out[a].values())
    return out


def widths_check(store, path: str, names: np.ndarray, Q: np.ndarray, budget: float, want_fp: str, device, log=print) -> dict:
    """Check 5: the store re-encoded to 4, 2 and 1 bits: CPU = GPU within the repository, both layouts; timings
    (reported). Then back to the build budget: the same contents as before."""
    out, every = {}, np.arange(len(names))
    timed = B1.question_sets(len(names))["timed"][:N_REPO]
    warm = B1.question_sets(len(names))["warmup"]
    for b in WIDTHS:
        store.set_budget(float(AR.tq_bytes(store.n, store.d, b)))
        if store.bits != b:
            raise RuntimeError(f"the rule picked {store.bits} bits, not {b}")
        gpu = top10(store, Q, names, "repo", every, device=device, engine=B2.GPU_ENGINE)
        rd = open_readers(path)
        try:
            for s in rd.values():
                for r in set(names):
                    s.repo_rows(r)
            res = {a: {"share_same": share_same(top10(rd[ARMS[a]], Q, names, "repo", every), gpu, every)}
                   for a in ("fix", "fix-mem")}
            lat, _ = time_arms(rd, Q, [(q, names[q]) for q in timed], [(q, names[q]) for q in warm], ("fix", "fix-mem"))
        finally:
            close_all(rd)
        for a in res:
            res[a].update(lat[a])
            log(f"    {b} bit(s), re-check {store.recheck_depth}, {a}: = GPU for {res[a]['share_same']:.4f}; median "
                f"{res[a]['median_ms']:.2f} ms (p95 {res[a]['p95_ms']:.2f})")
        out[str(b)] = {**res, "recheck": store.recheck_depth}
    store.set_budget(budget)
    out["back_to_build"] = B2.content_fp(store) == want_fp
    out["ok"] = bool(out["back_to_build"] and all(out[str(b)][a]["share_same"] >= SHARE for b in WIDTHS
                                                 for a in ("fix", "fix-mem")))
    return out


def changes_check(path: str, names: np.ndarray, Q: np.ndarray, log=print) -> dict:
    """Check 6: a memory-wise CPU store deletes B2's seeded 1 % and compacts; a plane-wise reader of the same files must
    answer identically each time (one question set, whole memory and repository)."""
    from agentmem.store import MemoryStore

    rng = np.random.default_rng(B2.DELETE_SEED)
    w = MemoryStore.open(path, device="cpu", verify="none", layout="memory")
    out = {}
    try:
        n = w.n
        gone = np.sort(rng.choice(n, int(round(B2.DELETE_SHARE * n)), replace=False))
        qs = np.sort(rng.choice(len(names), min(N_CHANGE_Q, len(names)), replace=False))
        res = {}
        for stage, change in (("deleted", lambda: w.delete(gone)), ("compacted", w.compact)):
            t = time.perf_counter()
            k = change()
            secs = time.perf_counter() - t
            r = MemoryStore.open(path, device="cpu", verify="quick", readonly=True, layout="plane")
            try:
                mine = {sc: top10(w, Q, names, sc, qs) for sc in ("whole", "repo")}
                theirs = {sc: top10(r, Q, names, sc, qs) for sc in ("whole", "repo")}
            finally:
                r.close()
            res[stage] = mine
            out[stage] = {"memories": int(k), "seconds": round(secs, 2),
                          "layouts_identical": bool(all(np.array_equal(mine[s], theirs[s]) for s in mine)),
                          "none_returned": bool(not any(np.isin(mine[s], gone).any() for s in mine))}
        out["compaction_changes_nothing"] = bool(all(np.array_equal(res["deleted"][s], res["compacted"][s])
                                                     for s in ("whole", "repo")))
        out["memories_after"], out["questions"] = w.n, len(qs)
        out["ok"] = bool(out["compaction_changes_nothing"] and w.n == n - len(gone)
                         and all(out[s]["layouts_identical"] and out[s]["none_returned"] for s in res))
    finally:
        w.close()
    log(f"    deleted {out['deleted']['memories']:,}, compacted: layouts identical {out['deleted']['layouts_identical']} / "
        f"{out['compacted']['layouts_identical']}, none returned {out['deleted']['none_returned']}, compaction changes "
        f"nothing {out['compaction_changes_nothing']}")
    return out


def store_tests() -> dict:
    r = subprocess.run([sys.executable, "-m", "pytest", "tests/test_agentmem_store.py", "tests/test_cpu_search.py", "-q",
                        "--color=no", "-p", "no:cacheprovider"], cwd=ROOT, capture_output=True, text=True)
    line = ([ln for ln in r.stdout.splitlines() if " passed" in ln or " failed" in ln][-1:] or ["no summary"])[0]
    return {"ok": r.returncode == 0 and " passed" in line and "failed" not in line, "summary": line.strip(),
            "tail": r.stdout[-1500:] if r.returncode else ""}


# ---------------------------------------------------------------------------------- the stage
def run(synthetic: bool = False, log=print) -> int:
    with RunLock(f"tq_b2b_{os.getuid() if hasattr(os, 'getuid') else 0}"):
        return _run(synthetic, log)


def _run(synthetic: bool, log) -> int:
    import torch

    from agentmem.store import MemoryStore

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.time()
    P = paths(synthetic)
    os.makedirs(P["dir"], exist_ok=True)
    os.makedirs(P["stores"], exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not synthetic and (device.type != "cuda" or not FS.triton_available()):
        raise SystemExit("B2b needs the T4 runtime of B2: it builds B2's store on the GPU and times the CPU beside it "
                         "(Colab: Runtime → Change runtime type → T4 GPU).")
    if not CS.available():
        raise SystemExit(f"B2b times the C kernel, which could not be built here: {CS.build_error()}")
    checks = []

    def add(name, ok, detail):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})
        log(f"  [{'PASS' if ok else 'FAIL'}] {name} — {detail}")

    log("0 · inputs …")
    code4 = S4.code_version()
    add("1 · A4's code (it builds the quantizers) is version " + EXPECTED_A4 if not synthetic else "1 · A4's code present",
        synthetic or code4 == EXPECTED_A4, f"A4 code here {code4}")
    rep2 = read_json(os.path.join(P["b2"], "report.json"), None)
    ok2 = bool(rep2) and rep2.get("all_pass") and rep2.get("synthetic") == synthetic and (
        synthetic or rep2.get("version") == EXPECTED_B2)
    add(f"1 · B2's report passes{'' if synthetic else ', is real and is version ' + EXPECTED_B2}", ok2,
        "missing" if not rep2 else f"version {rep2.get('version')}, all checks passed {rep2.get('all_pass')}")
    miss = []
    for key in MODELS:
        st = read_json(os.path.join(P["b2"], key, "steps.json"), {}) or {}
        if not os.path.exists(os.path.join(P["b2"], key, "answers_3.npz")):
            miss.append(f"{key}/answers_3.npz")
        elif ok2 and (st.get("answers") or {}).get("fingerprint") != rep2["models"][key]["answers"]["fingerprint"]:
            miss.append(f"{key}: the saved answers are not those of B2's report")
    add("1 · B2's saved GPU answers are present for both models and belong to its report", not miss,
        "; ".join(miss) if miss else "both")
    here = {k: os.environ[k] for k in THREAD_VARS if k in os.environ}
    add("1 · the process runs without thread variables", synthetic or not here, f"{here}" if here else "none set")
    if not all(c["pass"] for c in checks):
        log("\nSOME CHECKS FAILED — B2b needs A4's code and B2's results in this project folder.")
        return 1
    saved = S4.RESULTS, S4.FIGS
    try:
        S4.RESULTS, S4.FIGS = RESULTS, os.path.join(RESULTS, "figures")
        inp = S4.load_inputs(synthetic, log)
    finally:
        S4.RESULTS, S4.FIGS = saved
    for c in inp["checks"]:
        add("1 · " + c["check"], c["pass"], c["detail"])
    if not all(c["pass"] for c in checks):
        log("\nSOME CHECKS FAILED (inputs).")
        return 1
    vers, results = code_version(), {}
    names = np.asarray(list(inp["q_repo"]), dtype=object)
    for key in (PRIMARY,) + tuple(k for k in MODELS if k != PRIMARY):
        e = inp["emb"][key]
        n, d = e["X"].shape
        fp = hashlib.sha256(json.dumps({"eval": EVAL_VERSION, "code": vers, "a3": e["fingerprint"],
                                        "b2": rep2["models"][key]["build"]["store_fp"],
                                        "synthetic": synthetic}, sort_keys=True).encode()).hexdigest()[:16]
        done = B2.load_steps(P, key, fp)
        todo = [s for s in STEPS[key] if s not in done]
        log(f"{key}: {len(STEPS[key]) - len(todo)} / {len(STEPS[key])} steps saved earlier"
            + (f", to do: {', '.join(todo)}" if todo else ""))
        if not todo:
            results[key] = done
            continue
        ctx = S4.context_for(inp, key)
        Q, m = e["Q"], len(names)
        repos, meta = list(inp["mem_repo"]), B2.memory_meta(ctx)
        budget = B2.budgets(n, d, synthetic)["build"]
        spath = os.path.join(P["stores"], key)
        want = rep2["models"][key]["build"]["store_fp"]
        state = {"store": None, "readers": None}
        score_q = B1.question_sets(m)["score_check"][:N_SCORE]
        k3 = AR.RECHECK_DEPTH[B2.BUILD_BITS]

        def drop_readers():
            if state["readers"]:
                close_all(state["readers"])
                state["readers"] = None

        def need_store():
            """B2's store, opened for writing on the GPU: still open, reused from local disk, or built again."""
            if state["store"] is not None and B2.content_fp(state["store"]) == want:
                return state["store"]
            drop_readers()
            if state["store"] is not None:
                state["store"].close()
                state["store"] = None
            try:
                s = MemoryStore.open(spath, device=device, verify="quick")
                if B2.content_fp(s) == want:
                    state["store"] = s
                    log(f"  {key}: the store saved on local disk is reused")
                    return s
                s.close()
            except Exception:                                         # noqa: BLE001 — built below
                pass
            log(f"  {key}: building B2's store ({B2.N_BATCHES} batches) …")
            s, info = B2.build_store(spath, e["X"], repos, meta, budget, device, log=lambda *a: None)
            state["store"], state["info"] = s, info
            return s

        def need_readers():
            need_store()
            if state["readers"] is None:
                state["readers"] = open_readers(spath)
            return state["readers"]

        def step(name, fn):
            if name in done:
                return
            log(f"  {key} · {name} …")
            t = time.time()
            res = fn()
            res["seconds_step"] = round(time.time() - t, 1)
            B2.save_step(P, key, name, res, fp)
            done[name] = read_json(B2.steps_path(P, key), {})[name]

        def do_build():
            s = need_store()
            got = B2.content_fp(s)
            r = {"store_fp": got, "b2_store_fp": want, "ok": got == want, "stats": s.stats(),
                 "add_seconds": state.get("info", {}).get("add_seconds")}
            log(f"    contents {got} ({'=' if r['ok'] else '≠'} B2's {want}); {r['stats']['bits']} bits, re-check "
                f"{r['stats']['recheck']}, {r['stats']['memories']:,} memories")
            return r

        def do_latency():
            out, arrays = latency(need_readers(), names, m, Q, key == PRIMARY, log)
            B2.save_arrays(P, key, "timings", **{k.replace("-", "_"): v for k, v in arrays.items()})
            return out

        def do_answers():
            return answers_check(need_readers(), names, Q, B2.load_arrays({"dir": P["b2"]}, key, "answers_3"), k3, score_q, log)

        def do_widths():
            s = need_store()
            drop_readers()
            return widths_check(s, spath, names, Q, budget, want, device, log)

        def do_changes():
            need_store()
            drop_readers()
            state["store"].close()
            state["store"] = None
            return changes_check(spath, names, Q, log)

        step("build", do_build)
        if not done["build"]["ok"]:
            results[key] = done
            add(f"2 · {key}: the store equals B2's", False, "contents differ — nothing after this can be compared with B2")
            log("\nSOME CHECKS FAILED (the store).")
            return 1
        step("latency", do_latency)
        step("scores", lambda: scores_check(need_readers(), need_store(), names, Q, score_q, device, log))
        step("answers", do_answers)
        if key == PRIMARY:
            step("widths", do_widths)
            step("changes", do_changes)
        drop_readers()
        if state["store"] is not None:
            state["store"].close()
        results[key] = done
        if device.type == "cuda":
            torch.cuda.empty_cache()
    log("the store's and the CPU kernel's unit tests, both layouts …")
    ut = store_tests()
    log(f"  {ut['summary']}")
    rep = report(results, ut, checks, synthetic, vers, code4, rep2, device, t0)
    write_json_atomic(P["report"], rep, indent=1, default=float)
    print_report(rep)
    return 0 if rep["all_pass"] else 1


# ---------------------------------------------------------------------------------- rules and report
def keep_rule(lat: dict) -> dict:
    """Protocol §3: memory-wise becomes the CPU default if its p95 within the repository is ≥ 20 % lower than `fix`'s
    and neither its median there nor its whole-memory median is more than 5 % higher."""
    f, m = lat["repo"]["fix"], lat["repo"]["fix-mem"]
    r = {"p95_ratio": m["p95_ms"] / f["p95_ms"], "median_ratio": m["median_ms"] / f["median_ms"],
         "whole_ratio": lat["whole"]["fix-mem"]["median_ms"] / lat["whole"]["fix"]["median_ms"]}
    ok = r["p95_ratio"] <= 1 - KEEP_P95_GAIN and max(r["median_ratio"], r["whole_ratio"]) <= 1 + KEEP_MEDIAN_SLACK
    return {**r, "keep": "memory" if ok else "plane", "arm": "fix-mem" if ok else "fix"}


def report(results: dict, ut: dict, checks: list, synthetic: bool, vers: str, code4: str, rep2: dict, device, t0) -> dict:
    import torch

    def add(no, name, ok, detail):
        checks.append({"check": f"{no} · {name}", "pass": bool(ok), "detail": detail})

    for key, r in results.items():
        add(2, f"{key}: the store equals B2's", r["build"]["ok"], f"{r['build']['store_fp']} vs {r['build']['b2_store_fp']}")
        s = r["scores"]
        add(3, f"{key}: fix = float64 (≤ {SCORE_TOL:g}); fix-mem = fix bit for bit", s["ok"],
            f"error {s['score_err']:.1e}; {s['whole_bit_identical']} / {s['questions_whole']} whole, "
            f"{s['repo_bit_identical']} / {s['questions_repo']} repository")
        a = r["answers"]
        add(4, f"{key}: the re-checked top 10 = B2's GPU answers (≥ {SHARE})", a["ok"],
            "; ".join(f"{k}: repository {a[k]['repo']:.4f}, whole {a[k]['whole']:.4f}" for k in ("fix", "fix-mem")))
    p = results[PRIMARY]
    w, c, lat = p["widths"], p["changes"], p["latency"]
    add(5, f"{PRIMARY}: 4, 2 and 1 bits — CPU = GPU within the repository (≥ {SHARE}), both layouts; back to 3 bits = the "
           "same contents", w["ok"], "; ".join(f"{b}: {w[str(b)]['fix']['share_same']:.4f} / "
                                              f"{w[str(b)]['fix-mem']['share_same']:.4f}" for b in WIDTHS)
        + f"; back {w['back_to_build']}")
    add(6, f"{PRIMARY}: deleting and compacting in the memory-wise layout = a plane-wise reader; none returned", c["ok"],
        f"{c['deleted']['memories']:,} deleted; identical {c['deleted']['layouts_identical']} / "
        f"{c['compacted']['layouts_identical']}; compaction changes nothing {c['compaction_changes_nothing']}")
    add(6, "the store's and the CPU kernel's tests pass in both layouts (crashes included)", ut["ok"], ut["summary"])
    keep = keep_rule(lat)
    dec = lat["repo"][keep["arm"]]
    b2m = rep2["models"][PRIMARY]["latency"]["cpu_repo"]["median_ms"]
    ratio = lat["fixed"]["fix"]["median_ms"] / lat["fixed"]["b2"]["median_ms"]
    ok_a = all(ch["pass"] for ch in checks if ch["check"][:1] in "23456")
    crit = {"B2b-A": {"met": ok_a}, "B2b-S": {"met": dec["median_ms"] <= LATENCY_MS, "median_ms": dec["median_ms"],
                                             "p95_ms": dec["p95_ms"], "layout": keep["keep"], "arm": keep["arm"]}}
    out = {"models": results, "unit_tests": ut, "checks": checks, "criteria": crit, "layout_rule": keep,
           "thread_clash": {"fixed_cost_b2_ms": lat["fixed"]["b2"]["median_ms"],
                            "fixed_cost_fix_ms": lat["fixed"]["fix"]["median_ms"], "ratio": ratio,
                            "confirmed": bool(ratio <= CONFIRM_RATIO)},
           "b2_reproduced": {"b2_report_median_ms": b2m, "b2_arm_median_ms": lat["repo"]["b2"]["median_ms"],
                             "ratio": lat["repo"]["b2"]["median_ms"] / b2m},
           "synthetic": synthetic, "version": vers, "a4_code": code4, "b2_version": rep2.get("version"),
           "device": torch.cuda.get_device_name(0) if getattr(device, "type", "") == "cuda" else "cpu",
           "seconds": round(time.time() - t0, 1)}
    out["all_pass"] = all(ch["pass"] for ch in checks)
    return out


def print_report(rep: dict) -> None:
    lat = rep["models"][PRIMARY]["latency"]
    print("\n================ B2b · the CPU search without the thread clash (protocol P2 §3) ================")
    print(f"CPU {lat['cpu']['model']}, {lat['cpu']['cores']} cores · device {rep['device']}"
          + ("   (GENERATED DATA — a pipeline check, not a result)" if rep["synthetic"] else ""))
    print(f"\n{PRIMARY}, 3 bits, re-check 20 — ms per question, median (95th percentile):")
    print(f"  {'':34s}{'b2 (as B2)':>18s}{'fix':>18s}{'fix-mem':>18s}")
    for scope, title in (("repo", "within the bug's repository"), ("whole", "whole memory"),
                         ("fixed", "only 50 memories (fixed cost)")):
        print(f"  {title:34s}" + "".join(f"{lat[scope][a]['median_ms']:9.2f} ({lat[scope][a]['p95_ms']:6.2f})" for a in ARMS))
    w = rep["models"][PRIMARY]["widths"]
    for b in WIDTHS:
        print(f"  {f'repository, {b} bit(s), re-check ' + str(w[str(b)]['recheck']):34s}{'—':>18s}"
              + "".join(f"{w[str(b)][a]['median_ms']:9.2f} ({w[str(b)][a]['p95_ms']:6.2f})" for a in ("fix", "fix-mem")))
    for key, r in rep["models"].items():
        if key != PRIMARY:
            v = r["latency"]["repo"]
            print(f"  {'repository, ' + key:34s}{'—':>18s}"
                  + "".join(f"{v[a]['median_ms']:9.2f} ({v[a]['p95_ms']:6.2f})" for a in ("fix", "fix-mem")))
    t, b, k, c = rep["thread_clash"], rep["b2_reproduced"], rep["layout_rule"], rep["criteria"]
    print(f"\nB2's own path again: {b['b2_arm_median_ms']:.2f} ms (B2 reported {b['b2_report_median_ms']:.2f})")
    print(f"Thread clash the cause here? {'CONFIRMED' if t['confirmed'] else 'NOT CONFIRMED'} — fixed cost "
          f"{t['fixed_cost_b2_ms']:.2f} → {t['fixed_cost_fix_ms']:.2f} ms (ratio {t['ratio']:.2f}, confirmed if ≤ {CONFIRM_RATIO})")
    print(f"Layout kept: {k['keep']}-wise — memory-wise / plane-wise: p95 {k['p95_ratio']:.2f} (needs ≤ {1 - KEEP_P95_GAIN:g}), "
          f"median {k['median_ratio']:.2f}, whole memory {k['whole_ratio']:.2f} (need ≤ {1 + KEEP_MEDIAN_SLACK:g})")
    print(f"\nB2b-A (answers: checks 2–6): {'MET' if c['B2b-A']['met'] else 'NOT MET'}")
    s = c["B2b-S"]
    print(f"B2b-S (speed): {'MET' if s['met'] else 'NOT MET'} — CPU within the repository, {s['layout']}-wise codes: median "
          f"{s['median_ms']:.2f} ms (≤ {LATENCY_MS:g}), 95th percentile {s['p95_ms']:.2f} ms (reported)")
    print("\nChecks:")
    for ch in rep["checks"]:
        print(f"  [{'PASS' if ch['pass'] else 'FAIL'}] {ch['check']} — {ch['detail']}")
    print("\nALL CHECKS PASS" if rep["all_pass"] else "\nSOME CHECKS FAILED")


def status(synthetic: bool = False) -> dict:
    P = paths(synthetic)
    out = {"models": {}, "report": "to do"}
    for key in MODELS:
        s = read_json(B2.steps_path(P, key), {}) or {}
        out["models"][key] = [k for k in STEPS[key] if k in s]
    rep = read_json(P["report"], None)
    if rep:
        out["report"] = "ALL CHECKS PASS" if rep.get("all_pass") else "SOME CHECKS FAILED"
    return out


def print_status(s: dict) -> None:
    for k, done in s["models"].items():
        print(f"B2b · {k}: {len(done)} / {len(STEPS[k])} steps saved ({', '.join(done) or 'none'})")
    print(f"  report: {s['report']}")


def progress_count(synthetic: bool = False) -> int:
    s = status(synthetic)
    return sum(len(v) for v in s["models"].values()) + int(s["report"] != "to do")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    syn = "--synthetic" in argv
    if "--status" in argv:
        print_status(status(syn))
        return 0
    here = {k: os.environ[k] for k in THREAD_VARS if k in os.environ}
    if here:                                                         # libraries read them when they load: start afresh
        print(f"removing thread variables {here} and starting again (they would hide the clash that B2b measures)", flush=True)
        env = {k: v for k, v in os.environ.items() if k not in THREAD_VARS}
        os.execve(sys.executable, [sys.executable, "-u", "-m", "experiments.stage_b2b", *argv], env)
    return run(syn)


if __name__ == "__main__":
    sys.exit(main())
