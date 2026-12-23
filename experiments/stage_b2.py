"""AgentMem Phase 2 · B2 — the memory store: add, search, delete, survive crashes, run on a CPU
(protocol docs/AGENTMEM_P2_PROTOCOL.md §2).

    python -m experiments.stage_b2               # real run (a CUDA GPU; reads A3–A5, never changes them)
    python -m experiments.stage_b2 --synthetic   # offline pipeline check on A5's synthetic outputs (NOT a result)
    python -m experiments.stage_b2 --status

Steps, each saved when done under results/b2/ (a restart repeats none of them; a store lost with the runtime is
rebuilt — the same batches give the same codes):
  0. inputs — A4's code version, A5's report and run-0 units (1 and 3 bits); A3's inputs, every shard hash verified;
  per model: build the store from A3's embeddings in 20 batches under ⅛ of fp32 (the rule: 3 bits, re-check 20) →
  codes = one quantization of everything (check 2) → answers = A5's run-0 answers, whole memory and within the
  repository, without and with re-check (check 3) → CPU = float64 = GPU (check 4);
  Qwen3 only: latency (GPU and CPU) → reopen and checksums (check 5) → re-encode to 1/16 (1 bit, re-check 80) and
  check 2–3 again → delete 1 % and compact (check 6);
  then the kill loop (check 7), the crash-injection unit tests (check 8), the report.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

from turboquant import cpu_search as CS
from turboquant import fastsearch as FS

from . import agentmem_eval as V
from . import agentmem_formats as F
from . import b2_killloop as KL
from . import stage_a4 as S4
from . import stage_a5 as S5
from . import stage_b1 as B1
from .checkpoint import RunLock, read_json, write_json_atomic
from agentmem import rule as AR

ROOT = S4.ROOT
RESULTS = os.path.join(ROOT, "results")
MODELS, PRIMARY = S4.MODELS, S4.PRIMARY
EXPECTED_A4 = "bc0476cb59f5eac9"
EXPECTED_A5 = "8d199faf0bb79515"
N_BATCHES = 20
BUILD_SHARE, REENCODE_SHARE = 1 / 8, 1 / 16          # RAM budgets as shares of fp32 for every memory
BUILD_BITS, REENCODE_BITS = 3, 1
N_SCORE, N_REOPEN, N_DELETE_Q, N_CPU_REPO, N_CPU_WHOLE = 200, 200, 200, 500, 50
DELETE_SHARE, DELETE_SEED = 0.01, 20261223
KILL = {"batch": 1000, "n_batches": 64, "n_kills": 20, "max_delay": 1.5}
SCORE_TOL = 2e-5
REPRO_SHARE, REPRO_MEAN = 0.995, 1e-3
CPU_SHARE = 0.995
LATENCY_MS = 10.0
CHUNK = 32
GPU_ENGINE = "fastsearch"      # B1's kernels (on a CPU, generated data only: their PyTorch path); the CPU uses "c"
EVAL_VERSION = "b2-eval-1"
STEPS = {PRIMARY: ("build", "codes", "answers", "cpu", "latency", "reopen", "reencode", "delete"),
         **{k: ("build", "codes", "answers", "cpu") for k in MODELS if k != PRIMARY}}


def paths(synthetic: bool) -> dict:
    sfx = "_synthetic" if synthetic else ""
    d = os.path.join(RESULTS, "b2" + sfx)
    return {"dir": d, "a5": os.path.join(RESULTS, "a5" + sfx), "report": os.path.join(d, "report.json"),
            "stores": os.environ.get("TQ_B2_STORE_DIR", os.path.join("/tmp", "tq_b2_stores" + sfx))}


def code_version() -> str:
    h = hashlib.sha256()
    for rel in ("agentmem/store.py", "agentmem/rule.py", "turboquant/cpu_search.c", "turboquant/cpu_search.py",
                "turboquant/fastsearch.py", "turboquant/quant_mse.py", "experiments/stage_b2.py",
                "experiments/b2_killloop.py", "experiments/agentmem_eval.py"):
        with open(os.path.join(ROOT, rel), "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


def stats(a) -> dict:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return {"median_ms": float(np.median(a)), "p95_ms": float(np.quantile(a, 0.95)), "n": int(len(a))} if len(a) else {}


# ---------------------------------------------------------------------------------- saved steps
def steps_path(P: dict, key: str) -> str:
    return os.path.join(P["dir"], key, "steps.json")


def load_steps(P: dict, key: str, fp: str) -> dict:
    s = read_json(steps_path(P, key), {}) or {}
    return {k: v for k, v in s.items() if v.get("fingerprint") == fp}


def save_step(P: dict, key: str, name: str, res: dict, fp: str) -> None:
    os.makedirs(os.path.join(P["dir"], key), exist_ok=True)
    s = read_json(steps_path(P, key), {}) or {}
    s[name] = {**res, "fingerprint": fp, "when": time.strftime("%Y-%m-%d %H:%M:%S")}
    write_json_atomic(steps_path(P, key), s, indent=1, default=float)


def save_arrays(P: dict, key: str, name: str, **arrs) -> None:
    d = os.path.join(P["dir"], key)
    os.makedirs(d, exist_ok=True)
    tmp = os.path.join(d, f"{name}.tmp.npz")
    np.savez_compressed(tmp, **arrs)
    os.replace(tmp, os.path.join(d, f"{name}.npz"))


def load_arrays(P: dict, key: str, name: str) -> dict:
    z = np.load(os.path.join(P["dir"], key, f"{name}.npz"))
    return {n: z[n] for n in z.files}


# ---------------------------------------------------------------------------------- the store's data
def batches(n: int, k: int = N_BATCHES) -> list:
    e = np.linspace(0, n, k + 1).astype(int)
    return [(int(a), int(b)) for a, b in zip(e[:-1], e[1:]) if b > a]


def memory_meta(ctx) -> list:
    """{"attempt", "step"} per memory: the attempt's index and the memory's position within it."""
    att = ctx.attempt_of_row
    o = np.argsort(att, kind="stable")
    first = np.r_[0, np.flatnonzero(np.diff(att[o])) + 1]
    step = np.empty(len(att), np.int64)
    step[o] = np.arange(len(att)) - np.repeat(first, np.diff(np.r_[first, len(att)]))
    return [{"attempt": int(a), "step": int(s)} for a, s in zip(att, step)]


def budgets(n: int, d: int, synthetic: bool) -> dict:
    """⅛ and 1/16 of fp32. Generated data is small, so the d × d rotation weighs more: there the budgets are the
    smallest at which the rule picks 3 and 1 bits (said in the report)."""
    out = {"build": BUILD_SHARE * n * d * 4, "reencode": REENCODE_SHARE * n * d * 4, "scaled": False}
    if synthetic and (AR.choose(n, d, out["build"])["bits"] != BUILD_BITS
                      or AR.choose(n, d, out["reencode"])["bits"] != REENCODE_BITS):
        out.update(build=float(AR.tq_bytes(n, d, BUILD_BITS)), reencode=float(AR.tq_bytes(n, d, REENCODE_BITS)),
                   scaled=True)
    return out


def content_fp(store) -> str:
    """The store's contents (codes, norms, ids, copies, tombstones) by their checksums, independent of file names."""
    man = store.man
    body = [man["mode"], man["bits"], man["recheck"], man["repos"],
            [(s["n"], sorted(s["sha256"].items())) for s in man["segments"]],
            (man["tombstones"] or {}).get("sha256")]
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]


def build_store(path: str, X16: np.ndarray, repos: list, meta: list, budget: float, device, log=print):
    import shutil

    from agentmem.store import MemoryStore

    shutil.rmtree(path, ignore_errors=True)
    seed = F.derive_seed(F.BASE_SEED, "a4-tq-0")                    # A4's run-0 quantizer: answers comparable to A5
    t0 = time.time()
    s = MemoryStore.create(path, X16.shape[1], budget, seed=seed, device=device)
    adds = []
    for lo, hi in batches(X16.shape[0]):
        t = time.perf_counter()
        s.add(X16[lo:hi], repos[lo:hi], meta=meta[lo:hi])
        adds.append({"n": hi, "seconds": round(time.perf_counter() - t, 3), "mode": s.mode, "bits": s.bits})
        log(f"    added {hi:,} memories ({s.mode}{s.bits if s.mode == 'tq' else ''}) in {adds[-1]['seconds']:.2f} s")
    total = sum(a["seconds"] for a in adds)
    disk = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs)
    return s, {"adds": adds, "add_seconds": round(total, 2), "memories_per_s": X16.shape[0] / max(total, 1e-9),
               "seconds": round(time.time() - t0, 1), "stats": s.stats(), "disk_bytes": int(disk),
               "store_fp": content_fp(s), "seed": seed}


# ---------------------------------------------------------------------------------- check 2: codes
def codes_vs_one_shot(store, X, b: int, device) -> dict:
    """The store's codes (built batch by batch, re-encoded on the way) vs one quantization of every memory by A4's
    run-0 quantizer (`TurboQuantIndex.add`, as A4–B1). Differing coordinates must lie within TIE_DIST of a cell
    boundary (float64), at most TIE_SHARE of all; norms within A4's float32 tolerance."""
    import torch

    d = X.shape[1]
    idx = F.tq_index(d, b, 0, device)
    idx.add(X.float())
    one = FS.from_index(idx)
    del idx
    mine = store._device_codes(device)
    Pi64, bnd = one.Pi.double(), idx_bounds(d, b, device)
    nd, far, total = 0, 0.0, 0
    for s in range(0, one.n, 16384):
        e = min(one.n, s + 16384)
        a, o = FS.from_planes(mine.planes, s, e), FS.from_planes(one.planes, s, e)
        diff = a != o
        k = int(diff.sum())
        total += diff.numel()
        if k:
            nd += k
            r, c = torch.nonzero(diff, as_tuple=True)
            u = X[s:e][r].double()
            u = u / u.norm(dim=1, keepdim=True).clamp_min(1e-300)
            y = (u * Pi64[c]).sum(1)                                     # (Πu)_c in float64
            far = max(far, float((y[:, None] - bnd[None, :]).abs().min(dim=1).values.max()))
    rel = float(((mine.norms.double() - one.norms.double()).abs() / one.norms.double().clamp_min(1e-30)).max())
    out = {"bits": b, "differing": nd, "coordinates": total, "share_identical": 1 - nd / max(total, 1),
           "max_boundary_distance": far, "norm_rel_diff": rel, "norm_rtol": S4.norm_rtol(d),
           "tie_dist": S4.TIE_DIST, "tie_share": S4.TIE_SHARE}
    out["ok"] = bool(nd <= S4.TIE_SHARE * total and (nd == 0 or far <= S4.TIE_DIST) and rel <= S4.norm_rtol(d))
    return out


def idx_bounds(d: int, b: int, device):
    """The cell boundaries in float64 (they depend on d and b only)."""
    import torch

    from turboquant.quant_mse import TurboQuantMSE, TurboQuantMSEConfig

    q = TurboQuantMSE(TurboQuantMSEConfig(d=d, b=b, seed=0, compute_dtype=torch.float64), device=device)
    return q.boundaries.double()


# ---------------------------------------------------------------------------------- check 3: answers
def answers(store, ctx, Q: np.ndarray, depths, device=None, engine=None, qids=None, scopes=("whole", "repo")) -> dict:
    """Store answers measured as A5: {depth: {"repo": (m, M), "whole": (m, M), "recall5": (m,), "top_whole": (m, 10),
    "top_repo": (m, 10)}}, for the questions qids (default all) in batches of CHUNK. Memory ids are A3 row numbers
    (the store was filled in A3's order)."""
    m = ctx.m
    qids = np.arange(m) if qids is None else np.asarray(qids)
    covered = ctx.minrank[0] < len(ctx.sizes)
    out = {k: {"repo": np.zeros((m, len(V.METRICS)), np.float32), "whole": np.zeros((m, len(V.METRICS)), np.float32),
               "recall5": np.zeros(m, np.float32), "top_whole": np.full((m, V.K), -1, np.int64),
               "top_repo": np.full((m, V.K), -1, np.int64)} for k in depths}
    q_repo = np.asarray(ctx.q_repo_names, dtype=object)
    for k in depths:
        for s in (range(0, len(qids), CHUNK) if "whole" in scopes else ()):
            qq = qids[s:s + CHUNK]
            top = store.search(Q[qq], k=V.K, recheck=k, device=device, engine=engine).ids
            out[k]["top_whole"][qq] = top
            out[k]["whole"][qq] = V.metrics(ctx, qq, top, covered[qq])
            out[k]["recall5"][qq] = V.recall5(ctx, qq, top)
        for r in (sorted(set(q_repo[qids])) if "repo" in scopes else ()):
            qr = qids[q_repo[qids] == r]
            if len(store.repo_rows(r)) == 0:                            # A5: no memory in the repository → 0
                continue
            for s in range(0, len(qr), CHUNK):
                qq = qr[s:s + CHUNK]
                top = store.search(Q[qq], k=V.K, repo=r, recheck=k, device=device, engine=engine).ids
                out[k]["top_repo"][qq] = top
                out[k]["repo"][qq] = V.metrics(ctx, qq, top, covered[qq])
    return out


def compare_a5(res: dict, a5: dict, depths) -> dict:
    """Share of questions whose metrics (each scope) and Recall@5 equal A5's run-0 values, and the mean differences."""
    out = {}
    h = V.M_IDX["hit5"]
    for k in depths:
        ref, mine = a5[k], res[k]
        same = {sc: (np.abs(mine[sc] - ref[sc]) <= 1e-6).all(1) for sc in ("repo", "whole")}
        same["recall5"] = np.abs(mine["recall5"] - ref["recall5"]) <= 1e-6
        diffs = {"hit5_repo": float(mine["repo"][:, h].mean() - ref["repo"][:, h].mean()),
                 "hit5_whole": float(mine["whole"][:, h].mean() - ref["whole"][:, h].mean()),
                 "recall5": float(mine["recall5"].mean() - ref["recall5"].mean())}
        out[str(k)] = {"share_identical": {sc: float(v.mean()) for sc, v in same.items()}, "mean_diff": diffs,
                       "hit5_repo": float(mine["repo"][:, h].mean()), "recall5": float(mine["recall5"].mean())}
        out[str(k)]["ok"] = bool(min(out[str(k)]["share_identical"].values()) >= REPRO_SHARE
                                 and max(abs(v) for v in diffs.values()) <= REPRO_MEAN)
    out["ok"] = all(out[str(k)]["ok"] for k in depths)
    return out


# ---------------------------------------------------------------------------------- check 4: CPU
def cpu_check(store, ctx, Q: np.ndarray, gpu: dict, depth: int, qs: np.ndarray, device, log=print) -> dict:
    """CPU scores (C kernel) vs float64 on the score-check questions; the CPU's re-checked top 10 vs the GPU's —
    whole memory on those questions, within the repository on every question."""
    import torch

    if not CS.available():
        return {"ok": False, "detail": f"C kernel not available: {CS.build_error()}"}
    codes = store._device_codes(device)
    Qg = torch.as_tensor(Q, device=device)
    ref = B1.reference_scores(codes, Qg, qs)
    PiT, cent = store._cpu_quant(store.bits)
    err, t = 0.0, time.time()
    for j, q in enumerate(qs):
        s = CS.scores(store._planes.view(), store._norms.view(), cent, np.ascontiguousarray(Q[q:q + 1] @ PiT), store.bits)
        err = max(err, float(np.abs(s[0].astype(np.float64) - ref[j].cpu().numpy()).max()))
    del ref
    t_scores = time.time() - t
    cpu = answers(store, ctx, Q, (depth,), device="cpu", engine="c", qids=qs, scopes=("whole",))[depth]
    whole_same = float((cpu["top_whole"][qs] == gpu["top_whole"][qs]).all(1).mean())
    cpu_r = answers(store, ctx, Q, (depth,), device="cpu", engine="c", scopes=("repo",))[depth]
    has = (gpu["top_repo"] >= 0).any(1)
    repo_same = float((cpu_r["top_repo"][has] == gpu["top_repo"][has]).all(1).mean())
    out = {"score_err": err, "score_questions": len(qs), "whole_share_same": whole_same, "whole_questions": len(qs),
           "repo_share_same": repo_same, "repo_questions": int(has.sum()), "threads": os.cpu_count(),
           "kernel": CS.info(), "seconds_scores": round(t_scores, 1)}
    out["ok"] = bool(err <= SCORE_TOL and whole_same >= CPU_SHARE and repo_same >= CPU_SHARE)
    log(f"    CPU: score error {err:.1e}; top 10 = GPU for {whole_same:.4f} (whole, {len(qs)}) and {repo_same:.4f} "
        f"(repository, {int(has.sum())})")
    return out


# ---------------------------------------------------------------------------------- latency
def _time(fn) -> float:
    t = time.perf_counter()
    fn()
    return (time.perf_counter() - t) * 1e3


def latency(store, ctx, Q: np.ndarray, device, synthetic: bool, log=print) -> dict:
    """Per question, batch 1, after a warm-up, the float16 copy in the operating system's cache: GPU whole memory and
    within the repository (the 1,380 timed questions), CPU within the repository (500), CPU whole memory (50)."""
    import torch

    sets = B1.question_sets(ctx.m)
    names = np.asarray(ctx.q_repo_names, dtype=object)
    cuda = getattr(device, "type", str(device)) == "cuda"
    gpu_engine = "fastsearch"
    tune = []
    grid = B1.GRID if cuda and FS.triton_available() else [{}]
    for g in grid:
        store.gpu_config = dict(g)
        store.search(Q[sets["tune"][:1]], k=V.K, device=device, engine=gpu_engine)
        ts = [_time(lambda q=q: store.search(Q[q:q + 1], k=V.K, device=device, engine=gpu_engine)) for q in sets["tune"]]
        tune.append({**g, "median_ms": float(np.median(ts))})
    best = min(tune, key=lambda r: r["median_ms"])
    store.gpu_config = {k: best[k] for k in ("block_n", "num_warps") if k in best}
    timed, warm = sets["timed"], sets["warmup"]
    for r in set(names):                                # each repository's row list, built once per store change
        store.repo_rows(r)
    out = {"config": store.gpu_config, "tuning": tune}
    for name, dev, eng, qs, scope in (("gpu_whole", device, gpu_engine, timed, None),
                                      ("gpu_repo", device, gpu_engine, timed, "repo"),
                                      ("cpu_repo", "cpu", None, timed[:N_CPU_REPO], "repo"),
                                      ("cpu_whole", "cpu", None, timed[:N_CPU_WHOLE], None)):
        for q in (warm if name != "cpu_whole" else warm[:3]):
            store.search(Q[q:q + 1], k=V.K, repo=names[q] if scope else None, device=dev, engine=eng)
        lat = [_time(lambda q=q: store.search(Q[q:q + 1], k=V.K, repo=names[q] if scope else None, device=dev,
                                              engine=eng)) for q in qs]
        out[name] = stats(lat)
        if scope:
            out[name]["repo_sizes"] = stats([len(store.repo_rows(names[q])) for q in qs])
        log(f"    {name}: median {out[name]['median_ms']:.2f} ms (p95 {out[name]['p95_ms']:.2f}, {len(qs)} questions)")
    out["cpu"] = {"cores": os.cpu_count(), "model": _cpu_model(), "kernel": CS.info()}
    out["device"] = torch.cuda.get_device_name(0) if cuda else "cpu"
    out["sets_disjoint"] = bool(not set(sets["tune"]) & set(timed))
    return out


def _cpu_model() -> str:
    try:
        for ln in open("/proc/cpuinfo"):
            if ln.startswith("model name"):
                return ln.split(":", 1)[1].strip()
    except OSError:
        pass
    import platform

    return platform.processor() or platform.machine()


# ---------------------------------------------------------------------------------- check 5: reopening
def reopen_check(path: str, store, Q: np.ndarray, qs: np.ndarray, depth: int, device, engine: str) -> tuple:
    """Close, reopen (timed, quick and full verification), the same answers as before closing (same batches), full
    verification; one flipped byte in a committed segment's float16 copy (full) and codes (quick) must be detected."""
    from agentmem.store import ChecksumError, MemoryStore

    def ask(s):
        return np.concatenate([s.search(Q[qs[i:i + CHUNK]], k=V.K, recheck=depth, engine=engine).ids
                               for i in range(0, len(qs), CHUNK)])

    cfg = dict(store.gpu_config)
    before = ask(store)
    store.close()
    t = time.perf_counter()
    s = MemoryStore.open(path, device=device, verify="quick")
    t_quick = time.perf_counter() - t
    s.close()
    t = time.perf_counter()
    s = MemoryStore.open(path, device=device, verify="full")
    t_full = time.perf_counter() - t
    s.gpu_config = cfg
    same = float((ask(s) == before).all(1).mean())
    s.verify(full=True)
    s.close()
    man = json.load(open(os.path.join(path, "MANIFEST")))
    seg = man["segments"][len(man["segments"]) // 2]
    detected = {}
    for key, verify in (("copy", "full"), ("planes", "quick")):
        f = os.path.join(path, "segments", seg["name"], seg["files"][key])
        size = os.path.getsize(f)
        pos = size // 2 + 1
        fd = os.open(f, os.O_RDWR)
        try:
            old = os.pread(fd, 1, pos)
            os.pwrite(fd, bytes([old[0] ^ 0x20]), pos)
            try:
                MemoryStore.open(path, device="cpu", verify=verify, readonly=True).close()
                detected[key] = False
            except ChecksumError:
                detected[key] = True
            os.pwrite(fd, old, pos)
        finally:
            os.close(fd)
    s = MemoryStore.open(path, device=device, verify="full")
    s.gpu_config = cfg
    out = {"open_quick_s": round(t_quick, 3), "open_full_s": round(t_full, 3), "share_same_answers": same,
           "questions": len(qs), "full_verification": True, "flipped_byte_detected": detected,
           "segment": seg["name"]}
    out["ok"] = bool(same == 1.0 and all(detected.values()))
    return s, out


# ---------------------------------------------------------------------------------- check 6: deleting
def reference_answers(store, X16: np.ndarray, Q: np.ndarray, qids, allowed: dict, depth: int, device,
                      engine: str) -> np.ndarray:
    """What the store should answer with only `allowed` rows (per question): its own TurboQuant scores with the other
    memories removed, the top `depth` (ties to the lower row), float64 re-check against A3's float16 vectors."""
    import torch

    if engine != "fastsearch":
        raise ValueError("the reference uses B1's kernels, as the store's fastsearch engine")
    codes = store._device_codes(device)
    out = np.full((len(qids), V.K), -1, np.int64)
    for j, q in enumerate(qids):
        rows = allowed[q]
        s = FS.scores(codes, torch.as_tensor(Q[q:q + 1], device=device), **store.gpu_config)[0]
        s = s[torch.as_tensor(rows, device=s.device)]
        L = min(len(rows), depth + 32)
        v, i = torch.topk(s, L)
        cand, v = rows[i.cpu().numpy()], v.cpu().numpy()
        o = np.lexsort((cand, -v))
        c = cand[o][:min(depth, len(rows))]
        ex = np.einsum("mcd,md->mc", X16[c][None].astype(np.float64), Q[q:q + 1].astype(np.float64))[0]
        top = c[np.lexsort((c, -ex))][:V.K]
        out[j, :len(top)] = top
    return out


def delete_check(store, ctx, X16: np.ndarray, Q: np.ndarray, device, engine: str, log=print) -> dict:
    rng = np.random.default_rng(DELETE_SEED)
    n = store.n
    gone = np.sort(rng.choice(n, int(round(DELETE_SHARE * n)), replace=False))
    names = np.asarray(ctx.q_repo_names, dtype=object)
    qs = np.sort(rng.choice(ctx.m, min(N_DELETE_Q, ctx.m), replace=False))
    alive = np.ones(n, bool)
    alive[gone] = False
    whole_rows = np.flatnonzero(alive)
    allowed_w = {q: whole_rows for q in qs}
    allowed_r = {q: store.repo_rows(names[q])[alive[store.repo_rows(names[q])]] for q in qs}
    qr = np.array([q for q in qs if len(allowed_r[q])])
    depth = store.recheck_depth
    ref_w = reference_answers(store, X16, Q, qs, allowed_w, depth, device, engine)
    ref_r = reference_answers(store, X16, Q, qr, allowed_r, depth, device, engine)
    t = time.perf_counter()
    removed = store.delete(gone)
    t_del = time.perf_counter() - t

    def mine():                                                         # one question at a time, as the reference
        w = np.stack([store.search(Q[q:q + 1], k=V.K, engine=engine).ids[0] for q in qs])
        r = np.stack([store.search(Q[q:q + 1], k=V.K, repo=names[q], engine=engine).ids[0] for q in qr]) if len(qr) \
            else np.zeros((0, V.K), np.int64)
        return w, r

    w1, r1 = mine()
    full = answers(store, ctx, Q, (depth,), engine=engine)[depth]
    none_back = not np.isin(full["top_whole"], gone).any() and not np.isin(full["top_repo"], gone).any()
    t = time.perf_counter()
    compacted = store.compact()
    t_comp = time.perf_counter() - t
    w2, r2 = mine()
    out = {"deleted": int(removed), "share": DELETE_SHARE, "questions_whole": len(qs), "questions_repo": len(qr),
           "none_returned": bool(none_back and not np.isin(w1, gone).any() and not np.isin(r1, gone).any()),
           "share_equal_reference_whole": float((w1 == ref_w).all(1).mean()),
           "share_equal_reference_repo": float((r1 == ref_r).all(1).mean()) if len(qr) else 1.0,
           "share_unchanged_after_compact_whole": float((w2 == w1).all(1).mean()),
           "share_unchanged_after_compact_repo": float((r2 == r1).all(1).mean()) if len(qr) else 1.0,
           "compacted": int(compacted), "memories_after": store.n, "delete_s": round(t_del, 3),
           "compact_s": round(t_comp, 2)}
    out["ok"] = bool(out["none_returned"] and out["share_equal_reference_whole"] == 1.0
                     and out["share_equal_reference_repo"] == 1.0 and out["share_unchanged_after_compact_whole"] == 1.0
                     and out["share_unchanged_after_compact_repo"] == 1.0 and store.n == n - len(gone))
    log(f"    deleted {removed:,} ({DELETE_SHARE:.0%}) in {t_del * 1e3:.0f} ms; answers = reference "
        f"{out['share_equal_reference_whole']:.4f} / {out['share_equal_reference_repo']:.4f}; none returned "
        f"{out['none_returned']}; compact {t_comp:.1f} s, answers unchanged {out['share_unchanged_after_compact_whole']:.4f}"
        f" / {out['share_unchanged_after_compact_repo']:.4f}")
    return out


# ---------------------------------------------------------------------------------- check 8: the unit tests
def crash_tests() -> dict:
    r = subprocess.run([sys.executable, "-m", "pytest", "tests/test_agentmem_store.py", "-q", "-k", "crash",
                        "--color=no", "-p", "no:cacheprovider"], cwd=ROOT, capture_output=True, text=True)
    line = ([ln for ln in r.stdout.splitlines() if " passed" in ln or " failed" in ln][-1:] or ["no summary"])[0]
    return {"ok": r.returncode == 0 and " passed" in line and "failed" not in line, "summary": line.strip(),
            "tail": r.stdout[-1500:] if r.returncode else ""}


# ---------------------------------------------------------------------------------- the stage
def run(synthetic: bool = False, log=print) -> int:
    with RunLock(f"tq_b2_{os.getuid() if hasattr(os, 'getuid') else 0}"):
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
        raise SystemExit("B2 needs a CUDA GPU with Triton (Colab T4: Runtime → Change runtime type → T4 GPU).")
    checks = []

    def add(name, ok, detail):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})
        log(f"  [{'PASS' if ok else 'FAIL'}] {name} — {detail}")

    log("0 · inputs …")
    code4 = S4.code_version()
    add("1 · A4's code (it builds the quantizers) is version " + EXPECTED_A4 if not synthetic else "1 · A4's code present",
        synthetic or code4 == EXPECTED_A4, f"A4 code here {code4}")
    rep5 = read_json(os.path.join(P["a5"], "report.json"), None)
    ok5 = bool(rep5) and rep5.get("all_pass") and rep5.get("synthetic") == synthetic and (
        synthetic or rep5.get("version") == EXPECTED_A5)
    add(f"1 · A5's report passes{'' if synthetic else ', is real and is version ' + EXPECTED_A5}", ok5,
        "missing" if not rep5 else f"version {rep5.get('version')}, all checks passed {rep5.get('all_pass')}")
    P5 = {"dir": P["a5"]}
    need = [f"tq{BUILD_BITS}b-r0", f"tq{REENCODE_BITS}b-r0"]
    a5_units = {key: S5.units_done(P5, key) for key in MODELS}
    miss = [f"{key}/{u}" for key in MODELS for u in need if u not in a5_units[key]]
    add(f"1 · A5's run-0 units for {REENCODE_BITS} and {BUILD_BITS} bits are present (both models)", not miss,
        f"missing {miss}" if miss else "all 4")
    if not all(c["pass"] for c in checks):
        log("\nSOME CHECKS FAILED — B2 needs A4's code and A5's results in this project folder.")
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
    vers = code_version()
    results = {}
    for key in (PRIMARY,) + tuple(k for k in MODELS if k != PRIMARY):
        e = inp["emb"][key]
        n, d = e["X"].shape
        fp = hashlib.sha256(json.dumps({"eval": EVAL_VERSION, "code": vers, "a3": e["fingerprint"],
                                        "mem": inp["meta"]["memory_sha"], "q": inp["meta"]["queries_sha"],
                                        "synthetic": synthetic}, sort_keys=True).encode()).hexdigest()[:16]
        done = load_steps(P, key, fp)
        todo = [s for s in STEPS[key] if s not in done]
        log(f"{key}: {len(STEPS[key]) - len(todo)} / {len(STEPS[key])} steps saved earlier"
            + (f", to do: {', '.join(todo)}" if todo else ""))
        if not todo:
            results[key] = done
            continue
        ctx = S4.context_for(inp, key)
        ctx.q_repo_names = list(inp["q_repo"])
        X = torch.as_tensor(e["X"], device=device)
        Q = e["Q"]
        V.exact_reference(ctx, X, torch.as_tensor(Q, device=device))
        repos, meta = list(inp["mem_repo"]), memory_meta(ctx)
        bud = budgets(n, d, synthetic)
        spath = os.path.join(P["stores"], key)
        state = {"store": None}

        def need_store(stage: str):
            """The store as the steps left it: "3 bits" (after build) or "1 bit" (after re-encoding)."""
            want = done["build"]["store_fp"] if stage == "3 bits" else done["reencode"]["store_fp"]
            s = state["store"]
            if s is not None and content_fp(s) == want:
                return s
            if s is not None:
                s.close()
            try:
                s = MemoryStore.open(spath, device=device, verify="quick")
                if content_fp(s) == want:
                    s.gpu_config = done.get("latency", {}).get("config", {})
                    state["store"] = s
                    log(f"  {key}: the store saved on local disk is reused ({stage})")
                    return s
                s.close()
            except Exception:                                           # noqa: BLE001 — rebuilt below
                pass
            log(f"  {key}: rebuilding the store ({stage}) — the runtime lost it or it changed")
            s, info = build_store(spath, e["X"], repos, meta, bud["build"], device, log=lambda *a: None)
            if stage == "1 bit":
                s.set_budget(bud["reencode"])
            s.gpu_config = done.get("latency", {}).get("config", {})
            state["store"] = s
            rebuilt = content_fp(s) == want
            log(f"  {key}: rebuilt store {'identical to' if rebuilt else 'DIFFERENT from'} the saved steps' store")
            if not rebuilt:
                raise RuntimeError("a rebuilt store differs from the one the saved steps measured")
            return s

        def step(name, fn):
            if name in done:
                return done[name]
            log(f"  {key} · {name} …")
            t = time.time()
            res = fn()
            res["seconds_step"] = round(time.time() - t, 1)
            save_step(P, key, name, res, fp)
            done[name] = read_json(steps_path(P, key), {})[name]
            return done[name]

        def do_build():
            s, info = build_store(spath, e["X"], repos, meta, bud["build"], device, log)
            state["store"] = s
            info["budget"], info["budget_scaled"] = bud["build"], bud["scaled"]
            info["rule_ok"] = (s.mode, s.bits, s.recheck_depth) == ("tq", BUILD_BITS, AR.RECHECK_DEPTH[BUILD_BITS])
            return info

        step("build", do_build)
        k3 = done["build"]["stats"]["recheck"]

        def do_codes():
            s = need_store("3 bits")
            r = codes_vs_one_shot(s, X, BUILD_BITS, device)
            log(f"    codes = one shot for {r['share_identical']:.6f} of coordinates (differing {r['differing']}, "
                f"≤ {r['max_boundary_distance']:.1e} from a boundary); norms within {r['norm_rel_diff']:.1e}")
            return r

        step("codes", do_codes)

        def do_answers():
            s = need_store("3 bits")
            res = answers(s, ctx, Q, (0, k3), device=device, engine=GPU_ENGINE)
            save_arrays(P, key, "answers_3", **{f"d{k}__{p}": a for k, r in res.items() for p, a in r.items()})
            cmp = compare_a5(res, S5.load_unit(P5, key, f"tq{BUILD_BITS}b-r0"), (0, k3))
            log(f"    answers = A5 for {cmp[str(k3)]['share_identical']} (re-check {k3}), "
                f"{cmp['0']['share_identical']} (plain)")
            return cmp

        step("answers", do_answers)

        def do_cpu():
            s = need_store("3 bits")
            a = load_arrays(P, key, "answers_3")
            gpu = {p: a[f"d{k3}__{p}"] for p in ("top_whole", "top_repo")}
            qs = B1.question_sets(ctx.m)["score_check"][:N_SCORE]
            return cpu_check(s, ctx, Q, gpu, k3, qs, device, log)

        step("cpu", do_cpu)
        if key == PRIMARY:
            step("latency", lambda: latency(need_store("3 bits"), ctx, Q, device, synthetic, log))

            def do_reopen():
                s = need_store("3 bits")
                qs = np.sort(np.random.default_rng(DELETE_SEED + 1).choice(ctx.m, min(N_REOPEN, ctx.m), replace=False))
                s2, r = reopen_check(spath, s, Q, qs, k3, device, GPU_ENGINE)
                state["store"] = s2
                log(f"    reopened in {r['open_quick_s']:.2f} s (quick) / {r['open_full_s']:.2f} s (full); answers "
                    f"identical {r['share_same_answers']:.4f}; flipped byte detected {r['flipped_byte_detected']}")
                return r

            step("reopen", do_reopen)

            def do_reencode():
                s = need_store("3 bits")
                t = time.perf_counter()
                s.set_budget(bud["reencode"])
                secs = time.perf_counter() - t
                k1 = s.recheck_depth
                r = {"seconds": round(secs, 2), "stats": s.stats(), "budget": bud["reencode"],
                     "rule_ok": (s.mode, s.bits) == ("tq", REENCODE_BITS), "store_fp": content_fp(s)}
                r["codes"] = codes_vs_one_shot(s, X, REENCODE_BITS, device)
                res = answers(s, ctx, Q, (0, k1), device=device, engine=GPU_ENGINE)
                r["answers"] = compare_a5(res, S5.load_unit(P5, key, f"tq{REENCODE_BITS}b-r0"), (0, k1))
                log(f"    re-encoded to {s.bits} bit(s) in {secs:.1f} s; codes = one shot for "
                    f"{r['codes']['share_identical']:.6f}; answers = A5 for "
                    f"{r['answers'][str(k1)]['share_identical']} (re-check {k1})")
                return r

            step("reencode", do_reencode)
            step("delete", lambda: delete_check(need_store("1 bit"), ctx, e["X"], Q, device, GPU_ENGINE, log))
        if state["store"] is not None:
            state["store"].close()
        results[key] = done
        X = None                                                      # free the GPU copy
        if device.type == "cuda":
            torch.cuda.empty_cache()
    # check 7: the kill loop (Qwen3's first memories; its own new stores)
    kp = os.path.join(P["dir"], "kill_loop.json")
    kfp = hashlib.sha256(json.dumps({"code": vers, "kill": KILL, "a3": inp["emb"][PRIMARY]["fingerprint"],
                                     "synthetic": synthetic}, sort_keys=True).encode()).hexdigest()[:16]
    kill = read_json(kp, None)
    if not kill or kill.get("fingerprint") != kfp:
        X16 = inp["emb"][PRIMARY]["X"]
        batch = KILL["batch"] if X16.shape[0] >= KILL["batch"] * KILL["n_batches"] else max(1, X16.shape[0] // KILL["n_batches"])
        n_kill = batch * KILL["n_batches"]
        kb = BUILD_SHARE * n_kill * X16.shape[1] * 4
        if AR.choose(n_kill, X16.shape[1], kb)["mode"] is None:
            kb = float(AR.tq_bytes(n_kill, X16.shape[1], 3))
        log(f"kill loop: {KILL['n_batches']} batches of {batch:,} memories, {KILL['n_kills'] if not synthetic else 4} "
            f"kills …")
        kill = KL.kill_loop(os.path.join(P["stores"], "kill_loop"), X16[:n_kill], list(inp["mem_repo"][:n_kill]), batch,
                            KILL["n_batches"], kb, seed=F.derive_seed(F.BASE_SEED, "a4-tq-0"),
                            n_kills=KILL["n_kills"] if not synthetic else 4, max_delay=KILL["max_delay"], log=log)
        kill["fingerprint"] = kfp
        write_json_atomic(kp, kill, indent=1, default=float)
    log("crash-injection unit tests …")
    ut = crash_tests()
    log(f"  {ut['summary']}")
    rep = report(results, kill, ut, checks, synthetic, vers, code4, rep5, device, t0)
    write_json_atomic(P["report"], rep, indent=1, default=float)
    print_report(rep)
    return 0 if rep["all_pass"] else 1


# ---------------------------------------------------------------------------------- the report
def report(results: dict, kill: dict, ut: dict, checks: list, synthetic: bool, vers: str, code4: str, rep5: dict,
           device, t0: float) -> dict:
    import torch

    def add(no, name, ok, detail):
        checks.append({"check": f"{no} · {name}", "pass": bool(ok), "detail": detail})

    for key, r in results.items():
        b = r["build"]
        add(1, f"{key}: the rule picks {BUILD_BITS} bits, re-check {b['stats']['recheck']} at the build budget"
            + (" (generated data: scaled budget)" if b.get("budget_scaled") else ""), b["rule_ok"],
            f"{b['stats']['mode']} {b['stats']['bits']} bits, re-check {b['stats']['recheck']}, "
            f"budget {b['budget']:,.0f} bytes, {b['stats']['segments']} segments")
        c = r["codes"]
        add(2, f"{key}: codes built in {N_BATCHES} batches = one quantization of all ({BUILD_BITS} bits)", c["ok"],
            f"identical {c['share_identical']:.6f}, {c['differing']} differing ≤ {c['max_boundary_distance']:.1e} from "
            f"a boundary; norms {c['norm_rel_diff']:.1e} (≤ {c['norm_rtol']:.1e})")
        a = r["answers"]
        add(3, f"{key}: the same answers as A5 at {BUILD_BITS} bits (whole memory and repository, plain and re-check)",
            a["ok"], "; ".join(f"depth {k}: {v['share_identical']}" for k, v in a.items() if k.isdigit()))
        cp = r["cpu"]
        add(4, f"{key}: CPU scores = float64 (≤ {SCORE_TOL:g}); CPU top 10 = GPU (≥ {CPU_SHARE})", cp["ok"],
            cp.get("detail") or f"error {cp['score_err']:.1e}; whole {cp['whole_share_same']:.4f} "
            f"({cp['whole_questions']} questions), repository {cp['repo_share_same']:.4f} ({cp['repo_questions']})")
        if "reencode" in r:
            re_ = r["reencode"]
            add(1, f"{key}: re-encoding budget → {REENCODE_BITS} bit, re-check {re_['stats']['recheck']}", re_["rule_ok"],
                f"{re_['stats']['mode']} {re_['stats']['bits']} bit(s), {re_['seconds']:.1f} s")
            c = re_["codes"]
            add(2, f"{key}: re-encoded codes = one quantization of all ({REENCODE_BITS} bit)", c["ok"],
                f"identical {c['share_identical']:.6f}, differing ≤ {c['max_boundary_distance']:.1e} from a boundary")
            a = re_["answers"]
            add(3, f"{key}: after re-encoding, the same answers as A5 at {REENCODE_BITS} bit", a["ok"],
                "; ".join(f"depth {k}: {v['share_identical']}" for k, v in a.items() if k.isdigit()))
            ro = r["reopen"]
            add(5, f"{key}: reopened store answers identically; full verification passes; flipped bytes detected",
                ro["ok"], f"answers identical {ro['share_same_answers']:.4f} ({ro['questions']}); detected "
                f"{ro['flipped_byte_detected']}; open {ro['open_quick_s']:.2f} s quick / {ro['open_full_s']:.2f} s full")
            dl = r["delete"]
            add(6, f"{key}: deleted memories never return; answers = reference; compaction changes no answer", dl["ok"],
                f"{dl['deleted']:,} deleted; = reference {dl['share_equal_reference_whole']:.4f} / "
                f"{dl['share_equal_reference_repo']:.4f}; after compact {dl['share_unchanged_after_compact_whole']:.4f} / "
                f"{dl['share_unchanged_after_compact_repo']:.4f}")
            lt = r["latency"]
            add(0, f"{key}: tuning and timed questions disjoint", lt["sets_disjoint"], "disjoint" if lt["sets_disjoint"]
                else "overlap")
    add(7, f"kill -9 at {kill['kills']} random moments: every reopened store is a committed prefix and passes full "
           f"verification; the finished store = one built without kills", kill["ok"],
        f"{kill['kills_ok']} / {kill['kills']} ok; {kill['kills_with_unfinished_files']} kills left unfinished files "
        f"(removed on open); {kill['completed_rounds']} completed run(s); final: same codes "
        f"{kill['final'].get('same_codes_as_unkilled')}, same answers {kill['final'].get('same_answers_as_unkilled')}")
    add(8, "a failure injected at every write, fsync and rename of add, delete, compact and re-encoding leaves the "
           "store as before or after", ut["ok"], ut["summary"])
    lt = results[PRIMARY]["latency"]
    by = {}
    for c in checks:
        try:
            no = int(c["check"].split(" · ")[0])
        except ValueError:
            continue
        by.setdefault(no, []).append(c["pass"])
    crit = {"B2-A": {"met": all(all(by.get(i, [False])) for i in (2, 3, 4)), "checks": [2, 3, 4]},
            "B2-R": {"met": all(all(by.get(i, [False])) for i in (5, 6, 7, 8)), "checks": [5, 6, 7, 8]},
            "B2-S": {"met": lt["cpu_repo"].get("median_ms", 1e9) <= LATENCY_MS,
                     "cpu_repo_median_ms": lt["cpu_repo"].get("median_ms"),
                     "gpu_whole_median_ms": lt["gpu_whole"].get("median_ms"),
                     "gpu_repo_median_ms": lt["gpu_repo"].get("median_ms"),
                     "gpu_met": lt["gpu_whole"].get("median_ms", 1e9) <= LATENCY_MS
                     and lt["gpu_repo"].get("median_ms", 1e9) <= LATENCY_MS,
                     "cpu_whole_median_ms": lt["cpu_whole"].get("median_ms")}}
    crit["B2-S"]["met"] = bool(crit["B2-S"]["met"] and crit["B2-S"]["gpu_met"])
    out = {"models": results, "kill_loop": {k: v for k, v in kill.items() if k != "records"},
           "kill_records": kill["records"], "unit_tests": ut, "checks": checks, "criteria": crit,
           "synthetic": synthetic, "version": vers, "a4_code": code4, "a5_version": rep5.get("version"),
           "device": torch.cuda.get_device_name(0) if getattr(device, "type", "") == "cuda" else "cpu",
           "seconds": round(time.time() - t0, 1)}
    out["all_pass"] = all(c["pass"] for c in checks)
    return out


def print_report(rep: dict) -> None:
    print("\n================ B2 · the memory store (protocol P2 §2) ================")
    print(f"device {rep['device']}" + ("   (GENERATED DATA — a pipeline check, not a result)" if rep["synthetic"] else ""))
    for key, r in rep["models"].items():
        b = r["build"]
        print(f"  {key}: {b['stats']['memories']:,} memories in {b['stats']['segments']} segments · "
              f"{b['stats']['mode']} {b['stats']['bits']} bits, re-check {b['stats']['recheck']} · "
              f"{b['memories_per_s']:,.0f} memories/s added · {b['disk_bytes'] / 1e9:.2f} GB on disk")
        for depth, v in r["answers"].items():
            if depth.isdigit():
                print(f"      depth {depth}: Hit@5 within the repository {v['hit5_repo']:.4f}, Recall@5 {v['recall5']:.4f}"
                      f" · identical to A5 {v['share_identical']}")
        if "latency" in r:
            lt = r["latency"]
            for name in ("gpu_whole", "gpu_repo", "cpu_repo", "cpu_whole"):
                v = lt[name]
                print(f"      {name}: median {v.get('median_ms', float('nan')):.2f} ms (p95 {v.get('p95_ms', float('nan')):.2f}, "
                      f"{v.get('n', 0)} questions)")
            print(f"      CPU: {lt['cpu']['model']} · {lt['cpu']['cores']} cores · GPU block {lt['config']}")
            ro, re_, dl = r["reopen"], r["reencode"], r["delete"]
            print(f"      reopen {ro['open_quick_s']:.2f} s quick / {ro['open_full_s']:.2f} s full · re-encode to "
                  f"{re_['stats']['bits']} bit {re_['seconds']:.1f} s · delete {dl['delete_s'] * 1e3:.0f} ms, "
                  f"compact {dl['compact_s']:.1f} s")
    k = rep["kill_loop"]
    print(f"  kill loop: {k['kills_ok']} / {k['kills']} kills ok, {k['kills_with_unfinished_files']} interrupted a write, "
          f"{k['completed_rounds']} complete run(s), {k['seconds']:.0f} s")
    c = rep["criteria"]
    s = c["B2-S"]
    print(f"\nB2-A (answers: checks 2–4): {'MET' if c['B2-A']['met'] else 'NOT MET'}")
    print(f"B2-R (reliability: checks 5–8): {'MET' if c['B2-R']['met'] else 'NOT MET'}")
    print(f"B2-S (speed): {'MET' if s['met'] else 'NOT MET'} — CPU within the repository {s['cpu_repo_median_ms']:.2f} ms "
          f"(decides, ≤ {LATENCY_MS:g}); GPU whole {s['gpu_whole_median_ms']:.2f} ms, GPU repository "
          f"{s['gpu_repo_median_ms']:.2f} ms; CPU whole memory {s['cpu_whole_median_ms']:.1f} ms (reported)")
    print("\nChecks:")
    for ch in rep["checks"]:
        print(f"  [{'PASS' if ch['pass'] else 'FAIL'}] {ch['check']} — {ch['detail']}")
    print("\nALL CHECKS PASS" if rep["all_pass"] else "\nSOME CHECKS FAILED")


def status(synthetic: bool = False) -> dict:
    P = paths(synthetic)
    out = {"models": {}, "kill_loop": os.path.exists(os.path.join(P["dir"], "kill_loop.json")), "report": "to do"}
    for key in MODELS:
        s = read_json(steps_path(P, key), {}) or {}
        out["models"][key] = [k for k in STEPS[key] if k in s]
    rep = read_json(P["report"], None)
    if rep:
        out["report"] = "ALL CHECKS PASS" if rep.get("all_pass") else "SOME CHECKS FAILED"
    return out


def print_status(s: dict) -> None:
    for k, done in s["models"].items():
        print(f"B2 · {k}: {len(done)} / {len(STEPS[k])} steps saved ({', '.join(done) or 'none'})")
    print(f"  kill loop: {'saved' if s['kill_loop'] else 'to do'} · report: {s['report']}")


def progress_count(synthetic: bool = False) -> int:
    s = status(synthetic)
    return sum(len(v) for v in s["models"].values()) + int(s["kill_loop"]) + int(s["report"] != "to do")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    syn = "--synthetic" in argv
    if "--status" in argv:
        print_status(status(syn))
        return 0
    return run(syn)


if __name__ == "__main__":
    sys.exit(main())
