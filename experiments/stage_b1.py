"""AgentMem Phase 2 · B1 — a fast search over TurboQuant codes, judged by G2 (protocol docs/AGENTMEM_P2_PROTOCOL.md §1).

    python -m experiments.stage_b1               # real run (needs a CUDA GPU and Triton; reads A3–A5, never changes them)
    python -m experiments.stage_b1 --synthetic   # offline pipeline check on A5's synthetic outputs (NOT a result)
    python -m experiments.stage_b1 --status

Steps (each saved when done under results/b1/):
  0. inputs — A4's code version, A5's report and run-0 units; A3's inputs read-only, every shard hash verified;
  1. per model and width (a "unit"): build A4's run-0 quantizer and codes, convert them to bit-planes (round trip
     checked), check the kernel's scores against float64 on 200 questions, choose block sizes on 100 questions, then
     answer all 1,500 questions (plain and with re-check) while timing the other 1,400; plain, cold and batch-64 timings;
  2. report — the checks (A5's answers reproduced), latencies, criteria B1-S and G2 both ways.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

import numpy as np

from turboquant import fastsearch as FS

from . import agentmem_eval as V
from . import agentmem_formats as F
from . import agentmem_rule as R
from . import stage_a4 as S4
from . import stage_a5 as S5
from .checkpoint import RunLock, append_jsonl, read_json, read_jsonl, repair_jsonl, write_json_atomic

ROOT = S4.ROOT
RESULTS = os.path.join(ROOT, "results")
MODELS, PRIMARY = S4.MODELS, S4.PRIMARY
EXPECTED_A4 = "bc0476cb59f5eac9"
EXPECTED_A5 = "8d199faf0bb79515"
BITS = (1, 2, 3, 4)
SPLIT_SEED = 20261221
N_TUNE, N_SCORE_CHECK, N_WARMUP, N_COLD, N_PLAIN = 100, 200, 20, 200, 200
BATCH = 64
TIE_MARGIN = 32
SCORE_TOL = 2e-5
REPRO_SHARE, REPRO_MEAN = 0.995, 1e-3
LATENCY_MS = 10.0
GRID = [{"block_n": bn, "num_warps": nw} for bn in (64, 128, 256) for nw in (2, 4, 8)]
EVAL_VERSION = "b1-eval-1"


def paths(synthetic: bool) -> dict:
    sfx = "_synthetic" if synthetic else ""
    d = os.path.join(RESULTS, "b1" + sfx)
    return {"dir": d, "a5": os.path.join(RESULTS, "a5" + sfx), "checks": os.path.join(d, "checks.json"),
            "report": os.path.join(d, "report.json"),
            "copies": os.environ.get("TQ_B1_COPY_DIR", os.path.join("/tmp", "tq_b1_copies" + sfx))}


def code_version() -> str:
    h = hashlib.sha256()
    for rel in ("turboquant/fastsearch.py", "experiments/stage_b1.py", "experiments/agentmem_formats.py",
                "experiments/agentmem_eval.py", "turboquant/index.py", "turboquant/quant_mse.py"):
        with open(os.path.join(ROOT, rel), "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------------- the float16 copy on disk
class DiskCopy:
    """The float16 copy of every memory as a raw file, read row by row with os.pread (not memory-mapped, so its
    cached pages can be dropped for the cold timing)."""

    def __init__(self, path: str, n: int, d: int):
        self.path, self.n, self.d = path, n, d
        self.row = 2 * d
        self.fd = os.open(path, os.O_RDONLY)

    @staticmethod
    def write(path: str, X: np.ndarray) -> None:
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            for s in range(0, X.shape[0], 65536):
                f.write(np.ascontiguousarray(X[s:s + 65536], dtype=np.float16).tobytes())
        os.replace(tmp, path)

    def __getitem__(self, ids) -> np.ndarray:
        ids = np.asarray(ids, dtype=np.int64).reshape(-1)
        out = np.empty((len(ids), self.d), np.float16)
        order = np.argsort(ids, kind="stable")                       # file order: fewer seeks
        for j in order:
            out[j] = np.frombuffer(os.pread(self.fd, self.row, int(ids[j]) * self.row), np.float16)
        return out

    def warm(self) -> None:
        with open(self.path, "rb") as f:
            while f.read(1 << 24):
                pass

    def drop_cache(self) -> None:
        os.posix_fadvise(self.fd, 0, 0, os.POSIX_FADV_DONTNEED)

    def close(self) -> None:
        os.close(self.fd)


def copy_matches(copy: DiskCopy, X: np.ndarray, rng) -> bool:
    ids = np.sort(rng.choice(X.shape[0], size=min(256, X.shape[0]), replace=False))
    return bool(np.array_equal(copy[ids], np.asarray(X[ids], np.float16)))


# ---------------------------------------------------------------------------------- one search
def candidates(vals, ids, k: int) -> np.ndarray:
    """Top-k ids by score, ties to the lower row (A5's order), from a top-(k + margin) list. (m, k) int64."""
    v, i = vals.cpu().numpy(), ids.cpu().numpy().astype(np.int64)
    o = np.lexsort((i, -v), axis=1)
    return np.take_along_axis(i, o, axis=1)[:, :k]


def answer(codes, Qg, q64, copy, k: int, cfg: dict, sync) -> tuple:
    """One search, batch m: rotation, kernel, top-k, re-check against the disk copy. Returns (plain top 10, re-checked
    top 10) as (m, 10) int64 arrays — the timed path."""
    import torch

    qrot = FS.rotate(codes, Qg)
    s = FS.scores(codes, qrot=qrot, backend=cfg["backend"], block_n=cfg.get("block_n"), num_warps=cfg.get("num_warps"))
    L = min(codes.n, max(k, V.K) + TIE_MARGIN)
    vals, ids = torch.topk(s, L, dim=1)
    cand = candidates(vals, ids, max(k, V.K))
    plain = cand[:, :V.K]
    rc = FS.recheck(copy, q64, cand[:, :k], keep=V.K)
    if rc.shape[1] < V.K:
        rc = np.concatenate([rc, np.full((rc.shape[0], V.K - rc.shape[1]), -1, np.int64)], axis=1)
    return plain, rc


def answer_plain(codes, Qg, cfg: dict):
    import torch

    s = FS.scores(codes, Qg, backend=cfg["backend"], block_n=cfg.get("block_n"), num_warps=cfg.get("num_warps"))
    return torch.topk(s, min(5, codes.n), dim=1).indices.cpu().numpy()


def timed(fn, sync) -> float:
    sync()
    t = time.perf_counter()
    fn()
    sync()
    return (time.perf_counter() - t) * 1e3


# ---------------------------------------------------------------------------------- one unit
def question_sets(m: int) -> dict:
    perm = np.random.default_rng(SPLIT_SEED).permutation(m)
    nt = min(N_TUNE, max(1, m // 5))
    tune, timing = np.sort(perm[:nt]), perm[nt:]
    return {"tune": tune, "timing": timing, "score_check": np.sort(timing[:N_SCORE_CHECK]),
            "warmup": timing[:N_WARMUP], "timed": timing[N_WARMUP:] if len(timing) > N_WARMUP else timing}


def reference_scores(codes: FS.PlaneCodes, Qg, qids: np.ndarray):
    """float64 ‖x‖·⟨Πq, c[idx]⟩ for the questions, from the same codes (decoded a chunk at a time)."""
    import torch

    qr64 = Qg[torch.as_tensor(qids, device=Qg.device)].double() @ codes.Pi.double().T
    out = torch.empty(len(qids), codes.n, dtype=torch.float64, device=Qg.device)
    c64 = codes.centroids.double()
    for s in range(0, codes.n, 16384):
        e = min(codes.n, s + 16384)
        Y = c64[FS.from_planes(codes.planes, s, e).long()]
        out[:, s:e] = (qr64 @ Y.T) * codes.norms[s:e].double()
    return out


def run_unit(ctx, key: str, b: int, X, Qg, copy: DiskCopy, device, synthetic: bool, log=print) -> dict:
    import torch

    from turboquant.storage import unpack_mse_code

    cuda = device.type == "cuda"
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    backend = "triton" if cuda and FS.triton_available() else "torch"       # CPU (synthetic): the PyTorch path
    k = R.RECHECK_DEPTH[b]
    d = X.shape[1]
    t0 = time.time()
    idx = F.tq_index(d, b, 0, device)                                   # A4's run-0 quantizer (build_tq: X.float())
    idx.add(X.float())
    codes = FS.from_index(idx)
    # check 3: bit-planes → the library's indices exactly
    rt_ok, start = True, 0
    for c in idx._chunks:
        code = unpack_mse_code(c)
        nn = code.idx.shape[0]
        rt_ok &= bool(torch.equal(FS.from_planes(codes.planes, start, start + nn), code.idx.to(codes.planes.device)))
        start += nn
    rt_ok &= start == codes.n
    bpm = codes.nbytes_per_memory()
    del idx
    sets = question_sets(ctx.m)
    # check 4: scores vs float64, both kernels (one question at a time, and batches)
    qs = sets["score_check"]
    ref = reference_scores(codes, Qg, qs)
    err1 = 0.0
    for j, q in enumerate(qs):
        s1 = FS.scores(codes, Qg[q:q + 1], backend=backend)
        err1 = max(err1, float((s1[0].double() - ref[j]).abs().max()))
    errb = 0.0
    for s in range(0, len(qs), BATCH):
        sb = FS.scores(codes, Qg[torch.as_tensor(qs[s:s + BATCH], device=device)], backend=backend)
        errb = max(errb, float((sb.double() - ref[s:s + BATCH]).abs().max()))
    del ref
    # choose block sizes on the tuning questions (fastest median, warm copy)
    copy.warm()
    q64 = ctx.Qexact.astype(np.float64)
    tune = []
    grid = GRID if backend == "triton" else [{}]
    for g in grid:
        cfg = dict(g, backend=backend)
        answer(codes, Qg[sets["tune"][:1]], q64[sets["tune"][:1]], copy, k, cfg, sync)          # compile, warm up
        ts = [timed(lambda q=q: answer(codes, Qg[q:q + 1], q64[q:q + 1], copy, k, cfg, sync), sync)
              for q in sets["tune"]]
        tune.append({**g, "median_ms": float(np.median(ts))})
    best = min(tune, key=lambda r: r["median_ms"])
    cfg = {kk: best[kk] for kk in ("block_n", "num_warps") if kk in best} | {"backend": backend}
    # answers for every question; warm latency on the timed questions
    plain = np.full((ctx.m, V.K), -1, np.int64)
    rc = np.full((ctx.m, V.K), -1, np.int64)
    lat = np.full(ctx.m, np.nan)
    for q in sets["warmup"]:
        answer(codes, Qg[q:q + 1], q64[q:q + 1], copy, k, cfg, sync)
    for q in range(ctx.m):
        box = {}

        def go(q=q):
            box["r"] = answer(codes, Qg[q:q + 1], q64[q:q + 1], copy, k, cfg, sync)

        lat[q] = timed(go, sync)
        plain[q], rc[q] = box["r"][0][0], box["r"][1][0]
    timed_mask = np.zeros(ctx.m, bool)
    timed_mask[sets["timed"]] = True
    # plain (no re-check), cold, batch 64
    sub = sets["timed"][:N_PLAIN]
    lat_plain = np.array([timed(lambda q=q: answer_plain(codes, Qg[q:q + 1], cfg), sync) for q in sub])
    lat_cold = []
    for q in sets["timed"][:N_COLD]:
        copy.drop_cache()
        lat_cold.append(timed(lambda q=q: answer(codes, Qg[q:q + 1], q64[q:q + 1], copy, k, cfg, sync), sync))
    copy.warm()
    tq = sets["timed"]
    lat_b = []
    for s in range(0, len(tq) - BATCH + 1, BATCH):
        ids = np.sort(tq[s:s + BATCH])
        Qb = Qg[torch.as_tensor(ids, device=device)]
        lat_b.append(timed(lambda: answer(codes, Qb, q64[ids], copy, k, cfg, sync), sync) / BATCH)
    # metrics of the answers (as A5, whole memory, budget 1)
    covered = ctx.minrank[0] < len(ctx.sizes)
    allq = np.arange(ctx.m)
    res = {"plain_whole": V.metrics(ctx, allq, plain, covered), "plain_recall5": V.recall5(ctx, allq, plain),
           "rc_whole": V.metrics(ctx, allq, rc, covered), "rc_recall5": V.recall5(ctx, allq, rc),
           "lat_warm": lat, "timed_mask": timed_mask, "lat_plain": lat_plain, "lat_cold": np.array(lat_cold),
           "lat_batch": np.array(lat_b), "plain_top": plain, "rc_top": rc}
    info = {"bits": b, "depth": k, "backend": backend, "config": cfg, "tuning": tune, "roundtrip": rt_ok,
            "bytes_per_memory": int(bpm), "bytes_formula": b * d // 8 + 4, "score_err_single": err1,
            "score_err_batch": errb, "seconds": round(time.time() - t0, 1), "batch_kernel_error": FS.GEMM_ERROR,
            "sets_disjoint": bool(not set(sets["tune"]) & set(sets["timed"]))}
    del codes
    if cuda:
        torch.cuda.empty_cache()
    return res, info


# ---------------------------------------------------------------------------------- bookkeeping
def unit_key(b: int) -> str:
    return f"tq{b}b"


def unit_fingerprint(inp: dict, key: str, b: int) -> str:
    blob = json.dumps({"eval": EVAL_VERSION, "b": b, "k": R.RECHECK_DEPTH[b], "a3": inp["emb"][key]["fingerprint"],
                       "mem": inp["meta"]["memory_sha"], "q": inp["meta"]["queries_sha"]}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def done_units(P: dict, key: str) -> dict:
    p = os.path.join(P["dir"], key, "manifest.jsonl")
    repair_jsonl(p)
    rows, _ = read_jsonl(p)
    return {r["unit"]: r for r in rows if os.path.exists(os.path.join(P["dir"], key, "units", f"{r['unit']}.npz"))}


def save_unit(P: dict, key: str, b: int, res: dict, line: dict) -> None:
    d = os.path.join(P["dir"], key, "units")
    os.makedirs(d, exist_ok=True)
    tmp = os.path.join(d, f"{unit_key(b)}.tmp.npz")
    np.savez_compressed(tmp, **res)
    os.replace(tmp, os.path.join(d, f"{unit_key(b)}.npz"))
    append_jsonl(os.path.join(P["dir"], key, "manifest.jsonl"), line)


def load_unit(P: dict, key: str, b: int) -> dict:
    z = np.load(os.path.join(P["dir"], key, "units", f"{unit_key(b)}.npz"))
    return {n: z[n] for n in z.files}


def reproduction(res: dict, a5: dict, b: int, k: int) -> dict:
    """Plain (A5 depth 0) and re-check (A5 depth k) answers vs A5's run-0 unit: share of questions identical."""
    out = {}
    for name, pre, depth in (("plain", "plain", 0), ("recheck", "rc", k)):
        ref, whole, rec = a5[depth], res[f"{pre}_whole"], res[f"{pre}_recall5"]
        same = (np.abs(whole - ref["whole"]) <= 1e-6).all(1) & (np.abs(rec - ref["recall5"]) <= 1e-6)
        out[name] = {"share_identical": float(same.mean()),
                     "hit5_diff": float(whole[:, V.M_IDX["hit5"]].mean() - ref["whole"][:, V.M_IDX["hit5"]].mean()),
                     "recall5_diff": float(rec.mean() - ref["recall5"].mean()), "recall5": float(rec.mean())}
    out["ok"] = all(v["share_identical"] >= REPRO_SHARE and abs(v["hit5_diff"]) <= REPRO_MEAN
                    and abs(v["recall5_diff"]) <= REPRO_MEAN for v in (out["plain"], out["recheck"]))
    return out


def stats(a) -> dict:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return {"median_ms": float(np.median(a)), "p95_ms": float(np.quantile(a, 0.95)), "n": int(len(a))} if len(a) else {}


# ---------------------------------------------------------------------------------- the stage
def run(synthetic: bool = False, log=print) -> int:
    with RunLock(f"tq_b1_{os.getuid() if hasattr(os, 'getuid') else 0}"):
        return _run(synthetic, log)


def _run(synthetic: bool, log) -> int:
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.time()
    P = paths(synthetic)
    os.makedirs(P["dir"], exist_ok=True)
    os.makedirs(P["copies"], exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not synthetic and (device.type != "cuda" or not FS.triton_available()):
        raise SystemExit("B1 needs a CUDA GPU with Triton (Colab T4: Runtime → Change runtime type → T4 GPU).")
    checks = []

    def add(name, ok, detail):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})
        log(f"  [{'PASS' if ok else 'FAIL'}] {name} — {detail}")

    log("0 · inputs …")
    code4 = S4.code_version()
    add("A4's code (it builds the quantizers) is version " + EXPECTED_A4 if not synthetic else "A4's code present",
        synthetic or code4 == EXPECTED_A4, f"A4 code here {code4}")
    rep5 = read_json(os.path.join(P["a5"], "report.json"), None)
    ok5 = bool(rep5) and rep5.get("all_pass") and rep5.get("synthetic") == synthetic and (
        synthetic or rep5.get("version") == EXPECTED_A5)
    add(f"A5's report passes{'' if synthetic else ', is real and is version ' + EXPECTED_A5}", ok5,
        "missing" if not rep5 else f"version {rep5.get('version')}, all checks passed {rep5.get('all_pass')}")
    P5 = {"dir": P["a5"]}
    a5_units = {key: S5.units_done(P5, key) for key in MODELS}
    need = [f"tq{b}b-r0" for b in BITS]
    miss = [f"{key}/{u}" for key in MODELS for u in need if u not in a5_units[key]]
    add("A5's run-0 units are present (1–4 bits, both models)", not miss, f"missing {miss}" if miss else "all 8")
    if not all(c["pass"] for c in checks):
        log("\nSOME CHECKS FAILED — B1 needs A4's code and A5's results in this project folder.")
        return 1
    saved = S4.RESULTS, S4.FIGS
    try:
        S4.RESULTS, S4.FIGS = RESULTS, os.path.join(RESULTS, "figures")
        inp = S4.load_inputs(synthetic, log)
    finally:
        S4.RESULTS, S4.FIGS = saved
    checks.extend(inp["checks"])
    for c in inp["checks"]:
        log(f"  [{'PASS' if c['pass'] else 'FAIL'}] {c['check']} — {c['detail']}")
    if not all(c["pass"] for c in checks):
        log("\nSOME CHECKS FAILED (inputs).")
        return 1
    vers = code_version()
    infos = {}
    for key in MODELS:
        e = inp["emb"][key]
        ctx = S4.context_for(inp, key)
        X = torch.as_tensor(e["X"], device=device)
        Qg = torch.as_tensor(e["Q"], device=device)
        V.exact_reference(ctx, X, Qg)
        cp = os.path.join(P["copies"], f"{key}.f16")
        if not (os.path.exists(cp) and os.path.getsize(cp) == e["X"].size * 2):
            log(f"{key}: writing the float16 copy to local disk ({e['X'].size * 2 / 1e9:.2f} GB) …")
            DiskCopy.write(cp, e["X"])
        copy = DiskCopy(cp, *e["X"].shape)
        if not copy_matches(copy, e["X"], np.random.default_rng(3)):
            add(f"{key}: the disk copy equals A3's float16 embeddings", False, "rows differ")
            return 1
        done = done_units(P, key)
        for b in BITS:
            fp = unit_fingerprint(inp, key, b)
            if unit_key(b) in done and done[unit_key(b)]["fingerprint"] == fp:
                log(f"  {key} · {b} bit(s): saved earlier (kept)")
                infos[(key, b)] = done[unit_key(b)]["info"]
                continue
            res, info = run_unit(ctx, key, b, X, Qg, copy, device, synthetic, log)
            save_unit(P, key, b, res, {"unit": unit_key(b), "fingerprint": fp, "info": info, "code": vers,
                                       "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                                       "when": time.strftime("%Y-%m-%d %H:%M:%S")})
            infos[(key, b)] = info
            lw = stats(res["lat_warm"][res["timed_mask"]])
            log(f"  {key} · {b} bit(s), re-check {info['depth']}: warm median {lw['median_ms']:.2f} ms "
                f"(p95 {lw['p95_ms']:.2f}) · plain {np.median(res['lat_plain']):.2f} ms · cold "
                f"{np.median(res['lat_cold']):.2f} ms · batch-64 {np.median(res['lat_batch']) if len(res['lat_batch']) else float('nan'):.2f} ms/question · "
                f"block {info['config']} · score error {max(info['score_err_single'], info['score_err_batch']):.1e} · "
                f"{info['seconds']:.0f} s")
        copy.close()
        del X, Qg
        if device.type == "cuda":
            torch.cuda.empty_cache()
    # report
    out = {"units": {}, "checks": checks, "synthetic": synthetic, "version": vers, "a4_code": code4,
           "a5_version": rep5.get("version"), "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"}
    for key in MODELS:
        d = inp["emb"][key]["X"].shape[1]
        for b in BITS:
            info, res = infos[(key, b)], load_unit(P, key, b)
            a5 = S5.load_unit(P5, key, f"tq{b}b-r0")
            rp = reproduction(res, a5, b, info["depth"])
            row = {"info": info, "reproduction": rp, "warm": stats(res["lat_warm"][res["timed_mask"]]),
                   "plain": stats(res["lat_plain"]), "cold": stats(res["lat_cold"]), "batch64": stats(res["lat_batch"]),
                   "ram_ratio_vs_fp32": 4 * d / info["bytes_per_memory"]}          # G2: codes + norms vs fp32
            out["units"][f"{key}/{b}"] = row
            checks.append({"check": f"{key} · {b} bit(s): bit-planes = the library's codes; bytes = formula",
                           "pass": info["roundtrip"] and info["bytes_per_memory"] == info["bytes_formula"],
                           "detail": f"round trip {info['roundtrip']}, {info['bytes_per_memory']} bytes per memory "
                                     f"(formula {info['bytes_formula']})"})
            err = max(info["score_err_single"], info["score_err_batch"])
            checks.append({"check": f"{key} · {b} bit(s): kernel scores = float64 (≤ {SCORE_TOL:g})", "pass": err <= SCORE_TOL,
                           "detail": f"largest difference {err:.1e} (one question {info['score_err_single']:.1e}, "
                                     f"batch {info['score_err_batch']:.1e})"})
            checks.append({"check": f"{key} · {b} bit(s): the same answers as A5 (plain and re-check {info['depth']})",
                           "pass": rp["ok"], "detail": f"identical {rp['plain']['share_identical']:.4f} / "
                           f"{rp['recheck']['share_identical']:.4f}; mean differences ≤ "
                           f"{max(abs(rp[x][y]) for x in ('plain', 'recheck') for y in ('hit5_diff', 'recall5_diff')):.1e}"})
            checks.append({"check": f"{key} · {b} bit(s): tuning and timed questions disjoint", "pass": info["sets_disjoint"],
                           "detail": "disjoint" if info["sets_disjoint"] else "overlap"})
    e1 = {b: out["units"][f"{PRIMARY}/{b}"] for b in BITS}
    rep4 = read_json(os.path.join(RESULTS, "a4" + ("_synthetic" if synthetic else ""), "report.json"), {}) or {}
    g2_recall = next((c.get("numbers", {}).get("recall5") for c in rep4.get("criteria", []) if c.get("id") == "G2"), None)
    out["criteria"] = {
        "B1-S": {"met": all(e1[b]["warm"].get("median_ms", 1e9) <= LATENCY_MS for b in BITS),
                 "median_ms": {b: e1[b]["warm"].get("median_ms") for b in BITS}},
        "G2 as written": {"met": False, "recall5_A4": g2_recall, "ratio": e1[3]["ram_ratio_vs_fp32"],
                          "median_ms_plain": e1[3]["plain"].get("median_ms"),
                          "note": "Recall@5 of the plain 3-bit index is A4's 0.858 < 0.95, so not met whatever B1 measures"},
        "G2 with re-check": {"recall5": e1[3]["reproduction"]["recheck"]["recall5"], "ratio": e1[3]["ram_ratio_vs_fp32"],
                             "median_ms": e1[3]["warm"].get("median_ms"),
                             "met": e1[3]["reproduction"]["recheck"]["recall5"] >= 0.95 and e1[3]["ram_ratio_vs_fp32"] >= 8
                             and e1[3]["warm"].get("median_ms", 1e9) <= LATENCY_MS},
    }
    out["all_pass"] = all(c["pass"] for c in checks)
    out["seconds"] = round(time.time() - t0, 1)
    write_json_atomic(P["report"], out, indent=1, default=str)
    print_report(out)
    return 0 if out["all_pass"] else 1


def print_report(rep: dict) -> None:
    print("\n================ B1 · fast search over TurboQuant codes (protocol P2 §1) ================")
    print(f"device {rep['device']}")
    for name, u in rep["units"].items():
        i = u["info"]
        w, p, c, bt = u["warm"], u["plain"], u["cold"], u["batch64"]
        print(f"  {name} bit(s) · re-check {i['depth']}: warm {w.get('median_ms', float('nan')):.2f} ms "
              f"(p95 {w.get('p95_ms', float('nan')):.2f}) · plain {p.get('median_ms', float('nan')):.2f} · cold "
              f"{c.get('median_ms', float('nan')):.2f} · batch-64 {bt.get('median_ms', float('nan')):.3f} ms/question · "
              f"Recall@5 {u['reproduction']['recheck']['recall5']:.4f} (plain {u['reproduction']['plain']['recall5']:.4f}) · "
              f"{u['ram_ratio_vs_fp32']:.1f}× smaller than fp32 · {i['config']}")
    cr = rep["criteria"]
    print(f"\nB1-S (Qwen3, every width ≤ {LATENCY_MS:g} ms with re-check, warm): {'MET' if cr['B1-S']['met'] else 'NOT MET'} — "
          + ", ".join(f"{b} b {v:.2f} ms" for b, v in cr["B1-S"]["median_ms"].items() if v is not None))
    g = cr["G2 with re-check"]
    print(f"G2 with re-check (3 bits, re-check 20): {'MET' if g['met'] else 'NOT MET'} — Recall@5 {g['recall5']:.4f}, "
          f"{g['ratio']:.1f}× smaller, median {g['median_ms']:.2f} ms")
    g = cr["G2 as written"]
    print(f"G2 as written (3 bits, plain index): NOT MET — Recall@5 {g['recall5_A4'] or float('nan'):.3f} (A4); {g['ratio']:.1f}× smaller; "
          f"median {g['median_ms_plain']:.2f} ms")
    print("\nChecks:")
    for ch in rep["checks"]:
        print(f"  [{'PASS' if ch['pass'] else 'FAIL'}] {ch['check']} — {ch['detail']}")
    print("\nALL CHECKS PASS" if rep["all_pass"] else "\nSOME CHECKS FAILED")


def status(synthetic: bool = False) -> dict:
    P = paths(synthetic)
    out = {"models": {}, "report": "to do"}
    for key in MODELS:
        p = os.path.join(P["dir"], key, "manifest.jsonl")
        rows, _ = read_jsonl(p) if os.path.exists(p) else ([], 0)
        out["models"][key] = len({r["unit"] for r in rows})
    rep = read_json(P["report"], None)
    if rep:
        out["report"] = "ALL CHECKS PASS" if rep.get("all_pass") else "SOME CHECKS FAILED"
    return out


def print_status(s: dict) -> None:
    for k, n in s["models"].items():
        print(f"B1 · {k}: {n} / {len(BITS)} widths saved")
    print(f"  report: {s['report']}")


def progress_count(synthetic: bool = False) -> int:
    s = status(synthetic)
    return sum(s["models"].values()) + int(s["report"] != "to do")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    syn = "--synthetic" in argv
    if "--status" in argv:
        print_status(status(syn))
        return 0
    return run(syn)


if __name__ == "__main__":
    sys.exit(main())
