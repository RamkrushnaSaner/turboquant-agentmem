"""AgentMem Phase 1 · A4 — the equal-budget experiment (protocol §7–§10, §13, §14).

    python -m experiments.stage_a4               # real run (needs a GPU; reads A3's results, never changes them)
    python -m experiments.stage_a4 --synthetic   # offline pipeline check on A3's synthetic outputs (NOT a result)
    python -m experiments.stage_a4 --status      # what is done (reads saved files only)

Steps (each saved when done under results/a4/, so a disconnect repeats at most one unit):
  0. inputs — A3's report must pass; corpus, labels and embeddings loaded read-only, every shard's hash verified;
  1. checks before the run (§14) — a failure stops A4 before any compressed score is computed;
  2. units, per model (Qwen3 first): one format × bits × run each — build, search within the repository and over the
     whole memory for 5 orders × 6 budgets, metrics per question; the 8-bit sanity check right after its 3 runs;
  3. speed (systems): search latency on the GPU and the CPU;
  4. report — the pre-registered decisions (P1-G, P1-R, P1-U, G2, G3, H3), the §13 prediction, the extras X1 and X2,
     figures.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import sys
import time

import numpy as np

from . import agentmem_data as D
from . import agentmem_embed as E
from . import agentmem_eval as V
from . import agentmem_formats as F
from .checkpoint import RunLock, append_jsonl, read_json, read_jsonl, repair_jsonl, write_json_atomic

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
FIGS = os.path.join(RESULTS, "figures")
MODELS = ("qwen3-0.6b", "gte-modernbert")
PRIMARY = "qwen3-0.6b"
INT8_RECALL_MIN = 0.98
SCORER_TOL = 1e-4


def paths(synthetic: bool) -> dict:
    a3 = os.path.join(RESULTS, "a3_synthetic" if synthetic else "a3")
    d = os.path.join(RESULTS, "a4_synthetic" if synthetic else "a4")
    return {"a3": a3, "dir": d, "checks": os.path.join(d, "checks.json"), "systems": os.path.join(d, "systems.json"),
            "report": os.path.join(d, "report.json"), "fig": "a4" + ("_synthetic" if synthetic else "")}


def code_version() -> str:
    h = hashlib.sha256()
    for rel in ("experiments/agentmem_formats.py", "experiments/agentmem_eval.py", "experiments/stage_a4.py",
                "experiments/baselines.py", "turboquant/index.py", "turboquant/quant_mse.py"):
        with open(os.path.join(ROOT, rel), "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------------- 0 · inputs (read-only)
def read_store(d: str, plan: np.ndarray, verify: bool = True) -> np.ndarray:
    """An A3 shard store → (n, dim) float16 in row order, without writing anything (A3's ShardStore may move a
    store aside on a fingerprint mismatch — never used here)."""
    st = read_json(os.path.join(d, "state.json"), None)
    if st is None:
        raise FileNotFoundError(f"{d}: no A3 store")
    rows, _ = read_jsonl(os.path.join(d, "manifest.jsonl"), keep=lambda r: r.get("fingerprint") == st["fingerprint"])
    last = {r["shard"]: r for r in rows}
    S = st["shard"]
    n_sh = -(-st["n"] // S)
    missing = [k for k in range(n_sh) if k not in last]
    if missing:
        raise FileNotFoundError(f"{d}: {len(missing)} shards missing")
    out = np.empty((st["n"], st["dim"]), dtype=np.float16)
    for k in range(n_sh):
        a = np.load(os.path.join(d, "shards", f"s{k:05d}.npy"))
        if verify and hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16] != last[k]["sha"]:
            raise ValueError(f"{d}: shard {k} differs from its manifest line")
        out[plan[k * S:(k + 1) * S]] = a
    return out, st


def load_inputs(synthetic: bool, log=print) -> dict:
    import pyarrow.parquet as pq

    P = paths(synthetic)
    rep = read_json(os.path.join(P["a3"], "report.json"), None)
    if not rep or not rep.get("all_pass"):
        raise SystemExit(f"A3's report ({P['a3']}/report.json) is missing or did not pass — run A3 first.")
    Dp = D.paths(P["a3"])
    meta = read_json(Dp["meta"], {})
    mem = pq.read_table(Dp["memory"], columns=["traj_id", "repo", "chars"]).to_pydict()
    q = pq.read_table(Dp["queries"], columns=["qid", "repo", "text", "instance_id"]).to_pydict()
    labels = D.load_labels(Dp["labels"])
    mem_chars = np.asarray(mem["chars"], dtype=np.int64)
    plan_m, plan_q = E.order_by_length(mem_chars), E.order_by_length([len(t) for t in q["text"]])
    emb, checks = {}, []
    for key in MODELS:
        d = os.path.join(P["a3"], "emb", key)
        ms = read_json(os.path.join(d, "model.json"), {})
        spec = E.ModelSpec(**ms["spec"])
        t = time.time()
        Xm, stm = read_store(os.path.join(d, "memory"), plan_m)
        Xq, stq = read_store(os.path.join(d, "queries"), plan_q)
        fp_ok = (stm["fingerprint"] == E.spec_fingerprint(spec, meta["memory_sha"], stm["shard"])
                 and stq["fingerprint"] == E.spec_fingerprint(spec, meta["queries_sha"], stq["shard"])
                 and ms.get("fingerprint") == stm["fingerprint"] + stq["fingerprint"])
        checks.append({"check": f"{key}: A3 embeddings match the corpus and model fingerprints; every shard hash verified",
                       "pass": bool(fp_ok and "final" in ms), "detail": f"{Xm.shape[0]:,} × {Xm.shape[1]} memories, "
                       f"{Xq.shape[0]:,} questions, {time.time() - t:.0f} s"})
        emb[key] = {"X": Xm, "Q": Xq.astype(np.float32), "spec": spec, "precision": ms["precision"]["precision"],
                    "fingerprint": ms["fingerprint"], "rho": ms["final"]["memory"]["rho"]}
    checks.insert(0, {"check": "A3's report passes", "pass": True, "detail": f"{len(rep['checks'])} checks"})
    log(f"0 · inputs: {len(mem_chars):,} memories, {len(q['text']):,} questions, models {', '.join(MODELS)}")
    return {"mem_traj": mem["traj_id"], "mem_repo": mem["repo"], "q_repo": q["repo"], "labels": labels,
            "meta": meta, "emb": emb, "checks": checks, "a3_version": rep.get("version")}


def context_for(inp: dict, key: str) -> V.Context:
    e = inp["emb"][key]
    ctx = V.make_context(inp["mem_traj"], inp["mem_repo"], inp["q_repo"], inp["labels"], e["X"].shape[1])
    ctx.Xexact, ctx.Qexact = e["X"], e["Q"]
    return ctx


# ---------------------------------------------------------------------------------- 1 · checks before the run
def _x2_dim(d: int) -> int:
    return 512 if d >= 1024 else max(2, d // 2)


def prerun_checks(inp: dict, device, log=print) -> list:
    import faiss
    import torch

    out = list(inp["checks"])

    def add(name, ok, detail):
        out.append({"check": name, "pass": bool(ok), "detail": detail})
        log(f"  [{'PASS' if ok else 'FAIL'}] {name} — {detail}")

    key = PRIMARY
    e = inp["emb"][key]
    ctx = context_for(inp, key)
    X = torch.as_tensor(e["X"], device=device)
    Q = torch.as_tensor(e["Q"], device=device)
    n, d = e["X"].shape
    rng = np.random.default_rng(11)

    # exact search = a plain NumPy float64 scan (top 10, tie rule), up to near-ties within 1e-6
    qs = np.sort(rng.choice(ctx.m, size=min(20, ctx.m), replace=False))
    ex = F.build(F.Unit("exact"), X)
    ids, _ = F.whole_ranked(ex, Q[torch.as_tensor(qs, device=device)])
    ours = ids[:, :K10].cpu().numpy()
    worst = 0.0
    for i, q in enumerate(qs):
        q64 = e["Q"][q].astype(np.float64)
        s = np.concatenate([e["X"][c:c + 65536].astype(np.float64) @ q64 for c in range(0, n, 65536)])
        ref = np.lexsort((np.arange(n), -s))[:K10]
        worst = max(worst, float(np.abs(np.sort(s[ours[i]])[::-1] - s[ref]).max()))
    add("exact search = NumPy float64 scan (top 10, 20 questions)", worst <= 1e-6, f"largest score gap {worst:.1e}")
    del ex

    # TurboQuant codes do not depend on what else is added (zero calibration) — protocol §15 D2
    sub = X[torch.as_tensor(np.sort(rng.choice(n, size=min(1000, n), replace=False)), device=device)]
    ok, detail = zero_calibration_check(sub, device)
    add("TurboQuant codes do not depend on other memories: one by one = all at once (1,000 memories, 3 bits)", ok, detail)

    # each format's ⟨q, x̂⟩ equals its own scorer — on a 20,000-memory subset
    rows = np.sort(rng.choice(n, size=min(20000, n), replace=False))
    Xs = X[torch.as_tensor(rows, device=device)]
    Qs = Q[torch.as_tensor(qs, device=device)].float()
    tq = F.build(F.Unit("tq", 3, 0), Xs)
    ref = tq.info["index"].scores(Qs)
    got = Qs @ tq.recon.T
    rel = float((got - ref).abs().max() / ref.abs().max())
    add("TurboQuant: ⟨q, x̂⟩ = the index's estimator", rel <= SCORER_TOL, f"relative difference {rel:.1e}")
    sq = F.build(F.Unit("sq", 8, 0), Xs)
    fx = faiss.IndexScalarQuantizer(d, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT)
    Xs_np = np.ascontiguousarray(Xs.float().cpu().numpy())
    fx.train(Xs_np[F.sample_rows(len(rows), 0)])
    n2 = min(2000, len(rows))
    fx.add(Xs_np[:n2])
    dif = float(np.abs(fx.reconstruct_n(0, n2) - sq.recon[:n2].cpu().numpy()).max())
    add("8-bit scalar: reconstruction = FAISS ScalarQuantizer QT_8bit", dif <= 1e-5, f"largest difference {dif:.1e}")
    for b in (2, 3):
        pq = F.build(F.Unit("pq", b, 0), Xs)
        Pq = pq.info["quantizer"]
        codes = Pq.encode(Xs[:n2].float())
        lut = torch.einsum("qmd,mkd->qmk", Qs.view(len(qs), Pq.M, Pq.dsub), Pq.centroids)     # (q, M, K)
        adc = lut.gather(2, codes.long().T[None].expand(len(qs), -1, -1)).sum(1)              # (q, 2000)
        rel = float((Qs @ pq.recon[:n2].T - adc).abs().max() / adc.abs().max())
        add(f"PQ {b} bits: ⟨q, x̂⟩ = ADC lookup-table score", rel <= SCORER_TOL, f"relative difference {rel:.1e}")
        del pq
    n5 = min(5000, len(rows))
    rb = F.build(F.Unit("rabitq", 3, 0), Xs[:n5])
    sub_rows = np.sort(rng.choice(n5, size=min(500, n5 // 2), replace=False))
    blk = F.block_scores(rb, Qs, sub_rows).cpu().numpy()
    Dg, Ig = rb.faiss["index"].search(np.ascontiguousarray(Qs.cpu().numpy()), n5)
    full = np.full((len(qs), n5), np.nan, np.float32)
    np.put_along_axis(full, Ig, Dg, 1)
    dif = float(np.abs(blk - full[:, sub_rows]).max())
    add("RaBitQ: per-repository scores = FAISS's global search", dif <= 1e-6, f"largest difference {dif:.1e}")

    # bytes as stored = the §14 formulas (every family, a 5,000-memory subset)
    bad = []
    for u in (F.Unit("exact"), F.Unit("sq", 8, 0), F.Unit("sq", 4, 0), F.Unit("binary"), F.Unit("tq", 3, 0),
              F.Unit("tqc", 2, 0), F.Unit("pq", 3, 0), F.Unit("pq", 4, 0), F.Unit("rabitq", 2, 0),
              F.Unit("tq", 4, 0, dim=_x2_dim(d))):
        bu = F.build(u, Xs[:n5])
        for name, m_ in bu.measured.items():
            if m_["array_bytes"] != m_["formula"]:
                bad.append(f"{name}: {m_['array_bytes']} ≠ {m_['formula']}")
        bu.release()
    add("measured bytes = formulas (10 formats)", not bad, "; ".join(bad) or "all equal")

    # every format within its budget at every budget and order; kept sets nested
    worst_over, nested = 0.0, True
    for u in F.units_for(d, extras=True):
        for name, cost in cost_formula(u, d).items():
            T = V.kept_attempts(ctx, cost)
            used = V.bytes_used(ctx, cost, T)
            caps = np.array(V.BUDGETS)[None, :] * ctx.total_bytes
            worst_over = max(worst_over, float((used - caps).max()))
            nested &= bool((np.diff(T, axis=1) >= 0).all())
    add("every format within its budget (all budgets, orders); kept sets nested", worst_over <= 0 and nested,
        f"largest (bytes used − budget) {worst_over:.0f}; nested {nested}")

    # metrics = a plain re-implementation (100 questions, exact search, order 0, budget ⅛)
    qm = np.sort(rng.choice(ctx.m, size=min(100, ctx.m), replace=False))
    ex = F.build(F.Unit("exact"), X)
    ids, _ = F.whole_ranked(ex, Q[torch.as_tensor(qm, device=device)])
    T = V.kept_attempts(ctx, ex.costs["fp16"])[0, 2]
    top, _ = V.first_kept(ids, torch.as_tensor(ctx.order_rank[0], device=device), int(T), V.K)
    got = V.metrics(ctx, qm, top, ctx.minrank[0, qm] < T)
    mism = 0
    for i, q in enumerate(qm):
        rel1 = set(ctx.labels["L1"][q].tolist())
        arr = ids[i].cpu().numpy()
        ranked = arr[ctx.order_rank[0, arr] < T][:10].tolist()          # plain filtering, independent of first_kept
        hits = [r in rel1 for r in ranked]
        mrr = next((1 / (j + 1) for j, h in enumerate(hits) if h), 0.0)
        dcg = sum(1 / np.log2(j + 2) for j, h in enumerate(hits) if h)
        idcg = sum(1 / np.log2(j + 2) for j in range(min(10, len(rel1))))
        want = [any(hits[:1]), any(hits[:5]), any(hits[:10]), mrr, dcg / idcg if idcg else 0.0]
        mism += int(not np.allclose(got[i, :5], want, atol=1e-6))
    add("metrics = a plain re-implementation (100 questions)", mism == 0, f"{mism} mismatches")
    del ex, X, Q
    return out


K10 = 10
TIE_DIST = 1e-6          # a float32 code difference must lie this close to a cell boundary (float64 distance)
TIE_SHARE = 1e-4         # … and concern at most this share of all coordinates


def norm_rtol(d: int) -> float:
    """float32 norms of the same vector summed in another order (another batch size on a GPU) differ by at most
    about 4·log2(d) units in the last place: 2.4e-6 for d = 1,024."""
    import math

    return 4 * math.log2(d) * 2.0 ** -24


def tq_quantizer(d: int, dtype, device, b: int = 3):
    from turboquant.quant_mse import TurboQuantMSE, TurboQuantMSEConfig
    from turboquant.seeding import derive_seed

    return TurboQuantMSE(TurboQuantMSEConfig(d=d, b=b, seed=derive_seed(F.BASE_SEED, "a4-tq-0"), compute_dtype=dtype),
                         device=device)


def zero_calibration_check(sub, device, make_quantizer=None) -> tuple:
    """Each memory's TurboQuant code must not depend on the other memories quantized with it (§11; §15 D2).
    float64 arithmetic: codes bit-identical one by one vs all at once, stored (float32) norms within 1e-6.
    float32 arithmetic (what the run uses; GPU products round differently by batch size): every differing code lies
    within TIE_DIST of a cell boundary (measured in float64), at most TIE_SHARE of the coordinates, norms within
    norm_rtol(d). A quantizer that really used the other memories differs in float64 and far from boundaries."""
    import torch

    make_quantizer = make_quantizer or (lambda dt: tq_quantizer(sub.shape[1], dt, device))
    ref = make_quantizer(torch.float64)
    u64 = sub.double() / sub.double().norm(dim=1, keepdim=True).clamp_min(1e-300)
    y64 = u64 @ ref.Pi.double().T
    bnd = ref.boundaries.double()
    out, ok = {}, True
    for name, dt in (("float64", torch.float64), ("float32", torch.float32)):
        q = make_quantizer(dt)
        x = sub.to(dt)
        batch = q.quant(x)
        single = [q.quant(x[i:i + 1]) for i in range(x.shape[0])]
        idx_s = torch.cat([c.idx for c in single])
        norm_s = torch.cat([c.norm for c in single]).double()
        diff = (batch.idx != idx_s)
        nd = int(diff.sum())
        rel = float(((batch.norm.double() - norm_s).abs() / norm_s.abs().clamp_min(1e-30)).max())
        far = 0.0
        if nd:
            r, c = torch.nonzero(diff, as_tuple=True)
            far = float((y64[r, c][:, None] - bnd[None, :]).abs().min(dim=1).values.max())
        out[name] = (nd, far, rel)
        if name == "float64":
            ok &= nd == 0 and rel <= 1e-6
        else:
            ok &= nd <= TIE_SHARE * diff.numel() and (nd == 0 or far <= TIE_DIST) and rel <= norm_rtol(sub.shape[1])
    f64, f32 = out["float64"], out["float32"]
    detail = (f"float64: {f64[0]} differing codes, norms within {f64[2]:.1e}; float32: {f32[0]} of {sub.numel():,} "
              f"codes differ" + (f", all within {f32[1]:.1e} of a cell boundary" if f32[0] else "")
              + f", norms within {f32[2]:.1e}")
    return bool(ok), detail


def cost_formula(u: F.Unit, d: int) -> dict:
    """§14 byte costs without building (for the budget check)."""
    dd = u.dim or d
    if u.family == "exact":
        return {"fp32" + (f"@{u.dim}" if u.dim else ""): {"fixed": 0, "per_memory": 4 * dd + 8}} | (
            {} if u.dim else {"fp16": {"fixed": 0, "per_memory": 2 * dd + 8}})
    if u.family == "sq":
        return {u.formats[0]: {"fixed": 8 * dd, "per_memory": u.bits * dd // 8 + 8}}
    if u.family == "binary":
        return {"binary": {"fixed": 0, "per_memory": dd // 8 + 8}}
    if u.family in ("tq", "tqc"):
        fixed = dd * dd * 4 + (1 << u.bits) * 4 + (dd * 4 if u.family == "tqc" else 0)
        return {f: {"fixed": fixed, "per_memory": u.bits * dd // 8 + 12} for f in u.formats}
    if u.family == "pq":
        ksub = 64 if u.bits == 3 else 256
        dsub = 2 if u.bits == 3 else 8 // u.bits
        return {u.formats[0]: {"fixed": (dd // dsub) * ksub * dsub * 4, "per_memory": u.bits * dd // 8 + 8}}
    cs = {1: dd // 8 + 8, 2: dd // 4 + 20, 3: 3 * dd // 8 + 20, 4: dd // 2 + 20}[u.bits]     # FAISS code_size (approx.)
    return {u.formats[0]: {"fixed": dd * dd * 4 + dd * 4, "per_memory": cs + 8}}


# ---------------------------------------------------------------------------------- 2 · units
def unit_fingerprint(inp: dict, key: str, u: F.Unit) -> str:
    blob = json.dumps({"eval": V.EVAL_VERSION, "unit": u.key, "a3": inp["emb"][key]["fingerprint"],
                       "mem": inp["meta"]["memory_sha"], "q": inp["meta"]["queries_sha"]}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def units_done(P: dict, key: str) -> dict:
    p = os.path.join(P["dir"], key, "manifest.jsonl")
    repair_jsonl(p)
    rows, _ = read_jsonl(p)
    last = {r["unit"]: r for r in rows}
    return {u: r for u, r in last.items() if os.path.exists(os.path.join(P["dir"], key, "units", f"{u}.npz"))}


def save_unit(P: dict, key: str, u: F.Unit, res: dict, line: dict) -> None:
    d = os.path.join(P["dir"], key, "units")
    os.makedirs(d, exist_ok=True)
    arrs = {}
    for f, r in res.items():
        for part, a in r.items():
            arrs[f"{f}__{part}"] = a
    tmp = os.path.join(d, f"{u.key}.tmp.npz")
    np.savez_compressed(tmp, **arrs)
    os.replace(tmp, os.path.join(d, f"{u.key}.npz"))
    append_jsonl(os.path.join(P["dir"], key, "manifest.jsonl"), line)


def load_unit(P: dict, key: str, ukey: str) -> dict:
    z = np.load(os.path.join(P["dir"], key, "units", f"{ukey}.npz"))
    out = collections.defaultdict(dict)
    for name in z.files:
        f, part = name.split("__")
        out[f][part] = z[name]
    return dict(out)


def _json_safe(info: dict) -> dict:
    return {k: v for k, v in info.items() if isinstance(v, (int, float, str, bool, type(None)))}


QUICK = {"exact-r0", "sq8b-r0", "sq8b-r1", "sq8b-r2", "tq3b-r0", "tq2b-r0", "tqc2b-r0", "tqc3b-r0", "tq3b-r1",
         "tqc2b-r1", "tqc3b-r1", "tq2b-r1", "pq3b-r0", "rabitq2b-r0", "binary-r0", "tq4b-r0", "tq1b-r0"}


def run_units(inp: dict, key: str, P: dict, device, log=print, extras: bool = True, quick: bool = False) -> dict:
    import torch

    e = inp["emb"][key]
    d = e["X"].shape[1]
    ctx = context_for(inp, key)
    X = torch.as_tensor(e["X"], device=device)
    Q = torch.as_tensor(e["Q"], device=device)
    V.exact_reference(ctx, X, Q)
    us = F.units_for(d, extras)
    if extras:
        us = [F.Unit(u.family, u.bits, u.run, _x2_dim(d)) if u.dim else u for u in us]
    if quick:                                                   # tests only: a small, representative subset
        us = [u for u in us if u.key.split("@")[0] in QUICK and (not u.dim or u.bits in (0, 2, 4))]
    done = units_done(P, key)
    todo = [u for u in us if not (u.key in done and done[u.key]["fingerprint"] == unit_fingerprint(inp, key, u))]
    log(f"{key}: {len(us) - len(todo)} / {len(us)} units saved earlier, {len(todo)} to do")
    sanity = None
    for i, u in enumerate(us):
        if u in todo:
            t = time.time()
            Qu = F.truncate(Q, u.dim) if u.dim else Q
            b = F.build(u, X)
            t_build = b.seconds
            res = V.evaluate(ctx, b, Qu, device, log)
            line = {"unit": u.key, "fingerprint": unit_fingerprint(inp, key, u), "formats": list(b.costs),
                    "costs": b.costs, "measured": b.measured, "build_s": t_build,
                    "eval_s": round(time.time() - t - t_build, 1), "info": _json_safe(b.info),
                    "device": str(device), "when": time.strftime("%Y-%m-%d %H:%M:%S")}
            b.release()
            del b
            if device.type == "cuda":
                torch.cuda.empty_cache()
            save_unit(P, key, u, res, line)
            r5 = {f: float(np.mean(r["recall5"])) for f, r in res.items()}
            log(f"  {key} · {u.key} ({i + 1}/{len(us)}): build {t_build:.0f} s, search + metrics {line['eval_s']:.0f} s"
                f" · Recall@5 vs exact {', '.join(f'{f} {v:.3f}' for f, v in r5.items())}")
        if u == F.Unit("sq", 8, 2) and sanity is None:
            done = units_done(P, key)
            rec = [float(np.mean(load_unit(P, key, F.Unit("sq", 8, r).key)["int8"]["recall5"])) for r in range(3)]
            sanity = {"check": f"{key}: 8-bit scalar Recall@5 vs exact ≥ {INT8_RECALL_MIN} (baseline sanity, §11)",
                      "pass": min(rec) >= INT8_RECALL_MIN, "detail": ", ".join(f"{v:.4f}" for v in rec)}
            log(f"  [{'PASS' if sanity['pass'] else 'FAIL'}] {sanity['check']} — {sanity['detail']}")
            if not sanity["pass"]:
                return {"sanity": sanity, "stopped": True}
    return {"sanity": sanity, "stopped": False, "s5": ctx.s5}


# ---------------------------------------------------------------------------------- 3 · speed
def systems(inp: dict, device, log=print, n_gpu_q: int = 100, n_cpu_q: int = 5) -> dict:
    """Search latency, E1, whole memory (§14). GPU: exact (float16 matmul), TurboQuantIndex 3 bits, + re-check from
    a local-disk float16 copy. CPU: exact (NumPy), FAISS SQ8 / PQ 3-bit / RaBitQ 3-bit, TurboQuantIndex 3 bits."""
    import tempfile

    import faiss
    import torch

    e = inp["emb"][PRIMARY]
    Xh, Qn = e["X"], e["Q"]
    n, d = Xh.shape
    out = {"n": n, "d": d, "device": str(device), "cpu_threads": faiss.omp_get_max_threads()}

    def timed(fn, reps):
        ts = []
        for i in range(reps):
            t = time.perf_counter()
            fn(i)
            if device.type == "cuda":
                torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
        return {"median_ms": 1e3 * float(np.median(ts)), "p95_ms": 1e3 * float(np.quantile(ts, 0.95)), "reps": reps}

    tmp = tempfile.mkdtemp(prefix="a4_disk_")
    disk = np.lib.format.open_memmap(os.path.join(tmp, "copy.npy"), mode="w+", dtype=np.float16, shape=Xh.shape)
    disk[:] = Xh
    disk.flush()
    disk = np.load(os.path.join(tmp, "copy.npy"), mmap_mode="r")
    if device.type == "cuda":
        X = torch.as_tensor(Xh, device=device)
        Q = torch.as_tensor(Qn, device=device)
        idx = F.tq_index(d, 3, 0, device)
        t = time.time()
        idx.add(X.float())
        torch.cuda.synchronize()
        out["tq3_build_s_per_memory"] = (time.time() - t) / n
        g = {}
        for name, bs in (("batch1", 1), ("batch64", 64)):
            reps = n_gpu_q if bs == 1 else max(3, n_gpu_q // 20)
            g[f"exact_fp16_{name}"] = timed(lambda i: torch.topk(Q[i:i + bs].half() @ X.T, 5), reps)
            g[f"tq3_index_{name}"] = timed(lambda i: idx.search(Q[i:i + bs], 5), reps)

            def rc(i):
                _, ids = idx.search(Q[i:i + bs], F.RECHECK)
                ids = ids.cpu().numpy()
                cand = np.asarray(disk[ids.ravel()]).astype(np.float32).reshape(*ids.shape, d)   # reads from disk
                v = np.einsum("mcd,md->mc", cand, Qn[i:i + bs])
                return np.argsort(-v, axis=1)[:, :5]
            g[f"tq3_index_recheck_disk_{name}"] = timed(rc, reps)
        out["gpu"] = g
        out["gpu_name"] = torch.cuda.get_device_name(0)
        del idx, X, Q
        torch.cuda.empty_cache()
    Xf = Xh.astype(np.float32)
    c = {"exact_numpy_batch1": timed(lambda i: np.argpartition(-(Xf @ Qn[i]), 5)[:5], n_cpu_q)}
    samp = Xf[F.sample_rows(n, 0)]
    sq8 = faiss.IndexScalarQuantizer(d, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT)
    sq8.train(samp)
    sq8.add(Xf)
    c["faiss_sq8_batch1"] = timed(lambda i: sq8.search(Qn[i:i + 1], 5), n_cpu_q)
    del sq8
    pq3 = faiss.IndexPQ(d, d // 2, 6, faiss.METRIC_INNER_PRODUCT)
    pq3.train(samp)
    pq3.add(Xf)
    c["faiss_pq3_batch1"] = timed(lambda i: pq3.search(Qn[i:i + 1], 5), n_cpu_q)
    del pq3
    rb = F.rabitq_index(d, 3, 0)
    rb.train(samp)
    rb.add(Xf)
    c["faiss_rabitq3_batch1"] = timed(lambda i: rb.search(Qn[i:i + 1], 5), n_cpu_q)
    del rb
    import torch as _t

    idxc = F.tq_index(d, 3, 0, "cpu")
    idxc.add(_t.as_tensor(Xf))
    Qc = _t.as_tensor(Qn)
    c["tq3_index_batch1"] = timed(lambda i: idxc.search(Qc[i:i + 1], 5), n_cpu_q)
    out["cpu"] = c
    del idxc, Xf
    return out


# ---------------------------------------------------------------------------------- 4 · report
def gather(P: dict, key: str) -> tuple:
    """format → per-question arrays (B, m, M) for "repo" / "whole", recall5 (m,); plus the manifest lines."""
    done = units_done(P, key)
    runs = collections.defaultdict(lambda: collections.defaultdict(list))
    lines = {}
    for ukey, line in done.items():
        r = load_unit(P, key, ukey)
        for f, parts in r.items():
            for part, a in parts.items():
                runs[f][part].append(a)
            lines.setdefault(f, []).append(line)
    agg = {}
    for f, parts in runs.items():
        agg[f] = {"repo": V.per_question(parts["repo"]), "whole": V.per_question(parts["whole"]),
                  "recall5": np.mean(parts["recall5"], axis=0), "runs": len(parts["repo"])}
    return agg, lines


def model_tables(agg: dict, ctx: V.Context) -> dict:
    mask = V.label_mask(ctx, "L1")
    m2, m3 = V.label_mask(ctx, "L2"), V.label_mask(ctx, "L3")
    out = {}
    for f, a in agg.items():
        t = {}
        for scope in ("repo", "whole"):
            t[scope] = {}
            for j, bn in enumerate(V.BUDGET_NAMES):
                row = a[scope][j]
                t[scope][bn] = {mname: V.mean_of(row[:, V.M_IDX[mname]],
                                                 m2 if mname == "hit5_L2" else m3 if mname == "hit5_L3" else mask)
                                for mname in V.METRICS}
        t["recall5"] = float(a["recall5"].mean())
        t["runs"] = a["runs"]
        out[f] = t
    return out


def decisions(aggs: dict, ctxs: dict, systems_res: dict | None, lines: dict) -> tuple:
    """The pre-registered criteria (§10) and the §13 prediction, plus the extras X1 / X2 (§14)."""
    j8, j1 = V.BUDGET_NAMES.index("1/8"), V.BUDGET_NAMES.index("1")
    H = V.M_IDX["hit5"]
    crit, extra = [], {}

    def hit(key, f, j, scope="repo"):
        return aggs[key][f][scope][j][:, H]

    def diff(key, f1, f2, j, mask=None, scope="repo"):
        m = V.label_mask(ctxs[key]) if mask is None else mask
        return V.bootstrap_diff(hit(key, f1, j, scope), hit(key, f2, j, scope), m)

    def have(key, *fs):
        return key in aggs and all(f in aggs[key] for f in fs)

    E1, E2 = MODELS
    if have(E1, "tq3", "int8", "fp16"):
        a, b = diff(E1, "tq3", "int8", j8), diff(E1, "tq3", "fp16", j8)
        crit.append({"id": "P1-G", "role": "Phase 1 go / no-go", "met": a["lo"] > 0 and b["lo"] > 0,
                     "detail": f"E1, within repository, budget ⅛: Hit@5 TQ3 − int8 {a['diff']:+.4f} [{a['lo']:+.4f}, "
                               f"{a['hi']:+.4f}]; TQ3 − fp16 {b['diff']:+.4f} [{b['lo']:+.4f}, {b['hi']:+.4f}]",
                     "numbers": {"vs_int8": a, "vs_fp16": b}})
    if have(E2, "tq3", "int8"):
        a = diff(E2, "tq3", "int8", j8)
        crit.append({"id": "P1-R", "role": "robustness", "met": a["lo"] > 0,
                     "detail": f"E2, budget ⅛: Hit@5 TQ3 − int8 {a['diff']:+.4f} [{a['lo']:+.4f}, {a['hi']:+.4f}]",
                     "numbers": a})
    if have(E1, "tq3", "tq3+rc", "fp32"):
        m = V.label_mask(ctxs[E1])
        h = {f: V.mean_of(hit(E1, f, j1), m) for f in ("tq3", "tq3+rc", "fp32")}
        crit.append({"id": "P1-U", "role": "parity (H2)",
                     "met": h["tq3"] >= 0.97 * h["fp32"] and h["tq3+rc"] >= 0.99 * h["fp32"],
                     "detail": f"budget 1: Hit@5 TQ3 {h['tq3']:.4f} (needs ≥ {0.97 * h['fp32']:.4f}), TQ3 + re-check "
                               f"{h['tq3+rc']:.4f} (needs ≥ {0.99 * h['fp32']:.4f}); fp32 {h['fp32']:.4f}", "numbers": h})
    if have(E1, "tq3", "fp32"):
        r5 = float(aggs[E1]["tq3"]["recall5"].mean())
        meas = lines[E1]["tq3"][0]["measured"]["tq3"]["array_bytes"]
        fp = lines[E1]["fp32"][0]["measured"]["fp32"]["array_bytes"]
        lat = ((systems_res or {}).get("gpu") or {}).get("tq3_index_batch1", {}).get("median_ms")
        parts = [r5 >= 0.95, fp / meas >= 8] + ([lat <= 10] if lat is not None else [])
        crit.append({"id": "G2", "role": "faithfulness, efficiency", "met": all(parts) and lat is not None,
                     "detail": f"Recall@5 vs exact (whole memory, E1) {r5:.4f} (≥ 0.95); index {fp / meas:.2f}× smaller "
                               f"than fp32, measured (≥ 8); median search {'%.1f ms' % lat if lat is not None else 'not measured'}"
                               f" on {(systems_res or {}).get('gpu_name', '—')} (≤ 10 ms, batch 1)",
                     "numbers": {"recall5": r5, "ratio": fp / meas, "latency_ms": lat}})
    allm = [ln["measured"][f] for key in lines for f in lines[key] for ln in lines[key][f] if f in ln["measured"]]
    crit.append({"id": "G3", "role": "honesty", "met": all(x["array_bytes"] == x["formula"] for x in allm),
                 "detail": f"{len(allm)} measured array sizes, all equal to the formulas" if all(
                     x["array_bytes"] == x["formula"] for x in allm) else "some measured sizes differ — see report"})
    if E1 in aggs:
        m = V.label_mask(ctxs[E1])
        rows, ok = [], True
        for b in (1, 2, 3, 4):
            trained = [f for f in (f"pq{b}", f"rabitq{b}") + (("sq4",) if b == 4 else ()) if f in aggs[E1]]
            if f"tq{b}" not in aggs[E1] or not trained:
                continue
            best = max(trained, key=lambda f: V.mean_of(hit(E1, f, j1), m))
            tqv, bv = V.mean_of(hit(E1, f"tq{b}", j1), m), V.mean_of(hit(E1, best, j1), m)
            ok &= tqv >= bv - 0.02
            rows.append(f"{b} b: TQ {tqv:.4f} vs best trained {best} {bv:.4f}")
        if rows:
            crit.append({"id": "H3", "role": "finding (not a gate)", "met": ok, "detail": "; ".join(rows)})
    # §13 prediction: mean removal helps, more on E2
    pred = {}
    for key in MODELS:
        if not have(key, "tq2", "tqc2", "tq3", "tqc3"):
            continue
        m = V.label_mask(ctxs[key])
        pred[key] = {}
        for b in (2, 3):
            r = aggs[key][f"tqc{b}"]["recall5"] - aggs[key][f"tq{b}"]["recall5"]
            pred[key][b] = {"recall5": V.bootstrap_mean(r, np.ones(len(r), bool)),
                            "hit5": diff(key, f"tqc{b}", f"tq{b}", j1)}
    if len(pred) == 2:
        # supported when: Recall@5 gain ≥ 0 for both models and b = 2, 3; Hit@5 not significantly lower (interval's
        # upper end ≥ 0); and the mean Recall@5 gain is larger on E2 than on E1
        gain = {k: np.mean([pred[k][b]["recall5"]["diff"] for b in (2, 3)]) for k in pred}
        ok = all(pred[k][b]["recall5"]["diff"] >= 0 and pred[k][b]["hit5"]["hi"] >= 0 for k in pred for b in (2, 3))
        crit.append({"id": "§13", "role": "prediction (finding)", "met": bool(ok and gain[E2] > gain[E1]),
                     "detail": "; ".join(f"{k} {b} b: Recall@5 {pred[k][b]['recall5']['diff']:+.4f} "
                                         f"[{pred[k][b]['recall5']['lo']:+.4f}, {pred[k][b]['recall5']['hi']:+.4f}], "
                                         f"Hit@5 {pred[k][b]['hit5']['diff']:+.4f}" for k in pred for b in (2, 3))
                     + f"; mean Recall@5 gain E1 {gain[E1]:+.4f}, E2 {gain[E2]:+.4f}"})
    # X1 fragile questions
    for key in MODELS:
        if not have(key, "tq3", "int8", "fp16"):
            continue
        ctx = ctxs[key]
        frag = (ctx.n_rel >= 1) & (ctx.n_rel <= 5)
        extra.setdefault("X1", {})[key] = {
            "questions": int(frag.sum()),
            "hit5": {f: {bn: V.mean_of(aggs[key][f]["repo"][j][:, H], frag) for j, bn in enumerate(V.BUDGET_NAMES)}
                     for f in aggs[key]},
            "tq3_vs_int8_1/8": diff(key, "tq3", "int8", j8, frag), "tq3_vs_fp16_1/8": diff(key, "tq3", "fp16", j8, frag)}
    # X2 shorter vectors, more bits (E1)
    x2 = [f for f in aggs.get(E1, {}) if "@" in f]
    if x2:
        dd = x2[0].split("@")[1]
        pairs = [(f"tq4@{dd}", "tq2"), (f"tq2@{dd}", "tq1")]
        extra["X2"] = {"dim": int(dd), "pairs": {}}
        for f1, f2 in pairs:
            if have(E1, f1, f2):
                extra["X2"]["pairs"][f"{f1} vs {f2}"] = {bn: diff(E1, f1, f2, j) for j, bn in enumerate(V.BUDGET_NAMES)}
        extra["X2"]["recall5"] = {f: float(aggs[E1][f]["recall5"].mean()) for f in x2}
    return crit, extra


def make_figures(tables: dict, name: str) -> list:
    from .plotting import plt, style

    os.makedirs(FIGS, exist_ok=True)
    # one colour per family (the validated 7-slot categorical palette, fixed order); line style and marker separate
    # the variants, so identity never rests on colour alone; the printed table carries every number
    pal = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
    fam = [("tq3", "TurboQuant 3 b", 0, "-", "o"), ("tq3+rc", "TQ 3 b + re-check", 0, "--", "o"),
           ("tq2", "TurboQuant 2 b", 0, ":", "o"), ("fp32", "fp32", 1, "-", "s"), ("fp16", "fp16", 1, "--", "s"),
           ("int8", "8-bit scalar", 2, "-", "^"), ("sq4", "4-bit scalar", 2, "--", "^"),
           ("tqc3", "TQ 3 b, mean removed", 3, "-.", "D"), ("pq3", "PQ 3 b", 4, "-", "v"),
           ("rabitq3", "RaBitQ 3 b", 5, "-", "P"), ("binary", "binary", 6, ":", "x")]
    keys = [k for k in MODELS if k in tables]
    fig, ax = plt.subplots(1, len(keys) + 1, figsize=(6.2 * (len(keys) + 1), 4.6))
    ax = np.atleast_1d(ax)
    x = np.arange(len(V.BUDGET_NAMES))
    for a_, key in zip(ax, keys):
        for f, lab, ci, ls, mk in fam:
            if f in tables[key]:
                y = [tables[key][f]["repo"][bn]["hit5"] for bn in V.BUDGET_NAMES]
                a_.plot(x, y, marker=mk, ms=4, lw=1.6, color=pal[ci], label=lab, ls=ls)
        a_.set_xticks(x, V.BUDGET_NAMES)
        a_.legend(frameon=False, fontsize=7, ncol=2)
        style(a_, f"{key}: Hit@5 within the repository", "budget (fraction of fp32 for all memories)", "Hit@5")
    b_ = ax[-1]
    for i, key in enumerate(keys):
        pts = [(f, tables[key][f]["recall5"]) for f in tables[key] if "@" not in f]
        b_.scatter(range(len(pts)), [p[1] for p in pts], s=22, color=pal[i], marker="os"[i], label=key)
        b_.set_xticks(range(len(pts)), [p[0] for p in pts], rotation=70, fontsize=7)
    b_.legend(frameon=False, fontsize=8)
    style(b_, "Recall@5 vs exact search (whole memory, budget 1)", None, "Recall@5")
    fig.tight_layout()
    out = os.path.join(FIGS, f"{name}_overview.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return [os.path.relpath(out, ROOT)]


def print_report(rep: dict) -> None:
    print("\n================ A4 · equal-budget experiment ================")
    for key, t in rep["tables"].items():
        print(f"\n{key} — Hit@5 within the repository (L1), by budget; Recall@5 vs exact (budget 1):")
        print("  format            " + "".join(f"{bn:>8}" for bn in V.BUDGET_NAMES) + "   R@5   runs")
        for f in sorted(t, key=lambda f: (-t[f]["repo"]["1/8"]["hit5"], f)):
            print(f"  {f:<16}  " + "".join(f"{t[f]['repo'][bn]['hit5']:8.4f}" for bn in V.BUDGET_NAMES)
                  + f"  {t[f]['recall5']:.3f}  {t[f]['runs']}")
    print("\nCriteria (protocol §10, §13):")
    for c in rep["criteria"]:
        print(f"  [{'MET' if c['met'] else 'NOT MET'}] {c['id']} ({c['role']}) — {c['detail']}")
    x1 = rep["extras"].get("X1", {})
    for key, v in x1.items():
        a, b = v["tq3_vs_int8_1/8"], v["tq3_vs_fp16_1/8"]
        print(f"  X1 {key}: {v['questions']} fragile questions; budget ⅛ Hit@5 TQ3 − int8 {a['diff']:+.4f} "
              f"[{a['lo']:+.4f}, {a['hi']:+.4f}], − fp16 {b['diff']:+.4f} [{b['lo']:+.4f}, {b['hi']:+.4f}]")
    x2 = rep["extras"].get("X2")
    if x2:
        for pair, byb in x2["pairs"].items():
            print(f"  X2 {pair}: " + ", ".join(f"{bn} {v['diff']:+.4f}" for bn, v in byb.items()))
    if rep.get("systems"):
        s = rep["systems"]
        for side in ("gpu", "cpu"):
            for k, v in (s.get(side) or {}).items():
                print(f"  speed {side} {k}: median {v['median_ms']:.1f} ms, p95 {v['p95_ms']:.1f} ms")
    print("\nChecks:")
    for ch in rep["checks"]:
        print(f"  [{'PASS' if ch['pass'] else 'FAIL'}] {ch['check']} — {ch['detail']}")
    print("\nALL CHECKS PASS" if rep["all_pass"] else "\nSOME CHECKS FAILED")


# ---------------------------------------------------------------------------------- the stage
def run(synthetic: bool = False, log=print, quick: bool = False) -> int:
    with RunLock(f"tq_a4_{os.getuid() if hasattr(os, 'getuid') else 0}"):
        return _run(synthetic, log, quick)


def _run(synthetic: bool, log, quick: bool = False) -> int:
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.time()
    P = paths(synthetic)
    os.makedirs(P["dir"], exist_ok=True)
    if synthetic and not os.path.exists(os.path.join(P["a3"], "report.json")):
        from . import stage_a3

        log("A3 synthetic outputs missing — making them first (generated data, tiny models) …")
        stage_a3.run(synthetic=True, log=lambda *a: None)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and not synthetic:
        raise SystemExit("A4 needs a GPU runtime (T4, L4 or A100) — the inputs are 617,892 memories × 2 models.")
    inp = load_inputs(synthetic, log)
    vers = code_version()
    ck = read_json(P["checks"], None)
    if ck and ck.get("version") == vers and ck.get("a3") == inp["a3_version"]:
        checks = ck["checks"]
        log("1 · checks before the run: passed earlier for this code and these inputs (kept)")
    else:
        log("1 · checks before the run …")
        checks = prerun_checks(inp, device, log)
        write_json_atomic(P["checks"], {"version": vers, "a3": inp["a3_version"], "checks": checks}, indent=1)
    if not all(c["pass"] for c in checks):
        log("\nSOME CHECKS FAILED (before the run) — no compressed result is computed.")
        return 1
    ctxs, aggs, lines, sanity = {}, {}, {}, []
    for key in MODELS:
        log(f"\n2 · {key} …")
        r = run_units(inp, key, P, device, log, extras=(key == PRIMARY), quick=quick)
        if r.get("sanity"):
            sanity.append(r["sanity"])
        if r.get("stopped"):
            log("\nSOME CHECKS FAILED — the 8-bit baseline is broken; A4 stops before reading other results.")
            return 1
        ctxs[key] = context_for(inp, key)
        ctxs[key].s5 = r["s5"]
        aggs[key], lines[key] = gather(P, key)
    sysres = read_json(P["systems"], None)
    if not sysres or sysres.get("version") != vers:
        log("\n3 · speed …")
        sysres = {"version": vers, **systems(inp, device, log, n_gpu_q=20 if synthetic else 100)}
        write_json_atomic(P["systems"], sysres, indent=1)
    tables = {key: model_tables(aggs[key], ctxs[key]) for key in aggs}
    crit, extra = decisions(aggs, ctxs, sysres, lines)
    checks_all = checks + sanity
    rep = {"tables": tables, "criteria": crit, "extras": extra, "systems": sysres, "checks": checks_all,
           "all_pass": all(c["pass"] for c in checks_all), "synthetic": synthetic, "version": vers,
           "units": {k: {f: [ln["unit"] for ln in v] for f, v in lines[k].items()} for k in lines},
           "costs": {k: {f: v[0]["costs"][f] for f, v in lines[k].items()} for k in lines},
           "seconds": round(time.time() - t0, 1)}
    rep["figures"] = make_figures(tables, P["fig"])
    write_json_atomic(P["report"], rep, indent=1, default=str)
    print_report(rep)
    return 0 if rep["all_pass"] else 1


def status(synthetic: bool = False) -> dict:
    P = paths(synthetic)
    out = {"checks": None, "models": {}, "systems": os.path.exists(P["systems"]), "report": "to do"}
    ck = read_json(P["checks"], None)
    if ck:
        out["checks"] = "passed" if all(c["pass"] for c in ck["checks"]) else "FAILED"
    for key in MODELS:
        p = os.path.join(P["dir"], key, "manifest.jsonl")
        rows, _ = read_jsonl(p) if os.path.exists(p) else ([], 0)
        out["models"][key] = len({r["unit"] for r in rows})
    rep = read_json(P["report"], None)
    if rep:
        out["report"] = "ALL CHECKS PASS" if rep.get("all_pass") else "SOME CHECKS FAILED"
    return out


def print_status(s: dict) -> None:
    print(f"A4 · checks before the run: {s['checks'] or '—'}")
    for k, n in s["models"].items():
        print(f"  {k}: {n} units saved")
    print(f"  speed measured: {'yes' if s['systems'] else '—'} · report: {s['report']}")


def progress_count(synthetic: bool = False) -> int:
    s = status(synthetic)
    return int(s["checks"] is not None) + sum(s["models"].values()) + int(s["systems"]) + int(s["report"] != "to do")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    syn = "--synthetic" in argv
    if "--status" in argv:
        print_status(status(syn))
        return 0
    return run(syn)


if __name__ == "__main__":
    sys.exit(main())
