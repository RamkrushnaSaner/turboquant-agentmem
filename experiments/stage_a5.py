"""AgentMem Phase 1 · A5 — the deployment rule and its checks (protocol §16; exploratory, designed after A4).

    python -m experiments.stage_a5               # real run (needs a GPU; reads A3's and A4's results, never changes them)
    python -m experiments.stage_a5 --synthetic   # offline pipeline check on A4's synthetic outputs (NOT a result)
    python -m experiments.stage_a5 --status      # what is done (reads saved files only)

Steps (each saved when done under results/a5/, so a disconnect repeats at most one unit):
  0. inputs — A4's report must pass (real run: code version bc0476cb59f5eac9); A3's inputs read-only, every shard's
     hash verified; A4's saved per-question units read-only;
  1. checks before the run — A4's tables rebuilt from its units equal its report; re-checking from precomputed exact
     scores equals A4's re-check; a TurboQuant format that keeps every memory gives the same answers at every such budget;
  2. sweep (§16 B), per model, budget 1: exact search, TurboQuant 1–4 bits × runs 0–2 (+ 4 bits at d/2 on E1), each
     re-checked at depths 10–160 and left as it is; the reproduction check of A4 right after E1's first two units;
  3. report — k(b), the rule at A4's budgets (§16 A), the split-half check, exact vs compressed, the diagnostic (§16 C),
     the Matryoshka option, figure, and a per-question file for independent re-analysis.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

import numpy as np

from . import agentmem_eval as V
from . import agentmem_formats as F
from . import agentmem_rule as R
from . import stage_a4 as S4
from .checkpoint import RunLock, append_jsonl, read_json, read_jsonl, repair_jsonl, write_json_atomic

ROOT = S4.ROOT
RESULTS = os.path.join(ROOT, "results")
FIGS = os.path.join(RESULTS, "figures")
MODELS, PRIMARY = S4.MODELS, S4.PRIMARY
EXPECTED_A4 = "bc0476cb59f5eac9"
DEPTHS = (0, 10, 20, 40, 80, 160)
RECALL_TARGET = 0.99
SPLITS = 1000
SPLIT_SEED = 20261219
REGRET_TOL = 0.01
REPRO_SHARE = 0.995
REPRO_MEAN = 1e-3
TABLE_TOL = 1e-6
EVAL_VERSION = "a5-eval-1"
PARTS = ("repo", "whole", "recall5", "div_repo", "div_whole")
J1 = len(V.BUDGETS) - 1
H = V.M_IDX["hit5"]


def paths(synthetic: bool) -> dict:
    sfx = "_synthetic" if synthetic else ""
    d = os.path.join(RESULTS, "a5" + sfx)
    return {"a3": os.path.join(RESULTS, "a3" + sfx), "a4": os.path.join(RESULTS, "a4" + sfx), "dir": d,
            "checks": os.path.join(d, "checks.json"), "report": os.path.join(d, "report.json"),
            "perq": os.path.join(d, "per_question.npz"), "fig": "a5" + sfx}


def a4_paths(synthetic: bool) -> dict:
    """A4's folders, read-only (S4.paths uses S4.RESULTS; tests point both stages at one folder)."""
    P = S4.paths(synthetic)
    sfx = "_synthetic" if synthetic else ""
    return dict(P, a3=os.path.join(RESULTS, "a3" + sfx), dir=os.path.join(RESULTS, "a4" + sfx),
                report=os.path.join(RESULTS, "a4" + sfx, "report.json"))


def code_version() -> str:
    h = hashlib.sha256()
    for rel in ("experiments/agentmem_formats.py", "experiments/agentmem_eval.py", "experiments/stage_a4.py",
                "experiments/stage_a5.py", "experiments/agentmem_rule.py", "turboquant/index.py",
                "turboquant/quant_mse.py"):
        with open(os.path.join(ROOT, rel), "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------------- primitives
def recheck_scored(cand: np.ndarray, s: np.ndarray) -> np.ndarray:
    """V.recheck with the exact scores of the candidates given (descending; ties: lower row; −1 last), first 10."""
    o = np.lexsort((np.where(cand >= 0, cand, np.iinfo(np.int64).max), -s), axis=1)
    return np.take_along_axis(cand, o, axis=1)[:, :V.K]


def distinct5(ctx: V.Context, top: np.ndarray) -> np.ndarray:
    """Distinct attempts among the top 5 (−1 = nothing)."""
    t = top[:, :5]
    a = np.where(t >= 0, ctx.attempt_of_row[np.maximum(t, 0)], -1)
    srt = np.sort(a, axis=1)
    new = np.concatenate([np.ones((len(t), 1), bool), srt[:, 1:] != srt[:, :-1]], axis=1) & (srt >= 0)
    return new.sum(1).astype(np.float32)


def _pad(ids: np.ndarray, L: int) -> np.ndarray:
    if ids.shape[1] >= L:
        return ids[:, :L]
    return np.concatenate([ids, np.full((ids.shape[0], L - ids.shape[1]), -1, ids.dtype)], axis=1)


def evaluate_sweep(ctx: V.Context, built: F.Built, Q, depths=DEPTHS) -> dict:
    """Budget 1 (every memory kept). k = 0: the format's own ranking; k > 0: its top k re-ranked by exact float64
    score. {k: {"repo": (m, M), "whole": (m, M), "recall5": (m,), "div_repo": (m,), "div_whole": (m,)}}."""
    import torch

    m, L = ctx.m, max(max(depths), V.K)
    covered = ctx.minrank[0] < len(ctx.sizes)
    out = {k: {"repo": np.zeros((m, len(V.METRICS)), np.float32), "whole": np.zeros((m, len(V.METRICS)), np.float32),
               "recall5": np.zeros(m, np.float32), "div_repo": np.zeros(m, np.float32),
               "div_whole": np.zeros(m, np.float32)} for k in depths}

    def answer(scope, qids, top):
        s = V.exact64(ctx, qids, top) if max(depths) else None
        for k in depths:
            t = top[:, :V.K] if k == 0 else recheck_scored(top[:, :k], s[:, :k])
            out[k][scope][qids] = V.metrics(ctx, qids, t, covered[qids])
            out[k]["div_" + scope][qids] = distinct5(ctx, t)
            if scope == "whole":
                out[k]["recall5"][qids] = V.recall5(ctx, qids, t)

    for r in np.unique(ctx.q_repo):                                  # within the question's repository (as A4)
        qids = np.flatnonzero(ctx.q_repo == r)
        rows = np.flatnonzero(ctx.mem_repo == r)
        if len(rows) == 0:
            for k in depths:
                for part in ("repo", "div_repo"):
                    out[k][part][qids] = 0
            continue
        for s in range(0, len(qids), V.QUERY_CHUNK):
            qq = qids[s:s + V.QUERY_CHUNK]
            sc = F.block_scores(built, Q[torch.as_tensor(qq, device=Q.device)], rows)
            order = torch.sort(sc, dim=1, descending=True, stable=True).indices[:, :L]
            ids = torch.as_tensor(rows, device=order.device)[order].cpu().numpy().astype(np.int64)
            answer("repo", qq, _pad(ids, L))
    for s in range(0, m, V.QUERY_CHUNK):                             # the whole memory (as A4)
        qq = np.arange(s, min(m, s + V.QUERY_CHUNK))
        ids, _ = F.whole_ranked(built, Q[torch.as_tensor(qq, device=Q.device)])
        answer("whole", qq, _pad(ids[:, :L].cpu().numpy().astype(np.int64), L))
    return out


# ---------------------------------------------------------------------------------- 0 · inputs
def load_a4(synthetic: bool) -> tuple:
    P4 = a4_paths(synthetic)
    rep = read_json(P4["report"], None)
    code = S4.code_version()                       # the A4 code that reads its units here = the code that wrote them
    ok = bool(rep) and rep.get("all_pass") and rep.get("synthetic") == synthetic and (
        synthetic or (rep.get("version") == EXPECTED_A4 and code == EXPECTED_A4))
    detail = ("missing" if not rep else f"report version {rep.get('version')}, A4 code here {code}, all checks passed "
              f"{rep.get('all_pass')}, synthetic {rep.get('synthetic')}")
    return rep, P4, {"check": f"A4's report passes{'' if synthetic else '; report and A4 code are version ' + EXPECTED_A4}",
                     "pass": bool(ok), "detail": detail}


def gather_a4(P4: dict) -> tuple:
    aggs, lines = {}, {}
    for key in MODELS:
        if os.path.exists(os.path.join(P4["dir"], key, "manifest.jsonl")):
            aggs[key], lines[key] = S4.gather(P4, key)
    return aggs, lines


# ---------------------------------------------------------------------------------- 1 · checks before the run
def tables_match(rep4: dict, aggs: dict, ctxs: dict) -> tuple:
    worst, missing = 0.0, []
    for key, tabs in rep4["tables"].items():
        if key not in aggs:
            missing.append(key)
            continue
        rebuilt = S4.model_tables(aggs[key], ctxs[key])
        for f, t in tabs.items():
            if f not in rebuilt:
                missing.append(f"{key}/{f}")
                continue
            for scope in ("repo", "whole"):
                for bn, row in t[scope].items():
                    for mname, v in row.items():
                        worst = max(worst, abs(float(rebuilt[f][scope][bn][mname]) - float(v)))
            worst = max(worst, abs(rebuilt[f]["recall5"] - t["recall5"]))
    ok = not missing and worst <= TABLE_TOL
    return ok, f"largest difference {worst:.1e}" + (f"; missing {missing[:5]}" if missing else "")


def keeps_all_equals_budget1(aggs: dict, lines: dict, ctxs: dict) -> tuple:
    bad, n = [], 0
    for key, agg in aggs.items():
        ctx = ctxs[key]
        for f, a in agg.items():
            if not f.startswith(("tq", "tqc")):
                continue
            T = V.kept_attempts(ctx, lines[key][f][0]["costs"][f])
            for j in range(J1):
                if (T[:, j] == len(ctx.sizes)).all():
                    n += 1
                    for scope in ("repo", "whole"):
                        if not np.array_equal(a[scope][j], a[scope][J1]):
                            bad.append(f"{key}/{f}/{V.BUDGET_NAMES[j]}/{scope}")
    return not bad, f"{n} (format, budget) pairs keep every memory; " + (f"differ: {bad[:4]}" if bad else "all identical")


def prerun_checks(inp: dict, aggs: dict, lines: dict, ctxs: dict, rep4: dict, device, log=print) -> list:
    import torch

    out = list(inp["checks"])

    def add(name, ok, detail):
        out.append({"check": name, "pass": bool(ok), "detail": detail})
        log(f"  [{'PASS' if ok else 'FAIL'}] {name} — {detail}")

    ok, det = tables_match(rep4, aggs, ctxs)
    add("A4's tables rebuilt from its saved units = its report (every format, budget, scope, metric)", ok, det)
    ok, det = keeps_all_equals_budget1(aggs, lines, ctxs)
    add("A4: a TurboQuant format that keeps every memory gives identical answers there and at budget 1", ok, det)
    key = PRIMARY
    e = inp["emb"][key]
    ctx = ctxs[key]
    X = torch.as_tensor(e["X"], device=device)
    Q = torch.as_tensor(e["Q"], device=device)
    rng = np.random.default_rng(5)
    qs = np.sort(rng.choice(ctx.m, size=min(50, ctx.m), replace=False))
    b = F.build(F.Unit("tq", 3, 0), X)
    ids, _ = F.whole_ranked(b, Q[torch.as_tensor(qs, device=device)])
    cand = _pad(ids[:, :max(DEPTHS)].cpu().numpy().astype(np.int64), max(DEPTHS))
    s = V.exact64(ctx, qs, cand)
    mism = sum(int(not np.array_equal(recheck_scored(cand[:, :k], s[:, :k]), V.recheck(ctx, qs, cand[:, :k])))
               for k in DEPTHS[1:])
    add(f"re-check from precomputed exact scores = A4's re-check ({len(qs)} questions × depths {DEPTHS[1:]})",
        mism == 0, f"{mism} depths differ")
    b.release()
    del b, X, Q
    return out


# ---------------------------------------------------------------------------------- 2 · sweep units
def sweep_units(d: int, primary: bool, quick: bool = False) -> list:
    runs = (0,) if quick else (0, 1, 2)
    us = [F.Unit("exact"), F.Unit("tq", 3, 0)]                           # the reproduction check reads these first
    us += [F.Unit("tq", b, r) for b in (3, 1, 2, 4) for r in runs if (b, r) != (3, 0)]
    if primary:
        us += [F.Unit("tq", 4, r, dim=S4._x2_dim(d)) for r in runs]
    return us


def fmt_of(u: F.Unit) -> str:
    return "exact" if u.family == "exact" else f"tq{u.bits}" + (f"@{u.dim}" if u.dim else "")


def unit_fingerprint(inp: dict, key: str, u: F.Unit) -> str:
    blob = json.dumps({"eval": EVAL_VERSION, "depths": DEPTHS, "unit": u.key, "a3": inp["emb"][key]["fingerprint"],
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
    arrs = {f"d{k}__{part}": a for k, r in res.items() for part, a in r.items()}
    tmp = os.path.join(d, f"{u.key}.tmp.npz")
    np.savez_compressed(tmp, **arrs)
    os.replace(tmp, os.path.join(d, f"{u.key}.npz"))
    append_jsonl(os.path.join(P["dir"], key, "manifest.jsonl"), line)


def load_unit(P: dict, key: str, ukey: str) -> dict:
    z = np.load(os.path.join(P["dir"], key, "units", f"{ukey}.npz"))
    out = {}
    for name in z.files:
        k, part = name.split("__")
        out.setdefault(int(k[1:]), {})[part] = z[name]
    return out


def a4_counterparts(u: F.Unit) -> list:
    """(A4 unit key, A4 format, A5 depth) pairs that must agree (§16 check 5)."""
    if u.family == "exact":
        return [("exact-r0", "fp32", 0)]
    if u.dim:
        return [(u.key, f"tq{u.bits}@{u.dim}", 0)]
    out = [(u.key, f"tq{u.bits}", 0)]
    if u.bits in F.RECHECK_BITS:
        out.append((u.key, f"tq{u.bits}+rc", 20))
    return out


def reproduction(P: dict, P4: dict, key: str, ukeys) -> dict:
    """Per (unit, A4 format): share of questions whose metrics (both scopes) and Recall@5 equal A4's budget-1 values,
    and the differences of the means (Hit@5 within the repository, Recall@5)."""
    done4 = S4.units_done(P4, key)
    rows = []
    for ukey in ukeys:
        u = _unit_from_key(ukey)
        mine = load_unit(P, key, ukey)
        for k4, f4, k in a4_counterparts(u):
            if k4 not in done4:
                continue
            a4 = S4.load_unit(P4, key, k4)[f4]
            same = np.ones(len(mine[k]["recall5"]), bool)
            for scope in ("repo", "whole"):
                ref = a4[scope][:, J1]                                    # (O, m, M): every order keeps everything
                same &= (np.abs(mine[k][scope] - ref[0]) <= 1e-6).all(1)
                same &= (np.abs(ref - ref[0:1]) <= 1e-6).all(axis=(0, 2))
            same &= np.abs(mine[k]["recall5"] - a4["recall5"]) <= 1e-6
            rows.append({"unit": ukey, "a4": f4, "depth": k, "share_identical": float(same.mean()),
                         "hit5_diff": float(mine[k]["repo"][:, H].mean() - a4["repo"][0, J1, :, H].mean()),
                         "recall5_diff": float(mine[k]["recall5"].mean() - a4["recall5"].mean())})
    ok = bool(rows) and all(r["share_identical"] >= REPRO_SHARE and abs(r["hit5_diff"]) <= REPRO_MEAN
                            and abs(r["recall5_diff"]) <= REPRO_MEAN for r in rows)
    worst = min(rows, key=lambda r: r["share_identical"]) if rows else None
    detail = (f"{len(rows)} comparisons; lowest share identical {worst['share_identical']:.4f} ({worst['unit']} vs "
              f"{worst['a4']}); largest mean difference {max(max(abs(r['hit5_diff']), abs(r['recall5_diff'])) for r in rows):.1e}"
              if rows else "nothing to compare")
    return {"ok": ok, "rows": rows, "detail": detail}


def _unit_from_key(ukey: str) -> F.Unit:
    base, _, dim = ukey.partition("@")
    fam_bits, run = base.split("-r")
    if fam_bits == "exact":
        return F.Unit("exact", run=int(run), dim=int(dim) if dim else None)
    return F.Unit("tq", int(fam_bits[2:-1]), int(run), dim=int(dim) if dim else None)


def monotone(P: dict, key: str, ukeys) -> tuple:
    bad = 0
    for ukey in ukeys:
        r = load_unit(P, key, ukey)
        ks = sorted(r)
        rec = np.stack([r[k]["recall5"] for k in ks])
        bad += int((np.diff(rec, axis=0) < -1e-9).any(axis=0).sum())
    return bad == 0, f"{bad} (question, unit) pairs where Recall@5 falls as the depth grows"


def run_sweep(inp: dict, key: str, P: dict, P4: dict, device, log=print, quick: bool = False) -> dict:
    import torch

    e = inp["emb"][key]
    d = e["X"].shape[1]
    ctx = S4.context_for(inp, key)
    X = torch.as_tensor(e["X"], device=device)
    Q = torch.as_tensor(e["Q"], device=device)
    V.exact_reference(ctx, X, Q)
    us = sweep_units(d, key == PRIMARY, quick)
    done = units_done(P, key)
    todo = [u for u in us if not (u.key in done and done[u.key]["fingerprint"] == unit_fingerprint(inp, key, u))]
    log(f"{key}: {len(us) - len(todo)} / {len(us)} units saved earlier, {len(todo)} to do")
    early = None
    for i, u in enumerate(us):
        if u in todo:
            t = time.time()
            Qu = F.truncate(Q, u.dim) if u.dim else Q
            b = F.build(u, X)
            res = evaluate_sweep(ctx, b, Qu)
            line = {"unit": u.key, "fingerprint": unit_fingerprint(inp, key, u), "format": fmt_of(u),
                    "build_s": b.seconds, "eval_s": round(time.time() - t - b.seconds, 1), "device": str(device),
                    "when": time.strftime("%Y-%m-%d %H:%M:%S")}
            b.release()
            del b
            if device.type == "cuda":
                torch.cuda.empty_cache()
            save_unit(P, key, u, res, line)
            log(f"  {key} · {u.key} ({i + 1}/{len(us)}): build {line['build_s']:.0f} s, search + re-checks "
                f"{line['eval_s']:.0f} s · Recall@5 " + ", ".join(f"k={k} {res[k]['recall5'].mean():.3f}" for k in DEPTHS))
        if key == PRIMARY and i == 1 and early is None:                   # after exact and TurboQuant 3 b run 0
            rp = reproduction(P, P4, key, [us[0].key, us[1].key])
            early = {"check": f"{key}: the sweep reproduces A4 (exact, TurboQuant 3 b run 0: plain and re-check 20)",
                     "pass": rp["ok"], "detail": rp["detail"]}
            log(f"  [{'PASS' if early['pass'] else 'FAIL'}] {early['check']} — {early['detail']}")
            if not early["pass"]:
                return {"early": early, "stopped": True}
    return {"early": early, "stopped": False, "units": [u.key for u in us]}


# ---------------------------------------------------------------------------------- 3 · report
def gather_sweep(P: dict, key: str, units: list) -> dict:
    """format → depth → part → per-question mean over runs."""
    acc = {}
    for ukey in units:
        u = _unit_from_key(ukey)
        r = load_unit(P, key, ukey)
        for k, parts in r.items():
            for part, a in parts.items():
                acc.setdefault(fmt_of(u), {}).setdefault(k, {}).setdefault(part, []).append(a)
    return {f: {k: {p: np.mean(v, axis=0) for p, v in parts.items()} | {"runs": len(parts["recall5"])}
                for k, parts in byk.items()} for f, byk in acc.items()}


def choose_depths(sweeps: dict) -> dict:
    """k(b): smallest depth with mean Recall@5 ≥ target on every model (E1 alone for the Matryoshka format)."""
    out = {}
    fmts = sorted({f for s in sweeps.values() for f in s if f != "exact"})
    for f in fmts:
        models = [k for k in sweeps if f in sweeps[k]]
        pick, flagged = None, False
        for k in DEPTHS[1:]:
            if all(float(sweeps[m][f][k]["recall5"].mean()) >= RECALL_TARGET for m in models):
                pick = k
                break
        if pick is None:
            pick, flagged = DEPTHS[-1], True
        out[f] = {"depth": pick, "reached": not flagged, "models": models,
                  "recall5": {m: {k: float(sweeps[m][f][k]["recall5"].mean()) for k in DEPTHS} for m in models}}
    return out


def rule_vectors(key: str, ctx: V.Context, d: int, agg4: dict, sweep: dict, depth_of: dict) -> list:
    """The rule's pick and per-question Hit@5 (within the repository) at each of A4's budgets."""
    depths = {b: depth_of[f"tq{b}"]["depth"] for b in (1, 2, 3, 4) if f"tq{b}" in depth_of}
    out = []
    for j, (B, bn) in enumerate(zip(V.BUDGETS, V.BUDGET_NAMES)):
        pick = R.choose_format(ctx.n, d, B * ctx.total_bytes, disk_copy=True, depths=depths or None)
        if pick["case"] == "fp16":
            v, src, r5 = agg4["fp16"]["repo"][j][:, H], "A4 fp16", 1.0
        elif pick["case"] == "tq" and pick["format"] in sweep:
            k = pick["recheck"]
            v, src = sweep[pick["format"]][k]["repo"][:, H], f"sweep {pick['format']} re-check {k}"
            r5 = float(sweep[pick["format"]][k]["recall5"].mean())
        else:
            v, src, r5 = agg4[pick["format"]]["repo"][j][:, H], f"A4 {pick['format']} (no re-check)", None
        out.append({"budget": bn, "pick": pick, "source": src, "hit5": v, "recall5": r5})
    return out


def split_half(cands: dict, rule: np.ndarray, mask: np.ndarray, seed: int = SPLIT_SEED, n: int = SPLITS) -> dict:
    names = list(cands)
    M = np.stack([cands[f][mask] for f in names] + [rule[mask]]).astype(np.float64)    # (F+1, q)
    q = M.shape[1]
    rng = np.random.default_rng(seed)
    regs = np.empty(n)
    for s in range(n):
        perm = rng.permutation(q)
        A, Bh = perm[:q // 2], perm[q // 2:]
        best = int(np.argmax(M[:, A].mean(1)))
        regs[s] = M[best, Bh].mean() - M[-1, Bh].mean()
    lo, hi = np.quantile(regs, [0.025, 0.975])
    return {"mean": float(regs.mean()), "lo": float(lo), "hi": float(hi), "splits": n}


def bootstrap_gap(dh: np.ndarray, grp: np.ndarray, mask: np.ndarray, seed: int = 7, n_boot: int = V.BOOT) -> dict:
    """Mean of dh where grp minus where not grp, over the masked questions, with a paired bootstrap interval."""
    x, g = dh[mask].astype(np.float64), grp[mask]
    if g.all() or not g.any():
        return {"diff": float("nan"), "lo": float("nan"), "hi": float("nan"), "n_group": int(g.sum()), "n": int(len(x))}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    gi, xi = g[idx], x[idx]
    with np.errstate(invalid="ignore", divide="ignore"):
        gaps = (xi * gi).sum(1) / gi.sum(1) - (xi * ~gi).sum(1) / (~gi).sum(1)
    gaps = gaps[np.isfinite(gaps)]
    lo, hi = np.quantile(gaps, [0.025, 0.975])
    return {"diff": float(x[g].mean() - x[~g].mean()), "lo": float(lo), "hi": float(hi), "n_group": int(g.sum()),
            "n": int(len(x))}


def analyse(aggs4: dict, sweeps: dict, ctxs: dict, dims: dict) -> dict:
    """§16 A, B, C from A4's per-question results and the sweep."""
    depth_of = choose_depths(sweeps)
    out = {"depths": depth_of, "rule": {}, "split_half": {}, "exact_vs_compressed": {}, "sweep": {}, "diagnostic": {},
           "matryoshka": None}
    for key in sweeps:
        if key not in aggs4:
            continue
        ctx, agg, sw = ctxs[key], aggs4[key], sweeps[key]
        mask = V.label_mask(ctx)
        frag = (ctx.n_rel >= 1) & (ctx.n_rel <= 5)
        rv = rule_vectors(key, ctx, dims[key], agg, sw, depth_of)
        base = [f for f in agg if "@" not in f]
        rows = []
        for j, r in enumerate(rv):
            per = {f: agg[f]["repo"][j][:, H] for f in base}
            best = max(base, key=lambda f: V.mean_of(per[f], mask))
            row = {"budget": r["budget"], "pick": r["pick"], "source": r["source"], "recall5": r["recall5"],
                   "hit5": V.mean_of(r["hit5"], mask), "best": best, "best_hit5": V.mean_of(per[best], mask),
                   "fp16_hit5": V.mean_of(per["fp16"], mask) if "fp16" in per else None,
                   "int8_hit5": V.mean_of(per["int8"], mask) if "int8" in per else None}
            for name, f in (("fp16", "fp16"), ("int8", "int8"), ("best", best)):
                if f in per:
                    row[f"vs_{name}"] = V.bootstrap_diff(r["hit5"], per[f], mask)
                    row[f"fragile_vs_{name}"] = V.bootstrap_diff(r["hit5"], per[f], frag) if frag.any() else None
            row["fragile_hit5"] = V.mean_of(r["hit5"], frag) if frag.any() else None
            rows.append(row)
            out["split_half"].setdefault(key, {})[r["budget"]] = split_half(per, r["hit5"], mask)
        out["rule"][key] = rows
        # exact vs compressed at budget 1
        evc = {}
        for f in ("tq1", "tq2", "tq3", "tq4", "binary", "int8"):
            if f in agg and "fp32" in agg:
                evc[f"{f} − fp32"] = V.bootstrap_diff(agg[f]["repo"][J1][:, H], agg["fp32"]["repo"][J1][:, H], mask)
        for b in (2, 3):
            if f"tq{b}+rc" in agg and f"tq{b}" in agg:
                evc[f"tq{b}+rc − tq{b}"] = V.bootstrap_diff(agg[f"tq{b}+rc"]["repo"][J1][:, H],
                                                            agg[f"tq{b}"]["repo"][J1][:, H], mask)
        tqs = [evc.get(f"tq{b} − fp32") for b in (1, 2, 3, 4)]
        evc["reading"] = ("compressed search finds useful fixes more often than exact search"
                          if all(t is not None for t in tqs) and all(t["diff"] > 0 for t in tqs)
                          and sum(t["lo"] > 0 for t in tqs) >= 2 else "no difference shown")
        out["exact_vs_compressed"][key] = evc
        # sweep table
        ex = sw.get("exact", {}).get(0)
        tab = {}
        for f, byk in sw.items():
            if f == "exact":
                continue
            tab[f] = {}
            for k in DEPTHS:
                a = byk[k]
                tab[f][k] = {"recall5": float(a["recall5"].mean()), "hit5": V.mean_of(a["repo"][:, H], mask),
                             "hit5_whole": V.mean_of(a["whole"][:, H], mask),
                             "distinct5": V.mean_of(a["div_repo"], mask), "runs": a["runs"]}
                if ex is not None:
                    tab[f][k]["vs_exact"] = V.bootstrap_diff(a["repo"][:, H], ex["repo"][:, H], mask)
        if ex is not None:
            tab["exact"] = {0: {"recall5": float(ex["recall5"].mean()), "hit5": V.mean_of(ex["repo"][:, H], mask),
                                "hit5_whole": V.mean_of(ex["whole"][:, H], mask),
                                "distinct5": V.mean_of(ex["div_repo"], mask), "runs": ex["runs"]}}
        out["sweep"][key] = tab
        # diagnostic (§16 C)
        if ex is not None:
            dg, support = {}, 0
            for b in (1, 2, 3, 4):
                f = f"tq{b}"
                if f not in sw:
                    continue
                ddiv = sw[f][0]["div_repo"] - ex["div_repo"]
                dh = sw[f][0]["repo"][:, H] - ex["repo"][:, H]
                a_ = V.bootstrap_mean(ddiv, mask)
                g_ = bootstrap_gap(dh, ddiv > 0, mask)
                dg[f] = {"distinct_diff": a_, "hit5_gap": g_, "hit5_diff": V.bootstrap_diff(sw[f][0]["repo"][:, H],
                                                                                         ex["repo"][:, H], mask)}
                support += int(a_["lo"] > 0 and np.isfinite(g_["lo"]) and g_["lo"] > 0)
            dg["exact_top5_from_at_most_2_attempts"] = V.mean_of((ex["div_repo"] <= 2).astype(np.float32), mask)
            dg["reading"] = "supported" if support >= 3 else "not supported"
            out["diagnostic"][key] = dg
    # Matryoshka option (E1, equal bytes, both re-checked)
    if PRIMARY in sweeps:
        sw = sweeps[PRIMARY]
        mf = next((f for f in sw if f.startswith("tq4@")), None)
        if mf and "tq2" in sw and mf in depth_of and "tq2" in depth_of:
            mask = V.label_mask(ctxs[PRIMARY])
            k_m, k_2 = depth_of[mf]["depth"], depth_of["tq2"]["depth"]
            dd = V.bootstrap_diff(sw[mf][k_m]["repo"][:, H], sw["tq2"][k_2]["repo"][:, H], mask)
            out["matryoshka"] = {"format": mf, "depth": k_m, "vs": f"tq2 re-check {k_2}", **dd, "keep": dd["lo"] > 0}
    return out


def _at(d: dict, k):
    """d[k] for int depth keys, or d[str(k)] after a JSON round trip."""
    return d[k] if k in d else d[str(k)]


def make_figures(an: dict, name: str, return_fig: bool = False):
    """Top: Hit@5 within the repository by budget — the rule, fp16, 8-bit and the best A4 format at each budget (one
    panel per model). Bottom: Recall@5 vs exact by re-check depth, one line per TurboQuant width."""
    from .plotting import plt

    keys = [k for k in MODELS if k in an["rule"]]
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False})
    fig, ax = plt.subplots(2, max(1, len(keys)), figsize=(7.2, 5.6), squeeze=False)
    x = np.arange(len(V.BUDGET_NAMES))
    lines = [("rule", "rule", "#1a1a1a", "-", "o", 2.0), ("fp16", "fp16", "#f47230", "--", "s", 1.3),
             ("int8", "8-bit scalar", "#00b894", "-.", "^", 1.3), ("best", "best A4 format (hindsight)", "#8a8a8a", ":", "x", 1.3)]
    for c, key in enumerate(keys):
        a_ = ax[0, c]
        rows = an["rule"][key]
        for k, lab, col, ls, mk, lw in lines:
            field = {"rule": "hit5", "best": "best_hit5", "fp16": "fp16_hit5", "int8": "int8_hit5"}[k]
            y = [np.nan if r.get(field) is None else r[field] for r in rows]
            a_.plot(x, y, color=col, ls=ls, marker=mk, ms=4, lw=lw, label=lab)
        a_.set_xticks(x, V.BUDGET_NAMES)
        a_.set_xlabel("RAM budget (fraction of fp32 for all memories)")
        a_.set_ylabel("Hit@5 within the repository")
        a_.set_title(f"{key}: the rule against fixed formats", loc="left")
        a_.margins(x=0.04, y=0.08)
        if c == 0:
            a_.legend(loc="lower right")
        b_ = ax[1, c]
        tab = an["sweep"][key]
        xs = np.arange(len(DEPTHS))
        ramp = {"tq1": ("#4292c6", "o"), "tq2": ("#2171b5", "s"), "tq3": ("#08519c", "^"), "tq4": ("#08306b", "D")}
        for f in sorted(tab):
            if f == "exact":
                continue
            col, mk = ramp.get(f, ("#6a4ce2", "v"))
            y = [_at(tab[f], k)["recall5"] for k in DEPTHS]
            lab = f"TurboQuant {f[2]} b" + (f", {f.split('@')[1]} dims" if "@" in f else "")
            b_.plot(xs, y, color=col, marker=mk, ms=4, lw=1.4, label=lab, ls="--" if "@" in f else "-")
        b_.axhline(RECALL_TARGET, color="#6b6b6b", lw=0.8, ls=":")
        b_.text(0, RECALL_TARGET + 0.003, f"target {RECALL_TARGET}", ha="left", va="bottom", fontsize=7,
                color="#6b6b6b")
        b_.set_xticks(xs, ["none"] + [str(k) for k in DEPTHS[1:]])
        b_.set_xlabel("candidates re-checked against the float16 copy")
        b_.set_ylabel("Recall@5 vs exact search")
        b_.set_title(f"{key}: faithfulness by re-check depth", loc="left")
        b_.margins(x=0.04, y=0.06)
    h, lab = ax[1, 0].get_legend_handles_labels()                     # one key for the bottom row, under it
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(h, lab, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    os.makedirs(FIGS, exist_ok=True)
    out = os.path.join(FIGS, f"{name}_rule.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    if return_fig:
        return fig, out
    plt.close(fig)
    return [os.path.relpath(out, ROOT)]


def save_per_question(path: str, aggs4: dict, sweeps: dict, ctxs: dict, an: dict) -> None:
    arrs = {}
    for key in sweeps:
        ctx = ctxs[key]
        arrs[f"{key}/mask_L1"] = V.label_mask(ctx)
        arrs[f"{key}/n_rel"] = ctx.n_rel
        for f, a in aggs4.get(key, {}).items():
            arrs[f"{key}/a4/{f}/hit5_repo"] = a["repo"][:, :, H].astype(np.float32)          # (B, m)
            arrs[f"{key}/a4/{f}/recall5"] = a["recall5"].astype(np.float32)
        for f, byk in sweeps[key].items():
            for k, parts in byk.items():
                for p in ("recall5", "div_repo", "div_whole"):
                    arrs[f"{key}/sweep/{f}/d{k}/{p}"] = parts[p].astype(np.float32)
                arrs[f"{key}/sweep/{f}/d{k}/hit5_repo"] = parts["repo"][:, H].astype(np.float32)
                arrs[f"{key}/sweep/{f}/d{k}/hit5_whole"] = parts["whole"][:, H].astype(np.float32)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **arrs)
    os.replace(tmp, path)


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return None
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o


def print_report(rep: dict) -> None:
    an = rep["analysis"]
    print("\n================ A5 · the deployment rule (exploratory, §16) ================")
    print("\nRe-check depth k(b): smallest depth with Recall@5 ≥ %.2f on every model" % RECALL_TARGET)
    for f, v in an["depths"].items():
        print(f"  {f:<10} k = {v['depth']}{'' if v['reached'] else '  (target not reached — deepest used)'}  · "
              + "; ".join(f"{m}: " + ", ".join(f"{k}→{r:.4f}" for k, r in v["recall5"][m].items()) for m in v["models"]))
    for key, rows in an["rule"].items():
        print(f"\n{key} — the rule at A4's budgets (Hit@5 within the repository, L1):")
        for r in rows:
            def iv(x):
                return f"{x['diff']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}]" if x else "—"
            sh = an["split_half"][key][r["budget"]]
            print(f"  {r['budget']:>5}: {r['pick']['format']:<8} (re-check {r['pick']['recheck']}, keeps all "
                  f"{r['pick']['keeps_all']}) Hit@5 {r['hit5']:.4f} · − fp16 {iv(r.get('vs_fp16'))} · − int8 "
                  f"{iv(r.get('vs_int8'))} · − best ({r['best']}) {iv(r.get('vs_best'))} · held-out regret "
                  f"{sh['mean']:+.4f} [{sh['lo']:+.4f}, {sh['hi']:+.4f}]")
    for key, evc in an["exact_vs_compressed"].items():
        print(f"\n{key} — exact vs compressed at budget 1: {evc['reading']}")
        for name, v in evc.items():
            if name != "reading":
                print(f"  {name:<16} {v['diff']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]")
    for key, dg in an["diagnostic"].items():
        print(f"\n{key} — diagnostic (distinct attempts in the top 5): {dg['reading']}; exact's top 5 from ≤ 2 attempts "
              f"for {dg['exact_top5_from_at_most_2_attempts']:.3f} of questions")
        for f, v in dg.items():
            if isinstance(v, dict):
                a, g = v["distinct_diff"], v["hit5_gap"]
                print(f"  {f}: distinct − exact {a['diff']:+.3f} [{a['lo']:+.3f}, {a['hi']:+.3f}] · ΔHit@5 more-diverse "
                      f"− rest {g['diff']:+.4f} [{g['lo']:+.4f}, {g['hi']:+.4f}] (n {g['n_group']} / {g['n']})")
    if an.get("matryoshka"):
        m = an["matryoshka"]
        print(f"\nMatryoshka option ({m['format']} re-check {m['depth']} − {m['vs']}): {m['diff']:+.4f} "
              f"[{m['lo']:+.4f}, {m['hi']:+.4f}] → {'kept' if m['keep'] else 'dropped'}")
    print("\nChecks:")
    for ch in rep["checks"]:
        print(f"  [{'PASS' if ch['pass'] else 'FAIL'}] {ch['check']} — {ch['detail']}")
    print("\nALL CHECKS PASS" if rep["all_pass"] else "\nSOME CHECKS FAILED")


# ---------------------------------------------------------------------------------- the stage
def run(synthetic: bool = False, log=print, quick: bool = False) -> int:
    with RunLock(f"tq_a5_{os.getuid() if hasattr(os, 'getuid') else 0}"):
        return _run(synthetic, log, quick)


def _run(synthetic: bool, log, quick: bool = False) -> int:
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.time()
    P = paths(synthetic)
    os.makedirs(P["dir"], exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and not synthetic:
        raise SystemExit("A5 needs a GPU runtime (T4, L4 or A100) — the sweep searches 617,892 memories × 2 models.")
    rep4, P4, c_a4 = load_a4(synthetic)
    log(f"0 · A4: [{'PASS' if c_a4['pass'] else 'FAIL'}] {c_a4['check']} — {c_a4['detail']}")
    if not c_a4["pass"]:
        log("\nSOME CHECKS FAILED — A5 needs A4's passed report (run A4 to the end in this project folder).")
        return 1
    saved = S4.RESULTS, S4.FIGS
    try:                                                              # A3's inputs from this stage's results folder
        S4.RESULTS, S4.FIGS = RESULTS, FIGS
        inp = S4.load_inputs(synthetic, log)
    finally:
        S4.RESULTS, S4.FIGS = saved
    ctxs = {key: S4.context_for(inp, key) for key in MODELS}
    aggs4, lines4 = gather_a4(P4)
    vers = code_version()
    ck = read_json(P["checks"], None)
    if ck and ck.get("version") == vers and ck.get("a3") == inp["a3_version"] and ck.get("a4") == rep4["version"]:
        checks = ck["checks"]
        log("1 · checks before the run: passed earlier for this code and these inputs (kept)")
    else:
        log("1 · checks before the run …")
        checks = [c_a4] + prerun_checks(inp, aggs4, lines4, ctxs, rep4, device, log)
        write_json_atomic(P["checks"], {"version": vers, "a3": inp["a3_version"], "a4": rep4["version"],
                                        "checks": checks}, indent=1)
    if not all(c["pass"] for c in checks):
        log("\nSOME CHECKS FAILED (before the run) — no A5 number is computed.")
        return 1
    sweeps, units, post = {}, {}, []
    for key in MODELS:
        log(f"\n2 · {key} …")
        r = run_sweep(inp, key, P, P4, device, log, quick)
        if r.get("early"):
            post.append(r["early"])
        if r.get("stopped"):
            log("\nSOME CHECKS FAILED — the sweep does not reproduce A4; A5 stops before computing anything else.")
            return 1
        units[key] = r["units"]
        sweeps[key] = gather_sweep(P, key, r["units"])
    for key in MODELS:
        rp = reproduction(P, P4, key, units[key])
        post.append({"check": f"{key}: the sweep reproduces A4 for every unit (plain, re-check 20 at 2 and 3 bits, exact)",
                     "pass": rp["ok"], "detail": rp["detail"]})
        ok, det = monotone(P, key, units[key])
        post.append({"check": f"{key}: Recall@5 never falls as the re-check depth grows", "pass": ok, "detail": det})
    dims = {key: inp["emb"][key]["X"].shape[1] for key in MODELS}
    an = analyse(aggs4, sweeps, ctxs, dims)
    checks_all = checks + post
    rep = {"analysis": _jsonable(an), "checks": checks_all, "all_pass": all(c["pass"] for c in checks_all),
           "synthetic": synthetic, "version": vers, "a4_version": rep4["version"], "units": units,
           "depth_grid": list(DEPTHS), "recall_target": RECALL_TARGET, "seconds": round(time.time() - t0, 1)}
    rep["figures"] = make_figures(an, P["fig"])
    save_per_question(P["perq"], aggs4, sweeps, ctxs, an)
    write_json_atomic(P["report"], rep, indent=1, default=str)
    print_report(rep)
    return 0 if rep["all_pass"] else 1


def status(synthetic: bool = False) -> dict:
    P = paths(synthetic)
    out = {"checks": None, "models": {}, "report": "to do"}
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
    print(f"A5 · checks before the run: {s['checks'] or '—'}")
    for k, n in s["models"].items():
        print(f"  {k}: {n} sweep units saved")
    print(f"  report: {s['report']}")


def progress_count(synthetic: bool = False) -> int:
    s = status(synthetic)
    return int(s["checks"] is not None) + sum(s["models"].values()) + int(s["report"] != "to do")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    syn = "--synthetic" in argv
    if "--status" in argv:
        print_status(status(syn))
        return 0
    return run(syn)


if __name__ == "__main__":
    sys.exit(main())
