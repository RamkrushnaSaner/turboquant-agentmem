"""AgentMem Phase 3 · C2 — one memory per task and forgetting, in the real store (protocol docs/AGENTMEM_P3_PROTOCOL.md §2).

    python -m experiments.stage_c2               # real run (a CUDA GPU; reads A3–C1, never changes them)
    python -m experiments.stage_c2 --synthetic   # offline pipeline check on A3–C1's synthetic outputs (NOT a result)
    python -m experiments.stage_c2 --status

Steps, each saved when done under results/c2/ (a restart repeats at most the step it was in; a store lost with the
runtime is filled again):
  per model: build (every memory, 20 batches, 1/16 of fp32) → tune-ref (exact answers of the tuning questions) →
  tune-4 … tune-1 (the store at each width, six depths);
  the choice of the depths, before any new question is searched;
  per model: f32, f64 (filled in 20 batches under 1/32 and 1/64 of fp32, forgetting) → fold-0 … fold-9 (the new
  questions: exact references, `full` at four widths, `f32`, `f64`) → reopen; Qwen3 only: latency;
  the kill loop with forgetting, the crash-injection unit tests, the report, the per-question file.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np

from agentmem import rule as AR
from turboquant import cpu_search as CS
from turboquant import fastsearch as FS

from . import agentmem_data as D
from . import agentmem_exact as EX
from . import agentmem_forget as G
from . import b2_killloop as KL
from . import stage_a4 as S4
from . import stage_b1 as B1
from . import stage_b2 as B2
from . import stage_c1 as C1
from .checkpoint import RunLock, read_json, write_json_atomic

ROOT = S4.ROOT
RESULTS = os.path.join(ROOT, "results")
MODELS, PRIMARY = S4.MODELS, S4.PRIMARY
EXPECTED_A4, EXPECTED_C1 = B2.EXPECTED_A4, "d5afe0762585d5ea"
EVAL_VERSION = "c2-eval-1"
K = 5
WIDTHS = (4, 3, 2, 1)
MULTIPLES = (1, 2, 4, 8, 16, 32)                         # depths tried, × the plain search's k(b)
TUNE_RECALL, RECALL_MIN, HIT_TOL = 0.995, 0.99, 0.005
SMALL = {"f32": 1 / 32, "f64": 1 / 64}                   # stores that must forget: share of fp32
FRACTIONS = {"1/4": 1 / 4, "1/8": 1 / 8, "1/16": 1 / 16, "1/32": 1 / 32}
RIVALS = {"1/16": {"ours": "full-1", "8-bit": "1/4", "float16": "1/8"},
          "1/32": {"ours": "f32", "8-bit": "1/8", "float16": "1/16"},
          "1/64": {"ours": "f64", "8-bit": "1/16", "float16": "1/32"}}      # RAM → the store, what the others can keep
GAIN = 0.02
REPRO_SHARE, REPRO_MEAN = 0.995, 1e-3
SAME_CODES = 0.9999
PLAIN_SHARE = 0.995
N_REOPEN = 200
LATENCY_MS = 10.0
KILL = {"batch": 1000, "n_batches": 64, "n_kills": 20, "max_delay": 1.5, "holds": 0.4}
MEAS = ("hit5", "hit5_L2", "hit5_L3", "useful_attempts", "attempts")
COLS = [G.MEASURES.index(x) for x in MEAS]
LABEL = {"hit5": "L1", "hit5_L2": "L2", "hit5_L3": "L3"}
STORES = tuple(f"full-{b}" for b in WIDTHS) + tuple(SMALL)


class StoreChanged(Exception):
    """A store filled again differs from the one the saved steps measured (say, another GPU rounds differently)."""

    def __init__(self, model, name: str):
        super().__init__(f"{model.key}: the store {name} differs from the one measured before")
        self.model = model


def paths(synthetic: bool) -> dict:
    sfx = "_synthetic" if synthetic else ""
    d = os.path.join(RESULTS, "c2" + sfx)
    return {"dir": d, "b2": os.path.join(RESULTS, "b2" + sfx), "report": os.path.join(d, "report.json"),
            "choice": os.path.join(d, "choice.json"), "per_question": os.path.join(d, "per_question.npz"),
            "stores": os.environ.get("TQ_C2_STORE_DIR", os.path.join("/tmp", "tq_c2_stores" + sfx))}


def c1_paths(synthetic: bool) -> dict:
    saved = C1.RESULTS
    try:
        C1.RESULTS = RESULTS
        return C1.paths(synthetic)
    finally:
        C1.RESULTS = saved


def code_version() -> str:
    h = hashlib.sha256()
    for rel in ("agentmem/store.py", "agentmem/rule.py", "turboquant/cpu_search.c", "turboquant/cpu_search.py",
                "turboquant/fastsearch.py", "turboquant/quant_mse.py", "experiments/stage_c2.py",
                "experiments/agentmem_exact.py", "experiments/b2_killloop.py", "experiments/agentmem_forget.py",
                "experiments/stage_c1.py"):
        with open(os.path.join(ROOT, rel), "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


def steps_of(key: str, n_folds: int) -> list:
    return (["build", "tune-ref"] + [f"tune-{b}" for b in WIDTHS] + list(SMALL) + [f"fold-{k}" for k in range(n_folds)]
            + ["reopen"] + (["latency"] if key == PRIMARY else []))


def depths(b: int) -> list:
    return [AR.RECHECK_DEPTH[b] * x for x in MULTIPLES]


def budgets(n: int, d: int, synthetic: bool) -> dict:
    """RAM budgets in bytes. Generated data is small, so the d × d rotation weighs more: there the budgets are the ones
    at which the rule does what it does on the real data (said in the report)."""
    out = {"full": n * d * 4 / 16, **{a: n * d * 4 * f for a, f in SMALL.items()}, "scaled": False}
    if AR.choose(n, d, out["full"])["bits"] != 1 or any(not 0 < AR.capacity(d, out[a]) < n for a in SMALL):
        if not synthetic:
            raise RuntimeError("the budgets do not lead to the widths the protocol names")
        out.update(full=float(AR.tq_bytes(n, d, 1)), f32=float(AR.tq_bytes(int(0.866 * n), d, 1)),
                   f64=float(AR.tq_bytes(int(0.409 * n), d, 1)), scaled=True)
    return out


# ---------------------------------------------------------------------------------- the stores
def fill(path: str, data: dict, budget: float, device, when_full: str = "refuse", batches=None, log=print) -> tuple:
    """A store filled in 20 batches (or the given ones) with A4's run-0 quantizer. Every `add` is checked against its
    budget."""
    from agentmem.store import MemoryStore

    shutil.rmtree(path, ignore_errors=True)
    s = MemoryStore.create(path, data["X"].shape[1], budget, seed=data["seed"], device=device, when_full=when_full)
    adds = []
    for lo, hi in batches or B2.batches(data["X"].shape[0]):
        t = time.perf_counter()
        s.add(data["X"][lo:hi], data["repo"][lo:hi], tasks=data["task"][lo:hi], meta=data["meta"][lo:hi])
        st = s.stats()
        adds.append({"added": hi, "held": s.n, "seconds": round(time.perf_counter() - t, 3), "mode": s.mode, "bits": s.bits,
                     "within_budget": st["ram_bytes_rule"] <= budget, "ids_sha": ids_sha(s.ids(True))})
    st = s.stats()
    log(f"    filled: {s.n:,} of {st['memories'] + st['forgotten']:,} memories held at {s.bits} bit(s) in "
        f"{sum(a['seconds'] for a in adds):.0f} s, {st['ram_bytes_rule'] / 1e6:.1f} of {budget / 1e6:.1f} MB")
    return s, {"adds": adds, "stats": st, "budget": budget, "store_fp": B2.content_fp(s),
               "add_seconds": round(sum(a["seconds"] for a in adds), 2), "slowest_add_s": max(a["seconds"] for a in adds)}


def ids_sha(ids: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(ids, np.int64).tobytes()).hexdigest()[:16]


def clone(src: str, dst: str) -> str:
    """The same store in another folder. Its files are never changed in place, so they are shared (hard links)."""
    shutil.rmtree(dst, ignore_errors=True)
    for root, _, files in os.walk(src):
        there = os.path.join(dst, os.path.relpath(root, src))
        os.makedirs(there, exist_ok=True)
        for f in files:
            if f == "LOCK":
                continue
            try:
                os.link(os.path.join(root, f), os.path.join(there, f))
            except OSError:
                shutil.copy2(os.path.join(root, f), os.path.join(there, f))
    return dst


def lists(store, Q: np.ndarray, q_repo, qids: np.ndarray, distinct: bool, recheck: int | None, k: int = K) -> np.ndarray:
    """(len(qids), k) memory ids (A3's row numbers), −1 = none. q_repo: a repository name per question (None: search the
    whole memory). B1's kernels on the store's device."""
    out = np.full((len(qids), k), -1, np.int64)
    scopes = [(None, np.arange(len(qids)))] if q_repo is None else \
        [(r, np.flatnonzero(q_repo[qids] == r)) for r in sorted(set(q_repo[qids]))]
    for r, at in scopes:
        for s in range(0, len(at), B2.CHUNK):
            i = at[s:s + B2.CHUNK]
            out[i] = store.search(Q[qids[i]], k=k, repo=r, recheck=recheck, engine="fastsearch", distinct=distinct).ids
    return out


# ---------------------------------------------------------------------------------- the choice of the depths
def choose_depths(tune: dict) -> dict:
    """tune: {model: {width: {depth: {"repo": recall, "whole": recall}}}} → per width the smallest depth with Recall@5
    ≥ TUNE_RECALL everywhere (none: the largest)."""
    out = {}
    for b in WIDTHS:
        worst = {k: min(v for t in tune.values() for v in t[b][k].values()) for k in depths(b)}
        good = [k for k in depths(b) if worst[k] >= TUNE_RECALL]
        out[b] = {"depth": good[0] if good else depths(b)[-1], "reached": bool(good), "worst_recall": worst}
    return out


# ---------------------------------------------------------------------------------- measures
def measure(judge: G.Judge, qids: np.ndarray, top: np.ndarray, attempt: np.ndarray) -> np.ndarray:
    return judge.measure(qids, top, np.zeros(top.shape, np.int64), attempt)[:, COLS]


def repeats(top: np.ndarray, task: np.ndarray) -> int:
    """Questions whose list holds two memories of one task."""
    t = np.sort(np.where(top >= 0, task[np.maximum(top, 0)], -1 - np.arange(top.shape[1])), axis=1)
    return int((t[:, 1:] == t[:, :-1]).any(1).sum())


def mean(v, mask) -> float:
    return C1.mean(v, mask)


# ---------------------------------------------------------------------------------- one model
class Model:
    """The data, saved steps and stores of one model."""

    def __init__(self, P: dict, C: dict, inp: dict, key: str, Qnew: np.ndarray, of_memory: dict, fp: str,
                 synthetic: bool, device, log):
        self.P, self.C, self.key, self.fp, self.synthetic, self.device, self.log = P, C, key, fp, synthetic, device, log
        e = inp["emb"][key]
        self.X, self.Qold, self.Qnew = e["X"], e["Q"], Qnew
        self.n, self.d = self.X.shape
        self.data = {"X": self.X, "seed": B2.F.derive_seed(B2.F.BASE_SEED, "a4-tq-0"), **of_memory}
        self.old_repo = np.asarray(inp["q_repo"], dtype=object)
        self.new_repo = np.asarray(C["mem"].repos, dtype=object)[C["q_repo"]]
        self.budget = budgets(self.n, self.d, synthetic)
        self.done = B2.load_steps(P, key, fp)
        self.stores: set = set()                                        # on the runtime's disk and known to be right

    # ---- steps
    def step(self, name: str, fn):
        if name in self.done:
            return self.done[name]
        self.log(f"  {self.key} · {name} …")
        t = time.time()
        res = fn()
        res["seconds_step"] = round(time.time() - t, 1)
        B2.save_step(self.P, self.key, name, res, self.fp)
        self.done[name] = read_json(B2.steps_path(self.P, self.key), {})[name]
        return self.done[name]

    def forget_steps(self):
        """Every saved step of this model is dropped (its stores can no longer be reproduced)."""
        self.close()
        shutil.rmtree(os.path.join(self.P["stores"], self.key), ignore_errors=True)
        write_json_atomic(B2.steps_path(self.P, self.key), {}, indent=1)
        if os.path.exists(self.P["choice"]):
            os.remove(self.P["choice"])

    # ---- stores on the runtime's disk
    def path(self, name: str) -> str:
        return os.path.join(self.P["stores"], self.key, name)

    def base(self, name: str) -> str:
        """The folder of a filled store ("full", "f32", "f64"), filled again if the runtime lost it."""
        from agentmem.store import MemoryStore

        p = self.path(name)
        if name in self.stores:                                         # filled or checked by this process
            return p
        want = self.done["build" if name == "full" else name]["store_fp"]
        try:
            s = MemoryStore.open(p, device=self.device, verify="full")
            ok = B2.content_fp(s) == want
            s.close()
        except Exception:                                               # noqa: BLE001 — filled again below
            ok = False
        if not ok:
            self.log(f"  {self.key}: filling the store {name} again (the runtime lost it)")
            s, info = fill(p, self.data, self.budget[name], self.device, "refuse" if name == "full" else "forget",
                           log=lambda *a: None)
            s.close()
            if info["store_fp"] != want:
                raise StoreChanged(self, name)
        self.stores.add(name)
        return p

    def open(self, name: str, without=None):
        """A store of its own for one measurement: `full-b` (every memory at b bits), `f32` or `f64`; the memories
        `without` deleted."""
        from agentmem.store import MemoryStore

        kind, _, b = name.partition("-")
        s = MemoryStore.open(clone(self.base(kind), self.path("work")), device=self.device, verify="none")
        if b and int(b) != s.bits:
            s.set_budget(AR.tq_bytes(self.n, self.d, int(b)))
        if without is not None:
            s.delete(without)
        if self.device.type != "cuda":
            s.gpu_config = {"backend": "torch"}
        return s

    def close(self):
        self.stores = set()
        shutil.rmtree(self.path("work"), ignore_errors=True)

    # ---- the steps
    def do_build(self):
        s, info = fill(self.path("full"), self.data, self.budget["full"], self.device, log=self.log)
        info["rule_ok"] = (s.n, s.mode, s.bits) == (self.n, "tq", 1)
        info["scaled"] = self.budget["scaled"]
        s.close()
        self.stores.add("full")
        return info

    def do_tune_ref(self):
        mem, everything = self.C["mem"], {"all": np.ones(self.n, bool)}
        a = EX.exact_lists(self.X, self.Qold, mem.repo, self.C["old_repo"], mem.task, everything, K, self.device)["all"]
        w = EX.exact_lists(self.X, self.Qold, mem.repo, None, mem.task, everything, K, self.device)["all"]
        B2.save_arrays(self.P, self.key, "tune-ref", repo=a["distinct"], whole=w["distinct"])
        return {"questions": len(self.Qold)}

    def do_tune(self, b: int):
        ref = B2.load_arrays(self.P, self.key, "tune-ref")
        every = np.arange(len(self.Qold))
        s = self.open(f"full-{b}")
        out = {"width": s.bits, "recall": {}, "plain": None}
        for k in depths(b):
            out["recall"][str(k)] = {scope: float(EX.recall(lists(s, self.Qold, r, every, True, k), ref[scope]).mean())
                                     for scope, r in (("repo", self.old_repo), ("whole", None))}
        self.log(f"    {b} bit(s): Recall@5 " + ", ".join(f"{k}: {v['repo']:.4f}/{v['whole']:.4f}"
                                                         for k, v in out["recall"].items()) + " (repository / whole)")
        if b == B2.BUILD_BITS:                                          # the plain search has not changed since B2
            old = B2.load_arrays({"dir": self.P["b2"]}, self.key, "answers_3")
            k3 = AR.RECHECK_DEPTH[b]
            out["plain"] = {scope: float((lists(s, self.Qold, r, every, False, None, k=10) == old[f"d{k3}__top_{scope}"])
                                         .all(1).mean()) for scope, r in (("repo", self.old_repo), ("whole", None))}
        s.close()
        return out

    def do_small(self, name: str):
        """A store that must forget: within budget after every add, the expected memories, batches = one shot."""
        s, info = fill(self.path(name), self.data, self.budget[name], self.device, "forget", log=self.log)
        self.stores.add(name)
        sizes = [hi - lo for lo, hi in B2.batches(self.n)]
        want = EX.held_after(sizes, self.d, self.budget[name], self.data["seed"])
        info["ids_as_expected"] = [a["ids_sha"] == ids_sha(w) for a, w in zip(info["adds"], want)]
        info["last_ids_equal"] = bool(np.array_equal(s.ids(True), want[-1]))
        info["share_held"] = s.n / self.n
        B2.save_arrays(self.P, self.key, f"ids-{name}", ids=s.ids(True))
        s.close()
        room = int(AR.FORGET_TO * AR.capacity(self.d, self.budget[name]))
        a = self.open(name)
        a.forget(keep=room)
        b, _ = fill(self.path("one-shot"), self.data, self.budget[name], self.device, "forget", [(0, self.n)],
                    log=lambda *x: None)
        b.forget(keep=room)
        same = (a._planes.view() ^ b._planes.view()).astype(np.uint32)
        differ = np.bitwise_or.reduce(same, axis=0)                     # a coordinate differs if any of its bits does
        n_diff = int(np.unpackbits(differ.view(np.uint8)).sum())
        info["one_shot"] = {"memories": a.n, "same_ids": bool(np.array_equal(a.ids(True), b.ids(True))),
                            "share_same_codes": 1 - n_diff / (a.n * self.d),
                            "norm_rel_diff": float(np.abs(a._norms.view() / b._norms.view() - 1).max())}
        a.close(), b.close()
        shutil.rmtree(self.path("one-shot"), ignore_errors=True)
        o = info["one_shot"]
        self.log(f"    holds {info['share_held']:.1%} of the memories; expected ids after {sum(info['ids_as_expected'])} / "
                 f"{len(sizes)} adds; one shot: same ids {o['same_ids']}, same codes {o['share_same_codes']:.6f}")
        return info

    def do_fold(self, k: int, depth: dict):
        """The new questions of fold k, each store without that fold's memories."""
        C, mem = self.C, self.C["mem"]
        qids = np.flatnonzero(C["q_fold"] == k)
        inside = mem.fold != k
        out_rows = np.flatnonzero(~inside)
        size = int(inside.sum())
        masks = {"all": inside}
        for o in range(G.N_RANDOM):
            v = np.random.default_rng(G.derive_seed(G.SEED, f"c1-random-steps-{o}")).random(mem.n)
            pos = G.keep_order(mem, inside, v, "all", f"random-steps-{o}")
            for f, share in FRACTIONS.items():
                masks[f"{f}#{o}"] = G.kept(pos, size, share)
        for a in SMALL:
            held = np.zeros(self.n, bool)
            held[B2.load_arrays(self.P, self.key, f"ids-{a}")["ids"]] = True
            masks[a] = held & inside
        ref = EX.exact_lists(self.X, self.Qnew[qids], mem.repo, C["q_repo"][qids], mem.task, masks, K, self.device)
        got = lambda top: measure(C["new"], qids, top, mem.attempt)  # noqa: E731
        arrs, info = {"qids": qids}, {"questions": len(qids), "store": size, "stores": {}}
        for kind in ("plain", "distinct"):
            arrs[f"exact/all/{kind}"] = got(ref["all"][kind])
            for f in FRACTIONS:
                arrs[f"exact/{f}/{kind}"] = np.mean([got(ref[f"{f}#{o}"][kind]) for o in range(G.N_RANDOM)], axis=0)
            for a in SMALL:
                arrs[f"exact/{a}/{kind}"] = got(ref[a][kind])
        for name in STORES:
            s = self.open(name, without=out_rows)
            truth = ref["all" if name.startswith("full") else name]
            held = s.n_live
            b = s.bits
            for kind in ("distinct", "plain") if name in ("full-1", *SMALL) else ("distinct",):
                top = lists(s, self.Qnew, self.new_repo, qids, kind == "distinct", depth[b] if kind == "distinct" else None)
                arrs[f"{name}/{kind}"] = got(top)
                arrs[f"{name}/{kind}/recall"] = EX.recall(top, truth[kind]).astype(np.float32)
                row = {"bits": b, "held": held, "leaks": int((mem.fold[top[top >= 0]] == k).sum())}
                if kind == "distinct":
                    row.update(repeated_tasks=repeats(top, mem.task), questions_with_fewer=int((top < 0).any(1).sum()),
                               wrong_length=int(((top >= 0).sum(1) != (truth[kind] >= 0).sum(1)).sum()))
                info["stores"][f"{name}/{kind}"] = row
            s.close()
        B2.save_arrays(self.P, self.key, f"fold-{k}", **arrs)
        r = arrs["full-1/distinct/recall"]
        self.log(f"    {len(qids):,} questions; 1 bit, one per task: Recall@5 {r.mean():.4f}")
        return info

    def do_reopen(self, depth: dict):
        """The store that forgot most and `full` at 1 bit: closed, opened, verified; a flipped byte in a task file."""
        from agentmem.store import ChecksumError, MemoryStore

        qs = np.sort(np.random.default_rng(B2.DELETE_SEED + 2).choice(len(self.Qnew), min(N_REOPEN, len(self.Qnew)),
                                                                      replace=False))
        out = {}
        for name in ("full-1", "f64"):
            s = self.open(name)
            a = [lists(s, self.Qnew, r, qs, True, depth[s.bits]) for r in (self.new_repo, None)]
            cfg, p = s.gpu_config, s.path
            s.close()
            t = time.perf_counter()
            s = MemoryStore.open(p, device=self.device, verify="full")
            secs = time.perf_counter() - t
            s.gpu_config = cfg
            b = [lists(s, self.Qnew, r, qs, True, depth[s.bits]) for r in (self.new_repo, None)]
            seg = s.man["segments"][len(s.man["segments"]) // 2]
            s.close()
            f = os.path.join(p, "segments", seg["name"], seg["files"]["task"])
            raw = bytearray(open(f, "rb").read())
            raw[-1] ^= 0x01
            os.remove(f)                                                # the file is shared with the filled store
            with open(f, "wb") as h:
                h.write(bytes(raw))
            try:
                MemoryStore.open(p, device=self.device, verify="quick").close()
                caught = False
            except ChecksumError:
                caught = True
            out[name] = {"questions": len(qs), "same_answers": all(np.array_equal(x, y) for x, y in zip(a, b)),
                         "full_verification_s": round(secs, 2), "flipped_byte_detected": caught}
        return out

    def do_latency(self, depth: dict):
        """Per question, batch 1, after a warm-up (B2's timed questions), at 3 bits and at 1 bit."""
        cuda = self.device.type == "cuda"
        sets = B1.question_sets(len(self.Qold))
        Q, names, out = self.Qold, self.old_repo, {}
        load = [os.getloadavg()[0]]                                     # processes wanting a core: other programs slow this
        for b in (3, 1):
            s = self.open(f"full-{b}")
            if cuda:
                tune = []
                for g in B1.GRID:
                    s.gpu_config = dict(g)
                    s.search(Q[:1], k=K, engine="fastsearch")
                    tune.append((float(np.median([B2._time(lambda q=q: s.search(Q[q:q + 1], k=K, engine="fastsearch"))
                                                  for q in sets["tune"]])), g))
                s.gpu_config = dict(min(tune, key=lambda x: x[0])[1])
            for r in set(names):
                s.repo_rows(r)
            row = {"config": s.gpu_config, "depth": depth[b]}
            for where, dev, eng, qs, scope in (("gpu_whole", self.device, "fastsearch", sets["timed"], False),
                                               ("gpu_repo", self.device, "fastsearch", sets["timed"], True),
                                               ("cpu_repo", "cpu", None, sets["timed"][:B2.N_CPU_REPO], True),
                                               ("cpu_whole", "cpu", None, sets["timed"][:B2.N_CPU_WHOLE], False)):
                for kind in ("distinct", "plain"):
                    ask = lambda q: s.search(Q[q:q + 1], k=K, repo=names[q] if scope else None, device=dev, engine=eng,  # noqa: E731,B023
                                             distinct=kind == "distinct",  # noqa: B023
                                             recheck=depth[b] if kind == "distinct" else None)  # noqa: B023
                    for q in sets["warmup"][:3 if where == "cpu_whole" else None]:
                        ask(q)
                    row[f"{where}/{kind}"] = B2.stats([B2._time(lambda q=q: ask(q)) for q in qs])  # noqa: B023
                self.log(f"    {b} bit(s), {where}: one per task {row[f'{where}/distinct']['median_ms']:.2f} ms (p95 "
                         f"{row[f'{where}/distinct']['p95_ms']:.2f}), plain {row[f'{where}/plain']['median_ms']:.2f} ms")
            s.close()
            out[str(b)] = row
        load.append(os.getloadavg()[0])
        out["cpu"] = {"cores": os.cpu_count(), "model": B2._cpu_model(), "kernel": CS.info(), "load_before_after": load}
        return out


def kill_check(P: dict, X16: np.ndarray, repos: list, seed: int, synthetic: bool, log) -> dict:
    """Check 7: B2's kill loop under a budget that holds 40 % of its memories at 1 bit."""
    batch = min(KILL["batch"], X16.shape[0] // KILL["n_batches"])
    n = batch * KILL["n_batches"]
    budget = float(AR.tq_bytes(int(KILL["holds"] * n), X16.shape[1], 1))
    held = EX.held_after([batch] * KILL["n_batches"], X16.shape[1], budget, seed)
    warm = 3 + next(j for j, h in enumerate(held, 1) if len(h) < j * batch)     # three batches after it first forgets
    kills = 4 if synthetic else KILL["n_kills"]
    log(f"kill loop with forgetting: {KILL['n_batches']} batches of {batch:,}, room for {EX.capacity_1bit(X16.shape[1], budget):,} "
        f"memories, {kills} kills …")
    r = KL.kill_loop(os.path.join(P["stores"], "kill_loop"), X16[:n], list(repos[:n]), batch, KILL["n_batches"], budget,
                     seed=seed, n_kills=kills, max_delay=KILL["max_delay"], log=log, when_full="forget", held=held, warm=warm)
    shutil.rmtree(os.path.join(P["stores"], "kill_loop"), ignore_errors=True)
    return r


# ---------------------------------------------------------------------------------- the stage
def run(synthetic: bool = False, log=print) -> int:
    with RunLock(f"tq_c2_{os.getuid() if hasattr(os, 'getuid') else 0}"):
        for again in (True, False):
            try:
                return _run(synthetic, log)
            except StoreChanged as e:                                   # its saved steps no longer match any store
                if not again:
                    raise
                log(f"  {e} (another device?): this model's steps start again")
                e.model.forget_steps()


def _run(synthetic: bool, log) -> int:
    import pyarrow.parquet as pq
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.time()
    P, P1 = paths(synthetic), c1_paths(synthetic)
    os.makedirs(P["dir"], exist_ok=True)
    os.makedirs(P["stores"], exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not synthetic and (device.type != "cuda" or not FS.triton_available()):
        raise SystemExit("C2 needs a CUDA GPU with Triton (Colab T4: Runtime → Change runtime type → T4 GPU).")
    checks = []

    def add(name, ok, detail):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})
        log(f"  [{'PASS' if ok else 'FAIL'}] {name} — {detail}")

    log("0 · inputs …")
    code4 = S4.code_version()
    add("1 · A4's code (it builds the quantizers) is version " + EXPECTED_A4 if not synthetic else "1 · A4's code present",
        synthetic or code4 == EXPECTED_A4, f"A4 code here {code4}")
    rep1 = read_json(P1["report"], None)
    add(f"1 · C1's report passes{'' if synthetic else ', is real and is version ' + EXPECTED_C1}",
        bool(rep1) and rep1.get("all_pass") and rep1.get("synthetic") == synthetic
        and (synthetic or rep1.get("version") == EXPECTED_C1),
        "missing" if not rep1 else f"version {rep1.get('version')}, all checks passed {rep1.get('all_pass')}")
    need = [os.path.join(P1["corpus"], f) for f in ("info.json", "columns.npz", "reports.parquet", "labels.npz")]
    need += [P1["per_question"]] + [os.path.join(P["b2"], k, "answers_3.npz") for k in MODELS]
    miss = [os.path.relpath(p, RESULTS) for p in need if not os.path.exists(p)]
    add("1 · C1's corpus and per-question file, B2's saved answers", not miss, f"missing {miss}" if miss else "all there")
    if not all(c["pass"] for c in checks):
        log("\nSOME CHECKS FAILED — C2 needs C1's and B2's results in this project folder.")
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
    C = C1.load_corpus(P1)
    of_memory = {"repo": list(inp["mem_repo"]), "meta": B2.memory_meta(S4.context_for(inp, PRIMARY)),
                 "task": pq.read_table(D.paths(P1["a3"])["memory"], columns=["instance_id"]).to_pydict()["instance_id"]}
    vers, F = code_version(), C["F"]
    models = {}
    for key in MODELS:
        store, plan = C1.report_store(P1, key, inp["emb"][key]["spec"], C["reports"], synthetic, log)
        Qnew = store.load(plan)[C["q_report"]].astype(np.float32)      # C1's embedded bug reports, hashes verified
        fp = hashlib.sha256(json.dumps({"eval": EVAL_VERSION, "code": vers, "a3": inp["emb"][key]["fingerprint"],
                                        "c1": rep1["version"], "corpus": C["info"]["fingerprint"], "synthetic": synthetic},
                                       sort_keys=True).encode()).hexdigest()[:16]
        models[key] = Model(P, C, inp, key, Qnew, of_memory, fp, synthetic, device, log)
        steps = steps_of(key, F)
        log(f"{key}: {sum(s in models[key].done for s in steps)} / {len(steps)} steps saved earlier")

    for M in models.values():
        M.step("build", M.do_build)
        M.step("tune-ref", M.do_tune_ref)
        for b in WIDTHS:
            M.step(f"tune-{b}", lambda b=b: M.do_tune(b))
        M.close()
    tune = {key: {b: {int(k): v for k, v in models[key].done[f"tune-{b}"]["recall"].items()} for b in WIDTHS}
            for key in MODELS}
    choice = choose_depths(tune)
    depth = {b: choice[b]["depth"] for b in WIDTHS}
    kept = read_json(P["choice"], None)
    fps = {key: models[key].fp for key in MODELS}
    if not kept or kept["fingerprints"] != fps:
        write_json_atomic(P["choice"], {"depth": {str(b): v for b, v in depth.items()}, "fingerprints": fps}, indent=1)
    elif {int(b): v for b, v in kept["depth"].items()} != depth:
        raise RuntimeError("the saved choice of depths differs from the one the saved tuning gives")
    log("chosen on the tuning questions: first re-check " + ", ".join(
        f"{depth[b]} at {b} bit(s){'' if choice[b]['reached'] else ' (target not reached)'}" for b in WIDTHS))
    for M in models.values():
        for a in SMALL:
            M.step(a, lambda a=a: M.do_small(a))
        for k in range(F):
            M.step(f"fold-{k}", lambda k=k: M.do_fold(k, depth))
        M.step("reopen", lambda: M.do_reopen(depth))
        if M.key == PRIMARY:
            M.step("latency", lambda: M.do_latency(depth))
        M.close()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    kp = os.path.join(P["dir"], "kill_loop.json")
    kfp = hashlib.sha256(json.dumps({"code": vers, "kill": KILL, "a3": inp["emb"][PRIMARY]["fingerprint"],
                                     "synthetic": synthetic}, sort_keys=True).encode()).hexdigest()[:16]
    kill = read_json(kp, None)
    if not kill or kill.get("fingerprint") != kfp:
        M = models[PRIMARY]
        kill = {**kill_check(P, M.X, M.data["repo"], M.data["seed"], synthetic, log), "fingerprint": kfp}
        write_json_atomic(kp, kill, indent=1, default=float)
    log("crash-injection unit tests …")
    ut = B2.crash_tests()
    log(f"  {ut['summary']}")
    rep = report(P, C, {k: M.done for k, M in models.items()}, choice, kill, ut, checks, np.load(P1["per_question"]),
                 synthetic, vers, code4, rep1, device, t0)
    write_json_atomic(P["report"], rep, indent=1, default=float)
    print_report(rep)
    return 0 if rep["all_pass"] else 1


# ---------------------------------------------------------------------------------- the report
def gather(P: dict, C: dict, key: str) -> dict:
    """The folds' arrays in question order: {name: (questions, MEAS) or (questions,)}."""
    m, out = len(C["q_repo"]), {}
    for k in range(C["F"]):
        a = B2.load_arrays(P, key, f"fold-{k}")
        q = a.pop("qids")
        for name, v in a.items():
            out.setdefault(name, np.full((m, *v.shape[1:]), np.nan, np.float32))[q] = v
    return out


def model_results(A: dict, C: dict, done: dict) -> dict:
    has, repo = C["new"].has, C["q_repo"]
    full = lambda v: {x: mean(v[:, j], has[LABEL.get(x, "L1")]) for j, x in enumerate(MEAS)}  # noqa: E731
    diff = lambda a, b: {L: G.boot((A[a] - A[b])[has[L], j], repo[has[L]]) for j, L in enumerate(("L1", "L2", "L3"))}  # noqa: E731
    h = has["L1"]
    answers = {}
    for name in STORES:
        for kind in ("distinct", "plain"):
            if f"{name}/{kind}" in A:
                ref = f"exact/{'all' if name.startswith('full') else name}/{kind}"
                answers[f"{name}/{kind}"] = {**full(A[f"{name}/{kind}"]), "exact_hit5": mean(A[ref][:, 0], h),
                                             "recall5": float(A[f"{name}/{kind}/recall"].mean(dtype=np.float64)),
                                             "bits": done["fold-0"]["stores"][f"{name}/{kind}"]["bits"]}
    margins = {}
    for ram, r in RIVALS.items():
        margins[ram] = {"ours": {"store": r["ours"], **full(A[f"{r['ours']}/distinct"])}}
        for other in ("8-bit", "float16"):
            b = f"exact/{r[other]}/distinct"
            margins[ram][other] = {"keeps": r[other], **full(A[b]), "ours_minus_it": diff(f"{r['ours']}/distinct", b)}
    return {"questions": {L: int(has[L].sum()) for L in D.LABELS}, "answers": answers,
            "exact": {f"{a}/{kind}": full(A[f"exact/{a}/{kind}"]) for a in ("all", *FRACTIONS, *SMALL)
                      for kind in ("plain", "distinct")},
            "distinct_minus_plain": diff("full-1/distinct", "full-1/plain"), "margins": margins,
            "share_held": {a: done[a]["share_held"] for a in SMALL}}


def reproduction(A: dict, C: dict, c1, key: str) -> dict:
    """Check 2: the reference's plain top 5 against C1's saved Hit@5, per question."""
    has, j = C["new"].has["L1"], G.MEASURES.index("hit5")
    rows = {"all": (A["exact/all/plain"][:, 0], c1[f"{key}/arms"][G.ARMS.index("plain"), :, j])}
    for f in FRACTIONS:
        if f in G.FRACTION_NAMES:
            rows[f] = (A[f"exact/{f}/plain"][:, 0], c1[f"{key}/policy/random-steps"][G.FRACTION_NAMES.index(f), :, j])
    out = {f: {"share_identical": float((np.abs(a - b) < 1e-6).mean()), "mean": mean(a, has), "c1_mean": mean(b, has)}
           for f, (a, b) in rows.items()}
    ok = all(r["share_identical"] >= REPRO_SHARE and abs(r["mean"] - r["c1_mean"]) <= REPRO_MEAN for r in out.values())
    return {"rows": out, "ok": bool(ok), "c1_task1_hit5": mean(c1[f"{key}/arms"][G.ARMS.index("task1"), :, j], has)}


def report(P: dict, C: dict, done: dict, choice: dict, kill: dict, ut: dict, checks: list, c1, synthetic: bool, vers: str,
           code4: str, rep1: dict, device, t0: float) -> dict:
    import torch

    def add(no, name, ok, detail):
        checks.append({"check": f"{no} · {name}", "pass": bool(ok), "detail": detail})

    res, arrs = {}, {"q_repo": C["q_repo"], "q_fold": C["q_fold"], **{f"has_{L}": C["new"].has[L] for L in D.LABELS}}
    folds = [f"fold-{k}" for k in range(C["F"])]
    forget_ok = True
    for key in MODELS:
        d = done[key]
        A = gather(P, C, key)
        add(1, f"{key}: the rule keeps every memory at 1 bit in 1/16 of fp32", d["build"]["rule_ok"],
            f"{d['build']['stats']['memories']:,} memories, {d['build']['stats']['ram_bytes_rule'] / 1e6:.1f} of "
            f"{d['build']['budget'] / 1e6:.1f} MB")
        p = d[f"tune-{B2.BUILD_BITS}"]["plain"]
        add(1, f"{key}: the plain search still gives B2's saved answers (3 bits, top 10)", min(p.values()) >= PLAIN_SHARE,
            f"{p['repo']:.4f} of the questions within the repository, {p['whole']:.4f} over the whole memory")
        r = reproduction(A, C, c1, key)
        add(2, f"{key}: the exact reference gives C1's plain answers", r["ok"], "; ".join(
            f"{f}: {x['share_identical']:.4f} identical, {x['mean']:.4f} vs {x['c1_mean']:.4f}" for f, x in r["rows"].items()))
        cells = [(f, n, v) for f in folds for n, v in d[f]["stores"].items()]
        whole = all(not np.isnan(v).any() for v in A.values())
        leaks = sum(v["leaks"] for _, _, v in cells)
        add(3, f"{key}: every new question answered once, no answer from its own group", whole and leaks == 0,
            f"{sum(d[f]['questions'] for f in folds):,} questions, {leaks} leaks")
        rep = sum(v.get("repeated_tasks", 0) for _, _, v in cells)
        short = sum(v.get("wrong_length", 0) for _, _, v in cells)
        add(4, f"{key}: one memory per task, and fewer than five only where there are fewer than five tasks",
            rep == 0 and short == 0, f"{rep} lists with a repeated task, {short} of the wrong length")
        for a in SMALL:
            s = d[a]
            o = s["one_shot"]
            ok = (all(x["within_budget"] for x in s["adds"]) and all(s["ids_as_expected"]) and s["last_ids_equal"]
                  and o["same_ids"] and o["share_same_codes"] >= SAME_CODES)
            forget_ok &= ok
            add(5, f"{key}: {a} forgets within its budget, the expected memories, the same in 20 batches and in one", ok,
                f"holds {s['share_held']:.1%}; within budget after {sum(x['within_budget'] for x in s['adds'])} / "
                f"{len(s['adds'])} adds, expected ids after {sum(s['ids_as_expected'])}; one shot: same ids {o['same_ids']}, "
                f"{o['share_same_codes']:.6f} of coordinates the same")
        x = {n: v for n, v in d["reopen"].items() if isinstance(v, dict)}
        add(6, f"{key}: reopening gives identical answers; a flipped byte in a task file is detected",
            all(v["same_answers"] and v["flipped_byte_detected"] for v in x.values()),
            "; ".join(f"{n}: same {v['same_answers']}, detected {v['flipped_byte_detected']}" for n, v in x.items()))
        res[key] = {**model_results(A, C, d), "reproduction": r, "tuning": {str(b): d[f"tune-{b}"] for b in WIDTHS},
                    "forgetting": {a: {k: d[a][k] for k in ("stats", "budget", "adds", "share_held", "one_shot", "add_seconds",
                                                            "slowest_add_s")} for a in SMALL},
                    "build": d["build"], "reopen": d["reopen"]}
        for name, v in A.items():
            arrs[f"{key}/{name}"] = v
    add(7, f"kill -9 at {kill['kills']} random moments while the store forgets",
        kill["ok"] and kill["kills_after_forgetting"] == kill["kills"],
        f"{kill['kills_ok']} / {kill['kills']} recovered ({kill['kills_after_forgetting']} after it had begun to forget); the "
        f"completed store = one never killed: {kill['final'].get('same_codes_as_unkilled')}")
    add(8, "a failure at every file operation leaves the store before or after the change", ut["ok"], ut["summary"])
    tmp = P["per_question"] + ".tmp.npz"
    np.savez_compressed(tmp, **arrs)
    os.replace(tmp, P["per_question"])
    checks.sort(key=lambda c: int(c["check"].split(" · ")[0]))

    crit = {}
    rows = {key: {n: {"recall5": a["recall5"], "hit5": a["hit5"], "exact_hit5": a["exact_hit5"],
                      "ok": bool(a["recall5"] >= RECALL_MIN and abs(a["hit5"] - a["exact_hit5"]) <= HIT_TOL)}
                  for n, a in res[key]["answers"].items() if n.endswith("/distinct")} for key in MODELS}
    crit["C2-A"] = {"met": all(v["ok"] for r in rows.values() for v in r.values()), "models": rows}
    rows = {key: {"gain": (b := res[key]["distinct_minus_plain"]["L1"])["diff"], "interval": [b["lo_repo"], b["hi_repo"]],
                  "ok": bool(b["diff"] >= GAIN and C1.above_zero(b))} for key in MODELS}
    crit["C2-D"] = {"met": all(v["ok"] for v in rows.values()), "models": rows}
    rows = {key: {o: {"margin": (b := res[key]["margins"]["1/16"][o]["ours_minus_it"]["L1"])["diff"],
                      "interval": [b["lo_repo"], b["hi_repo"]], "ok": C1.above_zero(b)} for o in ("8-bit", "float16")}
            for key in MODELS}
    crit["C2-E"] = {"met": all(v["ok"] for r in rows.values() for v in r.values()), "models": rows}
    crit["C2-F"] = {"met": bool(forget_ok)}
    crit["C2-R"] = {"met": all(c["pass"] for c in checks if c["check"][0] in "678")}
    lat = done[PRIMARY]["latency"]
    rows = {f"{b} bit(s), {w}": lat[b][f"{w}/distinct"]["median_ms"] for b in ("3", "1") for w in ("cpu_repo", "gpu_repo", "gpu_whole")}
    crit["C2-S"] = {"met": all(v <= LATENCY_MS for v in rows.values()), "median_ms": rows, "target_ms": LATENCY_MS}
    out = {"depth": {str(b): choice[b] for b in WIDTHS}, "criteria": crit, "models": res, "latency": lat,
           "kill_loop": {k: v for k, v in kill.items() if k != "records"}, "kill_records": kill["records"], "unit_tests": ut,
           "checks": checks, "counts": C["info"]["counts"], "n_folds": C["F"], "synthetic": synthetic, "version": vers,
           "a4_code": code4, "c1_version": rep1.get("version"),
           "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "seconds": round(time.time() - t0, 1),
           "seconds_steps": {key: {s: v["seconds_step"] for s, v in done[key].items()} for key in MODELS}}
    out["all_pass"] = all(c["pass"] for c in checks)
    return out


def _interval(b: dict) -> str:
    return f"{b['diff']:+.4f} [{b['lo_repo']:+.4f}, {b['hi_repo']:+.4f}]"


def print_report(rep: dict) -> None:
    c = rep["counts"]
    print("\n================ C2 · one memory per task, and forgetting, in the store (protocol P3 §2) ================")
    print(f"device {rep['device']}" + ("   (GENERATED DATA — a pipeline check, not a result)" if rep["synthetic"] else ""))
    print(f"{c['questions_new']:,} new questions in {rep['n_folds']} folds, {c['memories']:,} memories. Hit@5 = share of bug "
          "reports whose top 5 holds a useful past fix (within the repository). Intervals: 95 %, over repositories")
    print("First re-check with one memory per task (chosen on the tuning questions): " + ", ".join(
        f"{b} bit(s) {v['depth']}{'' if v['reached'] else ' (0.995 not reached)'}" for b, v in rep["depth"].items()))
    for key, r in rep["models"].items():
        print(f"\n{key} — {r['questions']['L1']:,} questions with a relevant memory")
        print("  the store                       Hit@5   exact    Recall@5   under L2  useful attempts")
        for n, a in r["answers"].items():
            print(f"    {n:<28} {a['hit5']:.4f}  {a['exact_hit5']:.4f}   {a['recall5']:.4f}     {a['hit5_L2']:.4f}    {a['useful_attempts']:.3f}")
        print(f"  one per task − plain, 1 bit: {_interval(r['distinct_minus_plain']['L1'])}; under L2 "
              f"{_interval(r['distinct_minus_plain']['L2'])}   (exact: one per task {r['exact']['all/distinct']['hit5']:.4f}; C1's "
              f"arm, which also skips equal texts: {r['reproduction']['c1_task1_hit5']:.4f})")
        print("  equal RAM, one per task everywhere: ours − the other format's best case (exact search, random single steps)")
        for ram, m in r["margins"].items():
            held = "" if m["ours"]["store"].startswith("full") else f", holds {r['share_held'][m['ours']['store']]:.0%}"
            print(f"    {ram:>5} of fp32: ours {m['ours']['hit5']:.4f} (1 bit{held}); " + "; ".join(
                f"{o} keeps {m[o]['keeps']}: {m[o]['hit5']:.4f}, margin {_interval(m[o]['ours_minus_it']['L1'])}, L2 "
                f"{m[o]['ours_minus_it']['L2']['diff']:+.4f}" for o in ("8-bit", "float16")))
        for a, f in r["forgetting"].items():
            s = [x["seconds"] for x in f["adds"]]
            print(f"  {a}: {f['stats']['forgotten']:,} forgotten, {f['stats']['memories']:,} held; an add of ≈ "
                  f"{f['adds'][0]['added']:,} memories takes {np.median(s):.1f} s (median), {max(s):.1f} s at most")
    lat = rep["latency"]
    print(f"\n  per question, one at a time (median / p95 ms; CPU: {lat['cpu']['cores']} cores, {lat['cpu']['model']}; load "
          f"before and after {' / '.join(f'{x:.1f}' for x in lat['cpu']['load_before_after'])}):")
    for b in ("3", "1"):
        print(f"    {b} bit(s), first re-check {lat[b]['depth']}: " + "; ".join(
            f"{w.replace('_', ' ')} {lat[b][w + '/distinct']['median_ms']:.2f} / {lat[b][w + '/distinct']['p95_ms']:.2f} (plain "
            f"{lat[b][w + '/plain']['median_ms']:.2f})" for w in ("gpu_whole", "gpu_repo", "cpu_repo", "cpu_whole")))
    say = {"C2-A": f"answers = exact search (Recall@5 ≥ {RECALL_MIN}, Hit@5 within {HIT_TOL})",
           "C2-D": f"one memory per task finds ≥ {GAIN} more", "C2-E": "ahead of 8-bit and float16 at 1/16 of the RAM",
           "C2-F": "forgets within budget, in any order of arrival", "C2-R": "survives crashes while forgetting",
           "C2-S": f"median ≤ {LATENCY_MS:.0f} ms"}
    print()
    for name, x in rep["criteria"].items():
        worst = ""
        if name == "C2-A":
            v = [(a["recall5"], f"{k} {n}") for k, r in x["models"].items() for n, a in r.items()]
            worst = f" — lowest Recall@5 {min(v)[0]:.4f} ({min(v)[1]})"
        elif name == "C2-D":
            worst = " — " + ", ".join(f"{k} {v['gain']:+.4f} [{v['interval'][0]:+.4f}, {v['interval'][1]:+.4f}]"
                                      for k, v in x["models"].items())
        elif name == "C2-E":
            worst = " — " + "; ".join(f"{k}: " + ", ".join(f"{o} {v['margin']:+.4f} [{v['interval'][0]:+.4f}, {v['interval'][1]:+.4f}]"
                                      for o, v in r.items()) for k, r in x["models"].items())
        elif name == "C2-S":
            worst = " — " + ", ".join(f"{k} {v:.2f}" for k, v in x["median_ms"].items())
        print(f"{name} ({say[name]}): {'MET' if x['met'] else 'NOT MET'}{worst}")
    print("\nChecks:")
    for x in rep["checks"]:
        print(f"  [{'PASS' if x['pass'] else 'FAIL'}] {x['check']} — {x['detail']}")
    print("\nALL CHECKS PASS" if rep["all_pass"] else "\nSOME CHECKS FAILED")


def status(synthetic: bool = False) -> dict:
    P = paths(synthetic)
    F = (read_json(os.path.join(c1_paths(synthetic)["corpus"], "info.json"), {}) or {}).get("n_folds", G.N_FOLDS)
    out = {"models": {}, "steps": {k: len(steps_of(k, F)) for k in MODELS}, "report": "to do",
           "kill_loop": os.path.exists(os.path.join(P["dir"], "kill_loop.json"))}
    for key in MODELS:
        s = read_json(B2.steps_path(P, key), {}) or {}
        out["models"][key] = [k for k in steps_of(key, F) if k in s]
    rep = read_json(P["report"], None)
    if rep:
        out["report"] = "ALL CHECKS PASS" if rep.get("all_pass") else "SOME CHECKS FAILED"
    return out


def print_status(s: dict) -> None:
    for k, v in s["models"].items():
        print(f"C2 · {k}: {len(v)} / {s['steps'][k]} steps saved ({', '.join(v) or 'none'})")
    print(f"  kill loop: {'saved' if s['kill_loop'] else 'to do'}; report: {s['report']}")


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
