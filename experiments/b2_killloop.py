"""B2 check 7 (protocol P2 §2): a separate process adds batches of memories to a store and is killed (SIGKILL, the
`kill -9` of a crash) at random moments. After every kill the store must open, pass full verification, hold exactly
the batches committed before the kill (a prefix of the sequence, nothing half-added) and answer a question. Finally
the run is completed and the store compared with one built without kills (same batches: identical codes).
C2 (protocol P3 §2.4, check 7) runs the same loop under a budget that makes the store forget (`when_full="forget"`): after
every kill it must hold exactly the memories a separate implementation expects after the committed batches. There the kills
begin once the store has started to forget (`warm`), at random moments within three batches of the worker's own pace.

    python -m experiments.b2_killloop --worker '<json>'     # the process that is killed (started by kill_loop)
"""
from __future__ import annotations

import json
import os
import random
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _tasks(lo: int, hi: int) -> list:
    return [f"task-{r // 40}" for r in range(lo, hi)]


# ---------------------------------------------------------------------------------- the process that is killed
def worker(cfg: dict) -> int:
    from agentmem.store import MANIFEST, MemoryStore

    X = np.load(cfg["data"], mmap_mode="r")
    repos = json.load(open(cfg["repos"]))
    batch, n_batches = cfg["batch"], cfg["n_batches"]
    if os.path.exists(os.path.join(cfg["store"], MANIFEST)):
        s = MemoryStore.open(cfg["store"], device="cpu", verify="none")
    else:
        s = MemoryStore.create(cfg["store"], X.shape[1], cfg["budget"], seed=cfg["seed"], device="cpu",
                               when_full=cfg.get("when_full", "refuse"))
    n = s.man["next_id"]                                                  # memories ever added, forgotten ones too
    if n % batch:
        print(f"error partial {n}", flush=True)
        return 2
    j = n // batch
    print(f"ready {j}", flush=True)
    for j in range(j, n_batches):
        lo, hi = j * batch, (j + 1) * batch
        s.add(np.asarray(X[lo:hi]), repos[lo:hi], meta=[{"row": int(r)} for r in range(lo, hi)], tasks=_tasks(lo, hi))
        print(f"committed {j + 1}", flush=True)
    s.close()
    print("done", flush=True)
    return 0


# ---------------------------------------------------------------------------------- the loop
def _start(cfg: dict, err_path: str):
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""), CUDA_VISIBLE_DEVICES="")
    err = open(err_path, "a")
    p = subprocess.Popen([sys.executable, "-m", "experiments.b2_killloop", "--worker", json.dumps(cfg)], cwd=ROOT,
                         stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1, env=env)
    err.close()
    return p


def _read_until_ready(p, err_path: str, timeout: float = 600.0):
    t = time.time()
    while time.time() - t < timeout:
        line = p.stdout.readline()
        if not line:
            p.wait()
            raise RuntimeError(f"worker ended before it was ready: {open(err_path).read()[-2000:]}")
        if line.startswith("ready"):
            return int(line.split()[1])
        if line.startswith("error"):
            raise RuntimeError(line.strip())
    raise TimeoutError("worker not ready")


def _unlisted(store: str) -> int:
    """Files on disk that the manifest does not list (what an interrupted change left behind)."""
    try:
        man = json.load(open(os.path.join(store, "MANIFEST")))
    except (OSError, ValueError):
        return sum(len(fs) for _, _, fs in os.walk(store))
    listed = {os.path.join("segments", s["name"], f) for s in man["segments"] for f in s["files"].values()}
    if man.get("tombstones"):
        listed.add(os.path.join("tomb", man["tombstones"]["file"]))
    files = {os.path.relpath(os.path.join(r, f), store) for r, _, fs in os.walk(store) for f in fs}
    return len(files - listed - {"MANIFEST", "LOCK"})


def check_store(store: str, X16: np.ndarray, batch: int, budget: float, reported: int, q: np.ndarray,
                held: list | None = None) -> dict:
    """Open after a kill (writer: removes leftovers), verify every checksum, the prefix and an answer. held: the ids
    expected after each batch (None: all of them)."""
    from agentmem import rule as AR
    from agentmem.store import MANIFEST, MemoryStore

    out = {"reported": reported, "unlisted_before_open": _unlisted(store)}
    if not os.path.exists(os.path.join(store, MANIFEST)):
        out.update(ok=reported == 0, batches=0, detail="no manifest yet (killed during create)")
        return out
    try:
        s = MemoryStore.open(store, device="cpu", verify="full")
    except Exception as e:                                              # noqa: BLE001 — any failure is a failed check
        out.update(ok=False, detail=f"open failed: {type(e).__name__}: {e}")
        return out
    try:
        n, added = s.n, s.man["next_id"]
        j = added // batch
        want = np.arange(added) if held is None else held[j - 1] if j else np.zeros(0, np.int64)
        ids_ok = added % batch == 0 and np.array_equal(s.ids(), want)
        ends = s.ids()[[0, -1]] if n else []
        vec_ok = n == 0 or np.array_equal(s.get_vectors(ends), X16[ends])
        meta_ok = n == 0 or s.get(ends[1:])[0] == {"row": int(ends[1]), "repo": s.get(ends[1:])[0]["repo"]}
        t = AR.choose(n, X16.shape[1], budget) if n else None
        rule_ok = n == 0 or ((s.mode, s.bits, s.recheck_depth) == (t["mode"], t["bits"], t["recheck"])
                             and s.stats()["ram_bytes_rule"] <= budget)
        most = {False: min(5, n), True: min(5, len({_tasks(i, i + 1)[0] for i in want.tolist()}))}   # answers there can be
        ans_ok = all(np.isin(s.search(q, k=5, distinct=x).ids[:, :c], want).all() for x, c in most.items())
        prefix_ok = j in (reported, reported + 1)
        out.update(batches=j, memories=n, mode=s.mode, bits=s.bits, generation=s.man["generation"],
                   unlisted_after_open=_unlisted(store),
                   ok=bool(ids_ok and vec_ok and meta_ok and rule_ok and ans_ok and prefix_ok),
                   detail=f"ids {ids_ok}, vectors {vec_ok}, metadata {meta_ok}, rule {rule_ok}, answer {ans_ok}, "
                          f"prefix {prefix_ok} ({j} batches, {reported} reported)")
        out["ok"] &= out["unlisted_after_open"] == 0
    finally:
        s.close()
    return out


def kill_loop(work: str, X16: np.ndarray, repos: list, batch: int, n_batches: int, budget: float, seed: int,
              n_kills: int = 20, max_delay: float = 1.0, rng_seed: int = 20261223, log=print,
              when_full: str = "refuse", held: list | None = None, warm: int = 0) -> dict:
    """Kill a worker n_kills times; a run that completes is checked and a new store started. Returns the records."""
    from agentmem.store import MemoryStore

    os.makedirs(work, exist_ok=True)
    data, rp, errs = os.path.join(work, "data.npy"), os.path.join(work, "repos.json"), os.path.join(work, "worker.err")
    np.save(data, np.ascontiguousarray(X16[:batch * n_batches], np.float16))
    json.dump(list(repos[:batch * n_batches]), open(rp, "w"))
    X16 = np.load(data, mmap_mode="r")
    q = np.asarray(X16[:3], np.float32)
    rng = random.Random(rng_seed)
    rounds, kills, records, pace = 0, 0, [], None
    store = os.path.join(work, f"store{rounds}")
    shutil.rmtree(store, ignore_errors=True)
    t0 = time.time()
    while kills < n_kills:
        cfg = {"store": store, "data": data, "repos": rp, "batch": batch, "n_batches": n_batches, "budget": budget,
               "seed": seed, "when_full": when_full}
        p = _start(cfg, errs)
        start = _read_until_ready(p, errs)
        seen, t = start, time.time()
        while seen < warm:                                    # these batches are not killed; they show the pace
            line = p.stdout.readline()
            if not line.startswith("committed"):
                raise RuntimeError(f"worker ended early: {open(errs).read()[-2000:]}")
            seen = int(line.split()[1])
            if seen == warm - 3:
                t = time.time()
            elif seen == warm:
                pace = (time.time() - t) / 3
        delay = rng.uniform(0, 3 * pace if pace else max_delay)
        time.sleep(delay)
        if p.poll() is None:
            p.send_signal(signal.SIGKILL)
            killed = True
        else:
            killed = False
        p.wait()
        rest = p.stdout.read().split("\n")
        commits = [int(x.split()[1]) for x in rest if x.startswith("committed")]
        reported = max(commits) if commits else seen
        if not killed or "done" in rest:
            rec = check_store(store, X16, batch, budget, reported, q, held)
            rec.update(kind="completed", start=start, round=rounds)
            records.append(rec)
            rounds += 1
            store = os.path.join(work, f"store{rounds}")
            shutil.rmtree(store, ignore_errors=True)
            continue
        kills += 1
        rec = check_store(store, X16, batch, budget, reported, q, held)
        rec.update(kind="kill", kill=kills, delay_s=round(delay, 3), start=start, round=rounds)
        records.append(rec)
        log(f"    kill {kills}/{n_kills} after {delay:.2f} s: batches {start} → {rec.get('batches')} "
            f"(reported {reported}), {rec['unlisted_before_open']} unfinished file(s) removed — "
            f"{'ok' if rec['ok'] else 'FAILED: ' + rec.get('detail', '')}")
    # complete the last run, then compare with a store built without kills
    p = _start({"store": store, "data": data, "repos": rp, "batch": batch, "n_batches": n_batches, "budget": budget,
                "seed": seed, "when_full": when_full}, errs)
    out, _ = p.communicate(timeout=3600)
    final = check_store(store, X16, batch, budget, n_batches, q, held)
    ref_dir = os.path.join(work, "reference")
    shutil.rmtree(ref_dir, ignore_errors=True)
    ref = MemoryStore.create(ref_dir, X16.shape[1], budget, seed=seed, device="cpu", when_full=when_full)
    for j in range(n_batches):
        lo, hi = j * batch, (j + 1) * batch
        ref.add(np.asarray(X16[lo:hi]), repos[lo:hi], meta=[{"row": int(r)} for r in range(lo, hi)], tasks=_tasks(lo, hi))
    got = MemoryStore.open(store, device="cpu", verify="full", readonly=True)
    same_codes = (got.mode == ref.mode and got.bits == ref.bits and np.array_equal(got._norms.view(), ref._norms.view())
                  and (got._planes is None or np.array_equal(got._planes.view(), ref._planes.view())))
    qq = np.asarray(X16[::max(1, batch * n_batches // 20)][:20], np.float32)
    same_answers = all(np.array_equal(got.search(qq, k=10, distinct=x).ids, ref.search(qq, k=10, distinct=x).ids)
                       for x in (False, True))
    got.close(), ref.close()
    final.update(kind="final", completed=p.returncode == 0 and "done" in out, same_codes_as_unkilled=bool(same_codes),
                 same_answers_as_unkilled=same_answers)
    final["ok"] = bool(final["ok"] and final["completed"] and same_codes and same_answers
                       and final.get("batches") == n_batches)
    records.append(final)
    k = [r for r in records if r["kind"] == "kill"]
    return {"kills": len(k), "kills_ok": sum(r["ok"] for r in k), "completed_rounds": rounds,
            "rounds_ok": all(r["ok"] for r in records if r["kind"] == "completed"),
            "kills_with_unfinished_files": sum(r["unlisted_before_open"] > 0 for r in k),
            "kills_that_changed_nothing": sum(r.get("batches") == r["start"] for r in k),
            "final": final, "records": records, "seconds": round(time.time() - t0, 1),
            "ok": bool(len(k) == n_kills and all(r["ok"] for r in records)),
            "kills_after_forgetting": sum(r.get("memories", 0) < r.get("batches", 0) * batch for r in k),
            "batch": batch, "n_batches": n_batches, "budget": budget, "max_delay_s": max_delay}


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--worker":
        sys.exit(worker(json.loads(sys.argv[2])))
    print(__doc__)
