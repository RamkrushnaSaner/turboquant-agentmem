"""Why B2's CPU search within a repository was slow (RESULTS, B2, "What it shows" 3): the full search timed under
different thread settings, on random vectors. Written for the code of commit 21dd41a (before the fix of B2b): check
that commit out to reproduce `results/b2/cpu_diagnosis.json`; on later code "today" and "blas1" should agree.

    python tools/diagnose_b2_cpu.py [n_memories]        # default 611,714 (needs about 4 GB of RAM and 1.6 GB of disk)

Settings: today (as released) · passive (OMP_WAIT_POLICY) · blas1 (NumPy's OpenBLAS on one thread) · torch1 (PyTorch
on one thread) · kern1 (the C kernel on one thread) and combinations. Thread variables of the calling shell are
dropped first (a shell with OPENBLAS_NUM_THREADS=1 hides the effect). Each runs in its own process; per size, 120
questions, each over a different random set of memories, the first 10 dropped; median and quantiles in ms.
"""
import glob
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
STORE = os.environ.get("TQ_DIAG_STORE", "/tmp/tq_diag_store")
SIZES = (50, 1000, 7583, 20000, 49841)
SETTINGS = [("today", {}), ("passive", {"OMP_WAIT_POLICY": "passive"}), ("blas1", {"OPENBLAS_NUM_THREADS": "1"}),
            ("torch1", {}), ("torch1+blas1", {"OPENBLAS_NUM_THREADS": "1"}),
            ("torch1+blas1+passive", {"OPENBLAS_NUM_THREADS": "1", "OMP_WAIT_POLICY": "passive"}),
            ("torch1+blas1+kern1", {"OPENBLAS_NUM_THREADS": "1"}), ("today (again)", {})]


def make_store(n: int, d: int = 1024):
    import numpy as np

    from agentmem import MemoryStore

    rng = np.random.default_rng(0)
    s = MemoryStore.create(STORE, d, max(n * d * 4 / 8, d * d * 4 + 32 + n * (3 * d // 8 + 12)), seed=1, device="cpu")
    for lo in range(0, n, 50_000):
        a = rng.standard_normal((min(50_000, n - lo), d)).astype(np.float32)
        s.add(a / np.linalg.norm(a, axis=1, keepdims=True), ["repo"] * len(a))
    s.close()


def measure(mode: str) -> dict:
    import numpy as np
    import torch

    from agentmem import MemoryStore

    if "torch1" in mode:
        torch.set_num_threads(1)
    for f in glob.glob(os.path.join(STORE, "segments", "*", "copy.f16")):       # warm the operating system's cache
        with open(f, "rb") as h:
            while h.read(1 << 24):
                pass
    s = MemoryStore.open(STORE, device="cpu", verify="none", readonly=True)
    if "kern1" in mode:
        s.threads = 1
    rng = np.random.default_rng(11)
    Q = rng.standard_normal((200, s.d)).astype(np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    out = {}
    for size in (z for z in SIZES if z <= s.n):
        ts = []
        for i in range(120):
            s._repo_rows["x"] = np.sort(rng.choice(s.n, size, replace=False)).astype(np.int64)
            t = time.perf_counter()
            s.search(Q[i:i + 1], k=10, repo="x")
            ts.append((time.perf_counter() - t) * 1e3)
        out[str(size)] = dict(zip(("median", "q25", "q75", "p95"), map(float, np.quantile(ts[10:], (.5, .25, .75, .95)))))
    s.close()
    return {"mode": mode, "search": out}


if __name__ == "__main__":
    if sys.argv[1:2] == ["--measure"]:
        print(json.dumps(measure(sys.argv[2])))
        sys.exit(0)
    if not os.path.exists(os.path.join(STORE, "MANIFEST")):
        make_store(int(sys.argv[1]) if len(sys.argv) > 1 else 611_714)
    clean = {k: v for k, v in os.environ.items() if not k.endswith("NUM_THREADS") and k != "OMP_WAIT_POLICY"}
    for m, env in SETTINGS:
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "--measure", m], capture_output=True, text=True,
                           env={**clean, **env})
        if r.returncode:
            sys.exit(r.stderr[-2000:])
        o = json.loads(r.stdout.strip().splitlines()[-1])
        print(f"{m:22s} " + "  ".join(f"{k}: {v['median']:.2f} ({v['p95']:.1f})" for k, v in o["search"].items()))
