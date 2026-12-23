"""B2 check 7 on a small store: kill -9 a process that adds memories, at random moments, and check after every kill."""
import numpy as np

from agentmem import rule as AR
from experiments import b2_killloop as KL


def test_kill_loop_small(tmp_path):
    rng = np.random.default_rng(4)
    n, d, batch = 1200, 64, 100
    X = rng.standard_normal((n, d)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    repos = [f"r{i % 5}" for i in range(n)]
    budget = AR.tq_bytes(n, d, 2)                                  # fp16 → 4 → 3 → 2 bits as the store grows
    res = KL.kill_loop(str(tmp_path), X.astype(np.float16), repos, batch, n // batch, budget, seed=3, n_kills=6,
                       max_delay=0.5, log=lambda *a: None)
    bad = [r for r in res["records"] if not r["ok"]]
    assert res["ok"], bad
    assert res["kills"] == 6 and res["final"]["same_codes_as_unkilled"] and res["final"]["bits"] == 2
