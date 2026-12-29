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


def test_kill_loop_while_the_store_forgets(tmp_path):
    """C2, protocol P3 §2.4, check 7."""
    from experiments import agentmem_exact as EX

    rng = np.random.default_rng(5)
    n, d, batch = 2400, 64, 100
    X = rng.standard_normal((n, d)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    budget = AR.tq_bytes(900, d, 1)
    held = EX.held_after([batch] * (n // batch), d, budget, 3)
    res = KL.kill_loop(str(tmp_path), X.astype(np.float16), [f"r{i % 5}" for i in range(n)], batch, n // batch, budget, seed=3,
                       n_kills=6, log=lambda *a: None, when_full="forget", held=held, warm=13)
    bad = [r for r in res["records"] if not r["ok"]]
    assert res["ok"], bad
    assert res["kills_after_forgetting"] == res["kills"] == 6
    assert res["final"]["memories"] == len(held[-1]) < 900 and res["final"]["same_codes_as_unkilled"]
    held[-1] = held[-1][1:]                                               # a store that holds one memory too many is caught
    r = KL.check_store(str(tmp_path / f"store{res['completed_rounds']}"), X.astype(np.float16), batch, budget, n // batch,
                       X[:3], held)
    assert not r["ok"]
