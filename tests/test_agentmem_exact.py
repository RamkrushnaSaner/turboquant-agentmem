"""What C2 holds the store against (experiments/agentmem_exact.py): the exact lists equal a walk in plain Python, and the
expected contents of a forgetting store follow the rule as the protocol states it."""
import numpy as np
import pytest
import torch

from agentmem import rule as AR
from agentmem.store import keep_priority
from experiments import agentmem_exact as EX


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a CUDA GPU"))])
def test_exact_lists_equal_a_plain_walk(device):
    rng = np.random.default_rng(0)
    n, d = 400, 32
    X = rng.standard_normal((n, d)).astype(np.float16)
    X[50:60] = X[7]                                                        # exact ties: the lower row first
    Q = np.vstack([X[7], rng.standard_normal((19, d))]).astype(np.float32)
    repo, q_repo = rng.integers(0, 3, n), rng.integers(0, 4, 20)            # repository 3 has no memory
    repo[50:60] = repo[7] = q_repo[0] = 1
    task = np.sort(rng.integers(0, 60, n))
    masks = {"all": np.ones(n, bool), "few": rng.random(n) < 0.03, "none": np.zeros(n, bool)}
    for scope in (q_repo, None):
        got = EX.exact_lists(X, Q, repo, scope, task, masks, 5, torch.device(device), chunk=7)
        for name, mask in masks.items():
            for q in range(20):
                rows = [i for i in range(n) if mask[i] and (scope is None or repo[i] == q_repo[q])]
                s = {i: float(X[i].astype(np.float64) @ Q[q].astype(np.float64)) for i in rows}
                walk = sorted(rows, key=lambda i: (-s[i], i))
                plain, distinct, seen = walk[:5], [], set()
                for i in walk:
                    if task[i] not in seen:
                        seen.add(task[i])
                        distinct.append(i)
                for kind, want in (("plain", plain), ("distinct", distinct[:5])):
                    assert got[name][kind][q].tolist() == want + [-1] * (5 - len(want)), (name, kind, q)
    assert (got["none"]["plain"] == -1).all()


def test_recall():
    ref = np.array([[1, 2, 3], [4, -1, -1], [-1, -1, -1], [5, 6, 7]])
    got = np.array([[3, 1, 9], [4, -1, -1], [-1, -1, -1], [-1, -1, -1]])
    assert np.allclose(EX.recall(got, ref), [2 / 3, 1, 1, 0])


def test_expected_contents_of_a_forgetting_store():
    d, seed, budget = 64, 5, AR.tq_bytes(300, 64, 1)
    assert EX.capacity_1bit(d, budget) == AR.capacity(d, budget) == 300
    assert EX.capacity_1bit(d, budget - 1) == AR.capacity(d, budget - 1) == 299 and AR.capacity(d, 10) == 0
    assert [EX.priority(i, seed) for i in range(99)] == keep_priority(np.arange(99), seed).tolist()
    held = EX.held_after([100, 200, 1, 29, 1, 400], d, budget, seed)
    assert [len(h) for h in held] == [100, 300, 270, 299, 300, 270]
    p = keep_priority(np.arange(731), seed)
    assert held[1].tolist() == list(range(300)) and np.array_equal(held[2], np.sort(np.argsort(p[:301])[-270:]))
    assert np.array_equal(held[5], np.sort(np.argsort(p)[-270:]))            # as if all had come at once
