"""What C2 holds the memory store against (protocol docs/AGENTMEM_P3_PROTOCOL.md §2): exact search with one memory per task
over complete rankings, and a separate implementation of what a store that forgets must still hold.

Nothing here uses the store or C1's search code.
"""
from __future__ import annotations

import hashlib

import numpy as np

MASK64 = (1 << 64) - 1


# ---------------------------------------------------------------------------------- exact search
def exact_lists(X: np.ndarray, Q: np.ndarray, repo: np.ndarray, q_repo, task: np.ndarray, masks: dict, k: int,
                device, chunk: int = 64) -> dict:
    """{mask name: {"plain", "distinct": (questions, k) rows, −1 = none}}. X: (n, d) float16; Q: (questions, d) float32;
    masks: name → (n,) bool, the memories that exist. A question searches the memories of its repository (q_repo; None:
    all of them). Scores are float64, rounded to 2⁻⁴⁰ as in C1, ties go to the lower row. distinct: for each task its
    best memory, then the best k of those."""
    import torch

    m = len(Q)
    out = {a: {kind: np.full((m, k), -1, np.int64) for kind in ("plain", "distinct")} for a in masks}
    scopes = [(None, np.arange(m))] if q_repo is None else [(r, np.flatnonzero(q_repo == r)) for r in np.unique(q_repo)]
    exists = np.logical_or.reduce(list(masks.values()))
    for r, qi in scopes:
        rows = np.flatnonzero(exists if r is None else exists & (repo == r))
        if not len(rows):
            continue
        R = len(rows)
        rows_t = torch.as_tensor(rows, device=device)
        x16 = torch.as_tensor(np.asarray(X[rows]), device=device)
        codes, t = np.unique(task[rows], return_inverse=True)
        t = torch.as_tensor(t.reshape(-1), device=device)
        have = {a: torch.as_tensor(v[rows], device=device) for a, v in masks.items()}
        size = chunk if R <= 100_000 else 16
        for s in range(0, len(qi), size):
            qq = qi[s:s + size]
            q = torch.as_tensor(np.asarray(Q[qq]), device=device).double().T
            S = torch.cat([(x16[a:a + 65536].double() @ q).T for a in range(0, R, 65536)], dim=1)
            order = torch.sort((S * 2.0**40).round(), dim=1, descending=True, stable=True)[1]
            t_sorted = t[order]
            place = torch.arange(R, device=device).expand(len(qq), R)
            for a, h in have.items():
                at = torch.where(h[order], place, R)                       # its place in the ranking; R: not there
                first = torch.full((len(qq), len(codes)), R, dtype=torch.int64, device=device)
                first.scatter_reduce_(1, t_sorted, at, "amin")
                for kind, p in (("plain", at), ("distinct", first)):
                    L = min(k, p.shape[1])
                    best = torch.topk(p, L, dim=1, largest=False, sorted=True)[0]
                    got = torch.where(best < R, rows_t[order.gather(1, best.clamp(max=R - 1))], -1)
                    out[a][kind][qq, :L] = got.cpu().numpy()
    return out


def recall(got: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Per question: the share of the reference's memories that are among those returned (1 where it has none)."""
    hit = ((ref[:, :, None] == got[:, None, :]).any(2) & (ref >= 0)).sum(1)
    n = (ref >= 0).sum(1)
    return np.where(n > 0, hit / np.maximum(n, 1), 1.0)


# ---------------------------------------------------------------------------------- what a store that forgets holds
def priority(i: int, seed: int) -> int:
    """SplitMix64, element i, started at the hash of the seed, in plain integers."""
    start = int.from_bytes(hashlib.blake2b(b"forget %d" % seed, digest_size=8).digest(), "little")
    z = (start + i * 0x9E3779B97F4A7C15) & MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return z ^ (z >> 31)


def capacity_1bit(d: int, budget: float) -> int:
    """Memories that fit at 1 bit: rotation (d × d float32), two centroids, then d/8 bytes, a norm and an id each."""
    n = int((budget - 4 * d * d - 8) // (d // 8 + 12))
    return max(0, n)


def held_after(sizes: list, d: int, budget: float, seed: int) -> list:
    """For memories numbered 0, 1, 2, … that arrive in batches of these sizes: the sorted ids a forgetting store holds
    after each batch. Over its 1-bit capacity it goes down to 90 % of it, keeping the highest priorities."""
    cap = capacity_1bit(d, budget)
    room = int(0.9 * cap)
    p = [priority(i, seed) for i in range(sum(sizes))]
    held, out, n = [], [], 0
    for s in sizes:
        held = held + list(range(n, n + s))
        n += s
        if len(held) > cap:
            held = sorted(sorted(held, key=p.__getitem__, reverse=True)[:room])
        out.append(np.asarray(held, np.int64))
    return out
