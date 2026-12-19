"""AgentMem Phase 1 · A4 — equal budgets, search, metrics and statistics (protocol §8–§10, §14).

* Budgets: B × n × (4d + 8) bytes; a format keeps the longest prefix of an order of attempts that fits (fixed overhead +
  per-memory bytes, id included). Five orders, the same for every format; larger budgets keep supersets.
* Search: every question ranks memories by score (descending; ties: lower memory row first) within its repository
  (primary) and over the whole memory; for each order and budget the first 10 *kept* memories are its answer.
* Metrics per question (L1 unless named): Hit@1/5/10, MRR@10, nDCG@10, Hit@5 for L2 and L3, coverage; Recall@5 against
  exact search (whole memory, budget 1). "+ re-check" formats re-rank the first 20 kept memories by exact score.
* Statistics: per-question score = mean over orders × runs; paired bootstrap over questions, 2,000 resamples.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from turboquant.seeding import derive_seed

from . import agentmem_formats as F

BUDGETS = (1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0)
BUDGET_NAMES = ("1/32", "1/16", "1/8", "1/4", "1/2", "1")
N_ORDERS = 5
K = 10
METRICS = ("hit1", "hit5", "hit10", "mrr10", "ndcg10", "hit5_L2", "hit5_L3", "covered")
M_IDX = {m: i for i, m in enumerate(METRICS)}
QUERY_CHUNK = 64
WHOLE_DEPTH = 4096
BOOT = 2000
EVAL_VERSION = "a4-eval-1"
LABELS = ("L1", "L2", "L3")


@dataclass
class Context:
    n: int
    d_full: int
    attempt_of_row: np.ndarray            # (n,) attempt index of each memory
    sizes: np.ndarray                     # (n_attempts,) memories per attempt
    mem_repo: np.ndarray                  # (n,) int repository code
    q_repo: np.ndarray                    # (m,) int repository code
    labels: dict                          # L → list of sorted row arrays per question
    n_rel: np.ndarray                     # (m,) L1-relevant memories in the full store
    order_rank: np.ndarray                # (O, n) attempt rank of each memory's attempt in order o
    cumsteps: np.ndarray                  # (O, n_attempts) memories kept after the first t+1 attempts
    keys: dict                            # L → sorted int64 keys q·n + row
    minrank: np.ndarray                   # (O, m) smallest attempt rank among a question's L1 rows (n_att if none)
    Xexact: np.ndarray | None = None      # (n, d) float16 stored vectors, for exact float64 scores
    Qexact: np.ndarray | None = None      # (m, d) float32 questions
    s5: np.ndarray | None = None          # (m,) 5th-highest exact score (float64)

    @property
    def m(self) -> int:
        return len(self.q_repo)

    @property
    def total_bytes(self) -> float:
        return float(self.n) * (4 * self.d_full + F.ID_BYTES)


def make_context(traj_id, mem_repo, q_repo, labels: dict, d_full: int, seed: int = F.BASE_SEED) -> Context:
    traj_id = np.asarray(traj_id, dtype=object)
    uniq, attempt_of_row = np.unique(traj_id, return_inverse=True)
    sizes = np.bincount(attempt_of_row, minlength=len(uniq)).astype(np.int64)
    repos = {r: i for i, r in enumerate(sorted(set(mem_repo) | set(q_repo)))}
    mr = np.array([repos[r] for r in mem_repo], dtype=np.int32)
    qr = np.array([repos[r] for r in q_repo], dtype=np.int32)
    n, na, m = len(mr), len(uniq), len(qr)
    order_rank = np.empty((N_ORDERS, n), dtype=np.int32)
    cumsteps = np.empty((N_ORDERS, na), dtype=np.int64)
    att_rank = np.empty((N_ORDERS, na), dtype=np.int32)
    for o in range(N_ORDERS):
        perm = np.random.default_rng(derive_seed(seed, f"a4-order-{o}")).permutation(na)
        att_rank[o, perm] = np.arange(na, dtype=np.int32)
        order_rank[o] = att_rank[o][attempt_of_row]
        cumsteps[o] = np.cumsum(sizes[perm])
    keys = {L: np.sort(np.concatenate([q * n + np.asarray(rows, dtype=np.int64) for q, rows in enumerate(labels[L])]
                                      or [np.zeros(0, dtype=np.int64)])) for L in LABELS}
    n_rel = np.array([len(x) for x in labels["L1"]], dtype=np.int64)
    minrank = np.full((N_ORDERS, m), na, dtype=np.int64)
    for q, rows in enumerate(labels["L1"]):
        if len(rows):
            minrank[:, q] = order_rank[:, np.asarray(rows)].min(axis=1)
    return Context(n, d_full, attempt_of_row.astype(np.int64), sizes, mr, qr, labels, n_rel, order_rank, cumsteps,
                   keys, minrank)


# ---------------------------------------------------------------------------------- budgets
def kept_attempts(ctx: Context, cost: dict) -> np.ndarray:
    """(O, B) number of attempts kept: the longest prefix with fixed + per_memory × memories ≤ budget."""
    out = np.zeros((N_ORDERS, len(BUDGETS)), dtype=np.int64)
    for j, B in enumerate(BUDGETS):
        room = B * ctx.total_bytes - cost["fixed"]
        cap = -1 if room < 0 else int(np.floor(room / cost["per_memory"] + 1e-9))
        for o in range(N_ORDERS):
            out[o, j] = 0 if cap < 0 else int(np.searchsorted(ctx.cumsteps[o], cap, side="right"))
    return out


def bytes_used(ctx: Context, cost: dict, T: np.ndarray) -> np.ndarray:
    """RAM used at each (order, budget); a format that keeps nothing (its fixed overhead alone exceeds the budget —
    only with tiny test data) is not deployed and uses nothing."""
    mem = np.where(T > 0, np.take_along_axis(ctx.cumsteps, np.maximum(T - 1, 0), axis=1), 0)
    return np.where(T > 0, cost["fixed"] + cost["per_memory"] * mem, 0)


# ---------------------------------------------------------------------------------- ranking → answers
def first_kept(ids: torch.Tensor, rank_o: torch.Tensor, T: int, k: int) -> tuple:
    """ids (m, L) ranked memory rows; rank_o (n,) attempt rank; kept = rank < T. Returns ((m, k) int64 numpy with −1
    padding, (m,) number found)."""
    keep = rank_o[ids] < T
    c = torch.cumsum(keep.to(torch.int32), dim=1)
    sel = keep & (c <= k)
    r, col = torch.nonzero(sel, as_tuple=True)
    out = torch.full((ids.shape[0], k), -1, dtype=torch.int64, device=ids.device)
    out[r, (c[r, col] - 1).long()] = ids[r, col]
    found = c[:, -1].clamp(max=k) if ids.shape[1] else torch.zeros(ids.shape[0], dtype=torch.int32, device=ids.device)
    return out.cpu().numpy(), found.cpu().numpy()


def first_kept_fast(ids: torch.Tensor, rank_o: torch.Tensor, T: int, k: int, prefix: int = 32768) -> tuple:
    """first_kept on the first `prefix` ranked memories; rows that find fewer than k there are redone on the full
    list (identical result: the first k kept memories of a prefix are the first k of the whole list)."""
    if ids.shape[1] <= prefix:
        return first_kept(ids, rank_o, T, k)
    top, found = first_kept(ids[:, :prefix], rank_o, T, k)
    short = np.flatnonzero(found < k)
    if len(short):
        t2, f2 = first_kept(ids[torch.as_tensor(short, device=ids.device)], rank_o, T, k)
        top[short], found[short] = t2, f2
    return top, found


def is_relevant(ctx: Context, qids: np.ndarray, top: np.ndarray, L: str) -> np.ndarray:
    keys = qids[:, None].astype(np.int64) * ctx.n + top
    pos = np.searchsorted(ctx.keys[L], keys)
    pos = np.minimum(pos, max(0, len(ctx.keys[L]) - 1))
    hit = (len(ctx.keys[L]) > 0) & (ctx.keys[L][pos] == keys) if len(ctx.keys[L]) else np.zeros_like(keys, bool)
    return hit & (top >= 0)


_DISC = 1.0 / np.log2(np.arange(2, K + 2))
_IDCG = np.concatenate([[0.0], np.cumsum(_DISC)])


def metrics(ctx: Context, qids: np.ndarray, top: np.ndarray, covered: np.ndarray) -> np.ndarray:
    """(m, len(METRICS)) for answers top (m, 10)."""
    rel = is_relevant(ctx, qids, top, "L1")
    out = np.zeros((len(qids), len(METRICS)), dtype=np.float32)
    for k, name in ((1, "hit1"), (5, "hit5"), (10, "hit10")):
        out[:, M_IDX[name]] = rel[:, :k].any(1)
    first = np.where(rel.any(1), rel.argmax(1), -1)
    out[:, M_IDX["mrr10"]] = np.where(first >= 0, 1.0 / np.maximum(first + 1, 1), 0.0)
    idcg = _IDCG[np.minimum(ctx.n_rel[qids], K)]
    dcg = (rel * _DISC[None, :]).sum(1)
    out[:, M_IDX["ndcg10"]] = np.where(idcg > 0, dcg / np.where(idcg > 0, idcg, 1), 0.0)
    out[:, M_IDX["hit5_L2"]] = is_relevant(ctx, qids, top[:, :5], "L2").any(1)
    out[:, M_IDX["hit5_L3"]] = is_relevant(ctx, qids, top[:, :5], "L3").any(1)
    out[:, M_IDX["covered"]] = covered
    return out


def exact64(ctx: Context, qids: np.ndarray, cand: np.ndarray, Q: np.ndarray | None = None) -> np.ndarray:
    """Exact float64 scores of candidates (m, c) (−1 → −inf). Q: questions to use (default ctx.Qexact)."""
    Q = ctx.Qexact if Q is None else Q
    safe = np.maximum(cand, 0)
    v = np.einsum("mcd,md->mc", ctx.Xexact[safe].astype(np.float64), Q[qids].astype(np.float64))
    return np.where(cand >= 0, v, -np.inf)


def recheck(ctx: Context, qids: np.ndarray, cand: np.ndarray) -> np.ndarray:
    """Re-rank candidates by exact score (descending; ties: lower row), keep the first 10."""
    s = exact64(ctx, qids, cand)
    o = np.lexsort((np.where(cand >= 0, cand, np.iinfo(np.int64).max), -s), axis=1)
    return np.take_along_axis(cand, o, axis=1)[:, :K]


def exact_reference(ctx: Context, X: torch.Tensor, Q: torch.Tensor) -> None:
    """ctx.s5: the 5th-highest exact (float64) score of each question over the whole memory (candidates: the top 64
    in float32, rescored in float64)."""
    s5 = np.empty(ctx.m)
    Xf = X.float()
    for s in range(0, ctx.m, QUERY_CHUNK):
        q = Q[s:s + QUERY_CHUNK].float()
        top = torch.topk(q @ Xf.T, min(64, ctx.n), dim=1).indices.cpu().numpy()
        qids = np.arange(s, s + q.shape[0])
        v = np.sort(exact64(ctx, qids, top), axis=1)[:, ::-1]
        s5[s:s + q.shape[0]] = v[:, min(4, v.shape[1] - 1)]
    ctx.s5 = s5


def recall5(ctx: Context, qids: np.ndarray, top: np.ndarray) -> np.ndarray:
    v = exact64(ctx, qids, top[:, :5])
    return (v >= ctx.s5[qids][:, None] - 1e-12).sum(1) / 5.0


# ---------------------------------------------------------------------------------- one unit
def evaluate(ctx: Context, built: F.Built, Q: torch.Tensor, device, log=print) -> dict:
    """Per format of the unit: {"repo": (O, B, m, M), "whole": (O, B, m, M), "recall5": (m,)}."""
    formats = list(built.costs)
    T = {f: kept_attempts(ctx, built.costs[f]) for f in formats}
    depth = {f: (2 * K if f.endswith("+rc") else K) for f in formats}
    res = {f: {"repo": np.zeros((N_ORDERS, len(BUDGETS), ctx.m, len(METRICS)), np.float32),
               "whole": np.zeros((N_ORDERS, len(BUDGETS), ctx.m, len(METRICS)), np.float32),
               "recall5": np.zeros(ctx.m, np.float32)} for f in formats}
    rank_t = torch.as_tensor(ctx.order_rank, device=device)
    covered = {f: ctx.minrank[:, None, :] < T[f][:, :, None] for f in formats}    # (O, B, m)

    def answer(scope, qids, ids, complete):
        need_deeper = np.zeros(len(qids), dtype=bool)
        for f in formats:
            for o in range(N_ORDERS):
                for j in range(len(BUDGETS)):
                    top, found = first_kept_fast(ids, rank_t[o], int(T[f][o, j]), depth[f])
                    if not complete:
                        total_kept = (ctx.order_rank[o] < T[f][o, j]).sum()
                        need_deeper |= found < min(depth[f], total_kept)
                    if f.endswith("+rc"):
                        top = recheck(ctx, qids, top)
                    res[f][scope][o, j, qids] = metrics(ctx, qids, top[:, :K], covered[f][o, j, qids])
                    if scope == "whole" and j == len(BUDGETS) - 1 and o == 0:
                        res[f]["recall5"][qids] = recall5(ctx, qids, top)
        return need_deeper

    # within the question's repository
    for r in np.unique(ctx.q_repo):
        qids = np.flatnonzero(ctx.q_repo == r)
        rows = np.flatnonzero(ctx.mem_repo == r)
        if len(rows) == 0:
            for f in formats:                                     # nothing to find: all zeros, coverage 0
                res[f]["repo"][:, :, qids] = 0
            continue
        step = len(qids) if built.faiss is not None else QUERY_CHUNK     # RaBitQ: one sub-index per repository
        for s in range(0, len(qids), step):
            qq = qids[s:s + step]
            sc = F.block_scores(built, Q[torch.as_tensor(qq, device=Q.device)], rows)
            order = torch.sort(sc, dim=1, descending=True, stable=True).indices
            ids = torch.as_tensor(rows, device=order.device)[order]
            answer("repo", qq, ids, True)
    # the whole memory
    for s in range(0, ctx.m, QUERY_CHUNK):
        qq = np.arange(s, min(ctx.m, s + QUERY_CHUNK))
        dep = WHOLE_DEPTH
        todo = qq
        while len(todo):
            ids, complete = F.whole_ranked(built, Q[torch.as_tensor(todo, device=Q.device)], dep)
            deeper = answer("whole", todo, ids.to(device), complete)
            todo = todo[deeper]
            dep *= 8
    return res


# ---------------------------------------------------------------------------------- statistics
def per_question(arrs: list) -> np.ndarray:
    """Runs of one format, each (O, B, m, M) → mean over runs and orders (B, m, M)."""
    return np.mean([a.mean(axis=0) for a in arrs], axis=0)


def label_mask(ctx: Context, L: str = "L1") -> np.ndarray:
    return np.array([len(x) > 0 for x in ctx.labels[L]])


def mean_of(v: np.ndarray, mask: np.ndarray) -> float:
    return float(v[mask].mean()) if mask.any() else float("nan")


def bootstrap_diff(a: np.ndarray, b: np.ndarray, mask: np.ndarray, seed: int = 7, n_boot: int = BOOT) -> dict:
    d = (a - b)[mask].astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi), "n": int(len(d))}


def bootstrap_mean(a: np.ndarray, mask: np.ndarray, seed: int = 7, n_boot: int = BOOT) -> dict:
    return bootstrap_diff(a, np.zeros_like(a), mask, seed, n_boot)
