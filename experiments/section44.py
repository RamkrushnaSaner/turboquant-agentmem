"""Engine for the paper's §4.4: nearest-neighbour search (Recall@1@k) and quantization time.

Paper: "Recall@1@k measures how often the true top inner-product result appears among the top-k
approximate results"; 100,000-vector database (also PQ's training set), b ∈ {2, 4} (the paper's PQ
description), TurboQuant vs PQ (LUT256) vs RaBitQ. The paper does not say which TurboQuant variant
it used, so both are run (A23).

Ground truth: exact inner products in float64 (no float32 near-tie ambiguity). If several database
vectors share the maximum (exact duplicates), any of them counts as the true top result (A24).
"""
from __future__ import annotations

import time

import numpy as np
import torch

from turboquant.index import TurboQuantIndex
from turboquant.seeding import derive_seed

from .baselines import GPUProductQuantizer, faiss_pq, faiss_rabitq, sync, topk_from_decoded

__all__ = ["KS", "ground_truth", "recall_at_k", "run_turboquant", "run_pq_gpu", "run_dataset", "time_median", "aggregate"]

KS = (1, 2, 4, 8, 16, 32, 64)
TIE_CANDIDATES = 8


def ground_truth(X: torch.Tensor, Q: torch.Tensor, db_chunk: int = 8192, query_chunk: int = 1024) -> dict:
    """Exact top-TIE_CANDIDATES inner products in float64; `valid` marks every id tied with the maximum."""
    m = Q.shape[0]
    Q64 = Q.double()
    best_v = torch.full((m, TIE_CANDIDATES), -np.inf, dtype=torch.float64, device=Q.device)
    best_i = torch.full((m, TIE_CANDIDATES), -1, dtype=torch.int64, device=Q.device)
    for s in range(0, X.shape[0], db_chunk):
        Xc = X[s:s + db_chunk].double()
        for t in range(0, m, query_chunk):
            sc = Q64[t:t + query_chunk] @ Xc.T
            v, i = sc.topk(min(TIE_CANDIDATES, sc.shape[1]), dim=1)
            v = torch.cat([best_v[t:t + query_chunk], v], 1)
            i = torch.cat([best_i[t:t + query_chunk], i + s], 1)
            top = v.topk(TIE_CANDIDATES, dim=1)
            best_v[t:t + query_chunk] = top.values
            best_i[t:t + query_chunk] = i.gather(1, top.indices)
    valid = best_v >= best_v[:, :1] - 1e-12 * best_v[:, :1].abs().clamp_min(1.0)
    return {"ids": best_i, "vals": best_v, "valid": valid,
            "n_ties": int((valid.sum(1) > 1).sum()), "max_tie": int(valid.sum(1).max())}


def recall_at_k(gt: dict, retrieved: torch.Tensor, ks=KS) -> dict:
    """Fraction of queries whose true top inner-product result is among the first k retrieved ids."""
    retrieved = torch.as_tensor(retrieved, device=gt["ids"].device)
    out = {}
    for k in ks:
        hit = (retrieved[:, :k, None] == gt["ids"][:, None, :]) & gt["valid"][:, None, :]
        out[k] = hit.any(dim=2).any(dim=1).double().mean().item()
    return out


def time_median(fn, device, reps: int = 3) -> float:
    ts = []
    for _ in range(reps):
        sync(device)
        t = time.perf_counter()
        fn()
        sync(device)
        ts.append(time.perf_counter() - t)
    return float(np.median(ts))


def run_turboquant(X, Q, gt, b, variant, seed, device, k_max=64) -> dict:
    index = TurboQuantIndex(X.shape[1], b, variant, seed=seed, device=device)
    sync(device); t = time.perf_counter()
    index.add(X)
    sync(device); t_add = time.perf_counter() - t
    sync(device); t = time.perf_counter()
    _, ids = index.search(Q, k_max)
    sync(device); t_search = time.perf_counter() - t
    # consistency on real data: streamed top-k = top-k of the full score matrix (first 50 queries)
    sub = Q[:50]
    v_full = index.scores(sub).topk(k_max, dim=1).values
    v_srch, _ = index.search(sub, k_max)
    consistent = bool(torch.allclose(v_full, v_srch, rtol=1e-5, atol=1e-5))
    return {"recall": recall_at_k(gt, ids), "add_s": t_add, "search_s": t_search, "seed": seed,
            "bytes_per_vector": index.nbytes() / index.ntotal, "formula_bits": index.bits_per_vector(),
            "search_consistent": consistent}


def run_pq_gpu(X, Q, gt, b, device, k_max=64, seed=1234) -> dict:
    pq = GPUProductQuantizer(X.shape[1], b, seed=seed, device=device)
    sync(device); t = time.perf_counter()
    pq.train(X)
    sync(device); t_train = time.perf_counter() - t
    sync(device); t = time.perf_counter()
    codes = pq.encode(X)
    sync(device); t_enc = time.perf_counter() - t
    rows = max(1, (1 << 24) // X.shape[1])

    def chunks():
        for s in range(0, codes.shape[0], rows):
            yield s, pq.decode(codes[s:s + rows])

    sync(device); t = time.perf_counter()
    _, ids = topk_from_decoded(Q, chunks(), k_max)
    sync(device); t_search = time.perf_counter() - t
    Xh = torch.cat([x for _, x in chunks()])
    mse = ((X - Xh) ** 2).sum(1).mean().item()
    return {"recall": recall_at_k(gt, ids), "train_s": t_train, "encode_s": t_enc, "search_s": t_search,
            "bytes_per_vector": pq.code_bytes_per_vector(), "codebook_bytes": pq.codebook_bytes(),
            "train_mse": mse, "objective": pq.objective, "n_splits": pq.n_splits, "seed": seed}


def _faiss_result(res, gt):
    out = {k: v for k, v in res.items() if k not in ("ids", "scores")}
    out["recall"] = recall_at_k(gt, torch.from_numpy(res["ids"]))
    return out


def aggregate(runs: list) -> dict:
    """Mean recall over runs (independent seeds) with min/max; other fields from the first run."""
    out = {k: v for k, v in runs[0].items() if k != "recall"}
    out["recall"] = {k: float(np.mean([r["recall"][k] for r in runs])) for k in KS}
    out["recall_min"] = {k: float(min(r["recall"][k] for r in runs)) for k in KS}
    out["recall_max"] = {k: float(max(r["recall"][k] for r in runs)) for k in KS}
    out["runs"] = runs
    return out


def run_dataset(name: str, X: torch.Tensor, Q: torch.Tensor, bits=(2, 4), device=None, seeds=(0, 1, 2),
                faiss_pq_cpu=False, log=print) -> dict:
    """All methods on one dataset (X, Q float32 on `device`). TurboQuant and PQ are random (rotation /
    k-means initialisation), so each is run with len(seeds) independent seeds and averaged; FAISS's
    RaBitQ uses FAISS's fixed random rotation (one run)."""
    t0 = time.time()
    gt = ground_truth(X, Q)
    log(f"  [{name}] ground truth: {gt['n_ties']} queries with tied maxima (max tie size {gt['max_tie']})")
    out = {"ties": {"n": gt["n_ties"], "max": gt["max_tie"]}, "seeds": list(seeds), "methods": {}}
    for b in bits:
        for variant in ("mse", "prod"):
            runs = [run_turboquant(X, Q, gt, b, variant, derive_seed(7000, name, variant, b, s), device) for s in seeds]
            r = out["methods"][f"turboquant_{variant}_b{b}"] = aggregate(runs)
            log(f"  [{name}] TurboQuant_{variant} b={b}: R@1@1 {r['recall'][1]:.3f}, R@1@64 {r['recall'][64]:.3f} "
                f"({time.time() - t0:.0f} s)")
        runs = []
        for s in seeds:
            pq = run_pq_gpu(X, Q, gt, b, device, seed=derive_seed(1234, name, b, s))
            runs.append(pq)
        r = out["methods"][f"pq_b{b}"] = aggregate(runs)
        log(f"  [{name}] PQ (GPU k-means) b={b}: R@1@1 {r['recall'][1]:.3f}, train {r['train_s']:.1f} s "
            f"({time.time() - t0:.0f} s)")
        r = out["methods"][f"rabitq_b{b}"] = aggregate([_faiss_result(faiss_rabitq(X, Q, b, 64), gt)])
        log(f"  [{name}] RaBitQ (FAISS) b={b}: R@1@1 {r['recall'][1]:.3f} ({time.time() - t0:.0f} s)")
        if faiss_pq_cpu:
            runs = [_faiss_result(faiss_pq(X, Q, b, 64, max_points_per_centroid=None, seed=1 + s), gt) for s in seeds]
            r = out["methods"][f"pq_faiss_b{b}"] = aggregate(runs)
            log(f"  [{name}] PQ (FAISS CPU, validation) b={b}: R@1@1 {r['recall'][1]:.3f}, train {r['train_s']:.1f} s "
                f"({time.time() - t0:.0f} s)")
    out["seconds"] = round(time.time() - t0, 1)
    return out
