"""Baselines for the paper's §4.4: Product Quantization (LUT256) and RaBitQ.

PQ — the paper: "LUT256 (256 codewords) … At 2 bits PQ groups 4 coordinates per lookup, at 4 bits 2",
codebooks built with k-means on the 100,000-vector training set (= the database). So PQ at b bits per
coordinate has M = b·d/8 sub-quantizers of dimension 8/b with 256 centroids each: exactly b·d bits per
vector, the same index bits as TurboQuant. The paper's own AVX2 lookup-table code is not public; the
SIMD code changes speed, not the quantizer. Scores are the asymmetric (ADC) inner products <q, x̂>.

`GPUProductQuantizer` re-implements FAISS's k-means (faiss/Clustering.cpp, defaults) on the GPU,
because FAISS-CPU training at d = 1536/3072 takes hours on Colab's 2 cores (ASSUMPTIONS A20):
  init: k distinct random training points; 25 Lloyd iterations (assign by L2, centroid = mean);
  empty clusters: FAISS's split rule (copy a cluster chosen with probability ∝ size − 1, perturb
  the two copies by factors 1 ± 1/1024 in alternating coordinates, split the count).
Difference from the FAISS default, stated: all training points are used (FAISS subsamples to
256·256 = 65,536 by default; the paper says it trained on its 100,000 points). Validated against
FAISS in tests and in the Stage 7 report (GloVe-200, where FAISS-CPU is fast).

RaBitQ — FAISS ≥ 1.13.1 multi-bit RaBitQ (`IndexRaBitQ`, nb_bits = b) behind FAISS's random
rotation ("RR,RaBitQ{b}"), queries kept in float32 (qb = 0, the most accurate setting).
Its per-vector correction factors are extra bytes (reported; the paper did not count them either).
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from turboquant.seeding import derive_seed

__all__ = ["GPUProductQuantizer", "pq_layout", "faiss_pq", "faiss_rabitq", "topk_from_decoded", "sync"]

KSUB = 256                      # LUT256
SPLIT_EPS = 1.0 / 1024.0        # faiss/Clustering.cpp


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def pq_layout(d: int, b: int) -> tuple[int, int]:
    """(M, dsub) for b bits per coordinate with 8-bit (256-codeword) sub-quantizers."""
    if (b * d) % 8 or 8 % b:
        raise ValueError(f"PQ with 8-bit codes needs b | 8 and 8 | b·d (d={d}, b={b})")
    M = b * d // 8
    if d % M:
        raise ValueError(f"d={d} is not divisible into M={M} sub-vectors")
    return M, d // M


class GPUProductQuantizer:
    """dsub / ksub default to the paper's LUT256 layout (pq_layout); A4's 3-bit PQ passes dsub=2, ksub=64
    (6-bit codes), still b·d bits per vector."""

    def __init__(self, d: int, b: int, niter: int = 25, seed: int = 1234, max_train_points: int | None = None,
                 device=None, max_chunk_elements: int = 1 << 26, dsub: int | None = None, ksub: int = KSUB):
        self.d, self.b = d, b
        if dsub is None:
            self.M, self.dsub = pq_layout(d, b)
        else:
            if d % dsub or not 2 <= ksub <= 256:
                raise ValueError(f"d={d} must split into sub-vectors of {dsub}; 2 ≤ ksub ≤ 256")
            self.M, self.dsub = d // dsub, dsub
        self.ksub = ksub
        self.niter, self.seed, self.max_train_points = niter, seed, max_train_points
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.max_chunk_elements = max_chunk_elements
        self.centroids = None            # (M, ksub, dsub) float32
        self.objective = []              # mean squared error per iteration (before the update)
        self.n_splits = 0

    # ------------------------------------------------------------------ helpers
    def _rows_per_chunk(self):
        return max(1, self.max_chunk_elements // (self.M * self.ksub))

    def _assign(self, Xs, C):
        """Xs (nc, M, dsub), C (M, K, dsub) → nearest centroid (M, nc) and squared distances (M, nc)."""
        xb = Xs.permute(1, 0, 2)                                         # (M, nc, dsub)
        cn = (C * C).sum(-1)                                             # (M, K)
        dist = cn[:, None, :] - 2.0 * torch.bmm(xb, C.transpose(1, 2))   # + ||x||² (constant per row)
        dmin, a = dist.min(dim=-1)
        return a, dmin + (xb * xb).sum(-1)

    # ------------------------------------------------------------------ training (FAISS k-means, batched)
    def train(self, X: torch.Tensor, init_centroids: torch.Tensor | None = None) -> "GPUProductQuantizer":
        """FAISS-style k-means per sub-quantizer. init_centroids (M, 256, dsub) overrides the random
        initial centroids (for tests)."""
        X = X.to(self.device, torch.float32)
        n = X.shape[0]
        g = torch.Generator(device="cpu").manual_seed(derive_seed(self.seed, "pq_train"))
        if self.max_train_points is not None and n > self.max_train_points:
            X = X[torch.randperm(n, generator=g)[: self.max_train_points].to(self.device)]
            n = X.shape[0]
        if n < self.ksub:
            raise ValueError(f"need at least {self.ksub} training points")
        Xs = X.view(n, self.M, self.dsub)
        if init_centroids is None:
            init = torch.randperm(n, generator=g)[:self.ksub].to(self.device)
            C = Xs[init].permute(1, 0, 2).contiguous()                   # (M, K, dsub)
        else:
            C = init_centroids.to(self.device, torch.float32).clone()
        rng = np.random.default_rng(derive_seed(self.seed, "pq_split"))
        offs = (torch.arange(self.M, device=self.device) * self.ksub)[:, None]
        rows = self._rows_per_chunk()
        self.objective = []
        for _ in range(self.niter):
            sums = torch.zeros(self.M * self.ksub, self.dsub, dtype=torch.float64, device=self.device)
            counts = torch.zeros(self.M * self.ksub, dtype=torch.float64, device=self.device)
            obj = 0.0
            for s in range(0, n, rows):
                xs = Xs[s:s + rows]
                a, dmin = self._assign(xs, C)
                flat = (a + offs).reshape(-1)
                sums.index_add_(0, flat, xs.permute(1, 0, 2).reshape(-1, self.dsub).double())
                counts.index_add_(0, flat, torch.ones_like(flat, dtype=torch.float64))
                obj += dmin.double().sum().item()
            self.objective.append(obj / n)
            counts = counts.view(self.M, self.ksub)
            newC = (sums.view(self.M, self.ksub, self.dsub) / counts.clamp_min(1)[..., None]).float()
            empty = counts == 0
            if bool(empty.any()):
                newC, counts = self._split(newC, counts, empty, n, rng)
            C = newC
        self.centroids = C
        return self

    def _split(self, C, counts, empty, n, rng):
        """FAISS split_clusters, per sub-quantizer (rare: only when a centroid received no points)."""
        C, counts = C.cpu().numpy(), counts.cpu().numpy()
        for m, ci in zip(*np.nonzero(empty.cpu().numpy())):
            cj = 0
            while True:
                p = (counts[m, cj] - 1.0) / float(n - self.ksub)
                if rng.random() < p:
                    break
                cj = (cj + 1) % self.ksub
            C[m, ci] = C[m, cj]
            sign = np.where(np.arange(self.dsub) % 2 == 0, 1.0, -1.0)
            C[m, ci] *= 1 + sign * SPLIT_EPS
            C[m, cj] *= 1 - sign * SPLIT_EPS
            counts[m, ci] = counts[m, cj] // 2
            counts[m, cj] -= counts[m, ci]
            self.n_splits += 1
        return torch.from_numpy(C).to(self.device), torch.from_numpy(counts).to(self.device)

    # ------------------------------------------------------------------ encode / decode
    def encode(self, X: torch.Tensor) -> torch.Tensor:
        X = X.to(self.device, torch.float32)
        n = X.shape[0]
        out = torch.empty(n, self.M, dtype=torch.uint8, device=self.device)
        rows = self._rows_per_chunk()
        for s in range(0, n, rows):
            a, _ = self._assign(X[s:s + rows].view(-1, self.M, self.dsub), self.centroids)
            out[s:s + rows] = a.T.to(torch.uint8)
        return out

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """x̂: concatenation of the selected sub-centroids (n, d). <q, x̂> is exactly the ADC score."""
        m = torch.arange(self.M, device=self.device)
        return self.centroids[m[None, :], codes.long()].reshape(codes.shape[0], self.d)

    def code_bits(self) -> int:
        return int(round(math.log2(self.ksub)))

    def code_bytes_per_vector(self) -> int:
        return self.M * self.code_bits() // 8               # LUT256: one byte per sub-quantizer = b·d/8

    def codebook_bytes(self) -> int:
        return self.M * self.ksub * self.dsub * 4           # float32 codebooks, stored once


def topk_from_decoded(Q: torch.Tensor, decoded_chunks, k: int, query_chunk: int = 1024):
    """Exact top-k of <q, x̂> over decoded chunks [(first_id, X̂_chunk)]. Returns (values, ids)."""
    m = Q.shape[0]
    dev = Q.device
    best_v = torch.full((m, k), -math.inf, device=dev)
    best_i = torch.full((m, k), -1, dtype=torch.int64, device=dev)
    for start, Xh in decoded_chunks:
        for s in range(0, m, query_chunk):
            sc = Q[s:s + query_chunk] @ Xh.T
            v, i = sc.topk(min(k, sc.shape[1]), dim=1)
            v = torch.cat([best_v[s:s + query_chunk], v], 1)
            i = torch.cat([best_i[s:s + query_chunk], i + start], 1)
            top = v.topk(k, dim=1)
            best_v[s:s + query_chunk] = top.values
            best_i[s:s + query_chunk] = i.gather(1, top.indices)
    return best_v, best_i


# ---------------------------------------------------------------------------------- FAISS (CPU)
def _np32(x):
    return np.ascontiguousarray(x.detach().cpu().numpy() if torch.is_tensor(x) else x, dtype=np.float32)


def faiss_pq(X, Q, b: int, k: int, max_points_per_centroid: int | None = 256, seed: int = 1234) -> dict:
    """FAISS IndexPQ (M = b·d/8 sub-quantizers × 8 bits, inner product, ADC search).
    max_points_per_centroid=256 is FAISS's default (trains on 65,536 points); None uses all points."""
    import faiss

    X, Q = _np32(X), _np32(Q)
    d = X.shape[1]
    M, _ = pq_layout(d, b)
    index = faiss.IndexPQ(d, M, 8, faiss.METRIC_INNER_PRODUCT)
    if max_points_per_centroid is None:
        index.pq.cp.max_points_per_centroid = (X.shape[0] + KSUB - 1) // KSUB + 1
    else:
        index.pq.cp.max_points_per_centroid = max_points_per_centroid
    index.pq.cp.seed = seed
    t = time.perf_counter(); index.train(X); t_train = time.perf_counter() - t
    t = time.perf_counter(); index.add(X); t_add = time.perf_counter() - t
    t = time.perf_counter(); D, I = index.search(Q, k); t_search = time.perf_counter() - t
    mse = float(((X - index.reconstruct_n(0, X.shape[0])) ** 2).sum(1).mean())
    return {"ids": I.astype(np.int64), "scores": D, "train_s": t_train, "encode_s": t_add, "search_s": t_search,
            "bytes_per_vector": index.sa_code_size(), "threads": faiss.omp_get_max_threads(),
            "faiss": faiss.__version__, "train_mse": mse}


def faiss_rabitq(X, Q, b: int, k: int) -> dict:
    """FAISS multi-bit RaBitQ with FAISS's random rotation, float32 queries (qb = 0)."""
    import faiss

    X, Q = _np32(X), _np32(Q)
    d = X.shape[1]
    index = faiss.index_factory(d, f"RR,RaBitQ{b}", faiss.METRIC_INNER_PRODUCT)
    inner = faiss.downcast_index(index.index)
    inner.qb = 0
    t = time.perf_counter(); index.train(X); t_train = time.perf_counter() - t
    t = time.perf_counter(); index.add(X); t_add = time.perf_counter() - t
    t = time.perf_counter(); D, I = index.search(Q, k); t_search = time.perf_counter() - t
    return {"ids": I.astype(np.int64), "scores": D, "train_s": t_train, "encode_s": t_add, "search_s": t_search,
            "bytes_per_vector": inner.code_size, "threads": faiss.omp_get_max_threads(), "faiss": faiss.__version__}
