"""Fast search over TurboQuant_mse codes (AgentMem Phase 2 · B1; protocol `docs/AGENTMEM_P2_PROTOCOL.md` §1).

The score of memory i for a question q is TurboQuant's own estimate (as in `TurboQuantMSE.inner_products`):

    sᵢ = ‖xᵢ‖ · ⟨Π q, c[idxᵢ]⟩

computed straight from the packed codes: no vector is ever decoded into memory.

* **Layout — bit-planes.** The b-bit index of every coordinate is split into b planes; plane k holds bit k of 32
  coordinates in one 32-bit word. Stored as a (b, d/32, n) int32 tensor, so for a given plane and word, neighbouring
  memories are neighbouring words (coalesced GPU loads). Exactly b·d/8 bytes per memory — the same as the library's
  packed format — plus the float32 norm.
* **GPU — one fused Triton kernel.** For a block of memories it loads the plane words, rebuilds the 32 indices of each
  word in registers, looks them up in the 2ᵇ-entry codebook and accumulates against the rotated question in float32.
  Batches of ≥ 16 questions use a matrix-product kernel that decodes each word once for the whole batch.
* **CPU / tests — plain PyTorch.** The same scores, decoding a chunk of memories at a time.
* **Re-check.** `recheck` re-ranks candidates by exact float64 score against a float16 copy (an array or `np.memmap`),
  ties to the lower row — the same computation as A5's re-check.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

__all__ = ["PlaneCodes", "to_planes", "from_planes", "from_index", "rotate", "scores", "search", "recheck",
           "triton_available", "DEFAULT_BLOCK"]

WORD = 32
DEFAULT_BLOCK = {"block_n": 128, "num_warps": 4}
_ROWS_PER_CHUNK = 16384


# ---------------------------------------------------------------------------------- layout
@dataclass
class PlaneCodes:
    """TurboQuant_mse codes in bit-plane layout, with what scoring needs."""
    planes: torch.Tensor      # (b, d/32, n) int32
    norms: torch.Tensor       # (n,) float32
    centroids: torch.Tensor   # (2ᵇ,) float32
    Pi: torch.Tensor          # (d, d) float32 rotation
    d: int
    b: int

    @property
    def n(self) -> int:
        return int(self.planes.shape[2])

    def nbytes_per_memory(self) -> int:
        """Codes and norm, measured from the stored tensors."""
        return (self.planes.numel() * self.planes.element_size() + self.norms.numel() * self.norms.element_size()) \
            // max(self.n, 1)

    def to(self, device) -> "PlaneCodes":
        return PlaneCodes(self.planes.to(device), self.norms.to(device), self.centroids.to(device),
                          self.Pi.to(device), self.d, self.b)


def _as_int32(words: torch.Tensor) -> torch.Tensor:
    """int64 values in [0, 2³²) → the int32 with the same 32 bits."""
    return torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)


def to_planes(idx: torch.Tensor, b: int) -> torch.Tensor:
    """Indices (n, d) uint8 in [0, 2ᵇ) → bit-planes (b, d/32, n) int32."""
    n, d = idx.shape
    if d % WORD:
        raise ValueError(f"d must be a multiple of {WORD}, got {d}")
    W = d // WORD
    out = torch.empty(b, W, n, dtype=torch.int32, device=idx.device)
    shifts = torch.arange(WORD, device=idx.device, dtype=torch.int64)
    for s in range(0, n, _ROWS_PER_CHUNK):
        c = idx[s:s + _ROWS_PER_CHUNK].to(torch.int64).reshape(-1, W, WORD)        # (r, W, 32)
        for k in range(b):
            words = (((c >> k) & 1) << shifts).sum(-1)                              # (r, W), < 2³²
            out[k, :, s:s + c.shape[0]] = _as_int32(words).T
    return out


def from_planes(planes: torch.Tensor, lo: int = 0, hi: int | None = None) -> torch.Tensor:
    """Bit-planes (b, d/32, n) → indices (hi − lo, d) uint8 for memories lo..hi."""
    b, W, n = planes.shape
    hi = n if hi is None else hi
    shifts = torch.arange(WORD, device=planes.device, dtype=torch.int64)
    idx = torch.zeros(hi - lo, W, WORD, dtype=torch.int64, device=planes.device)
    for k in range(b):
        words = planes[k, :, lo:hi].to(torch.int64).T & 0xFFFFFFFF                  # (r, W)
        idx |= ((words[:, :, None] >> shifts) & 1) << k
    return idx.reshape(hi - lo, W * WORD).to(torch.uint8)


def from_index(index) -> PlaneCodes:
    """A `TurboQuantIndex` (variant "mse") → its stored codes in bit-plane layout (the same codes, bit for bit)."""
    from .storage import unpack_mse_code

    if index.variant != "mse":
        raise ValueError("fast search covers TurboQuant_mse")
    q = index.quantizer
    parts, norms = [], []
    for c in index._chunks:
        code = unpack_mse_code(c)
        parts.append(to_planes(code.idx.to(q.device), index.b))
        norms.append(code.norm.reshape(-1).to(q.device, torch.float32))
    planes = torch.cat(parts, dim=2) if parts else torch.zeros(index.b, index.d // WORD, 0, dtype=torch.int32)
    return PlaneCodes(planes.contiguous(), torch.cat(norms) if norms else torch.zeros(0), q.centroids.float().contiguous(),
                      q.Pi.float().contiguous(), index.d, index.b)


def rotate(codes: PlaneCodes, queries: torch.Tensor) -> torch.Tensor:
    """Πq for questions (m, d), float32, contiguous — the library's `q @ Π.T`."""
    return (queries.to(codes.Pi.device, torch.float32) @ codes.Pi.T).contiguous()


# ---------------------------------------------------------------------------------- scores
def _scores_torch(codes: PlaneCodes, qrot: torch.Tensor) -> torch.Tensor:
    out = torch.empty(qrot.shape[0], codes.n, dtype=torch.float32, device=qrot.device)
    for s in range(0, codes.n, _ROWS_PER_CHUNK):
        e = min(codes.n, s + _ROWS_PER_CHUNK)
        Y = codes.centroids[from_planes(codes.planes, s, e).long()]                 # (r, d) float32
        out[:, s:e] = (qrot @ Y.T) * codes.norms[s:e]
    return out


_KERNELS = None
GEMM_ERROR = None          # set if the batch kernel could not be compiled here; batches then use one program row each


def triton_available() -> bool:
    """Triton is installed (checked without importing it: Triton's CPU interpreter, used by the tests, only works when
    TRITON_INTERPRET=1 is set before Triton's first import)."""
    import importlib.util

    return importlib.util.find_spec("triton") is not None


def _kernels():
    """Built on first use, so importing this module never imports Triton."""
    global _KERNELS
    if _KERNELS is not None:
        return _KERNELS
    import triton
    import triton.language as tl

    @triton.jit
    def gemv(P, NORM, QR, CB, OUT, n, W, sp_k, sp_w, sq, so,
             NBITS: tl.constexpr, BLOCK_N: tl.constexpr):
        pid = tl.program_id(0)
        qi = tl.program_id(1)
        offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < n
        t = tl.arange(0, 32)
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for w in range(0, W):
            q = tl.load(QR + qi * sq + w * 32 + t)                                       # (32,)
            idx = tl.zeros((BLOCK_N, 32), dtype=tl.int32)
            for k in tl.static_range(NBITS):
                word = tl.load(P + k * sp_k + w * sp_w + offs, mask=mask, other=0)      # (BLOCK_N,)
                idx += ((word[:, None] >> t[None, :]) & 1) << k
            v = tl.load(CB + idx)                                                        # (BLOCK_N, 32)
            acc += tl.sum(v * q[None, :], axis=1)
        nrm = tl.load(NORM + offs, mask=mask, other=0.0)
        tl.store(OUT + qi * so + offs, acc * nrm, mask=mask)

    @triton.jit
    def gemm(P, NORM, QR, CB, OUT, n, m, W, sp_k, sp_w, sq, so,
             NBITS: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr):
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_n = offs_n < n
        mask_m = offs_m < m
        t = tl.arange(0, 32)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for w in range(0, W):
            q = tl.load(QR + offs_m[:, None] * sq + w * 32 + t[None, :], mask=mask_m[:, None], other=0.0)
            idx = tl.zeros((BLOCK_N, 32), dtype=tl.int32)
            for k in tl.static_range(NBITS):
                word = tl.load(P + k * sp_k + w * sp_w + offs_n, mask=mask_n, other=0)
                idx += ((word[:, None] >> t[None, :]) & 1) << k
            v = tl.load(CB + idx)
            acc += tl.dot(q, tl.trans(v), input_precision="ieee")
        nrm = tl.load(NORM + offs_n, mask=mask_n, other=0.0)
        tl.store(OUT + offs_m[:, None] * so + offs_n[None, :], acc * nrm[None, :],
                 mask=mask_m[:, None] & mask_n[None, :])

    _KERNELS = {"gemv": gemv, "gemm": gemm}
    return _KERNELS


def _scores_triton(codes: PlaneCodes, qrot: torch.Tensor, block_n: int, num_warps: int, block_m: int = 16,
                   out: torch.Tensor | None = None) -> torch.Tensor:
    K = _kernels()
    m, n = qrot.shape[0], codes.n
    out = torch.empty(m, n, dtype=torch.float32, device=qrot.device) if out is None else out
    P = codes.planes
    W = P.shape[1]
    args = (P, codes.norms, qrot, codes.centroids, out)
    global GEMM_ERROR
    if m >= 16 and GEMM_ERROR is None:
        try:
            grid = (triton_cdiv(n, block_n), triton_cdiv(m, block_m))
            K["gemm"][grid](*args, n, m, W, P.stride(0), P.stride(1), qrot.stride(0), out.stride(0),
                            NBITS=codes.b, BLOCK_N=block_n, BLOCK_M=block_m, num_warps=num_warps)
            return out
        except Exception as e:                 # e.g. a GPU whose compiler rejects the float32 tl.dot: use gemv rows
            GEMM_ERROR = f"{type(e).__name__}: {str(e)[:300]}"
    grid = (triton_cdiv(n, block_n), m)
    K["gemv"][grid](*args, n, W, P.stride(0), P.stride(1), qrot.stride(0), out.stride(0),
                    NBITS=codes.b, BLOCK_N=block_n, num_warps=num_warps)
    return out


def triton_cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def scores(codes: PlaneCodes, queries: torch.Tensor | None = None, backend: str = "auto", qrot=None,
           block_n: int | None = None, num_warps: int | None = None) -> torch.Tensor:
    """(m, n) float32 scores ‖xᵢ‖·⟨Πq, c[idxᵢ]⟩. backend: "triton" (GPU, or Triton's interpreter), "torch", "auto"
    (Triton on a CUDA device when available)."""
    qrot = rotate(codes, queries) if qrot is None else qrot
    if backend == "auto":
        backend = "triton" if (qrot.is_cuda and triton_available()) else "torch"
    if backend == "torch":
        return _scores_torch(codes, qrot)
    return _scores_triton(codes, qrot, block_n or DEFAULT_BLOCK["block_n"], num_warps or DEFAULT_BLOCK["num_warps"])


def search(codes: PlaneCodes, queries: torch.Tensor, k: int, backend: str = "auto", **kw):
    """Top-k by TurboQuant score: (values (m, k) descending, ids (m, k) int64)."""
    s = scores(codes, queries, backend, **kw)
    return torch.topk(s, min(k, codes.n), dim=1)


# ---------------------------------------------------------------------------------- re-check
def recheck(copy, queries64: np.ndarray, cand: np.ndarray, keep: int = 10) -> np.ndarray:
    """Re-rank candidates (m, c) int64 (−1 = none) by exact float64 score against `copy` (n, d) float16 (array or
    memmap); descending, ties to the lower row, −1 last; first `keep` — A5's re-check."""
    safe = np.maximum(cand, 0)
    rows = np.asarray(copy[safe.reshape(-1)]).reshape(*cand.shape, -1)
    s = np.einsum("mcd,md->mc", rows.astype(np.float64), queries64.astype(np.float64))
    s = np.where(cand >= 0, s, -np.inf)
    o = np.lexsort((np.where(cand >= 0, cand, np.iinfo(np.int64).max), -s), axis=1)
    return np.take_along_axis(cand, o, axis=1)[:, :keep]
