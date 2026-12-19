"""Algorithm 1 — TurboQuant_mse.

    Global parameters:  rotation Π (d×d), codebook c_1 ≤ … ≤ c_{2^b}     (built in Stage 1)
    Quant_mse(x):       y = Π x ;  idx_j = argmin_k |y_j − c_k|
    DeQuant_mse(idx):   ỹ_j = c_{idx_j} ;  x̃ = Πᵀ ỹ

The paper states the algorithm for unit vectors and, for general data, stores the L2 norm in
floating point and rescales (SPEC §1). ``quant_unit``/``dequant_unit`` are Algorithm 1 exactly;
``quant``/``dequant`` add the norm handling.

Implementation notes (all registered in docs/ASSUMPTIONS.md):
  A2  Π and the codebook are created once per instance and reused for every input.
  A4  the norm is stored in ``norm_dtype`` (float32 by default; float16 optional, accounted for).
  A5  a zero vector is stored with norm 0 and decodes to exactly zero.
  A6  argmin is computed as ``bucketize`` against the midpoints; exact ties go to the lower cell.
  A10 data path in float32 on the GPU (``compute_dtype``); float64 only for setup and tests.
  T4  rows are processed in chunks so no intermediate exceeds ``max_chunk_elements`` values.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from ._norms import store_norm
from .codebook import ScalarCodebook, solve_codebook
from .rotation import random_rotation
from .seeding import derive_seed

__all__ = ["TurboQuantMSEConfig", "MSECode", "TurboQuantMSE"]

_FLOAT_BITS = {torch.float16: 16, torch.bfloat16: 16, torch.float32: 32, torch.float64: 64}


@dataclass(frozen=True)
class TurboQuantMSEConfig:
    d: int
    b: int
    seed: int = 0
    norm_dtype: torch.dtype = torch.float32
    compute_dtype: torch.dtype = torch.float32
    max_chunk_elements: int = 1 << 24          # 16M values = 64 MB in float32

    def __post_init__(self):
        if int(self.d) != self.d or self.d < 3:
            raise ValueError("d must be an integer >= 3")
        if int(self.b) != self.b or not 0 <= self.b <= 8:
            raise ValueError("b must be an integer in [0, 8] (indices are stored as uint8)")
        if self.norm_dtype not in _FLOAT_BITS or self.compute_dtype not in (torch.float32, torch.float64):
            raise ValueError("unsupported dtype")


@dataclass
class MSECode:
    """Output of Quant_mse plus the stored norm."""

    idx: torch.Tensor    # (..., d) uint8, values in [0, 2^b)
    norm: torch.Tensor   # (..., 1) norm_dtype

    def to(self, device) -> "MSECode":
        return MSECode(self.idx.to(device), self.norm.to(device))


class TurboQuantMSE:
    """TurboQuant_mse (Algorithm 1) for vectors of dimension d at b bits per coordinate."""

    def __init__(self, config: TurboQuantMSEConfig, device=None):
        self.config = config
        self.d, self.b = config.d, config.b
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        dt = config.compute_dtype
        self.Pi = random_rotation(self.d, derive_seed(config.seed, "turboquant_mse", "rotation"),
                                  device=self.device, dtype=dt)
        self.codebook: ScalarCodebook = solve_codebook(self.d, self.b)
        self.centroids, self.boundaries = self.codebook.to_torch(device=self.device, dtype=dt)

    # ------------------------------------------------------------------ Algorithm 1, unit vectors
    def assign(self, y: torch.Tensor) -> torch.Tensor:
        """idx_j = argmin_k |y_j − c_k| for already-rotated coordinates (A6)."""
        return torch.bucketize(y.contiguous(), self.boundaries).to(torch.uint8)

    def quant_unit(self, u: torch.Tensor) -> torch.Tensor:
        """Quant_mse for unit vectors u (..., d) → idx (..., d) uint8."""
        u = self._prepare(u)
        return self._rowwise(u, lambda rows: self.assign(rows @ self.Pi.T), torch.uint8)

    def dequant_unit(self, idx: torch.Tensor) -> torch.Tensor:
        """DeQuant_mse: x̃ = Πᵀ c[idx] (row-vector form: c[idx] @ Π)."""
        idx = idx.to(self.device)
        return self._rowwise(idx, lambda rows: self.centroids[rows.long()] @ self.Pi, self.config.compute_dtype)

    # ------------------------------------------------------------------ general vectors (norm stored)
    def quant(self, x: torch.Tensor) -> MSECode:
        x = self._prepare(x)
        norm = x.norm(dim=-1, keepdim=True)
        u = x / norm.clamp_min(torch.finfo(x.dtype).tiny)          # zero vector -> u = 0 (A5)
        return MSECode(idx=self.quant_unit(u), norm=store_norm(norm, self.config.norm_dtype))

    def dequant(self, code: MSECode) -> torch.Tensor:
        return self.dequant_unit(code.idx) * code.norm.to(self.device, self.config.compute_dtype)

    def inner_products(self, queries: torch.Tensor, code: MSECode) -> torch.Tensor:
        """<q, x̃> for queries (m, d) against all coded vectors (n, d) → (m, n).
        Uses <q, Πᵀỹ> = <Πq, ỹ>: rotate each query once instead of de-rotating every vector."""
        q_rot = self._prepare(queries) @ self.Pi.T
        y_tilde = self.centroids[code.idx.to(self.device).long()].reshape(-1, self.d)
        scores = q_rot @ y_tilde.T
        return scores * code.norm.to(self.device, self.config.compute_dtype).reshape(1, -1)

    # ------------------------------------------------------------------ storage accounting
    def bits_per_vector(self) -> int:
        """b bits per coordinate plus one stored norm (indices bit-packed in Stage 5)."""
        return self.d * self.b + _FLOAT_BITS[self.config.norm_dtype]

    def bits_per_coordinate(self) -> float:
        return self.bits_per_vector() / self.d

    # ------------------------------------------------------------------ helpers
    def _prepare(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.d:
            raise ValueError(f"last dimension must be d={self.d}, got {x.shape[-1]}")
        return x.to(device=self.device, dtype=self.config.compute_dtype)

    def _rowwise(self, x: torch.Tensor, fn, out_dtype) -> torch.Tensor:
        lead = x.shape[:-1]
        flat = x.reshape(-1, self.d)
        n = flat.shape[0]
        step = max(1, self.config.max_chunk_elements // self.d)
        if n <= step:
            out = fn(flat)
        else:
            out = torch.empty(n, self.d, dtype=out_dtype, device=self.device)
            for s in range(0, n, step):
                out[s:s + step] = fn(flat[s:s + step])
        return out.reshape(*lead, self.d)

    def __repr__(self):
        return (f"TurboQuantMSE(d={self.d}, b={self.b}, seed={self.config.seed}, device={self.device}, "
                f"bits/coord={self.bits_per_coordinate():.4f})")
