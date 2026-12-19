"""QJL — Definition 1 and Lemma 4 of the paper.

    Q_qjl(x)       = sign(S x),            S ∈ R^{d×d},  S_ij ~ N(0, 1) i.i.d.
    Q_qjl^{-1}(z)  = (√(π/2) / d) · Sᵀ z,  z ∈ {−1, +1}^d

Lemma 4 (unit x, any y):  E[<y, Q^{-1}(Q(x))>] = <y, x>,   Var ≤ (π / (2d)) ||y||².

Algorithm 2 applies QJL to the residual r and stores γ = ||r||₂ next to the signs, using
x̃_qjl = (√(π/2)/d) · γ · Sᵀ qjl. Because sign(S r) = sign(S r/||r||), this equals
γ · Q^{-1}(Q(r/||r||)): Lemma 4 applied to the unit vector r/||r||, rescaled by γ.
``quant``/``dequant`` implement that norm-carrying form; ``quant_signs``/``dequant_signs``
are Definition 1 exactly.

Decisions (docs/ASSUMPTIONS.md):
  A3  S comes from its own seed stream ("qjl", "S"), independent of the rotation Π.
  A7  sign(0) is mapped to +1 (a measure-zero event for Gaussian S).
  A10 float32 data path on the GPU; S generated in float64 on CPU, then cast.
  m   the paper uses a square S (m = d). ``m`` is exposed for future research only; every
      reproduction in this project uses the default m = d, and the factor becomes √(π/2)/m.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from ._norms import store_norm
from .seeding import cpu_generator, derive_seed

__all__ = ["QJLConfig", "QJLCode", "QJL"]


@dataclass(frozen=True)
class QJLConfig:
    d: int
    seed: int = 0
    m: int | None = None                       # number of projections; None → m = d (the paper)
    norm_dtype: torch.dtype = torch.float32
    compute_dtype: torch.dtype = torch.float32
    max_chunk_elements: int = 1 << 24

    def __post_init__(self):
        if int(self.d) != self.d or self.d < 1:
            raise ValueError("d must be a positive integer")
        if self.m is not None and (int(self.m) != self.m or self.m < 1):
            raise ValueError("m must be a positive integer")
        if self.compute_dtype not in (torch.float32, torch.float64):
            raise ValueError("compute_dtype must be float32 or float64")

    @property
    def num_projections(self) -> int:
        return self.d if self.m is None else self.m


@dataclass
class QJLCode:
    signs: torch.Tensor   # (..., m) int8 in {−1, +1}
    norm: torch.Tensor    # (..., 1) norm_dtype  (γ in Algorithm 2)

    def to(self, device) -> "QJLCode":
        return QJLCode(self.signs.to(device), self.norm.to(device))


class QJL:
    """Quantized Johnson–Lindenstrauss map with Gaussian S (Definition 1)."""

    def __init__(self, config: QJLConfig, device=None):
        self.config = config
        self.d, self.m = config.d, config.num_projections
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        g = cpu_generator(derive_seed(config.seed, "qjl", "S"))
        S = torch.randn(self.m, self.d, generator=g, dtype=torch.float64)
        self.S = S.to(device=self.device, dtype=config.compute_dtype)
        self.scale = math.sqrt(math.pi / 2) / self.m          # √(π/2)/d when m = d

    # ------------------------------------------------------------------ Definition 1, exactly
    def quant_signs(self, x: torch.Tensor) -> torch.Tensor:
        """Q_qjl(x) = sign(S x) ∈ {−1,+1}^m, returned as int8; sign(0) := +1 (A7)."""
        x = self._prepare(x)

        def fn(rows):
            p = rows @ self.S.T
            return torch.where(p >= 0, 1, -1).to(torch.int8)

        return self._rowwise(x, fn, self.d, self.m, torch.int8)

    def dequant_signs(self, z: torch.Tensor) -> torch.Tensor:
        """Q_qjl^{-1}(z) = (√(π/2)/m) · Sᵀ z."""
        z = z.to(self.device)
        dt = self.config.compute_dtype
        return self._rowwise(z, lambda rows: self.scale * (rows.to(dt) @ self.S), self.m, self.d, dt)

    # ------------------------------------------------------------------ norm-carrying form (Algorithm 2)
    def quant(self, x: torch.Tensor) -> QJLCode:
        x = self._prepare(x)
        return QJLCode(signs=self.quant_signs(x),
                       norm=store_norm(x.norm(dim=-1, keepdim=True), self.config.norm_dtype))

    def dequant(self, code: QJLCode) -> torch.Tensor:
        return self.dequant_signs(code.signs) * code.norm.to(self.device, self.config.compute_dtype)

    def inner_products(self, queries: torch.Tensor, code: QJLCode) -> torch.Tensor:
        """Asymmetric estimator <q, x̃> for queries (n_q, d) vs coded vectors (n, m) → (n_q, n).
        <q, (√(π/2)/m)·γ·Sᵀz> = (√(π/2)/m)·γ·<S q, z>: project each query once (S q), then a dot
        product with the stored signs — the query itself is never quantized."""
        sq = self._prepare(queries) @ self.S.T                               # (n_q, m)
        z = code.signs.to(self.device).reshape(-1, self.m).to(self.config.compute_dtype)
        norms = code.norm.to(self.device, self.config.compute_dtype).reshape(1, -1)
        return self.scale * (sq @ z.T) * norms

    # ------------------------------------------------------------------ accounting & helpers
    def bits_per_vector(self) -> int:
        return self.m + torch.finfo(self.config.norm_dtype).bits

    def _prepare(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.d:
            raise ValueError(f"last dimension must be d={self.d}, got {x.shape[-1]}")
        return x.to(device=self.device, dtype=self.config.compute_dtype)

    def _rowwise(self, x, fn, d_in, d_out, out_dtype):
        lead = x.shape[:-1]
        flat = x.reshape(-1, d_in)
        n = flat.shape[0]
        step = max(1, self.config.max_chunk_elements // max(d_in, d_out))
        if n <= step:
            out = fn(flat)
        else:
            out = torch.empty(n, d_out, dtype=out_dtype, device=self.device)
            for s in range(0, n, step):
                out[s:s + step] = fn(flat[s:s + step])
        return out.reshape(*lead, d_out)

    def __repr__(self):
        return f"QJL(d={self.d}, m={self.m}, seed={self.config.seed}, device={self.device})"
