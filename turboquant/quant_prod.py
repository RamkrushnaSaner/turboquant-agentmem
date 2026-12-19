"""Algorithm 2 — TurboQuant_prod (unbiased inner products).

    Global parameters:  TurboQuant_mse with bit-width b − 1;  S ∈ R^{d×d}, S_ij ~ N(0,1)
    Quant_prod(x):      idx ← Quant_mse(x);  r ← x − DeQuant_mse(idx);  qjl ← sign(S r)
                        output (idx, qjl, ||r||₂)
    DeQuant_prod:       x̃_mse ← DeQuant_mse(idx);  x̃_qjl ← (√(π/2)/d)·γ·Sᵀ qjl;  output x̃_mse + x̃_qjl

Theorem 2 (unit x, any y):  E<y, x̃> = <y, x>,   D_prod ≤ (√3 π² ||y||² / d) · 4^{-b}.

This class is a composition of the two verified building blocks — Stage 2's TurboQuantMSE at
b − 1 bits and Stage 3's QJL — with no new numerical code of its own beyond the residual.
For non-unit inputs the paper's rule is applied once more: store ||x|| and rescale (A4/A5).

Decisions (docs/ASSUMPTIONS.md):
  A3  the MSE stage (and its Π) and the QJL matrix S use independent seed streams.
  A9  b = 1 ⇒ the MSE stage has 0 bits (single centroid 0), so x̃_mse = 0 and this is pure QJL.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from ._norms import store_norm
from .qjl import QJL, QJLConfig
from .quant_mse import TurboQuantMSE, TurboQuantMSEConfig
from .seeding import derive_seed

__all__ = ["TurboQuantProdConfig", "ProdCode", "TurboQuantProd"]


@dataclass(frozen=True)
class TurboQuantProdConfig:
    d: int
    b: int
    seed: int = 0
    norm_dtype: torch.dtype = torch.float32
    compute_dtype: torch.dtype = torch.float32
    max_chunk_elements: int = 1 << 24

    def __post_init__(self):
        if int(self.b) != self.b or not 1 <= self.b <= 9:
            raise ValueError("b must be an integer in [1, 9] (the MSE stage uses b − 1 ≤ 8 bits)")


@dataclass
class ProdCode:
    idx: torch.Tensor     # (..., d) uint8, (b−1)-bit indices of the MSE stage
    qjl: torch.Tensor     # (..., d) int8 signs of S r
    gamma: torch.Tensor   # (..., 1) ||r||₂ of the unit-vector residual
    norm: torch.Tensor    # (..., 1) ||x||₂

    def to(self, device) -> "ProdCode":
        return ProdCode(self.idx.to(device), self.qjl.to(device), self.gamma.to(device), self.norm.to(device))


class TurboQuantProd:
    """TurboQuant_prod (Algorithm 2) at b bits per coordinate in total."""

    def __init__(self, config: TurboQuantProdConfig, device=None):
        self.config = config
        self.d, self.b = config.d, config.b
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        common = dict(norm_dtype=config.norm_dtype, compute_dtype=config.compute_dtype,
                      max_chunk_elements=config.max_chunk_elements)
        self.mse = TurboQuantMSE(TurboQuantMSEConfig(d=config.d, b=config.b - 1,
                                                     seed=derive_seed(config.seed, "turboquant_prod", "mse"), **common),
                                 device=self.device)
        self.qjl = QJL(QJLConfig(d=config.d, seed=derive_seed(config.seed, "turboquant_prod", "qjl"), **common),
                       device=self.device)

    # ------------------------------------------------------------------ Algorithm 2, unit vectors
    def quant_unit(self, u: torch.Tensor):
        """Quant_prod for unit vectors: returns (idx, qjl, γ)."""
        u = self.mse._prepare(u)
        idx = self.mse.quant_unit(u)
        r = u - self.mse.dequant_unit(idx)                  # residual vector
        qjl = self.qjl.quant_signs(r)                       # sign(S r)
        gamma = r.norm(dim=-1, keepdim=True)                # ||r||₂
        return idx, qjl, gamma

    def dequant_unit(self, idx: torch.Tensor, qjl: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
        x_mse = self.mse.dequant_unit(idx)
        x_qjl = self.qjl.dequant_signs(qjl) * gamma.to(self.device, self.config.compute_dtype)
        return x_mse + x_qjl

    # ------------------------------------------------------------------ general vectors (norm stored)
    def quant(self, x: torch.Tensor) -> ProdCode:
        x = self.mse._prepare(x)
        norm = x.norm(dim=-1, keepdim=True)
        u = x / norm.clamp_min(torch.finfo(x.dtype).tiny)
        idx, qjl, gamma = self.quant_unit(u)
        nd = self.config.norm_dtype
        return ProdCode(idx=idx, qjl=qjl, gamma=store_norm(gamma, nd), norm=store_norm(norm, nd))

    def dequant(self, code: ProdCode) -> torch.Tensor:
        x = self.dequant_unit(code.idx, code.qjl, code.gamma)
        return x * code.norm.to(self.device, self.config.compute_dtype)

    def inner_products(self, queries: torch.Tensor, code: ProdCode) -> torch.Tensor:
        """<q, x̃> for queries (m, d) vs coded vectors (n, d) → (m, n), without decoding:
        ||x|| · ( <Πq, c[idx]>  +  (√(π/2)/d)·γ·<S q, qjl> )."""
        dt = self.config.compute_dtype
        q = self.mse._prepare(queries)
        y_tilde = self.mse.centroids[code.idx.to(self.device).long()].reshape(-1, self.d)
        base = (q @ self.mse.Pi.T) @ y_tilde.T
        z = code.qjl.to(self.device).reshape(-1, self.d).to(dt)
        corr = self.qjl.scale * ((q @ self.qjl.S.T) @ z.T) * code.gamma.to(self.device, dt).reshape(1, -1)
        return (base + corr) * code.norm.to(self.device, dt).reshape(1, -1)

    # ------------------------------------------------------------------ storage accounting
    def bits_per_vector(self) -> int:
        """(b−1)·d index bits + d sign bits + two stored floats (γ and ||x||)."""
        fb = torch.finfo(self.config.norm_dtype).bits
        return self.d * (self.b - 1) + self.d + 2 * fb

    def bits_per_coordinate(self) -> float:
        return self.bits_per_vector() / self.d

    def __repr__(self):
        return (f"TurboQuantProd(d={self.d}, b={self.b} = {self.b - 1} MSE + 1 QJL, seed={self.config.seed}, "
                f"device={self.device}, bits/coord={self.bits_per_coordinate():.4f})")
