"""Packed storage for TurboQuant codes and byte-exact accounting.

A packed code holds exactly what the paper stores — b-bit indices (Algorithm 1) or (b−1)-bit
indices plus 1-bit signs (Algorithm 2) — plus the floats the paper stores for non-unit data
(||x||, and γ = ||r|| for Algorithm 2), in the chosen ``norm_dtype`` (ASSUMPTIONS A4).

``storage_bits_per_vector`` is the formula; ``Packed*.nbytes()`` measures the actual tensors.
Tests require the two to agree exactly.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .packing import pack_bits, pack_signs, packed_nbytes, unpack_bits, unpack_signs
from .quant_mse import MSECode
from .quant_prod import ProdCode

__all__ = ["PackedMSECode", "PackedProdCode", "pack_mse_code", "unpack_mse_code", "pack_prod_code",
           "unpack_prod_code", "storage_bits_per_vector", "compression_ratio"]


def _tensor_bytes(*ts):
    return sum(t.numel() * t.element_size() for t in ts)


@dataclass
class PackedMSECode:
    idx: torch.Tensor      # (..., ceil(d/8)·b) uint8
    norm: torch.Tensor     # (..., 1)
    d: int
    b: int

    def nbytes(self) -> int:
        return _tensor_bytes(self.idx, self.norm)

    def num_vectors(self) -> int:
        return self.norm.numel()


@dataclass
class PackedProdCode:
    idx: torch.Tensor      # (..., ceil(d/8)·(b−1)) uint8
    qjl: torch.Tensor      # (..., ceil(d/8)) uint8
    gamma: torch.Tensor    # (..., 1)
    norm: torch.Tensor     # (..., 1)
    d: int
    b: int

    def nbytes(self) -> int:
        return _tensor_bytes(self.idx, self.qjl, self.gamma, self.norm)

    def num_vectors(self) -> int:
        return self.norm.numel()


def pack_mse_code(code: MSECode, b: int) -> PackedMSECode:
    d = code.idx.shape[-1]
    return PackedMSECode(idx=pack_bits(code.idx, b), norm=code.norm, d=d, b=b)


def unpack_mse_code(p: PackedMSECode) -> MSECode:
    return MSECode(idx=unpack_bits(p.idx, p.b, p.d), norm=p.norm)


def pack_prod_code(code: ProdCode, b: int) -> PackedProdCode:
    d = code.idx.shape[-1]
    return PackedProdCode(idx=pack_bits(code.idx, b - 1), qjl=pack_signs(code.qjl), gamma=code.gamma,
                          norm=code.norm, d=d, b=b)


def unpack_prod_code(p: PackedProdCode) -> ProdCode:
    return ProdCode(idx=unpack_bits(p.idx, p.b - 1, p.d), qjl=unpack_signs(p.qjl, p.d), gamma=p.gamma, norm=p.norm)


def storage_bits_per_vector(d: int, b: int, variant: str, norm_dtype: torch.dtype = torch.float32) -> int:
    """Exact bits per stored vector, including zero-padding of the last group of 8 coordinates.
    mse:  8·ceil(d/8)·b                + 1 float (||x||)
    prod: 8·ceil(d/8)·(b−1) + 8·ceil(d/8) + 2 floats (γ, ||x||)"""
    fb = torch.finfo(norm_dtype).bits
    if variant == "mse":
        return 8 * packed_nbytes(d, b) + fb
    if variant == "prod":
        return 8 * packed_nbytes(d, b - 1) + 8 * packed_nbytes(d, 1) + 2 * fb
    raise ValueError("variant must be 'mse' or 'prod'")


def compression_ratio(d: int, b: int, variant: str, norm_dtype: torch.dtype = torch.float32,
                      baseline_bits: int = 16) -> float:
    """Uncompressed size (baseline_bits per coordinate, e.g. 16 for FP16) / stored size."""
    return d * baseline_bits / storage_bits_per_vector(d, b, variant, norm_dtype)
