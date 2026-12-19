"""Exact bit-packing of b-bit indices and sign bits (implementation detail, not in the paper).

The paper counts storage as b bits per coordinate (B = b·d). Stages 2–4 keep one index per byte
(uint8) for clarity; this module stores them at exactly b bits so measured memory equals the
paper's accounting.

Layout ("8 values → b bytes"): along the last dimension, values are taken in groups of 8.
A group of 8 b-bit values is exactly 8·b bits = b bytes:
    word = Σ_k v_k << (b·k)        (k = 0..7, little-endian inside the group)
    byte_j = (word >> 8j) & 0xFF   (j = 0..b−1)
Every vector stays independently addressable (needed for appending to a KV cache), and a vector
of n values takes ceil(n/8)·b bytes; when n is not a multiple of 8 the last group is zero-padded
(reported by ``packed_nbytes``). All operations are integer tensor ops, vectorised on the GPU and
processed in row chunks to bound memory on a T4.
"""
from __future__ import annotations

import math

import torch

__all__ = ["packed_nbytes", "pack_bits", "unpack_bits", "pack_signs", "unpack_signs"]

_MAX_CHUNK_VALUES = 1 << 23          # int64 intermediates: ≤ 64 MB per chunk


def packed_nbytes(n: int, b: int) -> int:
    """Bytes used for n values of b bits (zero-padded to a multiple of 8 values)."""
    return math.ceil(n / 8) * b


def _rows(x: torch.Tensor):
    lead = x.shape[:-1]
    return lead, x.reshape(math.prod(lead), x.shape[-1])      # explicit row count: works for width 0 (b = 0)


def pack_bits(values: torch.Tensor, b: int) -> torch.Tensor:
    """Pack integers in [0, 2^b) along the last dimension → uint8 tensor (..., ceil(n/8)·b)."""
    if not 0 <= b <= 8:
        raise ValueError("b must be in [0, 8]")
    lead, flat = _rows(values)
    n = flat.shape[1]
    groups = math.ceil(n / 8)
    out = torch.empty(flat.shape[0], groups * b, dtype=torch.uint8, device=values.device)
    if b == 0 or flat.shape[0] == 0:
        return out.reshape(*lead, groups * b)
    if int(flat.max()) >= (1 << b) or int(flat.min()) < 0:
        raise ValueError(f"values must lie in [0, {1 << b})")
    shifts_in = torch.arange(8, device=values.device, dtype=torch.int64) * b
    shifts_out = torch.arange(b, device=values.device, dtype=torch.int64) * 8
    step = max(1, _MAX_CHUNK_VALUES // max(n, 1))
    for s in range(0, flat.shape[0], step):
        v = flat[s:s + step].to(torch.int64)
        if n % 8:
            v = torch.nn.functional.pad(v, (0, groups * 8 - n))
        v = v.reshape(v.shape[0], groups, 8)
        word = (v << shifts_in).sum(dim=-1)                              # (rows, groups) — no overlap, so sum = OR
        by = (word.unsqueeze(-1) >> shifts_out) & 0xFF                   # (rows, groups, b)
        out[s:s + step] = by.reshape(v.shape[0], groups * b).to(torch.uint8)
    return out.reshape(*lead, groups * b)


def unpack_bits(packed: torch.Tensor, b: int, n: int) -> torch.Tensor:
    """Inverse of ``pack_bits``: uint8 (..., ceil(n/8)·b) → uint8 values (..., n)."""
    if not 0 <= b <= 8:
        raise ValueError("b must be in [0, 8]")
    groups = math.ceil(n / 8)
    lead, flat = _rows(packed) if packed.dim() > 0 else ((), packed.reshape(1, -1))
    if flat.shape[-1] != groups * b:
        raise ValueError(f"expected {groups * b} bytes per row for n={n}, b={b}, got {flat.shape[-1]}")
    out = torch.zeros(flat.shape[0], n, dtype=torch.uint8, device=packed.device)
    if b == 0 or flat.shape[0] == 0:
        return out.reshape(*lead, n)
    shifts_in = torch.arange(b, device=packed.device, dtype=torch.int64) * 8
    shifts_out = torch.arange(8, device=packed.device, dtype=torch.int64) * b
    mask = (1 << b) - 1
    step = max(1, _MAX_CHUNK_VALUES // max(groups * 8, 1))
    for s in range(0, flat.shape[0], step):
        by = flat[s:s + step].to(torch.int64).reshape(-1, groups, b)
        word = (by << shifts_in).sum(dim=-1)                             # (rows, groups)
        v = (word.unsqueeze(-1) >> shifts_out) & mask                    # (rows, groups, 8)
        out[s:s + step] = v.reshape(-1, groups * 8)[:, :n].to(torch.uint8)
    return out.reshape(*lead, n)


def pack_signs(signs: torch.Tensor) -> torch.Tensor:
    """int8 signs in {−1, +1} → 1 bit each (+1 ↦ 1, −1 ↦ 0)."""
    return pack_bits((signs > 0).to(torch.uint8), 1)


def unpack_signs(packed: torch.Tensor, n: int) -> torch.Tensor:
    bits = unpack_bits(packed, 1, n)
    return bits.to(torch.int8) * 2 - 1
