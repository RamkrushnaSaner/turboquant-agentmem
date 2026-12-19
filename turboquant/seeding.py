"""Explicit, device-independent random streams (ASSUMPTIONS A11).

Every random object in the library (rotation Π, QJL matrix S, test data) is generated from
a seed derived from ``(base_seed, purpose)``. Generation happens on a CPU ``torch.Generator``
so the same seed gives bit-identical objects on CPU and GPU. Different purposes give
statistically independent streams, which Algorithm 2 needs for Π and S (A3).
"""
from __future__ import annotations

import hashlib

import torch

__all__ = ["derive_seed", "cpu_generator"]

_MASK_63 = (1 << 63) - 1


def derive_seed(base_seed: int, *purpose: object) -> int:
    """Deterministically derive a 63-bit seed from a base seed and a purpose tag.

    >>> derive_seed(0, "rotation") != derive_seed(0, "qjl")
    True
    """
    text = repr((int(base_seed),) + tuple(str(p) for p in purpose)).encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "little") & _MASK_63


def cpu_generator(seed: int) -> torch.Generator:
    """A CPU generator seeded explicitly (never from global state)."""
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    return g
