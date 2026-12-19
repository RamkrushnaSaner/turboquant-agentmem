"""Random rotation Π of Algorithm 1.

Paper: "We can generate Π by applying QR decomposition on a random matrix with i.i.d Normal
entries." Householder QR (LAPACK) returns a Q whose distribution is not exactly Haar unless
column signs are normalised so that diag(R) > 0 (Mezzadri, 2007). With that correction Q is
exactly Haar-distributed on the orthogonal group, so Πx is uniform on the sphere for every
fixed x — the property Lemma 1 / Theorem 1 rely on (ASSUMPTIONS A1).

Π is a global parameter: generated once per quantizer from an explicit seed (A2, A11), in
float64 on CPU, then cast for the data path (A10).
"""
from __future__ import annotations

import torch

from .seeding import cpu_generator

__all__ = ["random_rotation", "rotate", "unrotate"]


def random_rotation(d: int, seed: int, *, device=None, dtype=torch.float32,
                    sign_correction: bool = True) -> torch.Tensor:
    """Π ∈ R^{d×d}, orthogonal, Haar-distributed when ``sign_correction`` is True.

    ``sign_correction=False`` exists only so tests can show why A1 is needed.
    """
    if int(d) != d or d < 1:
        raise ValueError("d must be a positive integer")
    g = cpu_generator(seed)
    G = torch.randn(d, d, generator=g, dtype=torch.float64)
    Q, R = torch.linalg.qr(G, mode="reduced")
    if sign_correction:
        Q = Q * torch.sign(torch.diagonal(R)).unsqueeze(0)
    return Q.to(device=device, dtype=dtype)


def rotate(x: torch.Tensor, Pi: torch.Tensor) -> torch.Tensor:
    """y = Π x for a batch of row vectors x (..., d)."""
    return x @ Pi.transpose(-1, -2)


def unrotate(y: torch.Tensor, Pi: torch.Tensor) -> torch.Tensor:
    """x = Πᵀ y for a batch of row vectors y (..., d)."""
    return y @ Pi
