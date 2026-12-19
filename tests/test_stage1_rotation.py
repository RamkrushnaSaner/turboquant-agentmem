"""Stage 1 gate — random rotation Π (Algorithm 1 setup, ASSUMPTIONS A1/A11)."""
import numpy as np
import pytest
import torch
from scipy import stats

from turboquant import distributions as dist
from turboquant.rotation import random_rotation, rotate, unrotate
from turboquant.seeding import derive_seed
from conftest import requires_cuda


@pytest.mark.parametrize("d", [8, 128, 1536])
def test_orthogonality(d):
    P64 = random_rotation(d, seed=1, dtype=torch.float64)
    I = torch.eye(d, dtype=torch.float64)
    assert (P64.T @ P64 - I).abs().max() < 1e-12
    assert (P64 @ P64.T - I).abs().max() < 1e-12
    P32 = random_rotation(d, seed=1, dtype=torch.float32)
    assert (P32.T.double() @ P32.double() - I).abs().max() < 1e-5


def test_seed_determinism_and_independence():
    a = random_rotation(64, seed=5)
    assert torch.equal(a, random_rotation(64, seed=5))
    assert not torch.equal(a, random_rotation(64, seed=6))
    assert derive_seed(0, "rotation") != derive_seed(0, "qjl")
    assert derive_seed(0, "rotation") == derive_seed(0, "rotation")


@requires_cuda
def test_device_independence():
    a = random_rotation(256, seed=3, device="cpu")
    b = random_rotation(256, seed=3, device="cuda").cpu()
    assert torch.equal(a, b)


def test_inner_products_preserved(device):
    P = random_rotation(256, seed=2, device=device)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1000, 256, generator=g).to(device)
    y = torch.randn(1000, 256, generator=g).to(device)
    ip, ip_rot = (x * y).sum(1), (rotate(x, P) * rotate(y, P)).sum(1)
    assert ((ip - ip_rot).abs() / (x.norm(dim=1) * y.norm(dim=1))).max() < 1e-5
    assert (unrotate(rotate(x, P), P) - x).abs().max() < 1e-4


def _coords_over_rotations(x: torch.Tensor, n: int, sign_correction: bool = True):
    d = x.numel()
    out = np.empty((n, d))
    for s in range(n):
        P = random_rotation(d, seed=10_000 + s, dtype=torch.float64, sign_correction=sign_correction)
        out[s] = (P @ x.double()).numpy()
    return out


@pytest.mark.parametrize("kind", ["basis_vector", "outlier_vector"])
def test_haar_property_for_fixed_inputs(kind):
    """Theorem 1 needs Πx uniform on the sphere for EVERY fixed unit x, including worst cases:
    a basis vector (all mass on one coordinate) and a vector with a few huge outliers."""
    d = 32
    if kind == "basis_vector":
        x = torch.zeros(d); x[0] = 1.0
    else:
        x = torch.ones(d); x[:3] = 30.0; x = x / x.norm()
    y = _coords_over_rotations(x, 3000)
    for j in (0, 7, d - 1):
        p = stats.kstest(y[:, j], lambda t: dist.cdf(t, d)).pvalue
        assert p > 1e-3, (kind, j, p)


def test_sign_correction_is_required():
    """Without the A1 correction, Householder QR gives coordinate 0 of Π·e1 a fixed sign."""
    d = 32
    x = torch.zeros(d); x[0] = 1.0
    y_raw = _coords_over_rotations(x, 1000, sign_correction=False)[:, 0]
    y_fix = _coords_over_rotations(x, 1000, sign_correction=True)[:, 0]
    assert stats.kstest(y_raw, lambda t: dist.cdf(t, d)).pvalue < 1e-6
    assert stats.kstest(y_fix, lambda t: dist.cdf(t, d)).pvalue > 1e-3


def test_entry_moments():
    """Haar entries: mean 0, variance 1/d."""
    d, n = 16, 2000
    E = torch.stack([random_rotation(d, seed=s, dtype=torch.float64) for s in range(n)])
    assert abs(E.mean().item()) < 3 * (1 / d) ** 0.5 / (n * d * d) ** 0.5
    assert abs(E.var().item() * d - 1.0) < 0.02
