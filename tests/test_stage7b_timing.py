"""Stage 7b gate — the Table 2 timing split: one-time setup is measured apart from the per-database work."""
import os

import numpy as np
import pytest
import torch

from experiments import stage7_timing as st


@pytest.mark.parametrize("variant", ["mse", "prod"])
def test_timing_split_reports_each_part(variant, device):
    X = torch.randn(600, 64, generator=torch.Generator().manual_seed(0)).to(device)
    r = st.time_turboquant(X, 4, variant, device, reps=3)
    for k in ("setup_s", "quantize_s", "quantize_pack_s", "per_vector_us"):
        assert r[k] > 0
    assert r["n"] == 600 and len(r["quantize_runs"]) == 3
    assert r["per_vector_us"] == pytest.approx(r["quantize_pack_s"] / 600 * 1e6)


def test_setup_is_not_inside_the_quantize_time(monkeypatch):
    """Make construction artificially slow: the quantize time must not include it."""
    import time as _time
    real = st.TurboQuantMSE.__init__

    def slow_init(self, *a, **k):
        _time.sleep(0.2)
        real(self, *a, **k)

    monkeypatch.setattr(st.TurboQuantMSE, "__init__", slow_init)
    r = st.time_turboquant(torch.randn(200, 32), 2, "mse", torch.device("cpu"), reps=3)
    assert r["setup_s"] >= 0.2 and r["quantize_s"] < 0.2


def test_cpu_baselines_use_every_core():
    pytest.importorskip("faiss")
    g = np.random.default_rng(0)
    X = torch.from_numpy(g.standard_normal((3000, 16)).astype(np.float32))
    r = st.time_cpu_baselines(X, X[:20], 4, with_pq=True)
    assert r["threads"] == (os.cpu_count() or 1)
    assert r["rabitq_train_s"] >= 0 and r["pq_faiss_train_s"] > 0
