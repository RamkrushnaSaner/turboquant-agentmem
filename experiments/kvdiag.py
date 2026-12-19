"""Stage 8a2 diagnostics: the geometry of cached keys/values, theory checks with or without the mean-removal
extension, and the comparison with Stage 8a's answers.

Offset share (SPEC D5). For the vectors x_t of one layer and KV head (the prompt's cached keys or values),
μ = mean_t x_t and ρ = ‖μ‖² / mean_t ‖x_t‖² ∈ [0, 1] is the fraction of their energy that is shared by every
token. TurboQuant's expected error is D·‖x_t‖² (Theorem 1), so relative to the energy that differs between
tokens, mean_t ‖x_t − μ‖², it is D / (1 − ρ): an offset with ρ = 0.9 makes 4-bit quantization as noisy, for the
part attention uses to tell tokens apart, as a quantizer with 10× the distortion.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
import torch
from scipy import stats

from turboquant.kvcache import KVCacheConfig, TurboQuantKVCache, expected_error

__all__ = ["offset_share", "cache_geometry", "theory_check", "relative_error", "compare_with_previous"]


def offset_share(x: torch.Tensor) -> tuple:
    """x: (batch, heads, tokens, d) → (ρ per head (heads,), pooled ρ over heads), ρ = ‖μ‖² / mean ‖x‖²."""
    xf = x.float()
    n = xf.shape[0] * xf.shape[2]
    mu = xf.mean(dim=(0, 2))                                   # (heads, d)
    shared = n * (mu ** 2).sum(-1)                             # Σ_t ‖μ‖² per head
    total = (xf ** 2).sum(dim=(0, 2, 3))                       # Σ_t ‖x_t‖² per head
    return (shared / total).cpu(), float(shared.sum() / total.sum())


def cache_geometry(cache) -> list:
    """Per layer: offset share of the cached keys and values (per head and pooled over heads)."""
    out = []
    for i, layer in enumerate(cache.layers):
        row = {"layer": i}
        for kind, x in (("keys", layer.keys), ("values", layer.values)):
            heads, pooled = offset_share(x)
            row[kind] = {"rho": pooled, "rho_heads": [float(v) for v in heads],
                         "norm": float(x.float().norm(dim=-1).mean())}
        out.append(row)
    return out


def relative_error(exact, quant, kind: str) -> dict:
    """Σ‖x − x̃‖² relative to Σ‖x‖² and to the token-varying energy Σ‖x − μ‖² (μ per layer and head),
    pooled over all layers."""
    err = tot = var = 0.0
    for le, lq in zip(exact.layers, quant.layers):
        xe = (le.keys if kind == "keys" else le.values).float()
        xq = (lq.keys if kind == "keys" else lq.values).float()
        err += ((xe - xq) ** 2).sum().item()
        tot += (xe ** 2).sum().item()
        var += ((xe - xe.mean(dim=(0, 2), keepdim=True)) ** 2).sum().item()
    return {"vs_total": err / tot, "vs_varying": err / var}


def theory_check(exact, cfg: KVCacheConfig) -> dict:
    """Real cached K/V: measured Σ‖x − x̃‖² / predicted (Theorem 1 / SPEC D3 per part; with the extension the
    prediction uses x − μ, μ the stored mean), one ratio per (layer, kind) — each a fresh random rotation."""
    q = TurboQuantKVCache.from_exact(exact, cfg)
    ratios = []
    for i, (le, lq) in enumerate(zip(exact.layers, q.layers)):
        for kind, xe, xq, spec in (("keys", le.keys, lq.keys, cfg.keys), ("values", le.values, lq.values, cfg.values)):
            if spec is None:
                continue
            meas = ((xe.float() - xq.float()) ** 2).sum().item()
            pred = expected_error(spec, xe, q.outliers.get((i, kind)), q.centers.get((i, kind)))
            ratios.append({"layer": i, "kind": kind, "ratio": meas / pred})
    r = np.array([x["ratio"] for x in ratios])
    se = r.std(ddof=1) / math.sqrt(len(r))
    return {"n": len(r), "mean_ratio": float(r.mean()), "se": float(se), "min": float(r.min()), "max": float(r.max()),
            "allowed": float(stats.t.ppf(1 - 0.5e-3, len(r) - 1) * se + 0.01), "detail": ratios}


def compare_with_previous(rows: list, path: str, revision_suffix: str | None) -> dict:
    """Answers of this run vs an earlier run's file (Stage 8a) at the cells both contain — same (length, depth,
    configuration name). Only earlier rows whose version ends with `revision_suffix` (same model revision;
    None = any) are used; if a cell appears several times there, its last row counts; lines cut off by a
    disconnect are skipped."""
    if not os.path.exists(path):
        return {"available": False, "path": path}
    prev = {}
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if revision_suffix is None or str(r.get("version", "")).endswith(revision_suffix):
                prev[(r["length"], r["depth"], r["config"])] = r["response"]
    shared = [(r, prev[(r["length"], r["depth"], r["config"])]) for r in rows
              if (r["length"], r["depth"], r["config"]) in prev]
    same = sum(r["response"] == p for r, p in shared)
    configs = sorted({r["config"] for r, _ in shared})
    return {"available": True, "path": path, "shared": len(shared), "identical": same,
            "fraction": same / len(shared) if shared else float("nan"), "configs": configs}
