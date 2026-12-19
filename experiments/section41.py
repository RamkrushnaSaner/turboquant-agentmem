"""Evaluation engine for the paper's §4.1 (empirical validation on embeddings) — Stage 6.

For a database X (n, d) and queries Y (m, d), every query–database pair (m·n of them: 10^8 for the
paper's sizes) contributes the true inner product c = <y, x> and the error e = <y, x̃> − <y, x>.
Pairs are streamed through the GPU in query chunks; only running sums are kept (float64):
  * global sums → mean error, least-squares slope of e on c (the bias factor, D1), and the
    normalised second moment E[e_n²] with e_n = e / (‖x‖‖y‖) (D_prod as the paper defines it, for
    unit vectors), plus E[cos²] with cos = c / (‖x‖‖y‖);
  * per-bin sums, bins over the true c (paper Fig. 2): raw mean/variance of e (for the figure) and
    normalised moments (for the exact predictions below);
  * a fixed-range histogram of e (paper Fig. 1) with under/overflow counters;
  * the relative reconstruction error ‖x − x̃‖² / ‖x‖² per database vector (paper Fig. 3b).

Exact predictions (SPEC §8, D1–D4), for any fixed pair, in expectation over the quantizer's
randomness (Π and S). With D = D_mse(b') and V = Var<u, u − q(u)> for u uniform on the sphere:
  g(cos², D, V) = E<ŷ, r̂>² = cos²·(D² + V) + (1 − cos²)·(D − D² − V)/(d − 1)          (D4)
  TurboQuant_mse (b' = b):      E[e_n] = −D·cos,  E[e_n²] = g                         (D1, D4)
  TurboQuant_prod (b' = b − 1): E[e_n] = 0,       d·E[e_n²] = (π/2)·D − g              (Thm 2, D3, D4)
V is data-independent; it is estimated by Monte Carlo (`residual_moments`) and its contribution is
~10⁻⁵ of the total at d = 1536, so its sampling error is immaterial (reported anyway).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from turboquant import codebook as cb
from turboquant.distributions import sample_sphere
from turboquant.seeding import derive_seed

__all__ = ["PairAccumulator", "c_bin_edges", "evaluate", "residual_moments", "g_second_moment",
           "predict_mse", "predict_prod"]


# ---------------------------------------------------------------------------------- predictions
def residual_moments(d: int, b: int, n_samples: int = 100_000, seed: int = 0, device=None,
                     chunk: int = 10_000) -> dict:
    """D = d·C(f_X, b) (exact, Stage 1) and V = Var<u, u − q(u)>, u ~ Unif(S^{d−1}) (Monte Carlo).

    q is the coordinate-wise Lloyd–Max quantizer of Algorithm 1 (no rotation needed: u is already
    uniform). Also returns the Monte Carlo estimate of D as a consistency check.
    """
    book = cb.solve_codebook(d, b)
    if b == 0:                      # q ≡ 0: r̂ = u, <u, r̂> = 1 exactly
        return {"D": 1.0, "D_mc": 1.0, "D_mc_se": 0.0, "V": 0.0, "V_se": 0.0, "n": n_samples}
    cent, bnd = book.to_torch(device=device, dtype=torch.float64)
    s_list, rr_list = [], []
    for i, start in enumerate(range(0, n_samples, chunk)):
        u = sample_sphere(min(chunk, n_samples - start), d, derive_seed(seed, "residual_moments", d, b, i),
                          device=device, dtype=torch.float64)
        r = u - cent[torch.bucketize(u, bnd)]
        s_list.append((u * r).sum(1))
        rr_list.append((r * r).sum(1))
    s, rr = torch.cat(s_list), torch.cat(rr_list)
    n = s.numel()
    v = s.var().item()
    # SE of a sample variance: sqrt((m4 − v²)/n)
    m4 = ((s - s.mean()) ** 4).mean().item()
    return {"D": book.unit_mse, "D_mc": rr.mean().item(), "D_mc_se": rr.std().item() / math.sqrt(n),
            "V": v, "V_se": math.sqrt(max(m4 - v * v, 0.0) / n), "n": n}


def g_second_moment(cos2, d: int, D: float, V: float):
    """E<ŷ, r̂>² for unit x, y with cos² = <x̂, ŷ>², residual r̂ = x̂ − Πᵀq(Πx̂)  (D4; linear in cos²)."""
    return cos2 * (D * D + V) + (1.0 - cos2) * (D - D * D - V) / (d - 1)


def predict_mse(cos, cos2, d: int, mom_b: dict) -> tuple:
    """TurboQuant_mse at b bits: (E[e_n], E[e_n²]) given (bin-)means of cos and cos²."""
    D, V = mom_b["D"], mom_b["V"]
    return -D * cos, g_second_moment(cos2, d, D, V)


def predict_prod(cos2, d: int, mom_bm1: dict):
    """TurboQuant_prod at b bits (MSE stage at b − 1): E[e_n²]; E[e_n] = 0 (Theorem 2)."""
    D, V = mom_bm1["D"], mom_bm1["V"]
    return (math.pi / 2 * D - g_second_moment(cos2, d, D, V)) / d


# ---------------------------------------------------------------------------------- binning
def c_bin_edges(T: torch.Tensor, n_bins: int, seed: int = 0, sample: int = 1_000_000) -> torch.Tensor:
    """n_bins − 1 interior edges giving equal-count bins of the true inner products (quantiles of a
    fixed random subsample of all pairs when there are more than `sample` pairs)."""
    flat = T.flatten()
    if flat.numel() > sample:
        g = torch.Generator(device="cpu").manual_seed(derive_seed(seed, "c_bin_edges"))
        idx = torch.randint(0, flat.numel(), (sample,), generator=g).to(flat.device)
        flat = flat[idx]
    qs = torch.linspace(0, 1, n_bins + 1, dtype=torch.float64)[1:-1]
    return torch.quantile(flat.double().cpu(), qs).to(device=T.device, dtype=T.dtype)


# ---------------------------------------------------------------------------------- accumulation
_GLOBAL = ("c", "cc", "e", "ee", "ce", "en", "enen", "cos2")
_BINNED = ("n", "e", "ee", "c", "en", "enen", "cos", "cos2")


@dataclass
class PairAccumulator:
    c_edges: torch.Tensor
    h_lo: float
    h_hi: float
    h_bins: int = 200
    n: int = 0
    sums: dict = field(default_factory=lambda: {k: 0.0 for k in _GLOBAL})

    def __post_init__(self):
        dev = self.c_edges.device
        self.nb = self.c_edges.numel() + 1
        self.bins = {k: torch.zeros(self.nb, dtype=torch.float64, device=dev) for k in _BINNED}
        self.hist = torch.zeros(self.h_bins, dtype=torch.float64, device=dev)
        self.under = 0
        self.over = 0

    def add(self, c: torch.Tensor, e: torch.Tensor, y_norm: torch.Tensor, x_norm: torch.Tensor) -> None:
        """c, e: (q, n) chunk of true inner products and errors; y_norm: (q,), x_norm: (n,)."""
        inv = 1.0 / (y_norm.double()[:, None] * x_norm.double()[None, :])
        c64, e64 = c.double(), e.double()
        en, cos = (e64 * inv).flatten(), (c64 * inv).flatten()
        c64, e64 = c64.flatten(), e64.flatten()
        self.n += c64.numel()
        s = self.sums
        for k, v in (("c", c64), ("cc", c64 * c64), ("e", e64), ("ee", e64 * e64), ("ce", c64 * e64),
                     ("en", en), ("enen", en * en), ("cos2", cos * cos)):
            s[k] += v.sum().item()
        idx = torch.bucketize(c.flatten().contiguous(), self.c_edges)
        B = self.bins
        B["n"] += torch.bincount(idx, minlength=self.nb).double()
        for k, w in (("e", e64), ("ee", e64 * e64), ("c", c64), ("en", en), ("enen", en * en),
                     ("cos", cos), ("cos2", cos * cos)):
            B[k] += torch.bincount(idx, weights=w, minlength=self.nb)
        ef = e.flatten()
        self.under += int((ef < self.h_lo).sum())
        self.over += int((ef > self.h_hi).sum())
        self.hist += torch.histc(ef.float(), bins=self.h_bins, min=self.h_lo, max=self.h_hi).double()

    def result(self) -> dict:
        s, n = self.sums, self.n
        var_c = s["cc"] / n - (s["c"] / n) ** 2
        cov_ce = s["ce"] / n - (s["c"] / n) * (s["e"] / n)
        B = {k: v.cpu().numpy() for k, v in self.bins.items()}
        cnt = np.maximum(B["n"], 1)
        mean_e = B["e"] / cnt
        return {
            "pairs": n,
            "mean_error": s["e"] / n,
            "mean_sq_error": s["ee"] / n,
            "mean_en": s["en"] / n,
            "mean_en2": s["enen"] / n,              # E[e²/(‖x‖²‖y‖²)]: D_prod of the paper for unit vectors
            "mean_cos2": s["cos2"] / n,
            "slope": cov_ce / var_c,                 # least-squares slope of e on c (bias factor)
            "bins": {
                "count": B["n"].tolist(),
                "mean_c": (B["c"] / cnt).tolist(),
                "mean_e": mean_e.tolist(),
                "var_e": (B["ee"] / cnt - mean_e ** 2).tolist(),
                "mean_en": (B["en"] / cnt).tolist(),
                "mean_en2": (B["enen"] / cnt).tolist(),
                "mean_cos": (B["cos"] / cnt).tolist(),
                "mean_cos2": (B["cos2"] / cnt).tolist(),
            },
            "hist": {"lo": self.h_lo, "hi": self.h_hi, "counts": self.hist.cpu().numpy().tolist(),
                     "under": self.under, "over": self.over},
        }


def evaluate(quantizer, X: torch.Tensor, Y: torch.Tensor, T: torch.Tensor, c_edges: torch.Tensor,
             h_range: tuple, query_chunk: int = 100, h_bins: int = 200) -> dict:
    """Quantize the database once with `quantizer` (Algorithm 1 or 2), then stream all query–database
    pairs through a PairAccumulator. T = Y @ Xᵀ (true inner products, computed once by the caller)."""
    Xt = quantizer.dequant(quantizer.quant(X))
    x_norm = X.norm(dim=1)
    rel = ((X - Xt) ** 2).sum(1).double() / (x_norm.double() ** 2)
    acc = PairAccumulator(c_edges=c_edges, h_lo=h_range[0], h_hi=h_range[1], h_bins=h_bins)
    y_norm = Y.norm(dim=1)
    for s in range(0, Y.shape[0], query_chunk):
        Yc = Y[s:s + query_chunk]
        Tc = T[s:s + query_chunk]
        acc.add(Tc, Yc @ Xt.T - Tc, y_norm[s:s + query_chunk], x_norm)
    out = acc.result()
    out["relative_mse"] = rel.mean().item()
    del Xt
    return out
