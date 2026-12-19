"""TurboQuant KV cache for Hugging Face transformers (Stage 8). Library component.

Paper §4.3: "TurboQuant … quantization during the streaming generation"; 2.5- and 3.5-bit settings split
the channels into outlier and non-outlier sets with "two independent instances of TurboQuant", the outliers
at the higher precision ("32 outlier channels at 3 bits, remaining 96 at 2 bits"). The outlier rule follows
the cited QJL paper: outlier channels are identified during the prompt phase by their average magnitude
over tokens (ASSUMPTIONS A14: per layer and per KV head, top-n channels by mean |x| over the prompt).

Semantics (ASSUMPTIONS A25), the standard ones for KV-cache quantization studies:
  * prefill — attention during the prompt's own forward pass uses the exact keys/values; the cache then
    stores only their quantized reconstructions;
  * generation — every new token's key and value are quantized as soon as they enter the cache, and all
    attention during generation (including a token attending to itself) uses quantized keys/values.
The cache stores the reconstructions x̃ (in the model's dtype). TurboQuant is data-oblivious and
deterministic, so storing x̃ is numerically identical to storing the codes and decoding at every step;
the code size is accounted exactly by `bits_per_token` (Stage 5 formula).

Each quantized (sub-)vector keeps its own norm (and γ for TurboQuant_prod) in `norm_dtype` (default fp16,
ASSUMPTIONS A4: measured ≤ 8e-6 relative change).

EXTENSION — not part of the paper (ASSUMPTIONS A28, Stage 8a2): `KVQuantSpec(center=True)` stores, per layer and
KV head, the mean μ of the prompt's vectors (computed during the prefill, like the outlier channels; kept in the
model's dtype) and quantizes x − μ instead of x: x̃ = μ + TurboQuant(x − μ). TurboQuant's error is D·‖x‖², so a
large offset shared by all tokens (Qwen2.5's key-projection bias) inflates the error relative to the part of x
that differs between tokens by 1/(1 − ρ), ρ = ‖μ‖²/mean‖x‖² (SPEC D5). Off by default; with center=False every
operation is exactly the paper's.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .quant_mse import TurboQuantMSE, TurboQuantMSEConfig
from .quant_prod import TurboQuantProd, TurboQuantProdConfig
from .seeding import derive_seed

__all__ = ["KVQuantSpec", "KVCacheConfig", "TurboQuantKVCache", "select_outlier_channels", "bits_per_token",
           "expected_error_ratio", "expected_error", "center_bits"]


@dataclass(frozen=True)
class KVQuantSpec:
    """How the head vectors of one kind (keys or values) are quantized."""
    bits: int                         # bits per regular channel
    variant: str = "mse"              # "mse" (Algorithm 1) or "prod" (Algorithm 2)
    n_outlier: int = 0                # outlier channels per head (0 = no split)
    bits_outlier: int | None = None   # bits per outlier channel
    center: bool = False              # EXTENSION (A28, not in the paper): quantize x − μ (prompt mean per layer, head)

    def __post_init__(self):
        if self.variant not in ("mse", "prod"):
            raise ValueError("variant must be 'mse' or 'prod'")
        if self.n_outlier and self.bits_outlier is None:
            raise ValueError("bits_outlier is required when n_outlier > 0")

    def avg_bits(self, head_dim: int) -> float:
        """Index bits per channel (the paper's '2.5-bit' / '3.5-bit' number; excludes norms)."""
        if not self.n_outlier:
            return float(self.bits)
        return (self.n_outlier * self.bits_outlier + (head_dim - self.n_outlier) * self.bits) / head_dim

    def label(self, head_dim: int) -> str:
        split = f"{self.n_outlier}@{self.bits_outlier}+{head_dim - self.n_outlier}@{self.bits}" if self.n_outlier \
            else f"{head_dim}@{self.bits}"
        return f"{self.variant}:{split}" + ("+center" if self.center else "")


@dataclass(frozen=True)
class KVCacheConfig:
    keys: KVQuantSpec | None              # None keeps full precision
    values: KVQuantSpec | None
    seed: int = 0
    norm_dtype: torch.dtype = torch.float16
    name: str = ""


def bits_per_token(cfg: KVCacheConfig, head_dim: int, norm_bits: int = 16, full_bits: int = 16) -> dict:
    """Bits per head vector for keys and values: index bits and with the stored floats (norms, γ)."""
    out = {}
    for kind, spec in (("keys", cfg.keys), ("values", cfg.values)):
        if spec is None:
            out[kind] = {"index": full_bits * head_dim, "total": full_bits * head_dim}
            continue
        n_sets = 2 if spec.n_outlier else 1
        floats = n_sets * (2 if spec.variant == "prod" else 1)
        index = round(spec.avg_bits(head_dim) * head_dim)
        out[kind] = {"index": index, "total": index + floats * norm_bits}
    out["per_coordinate_index"] = (out["keys"]["index"] + out["values"]["index"]) / (2 * head_dim)
    out["per_coordinate_total"] = (out["keys"]["total"] + out["values"]["total"]) / (2 * head_dim)
    out["compression_vs_fp16"] = 2 * full_bits * head_dim / (out["keys"]["total"] + out["values"]["total"])
    return out


def center_bits(cfg: KVCacheConfig, head_dim: int, mean_bits: int = 16) -> dict:
    """One-off storage of the extension (A28): the mean μ, head_dim numbers per layer and KV head and kind,
    stored once for the whole sequence (not per token)."""
    return {kind: (mean_bits * head_dim if spec is not None and spec.center else 0)
            for kind, spec in (("keys", cfg.keys), ("values", cfg.values))}


def select_outlier_channels(x: torch.Tensor, n: int) -> torch.Tensor:
    """x: (batch, heads, tokens, head_dim) → (heads, n) channel indices with the largest mean |x| over
    batch and tokens (QJL: 'average magnitude over tokens', computed on the prompt), sorted ascending."""
    score = x.float().abs().mean(dim=(0, 2))                      # (heads, head_dim)
    return score.topk(n, dim=-1).indices.sort(dim=-1).values


def expected_error_ratio(spec: KVQuantSpec, x: torch.Tensor, outliers: torch.Tensor | None = None) -> float:
    """Theory: E Σ‖x − x̃‖² / Σ‖x‖² over the vectors x (batch, heads, tokens, head_dim) for this spec. Each
    (sub-)vector's expected error is D·‖x_part‖² with D = d·C(f_X, b) (Theorem 1, Algorithm 1) or
    (π/2 − 1/d)·D_mse(b − 1) (Algorithm 2, SPEC D3), at the part's own dimension d."""
    from . import codebook as cb

    def D(d, b):
        if spec.variant == "mse":
            return cb.solve_codebook(d, b).unit_mse
        return (math.pi / 2 - 1 / d) * cb.solve_codebook(d, b - 1).unit_mse

    xf = x.float()
    tot = (xf ** 2).sum().item()
    if not spec.n_outlier:
        return D(x.shape[-1], spec.bits)
    mask = torch.zeros(x.shape[1], x.shape[-1], dtype=torch.bool, device=x.device)
    mask.scatter_(1, outliers, True)
    e_out = (xf ** 2 * mask[None, :, None, :]).sum().item()
    return (D(spec.n_outlier, spec.bits_outlier) * e_out + D(x.shape[-1] - spec.n_outlier, spec.bits) * (tot - e_out)) / tot


def expected_error(spec: KVQuantSpec, x: torch.Tensor, outliers: torch.Tensor | None = None,
                   mu: torch.Tensor | None = None) -> float:
    """Theory: E Σ‖x − x̃‖² over the vectors x (batch, heads, tokens, head_dim) for this spec — the absolute
    version of `expected_error_ratio`. With the extension (spec.center) the quantized vectors are x − μ
    (mu: (heads, head_dim), the stored mean), so each part's error is D·‖(x − μ)_part‖²."""
    from . import codebook as cb

    def D(d, b):
        if spec.variant == "mse":
            return cb.solve_codebook(d, b).unit_mse
        return (math.pi / 2 - 1 / d) * cb.solve_codebook(d, b - 1).unit_mse

    xf = x.float()
    if spec.center:
        if mu is None:
            raise ValueError("spec.center needs the stored mean mu")
        xf = xf - mu.float()[None, :, None, :]
    tot = (xf ** 2).sum().item()
    if not spec.n_outlier:
        return D(x.shape[-1], spec.bits) * tot
    mask = torch.zeros(x.shape[1], x.shape[-1], dtype=torch.bool, device=x.device)
    mask.scatter_(1, outliers, True)
    e_out = (xf ** 2 * mask[None, :, None, :]).sum().item()
    return D(spec.n_outlier, spec.bits_outlier) * e_out + D(x.shape[-1] - spec.n_outlier, spec.bits) * (tot - e_out)


class _FastQDQ:
    """Algorithm 1 or 2, quantize then dequantize, for rows x (N, d) in fp32 — the same tensor operations,
    in the same order and chunking, as TurboQuantMSE/TurboQuantProd .quant() followed by .dequant() (tested
    bit-identical), but without host synchronisation: store_norm's range checks (finite, ≤ the fp16 maximum)
    are accumulated in a device flag and verified once by `cache.verify()` (after each prefill / answer).
    Decoding calls this ~4 times per layer per token, so per-call syncs would stall the GPU."""

    def __init__(self, q, norm_dtype):
        self.prod = isinstance(q, TurboQuantProd)
        m = q.mse if self.prod else q
        self.Pi, self.c, self.t = m.Pi, m.centroids, m.boundaries
        if self.prod:
            self.S, self.scale = q.qjl.S, q.qjl.scale
        self.nd = norm_dtype
        self.fmax = torch.finfo(norm_dtype).max if norm_dtype in (torch.float16, torch.bfloat16) else math.inf
        self.step = max(1, q.config.max_chunk_elements // m.d)

    def _rows(self, x, fn):
        if x.shape[0] <= self.step:
            return fn(x)
        return torch.cat([fn(x[s:s + self.step]) for s in range(0, x.shape[0], self.step)])

    def __call__(self, x: torch.Tensor, bad: torch.Tensor) -> torch.Tensor:
        norm = x.norm(dim=-1, keepdim=True)
        u = x / norm.clamp_min(torch.finfo(x.dtype).tiny)
        idx = self._rows(u, lambda r: torch.bucketize((r @ self.Pi.T).contiguous(), self.t).to(torch.uint8))
        xm = self._rows(idx, lambda r: self.c[r.long()] @ self.Pi)
        checks = [norm]
        if self.prod:
            res = u - xm
            z = self._rows(res, lambda r: torch.where(r @ self.S.T >= 0, 1, -1).to(torch.int8))
            gamma = res.norm(dim=-1, keepdim=True)
            checks.append(gamma)
            xm = xm + self._rows(z, lambda r: self.scale * (r.to(xm.dtype) @ self.S)) * gamma.to(self.nd).to(xm.dtype)
        for v in checks:
            bad |= (~torch.isfinite(v) | (v > self.fmax)).any()
        return xm * norm.to(self.nd).to(xm.dtype)


class TurboQuantKVCache:
    """Mixin-free factory: `TurboQuantKVCache.create(cfg)` returns a transformers DynamicCache subclass
    instance (the class is built lazily so the library does not import transformers at import time)."""

    _cls = None

    @classmethod
    def create(cls, cfg: KVCacheConfig, exact_prefill: bool = True):
        if cls._cls is None:
            cls._cls = _build_class()
        return cls._cls(cfg, exact_prefill)

    @classmethod
    def from_exact(cls, exact_cache, cfg: KVCacheConfig):
        """Quantized copy of a cache filled by an exact prefill (the exact cache is left unchanged).
        Identical to prefilling with `create(cfg)` directly: same outliers, same stored reconstructions."""
        new = cls.create(cfg)
        for i, layer in enumerate(exact_cache.layers):
            if getattr(layer, "keys", None) is None or not layer.is_initialized:
                continue
            new.update(layer.keys, layer.values, i)
        new.verify()
        return new


_QUANTIZERS: dict = {}
_FAST: dict = {}


def _build_class():
    from transformers import DynamicCache

    class _TQCache(DynamicCache):
        def __init__(self, cfg: KVCacheConfig, exact_prefill: bool = True):
            super().__init__()
            self.tq_cfg = cfg
            self.exact_prefill = exact_prefill
            self.outliers = {}                 # (layer, kind) → (heads, n) LongTensor
            self.centers = {}                  # (layer, kind) → (heads, head_dim) fp32 mean (extension A28)
            self.quantized_tokens = {}         # layer → number of token positions quantized
            self._bad = None                   # device flag: a norm failed store_norm's checks

        # -------------------------------------------------------------- quantizers
        def _quantizer(self, layer, kind, part, d, b, variant, device):
            seed = derive_seed(self.tq_cfg.seed, "kvcache", layer, kind, part)
            key = (seed, d, b, variant, str(self.tq_cfg.norm_dtype), str(device))
            q = _QUANTIZERS.get(key)          # deterministic in the key, so shared across cache instances
            if q is None:
                common = dict(d=d, b=b, seed=seed, norm_dtype=self.tq_cfg.norm_dtype)
                q = (TurboQuantMSE(TurboQuantMSEConfig(**common), device=device) if variant == "mse"
                     else TurboQuantProd(TurboQuantProdConfig(**common), device=device))
                _QUANTIZERS[key] = q
            return q

        def _qdq(self, x, layer, kind, part, b, variant):
            """Quantize + dequantize rows of x (..., d) with the (layer, kind, part) quantizer, in fp32
            (the sync-free path, bit-identical to quantizer.dequant(quantizer.quant(x)))."""
            shape = x.shape
            q = self._quantizer(layer, kind, part, shape[-1], b, variant, x.device)
            key = id(q)
            fast = _FAST.get(key)
            if fast is None:
                fast = _FAST[key] = _FastQDQ(q, self.tq_cfg.norm_dtype)
            if self._bad is None or self._bad.device != x.device:
                self._bad = torch.zeros((), dtype=torch.bool, device=x.device)
            return fast(x.reshape(-1, shape[-1]).float(), self._bad).reshape(shape)

        def verify(self) -> None:
            """Raise if any stored norm (or γ) was non-finite or outside the norm dtype's range (A4)."""
            if self._bad is not None and bool(self._bad):
                raise ValueError("a key/value norm was non-finite or exceeded the norm dtype's range")

        def quantize(self, x: torch.Tensor, layer: int, kind: str) -> torch.Tensor:
            """x: (batch, heads, tokens, head_dim) → reconstruction x̃ in x's dtype."""
            spec = self.tq_cfg.keys if kind == "keys" else self.tq_cfg.values
            if spec is None:
                return x
            xf = x.float()
            mu = self.centers[(layer, kind)][None, :, None, :] if spec.center else None
            if mu is not None:
                xf = xf - mu                                                          # extension (A28)
            if not spec.n_outlier:
                y = self._qdq(xf, layer, kind, "all", spec.bits, spec.variant)
            else:
                B, H, T, D = x.shape
                out_idx = self.outliers[(layer, kind)]                                # (H, n)
                mask = torch.ones(H, D, dtype=torch.bool, device=x.device)
                mask.scatter_(1, out_idx, False)
                reg_idx = torch.arange(D, device=x.device).expand(H, D)[mask].view(H, D - spec.n_outlier)
                gi = lambda idx: idx[None, :, None, :].expand(B, H, T, idx.shape[-1])
                y = torch.empty_like(xf)
                y.scatter_(3, gi(out_idx), self._qdq(xf.gather(3, gi(out_idx)), layer, kind, "outlier",
                                                     spec.bits_outlier, spec.variant))
                y.scatter_(3, gi(reg_idx), self._qdq(xf.gather(3, gi(reg_idx)), layer, kind, "regular",
                                                     spec.bits, spec.variant))
            if mu is not None:
                y = y + mu
            return y.to(x.dtype)

        # -------------------------------------------------------------- transformers hook
        def update(self, key_states, value_states, layer_idx, *args, **kwargs):
            first = layer_idx >= len(self.layers) or not self.layers[layer_idx].is_initialized
            if first:                                                      # the prompt (prefill)
                for kind, x, spec in (("keys", key_states, self.tq_cfg.keys), ("values", value_states, self.tq_cfg.values)):
                    if spec is not None and spec.center:          # extension (A28): mean stored in x's dtype
                        self.centers[(layer_idx, kind)] = x.float().mean(dim=(0, 2)).to(x.dtype).float()
                    if spec is not None and spec.n_outlier:       # outliers ranked on what is quantized
                        xs = x.float() - self.centers[(layer_idx, kind)][None, :, None, :] if spec.center else x
                        self.outliers[(layer_idx, kind)] = select_outlier_channels(xs, spec.n_outlier)
            qk = self.quantize(key_states, layer_idx, "keys")
            qv = self.quantize(value_states, layer_idx, "values")
            self.quantized_tokens[layer_idx] = self.quantized_tokens.get(layer_idx, 0) + key_states.shape[-2]
            keys, values = super().update(qk, qv, layer_idx, *args, **kwargs)
            if first and self.exact_prefill:
                return key_states, value_states
            return keys, values

    return _TQCache
