"""A searchable store of TurboQuant codes — maximum inner-product search over compressed vectors.

Library component (Stage 7). Used by the paper's §4.4 reproduction and meant for extensions.

Zero calibration: the quantizer depends only on (d, b, variant, seed) — never on the data — so
vectors can be added at any time, in any batch sizes, and a vector's code does not depend on what
else is in the index. There is no training step.

Storage: codes are kept bit-packed (Stage 5), so memory equals the paper's rate plus the stored
floats: mse b·d bits + ||x||; prod (b−1)·d + d bits + γ + ||x||  (`storage_bits_per_vector`).

Scoring is the paper's estimator, computed without decoding vectors to full precision:
  mse   <q, x̃> = ||x|| · <Π q, c[idx]>
  prod  <q, x̃> = ||x|| · ( <Π q, c[idx]> + (√(π/2)/d)·γ·<S q, qjl> )
Each query is projected once (Π q, S q); stored codes are unpacked chunk by chunk on the device.
"""
from __future__ import annotations

import math

import torch

from .quant_mse import TurboQuantMSE, TurboQuantMSEConfig
from .quant_prod import TurboQuantProd, TurboQuantProdConfig
from .storage import (PackedMSECode, PackedProdCode, pack_mse_code, pack_prod_code, storage_bits_per_vector,
                      unpack_mse_code, unpack_prod_code)

__all__ = ["TurboQuantIndex"]

_FORMAT_VERSION = 1


class TurboQuantIndex:
    """Inner-product search over TurboQuant codes (Algorithm 1 "mse" or Algorithm 2 "prod")."""

    def __init__(self, d: int, b: int, variant: str = "mse", seed: int = 0, device=None,
                 norm_dtype: torch.dtype = torch.float32, max_chunk_elements: int = 1 << 24):
        if variant not in ("mse", "prod"):
            raise ValueError("variant must be 'mse' (Algorithm 1) or 'prod' (Algorithm 2)")
        self.d, self.b, self.variant, self.seed = d, b, variant, seed
        self.norm_dtype, self.max_chunk_elements = norm_dtype, max_chunk_elements
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        common = dict(d=d, b=b, seed=seed, norm_dtype=norm_dtype, max_chunk_elements=max_chunk_elements)
        if variant == "mse":
            self.quantizer = TurboQuantMSE(TurboQuantMSEConfig(**common), device=self.device)
        else:
            self.quantizer = TurboQuantProd(TurboQuantProdConfig(**common), device=self.device)
        self._chunks: list = []
        self.ntotal = 0

    # ------------------------------------------------------------------ adding vectors
    def add(self, x: torch.Tensor) -> torch.Tensor:
        """Quantize and store vectors (n, d); returns their ids (n,) int64. No training needed."""
        if x.ndim != 2 or x.shape[1] != self.d:
            raise ValueError(f"expected a (n, {self.d}) tensor, got {tuple(x.shape)}")
        n = x.shape[0]
        step = max(1, self.max_chunk_elements // self.d)
        for s in range(0, n, step):
            code = self.quantizer.quant(x[s:s + step])
            self._chunks.append(pack_mse_code(code, self.b) if self.variant == "mse" else pack_prod_code(code, self.b))
        ids = torch.arange(self.ntotal, self.ntotal + n, dtype=torch.int64)
        self.ntotal += n
        return ids

    # ------------------------------------------------------------------ accounting
    def bits_per_vector(self) -> int:
        return storage_bits_per_vector(self.d, self.b, self.variant, self.norm_dtype)

    def nbytes(self) -> int:
        """Measured bytes of all stored codes (equals ntotal · bits_per_vector / 8 when 8 | d)."""
        return sum(c.nbytes() for c in self._chunks)

    # ------------------------------------------------------------------ scoring
    def _project_queries(self, q: torch.Tensor):
        q = q.to(self.device, torch.float32)
        if self.variant == "mse":
            return (q @ self.quantizer.Pi.T,)
        return q @ self.quantizer.mse.Pi.T, q @ self.quantizer.qjl.S.T

    def _slices(self):
        """Yield (first_id, packed slice) with at most max_chunk_elements decoded floats each."""
        rows = max(1, self.max_chunk_elements // self.d)
        start = 0
        for c in self._chunks:
            n = c.num_vectors()
            for s in range(0, n, rows):
                e = min(n, s + rows)
                if self.variant == "mse":
                    yield start + s, PackedMSECode(idx=c.idx[s:e], norm=c.norm[s:e], d=c.d, b=c.b)
                else:
                    yield start + s, PackedProdCode(idx=c.idx[s:e], qjl=c.qjl[s:e], gamma=c.gamma[s:e],
                                                    norm=c.norm[s:e], d=c.d, b=c.b)
            start += n

    def _decoded_operands(self, packed):
        """Per-slice tensors the scores need: (centroid rows, norms[, signs, γ])."""
        if self.variant == "mse":
            code = unpack_mse_code(packed)
            Y = self.quantizer.centroids[code.idx.long()]
            return Y, code.norm.to(torch.float32).reshape(1, -1)
        code = unpack_prod_code(packed)
        Y = self.quantizer.mse.centroids[code.idx.long()]
        return (Y, code.norm.to(torch.float32).reshape(1, -1), code.qjl.to(torch.float32),
                code.gamma.to(torch.float32).reshape(1, -1))

    def _score(self, proj, ops):
        if self.variant == "mse":
            (qr,), (Y, norm) = proj, ops
            return (qr @ Y.T) * norm
        (qr, qs), (Y, norm, z, gamma) = proj, ops
        return (qr @ Y.T + self.quantizer.qjl.scale * (qs @ z.T) * gamma) * norm

    def scores(self, queries: torch.Tensor) -> torch.Tensor:
        """All estimated inner products (m, ntotal). Memory m·ntotal floats — for small indexes/tests."""
        proj = self._project_queries(queries)
        out = torch.empty(queries.shape[0], self.ntotal, dtype=torch.float32, device=self.device)
        for start, packed in self._slices():
            s = self._score(proj, self._decoded_operands(packed))
            out[:, start:start + s.shape[1]] = s
        return out

    def search(self, queries: torch.Tensor, k: int, query_chunk: int = 1024):
        """Top-k by estimated inner product. Returns (scores (m, k) descending, ids (m, k) int64),
        with k reduced to ntotal if the index holds fewer vectors."""
        if self.ntotal == 0:
            raise ValueError("the index is empty")
        if queries.ndim != 2 or queries.shape[1] != self.d:
            raise ValueError(f"expected queries of shape (m, {self.d})")
        k = min(int(k), self.ntotal)
        m = queries.shape[0]
        best_v = torch.full((m, k), -math.inf, dtype=torch.float32, device=self.device)
        best_i = torch.full((m, k), -1, dtype=torch.int64, device=self.device)
        projs = [self._project_queries(queries[s:s + query_chunk]) for s in range(0, m, query_chunk)]
        for start, packed in self._slices():
            ops = self._decoded_operands(packed)
            for j, s in enumerate(range(0, m, query_chunk)):
                sc = self._score(projs[j], ops)
                kk = min(k, sc.shape[1])
                v, i = sc.topk(kk, dim=1)
                v = torch.cat([best_v[s:s + query_chunk], v], dim=1)
                i = torch.cat([best_i[s:s + query_chunk], i + start], dim=1)
                top = v.topk(k, dim=1)
                best_v[s:s + query_chunk] = top.values
                best_i[s:s + query_chunk] = i.gather(1, top.indices)
        return best_v, best_i

    def reconstruct_all(self) -> torch.Tensor:
        """x̃ for every stored vector (ntotal, d) — the paper's DeQuant; for checks and analysis."""
        parts = []
        for c in self._chunks:
            code = unpack_mse_code(c) if self.variant == "mse" else unpack_prod_code(c)
            parts.append(self.quantizer.dequant(code))
        return torch.cat(parts) if parts else torch.empty(0, self.d, device=self.device)

    # ------------------------------------------------------------------ persistence
    def state_dict(self) -> dict:
        """Config + packed codes. Π and S are not stored: they are regenerated from the seed (A11)."""
        def cpu(c):
            fields = ("idx", "norm") if self.variant == "mse" else ("idx", "qjl", "gamma", "norm")
            return {f: getattr(c, f).cpu() for f in fields}

        return {"format": _FORMAT_VERSION, "d": self.d, "b": self.b, "variant": self.variant, "seed": self.seed,
                "norm_dtype": str(self.norm_dtype).replace("torch.", ""), "max_chunk_elements": self.max_chunk_elements,
                "ntotal": self.ntotal, "chunks": [cpu(c) for c in self._chunks]}

    @classmethod
    def from_state_dict(cls, state: dict, device=None) -> "TurboQuantIndex":
        if state.get("format") != _FORMAT_VERSION:
            raise ValueError(f"unsupported index format {state.get('format')}")
        idx = cls(state["d"], state["b"], state["variant"], state["seed"], device=device,
                  norm_dtype=getattr(torch, state["norm_dtype"]), max_chunk_elements=state["max_chunk_elements"])
        for c in state["chunks"]:
            t = {k: v.to(idx.device) for k, v in c.items()}
            if idx.variant == "mse":
                idx._chunks.append(PackedMSECode(d=idx.d, b=idx.b, **t))
            else:
                idx._chunks.append(PackedProdCode(d=idx.d, b=idx.b, **t))
        idx.ntotal = state["ntotal"]
        if sum(c.num_vectors() for c in idx._chunks) != idx.ntotal:
            raise ValueError("corrupted index state: vector count mismatch")
        return idx

    def save(self, path: str) -> None:
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path: str, device=None) -> "TurboQuantIndex":
        return cls.from_state_dict(torch.load(path, map_location="cpu", weights_only=True), device=device)

    def __repr__(self):
        return (f"TurboQuantIndex(variant={self.variant}, d={self.d}, b={self.b}, ntotal={self.ntotal}, "
                f"bits/vector={self.bits_per_vector()}, device={self.device})")
