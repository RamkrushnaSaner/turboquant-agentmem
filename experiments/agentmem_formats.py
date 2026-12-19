"""AgentMem Phase 1 · A4 — the memory formats compared at equal budgets (protocol §7, §14).

One *unit* = one model × family × bits × run (seed). Building a unit gives
  · for "reconstruction" families (exact, scalar, binary, TurboQuant, TurboQuant + mean removal, PQ): x̂ for every
    memory, float32 — the score of a question is ⟨q, x̂⟩, which equals each method's own estimator (checked);
  · for RaBitQ: FAISS's trained index and the codes of every memory — scored by FAISS's own search (its decoded vectors
    do not reproduce its estimator);
  · the byte cost of each *format* the unit stands for (per memory incl. the 8-byte id, plus fixed overheads held in
    RAM to search), measured from the stored arrays and checked against the formulas of §14.
A unit can stand for several formats: "exact" → fp32 and fp16 (same values, different capacity); TurboQuant 2 / 3 bits
→ itself and "+ re-check" (same RAM, the top 20 re-ranked from the float16 copy on disk).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from turboquant.packing import pack_bits
from turboquant.seeding import derive_seed

ID_BYTES = 8
SAMPLE = 100_000
RECHECK = 20
BASE_SEED = 20261211
RECHECK_BITS = (2, 3)
CENTRED_BITS = (2, 3)
FAMILIES = ("exact", "sq", "binary", "tq", "tqc", "pq", "rabitq")


@dataclass(frozen=True)
class Unit:
    family: str
    bits: int = 0
    run: int = 0
    dim: int | None = None          # X2: Matryoshka truncation (None = the model's full dimension)

    def __post_init__(self):
        assert self.family in FAMILIES, self.family

    @property
    def key(self) -> str:
        b = f"{self.bits}b" if self.bits else ""
        return f"{self.family}{b}-r{self.run}" + (f"@{self.dim}" if self.dim else "")

    @property
    def formats(self) -> list:
        """Names of the formats this unit stands for (runs of the same format share the name)."""
        sfx = f"@{self.dim}" if self.dim else ""
        if self.family == "exact":
            return ["fp32" + sfx] if self.dim else ["fp32", "fp16"]
        if self.family == "sq":
            return [{8: "int8", 4: "sq4"}[self.bits]]
        if self.family == "binary":
            return ["binary"]
        if self.family == "tq":
            out = [f"tq{self.bits}{sfx}"]
            return out + ([f"tq{self.bits}+rc"] if self.bits in RECHECK_BITS and not self.dim else [])
        return [f"{self.family}{self.bits}{sfx}"]


def units_for(model_dim: int, extras: bool) -> list:
    """All units of one model in the order fixed in §14 (decisive first, RaBitQ last; X2 at the end of E1)."""
    R = (0, 1, 2)
    u = [Unit("exact"), *[Unit("sq", 8, r) for r in R], *[Unit("tq", 3, r) for r in R]]
    u += [Unit("tq", b, r) for b in (1, 2, 4) for r in R]
    u += [Unit("sq", 4, r) for r in R] + [Unit("binary")]
    u += [Unit("tqc", b, r) for b in CENTRED_BITS for r in R]
    u += [Unit("pq", b, r) for b in (1, 2, 3, 4) for r in R]
    u += [Unit("rabitq", b, r) for b in (1, 2, 3, 4) for r in R]
    if extras:
        u += [Unit("exact", dim=512)] + [Unit("tq", b, r, dim=512) for b in (2, 3, 4) for r in R]
    return u


def truncate(X: torch.Tensor, dim: int | None) -> torch.Tensor:
    """Matryoshka truncation: first `dim` coordinates, renormalised (float32)."""
    X = X.float()
    if not dim:
        return X
    return torch.nn.functional.normalize(X[:, :dim], dim=1)


def sample_rows(n: int, run: int, size: int = SAMPLE) -> np.ndarray:
    rng = np.random.default_rng(derive_seed(BASE_SEED, f"a4-sample-{run}"))
    return np.sort(rng.choice(n, size=min(size, n), replace=False))


@dataclass
class Built:
    unit: Unit
    d: int
    recon: torch.Tensor | None = None            # (n, d) float32 x̂
    costs: dict = field(default_factory=dict)    # format → {"fixed": bytes, "per_memory": bytes incl. id}
    measured: dict = field(default_factory=dict)  # array bytes as stored, and the §14 formula
    seconds: float = 0.0
    faiss: dict | None = None                    # RaBitQ: {"index", "codes", "code_size"}
    info: dict = field(default_factory=dict)

    def release(self):
        self.recon = None
        self.faiss = None


def _cost(fixed: int, per_vector: int) -> dict:
    return {"fixed": int(fixed), "per_memory": int(per_vector) + ID_BYTES}


# ---------------------------------------------------------------------------------- the families
def build_exact(unit: Unit, X: torch.Tensor) -> Built:
    d = X.shape[1]
    Xf = X.float()
    b = Built(unit, d, recon=Xf)
    stored16 = X.to(torch.float16)
    if unit.dim:
        b.costs = {f"fp32@{unit.dim}": _cost(0, 4 * d)}
        b.measured = {f"fp32@{unit.dim}": {"array_bytes": Xf.nelement() * 4, "formula": X.shape[0] * 4 * d}}
    else:
        b.costs = {"fp32": _cost(0, 4 * d), "fp16": _cost(0, 2 * d)}
        b.measured = {"fp32": {"array_bytes": Xf.nelement() * Xf.element_size(), "formula": X.shape[0] * 4 * d},
                      "fp16": {"array_bytes": stored16.nelement() * stored16.element_size(), "formula": X.shape[0] * 2 * d}}
    return b


def sq_train(S: torch.Tensor) -> tuple:
    return S.min(0).values.float(), S.max(0).values.float()


def sq_encode(X: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, b: int) -> torch.Tensor:
    """FAISS ScalarQuantizer QT_8bit / QT_4bit: code = ⌊(2ᵇ − 1)·t⌋, t = (x − lo)/(hi − lo) clipped to [0, 1]."""
    L = (1 << b) - 1
    diff = (hi - lo).clamp_min(1e-30)
    t = ((X.float() - lo) / diff).clamp(0, 1)
    return torch.floor(t * L).to(torch.uint8)


def sq_decode(codes: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, b: int) -> torch.Tensor:
    L = (1 << b) - 1
    return lo + (codes.float() + 0.5) / L * (hi - lo)


def build_sq(unit: Unit, X: torch.Tensor) -> Built:
    n, d = X.shape
    b = unit.bits
    lo, hi = sq_train(X[torch.as_tensor(sample_rows(n, unit.run), device=X.device)].float())
    codes = torch.cat([sq_encode(X[s:s + 65536], lo, hi, b) for s in range(0, n, 65536)])
    recon = torch.cat([sq_decode(codes[s:s + 65536], lo, hi, b) for s in range(0, n, 65536)])
    packed = pack_bits(codes.cpu(), b) if b < 8 else codes
    name = unit.formats[0]
    out = Built(unit, d, recon=recon, info={"range_min": float(lo.min()), "range_max": float(hi.max())})
    out.costs = {name: _cost(2 * d * 4, b * d // 8)}
    out.measured = {name: {"array_bytes": int(packed.nelement() * packed.element_size()), "formula": n * b * d // 8}}
    return out


def build_binary(unit: Unit, X: torch.Tensor) -> Built:
    n, d = X.shape
    c = (X.float() > 0).to(torch.uint8)
    recon = 2.0 * c.float() - 1.0
    packed = pack_bits(c.cpu(), 1)
    out = Built(unit, d, recon=recon)
    out.costs = {"binary": _cost(0, d // 8)}
    out.measured = {"binary": {"array_bytes": int(packed.nelement()), "formula": n * d // 8}}
    return out


def tq_index(d: int, b: int, run: int, device):
    from turboquant.index import TurboQuantIndex

    return TurboQuantIndex(d, b, "mse", seed=derive_seed(BASE_SEED, f"a4-tq-{run}"), device=device)


def build_tq(unit: Unit, X: torch.Tensor, centred: bool = False) -> Built:
    n, d = X.shape
    Xf = X.float()
    mu = None
    if centred:
        S = Xf[torch.as_tensor(sample_rows(n, unit.run), device=X.device)]
        mu = S.double().mean(0).float()
        Xf = Xf - mu
    idx = tq_index(d, unit.bits, unit.run, X.device)
    idx.add(Xf)
    recon = idx.reconstruct_all()
    if centred:
        recon = recon + mu
    fixed = d * d * 4 + (1 << unit.bits) * 4 + (d * 4 if centred else 0)   # rotation Π, codebook, mean
    out = Built(unit, d, recon=recon, info={"rotation_seed": idx.seed})
    for name in unit.formats:
        out.costs[name] = _cost(fixed, unit.bits * d // 8 + 4)
        out.measured[name] = {"array_bytes": int(idx.nbytes()), "formula": n * (unit.bits * d // 8 + 4)}
    out.info["index"] = idx if not centred else None
    return out


def pq_quantizer(d: int, b: int, run: int, device):
    from .baselines import GPUProductQuantizer

    seed = derive_seed(BASE_SEED, f"a4-pq-{run}")
    if b == 3:
        return GPUProductQuantizer(d, 3, seed=seed, device=device, dsub=2, ksub=64)
    return GPUProductQuantizer(d, b, seed=seed, device=device)


def build_pq(unit: Unit, X: torch.Tensor) -> Built:
    n, d = X.shape
    pq = pq_quantizer(d, unit.bits, unit.run, X.device)
    pq.train(X[torch.as_tensor(sample_rows(n, unit.run), device=X.device)].float())
    codes = torch.cat([pq.encode(X[s:s + 65536].float()) for s in range(0, n, 65536)])
    recon = torch.cat([pq.decode(codes[s:s + 65536]) for s in range(0, n, 65536)])
    bits = pq.code_bits()
    packed = codes if bits == 8 else pack_bits(codes.cpu(), bits)
    name = unit.formats[0]
    out = Built(unit, d, recon=recon, info={"M": pq.M, "dsub": pq.dsub, "ksub": pq.ksub, "splits": pq.n_splits,
                                            "train_mse_last": pq.objective[-1] if pq.objective else None})
    out.costs = {name: _cost(pq.codebook_bytes(), unit.bits * d // 8)}
    out.measured = {name: {"array_bytes": int(packed.nelement() * packed.element_size()), "formula": n * unit.bits * d // 8}}
    out.info["quantizer"] = pq
    return out


def rabitq_index(d: int, b: int, run: int):
    import faiss

    rr = faiss.RandomRotationMatrix(d, d)
    rr.init(derive_seed(BASE_SEED, f"a4-rabitq-{run}") % (2 ** 31))
    inner = faiss.IndexRaBitQ(d, faiss.METRIC_INNER_PRODUCT, b)
    inner.qb = 0
    return faiss.IndexPreTransform(rr, inner)


def build_rabitq(unit: Unit, X: torch.Tensor) -> Built:
    import faiss

    n, d = X.shape
    Xn = np.ascontiguousarray(X.float().cpu().numpy())
    index = rabitq_index(d, unit.bits, unit.run)
    index.train(Xn[sample_rows(n, unit.run)])
    index.add(Xn)
    inner = faiss.downcast_index(index.index)
    cs = int(inner.code_size)
    codes = faiss.vector_to_array(inner.codes).reshape(n, cs)
    name = unit.formats[0]
    out = Built(unit, d, faiss={"index": index, "codes": codes, "code_size": cs})
    out.costs = {name: _cost(d * d * 4 + d * 4, cs)}               # rotation + centroid; code incl. its factors
    out.measured = {name: {"array_bytes": int(codes.nbytes), "formula": n * cs}}
    return out


def build(unit: Unit, X: torch.Tensor) -> Built:
    """X: (n, full d) float16/float32 on the run's device (truncation for X2 happens here)."""
    t = time.time()
    Xu = truncate(X, unit.dim) if unit.dim else X
    fn = {"exact": build_exact, "sq": build_sq, "binary": build_binary, "tq": build_tq,
          "tqc": lambda u, x: build_tq(u, x, centred=True), "pq": build_pq, "rabitq": build_rabitq}[unit.family]
    out = fn(unit, Xu)
    if X.device.type == "cuda":
        torch.cuda.synchronize()
    out.seconds = round(time.time() - t, 2)
    return out


# ---------------------------------------------------------------------------------- scoring
def block_scores(b: Built, Qs: torch.Tensor, rows: np.ndarray) -> torch.Tensor:
    """Scores (m, len(rows)) float32 of questions Qs against memory rows (sorted ascending), aligned to `rows`."""
    if b.recon is not None:
        return Qs.float() @ b.recon[torch.as_tensor(rows, device=b.recon.device)].T
    import faiss

    full = b.faiss["index"]
    sub = faiss.clone_index(full)
    sub.reset()
    inner = faiss.downcast_index(sub.index)
    inner.qb = 0
    inner.add_sa_codes(np.ascontiguousarray(b.faiss["codes"][rows]))
    sub.ntotal = inner.ntotal
    D, I = sub.search(np.ascontiguousarray(Qs.float().cpu().numpy()), len(rows))
    out = np.full((Qs.shape[0], len(rows)), -np.inf, dtype=np.float32)
    np.put_along_axis(out, I, D, axis=1)
    return torch.from_numpy(out).to(Qs.device)


def whole_ranked(b: Built, Qs: torch.Tensor, depth: int | None = None):
    """Memory ids ranked by score (descending; ties: lower id first), (m, L) int64, and whether each row is the full
    ranking. Reconstruction formats rank everything; RaBitQ the top `depth` (FAISS)."""
    if b.recon is not None:
        sc = Qs.float() @ b.recon.T
        order = torch.sort(sc, dim=1, descending=True, stable=True).indices
        return order, True
    depth = min(depth or 4096, b.faiss["codes"].shape[0])
    D, I = b.faiss["index"].search(np.ascontiguousarray(Qs.float().cpu().numpy()), depth)
    o = np.lexsort((I, -D), axis=1)                                 # score descending, then lower id
    I = np.take_along_axis(I, o, axis=1)
    return torch.from_numpy(I).to(Qs.device), depth >= b.faiss["codes"].shape[0]
