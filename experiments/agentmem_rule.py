"""The AgentMem deployment rule (protocol §16): which format a memory store should use for a given RAM budget.

    choose_format(n, d, ram_bytes)                     → {"format", "bits", "dim", "recheck", "keeps_all", ...}

Bytes are counted as in A4 (§14): fixed overheads held in RAM (TurboQuant: the d × d rotation in float32 and the
codebook) plus, per memory, the code, a float32 norm and an 8-byte id. The float16 copy used for re-checking lives on
disk and is not part of the RAM budget.

1. Everything fits at fp16 → fp16, exact search (no compression).
2. Otherwise TurboQuant at the largest b ∈ {4, 3, 2, 1} that keeps every memory, re-checking the top k(b) candidates
   against the float16 copy on disk.
3. Nothing fits → TurboQuant 1 bit on the memories that fit (which ones: Phase 3), re-checked as in 2.

k(b) — RECHECK_DEPTH — was measured in A5 (`results/a5/report.json`): the smallest depth in {10, 20, 40, 80, 160} at
which Recall@5 vs exact search is ≥ 0.99 on both embedding models. Protocol §16's option 4 (Matryoshka models: half the
dimensions at 4 bits instead of 2 bits) was dropped by A5: with re-check it gained +0.0005 Hit@5 [+0.0000, +0.0015],
not above 0.
"""
from __future__ import annotations

ID_BYTES = 8
NORM_BYTES = 4
BITS = (4, 3, 2, 1)
RECHECK_DEPTH = {1: 80, 2: 40, 3: 20, 4: 10}      # A5, 2026-12-21: Recall@5 ≥ 0.99 on Qwen3 and gte-modernbert


def fp16_bytes(n: int, d: int) -> int:
    return n * (2 * d + ID_BYTES)


def tq_fixed(d: int, b: int) -> int:
    """Rotation Π (d × d float32) and the 2ᵇ-entry float32 codebook."""
    return d * d * 4 + (1 << b) * 4


def tq_per_memory(d: int, b: int) -> int:
    return b * d // 8 + NORM_BYTES + ID_BYTES


def tq_bytes(n: int, d: int, b: int) -> int:
    return tq_fixed(d, b) + n * tq_per_memory(d, b)


def _share(n: int, ram: float, fixed: int, per: int) -> float:
    if n <= 0:
        return 1.0
    return float(min(1.0, max(0.0, (ram - fixed) // per / n)))


def choose_format(n: int, d: int, ram_bytes: float, disk_copy: bool = True, depths: dict | None = None) -> dict:
    """The rule of §16. Returns the format name (as in A4's tables: "fp16", "tq3"), bits (0 for fp16), dimensions,
    the re-check depth (0 = none), whether every memory fits, the share of memories that fit, and the RAM the format
    uses for what it keeps."""
    depths = RECHECK_DEPTH if depths is None else depths
    if fp16_bytes(n, d) <= ram_bytes:
        return {"format": "fp16", "bits": 0, "dim": d, "recheck": 0, "keeps_all": True, "share": 1.0,
                "case": "fp16", "ram_used": fp16_bytes(n, d)}
    fit = [b for b in BITS if tq_bytes(n, d, b) <= ram_bytes]
    if fit:
        b = fit[0]
        return {"format": f"tq{b}", "bits": b, "dim": d, "recheck": depths[b] if disk_copy else 0, "keeps_all": True,
                "share": 1.0, "case": "tq", "ram_used": tq_bytes(n, d, b)}
    share = _share(n, ram_bytes, tq_fixed(d, 1), tq_per_memory(d, 1))
    kept = int(round(share * n))
    return {"format": "tq1", "bits": 1, "dim": d, "recheck": depths[1] if disk_copy else 0, "keeps_all": False,
            "share": share, "case": "fallback", "ram_used": (tq_fixed(d, 1) + kept * tq_per_memory(d, 1)) if kept else 0}
