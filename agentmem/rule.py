"""The deployment rule from Phase 1 (protocol `docs/AGENTMEM_P1_PROTOCOL.md` §16, measured in A5): which format a
memory store uses for a RAM budget. `experiments/agentmem_rule.py` builds on these functions;
`tests/test_agentmem_store.py` checks that both make the same choice.

Bytes are counted as in A4 (§14): fixed overheads held in RAM (TurboQuant: the d × d rotation in float32 and the
codebook) plus, per memory, the code, a float32 norm and an 8-byte id. The float16 copy used for re-checking lives on
disk and is not part of the RAM budget.

1. Everything fits at fp16 → fp16, exact search.
2. Otherwise TurboQuant at the largest b ∈ {4, 3, 2, 1} that keeps every memory, re-checking the top k(b) candidates
   against the float16 copy: k(b) = 80, 40, 20, 10 for b = 1, 2, 3, 4 (A5: Recall@5 vs exact ≥ 0.99 on both models).
3. Nothing fits → not every memory can be kept. The store then refuses, or forgets random single memories (Phase 3,
   `docs/AGENTMEM_P3_PROTOCOL.md`) until FORGET_TO of what 1 bit can hold is left.
"""
from __future__ import annotations

ID_BYTES = 8
NORM_BYTES = 4
BITS = (4, 3, 2, 1)
RECHECK_DEPTH = {1: 80, 2: 40, 3: 20, 4: 10}
DISTINCT_DEPTH = {1: 320, 2: 160, 3: 80, 4: 40, 0: 80}    # with one memory per task: the first re-check, chosen in C2;
#                                                           0: exact search, where it only sets how many are read at first
FORGET_TO = 0.9


def fp16_bytes(n: int, d: int) -> int:
    return n * (2 * d + ID_BYTES)


def tq_fixed(d: int, b: int) -> int:
    return d * d * 4 + (1 << b) * 4


def tq_per_memory(d: int, b: int) -> int:
    return b * d // 8 + NORM_BYTES + ID_BYTES


def tq_bytes(n: int, d: int, b: int) -> int:
    return tq_fixed(d, b) + n * tq_per_memory(d, b)


def capacity(d: int, ram_bytes: float) -> int:
    """How many memories 1 bit per coordinate can hold in ram_bytes."""
    return max(0, int((ram_bytes - tq_fixed(d, 1)) // tq_per_memory(d, 1)))


def choose(n: int, d: int, ram_bytes: float) -> dict:
    """{"mode": "fp16" | "tq" | None, "bits", "recheck", "ram_used"}; mode None when even 1 bit does not keep all."""
    if fp16_bytes(n, d) <= ram_bytes:
        return {"mode": "fp16", "bits": 0, "recheck": 0, "ram_used": fp16_bytes(n, d)}
    for b in BITS:
        if tq_bytes(n, d, b) <= ram_bytes:
            return {"mode": "tq", "bits": b, "recheck": RECHECK_DEPTH[b], "ram_used": tq_bytes(n, d, b)}
    return {"mode": None, "bits": 1, "recheck": RECHECK_DEPTH[1], "ram_used": tq_bytes(n, d, 1)}
