"""Entropy analysis of the indices (the paper's remark in §3.1; analysis only).

The paper notes that the indices could be entropy-coded with probabilities p_ℓ = ∫_cell f_X,
that the entropy at b = 4 is about 3.8 bits, and that an optimal prefix code would cut the
average bit-width by about 5 %; it does NOT use entropy coding. Neither does this project's data
path — this module only quantifies the remark (Huffman code = optimal prefix code).
"""
from __future__ import annotations

import heapq

import numpy as np

from .codebook import solve_codebook

__all__ = ["index_probabilities", "index_entropy", "huffman_code_lengths", "huffman_average_length"]


def index_probabilities(d: int, b: int) -> np.ndarray:
    return solve_codebook(d, b).probabilities.copy()


def index_entropy(d: int, b: int) -> float:
    return solve_codebook(d, b).entropy_bits()


def huffman_code_lengths(p) -> list[int]:
    """Code lengths of an optimal (Huffman) prefix code for probabilities p."""
    p = [float(v) for v in p]
    if len(p) == 1:
        return [0]
    heap = [(pi, i, [i]) for i, pi in enumerate(p)]
    heapq.heapify(heap)
    lengths = [0] * len(p)
    tie = len(p)
    while len(heap) > 1:
        pa, _, a = heapq.heappop(heap)
        pb, _, bb = heapq.heappop(heap)
        for i in a + bb:
            lengths[i] += 1
        heapq.heappush(heap, (pa + pb, tie, a + bb))
        tie += 1
    return lengths


def huffman_average_length(p) -> float:
    return float(np.dot(np.asarray(p, dtype=float), huffman_code_lengths(p)))
