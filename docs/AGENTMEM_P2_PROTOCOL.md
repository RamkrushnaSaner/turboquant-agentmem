# AgentMem Phase 2 — protocol

Phase 2 builds the memory store that Phase 1's rule describes (`docs/AGENTMEM_P1_CONCLUSIONS.md`). Each sub-stage's
rules are written here before its first measurement and committed, so the git history shows they came first.

## 1 · B1 — a fast search over TurboQuant codes (fixed 2026-12-21, before any B1 timing)
**Why.** Phase 1 met its go criterion but not G2's speed: `TurboQuantIndex` unpacks every memory to float32 for every
question (212.8 ms per search on a T4, vs 8.0 ms for exact fp16). B1 builds a search that reads the packed codes directly
and asks whether it meets G2.

**Data.** A3's embeddings, read-only with every shard hash verified: E1 Qwen3-Embedding-0.6B (d = 1,024) and E2
gte-modernbert (d = 768), 617,892 memories, 1,500 questions. TurboQuant_mse at b = 1, 2, 3, 4 bits with run 0's rotation
and codebook — exactly A4's `tq_index(d, b, 0)` — so every answer can be compared with A5's run-0 answers. Whole-memory
search (every memory scored), as in G2's timing.

**The search** (`turboquant/fastsearch.py`).
* **Layout:** the b-bit index of each coordinate is split into b bit-planes; each plane packs 32 coordinates per 32-bit
  word, stored word-major (plane, word, memory) so neighbouring memories are neighbours in memory. Exactly b·d⁄8 bytes per
  memory, plus the float32 norm (and the 8-byte id counted in §14's formula).
* **Scores:** sᵢ = ‖xᵢ‖ · Σⱼ (Πq)ⱼ · c[idxᵢⱼ] — TurboQuant's own estimate, as in `TurboQuantMSE.inner_products` — in
  float32 by a fused Triton kernel that decodes the planes and accumulates in registers. Then `torch.topk`.
* **Re-check** (the rule, A5): the top k(b) candidates (k = 80, 40, 20, 10 for 1–4 bits) are re-scored in float64
  against a float16 copy on local disk (`np.memmap`), ties to the lower row; the top 5 (and 10, for the metrics) are
  returned.
* A plain PyTorch path computes the same scores (for CPU and tests).

**Checks** (a failure stops B1 or marks its report failed):
1. A4's code is version `bc0476cb59f5eac9` (it builds the quantizers); A5's report passes, is real and is version
   `8d199faf0bb79515`; A5's run-0 units are present.
2. A3's inputs are read-only and every shard hash is verified.
3. Bit-planes decode back to the library's indices exactly (every memory, every width, both models).
4. **Scores:** on 200 seeded questions × all 617,892 memories, |kernel − float64 reference| ≤ 2 × 10⁻⁵ (the reference
   uses the same codes, norms and rotated question in float64).
5. **Same answers as A5:** for every width, both models and all 1,500 questions, the whole-memory metrics and Recall@5
   of the plain ranking (k = 0) and of the re-check at k(b) are identical to A5's run-0 values for ≥ 99.5 % of questions,
   with means within 0.001. (A5 ranked reconstructed vectors with a full sort; float rounding may reorder near-ties.)
6. Measured bytes per memory = b·d⁄8 + 4 (codes and norm), as in A4's formula.
7. The questions used to choose block sizes and those timed are disjoint.

**Latency.** Per question, batch 1, CUDA-synchronised wall time from the float32 question on the GPU to the final
top-5 row ids on the CPU: rotation, scoring, top-k, transfer, re-check, sort. Block sizes are chosen per width and model
on 100 seeded questions (fastest median of a fixed grid); the other 1,400 are timed after 20 warm-up questions; median
and 95th percentile reported.
* **Warm (decides):** the float16 copy is read once before timing, so the operating system holds it in memory.
* **Cold (reported, not deciding):** before each of 200 questions the copy's cached pages are dropped
  (`posix_fadvise(DONTNEED)`), so the re-check reads from disk. Colab's disk is not a deployment disk.
* **Batch 64 (reported):** time per batch of 64 questions, divided by 64.
* **Plain (reported):** without re-check (top 5 of the TurboQuant scores), for G2 as written.

**Criteria.**
* **B1-S — the rule is fast enough:** on E1, for every width b = 1, 2, 3, 4 with re-check at k(b), median warm latency
  ≤ 10 ms. (E2 reported.)
* **G2 as written** (fixed 2026-12-08: 3 bits, plain index): Recall@5 ≥ 0.95; index (codes + norms) ≥ 8× smaller than
  fp32; median ≤ 10 ms. Its Recall@5 is A4's (0.858), so it stays not met whatever B1 measures; size and time recorded.
* **G2 as the rule uses it** (3 bits, re-check at 20): Recall@5 ≥ 0.95 (A5: 0.9994); RAM index ≥ 8× smaller than fp32
  (the float16 copy on disk is not RAM, stated as such); median warm latency ≤ 10 ms.
