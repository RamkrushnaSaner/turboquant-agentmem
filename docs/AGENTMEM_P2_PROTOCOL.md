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

## 2 · B2 — the memory store (fixed 2026-12-23, before any B2 measurement)
**Why.** B1 gave a fast whole-memory search. An agent needs a store: memories added as they arrive, searched within the
bug's repository (A4 and A5's main measure), deleted, kept safe across crashes, and usable without a GPU.

**The store** (`agentmem/store.py`).
* **Files:** write-once segments (bit-plane codes, float32 norms, ids, repository codes, optional metadata, the float16
  copy, and a SHA-256 checksum of each file) and one `MANIFEST` listing them. Every change writes new files, fsyncs them,
  then replaces the manifest in one step (temporary file, fsync, rename, fsync of the folder). Files the manifest does
  not list are removed when the store opens.
* **Adding:** each `add` writes one segment. The bit width is the rule's (`agentmem_rule.choose_format`) for the whole
  store under its RAM budget; when the store outgrows that width, every segment is re-encoded from its float16 copy in
  the same step. TurboQuant needs no training, so a memory's code does not depend on the others.
* **Searching:** whole memory or one repository; TurboQuant scores (GPU: B1's kernel; CPU: the C kernel below) → top
  k(b), ties to the lower row → float64 re-check against the float16 copy → top k. Deleted memories are never returned.
* **Deleting:** a new tombstone file; `compact` rewrites the live memories into new segments.
* **CPU search** (`turboquant/cpu_search.c`, compiled at first use with the system C compiler and OpenMP): per-question
  lookup tables, each covering ⌊8 / b⌋ coordinates (one byte of index), summed over the groups and scaled by the norm.

**Data.** A3's embeddings (read-only, every shard hash verified), both models, 617,892 memories in A3's order, with
their repository and attempt; the quantizer of A4's run 0 (seed `a4-tq-0`), so every answer can be compared with A5's
run-0 answers. RAM budget for the answer check: ⅛ of fp32 for all memories (the rule picks 3 bits, re-check 20, on both
models). Re-encoding is checked by lowering the budget to 1/16 (1 bit, re-check 80; Qwen3).

**Checks** (a failure marks the report failed):
1. A4's code is `bc0476cb59f5eac9`; A5's report passes and is `8d199faf0bb79515`; A5's run-0 units for 1 and 3 bits are
   present; A3's inputs verified.
2. **Batches = one shot:** the codes of the store built in 20 batches equal the codes of one quantization of all
   memories for ≥ 99.99 % of coordinates, every differing coordinate lying within 10⁻⁶ of a cell boundary (GPU float32
   rounding depends on the batch size — A4 §15 D2), norms within A4's tolerance.
3. **Same answers as A5 (GPU):** whole memory and within the repository, without and with re-check, the metrics and
   Recall@5 equal A5's run-0 values for ≥ 99.5 % of the 1,500 questions, means within 0.001 — 3 bits on both models,
   and 1 bit after re-encoding (Qwen3).
4. **CPU = GPU:** CPU scores = float64 within 2 × 10⁻⁵ (200 questions); the re-checked top 10 equal the GPU's for
   ≥ 99.5 % of questions, whole memory and within the repository.
5. **Reopening:** a reopened store gives identical answers (200 questions); full verification of every checksum passes;
   one flipped byte in a committed segment is detected.
6. **Deleting:** after deleting a seeded 1 % of the memories, no answer contains one, and the answers equal those of
   the same scores with the deleted memories removed (100 %); after `compact`, the answers are unchanged (100 %).
7. **Killing:** a separate process adds 64 batches of 1,000 real memories to a new store and is killed (`kill -9`) at 20
   random moments. After every kill the store opens, passes full verification, holds exactly the batches committed
   before the kill (a prefix of the sequence) and answers a question.
8. The unit tests inject a failure at every file write, fsync and rename of `add`, `delete`, `compact` and re-encoding;
   every one must leave the reopened store exactly as it was before or after the change.

**Latency** (Qwen3, 3 bits, re-check 20, on the Colab T4 runtime's own GPU and CPU, all its CPU cores; per question,
after a warm-up; median and 95th percentile): GPU whole memory and within the repository (1,380 questions); CPU within
the repository (500); CPU whole memory (50). Reported too: memories added per second, reopening time (quick and full
verification) and re-encoding time.

**Criteria.**
* **B2-A — answers:** checks 2–4 pass.
* **B2-R — reliability:** checks 5–8 pass.
* **B2-S — speed:** CPU within the repository, median ≤ 10 ms (decides); GPU whole memory and GPU within the
  repository, median ≤ 10 ms with the store's overhead. CPU whole memory reported, no target.

## 3 · B2b — the CPU search without the thread clash (fixed 2026-12-23, before any B2b measurement on real data)
**Why.** B2-S was not met: 11.99 ms on Colab's CPU within the bug's repository, target 10 ms. A test on another 2-core
machine with random vectors (`results/b2/cpu_diagnosis.json`) found that B2 multiplies each question by the rotation
with NumPy on every core, and that OpenBLAS's helper thread then keeps a core busy while the C kernel needs it. B2's
verdict stays as recorded; B2b is a new stage with the same target.

**Changes.**
* **The fix:** the rotation and the lookup table are computed inside the C kernel's own code, without NumPy's matrix
  product (float64 sums rounded to float32). The scoring arithmetic is unchanged.
* **A second layout, tested separately:** *memory-wise* codes keep one memory's b·d⁄32 words side by side in RAM, where
  B2's *plane-wise* codes keep one word of all memories side by side. Same bytes, same arithmetic in the same order; the
  files on disk do not change.

**Data.** As B2: A3's embeddings, both models, the store built in 20 batches under ⅛ of fp32 (3 bits, re-check 20).

**Three arms**, on the Colab T4 runtime's CPU, all its cores, one question at a time:
`b2` (B2's own path: NumPy rotation and table, plane-wise) · `fix` (plane-wise) · `fix-mem` (memory-wise).
Each arm answers B2's 500 timed questions within the repository and B2's 50 over the whole memory, after B2's warm-up,
in three rounds that start with a different arm each; an arm's figure is the median (and 95th percentile) of its three
rounds together, each round's median reported too. The process starts without thread variables (`OPENBLAS_NUM_THREADS`,
`OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OMP_WAIT_POLICY`): one of them hid the clash before B2.

**Checks** (a failure marks the report failed):
1. A4's code is `bc0476cb59f5eac9`; B2's report passes, is real and is `7e66b60cc9cefde2`; B2's saved GPU answers are
   present for both models; A3's inputs verified.
2. **Same store:** its contents equal B2's (both models, by the checksums of every file).
3. **Scores:** `fix` = float64 within 2 × 10⁻⁵ (200 questions, whole memory); `fix-mem` = `fix` bit for bit (those
   questions over the whole memory, and every question within its repository). Both models.
4. **Answers:** the re-checked top 10 of `fix` and of `fix-mem` equal B2's saved GPU answers for ≥ 99.5 % of questions:
   within the repository (every question) and over the whole memory (200). Both models.
5. **Other widths** (Qwen3 at 4, 2 and 1 bits, the store re-encoded to each): the CPU's re-checked top 10 within the
   repository equal the GPU's for ≥ 99.5 % of questions, in both layouts.
6. **Changes in the memory-wise layout** (Qwen3): after deleting B2's seeded 1 % and after compacting, a memory-wise
   store and a plane-wise reader of the same files give identical answers (200 questions, whole memory and repository),
   and no deleted memory is returned. All of B2's store tests (crashes included) run in both layouts.

**Is the thread clash the cause on Colab?** Each arm also searches random sets of only 50 memories (200 questions), which
is almost pure fixed cost. **Confirmed** if the median of `fix` is at most half that of `b2`; otherwise not confirmed.

**Which layout is kept.** Memory-wise becomes the CPU default if, against `fix`, its 95th percentile within the repository
is at least 20 % lower, and neither its median within the repository nor its whole-memory median is more than 5 %
higher. Otherwise plane-wise stays the default.

**Criteria.**
* **B2b-A — answers:** checks 2–6 pass.
* **B2b-S — speed:** CPU within the repository, median ≤ 10 ms, in the layout that the rule above keeps.

Reported without a target: the 95th percentile, whole-memory times, the other widths and gte (`fix` and `fix-mem`).
