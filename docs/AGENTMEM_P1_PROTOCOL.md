# TurboQuant-AgentMem · Phase 1 protocol (A2) — pre-registered 2026-12-11

Written after the data audit (A1, A1b: RESULTS.md) and **before any embedding or compression result exists**.
Any later change is reported as a deviation, with its reason, next to the result it affects.

## 1 · Question and hypotheses
**Question.** An agent's long-term memory has a fixed size in RAM. Is the agent better served by remembering *more*
past experience in compressed form, or *less* experience at full precision?

* **H1 (capacity).** At a tight budget (⅛ of what full-precision storage of all memories needs), TurboQuant at
  3 bits — which keeps every memory — finds a useful past fix more often than 8-bit scalar quantization (keeps about
  half the memories) and fp16 (a quarter).
* **H2 (parity).** With no budget limit, TurboQuant at 3 bits finds useful fixes almost as often as full precision;
  re-checking its best candidates with the full-precision copy closes the gap.
* **H3 (no training needed).** TurboQuant, which needs no training on the data, is within 0.02 Hit@5 of the best
  trained quantizer (product quantization, RaBitQ, 4-bit scalar) at equal bits.

## 2 · Data (facts from A1 / A1b)
* SWE-smith-trajectories @ 08e109b4, **split `xml` only**: `train` is a copy of `xml` (every conversation identical);
  62 % of `tool` conversations are identical to `xml` ones; `ticks` has the same tasks and the same edit and label
  statistics as `xml` to 13 digits — apparently the same attempts rendered in another format. Using one split keeps
  near-copies out of the memory.
* Conversations counted once (SHA-1 of the message list): 23,821 of 26,076 rows; attempts whose task is not in the
  task dataset (6 %) are left out, because their relevance cannot be judged.
* Tasks and bug-patch files: SWE-smith @ ea6d7173.

## 3 · Memory unit
One **step** of one attempt = one memory. Its text:
`{thought}\n{action}\nOBSERVATION: {first 1,000 characters of the observation}` (for `xml`, the thought is part of
the action text). A1b: median ≈ 1,160 characters, p99 ≈ 6,700. All steps are kept, including short ones such as
`submit` — choosing what to remember is Phase 3. Metadata per memory: repository, task, attempt, step index, solved
flag, files the step views or edits (M5).

## 4 · Questions (queries) and the split
* Tasks are grouped (union–find) when they share an identical bug report (normalised text of the attempt) or an
  identical bug patch; every attempt of every task of a group falls on the same side.
* **1,500 query tasks** are drawn from the groups with seed 20261211 (whole groups); the memory holds every attempt
  of every other task (≈ 600,000 steps).
* Query text: the bug report (`<pr_description>`) of the query task's attempt with the smallest `traj_id` — the text
  an agent would see (30 % of the task dataset's own reports are empty; 33 % of tasks with several attempts carry
  differing reports).
* Qwen3 query instruction, exactly: `Instruct: Given a bug report for a software repository, retrieve past agent
  steps that help fix it\nQuery:{bug report}`. Memories get no prefix. gte-modernbert: no prefix on either side.

## 5 · Labels (what "a useful past fix" means)
For query task *q* with bug-patch files F(q), a memory step *m* from attempt *a* of task *t* is **relevant** when
all hold: *a* is solved; repo(t) = repo(q); F(t) ∩ F(q) ≠ ∅; and step *m* views, edits or names a file of
F(t) ∩ F(q). A1b justifies it: 96.8 % of solved attempts edit a file of their bug patch, and a median 25 % of a
solved attempt's steps touch those files.
Secondary labels, reported: **L2** any step of such an attempt; **L3** also unsolved attempts (they find the right
file 90.6 % of the time but fail to fix it).
Queries with no relevant memory in the full store are counted (coverage) and left out of the averages; the same
query set is used for every format and budget.

## 6 · Embedding models (two, so a conclusion must hold twice)
| | E1 (primary) | E2 (robustness) |
|---|---|---|
| model | `Qwen/Qwen3-Embedding-0.6B` @ 97b0c614 | `Alibaba-NLP/gte-modernbert-base` @ e7f32e3c |
| size, dimension | 0.6B, 1024 | 149M, 768 |
| pooling, normalisation | last token (left padding), L2 | CLS, L2 |
| licence | Apache-2.0 | Apache-2.0 |

Input cut at 2,048 tokens (the share cut is reported). Precision: bf16 on GPUs with native bf16; on a T4, fp16 after
an fp16-vs-fp32 check on 2,000 texts (mean cosine ≥ 0.9999, minimum ≥ 0.999, all finite). Embeddings are stored
as fp16 after L2 normalisation (relative rounding ≤ 2⁻¹¹ per value; values below 6·10⁻⁵ keep less) in resumable
shards; "fp32" below means 4 bytes per value in the
budget and fp32 arithmetic in search.

## 7 · Formats compared
fp32 · fp16 · int8 scalar (per-dimension range, trained) · 4-bit scalar (trained) · binary (sign, 1 bit) ·
**TurboQuant_mse at 1, 2, 3, 4 bits** (no training; stores a 32-bit norm per vector) · product quantization at
1, 2, 3, 4 bits per dimension (trained) · RaBitQ (trained centroid) · TurboQuant 2 and 3 bits **+ re-checking** the
top 20 candidates with the full-precision copy kept on disk (RAM holds the codes only) · TurboQuant 2 and 3 bits
with mean removal (the A28 idea applied to memory vectors; extension, reported). Trained quantizers learn from a
seeded sample of 100,000 memories. TurboQuant_prod is not included (Stage 7: worse for search).

## 8 · Budgets and what is kept
Budget B = fraction of the bytes fp32 needs for all memories: **1/32, 1/16, ⅛, ¼, ½, 1**. Every memory also costs
8 bytes of id in every format. A format keeps the longest prefix of a seeded random order of **attempts** (whole
past experiences, not scattered steps) that fits; the orders are nested, so a larger budget keeps a superset.
Five orders (seeds); TurboQuant and trained quantizers also use three random seeds each.

## 9 · Search and metrics
Primary search: **within the query's repository** (as an agent working in that repository would search);
secondary: over the whole memory. Exhaustive scan for every format, so differences come from the codes alone.
* **Hit@5** (primary): share of queries with at least one relevant step in the top 5.
* nDCG@10, Hit@1, Hit@10, MRR; coverage (share of queries whose relevant memories are still stored).
* Faithfulness: Recall@5 = overlap of the top 5 with exact fp32 search (whole memory).
* Systems, measured: index bytes (array sizes), search latency per query on CPU (Colab, 2 cores) and GPU at batch
  1 and 64 (median, p95), build time per memory.
Statistics: paired bootstrap over queries (2,000 resamples) of the per-query score averaged over seeds; 95 %
intervals.

## 10 · Criteria (fixed now)
| | criterion | role |
|---|---|---|
| **P1-G** | E1, within-repository, budget ⅛: Hit@5(TurboQuant 3 b) − Hit@5(int8) > 0 **and** − Hit@5(fp16) > 0, both with the 95 % interval above 0 | **Phase 1 go / no-go** |
| P1-R | the P1-G comparison with int8 holds on E2 too (interval above 0) | robustness |
| P1-U | budget 1: Hit@5(TQ 3 b) ≥ 0.97 × Hit@5(fp32); Hit@5(TQ 3 b + re-check) ≥ 0.99 × Hit@5(fp32) | parity (H2) |
| G2 | (fixed 2026-12-08) Recall@5 vs exact ≥ 0.95 at 3 bits (whole memory, E1); index ≥ 8× smaller than fp32 (measured); median search ≤ 10 ms per query on a T4 (whole memory, batch 1) | faithfulness, efficiency |
| G3 | (fixed 2026-12-08) memory savings measured from array sizes, not computed from bits | honesty |
| H3 | TurboQuant within 0.02 Hit@5 of the best trained quantizer at equal bits (E1, budget 1) | finding, not a gate |

Go: P1-G met → Phase 2 builds the store with TurboQuant as the default format. No-go: P1-G not met → the store
defaults to the best format found, and Phase 1 reports that precision mattered more than capacity at that budget.

## 11 · Correctness checks before any result is read (A3, A4)
Every memory and query embedded exactly once (counts against A1b); re-embedding 200 texts gives the same vectors
(cosine ≥ 0.9999); norms = 1 ± 1e-3; the fp16 check on a T4; label counts recomputed independently; exact search
equals a plain NumPy scan on a sample; int8 reaches Recall@5 ≥ 0.98 against exact (sanity of the baselines);
TurboQuant codes are identical when memories arrive one by one or all at once; every format stays within its
budget (bytes); the nested orders are nested; the geometry ρ of the memory vectors is measured (SPEC D5).

## 12 · Clarifications and one deviation — fixed 2026-12-11 while building A3, before any embedding exists
| | what | why |
|---|---|---|
| C1 | Memory text = thought, action and observation joined by line breaks, empty parts left out; Windows line ends made `\n`; the observation keeps its own `OBSERVATION:` prefix (the xml format already has one) instead of getting a second | §3 wrote the template with an extra prefix; no meaning changes |
| C2 | A step *names* a bug-patch file when the file's repository path appears in its thought or action (a shell command, a test run, a plan) | the rule A1b used to count "steps on bug files" (median 25 %) |
| C3 | One question per drawn group: its eligible task with the smallest id; every task of the group is held out of the memory. Eligible: the first attempt's bug report has ≥ 20 characters and the task's patch names a file | keeps the 1,500 questions independent; no leakage between near-identical tasks |
| D1 | **Deviation from §6.** Precision: float16 is tried first on every GPU (mean cosine ≥ 0.9999, minimum ≥ 0.999 against float32 on 2,000 texts); bfloat16 only if float16 fails, on GPUs with native bf16 (mean ≥ 0.999, minimum ≥ 0.99); float32 otherwise | float16 keeps more digits than bfloat16 (10 vs 7 mantissa bits) whenever it does not overflow — which the check tests — and it runs on every CUDA GPU, so a run interrupted on an L4 can continue on a T4 with identical arithmetic |
| C4 | Further checks, fixed now: our batched pipeline equals the model card's code, one text at a time in float32 (minimum cosine ≥ 0.9999); corpus counts equal A1b's (23,821 conversations, 721,566 steps) and the data files are byte-identical to the audited ones; labels recomputed row by row agree on 200 questions; at least 60 % of questions have an L1-relevant memory (sanity, not a result); re-embedding 250 texts in a later process: minimum cosine ≥ 0.9999 (float32 / float16) or ≥ 0.999 (bfloat16); rows recomputed in float32 after an overflow ≤ 0.1 % | §11 named these checks without numbers |
| C5 | Information only, never a gate: agreement with sentence-transformers; the average cosine of a question with its relevant memories vs with random memories of its repository | early warning that embeddings or labels are broken; not a compression result |

## 13 · A prediction recorded after A3, before any compression result (2026-12-17)
A3 measured the offset share of the unit-norm embeddings: ρ = ‖mean‖² = 0.309 (E1, Qwen3) and 0.529 (E2, gte). A common
offset adds the same amount q·μ to every score of a question, so it never changes the ranking; but a quantizer spends
error on it. By SPEC D5 the error relative to the part that distinguishes memories is D / (1 − ρ): 1.45× (E1), 2.12× (E2).
**Prediction:** TurboQuant with mean removal (§7; the mean is stored once, exactly) is at least as faithful (Recall@5 vs
exact) and as useful (Hit@5) as plain TurboQuant at equal bits, and its advantage is larger on E2 than on E1. This is a
finding to report either way, not a gate; P1-G and the other criteria of §10 are unchanged.

## 14 · A4 addendum — the open details, fixed 2026-12-17 before any compression result exists
Written after A3 (inputs only) and before A4 computes a single compressed score. The criteria of §10 are unchanged.

**Formats, exactly** (d = 1,024 for E1, 768 for E2; every memory also costs an 8-byte id in every format):
| format | per memory (RAM) | trained on the sample? | runs |
|---|---|---|---|
| fp32 / fp16 | 4d / 2d bytes. The stored vectors are float16, so both rank identically; they differ only in capacity | no | 1 |
| int8 / 4-bit scalar | d / d⁄2 bytes. Per dimension t = (x − min) / (max − min) over the sample's range, clipped to [0, 1]; code = ⌊(2ᵇ − 1)·t⌋; value = min + (code + ½) / (2ᵇ − 1) · (max − min) — FAISS `ScalarQuantizer` QT_8bit / QT_4bit exactly (reconstructions identical, checked 2026-12-17) | yes | 3 |
| binary | d⁄8 bytes: 1 if the coordinate is > 0, else 0; scored as ⟨q, 2c − 1⟩ (float query) | no | 1 |
| TurboQuant b = 1–4 | b·d⁄8 bytes + 4 (float32 norm): TurboQuant_mse of Stage 2 / 7, rotation seed = run | no | 3 |
| TurboQuant + re-check, b = 2, 3 | as TurboQuant in RAM; the top 20 kept memories are re-ranked by their exact score from the float16 copy on disk (n·2d bytes on disk, reported, not in the RAM budget) | no | 3 |
| TurboQuant + mean removal, b = 2, 3 | as TurboQuant, quantizing x − μ; μ = mean of the run's sample, float32, stored once; score ⟨q, μ⟩ + ⟨q, (x − μ)~⟩ | the mean only | 3 |
| product quantization b = 1, 2, 4 | b·d⁄8 bytes: sub-vectors of 8⁄b dimensions, 256 centroids each (Stage 7 layout) | yes | 3 |
| product quantization b = 3 | b·d⁄8 bytes: sub-vectors of 2 dimensions, 64 centroids each (6-bit codes, bit-packed) — 8⁄3 dimensions per byte is impossible | yes | 3 |
| RaBitQ b = 1–4 | FAISS `code_size` (includes its per-vector correction factors): FAISS multi-bit RaBitQ behind a random rotation seeded by the run, float queries (qb = 0), centroid from the sample | yes (centroid) | 3 |

* **Sample:** 100,000 memories drawn uniformly with the run's seed (memories only, never questions). PQ: Stage 7's GPU
  k-means (FAISS algorithm, 25 iterations).
* **Fixed overheads count against the budget:** everything held in RAM to search — rotation matrices (d² × 4 bytes),
  codebooks, per-dimension ranges, the mean, RaBitQ's centroid.
* **Budget:** B × n × (4d + 8) bytes, B ∈ {1⁄32, 1⁄16, ⅛, ¼, ½, 1}. A format keeps the longest prefix of an order of
  attempts with fixed overhead + Σ per-memory bytes ≤ budget. **Orders:** 5 random permutations of the memory's attempts
  (seeds 0–4), the same for every format.
* **Scores** are computed in float32 as ⟨q, x̂⟩, where x̂ is the format's reconstruction. For TurboQuant (Stage 7's
  estimator), scalar quantization and PQ (ADC), this equals the method's own estimator; A4 checks it on real data before
  the run. RaBitQ is scored by FAISS's own search, because its decoded vectors do not reproduce its estimator (checked
  2026-12-17). In the whole-memory scope, RaBitQ ranks the top 4,096 per question, extended if fewer than 10 kept
  memories are among them.
* **Ties:** equal scores are ordered by the lower memory row id, in every format (66,675 memories share their text
  with another, so their vectors tie).

**Metrics.** L1 is primary; L2 and L3 are reported with Hit@5.
* Hit@k = at least one relevant memory in the top k.
* MRR@10 = 1 / rank of the first relevant memory in the top 10, else 0.
* nDCG@10 uses binary gains; the ideal ranking places min(10, relevant memories in the full store) first.
* Averages are over the questions with at least one relevant memory in the full store (L1: 1,295). A question whose
  relevant memories were not kept scores 0. Coverage is the share of these questions with at least one relevant
  memory kept.
* **Recall@5 vs exact:** whole memory, budget 1, all 1,500 questions. Exact = float64 inner products of the stored
  vectors. A retrieved memory counts if its exact score is ≥ the 5th-highest exact score (ties count).
* **Per-question score:** the mean over the 5 orders × the format's runs.
* **Statistics:** paired bootstrap over questions, 2,000 resamples, percentile 95 % intervals, fixed seed.
* **P1-U and H3** compare point estimates (intervals printed beside them).
* **H3** for each b has at least one trained competitor: PQ b, RaBitQ b, plus 4-bit scalar at b = 4.

**Latency (G2 and §9).**
* **T4 GPU**, E1, whole memory:
  * exact search (float16 matmul);
  * Stage 7's `TurboQuantIndex` at 3 bits, as it is;
  * the same plus re-check from a local-disk float16 copy;
  * batch 1 (100 questions: median, p95) and batch 64.
* **CPU** (the runtime's cores):
  * exact search (NumPy);
  * FAISS SQ8;
  * FAISS PQ 3-bit (6-bit codes over 2 dimensions);
  * FAISS RaBitQ 3-bit;
  * `TurboQuantIndex` 3-bit (5 questions).
* **G2's speed criterion** is judged on `TurboQuantIndex` 3-bit, T4, batch 1. Build time per memory comes from the run
  timings.

**Checks before the run** (a failure stops A4 before any result is read):
1. A3's report passes, and the corpus and embedding fingerprints match.
2. Every shard's content hash is verified.
3. Exact search equals a plain NumPy float64 scan (top 10, tie rule) for 20 questions.
4. TurboQuant codes are identical when 1,000 memories are added one by one or all at once.
5. Each format's ⟨q, x̂⟩ equals its own scorer (maximum difference ≤ 1e-4 relative):
   * `TurboQuantIndex.scores`;
   * FAISS `ScalarQuantizer` reconstruction;
   * PQ ADC;
   * FAISS RaBitQ per-repository search = its global search.
6. Measured bytes equal the formulas above.
7. Every format at every budget and order stays within its budget, and the kept sets are nested.
8. The metrics agree with a plain re-implementation on 100 questions.

**Not a result:** 8-bit scalar reaches Recall@5 ≥ 0.98 against exact (§11's baseline sanity, E1 and E2), checked first
when the run starts.

**Two extras, labelled extensions — reported beside the results, never criteria:**
* **X1 — fragile questions:** questions with 1–5 L1-relevant memories in the full store. Reported: Hit@5 per format
  and budget, and the ⅛-budget differences TurboQuant 3 b − int8 and − fp16, with intervals. Does compression or
  capacity lose the rare experiences?
* **X2 — shorter vectors, more bits (E1 only):**
  * Qwen3-Embedding's documented Matryoshka truncation — the first 512 coordinates of each stored vector, memories and
    questions, renormalised;
  * formats: exact-512 (1 run) and TurboQuant 2, 3, 4 bits (3 runs);
  * equal-byte comparisons: 512 × 4 b vs 1,024 × 2 b (268 bytes per memory with id), and 512 × 2 b vs 1,024 × 1 b
    (140 bytes).

**Run order** (so an interruption leaves the decisive part done first): E1 {exact, int8, TurboQuant 3 b} → the other
E1 formats → E2 (same order) → X2. RaBitQ comes last within each model (CPU-bound).

## 15 · Deviation D2 — fixed 2026-12-18, after a check failed and before any compressed score exists
**What happened.** A4's first run on a T4 stopped at the checks before the run. 9 of 10 passed. One failed: "TurboQuant
codes identical one by one vs all at once", tested bit for bit on both the codes and the stored float32 norms. No unit
had been computed.

**Why it failed.** A GPU computes a product of 1 vector and a product of 1,000 vectors with different kernels, so the
float32 results round differently in the last place. Stage 7's own test of the same property already allowed for
this: codes compared bit for bit, stored norms up to float32 rounding (`test_zero_calibration_codes_do_not_depend_on_other_vectors`).
A4's version was stricter than the property it checks, and it passed on the CPU only because CPU kernels happened to
round alike.

**The check now** (`stage_a4.zero_calibration_check`). The purpose is unchanged: a memory's code must not depend on
the other memories.
1. **In float64 arithmetic:** codes are bit-identical one by one vs all at once, and stored norms agree within 1e-6.
2. **In float32 arithmetic** (what the run uses), all three must hold:
   * every differing code lies within 1e-6 of a cell boundary (distance measured in float64);
   * at most 0.01 % of coordinates differ;
   * norms agree within 4·log₂(d)·2⁻²⁴ (2.4e-6 at d = 1,024), the reordering bound of a float32 sum.

**Verified offline.** The real quantizer passes. Simulated GPU rounding passes. A quantizer that subtracts the batch
mean — one that really uses the other memories — fails, with 13,157 differing codes in float64. Rounding 10⁵ times
larger than float32's fails. All four are recorded as tests.

**Also changed.** The supervisor no longer restarts a run after a failed check, because a restart gives the same answer.

## 16 · A5 addendum — the deployment rule and its checks, fixed 2026-12-19 before any A5 number exists
Written after A4's results (RESULTS.md, `results/a4/report.json`) and before A5 computes anything. **Everything in this
section is exploratory:** the rule was designed after seeing A4, so A5 can show that it is consistent with A4's data and
not fitted to noise, but only new data (Phase 2) can test it. The pre-registered decision of §10 stands whatever A5 shows:
P1-G was met, so Phase 2 builds the store with TurboQuant as the default format.

**The rule** (`experiments/agentmem_rule.choose_format`). Given n memories of dimension d, a RAM budget R in bytes
(everything counted as in §14: fixed overheads plus per-memory bytes including the 8-byte id) and a float16 copy on disk:
1. If n·(2d + 8) ≤ R: **fp16, exact search** — no compression.
2. Otherwise **TurboQuant at b\*** = the largest b ∈ {4, 3, 2, 1} with d²·4 + 2ᵇ·4 + n·(b·d⁄8 + 12) ≤ R, re-checking the
   top k(b\*) candidates against the float16 copy on disk (k from the sweep below).
3. If no b fits: TurboQuant 1 bit on the memories that fit (in A4: a prefix of the attempt order; in deployment, Phase 3
   decides which), re-checked as in 2.
4. Option, off by default, **Matryoshka models only:** when b\* = 2, use d⁄2 dimensions at 4 bits instead (A4's X2:
   +0.016 Hit@5, interval above 0, measured on Qwen3 only).
Binary codes are not part of the rule: they beat TurboQuant 1 bit on E1 at 1/32 but lose on E2 (A4).

**A · Re-analysis of A4's saved per-question results** (no re-run; the A4 units of `results/a4/`). Within the repository,
L1, the 1,295 questions with a relevant memory; paired bootstrap as in §14 (2,000 resamples, seed 7).
* **The rule at A4's six budgets, both models.** The rule's per-question Hit@5 at a budget is: A4's fp16 there (case 1);
  the sweep's TurboQuant b\* at depth k(b\*) at budget 1 (case 2: a TurboQuant format that keeps every memory gives the
  same answers at every budget where it does, checked below); A4's TurboQuant 1 bit there, without re-check (case 3: not
  measured with re-check, reported as such). Reported: rule − fp16, rule − int8 and rule − the best A4 format at that
  budget in hindsight (highest mean Hit@5; 512-dimension formats excluded), each with its interval; the same three on the
  fragile questions of X1 (1–5 relevant memories).
* **Split-half check of the hindsight winner.** 1,000 random halvings of the questions (seed 20261219): pick the format
  with the highest mean Hit@5 on one half (among A4's formats and the rule), measure its Hit@5 minus the rule's on the
  other half. Reported per budget and model: the mean of that held-out difference and its 2.5–97.5 % range over
  halvings. **Reading:** the rule is as good as choosing in hindsight at a budget when the mean held-out difference is
  ≤ 0.01 Hit@5.
* **Exact against compressed at budget 1** (the E2 pattern seen in A4: TurboQuant 1 b 0.431 and 4 b 0.432 vs fp32 0.421).
  Per model: TurboQuant 1, 2, 3, 4 b, binary and int8, each minus fp32; TurboQuant 2 and 3 b + re-check minus plain.
  **Reading:** on a model, compressed search finds useful fixes more often than exact search only if all four TurboQuant
  widths minus fp32 are > 0 and at least two of their intervals lie above 0; otherwise no difference is shown.

**B · Re-check depth × bit width** (new measurement, GPU). Both models, budget 1 (every memory kept), whole memory and
within the repository. TurboQuant b = 1, 2, 3, 4 × runs 0–2 (A4's rotation seeds), plus TurboQuant 4 b at d⁄2 dimensions
(E1 only, Matryoshka option; re-check against the full-dimension float16 copy), plus exact search. For each unit, the
top k candidates of its ranking are re-ranked by exact float64 score (ties: lower row) for **k ∈ {10, 20, 40, 80, 160}**,
and also left as they are (k = 0, plain TurboQuant). Per question: L1 metrics as in §14 (whole memory and repository),
Recall@5 vs exact (whole memory), and the number of distinct attempts among the top 5 (both scopes).
* **k(b)**, used by the rule: the smallest k in the grid whose mean Recall@5 (over runs; whole memory) is **≥ 0.99 on
  both models**; 160 if none (flagged). For the Matryoshka option: the same on E1. The depth is chosen on faithfulness,
  never on Hit@5.
* **The Matryoshka option is kept only if it earns its place:** A4's six budgets never make b\* = 2 (that needs 268–395
  bytes per memory on E1), so the option is judged at equal bytes in the sweep: E1, Hit@5 within the repository,
  512 × 4 b at its k minus 1,024 × 2 b at k(2). Kept if the interval lies above 0; otherwise dropped from the rule.
  (Added 2026-12-19, still before any A5 number.)

**C · Why exact search can lose — a diagnostic** (my hypothesis: exact search often fills the top 5 with near-duplicate
steps of one attempt; quantization noise breaks these ties apart and reaches more attempts). Per model, budget 1, within
the repository: mean distinct attempts in the top 5, TurboQuant b (k = 0) − exact, with interval; and the per-question
difference ΔHit@5 = TurboQuant b − exact, compared between questions where TurboQuant's top 5 holds more distinct
attempts than exact's and the rest (difference of means, bootstrap interval). **Reading:** supported on a model when,
for at least 3 of the 4 widths, both intervals lie above 0.

**Checks** (a failure stops A5 or marks its report failed):
1. A4's report is present, passed all its checks, is not synthetic and has code version `bc0476cb59f5eac9`.
2. A3's inputs are read-only and every shard hash is verified (as in A4).
3. The re-analysis reproduces A4's report: tables rebuilt from the saved units equal `report.json` (≤ 1e-6, every format,
   budget, scope and metric).
4. Re-checking from precomputed exact scores equals A4's `recheck` (identical; 50 questions × every depth).
5. **The sweep reproduces A4** (checked after E1's first exact and TurboQuant 3 b units, before anything else; then for
   every unit): exact search, plain TurboQuant (k = 0) and k = 20 at 2 and 3 bits give per-question metrics and Recall@5
   identical to A4's budget-1 values for ≥ 99.5 % of (question, run) pairs, with means within 0.001.
6. Recall@5 never decreases as k grows (per question, every unit).
7. In A4's units, a TurboQuant format that keeps every memory at a budget gives identical per-question results there
   and at budget 1.
