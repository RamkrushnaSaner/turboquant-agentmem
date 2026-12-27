# Roadmap

Each stage ends with a **gate**: its tests must pass on the Colab T4 before the next stage starts.
Paper references point into `SPEC.md`; open decisions point into `ASSUMPTIONS.md`.

| Stage | Builds | Paper reference | Gate (must pass) | Status |
|---|---|---|---|---|
| 0 | Spec, assumption register, roadmap, architecture | whole paper | Spec reviewed | done |
| 1 | Lemma 1 distribution, optimal scalar codebook, random rotation | Lemma 1; Alg. 1 setup; Thm 1 constants; Panter–Dite; entropy remark | density/moment identities; codebook optimality; paper constants; Gaussian Lloyd–Max limit; Haar property; seed reproducibility | done (T4: all pass) |
| 2 | TurboQuant_mse quantizer (Alg. 1), batched on GPU, norm handling | Alg. 1; Thm 1 | empirical D_mse = d·C(f_X,b) for random **and** worst-case inputs; ≤ Thm 1 bound; argmin equivalence; fp32 vs fp64 | done (T4: all pass) |
| 3 | QJL map | Def. 1; Lemma 4 | unbiasedness over S; variance ≤ π/(2d)·‖y‖² (and exact formula D2) | done (T4: all pass) |
| 4 | TurboQuant_prod (Alg. 2) | Alg. 2; Thm 2 | unbiased; D_prod matches D3 and the paper's values (E5); ≤ Thm 2 bound; b = 1 reduces to QJL | done (T4: all pass) |
| 5 | Bit-packing, exact storage accounting, lower bounds, entropy analysis, T4 throughput | Thm 3; entropy remark | packing round-trip; bytes = formula; fp16-float effect; entropy remark; Thm 3 gap; throughput | done (T4: all pass) |
| 6 | Reproduce §4.1 on DBpedia 1536-d (Figs 1–3) | §4.1, Figs. 1–3 | every measured number equals its exact prediction (D1, D3, D4) within statistical error, over K = 20 quantizers; prod unbiased with flat error variance; mse bias = −D_mse(b)·⟨y,x⟩; all curves inside the Theorem 1–3 bounds | done (T4: all pass, 303 tests) |
| 7 | Reusable search index (`TurboQuantIndex`); reproduce §4.4 nearest-neighbour search (Fig. 5) and quantization time (Table 2) | §4.4, Fig. 5, Table 2 | index = the paper's estimator, zero-calibration, exact storage, persistence; ground truth = FAISS exact search; PQ baseline validated against FAISS; recall reported for every method and dataset with seed spread; timing with SPEC Q1 analysis | done (T4: all pass, 339 tests) — results in `RESULTS.md` |
| 7b | Table 2 corrected: TurboQuant's one-time setup timed apart from the per-database quantization; CPU baselines with every core | Table 2, SPEC Q1 | split consistent, same data as Stage 7, quantize time ∝ d² | done (T4: all pass, 343 tests) |
| 8a | TurboQuant KV cache (`turboquant/kvcache.py`) in Qwen2.5-3B-Instruct; Needle-In-A-Haystack (§4.2, Fig. 4) | §4.2, §4.3 method | prefill exact / cache quantized / streaming quantization; exact copy = normal generation; real K/V error = theory per part; fp16 = fp32 predictions; full grid | done (T4: all pass, 372 tests) — Fig. 4 **not reproduced** on Qwen2.5-3B (`RESULTS.md`) |
| 8a2 | Diagnosis of the Stage 8a gap: offset geometry of cached keys/values (SPEC D5); ablations (keys only / values only; mean removal — an extension, A28); control model without key bias, Qwen3-1.7B (L5); predictions fixed in advance (A29) | §4.2 | extension off = Stage 8a's cache bit for bit; centred error = theory on x − μ; plumbing and theory on both models; control fp16 = fp32; Stage 8a's answers reproduced where the grids overlap; grids complete | done (T4: 16 / 16 checks; P2, P3 supported, P1, P4 not — `RESULTS.md`) |
| 8b | Needle-In-A-Haystack (§4.2) and LongBench-E end-to-end generation (§4.3, Table 1) on a small model without key bias: Llama-3.2-3B-Instruct in bf16 on a Colab L4 (L6; SmolLM3-3B if Meta's licence is not granted); needle test to 48k tokens with 13 configurations; LongBench-E, 30 seeded examples per task (A30), full cache vs the paper's 2.25 / 2.5 / 3.5-bit settings and the mean-removal extension (A31) | §4.2, §4.3 | bf16 on the GPU; prompt format; plumbing (exact copy; mean removal after = during prefill); real K/V error = theory; both grids complete; inputs within max_length; LongBench's official files unchanged; bits as configured; criteria G1 / G1c reported (not gates) | **done** (2026-12-10, T4 settings): 12/12 checks; the paper's method transfers to Llama-3.2-3B (3.5 bits: needle = full, LongBench-E 97.8 %; 2.5 bits: 96.3 %); mean removal helps only at 3.5 bits (98.7 %) and hurts at 2.5 bits; G1 2 of 3, G1c 2 of 3 met — RESULTS.md |
| P1 | AgentMem Phase 1 (not part of the paper) — "remember more, or remember more precisely?": on SWE-smith agent trajectories, compressed vs full-precision memory compared at equal memory budgets, judged by whether a useful past fix is retrieved; sub-stages A1–A5 below | — | criteria G2, G3 and the Phase 1 criteria fixed in A2 | **done** 2026-12-21 (P1-G MET → TurboQuant default; G2 not met: speed is Phase 2's first task) |
| 9 | Final report: paper vs reproduction, limitations, extension API | — | all gates green | pending |

## TurboQuant-AgentMem (beyond the paper; planned 2026-12-11)
Working principles (set by the project owner): runs on any Colab GPU (T4, L4, A100) or none where no GPU is needed ·
every long run saves as it goes and resumes after a disconnect without repeating finished work · every stage is
verified before the next starts · technical correctness, reproducibility (pinned data and models), rigorous
comparisons, honest novelty claims · a memory system that solves a real problem for agents. Compute cost is
secondary to the quality of the result.

| Phase | Question / build | Gate |
|---|---|---|
| 1 | Remember more, or remember more precisely? Equal-budget comparison on SWE-smith (sub-stages A1–A5) | go / no-go: does compressed memory beat fp16 / 8-bit at realistic budgets? |
| 2 | Reliable memory store: metadata, per-repository shelves, deletion, re-checking finalists with the full copy, crash-safe saving, fast CPU search; pluggable backend (own engine, Qdrant) | reliability and latency tests |
| 3 | What to remember: memory unit (step / sub-task summary / trajectory) and write, dedup and forgetting policy | usefulness at equal budget |
| 4 | Integration: LangGraph store adapter, MCP server, pip package, CI | two-line integration test |
| 5 | End to end: does a coding agent fix more bugs, or the same at less cost? (experience-reuse benchmark) | go / no-go for production claims |
| 6 | Production v1.0: monitoring, embedding-model migration, isolation per user, release | — |

Phase 1 sub-stages:

| | Builds | Gate (must pass) | Status |
|---|---|---|---|
| A1 | Data audit of SWE-smith-trajectories (4 splits × 8 files) and SWE-smith (11 files), pinned revisions: parse rate, split overlap, join to tasks, label feasibility, lengths, agent-patch reliability; no GPU | every file audited; rows = file metadata; parse rate ≥ 0.999 per split; unique ids; ids parse; data identical across sessions | run 1: 8 / 9 pass — 4,510 repeated trajectory ids (RESULTS) |
| A1b | Audit extended: conversation hashes (copies, copied splits), files each step edits / views, label check, bug-report consistency, memory-text lengths | as A1, with "repeated ids are exact copies" in place of "ids unique", plus solved attempts edit a bug-patch file ≥ 0.8 | **done** 2026-12-11: 9 / 9 pass (label check 0.968) |
| A2 | Protocol fixed from the audit's facts before any compression result: split, memory unit, query / memory split, relevance label, embedding models, budgets, formats, metrics, criteria | `docs/AGENTMEM_P1_PROTOCOL.md` | **pre-registered** 2026-12-11 |
| A3 | Memory set, questions, labels (CPU) and their embeddings with two models (any GPU, float16 checked against float32, shards of 4,096 texts, resumable across sessions and GPU types) | corpus = A1b counts; split integrity; labels recomputed independently; pipeline = model card code; precision agreement; every text once; unit norms; repeatability; overflow share; ρ reported (protocol §11–§12) | **done** 2026-12-17: 22 / 22 checks; 617,892 memories, 1,500 questions, L1 coverage 86.3 %; float16 on a T4; ρ 0.31 (E1) / 0.53 (E2) |
| A4 | Equal-budget experiment (protocol §14, fixed 2026-12-17 before any compressed score): fp32 / fp16 / 8- and 4-bit scalar / binary / TurboQuant 1–4 bits (± re-check, ± mean removal) / PQ 1–4 / RaBitQ 1–4, 3 runs each, 5 orders × 6 budgets, within-repository and whole-memory search, two embedding models; extras X1 (fragile questions) and X2 (512 vs 1,024 dimensions); measured bytes and latency | checks before the run (exact = NumPy; zero calibration; each scorer = its method's estimator; bytes = formulas; budgets respected and nested; metrics = a plain re-implementation); 8-bit Recall@5 ≥ 0.98; criteria P1-G / P1-R / P1-U / G2 / G3 / H3 and §13 printed MET / NOT MET | **done** 2026-12-19: 15 / 15 checks; P1-G, P1-R, P1-U MET; G2 NOT MET (speed, faithfulness); H3 met; §13 supported (RESULTS) |
| A5 | Deployment rule (protocol §16, fixed 2026-12-19 before any A5 number; exploratory): fp16 when everything fits, else the widest TurboQuant that keeps every memory, re-checked at depth k(b) from the float16 copy on disk. Re-analysis of A4's per-question results (rule vs fp16 / 8-bit / best in hindsight, split-half held-out regret, exact vs compressed), re-check sweep (TurboQuant 1–4 b × depths 0–160 × 3 runs × 2 models, + 4 b at 512 dims), diagnostic (distinct attempts in the top 5) | A4's report passes and its code is version bc0476cb; A4's tables rebuilt from its units = its report; re-check from precomputed scores = A4's; the sweep reproduces A4 (≥ 99.5 % of answers identical); Recall@5 never falls with depth | **done** 2026-12-21: 12 / 12 checks; k(b) = 80 / 40 / 20 / 10 for 1–4 bits; held-out regret ≤ 0.01 in 11 of 12 cells; exact vs compressed: no difference; diagnostic not supported; Matryoshka option dropped (RESULTS, AGENTMEM_P1_CONCLUSIONS) |

Phase 2 sub-stages (rules: `docs/AGENTMEM_P2_PROTOCOL.md`, each fixed before its first measurement):

| | Builds | Gate (must pass) | Status |
|---|---|---|---|
| B1 | Fast search over TurboQuant codes (`turboquant/fastsearch.py`): bit-plane layout (b·d⁄8 bytes per memory), a fused Triton kernel scoring ‖x‖·⟨Πq, c[idx]⟩ straight from the codes, top k(b), re-check against a float16 copy on disk; GPU, whole memory | bit-planes = the library's codes; kernel = float64 (≤ 2×10⁻⁵); the same answers as A5 (≥ 99.5 %); B1-S: median ≤ 10 ms per search at every width with re-check (Qwen3, T4, warm); G2 judged as written and with re-check | **done** 2026-12-23: 38 / 38 checks; answers = A5's; B1-S MET (6.28 / 7.04 / 8.09 / 8.97 ms for 1–4 bits); G2 with re-check MET; G2 as written not met (Recall@5 0.858); as fast as exact fp16 on the GPU, 5.3× less memory (RESULTS) |
| B2 | The memory store (`agentmem/store.py`): write-once segments and a manifest replaced in one step (checksums, one writer, leftovers removed on open); add, search (whole memory or one repository), delete, compact, reopen; the width from Phase 1's rule, re-encoded from the float16 copy as the store grows; a CPU search (`turboquant/cpu_search.c`, lookup tables, compiled at first use) | codes in 20 batches = one quantization; the same answers as A5 (≥ 99.5 %, whole and repository, 3 bits both models, 1 bit after re-encoding); CPU = float64 = GPU; reopening, checksums, deleting, compaction; kill -9 at 20 random moments; a failure at every file operation → before or after; B2-S: CPU within the repository median ≤ 10 ms | **done** 2026-12-23: 22 / 22 checks; B2-A MET (answers = A5's for 100 %), B2-R MET (20 / 20 kills, every injected failure); **B2-S NOT MET**: CPU within the repository 11.99 ms > 10 ms (GPU 7.93 / 7.77 ms met) (RESULTS) |
| B2b | The CPU search without the thread clash (protocol §3, fixed 2026-12-23 before measuring): rotation and lookup table in C instead of NumPy's matrix product; memory-wise codes as a second layout, kept only by a rule fixed in advance | the store = B2's; scores = float64, both layouts bit for bit the same; answers = B2's GPU answers (≥ 99.5 %); 4, 2 and 1 bits; deleting and compacting; B2b-S: CPU within the repository median ≤ 10 ms (B2's target); fixed cost at least halved = thread clash confirmed | **done** 2026-12-24: 16 / 16 checks; B2b-A MET (answers unchanged, 100 %), **B2b-S MET** (5.52 ms; B2's path 11.94 ms); thread clash confirmed (fixed cost 4.01 → 1.11 ms); memory-wise codes kept by the rule, though gte was slower with them (RESULTS) |

Phase 3 sub-stages (rules: `docs/AGENTMEM_P3_PROTOCOL.md`):

| | Builds | Gate (must pass) | Status |
|---|---|---|---|
| C1 | What to forget and how to show different attempts, measured with exact search: ~10,900 new questions in 10 folds (each fold's own attempts leave the store first), 7 ways to diversify the top 5, 5 forgetting policies × 3 scopes against random forgetting at 50 / 25 / 12.5 / 6 % kept; choices made on A3's questions, judged on the new ones | A4's curve reproduced; labels recomputed independently; no policy can see a test question; P3-D: Hit@5 +0.02; P3-F: half of random forgetting's loss recovered at 25 % | **built** 2026-12-27; run on a Colab T4 pending |
| C2 | The winners in the store: `search(distinct=…)`, `forget(keep=…)`, crash-safe, used when even 1 bit does not fit | fixed after C1 | — |

## Goal criteria (fixed on 2026-12-08, before Stages 8a2, 8b and P1 were run)
Goal: show whether compressing an agent's memory with TurboQuant costs almost no quality, so a small model on cheap
hardware can hold much more memory (foundation for TurboQuant-AgentMem). Every comparison is a model against itself:
full memory vs compressed memory. Each criterion is printed as MET / NOT MET in its stage's report and recorded in
`RESULTS.md` either way; none of them is a gate (the gates stay the verification checks).

| | Memory type | Setting | Criterion |
|---|---|---|---|
| G1 | working memory (KV cache) on a small model | Stage 8b: Llama-3.2-3B-Instruct, bf16, Colab L4; full cache, 4 bits, and the paper's 2.5- and 3.5-bit settings with the (K, V) pair chosen by A15 on this model's needle results; LongBench-E sample fixed by a seed before the run | needle recall at 3.5 bits ≥ full − 0.05 · LongBench-E average at 3.5 bits ≥ full − 1.0 point · at 2.5 bits ≥ full − 2.0 points (the paper reports a small loss at 2.5 bits) |
| G2 | long-term memory (vector index) | P1: SWE-smith trajectories, a small open embedding model, `TurboQuantIndex` (TurboQuant_mse, no calibration) at 2 / 3 / 4 bits vs exact fp32 search | Recall@5 (mean fraction of the exact top-5 found in the compressed top-5) ≥ 0.95 at 3 bits · index ≥ 8× smaller than fp32 at 3 bits (measured bytes: codes + norms) · median search time ≤ 10 ms per query on the pilot's database (T4) |
| G1c | working memory with mean removal (extension A28, **not the paper's method**) | Stage 8b, same model, sample and thresholds as G1; configurations "3.5b 64/64 KcVc" and "2.5b 64/64 KcVc" (TurboQuant_mse for keys and values, A31). Added on 2026-12-09, after Stage 8a2 and before Stage 8b was run | needle recall at 3.5 bits ≥ full − 0.05 · LongBench-E average at 3.5 bits ≥ full − 1.0 point · at 2.5 bits ≥ full − 2.0 points |
| G3 | honesty of the efficiency claims | all stages | long-term index: bytes and times are measured · KV cache: Stage 8's cache simulates compression (stores the reconstructed fp16/bf16 values), so its savings are computed from bits per coordinate, not measured — said wherever they are quoted |

How G1 / G1c are computed (fixed on 2026-12-09, before Stage 8b was run): "needle recall" is the mean ROUGE-1 recall
over all 7 lengths × 10 depths (T4 settings, A32: 5 lengths, 4k–32k, × 10 depths); "2.5 bits" is the "2.5b 64/64" setting (truly 2.5 bits per coordinate; A12) — the
"2.25b 32/96" reading is run and reported beside it without a criterion; 4 bits is run on the needle test only; the
LongBench-E average is the mean over the 13 task scores (Table 1's "Average"), point estimates, with a paired-bootstrap
95 % interval printed beside each difference.

**Outcome (Stage 8b, 2026-12-10, T4 settings A32):** G1 (i) MET · (ii) NOT MET (−1.12 points vs −1.0 allowed) ·
(iii) MET (−1.92 vs −2.0) — G1c (i) MET · (ii) MET (−0.67) · (iii) NOT MET (−3.06; repetition loops in long
summaries). Details in RESULTS.md.

Also reported in P1, not as criteria: the offset share ρ of the embeddings (SPEC D5; if ρ ≥ 0.5 the mean-removal
extension A28 is reported beside the plain method, labelled as an extension) and task relevance (whether retrieved
memories come from the same repository or problem), which measures the embedding model rather than TurboQuant.

Budget (historical; set on 2026-12-08 — since 2026-12-11 the owner prioritises result quality over compute cost; A3 used ≈ 9.4 T4 GPU hours) (Colab Pro, ≈ 30 compute units left on 2026-12-08): Stage 8a2 on T4 ≈ 1–2 units (used: ≈ 1) · Stage 8b on L4
≈ 8–20 (estimate when built: ≈ 6–8 h ≈ 10–13 units, mostly LongBench's summaries of up to 512 tokens) · P1 on T4 ≈ 2–4. Each run prints its measured speed early so it can be stopped before overspending; answers are saved
as they are produced.

## Architecture

```
turboquant_project/
├── docs/            SPEC.md · ASSUMPTIONS.md · ROADMAP.md
├── turboquant/      the library (no experiment code in here)
│   ├── seeding.py        explicit, device-independent random streams        [Stage 1]
│   ├── distributions.py  Lemma 1: exact density, CDF, interval moments      [Stage 1]
│   ├── codebook.py       continuous Lloyd–Max, Thm 1/3 constants, entropy    [Stage 1]
│   ├── rotation.py       random orthogonal Π (QR + sign fix)                [Stage 1]
│   ├── quant_mse.py      Algorithm 1                                        [Stage 2]
│   ├── qjl.py            Definition 1 / Lemma 4                             [Stage 3]
│   ├── quant_prod.py     Algorithm 2                                        [Stage 4]
│   ├── packing.py        exact b-bit packing                                [Stage 5]
│   ├── storage.py        packed codes, byte-exact accounting                [Stage 5]
│   ├── entropy.py        entropy / Huffman analysis (paper remark)          [Stage 5]
│   ├── index.py          TurboQuantIndex: add (no training) / search / save  [Stage 7]
│   └── kvcache.py        TurboQuant KV cache for transformers (outlier split) [Stage 8a; mean-removal extension A28: 8a2]
├── experiments/     one script per paper experiment, writes results/*.json  [Stages 6–8]
│   ├── data_dbpedia.py   DBpedia OpenAI3 sample: streamed uniform sample, cache  [Stage 6]
│   ├── section41.py      streaming pair statistics + exact predictions (D4)      [Stage 6]
│   ├── stage6_report.py  §4.1 reproduction: checks + Figs. 1–3 analogues         [Stage 6]
│   ├── data_glove.py     GloVe-200 (ann-benchmarks) sample + cache               [Stage 7]
│   ├── baselines.py      PQ (GPU k-means, FAISS algorithm) · FAISS PQ / RaBitQ   [Stage 7]
│   ├── section44.py      ground truth, Recall@1@k, all methods per dataset        [Stage 7]
│   ├── stage7_report.py  §4.4 reproduction: checks, Fig. 5, Table 2, Q1          [Stage 7]
│   ├── stage7_timing.py  Table 2 with setup / quantize / pack separated           [Stage 7b]
│   ├── llm.py · niah.py  model loading, exact prefill + decoding · needle test    [Stage 8a]
│   ├── standins.py       tiny offline models/tokenizer for tests (never results) [Stages 8a, 8a2]
│   ├── stage8a_report.py KV-cache checks on real K/V + Needle-In-A-Haystack       [Stage 8a]
│   ├── kvdiag.py         offset geometry (D5), theory checks, answer comparison   [Stage 8a2]
│   └── stage8a2_report.py diagnosis: ablations, extension A28, control model      [Stage 8a2]
│   ├── swesmith.py · stage_a1_audit.py   SWE-smith data, pinned; data audit       [A1, A1b]
│   ├── agentmem_data.py  memory set, questions, labels                            [A3]
│   ├── agentmem_embed.py · agentmem_tiny.py  embeddings (sharded, resumable); tiny test models  [A3]
│   ├── agentmem_formats.py · agentmem_eval.py  formats; budgets, search, metrics, statistics  [A4]
│   └── stage_a3.py · stage_a4.py  the AgentMem Phase 1 stages                     [A3, A4]
├── tests/           test_stageN_*.py — the gate for each stage
├── results/         JSON outputs of verification reports and experiments
└── notebooks/       Stage_NN_*.ipynb — one Colab notebook per stage
```

Design rules
1. **Math core is pure and explicit**: functions take `d`, `b`, seeds; no hidden global state.
2. **Setup vs data path**: one-off setup (codebook, QR) in float64 on CPU; per-vector work in float32 on the GPU.
3. **Every random object has a seed** derived from `(base_seed, purpose)`, generated on CPU → identical on any device.
4. **Quantizers are objects with a config dataclass and code dataclasses** so new variants (other rotations,
   entropy coding, mixed precision) plug in without touching the core.
5. **Each stage adds tests; earlier tests must keep passing** (`pytest tests/` runs everything).
