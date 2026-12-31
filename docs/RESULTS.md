# Results

What each stage measured on a Colab T4: the reproduction of the paper (Stages 6–8b), including where it does **not**
match, then AgentMem (A1–B2b). The primary record is the report of each stage in [`results/`](../results/README.md).

## Stage 6 — §4.1, Figs. 1–3 (DBpedia OpenAI3 d = 1536, 100,000 × 1,000 pairs, 20 quantizers)
Run: 39 / 39 checks pass; 303 tests; 276 s; peak GPU 3.2 GB.

| b | D_mse measured (paper ≈) | d·D_prod measured (exact prediction) | lower inner-product error |
|---|---|---|---|
| 1 | 0.3632 (0.36) | 1.5600 (1.5593) | prod (1.56 vs mse 2.55) |
| 2 | 0.1174 (0.117) | 0.5686 (0.5688) | mse (0.346 vs prod 0.569) |
| 3 | 0.0345 (0.03) | 0.1844 (0.1841) | mse |
| 4 | 0.0095 (0.009) | 0.0542 (0.0542) | mse |

* Reproduced: D_mse values; TurboQuant_prod unbiased with flat error spread across inner products (SD 0.0191–0.0193 at
  b = 2, Fig. 2a); TurboQuant_mse bias = −D_mse(b)·⟨y,x⟩ exactly (Fig. 2b); every curve inside its Theorem 1–3 bounds.
* Nuance: on this data prod has the lower inner-product error only at b = 1. DBpedia similarities are small
  (median 0.078), so mse's bias (proportional to ⟨y,x⟩) is small. Predicted exactly by SPEC D4; consistent with the
  paper's "prod is better at low bit-widths".

## Stage 7 — §4.4, Fig. 5 (Recall@1@k) and Table 2
Run: 19 / 19 checks pass; 339 tests; 2,286 s; peak GPU 5.1 GB. Data: GloVe from the original ann-benchmarks file;
DBpedia revisions 4a97312… (1536) and b2f3016… (3072). TurboQuant and PQ: mean of 3 seeds.

Recall@1@1 (k = 1; at k ≥ 4 nearly every method is ≥ 0.99 on DBpedia):

| dataset, bits | TurboQuant_mse | TurboQuant_prod | PQ (LUT256) | RaBitQ |
|---|---|---|---|---|
| GloVe 2-bit | 0.513 | 0.271 | 0.468 | **0.545** |
| GloVe 4-bit | **0.833** | 0.662 | 0.773 | 0.832 |
| DBpedia-1536 2-bit | 0.862 | 0.757 | 0.876 | **0.886** |
| DBpedia-1536 4-bit | 0.949 | 0.920 | 0.961 | **0.972** |
| DBpedia-3072 2-bit | 0.900 | 0.825 | 0.903 | **0.924** |
| DBpedia-3072 4-bit | 0.965 | 0.949 | 0.969 | **0.973** |

Assessment of the paper's claim "TurboQuant consistently outperforms PQ and RabitQ in recall":
* **Reproduced vs PQ on GloVe** (raw vectors): TurboQuant_mse beats PQ at every k, at both bit-widths, with no
  overlap between seeds.
* **Not reproduced on DBpedia:** at k = 1 PQ is ahead of TurboQuant_mse by 0.3–1.4 points and RaBitQ by 0.8–2.4; the
  three are equal from k ≈ 4.
* **Not reproduced vs RaBitQ:** RaBitQ is ahead of or tied with TurboQuant everywhere. Two caveats favour RaBitQ here:
  its correction factors cost extra bytes (GloVe 2-bit: 70 vs TurboQuant's 54 bytes/vector, +30 %; DBpedia +1–4 %),
  and it ran in its most accurate mode (float queries, A20). The paper's RabitQ setup is not described.
* **Sensitivity (A22):** on normalised GloVe (the dataset's own angular metric), PQ beats TurboQuant_mse
  (2-bit 0.564 vs 0.509; 4-bit 0.838 vs 0.821). TurboQuant's GloVe advantage over PQ appears with raw vectors, where it
  stores each vector's norm exactly (+4 bytes) while PQ must code the wide norm range (0.41–15.2) in its codebooks.
* **TurboQuant_prod is worse than TurboQuant_mse for search everywhere**, as Stage 6 predicted: mse's bias shrinks all
  scores of a query by the same factor (ranking unchanged on average) while prod's extra noise reorders neighbours.
* **PQ baseline validated:** GPU k-means training error / FAISS = 1.0001 (2-bit), 1.0020 (4-bit); recall equal to
  FAISS-CPU PQ within 0.003 at every k (GloVe, 3 seeds each).

Table 2 (4-bit, 100,000 vectors): Stage 7's TurboQuant time (0.016 / 0.71 / 4.53 s for d = 200 / 1536 / 3072, mse)
included the one-time construction of the quantizer (float64 QR on the CPU). Stage 7b splits it; see below.
The direction of the paper's claim holds (TurboQuant needs no training; PQ's k-means and RaBitQ's encoding take
1–2 orders of magnitude longer), but the paper's TurboQuant times cannot be 100,000 synchronised dense rotations
on an A100 (SPEC Q1).

## Stage 7b — Table 2 with the setup separated
Run: 10 / 10 checks pass; 343 tests. Same databases as Stage 7 (checksums). Seconds for the 100,000-vector database at 4 bits.

| d | TurboQuant_mse setup (once) | quantize | quantize + pack | prod quantize + pack | PQ (GPU k-means) | RaBitQ (FAISS, 2 cores) | FAISS PQ (2 cores) | paper PQ / RaBitQ / TurboQuant |
|---|---|---|---|---|---|---|---|---|
| 200 | 0.0028 | 0.0064 | 0.0122 | 0.0247 | 7.7 | 3.2 | 31.5 | 37.04 / 597.25 / 0.0007 |
| 1536 | 0.409 | 0.135 | 0.169 | 0.465 | 59.5 | 37.5 | — | 239.75 / 2267.59 / 0.0013 |
| 3072 | 2.658 | 0.553 | 0.620 | 1.823 | 119.4 | 95.8 | — | 494.42 / 3957.19 / 0.0021 |

* The paper's direction is reproduced: TurboQuant needs no training, and building its 4-bit index of the database is
  ≈ 150–2,600× faster than the baselines here (e.g. d = 1536: 0.17 s vs PQ 59.5 s, RaBitQ 37.5 s).
* Stage 7's single block (0.016 / 0.71 / 4.53 s) was mostly the one-time setup (a float64 QR on Colab's CPU: 0.41 s
  at d = 1536, 2.66 s at d = 3072); per database it is 0.0122 / 0.169 / 0.620 s, ≈ 1.7 µs per vector at d = 1536.
* The per-database time grows ×4.10 from d = 1536 to 3072 — the d² of a dense rotation (SPEC Q1). The paper's
  TurboQuant values would need 363 and 899 TFLOP/s at d = 1536 and 3072, above an A100's peak; what it timed is not stated.
* FAISS PQ on Colab's CPU (31.5 s at d = 200) is close to the paper's PQ time (37.04 s); FAISS's RaBitQ is ≈ 40–190×
  faster than the paper's RaBitQ times, so the paper's RaBitQ implementation was a much slower one (not described).

## Stage 8a — KV cache + Needle-In-A-Haystack (§4.2, Fig. 4)
Run: 7 / 7 checks pass; 372 tests; peak GPU 12.37 GB. Qwen2.5-3B-Instruct @ aa8e7253 in fp16 (fp16 = fp32 next-token
argmax at 96.3 % of 134 prompt positions). Grid: 8 lengths (4k–32k tokens) × 10 depths × 13 configurations = 1,040
answers. The first session hit Colab's runtime limit (per-token GPU syncs, fixed in the second version); the second
session carried over 1,001 saved answers after 3 recomputed ones came out identical and finished the remaining 39.

| configuration (K/V variant) | index bits/coord (with norms) | × smaller than fp16 | recall | F-measure |
|---|---|---|---|---|
| full cache | 16 | 1.00 | **0.989** | 0.912 |
| 4b mse/mse | 4.0 (4.125) | 3.88 | **0.635** | 0.589 |
| 3.5b 64/64 mse/mse | 3.5 (3.75) | 4.27 | 0.393 | 0.339 |
| 3.5b 64/64 prod/mse · prod/prod | 3.5 (3.875 · 4.0) | 4.13 · 4.00 | 0.213 · 0.223 | 0.200 · 0.207 |
| 3b mse/mse | 3.0 (3.125) | 5.12 | 0.243 | 0.240 |
| 2.5b 64/64 mse/mse · prod/mse · prod/prod | 2.5 (2.75 · 2.875 · 3.0) | 5.82 · 5.57 · 5.33 | 0.192 · 0.203 · 0.235 | 0.185 · 0.179 · 0.198 |
| 2.25b 32/96 mse/mse · prod/mse · prod/prod | 2.25 (2.5 · 2.625 · 2.75) | 6.40 · 6.10 · 5.82 | 0.178 · 0.177 · 0.236 | 0.166 · 0.158 · 0.201 |
| 2b mse/mse | 2.0 (2.125) | 7.53 | 0.189 | 0.178 |

4-bit recall by context length: 0.881 (4k), 0.929 (8k), 0.776, 0.619, 0.624, 0.605, 0.252, 0.395 (32k). Full cache:
1.000 at every length except 12k (0.943) and 28k (0.971).

* **The cache does what is described:** an exact copy decodes exactly like the exact cache; quantizing after an exact
  prefill equals prefilling into the quantized cache (max difference 0); on the model's real keys and values the error
  equals the theory part by part (mean ratio 0.9979 for 2.5b mse/mse, range 0.894–1.059 over 72 layer × kind
  rotations; 0.9942 for prod/prod).
* **Not reproduced.** The paper reports TurboQuant (more than 4× compressed) = full cache = 0.997 on Llama-3.1-8B.
  Here, at the closest setting (4 bits, 3.88× with norms), recall is 0.635 against 0.989 and falls with context
  length; the paper's own 3.5- and 2.5-bit settings score 0.18–0.39. A wrong answer still shares some words with the
  needle, so ≈ 0.2 means the needle is essentially never found.
* TurboQuant_prod keys do not help here (3.5b: mse/mse 0.393 vs prod/mse 0.213) — the same direction as Stage 7's search
  results.
* Because the quantizer matches its theory on these very vectors, the gap is not a quantizer bug. Hypothesis tested in
  Stage 8a2 (A29): Qwen2.5's key-projection bias — which Llama-3.1 does not have — gives every cached key a large shared
  offset, and TurboQuant's error, proportional to the whole key norm, is amplified relative to the part that
  distinguishes tokens (SPEC D5). Independent reports describe the same failure of rotation-based KV quantizers on
  Qwen2.5 and trace it to that bias (A29).
* A15 applied as fixed: mean recall over the paper's three settings — mse/mse 0.255, prod/prod 0.231, prod/mse 0.198 —
  selects **mse/mse**. Which model and settings Stage 8b uses is decided after Stage 8a2.

## Stage 8a2 — diagnosis of the Stage 8a gap
Run (2026-12-09): 16 / 16 checks pass on a T4; report 1,813 s; peak GPU 10.0 GB (Qwen2.5-3B), 7.5 GB (Qwen3-1.7B).
Control Qwen3-1.7B @ 70d244cc in fp16 (fp16 = fp32 next-token argmax at 154 / 154 positions; non-thinking prompt
checked). Stage 8a's answers were reproduced exactly where the grids overlap (96 / 96). Depths 0, 22, 44, 67, 89,
100 %; lengths 4k–32k (Qwen2.5-3B), 4k–16k (Qwen3-1.7B). "c" = mean removal, the extension A28 (not the paper's method).

| configuration (TurboQuant_mse) | bits/coord | Qwen2.5-3B recall | Qwen3-1.7B recall |
|---|---|---|---|
| full cache | 16 | 1.000 | 0.952 |
| 4b (paper's method) | 4 | 0.692 | 0.942 |
| 4b, keys only (values exact) | 10 | 0.692 | 0.844 |
| 4b, values only (keys exact) | 10 | **1.000** | 0.952 |
| 4b Kc (keys mean-removed) | 4 | **1.000** | 0.952 |
| 4b KcVc | 4 | **1.000** | 0.952 |
| 3.5b 64/64 (paper's method) | 3.5 | 0.458 | 0.865 |
| 3.5b 64/64 KcVc | 3.5 | **1.000** | 0.942 |
| 2.5b 64/64 (paper's method) | 2.5 | 0.187 | 0.169 |
| 2.5b 64/64 KcVc | 2.5 | **0.992** | 0.942 |

Qwen2.5-3B by length (4k / 8k / 16k / 32k): 4b 0.873 / 0.897 / 0.635 / 0.365; 3.5b 0.738 / 0.230 / 0.516 / 0.349;
every KcVc row ≥ 0.968 at every length. Qwen3-1.7B's full-cache 0.952 is not a miss: at 4k it answers correctly but
briefly ("Eat a sandwich and sit in Dolores Park on a sunny day.", ROUGE-1 recall 0.571).

Geometry (8k-token prompt; ρ = ‖mean‖² / mean‖x‖² per layer, pooled over KV heads):

| | keys: median ρ | keys: layer 0 | keys: max | values: median ρ | 4-bit key error ÷ token-varying energy: plain · mean-removed (D = 0.0093) |
|---|---|---|---|---|---|
| Qwen2.5-3B | 0.424 | 0.991 | 0.991 | 0.101 | 0.051 (5.5 × D) · 0.0093 |
| Qwen3-1.7B | 0.595 | 0.914 | 0.942 | 0.096 | 0.056 (6.0 × D) · 0.0094 |

Values: 0.0101 and 0.0102 (≈ D, small offset). Error = theory for the mean-removed configurations on both models
(ratios 1.0007, 1.0008, 0.9979, 1.0000; SPEC D5 holds on real caches).

Predictions fixed before the run (A29):
* **P1 not supported.** Qwen2.5-3B's median key offset is 0.424 (< 0.5), and the control's is larger (0.595).
* **P2 supported.** The keys cause the loss: values-only 1.000 = full; keys-only 0.692.
* **P3 supported.** Removing the prompt's key/value mean restores the full-cache result: 4b and 3.5b KcVc 1.000
  (also 4b Kc 1.000 and 2.5b KcVc 0.992).
* **P4 not supported.** On the control, the paper's 4-bit setting matches (0.942 vs 0.952), but 3.5 bits loses 0.087
  (0.865) and 2.5 bits fails (0.169).

Assessment:
* The TurboQuant code is not the cause: every plumbing and theory check passes on both models, and Stage 8a's answers
  are reproduced exactly.
* The hypothesis is **half right.** A shared offset in the cached keys is what breaks the paper's method — removing it
  fixes both models at 4, 3.5 and 2.5 bits, and the key error relative to the part that differs between tokens drops
  from 5.5–6 × D to exactly D. But it is **not specific to Qwen2.5's key bias**: Qwen3, which has no bias, has an even
  larger median key offset and also fails at 2.5 bits. Large key offsets appear in both models tested; whether the
  paper's Llama-3.1-8B has them is not known from this stage (Stage 8b measures ρ on its model first).
* Not pre-registered, to be tested later: severity seems to follow the most extreme layer rather than the median —
  Qwen2.5-3B's layer 0 (ρ = 0.991, amplification ≈ 110×) against Qwen3-1.7B's worst layer (ρ = 0.942, ≈ 17×).
* Consequence: the paper's 2.5- and 3.5-bit results do not transfer to these two models as published; with mean
  removal (one stored vector per layer, head and kind) 2.5 bits matches the full cache on both. Reported as an
  extension, never as the paper's method.

## Stage 8b — Needle-In-A-Haystack and LongBench-E on Llama-3.2-3B-Instruct (§4.2, §4.3)
Run (2026-12-09 → 12-10) with the T4 settings (A32) on a Colab T4: 12 / 12 checks pass; tests 444 passed; model
`meta-llama/Llama-3.2-3B-Instruct` @ 0cb88a4f in fp16 (fp16 = fp32 next-token argmax at 239 / 244 positions = 0.980,
max relative logit difference 2.0e-3); two sessions (one disconnect, resumed: 650 + 2,340 answers, none missing, none
twice, all under code version 08b67174bd1ffc85); GPU time 8.8 h (needle 0.9 h, LongBench-E 7.9 h);
peak GPU memory 13.8 GB; exact cache kept in CPU RAM for the 32k needle prompts (130 answers) and 5 LongBench
documents (30 answers). LongBench data.zip SHA-256 cb45b11a…; official code unchanged (hashes checked).

**Offsets (SPEC D5).** Keys ρ median 0.48, max 0.56 (layer 25); values median 0.10, max 0.23. 4-bit key error ÷
token-varying energy: 0.0179 plain (≈ 1.9×, as 1/(1 − ρ) predicts) and 0.0093 with mean removal (= D, no penalty).
Unlike both Qwen models (keys max ρ 0.991 and 0.942), no layer of this model has an extreme offset.

**Needle-In-A-Haystack** (mean ROUGE-1 recall, 5 lengths × 10 depths; full cache 0.811, by length 0.83 / 0.83 /
0.83 / 0.87 / 0.70 — the model itself misses some needles at 32k):

| configuration | bits | mean | Δ vs full |
|---|---|---|---|
| 4b mse/mse | 4.0 | 0.811 | 0.000 (identical in all 50 cells) |
| 3.5b 64/64 Kmse/Vmse | 3.5 | 0.804 | −0.008 |
| 3.5b 64/64 KcVc (extension) | 3.5 | 0.804 | −0.008 |
| 2.5b 64/64 Kmse/Vmse | 2.5 | 0.789 | −0.023 |
| 2.5b 64/64 KcVc (extension) | 2.5 | 0.712 | −0.099 |
| 2.25b 32/96 Kmse/Vmse | 2.25 | 0.672 | −0.139 |
| prod variants (keys with QJL) | 2.25–3.5 | 0.31–0.78 | −0.03 to −0.50 |

A15 on this model: **mse/mse** (mean recall over the paper's settings 0.755 vs 0.567 prod/mse, 0.529 prod/prod),
as on Qwen2.5-3B in Stage 8a.

**LongBench-E** (390 documents, 30 per task; average over 13 tasks; Δ vs full with a paired-bootstrap 95 % interval):

| configuration | average | Δ vs full | 95 % interval | % of full |
|---|---|---|---|---|
| full cache | 51.61 | — | — | 100 |
| 3.5b 64/64 Kmse/Vmse (paper) | 50.49 | −1.12 | −2.20 … −0.16 | 97.8 |
| 3.5b 64/64 KcVc (extension) | 50.94 | −0.67 | −1.72 … +0.33 | 98.7 |
| 2.5b 64/64 Kmse/Vmse (paper) | 49.69 | −1.92 | −3.14 … −0.66 | 96.3 |
| 2.25b 32/96 Kmse/Vmse (paper, A12 reading) | 48.39 | −3.23 | −4.77 … −1.74 | 93.7 |
| 2.5b 64/64 KcVc (extension) | 48.55 | −3.06 | −4.38 … −1.65 | 94.1 |

Paper, Table 1 (Llama-3.1-8B-Instruct, full LongBench-E — another model and sample size, context only): full 50.06,
3.5 bits 50.06 (Δ 0), 2.5 bits 49.44 (Δ −0.62). Our losses on the 3B model are about 1 point larger, with intervals of
about ±1 point from the 30-document sample.

**Criteria fixed before the run (ROADMAP):** G1 (paper's method) — (i) needle at 3.5 bits MET (0.804 vs ≥ 0.761),
(ii) LongBench-E at 3.5 bits NOT MET (50.49 vs ≥ 50.61: missed by 0.12 points, well inside the ±1-point
uncertainty, but the rule is the rule), (iii) LongBench-E at 2.5 bits MET (49.69 vs ≥ 49.61). G1c (mean removal) —
(i) MET (0.804), (ii) MET (50.94), (iii) NOT MET (48.55 vs ≥ 49.61).

**Assessment.**
* The paper's method transfers to this Llama model: at 3.5 bits (a 4.27× smaller cache than fp16 with the norms counted;
  computed from the bits, not measured) the needle result is within 0.008 of the full cache (2 of 50 cells worse) and
  LongBench-E keeps 97.8 % of the full score; at 2.5 bits (5.82×) 0.023 and 96.3 %. It did not transfer
  to the two Qwen models (Stages 8a, 8a2). The difference matches the offsets: no extreme layer here (max ρ 0.56 vs
  0.99 / 0.94). This is consistent with Stage 8a2's post-hoc "worst layer" observation, now on a third model — still
  an observation, not a pre-registered test.
* Mean removal is not needed on this model: at 3.5 bits it is equal on the needle test (2 cells better, 2 worse) and
  0.45 points better on LongBench-E (−0.69 … +1.65, not significant). At 2.5 bits it is **worse**: needle −0.076
  vs the plain 2.5-bit setting (worse in 19 of 50 cells, better in 1; interval −0.105 … −0.049), and long summaries
  fall into repetition loops — gov_report: 21 of 30 summaries run to the 512-token limit with 52 % repeated 4-grams
  (plain 2.5 bits: 5 of 30, 9 %; full: 0 of 30, 4 %); multi_news: 16 of 30, 34 %. The cause is not known (open
  question; a mechanism-level test would need GPU time). So the extension is a fix for models with extreme key
  offsets, not a general improvement.
* Keys quantized with TurboQuant_prod (QJL) are worse than with TurboQuant_mse on the needle test at every bit width:
  slightly at 3.5 bits (0.772 and 0.784 vs 0.804), clearly at 2.5 and 2.25 bits.
* Limitations: one model, fp16 on a T4 (not bf16), needle prompts ≤ 32k, 30 of ≈ 230 documents per task; compression
  is simulated (stored reconstructed values), so the memory savings are computed from the bits, not measured.

## AgentMem A1 — data audit (SWE-smith; 2026-12-11, CPU, code fdde27f7)
**9 / 9 checks pass** (`results/a1/report.json`, run A1b). A first run passed 8 of 9: its check "trajectory ids are
unique" was wrong about the data, and A1b replaced it with "repeated ids are exact copies". Every pinned file was
audited, and every conversation splits into steps.

* **Splits.** The dataset has four, and they are not independent:

  | split | rows | distinct conversations | tasks | solved attempts | steps |
  |---|---|---|---|---|---|
  | tool | 24,100 | 24,100 | 10,637 | 39.1 % | 761,210 |
  | xml | 26,076 | 23,821 | 13,501 | 42.0 % | 721,566 |
  | ticks | 25,826 | 23,571 | 13,500 | 42.2 % | 718,068 |
  | train | 26,076 | 23,821 | 13,501 | 42.0 % | 721,566 |

  `train` is a copy of `xml`. All of tool's tasks are in xml, and 62 % of its conversations are identical to xml ones.
  `ticks` shares no conversation text with the others, but it has xml's tasks and, for solved attempts, xml's edit and
  view rates: apparently the same attempts in another format. The 2,255 extra xml rows are exact copies. AgentMem uses
  xml without its copies.
* **Attempts** (xml). 1.76 per task on average; 25 steps at the median (p90 59). By Claude 3.7 Sonnet (68.0 %), Claude
  3.5 Sonnet (29.7 %) and GPT-4o (2.2 %). 94.0 % join to a task.
* **Tasks.** 59,136 in 222 repositories; 18,033 have an empty bug report; 278 groups of identical bug reports (587 tasks)
  and 47 groups of identical bug patches.
* **Bug reports.** The report the agent saw contains the task dataset's report in only 72.9 % of xml attempts (where the
  latter is not empty), and 952 of the 2,911 tasks with several attempts carry differing reports. Questions therefore
  use the report the agent actually saw.
* **The `patch` column is misaligned.** Of solved attempts, 28.3 % have an empty patch, and 97.7 % of the others touch
  none of the task's bug files; in 15.7 % of them does the column match the agent's
  own edits. Labels therefore come
  from the task dataset.
* **The label is valid and feasible** (xml). 96.8 % of solved attempts edit a file of their task's bug patch and 98.7 %
  view or edit one; so do 90.6 % of the unsolved ones (edit): they find the place but not the fix. Of the 6,634 solved
  tasks that join to the task dataset, 91.8 % have another solved task in the same repository whose bug patch shares a file
  (median 5), against a chance of 0.147 for a random task of that repository.
* **Lengths** (xml, characters). A step has 1,404 at the median and 7,105 at p90; 38 % of steps exceed 2,000. The memory
  text "thought + action + first 1,000 characters of the observation" has 1,164 at the median and 2,735 at p90.

These facts fixed the Phase 1 protocol: [`AGENTMEM_P1_PROTOCOL.md`](AGENTMEM_P1_PROTOCOL.md).

## AgentMem A3 — memory set, questions, labels, embeddings (2026-12-16 / 17, Tesla T4, code d7d3d6c7)
**21 / 21 checks pass.** Protocol: `docs/AGENTMEM_P1_PROTOCOL.md` (§2–§6, §11–§12). Nothing here compares compression formats.

**Corpus (CPU, 89 s after download).** The 19 data files are byte-identical to the ones audited in A1b; 26,076 rows →
23,821 conversations (2,255 copies), 721,566 steps — A1b's counts exactly; 0 parse failures. 1,428 attempts (6.0 %) have
no known task and are left out. 12,389 tasks form 12,250 groups (25 with several tasks). **1,500 questions** (1,502 tasks
held out). **Memory: 617,892 steps** from 19,708 attempts of 10,887 tasks in 128 repositories (214,907 steps, 35 %, from
solved attempts). Memory text: median 1,170 characters, p99 6,798, max 75,631; 66,675 memories (10.8 %) have a text
identical to another one (e.g. `submit`). Questions: median 1,337 characters.

| label | questions with ≥ 1 relevant memory | relevant memories per question: median / p90 |
|---|---|---|
| L1 (solved attempt, step on a shared bug file) — primary | **86.3 %** (1,295) | 31.5 / 171 |
| L2 (any step of such a solved attempt) | 86.8 % | 152 / 533 |
| L3 (as L1, unsolved attempts too) | 94.6 % | 91.5 / 534 |

Labels recomputed row by row for 200 questions: 0 mismatches. The 205 questions without an L1-relevant memory are
counted and left out of A4's averages (§5).

**Embeddings.**
| | Qwen3-Embedding-0.6B (E1) | gte-modernbert-base (E2) |
|---|---|---|
| pipeline vs model card code (float32), min cosine over 48 texts | 1.0000000 (sentence-transformers: 1.0000000) | 1.0000000 (1.0000000) |
| float16 vs float32, 2,000 texts: mean / min cosine | 0.999998 / 0.999978 → **float16** | 0.999999 / 0.999988 → **float16** |
| tokens per memory (mean); cut at 2,048 tokens | 368; 0.36 % | 423; 0.78 % |
| GPU time for the memories (T4) | 6.6 h | 2.6 h |
| out-of-memory events; rows recomputed after overflow | 0; 0 | 0; 0 |
| re-embedding 250 texts in a later session: min cosine | 0.999989 | 1.000000 |
| largest \|norm − 1\| | 9.1e-5 | 1.4e-4 |
| **ρ (offset share, SPEC D5)**: memories / questions | **0.309** / 0.313 | **0.529** / 0.473 |
| question · relevant memory vs · random memory of the repository (mean cosine) | 0.541 vs 0.386; closer for 96.3 % of questions | 0.666 vs 0.559; closer for 97.8 % |

The shard records show the run continued across Colab sessions: the sessions that ended normally computed 51 of Qwen's
151 memory shards and 128 of gte's 151; the others were saved by sessions that disconnected and were not repeated.
Total GPU time ≈ 9.4 h on a T4.

**What it means for A4.** The inputs are clean: same data as audited, labels that agree with an independent
recomputation, embeddings equal to the official code, float16 indistinguishable from float32. Relevant memories are
closer to their question than random memories of the same repository for 96–98 % of questions — embeddings and labels
carry signal. Both embedding sets share a sizeable common direction (ρ = 0.31 and 0.53): by SPEC D5, a quantizer's error
relative to what distinguishes memories is amplified by 1/(1 − ρ) = 1.45× (E1) and 2.12× (E2) — recorded as a
prediction for A4 in protocol §13 before any compression result.

## AgentMem A4 — the equal-budget experiment (2026-12-19, Tesla T4, code bc0476cb)
**All 15 checks pass** (inputs verified; the 10 checks before the run, including the float-aware zero-calibration check of
§15 D2; the 8-bit sanity check: Recall@5 vs exact 0.992–0.994 for E1 and 0.989–0.990 for E2). Every number below comes
from `results/a4/report.json`. Hit@5 means within the repository, with the L1 label, averaged over the 1,295 questions
that have a relevant memory, over 5 orders × 3 runs. Rules: protocol §10, §13, §14, §15.

**Hit@5 by budget** (fraction of what fp32 needs for all 617,892 memories), E1 = Qwen3-Embedding-0.6B:
| format (bytes / memory incl. id) | 1/32 | 1/16 | ⅛ | ¼ | ½ | 1 | memories kept at ⅛ (coverage) | Recall@5 vs exact |
|---|---|---|---|---|---|---|---|---|
| fp32 (4,104) | 0.135 | 0.198 | 0.259 | 0.328 | 0.385 | 0.439 | 12.5 % (0.563) | 1.000 |
| fp16 (2,056) | 0.198 | 0.258 | 0.328 | 0.385 | 0.439 | 0.439 | 25 % (0.753) | 1.000 |
| int8 (1,032) | 0.259 | 0.328 | 0.385 | 0.440 | 0.440 | 0.440 | 50 % (0.895) | 0.993 |
| **TurboQuant 3 b** (396) | 0.343 | 0.398 | **0.432** | 0.432 | 0.432 | 0.432 | all (1.000) | 0.858 |
| TurboQuant 3 b + re-check (396 in RAM) | 0.344 | 0.402 | 0.439 | 0.439 | 0.439 | 0.439 | all | 0.999 |
| TurboQuant 3 b, mean removed (396) | 0.342 | 0.399 | 0.430 | 0.430 | 0.430 | 0.430 | all | 0.878 |
| PQ 3 b (392) | 0.347 | 0.402 | 0.433 | 0.433 | 0.433 | 0.433 | all | 0.885 |
| RaBitQ 3 b (412) | 0.340 | 0.400 | 0.434 | 0.434 | 0.434 | 0.434 | all | 0.924 |
| binary (136) | 0.434 | 0.439 | 0.439 | 0.439 | 0.439 | 0.439 | all | 0.736 |
| TurboQuant 4 b, 512 dims (268) — X2 | 0.384 | 0.437 | 0.444 | 0.444 | 0.444 | 0.444 | all | 0.768 |

E2 (gte-modernbert) at ⅛: fp32 0.262, fp16 0.333, int8 0.378, TurboQuant 3 b 0.424; at budget 1 all formats are 0.416–0.432.

| criterion | verdict | numbers |
|---|---|---|
| **P1-G** (go / no-go) | **MET** | E1, ⅛: TQ3 − int8 **+0.047** [+0.031, +0.063]; TQ3 − fp16 **+0.104** [+0.084, +0.125] |
| P1-R (robustness) | **MET** | E2, ⅛: TQ3 − int8 +0.046 [+0.031, +0.062] |
| P1-U (parity) | **MET** | budget 1: TQ3 0.4322 ≥ 0.97 × fp32 (0.4262); TQ3 + re-check 0.4394 = fp32 0.4394 |
| G2 (faithfulness, size, speed) | **NOT MET** | Recall@5 vs exact 0.858 (needs 0.95); 10.56× smaller than fp32 (needs 8×: met); median search 212.8 ms on a T4 at batch 1 (needs ≤ 10 ms) |
| G3 (measured bytes) | MET | 124 measured array sizes = the formulas |
| H3 (vs trained quantizers, finding) | MET | gap to the best trained format at budget 1: 1 b 0.004 (RaBitQ), 2 b 0.009 (PQ), 3 b 0.002 (RaBitQ), 4 b 0.001 (PQ) |
| §13 prediction (mean removal) | **supported** | Recall@5 gain, 2 b / 3 b: E1 +0.029 / +0.020, E2 +0.068 / +0.071 (all intervals above 0); mean gain E2 (ρ 0.53) ≈ 3× E1 (ρ 0.31); Hit@5 unchanged (−0.006 … +0.004) |

**Extras (labelled, not criteria).**
* **X1 — fragile questions** (94 questions with only 1–5 relevant memories). Capacity matters even more here. At ⅛, E1
  Hit@5 is fp32 0.091, fp16 0.126, int8 0.170, TQ3 0.291: TQ3 − int8 +0.121 [+0.059, +0.185], TQ3 − fp16 +0.165
  [+0.089, +0.243]. On E2 the differences are +0.138 [+0.072, +0.206] and +0.193 [+0.113, +0.275]. At budget 1, E1 scores fp32 0.309, TQ3 0.291 and binary 0.266, and the re-check
  restores 0.309; on E2, TQ3 (0.333) is not below fp32 (0.319).
* **X2 — shorter vectors, more bits** (Qwen3, Matryoshka 512 dimensions). At equal bytes, 512 × 4 b beats 1,024 × 2 b
  by +0.016 [+0.004, +0.030] at every budget from ⅛ up (+0.018 at 1/16, +0.013 at 1/32). 512 × 2 b vs 1,024 × 1 b differs by +0.012
  [−0.001, +0.025], which is not significant except at 1/32. Truncating to 512 dimensions loses no usefulness (fp32
  Hit@5 0.445 vs 0.439) but changes rankings (Recall@5 vs full exact 0.796).

**Speed** (E1, all 617,892 memories, median per call). Colab T4 GPU:
| method | batch 1 | batch 64 |
|---|---|---|
| exact fp16 matmul | 8.0 ms | 11.3 ms |
| `TurboQuantIndex` 3 b | 212.8 ms | 230.5 ms |
| + re-check from disk | 213.5 ms | — |

CPU, one thread as measured, batch 1: exact NumPy 183 ms, FAISS SQ8 92 ms, FAISS RaBitQ 3 b 69 ms, FAISS PQ 3 b
1,316 ms, `TurboQuantIndex` 3 b 17.4 s. Quantizing costs 1.2 µs per memory on the T4.

**What it shows.**
1. **At a tight budget, remembering more beats remembering more precisely** — whenever the more precise format can no
   longer keep (almost) every memory: fp32 below budget 1, fp16 below ½, 8-bit below ¼. Once both keep everything they
   are within about 1 point (at ¼: 8-bit 0.440 vs TurboQuant 3 b 0.432; the re-check closes the gap). Both models
   agree, and the effect is strongest for the rare experiences. The gain comes from coverage: at ⅛, fp16 keeps a
   relevant memory for 75 % of questions, 8-bit for 90 %, and TurboQuant for all.
   *(Added 2026-12-30: this holds when the precise formats forget whole attempts, as this experiment made them. When they
   forget single steps at random, most of the margin disappears: C1, point 5.)*
2. **Usefulness hardly depends on precision, but faithfulness does.** With no budget limit, every format, 1-bit sign
   codes included, is within about 1–2 points of fp32 on Hit@1/5/10, MRR and nDCG. Agreement with exact search ranges
   from 0.64 to 1.00. Questions have many relevant memories (median 31.5), and the embeddings' own ranking quality
   (Hit@5 0.44 even with exact search) bounds what precision can add. So the format that keeps everything most cheaply
   wins on usefulness. TurboQuant's case rests on no training, streaming insertion, near-parity with trained
   quantizers (H3) and, with the re-check, exact-quality top results at the same RAM — not on unique usefulness.
3. **The mean-removal prediction holds**, as ρ predicted: faithfulness improves about 3× more on E2 than on E1, with no
   cost in usefulness.
4. **The open gap is speed (G2).** `TurboQuantIndex` decodes every memory for every query: 27× slower than exact fp16
   search on the GPU, and 250× slower than FAISS RaBitQ on the CPU. Plain 3-bit faithfulness (0.858) is also below
   G2's 0.95; the re-check reaches 0.999. Phase 2 closed both (B1).

Limits: one task family (Python repository bug fixing, SWE-smith), retrieval only (not the agent's success), two
embedding models, the L1 label (L2 / L3 agree in direction).

## AgentMem A5 — the deployment rule (2026-12-21, Tesla T4, code 8d199faf, exploratory: protocol §16)
**All 12 checks pass.** A4's report and code are version bc0476cb; A4's tables rebuilt from its saved units equal its
report (largest difference 0); re-checking from precomputed scores equals A4's re-check; **the sweep reproduces A4**
(41 comparisons, 100 % of answers identical); Recall@5 never falls as the re-check depth grows. The 29 sweep units took
392 s. An independent re-analysis of `results/a5/per_question.npz`, with code written separately from the stage,
reproduces every point estimate (largest difference 2e-8), the depths and the rule's picks. Its intervals differ by at
most 0.0014 (0.011 on the 94 fragile questions), as expected from another bootstrap seed.

**Re-check depth k(b)**, the smallest k with Recall@5 ≥ 0.99 on both models: **1 bit 80, 2 bits 40, 3 bits 20,
4 bits 10** (Recall@5 at k(b), Qwen3 / gte: 0.9995 / 0.9939, 0.9997 / 0.9935, 0.9994 / 0.9941, 0.9979 / 0.9902). With
re-check at k(b), every width gives exact search's Hit@5 within 0.0021.

**The rule** (fp16 if everything fits; else the widest TurboQuant that keeps every memory, re-checked at k(b); else
1 bit on what fits). Its pick at A4's budgets, both models: 1/32 1 bit (keeps 86.8 % / 85.6 %), 1/16 1 bit, ⅛ 3 bits,
¼ and ½ 4 bits, 1 fp16. Its Hit@5 (within the repository, L1):
* vs 8-bit at 1/32, 1/16 and ⅛: +0.158, +0.112, +0.054 on Qwen3 and +0.158, +0.089, +0.043 on gte (all intervals above
  0); ties from ¼ up;
* vs fp16 at 1/32 to ¼: +0.045 to +0.219 (all intervals above 0); within 0.003 at ½ and 1;
* **held-out regret** against the best A4 format chosen on the other half of the questions: ≤ 0.01 in 11 of 12 cells
  (−0.006 to +0.004); the exception is Qwen3 at 1/32, +0.017 [+0.001, +0.030], where binary codes keep more memories
  than 1-bit TurboQuant.
* At 1/16 of the fp32 RAM, the rule matches exact search over all memories: 0.4394 vs 0.4394 (Qwen3), 0.4206 vs 0.4208
  (gte).

**Exact vs compressed at budget 1: no difference shown on either model** (§16's reading). Qwen3: 1 and 2 bits are below
exact (−0.012 [−0.024, −0.001], −0.012 [−0.022, −0.003]), 3 and 4 bits not different; gte: only 4 bits differs (+0.011
[+0.002, +0.021]). A4's apparent gte advantage of compressed search does not hold up.

**Diagnostic (distinct attempts in the top 5): not supported** (both intervals above 0 for 1 of 4 widths on gte, 0 on
Qwen3; 3 needed). Exact search's top 5 comes from ≤ 2 attempts for 34.4 % (Qwen3) / 23.2 % (gte) of the bug reports;
on gte, compressed search spreads it more (1 bit: +0.102 attempts [+0.070, +0.135]).

**Matryoshka option dropped:** 512 dims × 4 bits − 1,024 × 2 bits, both re-checked at 40: +0.0005 [+0.0000, +0.0015].

Conclusions of Phase 1 and the Phase 2 brief: [`AGENTMEM_P1_CONCLUSIONS.md`](AGENTMEM_P1_CONCLUSIONS.md). After the run,
`agentmem_rule.RECHECK_DEPTH` was set to the measured k(b) and the dropped option removed.

## AgentMem B1 — fast search over TurboQuant codes (2026-12-23, Tesla T4, code d4e77236, protocol P2 §1)
**All 38 checks pass.** A4's code is bc0476cb and A5's report 8d199faf; A3's inputs verified. For every width and both
models: the bit-planes equal the library's codes (100–516 bytes per memory, as the formula); the kernel's scores equal
float64 within 1.5e-6 (limit 2e-5); **the answers equal A5's** for 99.93–100 % of the 1,500 questions without
re-check and 100 % with it; the tuning and timed questions are disjoint. The stage took 245 s.

Median time per search over all 617,892 memories, one question at a time (1,380 timed questions; plain and cold 200;
batches 21 × 64), T4:

| model · width | re-check | warm (p95) | plain | cold (p95) | batch 64, per question | Recall@5 (plain) | smaller than fp32 |
|---|---|---|---|---|---|---|---|
| Qwen3 · 1 bit | 80 | **6.28** (6.68) ms | 5.85 | 7.27 (10.89) | 2.19 | 0.9996 (0.7355) | 31.0× |
| Qwen3 · 2 bits | 40 | **7.04** (7.34) | 6.74 | 7.58 (7.95) | 1.64 | 0.9999 (0.7895) | 15.8× |
| Qwen3 · 3 bits | 20 | **8.09** (8.34) | 7.91 | 8.50 (8.80) | 1.52 | 0.9993 (0.8529) | 10.6× |
| Qwen3 · 4 bits | 10 | **8.97** (9.18) | 8.81 | 9.21 (9.50) | 1.85 | 0.9985 (0.9132) | 7.9× |
| gte · 1 bit | 80 | 5.40 (5.79) | 4.93 | 6.63 (7.20) | 1.36 | 0.9944 (0.6361) | 30.7× |
| gte · 2 bits | 40 | 5.66 (5.93) | 5.43 | 6.24 (6.61) | 1.32 | 0.9945 (0.6901) | 15.7× |
| gte · 3 bits | 20 | 6.13 (6.39) | 6.04 | 6.53 (7.56) | 1.18 | 0.9932 (0.7731) | 10.5× |
| gte · 4 bits | 10 | 6.87 (7.10) | 6.72 | 7.12 (7.39) | 1.21 | 0.9903 (0.8601) | 7.9× |

*warm*: with re-check, the float16 copy held in memory by the operating system; *plain*: no re-check; *cold*: the
copy's cached pages dropped before each question; Recall@5 vs exact search, run 0. "Smaller than fp32" counts codes and
norms, as G2 does.

| criterion | verdict | numbers |
|---|---|---|
| **B1-S** (Qwen3, every width ≤ 10 ms with re-check, warm) | **MET** | 6.28 / 7.04 / 8.09 / 8.97 ms for 1–4 bits |
| **G2 with re-check** (3 bits, re-check 20) | **MET** | Recall@5 0.9993; 10.6× smaller than fp32 in RAM (the float16 copy is on disk); 8.09 ms |
| G2 as written (3 bits, plain index) | not met | Recall@5 0.858 (A4) < 0.95; size 10.6× and time 7.91 ms would pass |

**What it shows.**
1. **26× faster than Phase 1's index** at 3 bits (212.8 ms → 8.09 ms with re-check), and every width is under 10 ms on
   both models. Re-checking costs under 0.5 ms (warm minus plain), so the rule's faithfulness comes almost free.
2. **On the GPU it is as fast as exact search, not faster.** Plain 3-bit search takes 7.91 ms against 7.95 ms for an
   exact fp16 matrix product (A4). The gain is memory: 388 bytes per memory instead of 2,048 at fp16 (5.3× less) at the
   same speed, and 15.5× less at 1 bit.
3. **The kernel is limited by arithmetic, not by memory.** Its time grows with the bit width (plain 5.85 → 8.81 ms on
   Qwen3), and it reads its codes at about 30 GB/s at 3 bits, a tenth of what the T4 can stream (320 GB/s). A
   lookup-table kernel could go further; G2 does not need it.
4. **Disk and batches.** Dropping the copy's cache raises the median by at most 1.2 ms (gte, 1 bit, 80 rows read); the
   worst 95th percentile is 10.89 ms (Qwen3, 1 bit). Answering 64 questions at once takes 1.18–2.19 ms per question.

Limits: one GPU type; whole-memory search only (search within one repository, and on a CPU, come with the store in B2);
the copy on Colab's disk.

## AgentMem B2 — the memory store (2026-12-23, Tesla T4 + its 2-core CPU, code 7e66b60c, protocol P2 §2)
**All 22 checks pass; B2-A and B2-R are MET; B2-S is NOT MET** — search within the bug's repository on Colab's CPU
takes 11.99 ms at the median, above the 10 ms fixed in advance. A4's code is bc0476cb and A5's report 8d199faf; A3's
inputs verified. The stage took 14.6 minutes.

**The store holds every memory and answers exactly as Phase 1 measured.** Built from A3's embeddings in 20 batches
under ⅛ of fp32, the rule moved it from fp16 (first 123,578 memories) to 4 bits (from 154,473) to 3 bits, re-check 20
(at 617,892), re-encoding from the float16 copy each time:

| | Qwen3 | gte |
|---|---|---|
| codes = one quantization of all (check 2) | 0 of 632,721,408 coordinates differ; norms identical | 0 of 474,541,056 differ; identical |
| answers = A5's, plain and re-check 20 (check 3) | 100 % of questions (within the repository, whole memory, Recall@5) | 100 % |
| Hit@5 within the repository, over all 1,500 questions* · Recall@5 (re-check 20) | 0.3793 · 0.9993 | 0.3633 · 0.9932 |
| CPU = float64 · CPU top 10 = GPU (check 4) | 1.0e-6 · 100 % (200 whole, 1,500 within the repository) | 1.0e-6 · 100 % |
| RAM by the rule (budget) · disk | 248.9 MB (316.4 MB) · 1.53 GB | 187.7 MB (237.3 MB) · 1.16 GB |
| added per second (20 batches, re-encodings included) | 21,205 | 30,390 |

\* A4 and A5 average over the 1,295 questions that have a relevant memory: 0.4394 and 0.4208 for the same answers.

Re-encoding Qwen3's store to 1/16 of fp32 took 2.85 s: 1 bit, re-check 80, 90.7 MB of RAM; again 0 differing
coordinates and 100 % of A5's 1-bit answers (Recall@5 0.9996 with re-check, 0.7355 without).

**Reliability (checks 5–8, Qwen3).** Reopened: 1.60 s with quick verification, 8.83 s with every checksum; the same
answers for 200 of 200 questions; one flipped byte in a segment's float16 copy (full verification) and in its codes
(quick) was detected. Deleting 6,179 memories (1 %) took 24 ms; none came back in any of the 1,500 questions' answers;
the answers equal the reference with them removed for 200 of 200 questions (whole memory and within the repository);
compacting took 14.05 s and changed no answer. kill -9 at 20 random moments: 20 of 20 reopened stores were exactly the
batches committed before the kill and passed full verification; 9 kills interrupted a write, whose files were removed on
opening; the finished store had the same codes and answers as one built without kills. A failure injected at every
file operation of every kind of change left the store as before or after it (6 of 6 tests).

**Speed (Qwen3, 3 bits, re-check 20; medians, p95 in brackets):**

| | GPU (T4) | CPU (Intel Xeon @ 2.00GHz, 2 cores) | criterion |
|---|---|---|---|
| within the bug's repository | 7.93 ms (8.36) | **11.99 ms (50.73)** | CPU ≤ 10 ms decides B2-S: **not met**; GPU ≤ 10 ms met |
| whole memory (617,892) | 7.77 ms (8.04) | 400.2 ms (625.7) | GPU ≤ 10 ms met; CPU reported only |

The 500 CPU-timed questions' repositories hold 7,583 memories at the median (p95 49,841). The CPU kernel's AVX2 version was chosen on
that CPU (0.0044 s against 0.0141 s for the portable one on the calibration problem).

**What it shows.**
1. **The store adds nothing to the answers and nothing to the GPU time.** Its codes, scores and answers are those of
   Phase 1 bit for bit, and a search with everything the store does (repository filter, ids, disk reads) takes 7.77 ms,
   no slower than B1's bare pipeline (8.09 ms). It keeps every memory in 10.2× less RAM than fp32.
2. **Crashes leave either the old state or the new one.** No injected failure and no kill produced a third state,
   and deleted memories never returned.
3. **The CPU misses its target by 20 %. The main cause is a thread clash in the search code, and the memory layout a
   second, smaller one.** *(Corrected 2026-12-23: this paragraph first blamed the layout alone, inferred from the timings;
   a test then showed otherwise, and B2b confirmed it on Colab.)* Before each search NumPy multiplies the question by the rotation on every
   core, and its OpenBLAS helper thread keeps spinning afterwards, holding a core that the C kernel needs. On another
   2-core machine with random vectors (`results/b2/cpu_diagnosis.json`, `tools/diagnose_b2_cpu.py`), a search over only
   50 memories took 7.96 ms, and 0.71 ms with OpenBLAS on one thread; over 7,583 memories, 11.62 ms and 3.56 ms (a
   second run: 11.70 and 5.05 ms). The layout adds to it: a repository's memories are scattered, and each one's codes
   are fetched from 96 separate places. That machine's shell sets `OPENBLAS_NUM_THREADS=1`, which hid the clash in the
   tests before the run.
4. **The kill loop's real-data kills clustered at one moment.** 18 of 20 kills landed while the store was switching
   from fp16 to 4 bits (batch 16: the kill loop's budget holds 15,937 memories at fp16), which took longer than the
   longest delay (1.46 s). They tested repeated crashes during re-encoding; later adds and the 4 → 3 bit re-encoding
   were not killed on real data. Check 8 covers those with a failure at every file operation.

Limits: one GPU and one CPU type; the float16 copy on Colab's local disk; one writer at a time; the repository is the
only filter.

## AgentMem B2b — the CPU search without the thread clash (2026-12-24, Colab T4 runtime, code cdc395a2, protocol P2 §3)
**All 16 checks pass; B2b-A and B2b-S are MET.** Searching within the bug's repository on Colab's CPU now takes
**5.52 ms** at the median (target 10 ms; B2's own path, timed again in the same run: 11.94 ms, against 11.99 ms in B2).
The answers did not change. The stage took 28.5 minutes.

Intel Xeon @ 2.00GHz, 2 cores; Qwen3, 3 bits, re-check 20; median (95th percentile) in ms over three rounds:

| | `b2` (B2's path) | `fix` (thread clash removed) | `fix-mem` (and memory-wise codes) |
|---|---|---|---|
| within the bug's repository (500 questions) | 11.94 (50.03) | 7.23 (36.19) | **5.52 (27.05)** |
| whole memory (50 questions) | 375.8 (597.5) | 349.3 (577.9) | 320.6 (488.3) |
| only 50 memories: the fixed cost (200) | 4.01 (10.68) | 1.11 (7.04) | 1.08 (8.01) |
| within the repository, 4 bits | — | 6.88 (32.97) | 6.04 (29.73) |
| within the repository, 2 bits | — | 7.66 (28.33) | 3.45 (14.89) |
| within the repository, 1 bit | — | 3.09 (10.96) | 2.88 (9.55) |
| within the repository, 3 bits, **gte** | — | **4.33 (22.31)** | 5.77 (26.88) |

**Checks.** The rebuilt stores equal B2's file for file (both models). `fix` = float64 within 1.0e-6; memory-wise scores
equal plane-wise ones bit for bit (200 questions over the whole memory, 1,500 within the repository, both models).
Every re-checked top 10 equals B2's GPU answer (100 %, both layouts, both models). CPU = GPU for 100 % of questions at
4, 2 and 1 bits. After deleting 6,179 memories and compacting, both layouts answer identically and no deleted memory
returns. The store's tests pass in both layouts on the GPU runtime (93 passed).

**What it shows.**
1. **The thread clash was the main cause of B2's miss: confirmed on Colab.** The fixed cost falls from 4.01 to 1.11 ms, a
   ratio of 0.28 (confirmed at ≤ 0.5). Of the 6.42 ms saved within the repository, 4.71 ms (73 %) come from the
   fix and 1.71 ms from the layout. The fix alone meets the target.
2. **The rule keeps memory-wise codes as the CPU default,** on the numbers fixed in advance (Qwen3, 3 bits): 95th
   percentile 0.75 of plane-wise (needs ≤ 0.8), median 0.76, whole memory 0.92 (need ≤ 1.05).
3. **The case for the layout is weaker than the rule makes it look.** The rule read Qwen3 only. On gte the
   memory-wise codes were slower: median 1.33 times and 95th percentile 1.20 times the plane-wise ones, so the same rule
   applied to gte would have kept plane-wise. The rounds disagree widely (gte memory-wise: 4.07, 8.01 and 5.60 ms;
   Qwen3 `fix`: 8.95, 6.93 and 6.13 ms), so this run cannot say whether gte's loss is real. At every width of Qwen3
   memory-wise was faster. The target does not hang on it: after the fix, every round of either layout and either model
   at 3 bits had a median below 10 ms.
4. **Large repositories stay slow.** The 95th percentile is 27.05 ms (5 % of the questions search a repository of 49,841
   memories or more), and the whole memory takes 320.6 ms on two cores. A whole-memory search needs the GPU (7.77 ms, B2).

Limits: one CPU type with 2 cores on a shared virtual machine; the fixed cost rose in one round of each arm (to 2.92 and
4.02 ms after the fix), for a reason not tested.

## AgentMem C1 — what to forget, and five different attempts (2026-12-29, Tesla T4, code d5afe076, protocol P3 §1)
**All 25 checks pass. P3-D is MET. P3-F is NOT MET.** 10,750 new questions, one for every group of tasks in the memory, each
answered from a store without its own group; 9,289 have a relevant memory (L1), 9,342 under the looser label (L2).
Exact search within the bug's repository. Arm and policy were chosen on A3's 1,500 questions.

**Different attempts (P3-D).** Hit@5, and the gain over the nearest five with 95 % intervals over repositories:

| top 5 made of | Qwen3 Hit@5 | gain | gte Hit@5 | gain | useful attempts (Qwen3 · gte) |
|---|---|---|---|---|---|
| the nearest 5 (`plain`) | 0.438 | — | 0.434 | — | 0.59 · 0.61 |
| no identical texts (`text`) | 0.440 | +0.002 [+0.000, +0.003] | 0.437 | +0.003 [+0.001, +0.004] | 0.59 · 0.61 |
| at most 2 per attempt (`att2`) | 0.451 | +0.013 [+0.007, +0.019] | 0.442 | +0.008 [+0.000, +0.014] | 0.64 · 0.65 |
| 1 per attempt (`att1`) | 0.449 | +0.011 [+0.002, +0.020] | 0.445 | +0.011 [−0.000, +0.022] | 0.68 · 0.70 |
| **1 per task (`task1`), chosen** | 0.472 | +0.034 [+0.023, +0.045] | 0.465 | +0.031 [+0.018, +0.043] | 0.70 · 0.71 |
| MMR, λ = 0.9 | 0.448 | +0.010 [+0.006, +0.014] | 0.443 | +0.009 [+0.004, +0.013] | 0.59 · 0.60 |
| MMR, λ = 0.7 | 0.446 | +0.008 [+0.000, +0.016] | 0.428 | −0.006 [−0.016, +0.003] | 0.56 · 0.54 |
| MMR, λ = 0.5 | 0.406 | −0.032 [−0.043, −0.022] | 0.386 | −0.048 [−0.063, −0.036] | 0.49 · 0.46 |

**Forgetting (P3-F).** Hit@5 by the share of memories kept, Qwen3 · gte; for each value its best scope on the tuning
questions:

| kept by | 1/2 | 1/4 | 1/8 | 1/16 | L2 at 1/4 |
|---|---|---|---|---|---|
| everything | 0.438 · 0.434 | | | | 0.588 · 0.610 |
| random, whole attempts | 0.378 · 0.391 | 0.322 · 0.336 | 0.251 · 0.264 | 0.187 · 0.202 | 0.424 · 0.446 |
| random, single steps | 0.428 · 0.435 | 0.407 · 0.421 | 0.378 · 0.392 | 0.340 · 0.353 | 0.605 · 0.620 |
| copies first (`copies/all`) | 0.443 · 0.445 | 0.429 · 0.425 | 0.402 · 0.369 | 0.345 · 0.313 | 0.655 · 0.673 |
| closeness to the own bug report (`report/att`) | 0.433 · 0.434 | 0.416 · 0.425 | 0.394 · 0.395 | 0.342 · 0.356 | 0.587 · 0.612 |
| past use (`use/att`) | 0.433 · 0.433 | 0.423 · 0.426 | 0.413 · 0.415 | 0.400 · 0.396 | 0.607 · 0.616 |
| learned value (`learned/repo`) | 0.491 · 0.482 | 0.596 · 0.603 | 0.641 · 0.647 | 0.660 · 0.661 | 0.629 · 0.630 |
| **kind of step (`kind/all`), chosen** | 0.538 · 0.545 | 0.596 · 0.608 | 0.583 · 0.597 | 0.549 · 0.562 | 0.607 · 0.619 |
| solved attempts first (not judged) | 0.540 · 0.559 | 0.768 · 0.777 | 0.818 · 0.814 | 0.844 · 0.856 | 0.849 · 0.857 |

| P3-F at 1/4 kept, `kind/all` against random single steps | Qwen3 | gte |
|---|---|---|
| (a) recovers ≥ half of random forgetting's loss | yes (6.2 times the loss) | yes (14.5 times) |
| (b) Hit@5 above random | +0.189 [+0.175, +0.203] | +0.187 [+0.171, +0.203] |
| (c) not below random under L2 | +0.002 [−0.008, +0.011]: yes | −0.001 [−0.018, +0.013]: **no** |

![Hit@5 against the share of memories kept](../results/figures/c1_forgetting.png)

**What it shows.**
1. **Show one memory per task.** The gain holds on both models. Under L2 it is larger: 0.588 → 0.736 on Qwen3 and 0.610 →
   0.733 on gte. The price is depth: the fifth memory shown is at rank 14 at the median and rank 60 at the 95th percentile
   (gte: 11 and 47), so a compressed store must re-check more memories than for a plain top 5.
2. **Keeping edits and views of edited files does not find more relevant attempts.** It changes which step of them is shown.
   With a random quarter, a question finds a step of a relevant attempt for 0.605 of the questions (L2) and one that touches
   the file for 0.407 (L1). With `kind/all` these are 0.607 and 0.596: nearly every attempt that is found is shown by a step on
   the file. That is why Hit@5 rises above the full store's. L1 asks for a step that touches the file, and the policy keeps
   steps that touch files, so part of this gain is built into the label. Criterion (c) was written to catch this.
3. **The verdict rests on a difference of 0.0014 on one model,** far inside its interval. The rule was fixed in advance and
   asks for a value not below random, so the criterion is missed. As the protocol says, the store forgets single steps
   at random.
4. **Forgetting single steps at random costs little.** Keeping half costs 1.0 points of Hit@5 on Qwen3 and none on gte; a
   quarter 3.1 and 1.3; an eighth 6.0 and 4.2; a sixteenth 9.8 and 8.1. Forgetting whole attempts, as A4 did, costs 11.6 and
   9.8 points at a quarter.
5. **This shrinks Phase 1's margin.** A4 made the precise formats forget whole attempts. On the same 1,295 questions of A3,
   with single steps forgotten instead (C1's five seeds, exact search standing in for float16 and 8-bit):

   | RAM, share of fp32 | Phase 1's rule | 8-bit: whole attempts → single steps | float16: whole attempts → single steps |
   |---|---|---|---|
   | 1/32 | 0.417 · 0.419 | 0.259 · 0.261 → 0.385 · 0.396 | 0.198 · 0.208 → 0.351 · 0.360 |
   | 1/16 | 0.439 · 0.421 | 0.328 · 0.332 → 0.416 · 0.418 | 0.258 · 0.261 → 0.385 · 0.396 |
   | ⅛ | 0.439 · 0.421 | 0.385 · 0.378 → 0.429 · 0.427 | 0.328 · 0.333 → 0.416 · 0.418 |

   P1-G compared TurboQuant 3 bits without re-check at ⅛: +0.047 over 8-bit and +0.104 over float16 on Qwen3 become +0.003
   and +0.016 (gte: −0.002 and +0.006). P1-G stays met under the rule it was fixed with, but against formats that
   forget single steps it would not have been a clear win over 8-bit. The rule is still level or ahead in every cell but one
   (gte at ⅛, −0.006), and it never has to choose what to forget.

   On C1's 9,289 new questions the same margin has intervals (over repositories; `results/c1/margin.json`, computed after
   the fact by `tools/c1_margin.py`): keeping everything, which 1 bit does in 1/16 of fp32's RAM, minus a random share of
   single steps, Qwen3 · gte:

   | share kept | what keeps this share | Hit@5 (L1) | under L2 |
   |---|---|---|---|
   | 1/2 | 8-bit at ⅛ | +0.010 [+0.001, +0.019] · −0.000 [−0.008, +0.008] | −0.010 · −0.007 |
   | 1/4 | 8-bit at 1/16, float16 at ⅛ | +0.031 [+0.021, +0.041] · +0.013 [+0.002, +0.025] | −0.017 · −0.010 |
   | 1/8 | 8-bit at 1/32, float16 at 1/16 | +0.060 [+0.046, +0.075] · +0.042 [+0.029, +0.057] | −0.013 · +0.002 |
   | 1/16 | float16 at 1/32 | +0.098 [+0.079, +0.120] · +0.081 [+0.061, +0.103] | +0.009 · +0.033 |

   So compression's gain is real where RAM is tight (a quarter of the memories or fewer), and nothing at half. Under L2 the
   full store is slightly *below* a thinned one: its five places go to steps of fewer attempts. One memory per task
   addresses exactly that; C2 measures both together.
6. **Leads, not results.** At a quarter, some policies that were not chosen are above random under both labels on both models
   (`learned/repo` under L2: +0.023 and +0.009), and `kind/att` holds up better than `kind/all` at a sixteenth (0.632 · 0.642).
   They were seen only after the fact and need new questions to be tested.

**Checks.** On A3's questions, exact search and A4's random forgetting give A4's answers (1 of 15,000 differs). Replacing a
fold's memories, bug reports and questions by noise changes no keep order. A plain re-implementation gives the same 1,100 lists per
model. 2 groups span repositories, with 28,946 memories outside their question's repository: the case that crashed the first run
(P3 §1.9).

Limits: exact search (C2 tests the compressed store); one task family; whether an agent fixes more bugs with such a memory is
not measured. `task1` needs to know which memories belong to the same task.

## AgentMem C2 — one memory per task and forgetting, in the store (2026-12-31, Tesla T4 + its 2-core CPU, code e5967f41, protocol P3 §2)
**All 24 checks pass, and all six criteria are MET.** The real store, filled in 20 batches, asked C1's 10,750 new questions
(9,289 with a relevant memory) within the bug's repository. "One per task" is `search(distinct=True)`. Two results were
known from C1's exact search before the rules were written (protocol §2): that one per task helps, and that a full store is
ahead with the *plain* top 5. The equal-RAM comparison with one per task for every format was new.

**Equal RAM (C2-E).** Hit@5 with one memory per task everywhere. 8-bit and float16 are their best case: exact search over the
random single steps they have room for (mean of five draws). Margins: ours minus theirs, 95 % intervals over repositories.

| RAM, share of fp32 | | ours (1 bit) | 8-bit | margin | float16 | margin |
|---|---|---|---|---|---|---|
| **1/16** (judged) | Qwen3 | 0.472, keeps all | 0.436, keeps 1/4 | **+0.036 [+0.023, +0.048]** | 0.398, keeps 1/8 | **+0.074 [+0.059, +0.089]** |
| | gte | 0.465, keeps all | 0.439 | **+0.026 [+0.016, +0.036]** | 0.407 | **+0.058 [+0.044, +0.074]** |
| 1/32 | Qwen3 | 0.468, keeps 78 % | 0.398, keeps 1/8 | +0.071 [+0.057, +0.085] | 0.350, keeps 1/16 | +0.118 [+0.099, +0.139] |
| | gte | 0.469, keeps 77 % | 0.407 | +0.062 [+0.047, +0.077] | 0.361 | +0.108 [+0.088, +0.129] |
| 1/64 | Qwen3 | 0.442, keeps 37 % | 0.350, keeps 1/16 | +0.092 [+0.072, +0.110] | 0.293, keeps 1/32 | +0.149 [+0.126, +0.172] |
| | gte | 0.449, keeps 37 % | 0.361 | +0.089 [+0.067, +0.112] | 0.305 | +0.144 [+0.118, +0.171] |

![Hit@5 against the RAM budget](../results/figures/c2_equal_ram.png)

**Answers (C2-A).** The store with one per task against exact search with the same rule over the complete ranking:

| store | first re-check | Recall@5 Qwen3 · gte | Hit@5 Qwen3 (exact) | Hit@5 gte (exact) |
|---|---|---|---|---|
| 4 bits, all memories | 40 | 0.9984 · 0.9977 | 0.4724 (0.4722) | 0.4650 (0.4651) |
| 3 bits, all | 80 | 0.9993 · 0.9984 | 0.4722 (0.4722) | 0.4649 (0.4651) |
| 2 bits, all | 160 | 0.9996 · 0.9993 | 0.4723 (0.4722) | 0.4652 (0.4651) |
| 1 bit, all | 320 | 0.9999 · 0.9993 | 0.4722 (0.4722) | 0.4651 (0.4651) |
| 1 bit, had to forget at 1/32 | 320 | 1.0000 · 0.9995 | 0.4684 (0.4684) | 0.4686 (0.4685) |
| 1 bit, had to forget at 1/64 | 320 | 1.0000 · 0.9999 | 0.4417 (0.4417) | 0.4493 (0.4493) |

The first re-check was chosen on the 1,500 tuning questions, before the new ones were searched: the smallest with Recall@5 ≥ 0.995
for both models, within the repository and over the whole memory. It is four times the plain search's depth at every width,
and is now the library's default (`agentmem/rule.py`).

**Different tasks (C2-D).** One per task minus the plain top 5, 1 bit, all memories:

| what counts as useful | Qwen3 | gte |
|---|---|---|
| **L1** (judged): a step on the bug's file, from an attempt that solved its bug | +0.034 [+0.023, +0.045] | +0.031 [+0.019, +0.043] |
| L2: any step of such an attempt | +0.148 [+0.138, +0.159] | +0.124 [+0.113, +0.135] |
| L3: as L1, unsolved attempts too | −0.008 [−0.018, +0.002] | −0.014 [−0.027, −0.002] |

**Speed (C2-S).** Qwen3, one question at a time, median (95th percentile) in ms:

| | GPU, whole memory | GPU, repository | CPU, repository | CPU, whole memory (not judged) |
|---|---|---|---|---|
| 3 bits, one per task | 8.25 (8.65) | 8.32 (8.85) | 6.88 (33.97) | 341.7 (558.5) |
| 3 bits, plain | 8.16 (8.39) | 8.22 (8.59) | 5.21 (28.13) | 343.5 (562.3) |
| 1 bit, one per task | 6.90 (7.52) | 7.06 (7.70) | 4.56 (16.04) | 110.0 (127.3) |
| 1 bit, plain | 6.49 (6.76) | 6.63 (7.06) | 2.32 (8.84) | 123.0 (205.0) |

**Forgetting (C2-F).** Within its budget after each of the 20 adds, in both budgets and on both models, and holding exactly the
memories that a separate implementation of the rule expects. Filled in 20 batches or in one, the store ends with the same
memories and the same codes. An add that forgets rewrites the store on disk: 13–14 s with 481,473 memories left (Qwen3), 4–6 s with
227,254, against about 1 s for an ordinary one.

**Reliability (C2-R).** 20 of 20 `kill -9` recovered, all while the store was forgetting and all with unfinished files on disk. A
failure injected at every file operation of forgetting leaves the store as before or as after. A reopened store gives
identical answers, and a flipped byte in a task file is detected.

**What it shows.**
1. **At equal RAM, keeping everything at 1 bit now wins clearly,** although 8-bit and float16 forget in the way that costs them
   least. With one memory per task the margin over 8-bit is larger than with the plain top 5 (C1's exact search: +0.031 and
   +0.013). C1's weak spot is gone: under L2, where the full store was behind 8-bit by 0.017 and 0.010, it is now ahead by
   0.025 [+0.019, +0.031] and 0.027 [+0.019, +0.036].
2. **Compression costs no answers.** At every width and after forgetting, the store finds what exact search finds, to within
   0.0003 Hit@5.
3. **About a quarter of the memories can go for free** (asked after the fact, `results/c2/followup.json`). Keeping 78 % and
   77 % changes Hit@5 by −0.004 [−0.009, +0.002] and +0.004 [−0.004, +0.011]. Keeping 37 % costs 0.030 [0.020, 0.041] and 0.016
   [0.002, 0.030].
4. **The same answers in a quarter of 8-bit's RAM** (also after the fact). Ours in 1/64 of the RAM against 8-bit in 1/16: +0.005
   [−0.007, +0.017] and +0.010 [−0.003, +0.023], so no difference is shown.
5. **One per task is not better under every label.** If unsolved attempts count as useful too (L3), it is slightly behind the
   plain top 5. Whoever wants failed attempts as warnings gains nothing from it.

Limits. The other formats are represented by exact search, not by built stores. The new questions had been used in C1, so C2-D
is a confirmation in the store, not a second independent test. All 20 kills interrupted the same add, the 32nd, because
the restarted process never finished it before the next kill: the injected failures cover the other changes. Large repositories stay slow
on the CPU, and so does the whole memory. One task family, two embedding models, one GPU type; whether an agent then fixes
more bugs is not measured.
