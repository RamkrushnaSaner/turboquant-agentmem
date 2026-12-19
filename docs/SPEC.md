# TurboQuant — Paper Specification (source of truth)

Paper: A. Zandieh, M. Daliri, M. Hadian, V. Mirrokni,
"TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate",
arXiv:2504.19874v1 (28 Apr 2025), ICLR 2026. Only one arXiv version exists.
No official code has been released by the authors; this spec is extracted from the paper only.

Every implementation decision in this repository must trace back to a line in this
file or to an entry in `ASSUMPTIONS.md`. Nothing else is allowed.

---

## 1. Problem setting

- Quantizer `Q : R^d -> {0,1}^B`, `B = b·d` (b = average bits per coordinate),
  dequantizer `Q^{-1} : {0,1}^B -> R^d`. Q may be randomized.
- Distortion measures (expectation over the quantizer's randomness, worst-case input):
  - `D_mse  := E[ ||x - Q^{-1}(Q(x))||_2^2 ]`
  - `D_prod := E[ |<y, x> - <y, Q^{-1}(Q(x))>|^2 ]`
- Theorems are stated for unit-norm `x ∈ S^{d-1}`. For general data the paper stores
  the L2 norm "in floating-point precision" and rescales the dequantized vector.
- "Online / data-oblivious": applied instantly with no data-specific tuning or calibration.

## 2. Lemma 1 — coordinate distribution on the sphere

If `x` is uniform on `S^{d-1}`, every coordinate `x_j` has density on `[-1, 1]`

    f_X(x) = Γ(d/2) / ( √π · Γ((d-1)/2) ) · (1 - x²)^((d-3)/2)

and `f_X → N(0, 1/d)` as `d → ∞`. (Equivalently `x_j² ~ Beta(1/2, (d-1)/2)`.)
In high dimension distinct coordinates of `Πx` are nearly independent, which justifies
quantizing each coordinate with the same optimal scalar quantizer.

## 3. Algorithm 1 — TurboQuant_mse

Input: dimension d, bit-width b.

Global parameters (generated once, shared by all inputs):
1. Random rotation `Π ∈ R^{d×d}` — "apply QR decomposition on a random matrix with i.i.d Normal entries".
2. Codebook `c_1 ≤ … ≤ c_{2^b}` in `[-1, 1]` solving the continuous 1-D k-means problem

       C(f_X, b) := min_{-1≤c_1≤…≤c_{2^b}≤1} Σ_i ∫_{(c_{i-1}+c_i)/2}^{(c_i+c_{i+1})/2} |x - c_i|² f_X(x) dx

   solved with the (Max-)Lloyd algorithm.

Quant_mse(x):   `y = Π x`;  `idx_j = argmin_k |y_j - c_k|` for every j  → b-bit integers
DeQuant_mse(idx): `ỹ_j = c_{idx_j}`;  `x̃ = Πᵀ ỹ`

Reported constants:
- b = 1 centroids `{±√(2/(π d))}` (for large d); b = 2 centroids `{±0.453/√d, ±1.51/√d}`.
- `C(f_X, b) ≈ 0.36/d, 0.117/d, 0.03/d, 0.009/d` for b = 1, 2, 3, 4.
- b > 4: Panter–Dite high-resolution formula
  `C(f_X, b) ≤ (1/12)(∫ f_X^{1/3})³ · 4^{-b} = (√3 π / (2d)) · 4^{-b}`.

**Theorem 1.** For any `x ∈ S^{d-1}` and any b:
`D_mse ≤ (√3 π / 2) · 4^{-b}`, with `D_mse ≈ 0.36, 0.117, 0.03, 0.009` for b = 1, 2, 3, 4.
(`D_mse = d · C(f_X, b)`.)

Entropy remark: indices could be entropy-coded with `p_ℓ = ∫_{cell ℓ} f_X`; at b = 4 the
entropy is ≈ 3.8 bits (≈ 5 % saving). The authors do NOT use entropy coding.

## 4. QJL — Definition 1 and Lemma 4

`Q_qjl(x) = sign(S x)`, `S ∈ R^{d×d}`, `S_ij ~ N(0,1)` i.i.d.
`Q_qjl^{-1}(z) = (√(π/2) / d) · Sᵀ z`, `z ∈ {-1,+1}^d`.

**Lemma 4.** For unit-norm x and any y:
- `E[ <y, Q_qjl^{-1}(Q_qjl(x))> ] = <y, x>` (unbiased);
- `Var( <y, Q_qjl^{-1}(Q_qjl(x))> ) ≤ (π / (2d)) · ||y||²`.

## 5. Algorithm 2 — TurboQuant_prod

Global parameters: a TurboQuant_mse instance with bit-width **b − 1**; `S ∈ R^{d×d}`, `S_ij ~ N(0,1)`.

Quant_prod(x):
    idx ← Quant_mse(x)
    r   ← x − DeQuant_mse(idx)          (residual)
    qjl ← sign(S r)
    output (idx, qjl, ||r||₂)

DeQuant_prod(idx, qjl, γ):
    x̃_mse ← DeQuant_mse(idx)
    x̃_qjl ← (√(π/2) / d) · γ · Sᵀ qjl
    output x̃_mse + x̃_qjl

(b = 1 ⇒ the MSE stage has 0 bits, i.e. a single centroid; the method reduces to QJL.)

**Theorem 2.** For any `x ∈ S^{d-1}`, any y:
- `E[<y, x̃>] = <y, x>` (unbiased);
- `D_prod ≤ (√3 π² ||y||² / d) · 4^{-b}`, with `D_prod ≈ 1.57/d, 0.56/d, 0.18/d, 0.047/d`
  (times `||y||²`) for b = 1, 2, 3, 4.

## 6. Theorem 3 — lower bounds

For any randomized quantizer of the unit sphere with b·d bits there exist hard unit inputs with
`D_mse ≥ 4^{-b}` and a unit y with `D_prod ≥ (||y||²/d) · 4^{-b}`.
TurboQuant's MSE upper bound is within `√3π/2 ≈ 2.7` of this; at b = 1 the gap is ≈ 1.45.

## 7. Experiments (Section 4)

Hardware used by the authors: single NVIDIA A100.

### 4.1 Empirical validation
- DBpedia Entities, OpenAI3 embeddings, d = 1536; 100,000 random training vectors, 1,000 queries.
- Fig. 1: histograms of inner-product estimation error, TurboQuant_prod vs TurboQuant_mse.
- Fig. 2 (b = 2): error variance vs average inner product — constant for prod;
  mse bias grows with the average inner product.
- Fig. 3: (a) inner-product error and (b) MSE vs bit-width, with theoretical upper and lower bounds.
  prod is better at low bit-widths for inner products; mse improves with bit-width.

### 4.2 Needle-In-A-Haystack
- Llama-3.1-8B-Instruct, documents 4k–104k tokens, "recall score"; baselines (PolarQuant, SnapKV, PyramidKV,
  KIVI) at a memory compression ratio of 0.25. Fig. 4 caption: TurboQuant, more than 4× quantized, matches the
  uncompressed baseline.
- Scores: Full 0.997, TurboQuant 0.997, PolarQuant 0.995, KIVI 0.981, PyramidKV 0.895, SnapKV 0.858.
- Setting not given in the paper. The PolarQuant paper (same authors, same baselines and scores) says it follows
  "the same setting from Fu et al." (needle test from Kamradt), "recall score by comparing the hidden sentence",
  baselines from MInference. Fu et al.'s public code: needle "The best thing to do in San Francisco is eat a sandwich
  and sit in Dolores Park on a sunny day.", question "What is the best thing to do in San Francisco?", Paul Graham
  essays as the haystack, 200-token buffer, insertion at the previous '.' token, 10 depths 0–100 %, ≤ 50 new tokens,
  score = ROUGE-1 F-measure ×10 (Stage 8a: A26).

### 4.3 LongBench (text: LongBench-E; table caption: LongBench-V1)
- Models: Llama-3.1-8B-Instruct and Ministral-7B-Instruct. Baselines KIVI and PolarQuant, which leave generated
  tokens unquantized; TurboQuant quantizes during streaming generation too.
- 2.5-bit and 3.5-bit configurations: channels split into outlier / non-outlier sets with two
  independent TurboQuant instances (2.5-bit: "32 outlier channels at 3 bits, remaining 96 at 2 bits"), following
  prior work [51] RotateKV and [63] QJL. QJL identifies outlier channels "during the prompt phase", sorted "by their
  average magnitude over tokens", and quantizes them with "an independent instance … with a lower compression rate";
  no top-k rule is given (A14). The 3.5-bit setting uses "a different ratio" (A13).
- Table 1 (SingleQA, MultiQA, Summarization, Few-shot, Synthetic, Code, Average):

| Model | Method | KV bits | SQA | MQA | Sum | FS | Syn | Code | Avg |
|---|---|---|---|---|---|---|---|---|---|
| Llama-3.1-8B-Instruct | Full cache | 16 | 45.29 | 45.16 | 26.55 | 68.38 | 59.54 | 46.28 | 50.06 |
| | KIVI | 3 | 43.38 | 37.99 | 27.16 | 68.38 | 59.50 | 44.68 | 48.50 |
| | KIVI | 5 | 45.04 | 45.70 | 26.47 | 68.57 | 59.55 | 46.41 | 50.16 |
| | PolarQuant | 3.9 | 45.18 | 44.48 | 26.23 | 68.25 | 60.07 | 45.24 | 49.78 |
| | TurboQuant | 2.5 | 44.16 | 44.96 | 24.80 | 68.01 | 59.65 | 45.76 | 49.44 |
| | TurboQuant | 3.5 | 45.01 | 45.31 | 26.00 | 68.63 | 59.95 | 46.17 | 50.06 |
| Ministral-7B-Instruct | Full cache | 16 | 47.53 | 49.06 | 26.09 | 66.83 | 53.50 | 47.90 | 49.89 |
| | TurboQuant | 2.5 | 48.38 | 49.22 | 24.91 | 66.69 | 53.17 | 46.83 | 49.62 |

### 4.4 Nearest-neighbour search
- Datasets: DBpedia Entities with OpenAI3 embeddings at d = 1536 and 3072, and "the standard GloVe
  embeddings" at d = 200 (Fig. 5). 100,000 points randomly sampled from each dataset form the training
  set, used "for both training and evaluation" (PQ trains its codebooks on it). Queries: 1,000 distinct
  entries where no query set exists (sampling procedure not stated); GloVe: its pre-existing 10,000 queries.
- Metric: Recall@1@k — "how often the true top inner-product result appears among the top-k
  approximate results". Vector normalisation: not mentioned. TurboQuant variant: not stated.
- Baselines: Product Quantization with k-means codebooks, parameters tuned to the same bit allocation;
  AVX2 in-register lookup tables; LUT16 lost too much quality, so LUT256 (256 codewords) is used;
  "at 2 bits PQ groups 4 coordinates per lookup, at 4 bits 2" (so the recall plots are at 2 and 4 bits).
  The authors note PQ's advantage of training and evaluating on the same data. RabitQ: no vectorised
  implementation, CPU only; its extra overheads are not counted in the bit-ratio comparison.
- Fig. 5 caption: "Recall comparison on different datasets with different embedding dimensions";
  panels (a) GloVe d = 200, (b) OpenAI3 d = 1536, (c) OpenAI3 d = 3072. Claim: TurboQuant consistently
  outperforms PQ and RabitQ in recall.
- Table 2: "Quantization time (in seconds) for different approaches across various dimensions using
  4-bit quantization" (number of vectors, what is timed and hardware not stated; §4: one A100 GPU):
  d=200: PQ 37.04, RabitQ 597.25, TurboQuant 0.0007; d=1536: 239.75 / 2267.59 / 0.0013;
  d=3072: 494.42 / 3957.19 / 0.0021.

## 8. Derived results and observations (ours — not stated in the paper)

These follow from the paper's definitions; they are proven or measured here and used in tests.
They never replace a paper statement.

**D1 — exact inner-product shrinkage of TurboQuant_mse.** For unit x and any y,
`E[<y, x̃>] = (1 − D_mse) · <y, x>` and `E||x̃||² = 1 − D_mse`, with `D_mse = d·C(f_X, b)`.
*Proof.* Π is Haar, so for any orthogonal U with Ux = x, ΠUᵀ is also Haar and maps x to the same
point; hence E[x̃] = U·E[x̃] for all such U, which forces E[x̃] = αx. Then
α = E<x̃, x> = E<q(Πx), Πx> = d·E[X q(X)] = d·E[q(X)²] (centroid condition) = d(1/d − C) = 1 − D_mse.
At b = 1 and large d this is 2/π, the bias the paper states in §3.2; the paper shows the
decrease with b only empirically. Tested in `test_stage2_quant_mse.py::test_inner_product_bias_identity`.

**D4 — exact inner-product error for any fixed pair (used for §4.1 on real data).** For unit x, y with
cos = <x, y>, residual r = x − x̃ of Algorithm 1 at b′ bits, D = D_mse(b′) and V = Var<u, u − q(u)>
for u uniform on the sphere (q = the coordinate quantizer):
`E<y, r> = D·cos` and `E<y, r>² = g(cos²) := cos²·(D² + V) + (1 − cos²)·(D − D² − V)/(d − 1)`.
Hence TurboQuant_mse at b bits has `E[err] = −D_mse(b)·cos` and `E[err²] = g` (b′ = b), and TurboQuant_prod
has `E[err] = 0` and `d·E[err²] = (π/2)·D − g` (b′ = b − 1, via D3). For y independent of x, E[cos²] = 1/d
and g = D/d, which recovers the D3 corollary. Non-unit vectors: divide the error by ‖x‖‖y‖.
*Proof.* (Πx, Πy) is a uniformly random pair with the given angle: u = Πx is uniform and Πy = cos·u +
sin·w with w uniform on the unit sphere of u⊥, independent of everything else given u. Then
<Πy, r′> = cos·<u, r′> + sin·<w, r′> with r′ = u − q(u); E<u, r′> = d·E[X(X − q(X))] = D (centroid
condition), Var<u, r′> = V, E_w<w, r′> = 0 and E_w<w, r′>² = (‖r′‖² − <u, r′>²)/(d − 1). V has no closed
form here (coordinates of u are dependent); it is computed by Monte Carlo — at d = 1536 its share of the
total is about 10⁻⁵. Verified directly over 40,000 Haar rotations at d = 12 (|z| < 1; dropping V or using
the random-y formula gives |z| up to 72 and 372): `test_stage6_section41.py::test_d4_brute_force_over_haar_rotations`.

**O1 — Theorem 1 is an expectation over Π.** For one fixed input and one fixed Π, the realised
squared error fluctuates around d·C. Measured at d = 128 (single input e₁): relative SD
0.08, 0.13, 0.18, 0.23 for b = 1…4. Averages over many diverse inputs, or over many quantizers,
match d·C closely (Stage 2 report). Relevant for Stage 8, where each layer uses one fixed Π.

**D2 — exact QJL variance.** For unit x and any y, with S ~ N(0,1)^{d×d}:
`Var <y, Q_qjl^{-1}(Q_qjl(x))> = ((π/2)||y||² − <y,x>²) / d`, which is ≤ the Lemma 4 bound `(π/(2d))||y||²`
(equality iff <y,x> = 0). *Proof.* The estimate is the mean of d i.i.d. terms
Z_i = √(π/2)(s_iᵀy)·sign(s_iᵀx); E[Z_i] = <y,x> (Lemma 4) and E[Z_i²] = (π/2)E[(s_iᵀy)²] = (π/2)||y||²
because sign² = 1. Tested in `test_stage3_qjl.py::test_lemma4_variance_exact_and_bound`.

**D3 — exact inner-product distortion of TurboQuant_prod.** For unit x and any y:
`D_prod = [ (π/2)·||y||²·D_mse(b−1) − E<y, r>² ] / d`, where r is the MSE-stage residual.
For y uniform on the sphere and independent of x: `d·D_prod = (π/2 − 1/d)·D_mse(b−1)`.
*Proof.* Conditional on Π (so on r), Lemma 4 / D2 applied to r/γ and rescaled by γ = ||r|| give
E_S<y, x̃> = <y, x> and Var_S = (γ²(π/2)||y||² − <y, r>²)/d; take the expectation over Π
(E γ² = D_mse(b−1)). b = 1 recovers D2. Measured within 0.4 % at d = 1536 (72 quantizers).
Per-quantizer spread of D_prod: about 3 % (one Π, one S, many inputs).

**O2 — which variant estimates inner products better?** TurboQuant_mse has error
≈ Var + (D_mse(b)·<y,x>)²: tiny when <y,x> ≈ 0, growing with <y,x> because of its bias (D1).
TurboQuant_prod's error is ≈ (π/2)·D_mse(b−1)/d, flat in <y,x>. Which is smaller therefore depends on
d, b and how large the inner products are (measured, single quantizer, d·E err²):
d = 128, b = 2: mse 0.10 → 1.53, prod 0.56 → 0.47 as <y,x> goes 0 → 0.9;
d = 1536, b = 2: mse 0.10 → 17.2, prod 0.58 → 0.49. This is consistent with the paper's statements
(§4.1: prod better at low bit-widths for inner products; mse improves with b; Fig. 2), whose
experiments use real embeddings with large query–key inner products. Stage 6 measures it on DBpedia.

**O3 — what the stored bits really are (measured after packing, Stage 5).** The paper's rate is
B = b·d bits for the indices; for non-unit data it also stores floats (||x||; and γ for Algorithm 2).
At d = 128 with float16 floats: TurboQuant_mse 4.125 bits/coordinate (3.88× smaller than FP16),
TurboQuant_prod 4.25 (3.76×); at b = 2: 2.125 (7.53×) and 2.25 (7.11×). Measured bytes equal the
formula exactly. Entropy coding (the paper's remark, unused): Huffman would save 4.5 % at b = 4, d = 128.
Gap to the Theorem 3 lower bound: 1.453 (b = 1, the paper's ≈ 1.45), rising to 2.634 at b = 6 (< √3π/2).

**Q1 — the paper's TurboQuant timing (Table 2) cannot be 100,000 synchronised dense rotations on an A100.**
Algorithm 1 multiplies every vector by a dense d×d matrix: 2·n·d² FLOPs for the rotation alone. For the
100,000-vector training set that is 8 GFLOP (d = 200), 472 GFLOP (d = 1536) and 1,887 GFLOP (d = 3072).
Done in 0.0007 / 0.0013 / 0.0021 s it would take ≈ 11 / 363 / 899 TFLOP/s. The A100 datasheet peaks
(dense) are FP32 19.5, TF32 156, FP16/BF16 312 TFLOP/s, so the d = 1536 and d = 3072 values exceed even
the FP16 tensor-core peak (by 1.2× and 2.9×). Hence the table must time fewer vectors, a different
operation, or launches without GPU synchronisation — the paper does not say which. This does not
affect the algorithm. On the T4 our synchronised times grow ~d², as O(d²) predicts (Stage 2: 140 ms →
546 ms for 100k vectors from d = 1536 to 3072). Stage 7 measured synchronised T4 times for the database
and the rotation-only throughput (2.1 / 3.5 / 3.9 TFLOP/s at d = 200 / 1536 / 3072). Its TurboQuant block time also
contained the one-time construction of the quantizer (a float64 QR of a d×d matrix on the CPU: ≈ 0.3 s at d = 1536,
≈ 1.5 s at d = 3072 on a 2-core CPU), which does not depend on the data; Stage 7b reports setup, quantize and
quantize + pack separately.

**D5 — a shared offset amplifies the error relative to what distinguishes the vectors (Stage 8a2).** For vectors
x_1 … x_n (one layer and KV head of a cache) with mean μ, let v = (1/n) Σ‖x_t − μ‖² and ρ = ‖μ‖² / ((1/n) Σ‖x_t‖²).
Because Σ(x_t − μ) = 0, Σ‖x_t‖² = n(‖μ‖² + v) exactly, so Theorem 1 gives
`E Σ‖x_t − x̃_t‖² = D·n(‖μ‖² + v)` and, relative to the token-varying energy n·v, `D / (1 − ρ)`.
Quantizing x_t − μ instead (extension A28, μ stored) gives exactly D. *Why it matters for attention (motivation,
tested by experiment, not a theorem):* adding the same vector c to every key adds ⟨q, c⟩ to every logit, which softmax
ignores, so what lets attention single out a token is x_t − μ; the quantization noise, however, scales with the whole
‖x_t‖. RoPE rotates a constant pre-RoPE bias by a position-dependent angle, so only its slowly rotating channels stay
constant across tokens; the post-RoPE mean μ captures that part. With ρ = 0.9 a 4-bit quantizer (D = 0.0093 at
d = 128) is, for this purpose, as noisy as one with D ≈ 0.093 — between the 3-bit (0.034) and 2-bit (0.116) values.
Tested: `test_stage8a2_diagnosis.py` (the identity over 20 quantizers; a stand-in model with a planted key bias, ×36 at
ρ ≈ 0.97; a toy attention problem where the offset alone makes 4-bit keys lose the needle and centring restores it).
Measured in Stage 8a2: 4-bit key error ÷ token-varying energy 0.051 (Qwen2.5-3B) and 0.056 (Qwen3-1.7B) = 5.5–6 × D; with the mean removed 0.0093 and 0.0094 = D.

## 9. Errata / inconsistencies found in the paper

| ID | Location | Issue | Handling |
|---|---|---|---|
| E1 | §4.3 | "(32×3 + 96×2)/128 = 2.5" — the expression equals 2.25 | Run both 32/96 (as described) and a split that truly averages 2.5; report both (A12) |
| E2 | §1.3 | limit written as N(1, 1/d); Lemma 1 says N(0, 1/d) | Use N(0, 1/d) (Lemma 1) |
| E3 | §4.3 | text says LongBench-E, Table 1 caption says LongBench-V1 | Use LongBench-E as stated in the text; flag (A18) |
| E4 | §1 Thm 1 | Theorem quotes 0.03 for b=3; exact value is 0.0340 at d=128, 0.0345 as d→∞ | Rounding only; tests use the paper's printed precision |
| E5 | Thm 2 | D_prod ≈ 1.57, 0.56, 0.18, 0.047 (÷d) equal (π/2) × the ROUNDED D_mse values 1, 0.36, 0.117, 0.03, truncated. Exact (d→∞): 1.571, 0.571, 0.184, 0.054 — the b=4 value differs by 15 % | Tests check both the paper's derivation and the exact values; all exact values are below the Theorem 2 bound |
