"""Generate notebooks/Stage_02_TurboQuant_MSE.ipynb from the tested project files.
Usage: python build_stage2_notebook.py <project_dir> [--local]
"""
import sys

from nbtools import NotebookBuilder

nb = NotebookBuilder(sys.argv[1], "--local" in sys.argv)

nb.md(r"""
# TurboQuant · Stage 2 — Algorithm 1 (TurboQuant_mse)
**Paper:** arXiv:2504.19874, Algorithm 1 and Theorem 1. Builds on Stage 1 (codebook, rotation), which must already be in your project folder.

| | Paper | This stage |
|---|---|---|
| Quantize | $y=\Pi x$, $\;idx_j=\arg\min_k |y_j-c_k|$ | `TurboQuantMSE.quant_unit` |
| Dequantize | $\tilde y_j=c_{idx_j}$, $\;\tilde x=\Pi^\top\tilde y$ | `TurboQuantMSE.dequant_unit` |
| General vectors | store $\|x\|_2$ in floating point, rescale | `quant` / `dequant` |
| Guarantee | Theorem 1: $D_{mse}\le\frac{\sqrt3\pi}{2}4^{-b}$, ≈ 0.36, 0.117, 0.03, 0.009 | tested on random **and** fixed worst-case inputs |

**Gate:** every test from Stages 1 and 2 passes on the T4 (**139 passed, 0 skipped**), and the report prints `ALL CHECKS PASS`.
""")
nb.environment()
nb.require_previous(["turboquant/codebook.py", "turboquant/rotation.py", "tests/test_stage1_codebook.py"], "Stage 1")

nb.md(r"""
## 1 · Updated project documents
* `SPEC.md` gains §8 *Derived results and observations* — kept separate from what the paper says:
  * **D1** (proven): $\mathbb E\langle y,\tilde x\rangle=(1-D_{mse})\langle y,x\rangle$ for unit $x$. At $b=1$, large $d$ this is the paper's $2/\pi$ bias (§3.2); the paper shows the decrease with $b$ only empirically.
  * **O1** (measured): Theorem 1 is an expectation over Π. For one input and one Π the error fluctuates (relative SD 8–23 % at d = 128).
* `ASSUMPTIONS.md`: A2, A4 (float32 norms by default), A5, A6, A10 now implemented and tested.
""")
for rel in ("README.md", "docs/SPEC.md", "docs/ASSUMPTIONS.md", "docs/ROADMAP.md"):
    nb.writefile(rel)

nb.md(r"""
## 2 · Algorithm 1 — `quant_mse.py`
* **Global parameters (A2):** Π and the codebook are created once per instance from the seed and reused for every vector. The codebook comes from Stage 1's exact solver and is shared across instances with the same $(d,b)$.
* **Argmin (A6):** because the centroids are sorted, $\arg\min_k|y_j-c_k|$ equals the cell found by `torch.bucketize` against the midpoints — one vectorised GPU call. A test compares it with brute-force argmin.
* **Norms (A4, A5):** `quant` stores $\|x\|$ (float32 by default, float16 optional) and quantizes $x/\|x\|$; the zero vector decodes to exactly zero.
* **T4 data path (A10):** float32 throughout; rows are processed in chunks of ≤ 16 M values so 100k × 3072 inputs fit comfortably in 16 GB. The float32 path changes 4 indices in 10 million relative to float64.
* **`inner_products`:** $\langle q,\Pi^\top\tilde y\rangle=\langle\Pi q,\tilde y\rangle$, so each query is rotated once instead of de-rotating every stored vector — the form later stages use for attention and search.
* **Storage:** `bits_per_coordinate()` = $b + 32/d$ with float32 norms (bit-packing comes in Stage 5).
""")
nb.writefile("turboquant/quant_mse.py")
nb.writefile("turboquant/__init__.py")

nb.md(r"""
## 3 · Verification tests (Stage 2 gate) — and all Stage 1 tests again
| Group | What is checked |
|---|---|
| Structure | shapes, `uint8` indices in $[0,2^b)$; Π fixed per instance; bucketize = brute-force argmin; ties go to the lower cell; $b=0$ decodes to 0 |
| Theorem 1, random inputs | measured $D_{mse}$ = $d\cdot C(f_X,b)$ within 4 standard errors, between the Theorem 3 lower and Theorem 1 upper bound; d = 64, 128, 1536; b = 1–4 |
| Theorem 1, worst-case inputs | fixed $e_1$, outlier, constant and alternating vectors averaged over 1,500 independent quantizers |
| Paper values | d = 1536 (the paper's dimension) matches 0.36 / 0.117 / 0.03 / 0.009 at the paper's printed precision |
| Data-oblivious | KV-like inputs with huge channels: same expected error, no calibration |
| Inner-product bias | D1 identity for b = 1–4; the paper's $2/\pi$ at b = 1 |
| Numerics | norms over 8 orders of magnitude; zero vector; fp16 input; float32 vs float64; CPU vs GPU; chunked vs unchunked; `inner_products` vs explicit dequantization |
""")
nb.writefile("tests/test_stage2_quant_mse.py")
nb.run_all_tests(2)

nb.md(r"""
## 4 · Verification report
Measured vs predicted vs paper for every check, the single-instance fluctuation (O1), T4 throughput for 100k vectors at d = 128 / 1536 / 3072 (informational: the paper timed an A100, ASSUMPTIONS L3), and two figures — measured MSE inside the Theorem 1/3 bounds, and the inner-product shrinkage that motivates Algorithm 2 (cf. paper Fig. 2b).
""")
nb.writefile("experiments/plotting.py")
nb.writefile("experiments/stage2_report.py")
nb.run_report("experiments.stage2_report", ["stage2_theorem1.png", "stage2_inner_product_bias.png"], "Stage 3")

nb.md(r"""
## 5 · Gate checklist
- [ ] Section 3 prints `GATE PASSED` with **139 passed, 0 skipped**
- [ ] Section 4 prints `ALL CHECKS PASS`
- [ ] Figure 1: blue and yellow markers sit on the grey $d\cdot C$ line, between the dashed and dotted bounds
- [ ] Figure 2: each colour's markers follow its dashed line; b = 1 has slope ≈ 0.64 (≈ 2/π)

Share the test summary line and the report output. Next: **Stage 3 — QJL (Definition 1, Lemma 4)**.
""")
nb.save("Stage_02_TurboQuant_MSE.ipynb")
