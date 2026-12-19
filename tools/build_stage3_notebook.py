"""Generate notebooks/Stage_03_QJL.ipynb from the tested project files.
Usage: python build_stage3_notebook.py <project_dir> [--local]
"""
import sys

from nbtools import NotebookBuilder

nb = NotebookBuilder(sys.argv[1], "--local" in sys.argv)

nb.md(r"""
# TurboQuant · Stage 3 — QJL (Definition 1, Lemma 4)
**Paper:** arXiv:2504.19874, Definition 1 and Lemma 4. QJL is the 1-bit stage that Algorithm 2 (Stage 4) applies to the residual of Algorithm 1 to remove the inner-product bias measured in Stage 2.

| | Paper | This stage |
|---|---|---|
| Quantize | $Q_{qjl}(x)=\mathrm{sign}(Sx)$, $S\in\mathbb R^{d\times d}$, $S_{ij}\sim\mathcal N(0,1)$ | `QJL.quant_signs` |
| Dequantize | $Q^{-1}_{qjl}(z)=\frac{\sqrt{\pi/2}}{d}S^\top z$ | `QJL.dequant_signs` |
| Guarantee | Lemma 4 (unit $x$): $\mathbb E\langle y,\tilde x\rangle=\langle y,x\rangle$, $\mathrm{Var}\le\frac{\pi}{2d}\|y\|^2$ | tested over thousands of independent $S$ |

**Gate:** every test from Stages 1–3 passes on the T4 (**165 passed, 0 skipped**), and the report prints `ALL CHECKS PASS`.
""")
nb.environment()
nb.require_previous(["turboquant/quant_mse.py", "tests/test_stage2_quant_mse.py", "experiments/plotting.py"], "Stage 2")

nb.md(r"""
## 1 · Updated project documents
* `SPEC.md` §8 gains:
  * **D2** (proven): the exact QJL variance $\big(\tfrac\pi2\|y\|^2-\langle y,x\rangle^2\big)/d$ — equal to the Lemma 4 bound only when $\langle y,x\rangle=0$.
  * **Q1** (open question): the paper's timing table grows ~linearly in $d$, but Algorithm 1's dense rotation costs $O(d^2)$ — your T4 Stage 2 timings show exactly the $O(d^2)$ growth. Examined in Stage 7; the algorithm is not changed.
* `ASSUMPTIONS.md`: A3 (S from its own seed stream), A7 (sign(0) = +1), A12q (m = d always; `m` exists only as an extension point), L3 updated with your T4 timings.
""")
for rel in ("README.md", "docs/SPEC.md", "docs/ASSUMPTIONS.md", "docs/ROADMAP.md"):
    nb.writefile(rel)

nb.md(r"""
## 2 · QJL — `qjl.py`
* **S is standard Gaussian, square, unscaled** — exactly Definition 1. Generated in float64 on CPU from the seed stream `("qjl", "S")`, independent of the rotation's stream (A3), then cast to float32 on the GPU.
* **Why the details matter** (both are bugs in the original course notebook, and both are tested):
  * the factor $\sqrt{\pi/2}$: for Gaussian $g$, $\mathbb E[g\,\mathrm{sign}(g)]=\sqrt{2/\pi}$, so sign bits shrink every estimate by $\sqrt{2/\pi}\approx0.80$ unless it is undone;
  * Gaussian, not ±1, entries: with ±1 entries and a sparse input ($x=e_1$) the estimate is biased by $\sqrt{\pi/2}\approx1.25$.
* **Two interfaces:** `quant_signs`/`dequant_signs` are Definition 1 exactly. `quant`/`dequant` carry the norm $\gamma$ next to the signs — the form Algorithm 2 stores for the residual: $\tilde x_{qjl}=\frac{\sqrt{\pi/2}}{d}\gamma S^\top z$.
* **Asymmetric estimator** `inner_products`: the query is never quantized; $\langle q,\tilde x\rangle=\frac{\sqrt{\pi/2}}{d}\gamma\langle Sq,z\rangle$ — project each query once, then a dot product with stored signs.
""")
nb.writefile("turboquant/qjl.py")
nb.writefile("turboquant/__init__.py")

nb.md(r"""
## 3 · Verification tests (Stage 3 gate) — plus all Stage 1–2 tests
| Group | What is checked |
|---|---|
| Definition 1 | S entries are N(0,1) (KS test); exact formulas vs float64 reference; int8 signs in {−1,+1}; sign(0)=+1; scale invariance; norm-carrying form; S independent of Π |
| Lemma 4 | unbiased for d ∈ {16,128}, ⟨y,x⟩ ∈ {0,0.6/0.7,1} over 4,000 independent S; variance equals D2 and never exceeds the bound; sparse worst case $e_1$ |
| Why the details matter | dropping √(π/2) gives 0.80× ; ±1 entries give 1.25× on $e_1$ |
| Concentration | error SD halves when d grows 4× (1/√d) |
| Numerics | float32 vs float64 signs; CPU = GPU; chunked = unchunked; estimator helper = explicit dequantization; bit accounting |
""")
nb.writefile("tests/test_stage3_qjl.py")
nb.run_all_tests(3)

nb.md(r"""
## 4 · Verification report
Every Lemma 4 check at d = 16 / 128 / 1536, the two "why" demonstrations, the 1/√d check, and T4 throughput (sign quantization of 100k vectors and scoring 64 queries against them). Two figures: the error histogram with and without √(π/2), and the measured variance against D2 and the Lemma 4 bound.
""")
nb.writefile("experiments/stage3_report.py")
nb.run_report("experiments.stage3_report", ["stage3_qjl_error.png", "stage3_qjl_variance.png"], "Stage 4")

nb.md(r"""
## 5 · Gate checklist
- [ ] Section 3 prints `GATE PASSED` with **165 passed, 0 skipped**
- [ ] Section 4 prints `ALL CHECKS PASS`, header says **on cuda** and **GPU: Tesla T4**
- [ ] Figure 1: the blue histogram is centred on 0 and follows the black curve; the orange one is shifted left
- [ ] Figure 2: the measured points follow the grey curve within their error bars, and the curve stays under the dashed bound

Send the test summary line (e.g. `165 passed in …`) and the full report output. Next: **Stage 4 — Algorithm 2 (TurboQuant_prod), Theorem 2**.
""")
nb.save("Stage_03_QJL.ipynb")
