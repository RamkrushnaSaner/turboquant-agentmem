"""Generate notebooks/Stage_04_TurboQuant_Prod.ipynb from the tested project files.
Usage: python build_stage4_notebook.py <project_dir> [--local]
"""
import sys

from nbtools import NotebookBuilder

nb = NotebookBuilder(sys.argv[1], "--local" in sys.argv)

nb.md(r"""
# TurboQuant · Stage 4 — Algorithm 2 (TurboQuant_prod), Theorem 2
**Paper:** arXiv:2504.19874, Algorithm 2 and Theorem 2. Combines Stage 2 (TurboQuant_mse) and Stage 3 (QJL), both already verified on your T4.

| | Paper | This stage |
|---|---|---|
| Setup | TurboQuant_mse with $b-1$ bits; $S\in\mathbb R^{d\times d}$, $S_{ij}\sim\mathcal N(0,1)$ | independent seed streams for Π and S (A3) |
| Quantize | $idx\leftarrow Quant_{mse}(x)$, $r\leftarrow x-DeQuant_{mse}(idx)$, $qjl\leftarrow\mathrm{sign}(Sr)$, output $(idx,qjl,\|r\|)$ | `TurboQuantProd.quant_unit` |
| Dequantize | $\tilde x_{mse}+\frac{\sqrt{\pi/2}}{d}\gamma S^\top qjl$ | `TurboQuantProd.dequant_unit` |
| Theorem 2 | $\mathbb E\langle y,\tilde x\rangle=\langle y,x\rangle$; $D_{prod}\le\frac{\sqrt3\pi^2\|y\|^2}{d}4^{-b}$; ≈ 1.57, 0.56, 0.18, 0.047 (÷d) | tested over thousands of independent quantizers |

**Gate:** all tests from Stages 1–4 pass on the T4 (**197 passed, 0 skipped**) and the report prints `ALL CHECKS PASS`. The report now prints the test summary line itself, so its output alone is the full gate record.
""")
nb.environment()
nb.require_previous(["turboquant/qjl.py", "tests/test_stage3_qjl.py"], "Stage 3")

nb.md(r"""
## 1 · Updated project documents
* `SPEC.md` §8 gains:
  * **D3** (proven): $D_{prod}=\big[\tfrac\pi2\|y\|^2D_{mse}(b-1)-\mathbb E\langle y,r\rangle^2\big]/d$; for a random direction $y$: $d\cdot D_{prod}=(\tfrac\pi2-\tfrac1d)D_{mse}(b-1)$. Confirmed within 0.4 % over 72 quantizers at d = 1536.
  * **O2** (measured): TurboQuant_mse is more accurate when $\langle y,x\rangle\approx0$; TurboQuant_prod wins once inner products are large, and the crossover moves lower as $d$ grows — consistent with the paper's §4.1 statements.
* §9 gains **E5**: the paper's $D_{prod}$ values are $\tfrac\pi2\times$ its own *rounded* $D_{mse}$ values, truncated. Exact values are 1.571, 0.571, 0.184, 0.054 (the b = 4 value differs by 15 %); all are below the Theorem 2 bound.
""")
for rel in ("README.md", "docs/SPEC.md", "docs/ASSUMPTIONS.md", "docs/ROADMAP.md"):
    nb.writefile(rel)

nb.md(r"""
## 2 · Algorithm 2 — `quant_prod.py`
* A **composition** of the two verified blocks: Stage 2's `TurboQuantMSE` at $b-1$ bits and Stage 3's `QJL`. The only new arithmetic is the residual $r=x-\tilde x_{mse}$ and $\gamma=\|r\|$.
* **Independent randomness (A3):** the MSE stage and S get separate seed streams (`("turboquant_prod","mse")`, `("turboquant_prod","qjl")`). Theorem 2's proof applies Lemma 4 conditionally on $r$, which needs S independent of Π.
* **b = 1** gives a 0-bit MSE stage, so $\tilde x_{mse}=0$, $r=x$, and the method is pure QJL (A9) — tested for exact equality.
* **Storage:** $(b-1)d$ index bits + $d$ sign bits + two floats ($\gamma$, $\|x\|$). Bit-packing comes in Stage 5.
* **`inner_products`** scores without decoding: $\|x\|\big(\langle\Pi q,c[idx]\rangle+\tfrac{\sqrt{\pi/2}}{d}\gamma\langle Sq,qjl\rangle\big)$ — rotate and project each query once.
""")
nb.writefile("turboquant/quant_prod.py")
nb.writefile("turboquant/__init__.py")

nb.md(r"""
## 3 · Verification tests (Stage 4 gate) — plus all Stage 1–3 tests
| Group | What is checked |
|---|---|
| Algorithm 2 | code layout and bits; Π and S from independent streams; exact composition vs a float64 reference; b = 1 equals pure QJL |
| Theorem 2, unbiasedness | b = 1–4 × ⟨y,x⟩ ∈ {0, 0.5, 0.9}, each over 2,000 independent quantizers; sparse worst case $e_1$; prod unbiased where mse is shrunk by exactly $1-D_{mse}$ |
| Theorem 2, distortion | $d\cdot D_{prod}$ = D3 over 30 quantizers, between the Theorem 3 lower and Theorem 2 upper bounds; the paper's printed values reproduced from its rounded $D_{mse}$ (E5) |
| Paper Fig. 2 claim | prod's error is flat in ⟨y,x⟩; mse's grows > 5× from 0 to 0.9 |
| Numerics | norms over 8 orders of magnitude; zero vector; fast `inner_products` = explicit decode; float32 vs float64; CPU vs GPU |
""")
nb.writefile("tests/test_stage4_quant_prod.py")
nb.run_all_tests(4)

nb.md(r"""
## 4 · Verification report
Unbiasedness and distortion against Theorem 2 at d = 64 / 128 / 1536, the bias contrast with TurboQuant_mse, the O2 table (which variant is more accurate at which inner product), and T4 throughput for 100k vectors. Two figures are synthetic analogues of the paper's Fig. 2 and Fig. 3; the DBpedia versions are Stage 6.
""")
nb.writefile("experiments/stage4_report.py")
nb.run_report("experiments.stage4_report", ["stage4_fig2_analogue.png", "stage4_fig3_analogue.png"], "Stage 5")

nb.md(r"""
## 5 · Gate checklist
- [ ] The report's first lines show **on cuda**, **GPU: Tesla T4** and **Tests: 197 passed**
- [ ] The report ends with `ALL CHECKS PASS`
- [ ] Figure 1: prod's bias stays on 0 and its error stays flat; mse's bias follows the dashed $-D_{mse}\langle y,x\rangle$ line and its error rises steeply
- [ ] Figure 2: in (a) both variants sit between the bounds that apply to them; in (b) prod's MSE is higher than mse's (it spends a bit on unbiasedness)

Paste the whole report output. Next: **Stage 5 — bit-packing, exact storage accounting, Theorem 3, entropy, T4 throughput.**
""")
nb.save("Stage_04_TurboQuant_Prod.ipynb")
