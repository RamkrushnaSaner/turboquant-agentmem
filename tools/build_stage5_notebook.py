"""Generate notebooks/Stage_05_Storage.ipynb from the tested project files.
Usage: python build_stage5_notebook.py <project_dir> [--local]
"""
import sys

from nbtools import NotebookBuilder

nb = NotebookBuilder(sys.argv[1], "--local" in sys.argv)

nb.md(r"""
# TurboQuant · Stage 5 — Exact storage, stored-float precision, entropy, Theorem 3 gap
**Paper:** arXiv:2504.19874 — the rate $B=b\cdot d$ bits (§1), "store the L2 norms in floating-point precision" (§1.3), the entropy-coding remark (§3.1), and the Theorem 3 lower bound (§3.3).

Until now indices were kept one per byte, so the memory savings existed only on paper. This stage stores them at **exactly b bits**, measures every byte, and settles the open choice of float precision for the stored norms (ASSUMPTIONS A4).

| Item | Paper | This stage |
|---|---|---|
| Rate | $B=b\cdot d$ bits per vector | packed bytes measured = formula, exactly |
| Norms | "floating-point precision" | float32 default; float16 measured: ≤ 8·10⁻⁶ relative change |
| Entropy | ≈ 3.8 bits at b = 4; prefix codes save ≈ 5 %; not used | 3.774 bits; Huffman saves 4.5 % (d = 128); not used |
| Theorem 3 | upper bound within √3π/2 ≈ 2.7 of the lower bound; ≈ 1.45 at b = 1 | 1.453 at b = 1, rising to 2.634 at b = 6 |

**Gate:** the report's first lines show **on cuda**, **GPU: Tesla T4**, **Tests: 281 passed**, and it ends with `ALL CHECKS PASS`.
""")
nb.environment()
nb.require_previous(["turboquant/quant_prod.py", "tests/test_stage4_quant_prod.py"], "Stage 4")

nb.md(r"""
## 1 · Updated project documents
* `SPEC.md` §8 gains **O3**: the real stored size. At d = 128 with float16 norms, 4-bit TurboQuant_mse is 4.125 bits per coordinate (3.88× smaller than FP16) and TurboQuant_prod 4.25 (3.76×).
* `ASSUMPTIONS.md`: **A4 measured** — float16 norms cost almost nothing, overflow raises instead of storing `inf`, underflow below 6·10⁻⁸ is documented. New **A13s** — the packing layout (an implementation choice; the paper only fixes the bit count).
""")
for rel in ("README.md", "docs/SPEC.md", "docs/ASSUMPTIONS.md", "docs/ROADMAP.md"):
    nb.writefile(rel)

nb.md(r"""
## 2 · No silent failures for stored floats — `_norms.py` (+ updated quantizers)
`x.norm().to(torch.float16)` silently becomes `inf` above 65,504, and NaN inputs silently produce NaN codes. Your rule is *never silently approximate*, so every quantizer now stores its floats through `store_norm`, which **raises** on non-finite input and on float16/bfloat16 overflow. `quant_mse.py`, `qjl.py` and `quant_prod.py` are rewritten below with this one change; all earlier tests are re-run to prove nothing else moved.
""")
for rel in ("turboquant/_norms.py", "turboquant/quant_mse.py", "turboquant/qjl.py", "turboquant/quant_prod.py"):
    nb.writefile(rel)

nb.md(r"""
## 3 · Exact b-bit packing — `packing.py`
Groups of 8 values become exactly $b$ bytes ($8b$ bits): `word = Σ v_k << (b·k)`, then the $b$ low bytes of `word`. Pure integer tensor ops, vectorised on the GPU, processed in row chunks (≤ 64 MB of int64 intermediates) for the T4. Each vector stays independently addressable — needed for appending to a KV cache in Stage 8. When $d$ is not a multiple of 8 the last group is zero-padded, and that padding is counted.
""")
nb.writefile("turboquant/packing.py")

nb.md(r"""
## 4 · Packed codes and byte-exact accounting — `storage.py`
`PackedMSECode` = packed $b$-bit indices + $\|x\|$. `PackedProdCode` = packed $(b-1)$-bit indices + packed sign bits + $\gamma$ + $\|x\|$. `storage_bits_per_vector` is the formula; `.nbytes()` measures the tensors; the tests require equality. Decoding after packing is **bit-identical** to decoding the unpacked code.
""")
nb.writefile("turboquant/storage.py")

nb.md(r"""
## 5 · The paper's entropy remark — `entropy.py`
Index probabilities come from Stage 1's exact cells, $p_\ell=\int_{cell_\ell}f_X$. The module computes the entropy and an optimal (Huffman) prefix code. As in the paper, **this is analysis only** — the data path stores fixed-length codes.
""")
nb.writefile("turboquant/entropy.py")
nb.writefile("turboquant/__init__.py")

nb.md(r"""
## 6 · Verification tests (Stage 5 gate) — plus all Stage 1–4 tests
| Group | What is checked |
|---|---|
| Packing | identical to a slow pure-Python reference of the layout (b = 1–8, n = 1…1536); round trip b = 0–8; lengths; range errors; chunked = unchunked; CPU bytes = GPU bytes |
| Packed codes | decode after packing is bit-identical (mse and prod, incl. inner products); measured bytes = formula for d ∈ {100, 128, 1536}, both variants, fp16/fp32; index bits = $b\cdot d$ |
| Stored floats (A4) | fp16 changes the error by < 0.1 % (bf16 < 1 %); fp16 overflow and NaN raise; fp16 underflow decodes to zero (documented) |
| Entropy remark | entropy at b = 4 ≈ 3.8; Huffman saving 4–6 %; valid prefix code (Kraft equality); empirical index frequencies match cell probabilities |
| Theorem 3 | gap ≈ 1.45 at b = 1, increasing, below √3π/2 |
""")
nb.writefile("tests/test_stage5_storage.py")
nb.run_all_tests(5)

nb.md(r"""
## 7 · Verification report
Packing at scale on the T4, the byte audit across d = 128 / 1536 / 3072, the stored-float precision study, the entropy and Theorem 3 checks, the d = 128 storage table, and end-to-end throughput **with packed codes** (quantize+pack, unpack+decode, unpack+score 64 queries) for 100k vectors.
""")
nb.writefile("experiments/stage5_report.py")
nb.run_report("experiments.stage5_report", ["stage5_bits_breakdown.png", "stage5_entropy.png"], "Stage 6")

nb.md(r"""
## 8 · Gate checklist
- [ ] Report header: **on cuda**, **GPU: Tesla T4**, **Tests: 281 passed**
- [ ] Report ends with `ALL CHECKS PASS`
- [ ] Figure 1: each bar's total matches the storage table; prod bars carry one sign bit and twice the float overhead
- [ ] Figure 2: the Huffman saving peaks near b = 4 at about 4.5 %, under the entropy limit

Paste the whole report output. Next: **Stage 6 — reproduce §4.1 (Figs. 1–3) on DBpedia OpenAI3 embeddings, d = 1536**. That stage downloads data from Hugging Face, so it needs internet access in Colab (it has it by default).
""")
nb.save("Stage_05_Storage.ipynb")
