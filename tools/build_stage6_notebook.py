"""Generate notebooks/Stage_06_Reproduce_4_1.ipynb from the tested project files.
Usage: python build_stage6_notebook.py <project_dir> [--local]
--local: no Drive, and the data/report cells use the offline synthetic stand-in (for the CPU sequence test).
"""
import sys

from nbtools import NotebookBuilder

nb = NotebookBuilder(sys.argv[1], "--local" in sys.argv)
LOCAL = nb.local

nb.md(r"""
# TurboQuant · Stage 6 — Reproduce §4.1 (Figs. 1–3) on DBpedia OpenAI3 embeddings, d = 1536
**Paper:** arXiv:2504.19874, §4.1 *Empirical validation*: "100,000 randomly sampled training vectors and 1,000 query vectors" from DBpedia Entities with OpenAI3 embeddings (d = 1536); all query–database inner products (10⁸ pairs) are estimated with TurboQuant_prod and TurboQuant_mse at b = 1, 2, 3, 4.

| Paper item | What it shows | How this stage checks it |
|---|---|---|
| Fig. 1 | error histograms, prod vs mse, b = 1…4 | histogram of all 10⁸ errors; mean and second moment vs exact predictions |
| Fig. 2 (b = 2) | prod: error variance flat in ⟨y,x⟩; mse: bias grows with ⟨y,x⟩ | 20 equal-count bins of ⟨y,x⟩: per-bin mean and second moment vs exact predictions |
| Fig. 3 | (a) inner-product error, (b) MSE vs b, inside the theoretical bounds | means over 20 quantizers vs exact predictions; Theorem 1, 2 and 3 bounds |
| Claim | prod better for inner products at low b; mse improves with b | printed per b (lower error wins) |

**Why exact predictions, not "looks like the figure":** the paper gives no numbers for §4.1, only plots. Every quantity it plots has an exact expected value (SPEC §8: D1, D3 and the new **D4**), so each measurement is compared with its prediction within statistical error. That is a stronger check than matching curve shapes by eye.

**Gate:** the report's header shows **on cuda**, **GPU: Tesla T4**, **Tests: 303 passed**, the data line shows the Hugging Face source and revision with **100000 / 1000**, and the report ends with `ALL CHECKS PASS`.
""")
nb.environment()
nb.require_previous(["turboquant/storage.py", "tests/test_stage5_storage.py"], "Stage 5")
nb.code(r"""
# Stage 6 reads Parquet files from Hugging Face; both packages are preinstalled on Colab.
import pyarrow, huggingface_hub
print('pyarrow', pyarrow.__version__, '| huggingface_hub', huggingface_hub.__version__)
""")

nb.md(r"""
## 1 · Updated project documents
* `ASSUMPTIONS.md` **A16 fixed** — the data source and the sampling procedure (below). **A21 new** — the paper does not say how its figures were binned or normalised, or how many quantizers were used; the analogues used here are listed and every figure is labelled as an analogue.
* `SPEC.md` §8 gains **D4**: the exact expected error and squared error for *any* fixed query–database pair (not only for a random query). Real embeddings have large inner products, so this is what the DBpedia numbers must match.
* `ROADMAP.md`, `README.md`: Stage 5 passed on the T4; Stage 6 is current.
""")
for rel in ("README.md", "docs/SPEC.md", "docs/ASSUMPTIONS.md", "docs/ROADMAP.md", "turboquant/__init__.py"):
    nb.writefile(rel)

nb.md(r"""
## 2 · The data — `experiments/data_dbpedia.py`
**Source (A16):** Hugging Face `Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M` — 1,000,000 DBpedia entities embedded with OpenAI `text-embedding-3-large` at 1536 dimensions (26 Parquet shards, 9.55 GB, MIT licence). The paper's §4.4 also uses d = 3072, which only `3-large` provides, so `3-large` is used for both sizes; `3-small` (also 1536-d) is the documented alternative.

**Sample:** the paper says "randomly sampled" without the procedure. Here every one of the 1M rows gets a random key from a fixed seed; the 101,000 rows with the smallest keys are a uniform random sample. That is computed while streaming the shards (keep the running 101,000 smallest), so the 1M rows are never in memory at once and each shard is deleted after reading. The 1,000 smallest keys become the queries and the rest the database — disjoint, both uniform. Embeddings are stored as float32 (the data path's precision, A10).

**Cache:** about 620 MB in `data_cache/` inside the project folder on Drive, with SHA-256 checksums and the dataset revision, so the 9.55 GB download happens **once**. A damaged cache raises an error instead of being used.
""")
nb.writefile("experiments/data_dbpedia.py")
if LOCAL:
    nb.code(r"""
# LOCAL CPU TEST VARIANT: no network here, the report below uses the synthetic stand-in (--synthetic).
print('local test: skipping the Hugging Face download')
""")
else:
    nb.md(r"""
Download, sample and cache (first run: about 5–15 minutes, depending on Colab's network; later runs load the cache in seconds). A warning that `HF_TOKEN` is not set is harmless: the dataset is public.
Set `CACHE_ON_DRIVE = False` if your Drive lacks ~0.7 GB of free space (the cache then lives on the runtime's disk and is downloaded again in a new session).
""")
    nb.code(r"""
import os, time
CACHE_ON_DRIVE = True
os.environ['TQ_DATA_DIR'] = os.path.join(PROJECT_DIR if CACHE_ON_DRIVE else '/content', 'data_cache')
from experiments.data_dbpedia import load_or_prepare
t0 = time.time()
sample = load_or_prepare(d=1536, n_db=100_000, n_q=1_000, seed=0, cache_dir=os.environ['TQ_DATA_DIR'])
print(f"database {sample.db.shape} {sample.db.dtype}, queries {sample.queries.shape}; source {sample.meta['source']} "
      f"@ {sample.meta['revision']}; rows seen {sample.meta['rows_seen']:,}; {time.time() - t0:.0f} s")
del sample
""")

nb.md(r"""
## 3 · The evaluation engine — `experiments/section41.py`
10⁸ pairs would need 400 MB per float32 matrix, several times over. Instead the database is quantized once per quantizer, the queries go through in chunks of 100, and only running sums are kept (float64): mean error, the slope of the error on the true inner product, the normalised second moment, 20 bins of the true inner product for Fig. 2, and a 1000-bin histogram for Fig. 1.

**Exact predictions (D1, D3, D4).** For a fixed pair with cos = ⟨x,y⟩/(‖x‖‖y‖), in expectation over the quantizer's randomness, with D = D_mse(b′) and V a small constant computed by Monte Carlo:

$$g(\cos^2) = \cos^2\,(D^2+V) + (1-\cos^2)\,\frac{D-D^2-V}{d-1}$$

| | mean error / (‖x‖‖y‖) | mean squared error / (‖x‖²‖y‖²) |
|---|---|---|
| TurboQuant_mse, b bits (b′ = b) | −D·cos (biased toward 0) | g(cos²) |
| TurboQuant_prod, b bits (b′ = b − 1) | 0 (Theorem 2) | ((π/2)·D − g(cos²)) / d |

For a random query, E[cos²] = 1/d and g = D/d, which gives back the Stage 4 values. D4 was checked directly over 40,000 random rotations: it matches within 1 standard error, while dropping V or using the random-query formula misses by up to 72 and 372 standard errors.
""")
nb.writefile("experiments/section41.py")

nb.md(r"""
## 4 · Verification tests (Stage 6 gate) — plus all Stage 1–5 tests
All offline; the loader is tested on Parquet shards written here with the dataset's exact schema.

| Group | What is checked |
|---|---|
| Sampler | streaming selection = sorting all keys at once (list and fixed-size-list columns); deterministic per seed; disjoint, unique ids; each shard contributes in proportion to its size (300 seeds); wrong length, missing values and too few rows raise; shards deleted after reading |
| Cache and download | round trip exact; a cached sample loads with the network disabled; a corrupted file fails its checksum; the download path (list → download → sample → delete → cache) runs end to end against a local stand-in for the Hugging Face hub |
| Engine | every running statistic equals a direct NumPy computation (chunked, non-unit norms); equal-count bins; `evaluate` = direct computation for both algorithms |
| Predictions | Monte Carlo D = exact d·C(f_X, b); D4 reduces to D3 for random queries; D1 and D4 over 40,000 Haar rotations; end-to-end on correlated, non-unit data with 150 quantizers per algorithm |
""")
nb.writefile("tests/test_stage6_section41.py")
nb.run_all_tests(6)

nb.md(r"""
## 5 · The reproduction report
Both algorithms × b = 1…4 × **20 independent quantizers** = 160 quantizers, each scoring all 10⁸ pairs (about 5–10 minutes on the T4; progress lines are printed as it goes). Each check compares the mean over the 20 quantizers with its exact prediction, allowing t·SE (Student-t at two-sided α = 10⁻⁴; per-bin checks Bonferroni over the 20 bins) plus 0.1 % of the prediction for float32 arithmetic.
""")
nb.writefile("experiments/stage6_report.py")
figs = ["stage6_fig1_error_hist.png", "stage6_fig2_error_vs_ip.png", "stage6_fig3_bounds.png"]
args = ", '--synthetic'" if LOCAL else ""
nb.code(rf"""
import subprocess, sys
from IPython.display import Image, display
p = subprocess.Popen([sys.executable, '-u', '-m', 'experiments.stage6_report'{args}],
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
lines = []
for line in p.stdout:          # streamed, so progress is visible while it runs
    print(line, end=''); lines.append(line)
p.wait()
assert p.returncode == 0 and 'ALL CHECKS PASS' in ''.join(lines), 'Report checks failed — do not continue to Stage 7'
for f in {figs!r}:
    display(Image(filename=f'results/figures/{{f}}'))
""")

nb.md(r"""
## 6 · Reading the figures
* **Fig. 1** — top row (prod): centred on 0 at every b, narrowing as b grows. Bottom row (mse): narrower at high b, but off-centre: its estimates are shrunk toward 0 by the factor 1 − D_mse(b), so wherever the true inner products are mostly positive (the report prints their quantiles) the errors are mostly negative.
* **Fig. 2** — (a) prod: a flat mean near 0 and the same spread in every bin. One quantizer can sit slightly off 0 across the board — Theorem 2's unbiasedness is an average over the random Π and S, which is why the checks use 20 quantizers. (b) mse: the mean follows the dashed line −D_mse(2)·⟨y,x⟩ — the bias grows with the inner product, as the paper says.
* **Fig. 3** — each upper bound applies to one algorithm: Theorem 2 to prod's inner-product error (a), Theorem 1 to mse's MSE (b); Theorem 3's lower bound applies to any quantizer. So prod lies between its bounds in (a) and mse between its bounds in (b). The other two curves are shown for comparison and are not covered by those upper bounds: mse's inner-product error in (a) includes its bias, so its height depends on how large the data's inner products are — which is why prod wins at low b and mse can win at high b; prod's MSE in (b) is higher because Algorithm 2 spends one bit per coordinate on QJL instead of on reconstruction.

## 7 · Gate checklist
- [ ] Report header: **on cuda**, **GPU: Tesla T4**, **Tests: 303 passed**
- [ ] Data line: `Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M` with a revision hash; database 100000 × 1536, queries 1000
- [ ] Report ends with `ALL CHECKS PASS`
- [ ] The three figures look as described in section 6

Paste the whole report output (including the data lines and the paper-comparison table). Next: **Stage 7 — §4.4 nearest-neighbour search (Recall@1@k vs product quantization) and the quantization-time table**.
""")
nb.save("Stage_06_Reproduce_4_1.ipynb")
