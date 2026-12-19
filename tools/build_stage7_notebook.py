"""Generate notebooks/Stage_07_Search_4_4.ipynb from the tested project files.
Usage: python build_stage7_notebook.py <project_dir> [--local]
--local: no Drive, no downloads; the report runs on the offline synthetic stand-ins (CPU sequence test).
"""
import sys

from nbtools import NotebookBuilder

nb = NotebookBuilder(sys.argv[1], "--local" in sys.argv)
LOCAL = nb.local
N_TESTS = 339

nb.md(rf"""
# TurboQuant · Stage 7 — Nearest-neighbour search (§4.4, Fig. 5) and quantization time (Table 2)
**Paper:** arXiv:2504.19874, §4.4. Each dataset has a 100,000-vector database ("training set", also used to train PQ) and its queries. Recall@1@k = "how often the true top inner-product result appears among the top-k approximate results". TurboQuant is compared with Product Quantization (PQ, "LUT256") and RaBitQ at 2 and 4 bits per coordinate.

| Paper item | This stage |
|---|---|
| GloVe d = 200, its 10,000 queries | ann-benchmarks `glove-200-angular` (A17) — the original file, or its Hugging Face mirror if the original server refuses; checked against the dataset's own neighbour lists; 100,000-vector fixed-seed sample; the 10,000 test queries as given |
| OpenAI3 d = 1536 / 3072, 1,000 queries | DBpedia 3-large (A16); d = 1536 reuses the Stage 6 sample; d = 3072 is new |
| PQ "LUT256", 4 / 2 coordinates per lookup at 2 / 4 bits | 256 codewords per sub-vector of 4 / 2 coordinates = exactly b·d bits (A20) |
| RaBitQ (CPU) | FAISS multi-bit RaBitQ with its random rotation, float queries (A20) |
| TurboQuant (variant not stated) | **both** TurboQuant_mse and TurboQuant_prod, 3 seeds each (A23) |
| Table 2: 4-bit quantization time | synchronised T4 times for the 100,000-vector database, with the SPEC Q1 analysis |

**New library component — `TurboQuantIndex`.** Add vectors at any time (no training, no calibration), search by inner product, save and load. Codes stay bit-packed, so memory equals the paper's bit count. This is the piece a future project (such as an agent-memory store) can reuse directly.

**Gate:** the report's header shows **on cuda**, **GPU: Tesla T4**, **Tests: {N_TESTS} passed**, the three data lines with **100000 × 200 / 10000**, **100000 × 1536 / 1000** and **100000 × 3072 / 1000**, and the report ends with `ALL CHECKS PASS`. The recall comparison with the paper's claim is a *result*, not a gate: it is reported whichever way it comes out.
""")
nb.environment()
nb.require_previous(["experiments/section41.py", "tests/test_stage6_section41.py"], "Stage 6")
nb.code(r"""
# FAISS ≥ 1.13.1 has multi-bit RaBitQ; h5py reads the GloVe file (both CPU-only; quick to install).
!pip -q install "faiss-cpu>=1.13.1" h5py
import faiss, h5py
print('faiss', faiss.__version__, '| h5py', h5py.__version__, '| CPU threads', faiss.omp_get_max_threads())
""")

nb.md(r"""
## 1 · Updated project documents
* `SPEC.md` §4.4 now holds everything the paper says about the search experiment and Table 2. **Q1 answered by arithmetic:** rotating 100,000 vectors costs 2·n·d² FLOPs, so the paper's 0.0013 s (d = 1536) and 0.0021 s (d = 3072) would need 363 and 899 TFLOP/s — more than an A100's peak even in FP16 (312). The table therefore timed something else (fewer vectors, or without GPU synchronisation); the paper does not say. The algorithm is unaffected.
* `ASSUMPTIONS.md`: **A17, A19, A20 fixed**; new **A22** (GloVe raw vs normalised), **A23** (both variants, 3 seeds), **A24** (ties in the ground truth); **L3** fixed.
""")
for rel in ("README.md", "docs/SPEC.md", "docs/ASSUMPTIONS.md", "docs/ROADMAP.md"):
    nb.writefile(rel)

nb.md(r"""
## 2 · The search index — `turboquant/index.py` (library)
`add(x)` quantizes with Algorithm 1 (`variant="mse"`) or 2 (`"prod"`) and stores the codes bit-packed. `search(q, k)` scores with the paper's estimators without decoding vectors: each query is rotated once (Πq, and Sq for prod), then compared with stored centroid indices chunk by chunk on the GPU, keeping a running top-k. A vector's code never depends on the other vectors — there is nothing to train — which is the paper's "indexing time virtually zero" property.
""")
nb.writefile("turboquant/index.py")
nb.writefile("turboquant/__init__.py")

nb.md(r"""
## 3 · Data — GloVe-200 (new), DBpedia-3072 (new), DBpedia-1536 (from Stage 6)
| Dataset | Download (temporary, on Colab's disk) | Saved on Drive | First run |
|---|---|---|---|
| GloVe-200 (ann-benchmarks, or its Hugging Face mirror) | ≈ 0.9–1.1 GB | ≈ 90 MB | 1–5 min |
| DBpedia-3072 (Hugging Face) | 24.8 GB, 26 files, one at a time | ≈ 1.2 GB | 10–30 min |
| DBpedia-1536 | already cached by Stage 6 | — | seconds |

The original GloVe server (ann-benchmarks.com) has refused Colab's downloads with HTTP 403. The loader first retries it with an explicit browser-style identifier, then falls back to the Hugging Face mirror `open-vdb/glove-200-angular`. Either way the data must pass an integrity check before use: exact sizes, and the true nearest neighbour of the first 50 queries (computed over all 1,183,514 vectors) must match the dataset's own stored answer. The line `integrity: … 0 mismatches` and the source used are printed.

Set `RUN_D3072 = False` to skip the 3072-dimension dataset (the report then covers two of the paper's three panels; say so when you paste it).
""")
nb.writefile("experiments/data_glove.py")
if LOCAL:
    nb.code("RUN_D3072 = True\nprint('local test: no downloads; the report below uses the synthetic stand-ins')")
else:
    nb.code(r"""
import os, time
RUN_D3072 = True
CACHE_ON_DRIVE = True
os.environ['TQ_DATA_DIR'] = os.path.join(PROJECT_DIR if CACHE_ON_DRIVE else '/content', 'data_cache')
from experiments import data_glove, data_dbpedia
t0 = time.time()
g = data_glove.load_or_prepare(cache_dir=os.environ['TQ_DATA_DIR'])
print(f"GloVe: database {g.db.shape}, queries {g.queries.shape}; {time.time() - t0:.0f} s")
s = data_dbpedia.load_or_prepare(d=1536, cache_dir=os.environ['TQ_DATA_DIR'])
print(f"DBpedia-1536: database {s.db.shape}, queries {s.queries.shape}; {time.time() - t0:.0f} s")
if RUN_D3072:
    s = data_dbpedia.load_or_prepare(d=3072, cache_dir=os.environ['TQ_DATA_DIR'])
    print(f"DBpedia-3072: database {s.db.shape}, queries {s.queries.shape}; {time.time() - t0:.0f} s")
del g, s
""")

nb.md(r"""
## 4 · Baselines and the recall engine — `experiments/baselines.py`, `experiments/section44.py`
**PQ (LUT256).** M = b·d/8 sub-vectors, each quantized to one of 256 codewords (one byte): 4 coordinates per byte at 2 bits, 2 at 4 bits — exactly the paper's description and exactly b·d bits, the same index bits as TurboQuant. The codewords come from k-means on the 100,000 database vectors. FAISS on Colab's 2 CPU cores would need hours at d = 1536/3072, so FAISS's k-means *algorithm* (random start, 25 Lloyd iterations, FAISS's rule for empty clusters) is re-implemented on the GPU and validated against FAISS: identical steps, identical scores with the same codebooks, and the same training error (checked again in the report on GloVe, where FAISS-CPU is fast).

**RaBitQ.** FAISS's multi-bit RaBitQ behind FAISS's random rotation, queries in float32 (its most accurate mode). Its per-vector correction factors are extra bytes; the report shows them, and — as in the paper — they are not counted as bits.

**Recall@1@k.** Ground truth in float64 (cross-checked against FAISS exact search); ties count either way (A24). TurboQuant and PQ are random, so each runs with 3 seeds; the figure shows the mean and the min–max band.
""")
nb.writefile("experiments/baselines.py")
nb.writefile("experiments/section44.py")

nb.md(r"""
## 5 · Verification tests (Stage 7 gate) — plus all Stage 1–6 tests
| Group | What is checked |
|---|---|
| Index | scores = the paper's estimators (b = 1–4, both algorithms, chunked); streamed top-k = full top-k; codes identical whatever the batching or order (zero calibration); bytes = Stage 5 formula (incl. d not divisible by 8); reconstruction = DeQuant; save/load exact; edge cases; CPU = GPU |
| PQ | layout = the paper's (4 / 2 coordinates per byte); one k-means iteration = reference; FAISS empty-cluster split; nearest-codeword encoding; training error and ADC scores = FAISS's |
| RaBitQ | FAISS wrapper runs at 2 and 4 bits with sensible recall and byte counts |
| Engine | float64 ground truth incl. ties and chunking; Recall@1@k = a direct loop |
| GloVe loader | uniform sample without replacement, queries exactly as given, download → cache → checksum (offline, on a local file in the ann-benchmarks layout); explicit User-Agent; fallback to the Parquet mirror (shuffled shards → same arrays); the neighbour integrity check catches a wrong row |
""")
nb.writefile("tests/test_stage7_search.py")
nb.run_all_tests(7)

nb.md(r"""
## 6 · The reproduction report
For each dataset: ground truth → TurboQuant (mse, prod) × {2, 4} bits × 3 seeds → PQ × {2, 4} × 3 seeds → RaBitQ × {2, 4} (+ FAISS-CPU PQ × 3 seeds on GloVe for validation, + GloVe normalised as a sensitivity check) → 4-bit timing. About 20–30 minutes on the T4. **Each dataset's result is saved as soon as it finishes**, so if Colab disconnects, re-run the notebook from the top: finished datasets are not recomputed.
""")
nb.writefile("experiments/stage7_report.py")
figs = ["stage7_fig5_recall.png", "stage7_table2_timing.png"]
if LOCAL:
    args = "['--synthetic']"
else:
    args = "[] if RUN_D3072 else ['--datasets', 'glove200,dbpedia1536']"
nb.code(rf"""
import subprocess, sys
from IPython.display import Image, display
args = {args}
p = subprocess.Popen([sys.executable, '-u', '-m', 'experiments.stage7_report'] + args,
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
lines = []
for line in p.stdout:          # streamed; FAISS's k-means warnings (if any) are filtered out
    if line.startswith('WARNING clustering'):
        continue
    print(line, end=''); lines.append(line)
p.wait()
assert p.returncode == 0 and 'ALL CHECKS PASS' in ''.join(lines), 'Report checks failed — do not continue to Stage 8'
for f in {figs!r}:
    display(Image(filename=f'results/figures/{{f}}'))
""")

nb.md(rf"""
## 7 · Reading the results
* **Fig. 5** — recall against k for each method at 2 bits (top row) and 4 bits (bottom row). All methods store the same index bits per coordinate (b·d bits per vector). TurboQuant also stores 1–2 floats per vector and RaBitQ its correction factors (bytes per vector are printed).
* **Paper claim** — the report counts, per dataset and bit-width, at how many k each TurboQuant variant's mean recall is at least the baseline's, and (in brackets) at how many it is ahead beyond the seed spread. Whatever these numbers are, they are the result; the gate only checks that the measurement is correct.
* **Table 2** — TurboQuant needs no training, so its time is one pass over the data. PQ's time is dominated by k-means and RaBitQ's by its encoding; the paper's CPU numbers are shown for comparison. The Q1 lines show why the paper's TurboQuant times cannot be full-database dense rotations.

## 8 · Gate checklist
- [ ] Header: **on cuda**, **GPU: Tesla T4**, **Tests: {N_TESTS} passed**
- [ ] Three data lines: GloVe 100000 × 200 / 10000 queries, DBpedia 100000 × 1536 / 1000, DBpedia 100000 × 3072 / 1000
- [ ] Report ends with `ALL CHECKS PASS`

Paste the whole report output and the two figures. Next: **Stage 8 — the streaming quantized KV cache for a Hugging Face model, the outlier-channel split, Needle-In-A-Haystack and LongBench-E**. Stage 8 needs one decision from you first (which model fits the T4 — ASSUMPTIONS L1).
""")
nb.save("Stage_07_Search_4_4.ipynb")
