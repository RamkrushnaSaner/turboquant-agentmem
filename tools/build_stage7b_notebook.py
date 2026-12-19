"""Generate notebooks/Stage_07b_Timing.ipynb. Usage: python build_stage7b_notebook.py <project_dir> [--local]"""
import sys

from nbtools import NotebookBuilder

nb = NotebookBuilder(sys.argv[1], "--local" in sys.argv)
LOCAL = nb.local
N_TESTS = 343

nb.md(rf"""
# TurboQuant · Stage 7b — Table 2 with TurboQuant's one-time setup separated
**Why this short stage exists.** Stage 7 passed, but its Table 2 entry for TurboQuant timed one block: *build the quantizer + quantize + bit-pack*. Building the quantizer means generating the random rotation Π (a float64 QR of a d×d matrix on the CPU; for TurboQuant_prod also the matrix S). That happens **once per quantizer**, does not depend on the data, and is not "quantizing the database". It made the Stage 7 numbers (0.016 / 0.71 / 4.53 s) mostly setup at large d. Also, FAISS ran on 1 CPU thread in Stage 7, which slowed the CPU baselines.

This stage reports, for the same 100,000-vector databases at 4 bits:

| Part | What it is | Paid |
|---|---|---|
| setup | build Π (and S), load the codebook | once per (d, b, seed) |
| quantize | Algorithm 1 / 2 on all vectors | per database |
| quantize + pack | the same plus Stage 5 bit-packing (what the index stores) | per database |

and re-times RaBitQ (and FAISS PQ at d = 200) with every CPU core. No recall number changes; `docs/RESULTS.md` (new) records the Stage 6 and Stage 7 findings, including where the paper's claims were not reproduced.

**Gate:** header **on cuda**, **GPU: Tesla T4**, **Tests: {N_TESTS} passed**, report ends with `ALL CHECKS PASS`. Needs the data cached by Stage 7 (no downloads). About 3–5 minutes.
""")
nb.environment()
nb.require_previous(["experiments/section44.py", "tests/test_stage7_search.py"], "Stage 7")
nb.code(r"""
!pip -q install "faiss-cpu>=1.13.1" h5py
import faiss, os
print('faiss', faiss.__version__, '| CPU cores', os.cpu_count())
""")
for rel in ("README.md", "docs/SPEC.md", "docs/ASSUMPTIONS.md", "docs/ROADMAP.md", "docs/RESULTS.md"):
    nb.writefile(rel)

nb.md(r"""
## 1 · Timing script and its tests
`time_turboquant` builds the quantizer first (timed as *setup*), then times quantization of the whole database with that already-built quantizer, in the same chunks the index uses, as synchronised medians after a warm-up. A test makes construction artificially slow and checks that the quantize time does not include it.
""")
nb.writefile("experiments/stage7_timing.py")
nb.writefile("tests/test_stage7b_timing.py")
nb.run_all_tests("7b")

nb.md("## 2 · Timing report")
if not LOCAL:
    nb.code(r"""
import os
CACHE_ON_DRIVE = True          # as in Stage 7
os.environ['TQ_DATA_DIR'] = os.path.join(PROJECT_DIR if CACHE_ON_DRIVE else '/content', 'data_cache')
""")
args = "['--synthetic']" if LOCAL else "[]"
nb.code(rf"""
import subprocess, sys
p = subprocess.Popen([sys.executable, '-u', '-m', 'experiments.stage7_timing'] + {args},
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
lines = []
for line in p.stdout:
    if line.startswith('WARNING clustering'):
        continue
    print(line, end=''); lines.append(line)
p.wait()
assert p.returncode == 0 and 'ALL CHECKS PASS' in ''.join(lines), 'Checks failed — do not continue to Stage 8'
""")
nb.md(rf"""
## 3 · Reading it
* **setup (once)** grows like d³ (the QR) and is paid once per quantizer — it can be done ahead of time and reused for every database.
* **quantize** grows like n·d² (one dense rotation per vector) — this is the per-database cost the paper's Table 2 is about.
* **µs/vector** is the cost of adding one new vector to the index: no training, no recalibration.
* The Q1 lines repeat the arithmetic with the per-database time: the paper's values would still need more than an A100's peak throughput for 100,000 dense rotations.

Gate checklist: **on cuda** · **GPU: Tesla T4** · **Tests: {N_TESTS} passed** · `ALL CHECKS PASS`. Paste the output. Next: **Stage 8 — quantized KV cache in a Hugging Face model (outlier split, Needle-In-A-Haystack, LongBench-E)**.
""")
nb.save("Stage_07b_Timing.ipynb")
