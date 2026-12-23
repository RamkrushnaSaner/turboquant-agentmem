"""Generate notebooks/Stage_B2_Store.ipynb. Usage: python build_stage_b2_notebook.py <project_dir> N_GPU N_CPU N_SKIP [--local]"""
import sys

from nbtools import NotebookBuilder

nb = NotebookBuilder(sys.argv[1], "--local" in sys.argv)
LOCAL = nb.local
N_GPU, N_CPU, N_SKIP = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
SYN = "True" if LOCAL else "False"
SFX = "_synthetic" if LOCAL else ""

nb.md(rf"""
# TurboQuant-AgentMem · Phase 2 · B2 — the memory store
**The problem:** B1 made the search fast, but an agent needs more than a search: a **memory store** it can add to as it works, search within the bug's repository, delete from, run without a GPU, and trust after a crash.

**What B2 builds:**
* `agentmem/store.py` — the store. Think of it as a filing cabinet with a card index: memories go into **folders that are never changed once written** (segments: the compressed codes, the float16 copy, ids, repositories), and one **index card** (the `MANIFEST`) lists every folder with a fingerprint (SHA-256) of each file. A change writes new folders first and swaps the index card last, in one step. If the power goes out halfway, the old card is still there and still right; leftovers it does not list are swept away the next time the store opens.
* The **rule from Phase 1** picks the format: fp16 while everything fits the RAM budget, then TurboQuant at the widest width that keeps every memory, re-checking the top 80 / 40 / 20 / 10 candidates (1–4 bits) against the float16 copy. When the store outgrows its width, every folder is re-encoded from its float16 copy.
* `turboquant/cpu_search.c` — a CPU search: per question, small lookup tables over the codes (two implementations with bit-for-bit identical scores; the faster one on this CPU is used).

**What B2 measures** (`docs/AGENTMEM_P2_PROTOCOL.md` §2, fixed before any measurement):

| check | |
|---|---|
| 2 | the codes built in 20 batches = one quantization of all memories (≥ 99.99 %, differences only at cell boundaries) |
| 3 | **the same answers as A5** — whole memory and within the repository, plain and re-checked: 3 bits (both models), 1 bit after re-encoding (Qwen3) |
| 4 | CPU scores = float64; CPU answers = GPU answers |
| 5–6 | reopening gives identical answers; a flipped byte is detected; deleted memories never return; compaction changes no answer |
| 7 | **kill -9** at 20 random moments while memories are added: every time, the store opens, passes full verification and holds exactly the batches committed before the kill |
| 8 | a failure injected at every file write, fsync and rename of every change leaves the store exactly as before or after it |
| speed | **CPU search within the bug's repository: median ≤ 10 ms** (decides B2-S); GPU whole memory and within the repository ≤ 10 ms |

**Runtime:** a **T4** (A5's answers were measured on one). ≈ 35–50 min: tests ≈ 8 min, loading A3's fingerprints ≈ 4 min, B2 ≈ 25–35 min. A3–A5 results are only read. The stores (≈ 3 GB) are written to the runtime's local disk, not to Drive.
**Disconnects:** every step is saved when done; **Run all** continues (a store lost with the runtime is rebuilt — the same batches give the same codes).

**Gate:** **Tests: {N_GPU} passed** on the GPU runtime, every check `[PASS]`, `ALL CHECKS PASS`. Then send me `results/b2/report.json` and the printed report (section 5).
""")

nb.md("## 0 · Environment")
nb.code(r"""
import platform, shutil, subprocess, torch, os
print('python', platform.python_version(), '| torch', torch.__version__)
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f'GPU: {p.name} | {p.total_memory/1e9:.1f} GB | compute capability {p.major}.{p.minor}')
    if 'T4' not in p.name:
        print('Note: A5 ran on a T4; another GPU may round float32 differently (the answer check may then fail) and '
              'its timings are not T4 timings. Runtime → Change runtime type → T4 GPU.')
else:
    print('No GPU — B2 needs one: Runtime → Change runtime type → T4, then Run all.')
try:
    import triton
    print('triton', triton.__version__)
except ImportError:
    print('Triton is missing — it normally comes with PyTorch on Colab; B2 needs it.')
cc = shutil.which('cc') or shutil.which('gcc')
print('C compiler:', subprocess.run([cc, '--version'], capture_output=True, text=True).stdout.splitlines()[0] if cc else
      'none — the CPU search needs one (Colab has gcc)')
print('CPU:', next((l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')), '?'),
      '|', os.cpu_count(), 'cores')
""")
nb._drive_cell()
nb.require_previous(["experiments/agentmem_data.py", "experiments/agentmem_embed.py", "experiments/stage_a3.py",
                     "experiments/stage_a5.py", "experiments/stage_b1.py", "turboquant/fastsearch.py"], "B1 fast search")
nb.code(rf"""
import json, os
for _stage, _ver in (('a3', None), ('a4', None), ('a5', {'"8d199faf0bb79515"' if not LOCAL else None})):
    _p = f'results/{{_stage}}{SFX}/report.json'
    assert os.path.exists(_p), f'{{_p}} not found: run the {{_stage.upper()}} notebook to the end first (same project folder).'
    _r = json.load(open(_p))
    assert _r['all_pass'], f'{{_stage.upper()}} did not pass all its checks — B2 must not start.'
    assert _ver is None or _r.get('version') == _ver, f'{{_stage.upper()}} report version {{_r.get("version")}} ≠ {{_ver}}'
    print(f'{{_stage.upper()}} results found and passed (version {{_r.get("version")}}).')
os.makedirs('agentmem', exist_ok=True)
""")
nb.code(r"""
!pip -q install "transformers==5.25.0" accelerate "rouge-score==0.1.2" "faiss-cpu>=1.13.1" h5py "rouge==1.0.1" "fuzzywuzzy==0.18.0" "jieba==0.42.1" pyarrow huggingface_hub
import faiss, pyarrow, transformers
print('faiss', faiss.__version__, '| pyarrow', pyarrow.__version__, '| transformers', transformers.__version__)
""")
for rel in ("README.md", "pyproject.toml", "docs/ROADMAP.md", "docs/RESULTS.md", "docs/AGENTMEM_P1_CONCLUSIONS.md",
            "docs/AGENTMEM_P2_PROTOCOL.md", "CHANGELOG.md"):
    nb.writefile(rel)

nb.md(r"""
## 1 · The store — `agentmem/`
* **`rule.py`** — Phase 1's rule (the same as `experiments/agentmem_rule.py`; a test checks they agree).
* **`store.py`** — `MemoryStore.create / open / add / search / delete / compact / set_budget / get / close`. One writer at a time (a lock the operating system releases if the process dies); readers may open it read-only.
* **Search:** TurboQuant scores (GPU: B1's kernel; CPU: the C kernel) → the top k(b), ties to the lower row (as A5) → float64 re-check against the float16 copy, read row by row from disk → top k.
""")
for rel in ("agentmem/__init__.py", "agentmem/rule.py", "agentmem/store.py"):
    nb.writefile(rel)
nb.md(r"""
## 2 · The CPU search — `turboquant/cpu_search.c`
For each question, a lookup table holds the score contribution of every possible code of a group of coordinates (8 coordinates for 1 bit, 4 for 2 bits, 2 for 3 or 4 bits: one byte of index); a memory's score is the sum of its table entries times its norm. Compiled with the system C compiler the first time it is used (`~/.cache/turboquant`); two implementations, bit-for-bit the same scores, the faster one kept.
""")
for rel in ("turboquant/cpu_search.c", "turboquant/cpu_search.py"):
    nb.writefile(rel)
nb.md(r"""
## 3 · The stage — `experiments/stage_b2.py`, `experiments/b2_killloop.py`
Per model: build the store in 20 batches (A3's order, A4's run-0 quantizer) → check 2 → check 3 → check 4. Qwen3 also: latency → reopening and checksums (5) → re-encoding to 1/16 (1 bit) with checks 2–3 again → deleting 1 % and compacting (6). Then the kill loop (7) and the crash-injection tests (8).
""")
for rel in ("experiments/stage_b2.py", "experiments/b2_killloop.py"):
    nb.writefile(rel)

nb.md(r"""
## 4 · Verification tests (B2 gate) — plus all earlier tests
| What | How |
|---|---|
| CPU kernel | = float64 for 1–4 bits and three dimensions; any rows; buffer views; both implementations bit-for-bit equal |
| store answers | = an independent reference (one-shot codes, float64 scores, re-check) for 1–4 bits, whole and repository; fp16 mode = exact search; CPU kernel = PyTorch path; B1's kernels on the store (GPU) = CPU |
| the rule | = Phase 1's rule; the width follows it as the store grows; a re-encoded store = a fresh store at that width |
| deleting | never returned, = reference, compaction changes nothing, survives reopening |
| files | reopening (none / quick / full); flipped bytes and a changed manifest detected; one writer at a time |
| **crashes** | a failure at **every** write, fsync and rename of add, add with re-encoding, first add, delete, compact, new budget → exactly the state before or after, nothing left behind |
| **kill -9** | a small kill loop (6 kills) |
| stage (generated data) | passes; a rerun repeats nothing; a lost store is rebuilt identically; answers that differ from A5 fail; missing A5 refused |
""")
for rel in ("tests/test_cpu_search.py", "tests/test_agentmem_store.py", "tests/test_b2_killloop.py",
            "tests/test_stage_b2.py"):
    nb.writefile(rel)
nb.code(r"""
import os, platform, subprocess, sys, time
import torch, transformers
from experiments.checkpoint import code_fingerprint, read_json, write_json_atomic
os.makedirs('results', exist_ok=True)
fp = {'code': code_fingerprint('.'), 'torch': torch.__version__, 'transformers': transformers.__version__,
      'python': platform.python_version(), 'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}
stamp = read_json('results/tests_passed.json', {}) or {}
if all(stamp.get(k) == v for k, v in fp.items()) and os.path.exists('results/last_test_summary.txt'):
    print(f"Already passed for exactly this code, these library versions and this device ({stamp['when']}) — not repeated.")
    print('Tests:', stamp['summary'])
else:
    r = subprocess.run([sys.executable, '-m', 'pytest', 'tests/', '-q', '-rfEs', '--color=no', '-p', 'no:cacheprovider',
                        '-W', 'ignore::scipy.integrate.IntegrationWarning'], capture_output=True, text=True)
    print(r.stdout[-8000:]); print(r.stderr[-2000:])
    summary = ([l for l in r.stdout.splitlines() if (' passed' in l or ' failed' in l)][-1:] or ['no summary line found'])[0]
    with open('results/last_test_summary.txt', 'w') as f:
        f.write(summary + '\n')
    failed = [l for l in r.stdout.splitlines() if l.startswith(('FAILED', 'ERROR'))]
    if failed:
        print('\n==== Failing tests (send me these lines and the traceback above them) ====')
        print('\n'.join(failed))
    assert r.returncode == 0, 'Gate FAILED — do not continue to the run'
    write_json_atomic('results/tests_passed.json', {**fp, 'summary': summary, 'when': time.strftime('%Y-%m-%d %H:%M')})
print('\nAll tests (Stages 1–8b, A1b, A3, A4, A5, B1, B2): GATE PASSED')
""")

nb.md(r"""
## 5 · Status — what is already done
""")
nb.code(rf"""
from experiments import stage_b2 as B2
B2.print_status(B2.status(synthetic={SYN}))
""")

nb.md(r"""
## 6 · The run
Runs in a separate process and streams its log here; restarts by itself after a crash while restarts make progress. ■ stops it — everything saved is kept. After a disconnect: **Run all**.

What to expect: `0 · inputs` checks and A3's fingerprints (a few minutes); per model `build …` with one line per batch (watch the width change: fp16 → tq4 → tq3), then `codes`, `answers`, `cpu`; for Qwen3 also `latency`, `reopen`, `reencode`, `delete`; then 20 lines `kill i/20 …`, the crash tests and the report.
""")
nb.code(rf"""
import sys
from experiments import stage_b2 as B2
from experiments.supervise import child_env, run_supervised
res = run_supervised([sys.executable, '-u', '-m', 'experiments.stage_b2'] + {"['--synthetic']" if LOCAL else "[]"},
                     progress=lambda: B2.progress_count(synthetic={SYN}), max_attempts=6, wait_s=30, env=child_env())
print('\nAttempts:', [(a['attempt'], a['exit_code'], a['new_results'], round(a['minutes'], 1)) for a in res['attempts']])
B2.print_status(B2.status(synthetic={SYN}))
assert res['ok'], ('Checks failed — do not proceed; send me the log above and results/b2/report.json (if written)' if res['checks_failed'] else
                   'The run stopped before the end: everything saved is kept. Fix the cause shown above if any, then run this cell again.')
""")

nb.md(rf"""
## 7 · Reading the results
* **Same answers as A5** — the store must return what Phase 1 measured: the same Hit@5 within the repository and Recall@5, question by question (≥ 99.5 % identical; float32 rounding on a different batch can change a near-tie).
* **gpu_whole / gpu_repo** — a search over all 617,892 memories / within the bug's repository on the T4, re-check included, everything the store does (filters, ids, disk reads).
* **cpu_repo** — the same within the repository on Colab's CPU, no GPU at all: **this decides B2-S (median ≤ 10 ms)**. **cpu_whole** — the whole memory on the CPU, reported only.
* **Kill loop** — `n interrupted a write` counts kills that left unfinished files behind (proof that kills landed in the middle of a change); after each, the store opened as the last committed state.

## 8 · Gate checklist
- [ ] **Tests: {N_GPU} passed** (GPU runtime)
- [ ] all checks `[PASS]`, `ALL CHECKS PASS`
- [ ] send `results/b2/report.json` and the printed report of section 6
""")
nb.save("Stage_B2_Store.ipynb", gpu="T4")
