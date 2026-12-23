"""Generate notebooks/Stage_B2b_CPU.ipynb. Usage: python build_stage_b2b_notebook.py <project_dir> N_GPU N_CPU N_SKIP [--local]"""
import sys

from nbtools import NotebookBuilder

nb = NotebookBuilder(sys.argv[1], "--local" in sys.argv)
LOCAL = nb.local
N_GPU, N_CPU, N_SKIP = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
SYN = "True" if LOCAL else "False"
SFX = "_synthetic" if LOCAL else ""

nb.md(rf"""
# TurboQuant-AgentMem · Phase 2 · B2b — the CPU search without the thread clash
**The problem:** B2's store passed every answer and crash test, but on Colab's CPU a search within the bug's repository took 11.99 ms, above its 10 ms target. A later test showed the likely reason: before each search, NumPy multiplied the question by the rotation using every core, and its helper thread kept spinning afterwards, holding a core just when the search needed it. Like a cook who has finished but still blocks one of the two stoves.

**What B2b changes:**
* **The fix:** the rotation and the lookup table are now computed inside the C code, without NumPy's matrix product.
* **A second layout, tested separately:** *memory-wise* codes keep each memory's own codes side by side in RAM, so picking out one repository's scattered memories costs a few neighbouring reads instead of 96 separate ones. Same size, bit-for-bit the same scores, same files on disk.

**What B2b measures** (`docs/AGENTMEM_P2_PROTOCOL.md` §3, fixed before any B2b measurement): three arms search the same store on this runtime's CPU, three rounds each:

| arm | rotation and table | codes in RAM |
|---|---|---|
| `b2` | NumPy, as B2 | plane-wise |
| `fix` | C | plane-wise |
| `fix-mem` | C | memory-wise |

* **Speed (B2b-S):** CPU within the bug's repository, median ≤ 10 ms — the same target as B2.
* **Answers (B2b-A):** the store equals B2's; scores = float64; answers = B2's saved GPU answers; 4, 2 and 1 bits; deleting and compacting.
* **Was the thread clash the cause?** A search over only 50 memories is almost pure fixed cost: confirmed if the fix at least halves it.
* **Which layout is kept** follows a rule fixed in advance.

**Runtime:** a **T4** runtime (B2's store is rebuilt on the GPU; the CPU beside it is what is timed). ≈ 25–35 min: tests ≈ 8 min, loading A3's fingerprints ≈ 4 min, B2b ≈ 12–20 min. A3–B2 results are only read. **Disconnects:** every step is saved; **Run all** continues.

**Gate:** **Tests: {N_GPU} passed**, every check `[PASS]`, `ALL CHECKS PASS`. Then send me `results/b2b/report.json` and the printed report (section 4).
""")

nb.md("## 0 · Environment")
nb.code(r"""
import platform, shutil, subprocess, torch, os
print('python', platform.python_version(), '| torch', torch.__version__)
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f'GPU: {p.name} | {p.total_memory/1e9:.1f} GB | compute capability {p.major}.{p.minor}')
    if 'T4' not in p.name:
        print('Note: B2 ran on a T4 runtime; another GPU may round float32 differently (the store check may then fail) and '
              'its CPU may differ. Runtime → Change runtime type → T4 GPU.')
else:
    print('No GPU — B2b needs one: Runtime → Change runtime type → T4, then Run all.')
try:
    import triton
    print('triton', triton.__version__)
except ImportError:
    print('Triton is missing — it normally comes with PyTorch on Colab; B2b needs it.')
cc = shutil.which('cc') or shutil.which('gcc')
print('C compiler:', subprocess.run([cc, '--version'], capture_output=True, text=True).stdout.splitlines()[0] if cc else
      'none — the CPU search needs one (Colab has gcc)')
print('CPU:', next((l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')), '?'),
      '|', os.cpu_count(), 'cores')
""")
nb._drive_cell()
nb.require_previous(["experiments/agentmem_data.py", "experiments/agentmem_embed.py", "experiments/stage_a3.py",
                     "experiments/stage_a5.py", "experiments/stage_b1.py", "turboquant/fastsearch.py",
                     "experiments/stage_b2.py", "experiments/b2_killloop.py", "agentmem/rule.py"], "B2 memory store")
nb.code(rf"""
import json, os
for _stage, _ver in (('a3', None), ('a4', None), ('a5', None), ('b2', {'"7e66b60cc9cefde2"' if not LOCAL else None})):
    _p = f'results/{{_stage}}{SFX}/report.json'
    assert os.path.exists(_p), f'{{_p}} not found: run the {{_stage.upper()}} notebook to the end first (same project folder).'
    _r = json.load(open(_p))
    assert _r['all_pass'], f'{{_stage.upper()}} did not pass all its checks — B2b must not start.'
    assert _ver is None or _r.get('version') == _ver, f'{{_stage.upper()}} report version {{_r.get("version")}} ≠ {{_ver}}'
    print(f'{{_stage.upper()}} results found and passed (version {{_r.get("version")}}).')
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
## 1 · The changes
* **`turboquant/cpu_search.c`, `cpu_search.py`** — `tq_prepare` rotates the question and builds its lookup table in C (float64 sums rounded to float32, one thread); `tq_scores_mem` scores memory-wise codes, 16 memories at a time, with the same arithmetic in the same order.
* **`agentmem/store.py`** — the search uses them; `layout="plane"` or `"memory"` picks how the codes lie in RAM (files on disk are unchanged).
* **`experiments/stage_b2b.py`** — the three arms, checks 2–6, the layout rule and the report. It removes thread variables such as `OPENBLAS_NUM_THREADS` before it starts: one of them hid the clash in our tests before B2.
""")
for rel in ("agentmem/__init__.py", "agentmem/store.py", "turboquant/cpu_search.c", "turboquant/cpu_search.py",
            "experiments/stage_b2b.py"):
    nb.writefile(rel)

nb.md(r"""
## 2 · Verification tests — plus all earlier tests
| What | How |
|---|---|
| CPU kernel | rotation and table = float64; memory-wise scores bit-for-bit equal to plane-wise ones for 1–4 bits, four dimensions, any rows, any thread count |
| **no BLAS** | the CPU search refuses to run if it calls NumPy's matrix product before the kernel |
| store | **every B2 store test runs in both layouts** — answers, re-encoding, deleting, reopening, and a failure at every file operation |
| stage (generated data) | passes; a rerun repeats nothing; a lost store is rebuilt identically; a wrong B2 answer fails its check; a store unlike B2's stops the stage; the layout rule |
""")
for rel in ("tests/test_cpu_search.py", "tests/test_agentmem_store.py", "tests/test_stage_b2b.py"):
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
print('\nAll tests (Stages 1–8b, A1b, A3, A4, A5, B1, B2, B2b): GATE PASSED')
""")

nb.md(r"""
## 3 · Status — what is already done
""")
nb.code(rf"""
from experiments import stage_b2b as BB
BB.print_status(BB.status(synthetic={SYN}))
""")

nb.md(r"""
## 4 · The run
Runs in a separate process and streams its log here; restarts by itself after a crash while restarts make progress. ■ stops it — everything saved is kept. After a disconnect: **Run all**. Please leave the runtime alone while `latency` runs (other cells would compete for its two cores).

What to expect: `0 · inputs` checks and A3's fingerprints (a few minutes); per model `build` (contents = B2's), `latency` (the arms), `scores`, `answers`; for Qwen3 also `widths` and `changes`; then the store's tests and the report.
""")
nb.code(rf"""
import sys
from experiments import stage_b2b as BB
from experiments.supervise import child_env, run_supervised
res = run_supervised([sys.executable, '-u', '-m', 'experiments.stage_b2b'] + {"['--synthetic']" if LOCAL else "[]"},
                     progress=lambda: BB.progress_count(synthetic={SYN}), max_attempts=6, wait_s=30, env=child_env())
print('\nAttempts:', [(a['attempt'], a['exit_code'], a['new_results'], round(a['minutes'], 1)) for a in res['attempts']])
BB.print_status(BB.status(synthetic={SYN}))
assert res['ok'], ('Checks failed — do not proceed; send me the log above and results/b2b/report.json (if written)' if res['checks_failed'] else
                   'The run stopped before the end: everything saved is kept. Fix the cause shown above if any, then run this cell again.')
""")

nb.md(rf"""
## 5 · Reading the results
* **within the bug's repository** — the median decides **B2b-S (≤ 10 ms)**, in the layout the rule keeps; the number in brackets is the 95th percentile (questions whose repository is large).
* **`b2 (as B2)`** — B2's old path timed again: it should land near B2's 11.99 ms. If it does not, this runtime's CPU differs from B2's, and only the arms should be compared with each other.
* **only 50 memories** — almost pure fixed cost. If `fix` at least halves it, the thread clash is confirmed on Colab.
* **Layout kept** — memory-wise if it cuts the 95th percentile by at least 20 % without slowing the medians by more than 5 %.

## 6 · Gate checklist
- [ ] **Tests: {N_GPU} passed** (GPU runtime)
- [ ] all checks `[PASS]`, `ALL CHECKS PASS`
- [ ] send `results/b2b/report.json` and the printed report of section 4
""")
nb.save("Stage_B2b_CPU.ipynb", gpu="T4")
