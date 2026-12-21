"""Generate notebooks/Stage_B1_FastSearch.ipynb. Usage: python build_stage_b1_notebook.py <project_dir> N_GPU N_CPU N_SKIP [--local]"""
import sys

from nbtools import NotebookBuilder

nb = NotebookBuilder(sys.argv[1], "--local" in sys.argv)
LOCAL = nb.local
N_GPU, N_CPU, N_SKIP = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
SYN = "True" if LOCAL else "False"
SFX = "_synthetic" if LOCAL else ""

nb.md(rf"""
# TurboQuant-AgentMem · Phase 2 · B1 — a fast search over TurboQuant codes
**The problem:** Phase 1's rule works (keep every memory compressed, re-check the top few against a float16 copy on disk), but today's index is slow: **212.8 ms per search** on a T4, because it unpacks all 617,892 memories to full precision for every question. Exact float16 search takes 8.0 ms.

**What B1 builds** (`turboquant/fastsearch.py`): a GPU kernel that reads the packed codes directly — no memory is ever unpacked — and scores every memory with TurboQuant's own estimate ‖x‖·⟨Πq, c[idx]⟩. Then the top k(b) go to the re-check (80 / 40 / 20 / 10 candidates for 1–4 bits).

**What B1 measures** (`docs/AGENTMEM_P2_PROTOCOL.md` §1, fixed before any timing):

| | |
|---|---|
| correctness | scores = float64 within 2×10⁻⁵; **the same answers as A5** for all 1,500 bug reports (≥ 99.5 % identical) |
| speed (decides) | median time per search, batch 1, the float16 copy in memory, re-check included — **≤ 10 ms at every width** (B1-S) |
| speed (reported) | without re-check · with the disk cache dropped before each question ("cold") · batches of 64 |
| G2 | judged both ways: as written (plain 3-bit index) and as the rule uses it (3 bits + re-check 20) |

**Runtime:** use a **T4** (A4 and A5 ran on one; the answers are compared bit for bit). ≈ 20–30 min: loading A3's fingerprints ≈ 4 min, tests ≈ 6 min, B1 ≈ 10–15 min. A3–A5 results are only read. Two float16 copies (2.2 GB) are written to the runtime's local disk, not to Drive.
**Disconnects:** each (model, width) unit is saved when done; **Run all** continues.

**Gate:** **Tests: {N_GPU} passed** on the GPU runtime, every check `[PASS]`, `ALL CHECKS PASS`. Then send me `results/b1/report.json` and the printed report (section 5).
""")

nb.md("## 0 · Environment")
nb.code(r"""
import platform, torch
print('python', platform.python_version(), '| torch', torch.__version__)
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f'GPU: {p.name} | {p.total_memory/1e9:.1f} GB | compute capability {p.major}.{p.minor}')
    if 'T4' not in p.name:
        print('Note: A4 and A5 ran on a T4; another GPU may round float32 differently (the answer check may then fail) '
              'and its timings are not the T4 timings G2 asks for. Runtime → Change runtime type → T4 GPU.')
else:
    print('No GPU — B1 needs one: Runtime → Change runtime type → T4, then Run all.')
try:
    import triton
    print('triton', triton.__version__)
except ImportError:
    print('Triton is missing — it normally comes with PyTorch on Colab; B1 needs it.')
import os
print('CPU cores:', os.cpu_count())
""")
nb._drive_cell()
nb.require_previous(["experiments/agentmem_data.py", "experiments/agentmem_embed.py", "experiments/stage_a3.py",
                     "experiments/stage_a5.py", "tests/test_a5_rule.py"], "A5 deployment rule")
nb.code(rf"""
import json, os
for _stage, _ver in (('a3', None), ('a4', None), ('a5', {'"8d199faf0bb79515"' if not LOCAL else None})):
    _p = f'results/{{_stage}}{SFX}/report.json'
    assert os.path.exists(_p), f'{{_p}} not found: run the {{_stage.upper()}} notebook to the end first (same project folder).'
    _r = json.load(open(_p))
    assert _r['all_pass'], f'{{_stage.upper()}} did not pass all its checks — B1 must not start.'
    assert _ver is None or _r.get('version') == _ver, f'{{_stage.upper()}} report version {{_r.get("version")}} ≠ {{_ver}}'
    print(f'{{_stage.upper()}} results found and passed (version {{_r.get("version")}}).')
""")
nb.code(r"""
!pip -q install "transformers==5.25.0" accelerate "rouge-score==0.1.2" "faiss-cpu>=1.13.1" h5py "rouge==1.0.1" "fuzzywuzzy==0.18.0" "jieba==0.42.1" pyarrow huggingface_hub
import faiss, pyarrow, transformers
print('faiss', faiss.__version__, '| pyarrow', pyarrow.__version__, '| transformers', transformers.__version__)
""")
for rel in ("README.md", "docs/ROADMAP.md", "docs/RESULTS.md", "docs/AGENTMEM_P1_CONCLUSIONS.md",
            "docs/AGENTMEM_P2_PROTOCOL.md"):
    nb.writefile(rel)

nb.md(r"""
## 1 · The search — `turboquant/fastsearch.py`
* **Bit-planes:** each coordinate's b-bit code is split into b planes of 32 coordinates per 32-bit word — exactly b·d/8 bytes per memory, the same as the library's packed codes.
* **The kernel (Triton):** for a block of memories it loads the plane words, rebuilds the 32 codes of each word in registers, looks them up in the 2ᵇ-value codebook and adds up ⟨Πq, c[idx]⟩ in float32; × ‖x‖.
* **Re-check:** the top k(b) are re-scored in float64 against the float16 copy on disk, ties to the lower row — A5's re-check.

The rule's re-check depths, measured in A5, are written into `experiments/agentmem_rule.py` (1 bit 80, 2 bits 40, 3 bits 20, 4 bits 10).
""")
for rel in ("turboquant/fastsearch.py", "experiments/agentmem_rule.py"):
    nb.writefile(rel)
nb.md(r"""
## 2 · The stage — `experiments/stage_b1.py`
Per model and width: build A4's run-0 quantizer → codes → bit-planes (checked against the library's codes) → scores checked against float64 on 200 questions → block sizes chosen on 100 questions → all 1,500 questions answered (plain and re-checked) while the other 1,400 are timed → plain, cold and batch-64 timings. Then the report.
""")
nb.writefile("experiments/stage_b1.py")

nb.md(r"""
## 3 · Verification tests (B1 gate) — plus all earlier tests
| What | How |
|---|---|
| layout | bit-planes round-trip exactly (1–4 and 8 bits); the bit order; codes from an index are its codes; bytes = b·d/8 + 4 |
| scores | PyTorch path = the library's scores and float64; **Triton kernels = float64** for 1–4 bits, 1 / 3 / 16 / 37 questions, two block sizes, n not a multiple of a block |
| search | top-k = the float64 top-k |
| re-check | = A5's re-check, ties included; the disk copy reads the right rows; cache drop and warm-up work |
| stage (generated data) | passes and reproduces A5; a rerun repeats nothing; A5's files untouched; an answer that differs from A5 fails its check; missing A5 refused; a real run needs a GPU |
| GPU (GPU runtime only) | the kernels on this GPU at 50,000 × 1,024 = the PyTorch path |

Also rewritten: two earlier test files updated since A5 (`test_a5_rule.py`: the rule's depths; `test_stage6_section41.py`: a CPU-independent comparison).
""")
for rel in ("tests/test_fastsearch.py", "tests/test_a5_rule.py", "tests/test_stage6_section41.py"):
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
print('\nAll tests (Stages 1–8b, A1b, A3, A4, A5, B1): GATE PASSED')
""")

nb.md(r"""
## 4 · Status — what is already done
""")
nb.code(rf"""
from experiments import stage_b1 as B1
B1.print_status(B1.status(synthetic={SYN}))
""")

nb.md(r"""
## 5 · The run
Runs in a separate process and streams its log here; restarts by itself after a crash while restarts make progress. ■ stops it — everything saved is kept. After a disconnect: **Run all**.

What to expect: `0 · inputs` checks, loading A3's fingerprints (a few minutes), the float16 copies written to local disk, then one line per (model, width): `warm median … ms (p95 …) · plain … · cold … · batch-64 … ms/question · block {…} · score error …`. Then the report: per unit, B1-S, G2 both ways and every check.
""")
nb.code(rf"""
import sys
from experiments import stage_b1 as B1
from experiments.supervise import child_env, run_supervised
res = run_supervised([sys.executable, '-u', '-m', 'experiments.stage_b1'] + {"['--synthetic']" if LOCAL else "[]"},
                     progress=lambda: B1.progress_count(synthetic={SYN}), max_attempts=6, wait_s=30, env=child_env())
print('\nAttempts:', [(a['attempt'], a['exit_code'], a['new_results'], round(a['minutes'], 1)) for a in res['attempts']])
B1.print_status(B1.status(synthetic={SYN}))
assert res['ok'], ('Checks failed — do not proceed; send me the log above and results/b1/report.json (if written)' if res['checks_failed'] else
                   'The run stopped before the end: everything saved is kept. Fix the cause shown above if any, then run this cell again.')
""")

nb.md(rf"""
## 6 · Reading the results
* **warm** — the time a deployed memory would take per question: TurboQuant search over all 617,892 memories + re-check of the top k(b) against the float16 copy (held in memory by the operating system). **B1-S needs ≤ 10 ms at every width.**
* **plain** — the same without re-check (G2 as written measures this one).
* **cold** — the operating system's cache of the float16 copy dropped before each question, so every re-check reads Colab's disk. Reported only: Colab's disk is a network disk, not a deployment disk.
* **batch-64** — 64 questions at once, time per question: what an agent serving many requests would see.
* **Same answers as A5** — the fast search is only useful if it returns what A5 measured; ≥ 99.5 % of questions must be identical.

## 7 · Gate checklist
- [ ] **Tests: {N_GPU} passed** (GPU runtime)
- [ ] all checks `[PASS]`, `ALL CHECKS PASS`
- [ ] send `results/b1/report.json` and the printed report of section 5
""")
nb.save("Stage_B1_FastSearch.ipynb", gpu="T4")
