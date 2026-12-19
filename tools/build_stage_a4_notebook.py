"""Generate notebooks/Stage_A4_EqualBudget.ipynb. Usage: python build_stage_a4_notebook.py <project_dir> N_GPU N_CPU N_SKIP [--local]"""
import sys

from nbtools import NotebookBuilder

nb = NotebookBuilder(sys.argv[1], "--local" in sys.argv)
LOCAL = nb.local
N_GPU, N_CPU, N_SKIP = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
SYN = "True" if LOCAL else "False"

nb.md(rf"""
# TurboQuant-AgentMem · Phase 1 · A4 — the equal-budget experiment
**The question:** an agent's memory has a fixed size. Is it better to keep **every** past step in compressed form, or **fewer** steps sharply?

**How:** every storage format gets exactly the same amount of memory. Each keeps as many whole past attempts as fit (in 5 fixed random orders). Then every one of the 1,500 test bug reports searches its own project's memories, and we count how often a useful past fix appears in the top 5.

| Formats compared | |
|---|---|
| full precision | fp32, fp16 |
| rounding | 8-bit, 4-bit, 1-bit (sign) |
| **TurboQuant** | 1–4 bits (no training), + re-check of the top 20 from the full copy on disk, + mean removal (2 and 3 bits) |
| trained competitors | product quantization 1–4 bits, RaBitQ 1–4 bits |
| extra X2 (Qwen3 only) | 512 numbers per memory instead of 1,024, at 2–4 bits |

**Budgets:** 1/32, 1/16, ⅛, ¼, ½ and all of what fp32 needs for every memory. **Both embedding models** from A3.
**Every rule was fixed before any compressed score existed:** `docs/AGENTMEM_P1_PROTOCOL.md` §10 (criteria), §13 (prediction), §14 (every detail).

**The deciding rule (P1-G):** with Qwen3, at the ⅛ budget, TurboQuant 3-bit must find useful fixes more often than both 8-bit and fp16 — with the whole 95 % interval of each difference above zero.

**Runtime:** needs a GPU (any: T4, L4, A100). On a T4 ≈ 2–4 h (RaBitQ runs on the CPU and is the slowest part; L4 / A100 runtimes also have more CPU cores). The fingerprints from A3 are reused — nothing is re-embedded.
**Disconnects:** every unit (one format × bits × run) is saved as soon as it is done; **Run all** continues with the next unsaved one. **Drive space:** ≈ 0.3 GB.

**Gate:** **Tests: {N_GPU} passed** on a GPU runtime, every check `[PASS]` (the checks before the run, then the 8-bit sanity check), `ALL CHECKS PASS`. Criteria print as MET / NOT MET — either answer is a result. Then send me `results/a4/report.json`, the printed report and `results/figures/a4_overview.png`.
""")

nb.md("## 0 · Environment")
nb.code(r"""
import platform, torch
print('python', platform.python_version(), '| torch', torch.__version__)
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f'GPU: {p.name} | {p.total_memory/1e9:.1f} GB')
else:
    print('No GPU — A4 needs one: Runtime → Change runtime type → T4, L4 or A100, then Run all.')
import os
print('CPU cores:', os.cpu_count())
""")
nb._drive_cell()
nb.require_previous(["experiments/agentmem_data.py", "experiments/agentmem_embed.py", "experiments/stage_a3.py",
                     "tests/test_a3_embed.py", "experiments/baselines.py"], "A3 embeddings")
nb.code(rf"""
import json, os
_p = 'results/a3{"_synthetic" if LOCAL else ""}/report.json'
assert os.path.exists(_p), f'{{_p}} not found: run the A3 notebook to the end first (same project folder).'
assert json.load(open(_p))['all_pass'], 'A3 did not pass all its checks — A4 must not start.'
print('A3 results found and passed.')
""")
nb.code(r"""
!pip -q install "transformers==5.25.0" accelerate "rouge-score==0.1.2" "faiss-cpu>=1.13.1" h5py "rouge==1.0.1" "fuzzywuzzy==0.18.0" "jieba==0.42.1" pyarrow huggingface_hub
import faiss, pyarrow, transformers
print('faiss', faiss.__version__, '| pyarrow', pyarrow.__version__, '| transformers', transformers.__version__)
""")
for rel in ("README.md", "docs/SPEC.md", "docs/ASSUMPTIONS.md", "docs/ROADMAP.md", "docs/RESULTS.md",
            "docs/AGENTMEM_P1_PROTOCOL.md"):
    nb.writefile(rel)

nb.md(r"""
## 1 · The formats — `experiments/agentmem_formats.py`
Each *unit* (format × bits × run) builds what the format stores, measures its bytes from the stored arrays, and gives the search what it needs: the reconstruction x̂ (score = ⟨q, x̂⟩, which equals the method's own estimator — checked on your data before the run) or, for RaBitQ, FAISS's own search. `experiments/baselines.py` gains the 3-bit PQ layout (2 dimensions × 64 centroids); its earlier behaviour is unchanged (Stage 7 tests).
""")
nb.writefile("experiments/baselines.py")
nb.writefile("experiments/supervise.py")
nb.writefile("experiments/agentmem_formats.py")
nb.md(r"""
## 2 · Budgets, search, metrics, statistics — `experiments/agentmem_eval.py`
Budgets in bytes (fixed overheads such as rotation matrices included), nested random orders of whole attempts, search within the repository and over the whole memory with one tie rule (equal scores → lower memory row), Hit@1/5/10, MRR@10, nDCG@10, Recall@5 against exact search, paired bootstrap.
""")
nb.writefile("experiments/agentmem_eval.py")
nb.md(r"""
## 3 · The stage — `experiments/stage_a4.py`
Inputs read-only (every A3 shard's hash verified) → checks before the run → units (decisive ones first: exact, 8-bit, TurboQuant 3-bit) → speed → report with the pre-registered decisions.
""")
nb.writefile("experiments/stage_a4.py")

nb.md(r"""
## 4 · Verification tests (A4 gate) — plus all earlier tests
| What | How |
|---|---|
| formats | 8-bit and 4-bit = FAISS ScalarQuantizer exactly; TurboQuant ⟨q, x̂⟩ = the index's estimator; mean removal = TurboQuant of x − μ, plus μ; 3-bit PQ layout, bytes and ADC; PQ 3-bit quality vs FAISS; RaBitQ per-repository = global FAISS search; ties → lower row first; Matryoshka truncation |
| budgets | every format within its budget at every budget and order; one more attempt would not fit; nested; a fixed overhead larger than the budget keeps nothing |
| answers and metrics | first kept memories = a plain loop (and the fast prefix path = the full one); Hit / MRR / nDCG on a hand case; **the whole evaluation = a naive re-implementation** for every format, scope, order and budget; re-check and Recall@5 with ties; RaBitQ's deeper search is exact |
| statistics and decisions | bootstrap interval, determinism; P1-G / P1-R / P1-U / G2 / G3 / H3 follow the written rules on constructed data |
| zero calibration (§15 D2) | the real quantizer passes; GPU-style float32 rounding passes; a quantizer that uses the other memories fails; rounding 10⁵× too large fails; the supervisor does not restart after a failed check |
| stage (generated data) | all checks pass; a rerun repeats nothing; a crash repeats only unfinished units; a failing check stops before any compressed score; a broken 8-bit baseline stops the run; altered A3 embeddings are refused |
| GPU (GPU runtime only) | the evaluation on this GPU equals the CPU's |

Skipped when it already passed for exactly this code, these library versions and this device.
""")
nb.writefile("tests/test_a4_equal_budget.py")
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
print('\nAll tests (Stages 1–8b, A1b, A3, A4): GATE PASSED')
""")

nb.md(r"""
## 5 · Status — what is already done
Reads saved files only; in a new session it shows where the run continues.
""")
nb.code(rf"""
from experiments import stage_a4 as A4
A4.print_status(A4.status(synthetic={SYN}))
""")

nb.md(r"""
## 6 · The run
Runs in a separate process and streams its log here; restarts by itself after a crash while restarts make progress. ■ stops it — everything saved is kept. After a disconnect: **Run all**.

What to expect: `0 · inputs` (loading and verifying ≈ 2.4 GB of fingerprints, a few minutes), `1 · checks before the run` (≈ 5–10 min), then one line per unit — `build … s, search + metrics … s · Recall@5 vs exact …` — and the 8-bit sanity check after its 3 runs; then the second model, the speed measurements (≈ 10 min) and the report.
""")
nb.code(rf"""
import sys, torch
from IPython.display import Image, display
from experiments import stage_a4 as A4
from experiments.supervise import child_env, run_supervised
assert torch.cuda.is_available() or {SYN}, 'A4 needs a GPU runtime (T4, L4 or A100).'
res = run_supervised([sys.executable, '-u', '-m', 'experiments.stage_a4'] + {"['--synthetic']" if LOCAL else "[]"},
                     progress=lambda: A4.progress_count(synthetic={SYN}), max_attempts=6, wait_s=30, env=child_env())
print('\nAttempts:', [(a['attempt'], a['exit_code'], a['new_results'], round(a['minutes'], 1)) for a in res['attempts']])
A4.print_status(A4.status(synthetic={SYN}))
assert res['ok'], ('Checks failed — do not proceed; send me the log above and results/a4/report.json' if res['checks_failed'] else
                   'The run stopped before the end: everything saved is kept. Fix the cause shown above if any, then run this cell again.')
display(Image(filename='results/figures/a4{"_synthetic" if LOCAL else ""}_overview.png'))
""")

nb.md(rf"""
## 7 · Reading the results
* **The table** — Hit@5 within the repository for every format at every budget (the share of bug reports with a useful past step in the top 5), and Recall@5 against exact search. Read a column top to bottom: same memory, different formats.
* **P1-G** decides Phase 2's default format. **P1-R** asks whether the second model agrees, **P1-U** whether TurboQuant matches full precision when space is not limited (alone, and with the re-check), **G2** faithfulness / size / speed, **H3** whether training helps the competitors, **§13** whether mean removal helps as predicted.
* **X1** — the fragile bug reports (only 1–5 useful memories): does any format lose the rare experiences? **X2** — 512 numbers × more bits vs 1,024 × fewer bits at equal bytes.
* **Speed** — milliseconds per search, GPU and CPU. The re-check reads from a local file the operating system may hold in its cache, so its disk time is a lower bound.

## 8 · Gate checklist
- [ ] **Tests: {N_GPU} passed** (GPU runtime)
- [ ] all checks `[PASS]`, `ALL CHECKS PASS`
- [ ] send `results/a4/report.json`, the printed report of section 6 and `results/figures/a4_overview.png`
""")
nb.save("Stage_A4_EqualBudget.ipynb", gpu="T4")
