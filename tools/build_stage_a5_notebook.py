"""Generate notebooks/Stage_A5_Rule.ipynb. Usage: python build_stage_a5_notebook.py <project_dir> N_GPU N_CPU N_SKIP [--local]"""
import sys

from nbtools import NotebookBuilder

nb = NotebookBuilder(sys.argv[1], "--local" in sys.argv)
LOCAL = nb.local
N_GPU, N_CPU, N_SKIP = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
SYN = "True" if LOCAL else "False"
SFX = "_synthetic" if LOCAL else ""

nb.md(rf"""
# TurboQuant-AgentMem · Phase 1 · A5 — the deployment rule
**The question:** A4 showed *that* keeping every memory compressed beats keeping fewer sharply. A5 turns that into a **rule a builder can follow**: given how much RAM the memory may use, which format, how many bits, and how deep to re-check — and checks that the rule is not fitted to noise.

**The rule** (`docs/AGENTMEM_P1_PROTOCOL.md` §16, fixed before any A5 number):
1. everything fits at fp16 → fp16, exact search (no compression);
2. otherwise TurboQuant at the **largest bit width that keeps every memory**, re-checking the top *k* candidates against the float16 copy on disk;
3. nothing fits → TurboQuant 1 bit on the memories that fit;
4. option, Matryoshka models only: 2 bits → half the dimensions at 4 bits — kept only if it earns its place.

**What runs:**

| Part | What | Needs |
|---|---|---|
| A · re-analysis | A4's saved per-question results: the rule against fp16, 8-bit and the best format in hindsight at every budget, a split-half check, exact vs compressed search | CPU, minutes |
| B · re-check sweep | TurboQuant 1–4 bits × 3 runs × both models, re-checking 10 / 20 / 40 / 80 / 160 candidates (and none): how deep must the re-check go for Recall@5 ≥ 0.99? | GPU |
| C · diagnostic | why exact search sometimes finds fewer useful fixes than compressed search: does it fill the top 5 with near-duplicate steps of one attempt? | from B |

**Exploratory:** the rule was designed after seeing A4. A5 can show it is consistent with A4's data and not fitted to noise; only new data (Phase 2) can test it. The pre-registered decision stands either way: TurboQuant is Phase 2's default format.

**Runtime:** use a **T4** — A4 ran on one, so the reproduction check can compare answers bit for bit. ≈ 30–45 min (loading A3's fingerprints ≈ 5 min, the tests ≈ 5 min, the sweep ≈ 15–25 min). Nothing is re-embedded and A3 / A4 results are only read.
**Disconnects:** each sweep unit is saved when done; **Run all** continues with the next one. **Drive space:** ≈ 50 MB.

**Gate:** **Tests: {N_GPU} passed** on a GPU runtime, every check `[PASS]` (including *the sweep reproduces A4*), `ALL CHECKS PASS`. Then send me `results/a5/report.json`, `results/a5/per_question.npz`, the printed report and `results/figures/a5_rule.png`.
""")

nb.md("## 0 · Environment")
nb.code(r"""
import platform, torch
print('python', platform.python_version(), '| torch', torch.__version__)
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f'GPU: {p.name} | {p.total_memory/1e9:.1f} GB')
    if 'T4' not in p.name:
        print('Note: A4 ran on a T4. Another GPU can round float32 differently, so a few answers may differ from A4 '
              'and the reproduction check may fail. Runtime → Change runtime type → T4 GPU is safest.')
else:
    print('No GPU — A5 needs one: Runtime → Change runtime type → T4, then Run all.')
import os
print('CPU cores:', os.cpu_count())
""")
nb._drive_cell()
nb.require_previous(["experiments/agentmem_data.py", "experiments/agentmem_embed.py", "experiments/stage_a3.py",
                     "experiments/agentmem_formats.py", "experiments/agentmem_eval.py", "experiments/stage_a4.py",
                     "tests/test_a4_equal_budget.py"], "A4 equal-budget")
nb.code(rf"""
import json, os
for _stage in ('a3', 'a4'):
    _p = f'results/{{_stage}}{SFX}/report.json'
    assert os.path.exists(_p), f'{{_p}} not found: run the {{_stage.upper()}} notebook to the end first (same project folder).'
    _r = json.load(open(_p))
    assert _r['all_pass'], f'{{_stage.upper()}} did not pass all its checks — A5 must not start.'
    print(f'{{_stage.upper()}} results found and passed (version {{_r.get("version")}}).')
""")
nb.code(r"""
!pip -q install "transformers==5.25.0" accelerate "rouge-score==0.1.2" "faiss-cpu>=1.13.1" h5py "rouge==1.0.1" "fuzzywuzzy==0.18.0" "jieba==0.42.1" pyarrow huggingface_hub
import faiss, pyarrow, transformers
print('faiss', faiss.__version__, '| pyarrow', pyarrow.__version__, '| transformers', transformers.__version__)
""")
for rel in ("README.md", "docs/ROADMAP.md", "docs/RESULTS.md", "docs/AGENTMEM_P1_PROTOCOL.md"):
    nb.writefile(rel)

nb.md(r"""
## 1 · The rule — `experiments/agentmem_rule.py`
`choose_format(n, d, ram_bytes)` → format, bits, dimensions, re-check depth, and whether every memory fits. Bytes are counted exactly as in A4: the rotation matrix and codebook held in RAM, plus per memory the code, a float32 norm and an 8-byte id. The float16 copy for re-checking lives on disk.
""")
nb.writefile("experiments/agentmem_rule.py")
nb.md(r"""
## 2 · The stage — `experiments/stage_a5.py`
A4's code is written again unchanged (its version must stay `bc0476cb59f5eac9`, the code that wrote A4's results). Inputs read-only (every A3 shard's hash verified, A4's report and units only read) → checks before the run → sweep units (exact and TurboQuant 3-bit run 0 first, then the reproduction check) → report.
""")
for rel in ("experiments/baselines.py", "experiments/supervise.py", "experiments/agentmem_formats.py",
            "experiments/agentmem_eval.py", "experiments/stage_a4.py", "experiments/stage_a5.py"):
    nb.writefile(rel)

nb.md(r"""
## 3 · Verification tests (A5 gate) — plus all earlier tests
| What | How |
|---|---|
| re-check | from precomputed exact scores = A4's re-check, ties included; Recall@5 never falls as the depth grows |
| sweep | every depth, scope and question = a naive re-implementation; plain and re-check-20 = A4's own evaluation |
| the rule | its picks at A4's six budgets for both models; fp16 boundary; fallback; Matryoshka option; no disk copy → no re-check; its byte formulas = A4's |
| analysis | k(b) = smallest depth reaching 0.99 on every model; split-half regret; bootstrap gap; the readings of §16 on constructed data |
| stage (generated data) | all checks pass and A4's files are untouched; a rerun repeats nothing; a crash repeats only unfinished units; a sweep that does not reproduce A4 stops after 2 units; an altered or missing A4 is refused; a real run requires A4's version |
| GPU (GPU runtime only) | the sweep on this GPU equals the CPU's |

Skipped when it already passed for exactly this code, these library versions and this device.
""")
nb.writefile("tests/test_a5_rule.py")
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
print('\nAll tests (Stages 1–8b, A1b, A3, A4, A5): GATE PASSED')
""")

nb.md(r"""
## 4 · Status — what is already done
Reads saved files only; in a new session it shows where the run continues.
""")
nb.code(rf"""
from experiments import stage_a5 as A5
A5.print_status(A5.status(synthetic={SYN}))
""")

nb.md(r"""
## 5 · The run
Runs in a separate process and streams its log here; restarts by itself after a crash while restarts make progress. ■ stops it — everything saved is kept. After a disconnect: **Run all**.

What to expect: `0 · A4: [PASS] …`, loading and verifying A3's fingerprints (a few minutes), `1 · checks before the run` (A4's tables rebuilt from its units must equal its report), then one line per unit — `build … s, search + re-checks … s · Recall@5 k=0 …, k=10 …, …` — with the **reproduction check after the first two units**; then the second model and the report.
""")
nb.code(rf"""
import sys, torch
from IPython.display import Image, display
from experiments import stage_a5 as A5
from experiments.supervise import child_env, run_supervised
assert torch.cuda.is_available() or {SYN}, 'A5 needs a GPU runtime (T4).'
res = run_supervised([sys.executable, '-u', '-m', 'experiments.stage_a5'] + {"['--synthetic']" if LOCAL else "[]"},
                     progress=lambda: A5.progress_count(synthetic={SYN}), max_attempts=6, wait_s=30, env=child_env())
print('\nAttempts:', [(a['attempt'], a['exit_code'], a['new_results'], round(a['minutes'], 1)) for a in res['attempts']])
A5.print_status(A5.status(synthetic={SYN}))
assert res['ok'], ('Checks failed — do not proceed; send me the log above and results/a5/report.json (if written)' if res['checks_failed'] else
                   'The run stopped before the end: everything saved is kept. Fix the cause shown above if any, then run this cell again.')
display(Image(filename='results/figures/a5{SFX}_rule.png'))
""")

nb.md(rf"""
## 6 · Reading the results
* **Re-check depth k(b)** — for each bit width, the fewest candidates that must be re-checked so the top 5 match exact search ≥ 99 % of the time, on both models. This is the rule's re-check setting.
* **The rule at A4's budgets** — its pick at each budget and its Hit@5 minus fp16, minus 8-bit and minus the best A4 format at that budget (chosen in hindsight, so that comparison flatters the competitor). **Held-out regret** is the fair version: pick the winner on half the bug reports, score it on the other half. ≤ 0.01 means the rule is as good as choosing in hindsight.
* **Exact vs compressed** — whether compressed search really finds useful fixes more often than exact search (seen on gte-modernbert in A4), or that was noise.
* **Diagnostic** — whether compressed search spreads its top 5 over more distinct attempts, and whether that is where its extra useful fixes come from.
* **Matryoshka option** — kept only if half the dimensions at 4 bits beats full dimensions at 2 bits, both re-checked.

## 7 · Gate checklist
- [ ] **Tests: {N_GPU} passed** (GPU runtime)
- [ ] all checks `[PASS]`, `ALL CHECKS PASS`
- [ ] send `results/a5/report.json`, `results/a5/per_question.npz`, the printed report of section 5 and `results/figures/a5_rule.png`
""")
nb.save("Stage_A5_Rule.ipynb", gpu="T4")
