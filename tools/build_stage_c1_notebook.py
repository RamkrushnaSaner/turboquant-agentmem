"""Generate notebooks/Stage_C1_Forget.ipynb. Usage: python build_stage_c1_notebook.py <project_dir> N_GPU N_CPU N_SKIP [--local]"""
import sys

from nbtools import NotebookBuilder

nb = NotebookBuilder(sys.argv[1], "--local" in sys.argv)
LOCAL = nb.local
N_GPU, N_CPU, N_SKIP = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
SYN = "True" if LOCAL else "False"
SFX = "_synthetic" if LOCAL else ""

nb.md(rf"""
# TurboQuant-AgentMem · Phase 3 · C1 — what to forget, and five different attempts instead of one
**The problem.** Phase 2 built a store that squeezes every memory. When even that does not fit, some memories must go — and so far they went at random. That is costly: with a quarter of the memories left, a bug report finds a useful past fix 32.8 % of the time instead of 43.9 % (Qwen3). And for about one question in three (Qwen3), the five memories shown come from only one or two past attempts: like asking for five opinions and hearing the same person five times.

**What C1 measures** (`docs/AGENTMEM_P3_PROTOCOL.md` §1, fixed before any measurement), with exact search so that nothing else interferes:
1. **Different attempts:** the plain top 5 against seven ways to avoid repeats (no identical texts, at most two or one per attempt, one per task, MMR at three strengths).
2. **Forgetting:** keep 50, 25, 12.5 or 6 % of the memories. Five ways to value a memory — copies go first · kind of step (an edit is worth more than a search) · closeness to its own bug report · how often past questions used it · a small learned mix — each ranked over the whole store, per repository or per attempt. All against forgetting at random.

**How it stays honest.** About 10,700 **new questions** come from the tasks in the memory, in 10 groups. Before a group is asked, its own attempts leave the store, and the forgetting is decided *before* the group's questions are known: like an exam whose questions are sealed until the notes have been thrown away. The winners are chosen on A3's 1,500 old questions and judged on the new ones.

**Bars, fixed in advance (both models):** P3-D — Hit@5 rises by ≥ 2 points. P3-F — keeping 25 %, at least half of what random forgetting loses is recovered.

**Runtime:** a **T4** GPU (another GPU works too). ≈ 45–60 min: tests ≈ 12 min, reading A3's fingerprints ≈ 4 min, embedding ≈ 14,000 bug reports with both models ≈ 12 min, measuring ≈ 15–25 min. A3–B2b results are only read. **Disconnects:** every step is saved; **Run all** continues.

**Version of 29 December.** The first version crashed at `features`, because tasks of different repositories can share one bug report. That is fixed. Use the same project folder: the bug reports that are already embedded are kept.

**Gate:** **Tests: {N_GPU} passed**, every check `[PASS]`, `ALL CHECKS PASS`. Then send me `results/c1/report.json` and the printed report (section 5).
""")

nb.md("## 0 · Environment")
nb.code(r"""
import os, platform, torch
print('python', platform.python_version(), '| torch', torch.__version__)
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f'GPU: {p.name} | {p.total_memory/1e9:.1f} GB | compute capability {p.major}.{p.minor}')
else:
    print('No GPU — C1 needs one: Runtime → Change runtime type → T4, then Run all.')
print(f"RAM: {os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1e9:.1f} GB (C1 needs about 8) |", os.cpu_count(), 'cores')
""")
nb._drive_cell()
nb.require_previous(["experiments/agentmem_data.py", "experiments/agentmem_embed.py", "experiments/stage_a3.py",
                     "experiments/stage_a5.py", "experiments/stage_b2.py", "experiments/stage_b2b.py",
                     "agentmem/rule.py"], "B2b CPU search")
nb.code(rf"""
import json, os
for _stage, _ver in (('a3', None), ('a4', None), ('a5', {'"8d199faf0bb79515"' if not LOCAL else None})):
    _p = f'results/{{_stage}}{SFX}/report.json'
    assert os.path.exists(_p), f'{{_p}} not found: run the {{_stage.upper()}} notebook to the end first (same project folder).'
    _r = json.load(open(_p))
    assert _r['all_pass'], f'{{_stage.upper()}} did not pass all its checks — C1 must not start.'
    assert _ver is None or _r.get('version') == _ver, f'{{_stage.upper()}} report version {{_r.get("version")}} ≠ {{_ver}}'
    print(f'{{_stage.upper()}} results found and passed (version {{_r.get("version")}}).')
for _p in ('results/a5{SFX}/per_question.npz', 'results/a3{SFX}/corpus/memory.parquet', 'results/a3{SFX}/corpus/parts'):
    assert os.path.exists(_p), f'{{_p}} not found: it is written by the A3 or A5 notebook and must still be in this folder.'
print('A3 corpus and A5 per-question answers found.')
""")
nb.code(r"""
!pip -q install "transformers==5.25.0" accelerate "rouge-score==0.1.2" "faiss-cpu>=1.13.1" h5py "rouge==1.0.1" "fuzzywuzzy==0.18.0" "jieba==0.42.1" pyarrow huggingface_hub
import faiss, pyarrow, transformers
print('faiss', faiss.__version__, '| pyarrow', pyarrow.__version__, '| transformers', transformers.__version__)
""")
for rel in ("README.md", "pyproject.toml", "docs/ROADMAP.md", "docs/RESULTS.md", "docs/AGENTMEM_P2_PROTOCOL.md",
            "docs/AGENTMEM_P3_PROTOCOL.md", "CHANGELOG.md"):
    nb.writefile(rel)

nb.md(r"""
## 1 · The code
* **`experiments/agentmem_forget.py`** — the new questions and their folds; what each step did (edit, view, search, …); the five values and three scopes; the seven ways to diversify; exact search over what is kept; the measures and intervals.
* **`experiments/stage_c1.py`** — the steps, the nine checks, the choice on the old questions, the verdict on the new ones, the figure.
""")
for rel in ("experiments/agentmem_forget.py", "experiments/stage_c1.py"):
    nb.writefile(rel)

nb.md(r"""
## 2 · Verification tests — plus all earlier tests
| What | How |
|---|---|
| kinds of step | 26 real-format actions (editor calls, shell pipes, heredocs, quotes) read as intended |
| every value, for every store | equal to a plain loop over a small random memory |
| **no peeking** | everything of a fold replaced by noise: its store keeps exactly the same memories; a policy that peeks **is caught** |
| budgets | every policy keeps exactly its share; smaller stores are nested; random forgetting = A4's own orders |
| arms, search, measures | equal to a plain walk through the ranked list |
| tasks of two repositories in one group | in the small world and in the generated run (this crashed the first version) |
| learned value | minimises its loss; every question weighs the same; memories outside the store have no say |
| stage (generated data) | passes; a rerun repeats nothing; a lost step gives the same numbers; wrong labels, a wrong A4 curve and a wrong budget each fail their check |
""")
for rel in ("tests/test_agentmem_forget.py", "tests/test_stage_c1.py"):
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
print('\nAll tests (Stages 1–8b, A1b, A3, A4, A5, B1, B2, B2b, C1): GATE PASSED')
""")

nb.md(r"""
## 3 · Settings
The task files (bug patches, for the labels) and the two embedding models are downloaded to the runtime's local disk. All are public: no token needed. If an `HF_TOKEN` secret exists it is used (faster downloads), never printed.
""")
if not LOCAL:
    nb.code(r"""
import os
os.environ['TQ_LOCAL_DATA'] = '/content/hf_data'
os.environ['TQ_MODEL_CACHE'] = '/content/hf_models'
try:
    from google.colab import userdata
    _tok = userdata.get('HF_TOKEN')
    if _tok:
        os.environ['HF_TOKEN'] = _tok
        print('HF_TOKEN secret found (used for downloads).')
    del _tok
except Exception:
    print('No HF_TOKEN secret — fine, the datasets and models are public.')
""")
else:
    nb.code(r"""
import os
os.environ.setdefault('TQ_LOCAL_DATA', os.path.join(os.getcwd(), 'data_local'))
""")


nb.md(r"""
## 4 · Status — what is already done
""")
nb.code(rf"""
from experiments import stage_c1 as C1
C1.print_status(C1.status(synthetic={SYN}))
""")

nb.md(r"""
## 5 · The run
Runs in a separate process and streams its log here; restarts by itself after a crash while restarts make progress. ■ stops it — everything saved is kept. After a disconnect: **Run all**.

What to expect: `0 · inputs` and `1 · corpus` with their checks (a few minutes); per model `embed`, `features`, `tuning`; then `5 · chosen on the tuning questions`; per model `fold-0` … `fold-9` and `verify`; the report and the figure.
""")
nb.code(rf"""
import sys
from experiments import stage_c1 as C1
from experiments.supervise import child_env, run_supervised
res = run_supervised([sys.executable, '-u', '-m', 'experiments.stage_c1'] + {"['--synthetic']" if LOCAL else "[]"},
                     progress=lambda: C1.progress_count(synthetic={SYN}), max_attempts=8, wait_s=30, env=child_env())
print('\nAttempts:', [(a['attempt'], a['exit_code'], a['new_results'], round(a['minutes'], 1)) for a in res['attempts']])
C1.print_status(C1.status(synthetic={SYN}))
assert res['ok'], ('Checks failed — do not proceed; send me the log above and results/c1/report.json (if written)' if res['checks_failed'] else
                   'The run stopped before the end: everything saved is kept. Fix the cause shown above if any, then run this cell again.')
""")
nb.code(rf"""
from IPython.display import Image, display
display(Image('results/figures/c1{SFX}_forgetting.png', width=900))
""")

nb.md(rf"""
## 6 · Reading the results
* **Hit@5** — the share of bug reports whose five memories include a useful past fix. *Everything kept* is the reference for forgetting; a policy can even beat it, when what it forgets are repeats that crowded the top 5.
* **different attempts** — `useful` counts how many *different* attempts with a useful step are among the five; `depth of 5th` says how far down the ranking the store must look to find five different ones.
* **forgetting** — one line per policy, one column per share kept. The arrow marks the policy chosen on the old questions; **only that one is judged**. The others are shown so that nothing is hidden.
* **share of the loss recovered** — 0 = no better than chance, 1 = as good as forgetting nothing. The bar is 0.5 at 1/4.
* **solved attempts first** — uses a flag that is partly the answer itself, so it is shown but never judged.
* A bar that is **not met is a result too**: then random forgetting (or the plain top 5) stays, with its price measured.

## 7 · Gate checklist
- [ ] **Tests: {N_GPU} passed** (GPU runtime)
- [ ] all checks `[PASS]`, `ALL CHECKS PASS`
- [ ] send `results/c1/report.json` and the printed report of section 5 (the figure if you like)
""")
nb.save("Stage_C1_Forget.ipynb", gpu="T4")
