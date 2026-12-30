"""Generate notebooks/Stage_C2_Store.ipynb. Usage: python build_stage_c2_notebook.py <project_dir> N_GPU N_CPU N_SKIP [--local]"""
import sys

from nbtools import NotebookBuilder

nb = NotebookBuilder(sys.argv[1], "--local" in sys.argv)
LOCAL = nb.local
N_GPU, N_CPU, N_SKIP = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
SYN = "True" if LOCAL else "False"
SFX = "_synthetic" if LOCAL else ""

nb.md(rf"""
# TurboQuant-AgentMem · Phase 3 · C2 — five different tasks, and forgetting, in the real store
**Where we are.** C1 measured two things with *exact* search: showing at most **one memory per past task** finds a useful fix about 3 points more often, and when memories must go, throwing out **random single steps** is as good as any clever rule we tried. C2 puts both into the real store — compressed, on disk, crash-safe — and checks that nothing is lost on the way.

**What is new in the store**
* `search(…, distinct=True)` — like asking five *different* colleagues instead of the same one five times.
* `forget(keep=0.5)` — a fixed lottery number per memory decides who stays. Because the number never changes, the result is the same whether memories arrived in 20 batches or all at once.
* `create(…, when_full="forget")` — a store that would overflow even at 1 bit per number forgets by itself instead of refusing. Like a shelf that clears a tenth of its space when it is full, so it need not tidy up for every new book.
* The re-check from disk is now done in C: 640 candidates in 0.6 ms instead of 1.9 ms on the machine it was written on (made-up vectors).

**What C2 measures** (`docs/AGENTMEM_P3_PROTOCOL.md` §2, pushed to GitHub before this code existed)
| | Bar |
|---|---|
| **C2-A** answers | with one memory per task the store agrees with exact search: Recall@5 ≥ 0.99, Hit@5 within 0.005 — at 4, 3, 2 and 1 bits, and for stores that had to forget |
| **C2-D** different tasks | ≥ 0.02 more Hit@5 than the plain top 5, in the store itself |
| **C2-E** equal RAM | in 1/16 of the RAM, everything at 1 bit beats the *best case* of 8-bit and of float16 — now that they, too, forget single steps and show one memory per task |
| **C2-F / C2-R** | forgets within its budget, the expected memories in any order of arrival; survives 20 × `kill -9` and a failure at every file operation |
| **C2-S** speed | median ≤ 10 ms per question, CPU and GPU |

C2-E is the interesting one: it is the fairest test so far of the project's main claim, and I do not know how it will come out.

**Runtime:** a **T4** GPU (another GPU works too), ≈ 70–85 min: tests ≈ 20 min, reading A3's fingerprints ≈ 4 min, measuring ≈ 45–60 min (an estimate: this stage has not run on a T4 yet). A3–C1 results are only read. **Disconnects:** every step is saved; **Run all** continues; a store lost with the runtime is filled again.

**Gate:** **Tests: {N_GPU} passed**, every check `[PASS]`, `ALL CHECKS PASS`. Then send me `results/c2/report.json` and the printed report (section 4).
""")

nb.md("## 0 · Environment")
nb.code(r"""
import os, platform, shutil, torch
print('python', platform.python_version(), '| torch', torch.__version__)
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f'GPU: {p.name} | {p.total_memory/1e9:.1f} GB | compute capability {p.major}.{p.minor}')
else:
    print('No GPU — C2 needs one: Runtime → Change runtime type → T4, then Run all.')
print(f"RAM: {os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1e9:.1f} GB (C2 needs about 9) |", os.cpu_count(), 'cores |',
      f"free disk {shutil.disk_usage('/tmp').free / 1e9:.0f} GB (C2 needs about 12)")
""")
nb._drive_cell()
nb.require_previous(["experiments/agentmem_forget.py", "experiments/stage_c1.py", "experiments/stage_b2.py",
                     "experiments/stage_b2b.py", "experiments/agentmem_rule.py", "tests/test_stage_c1.py"], "C1 forgetting")
nb.code(rf"""
import json, os
for _stage, _ver in (('a3', None), ('a4', None), ('a5', {'"8d199faf0bb79515"' if not LOCAL else None}), ('b2', None),
                     ('c1', {'"d5afe0762585d5ea"' if not LOCAL else None})):
    _p = f'results/{{_stage}}{SFX}/report.json'
    assert os.path.exists(_p), f'{{_p}} not found: run the {{_stage.upper()}} notebook to the end first (same project folder).'
    _r = json.load(open(_p))
    assert _r['all_pass'], f'{{_stage.upper()}} did not pass all its checks — C2 must not start.'
    assert _ver is None or _r.get('version') == _ver, f'{{_stage.upper()}} report version {{_r.get("version")}} ≠ {{_ver}}'
    print(f'{{_stage.upper()}} results found and passed (version {{_r.get("version")}}).')
for _p in ('results/c1{SFX}/per_question.npz', 'results/c1{SFX}/corpus/columns.npz', 'results/c1{SFX}/emb', 'results/a3{SFX}/corpus/memory.parquet',
           'results/b2{SFX}/qwen3-0.6b/answers_3.npz', 'results/b2{SFX}/gte-modernbert/answers_3.npz'):
    assert os.path.exists(_p), f'{{_p}} not found: it is written by an earlier notebook and must still be in this folder.'
print('C1 questions and embedded bug reports, and B2 answers found.')
""")
nb.code(r"""
!pip -q install "transformers==5.25.0" accelerate "rouge-score==0.1.2" "faiss-cpu>=1.13.1" h5py "rouge==1.0.1" "fuzzywuzzy==0.18.0" "jieba==0.42.1" pyarrow huggingface_hub
import faiss, pyarrow, transformers
print('faiss', faiss.__version__, '| pyarrow', pyarrow.__version__, '| transformers', transformers.__version__)
""")
for rel in ("README.md", "docs/ROADMAP.md", "docs/RESULTS.md", "docs/AGENTMEM_P1_CONCLUSIONS.md", "docs/AGENTMEM_P3_PROTOCOL.md",
            "CHANGELOG.md"):
    nb.writefile(rel)

nb.md(r"""
## 1 · The code
* **`agentmem/store.py`, `agentmem/rule.py`** — the store with task labels, one memory per task, forgetting. Stores written before still open.
* **`turboquant/cpu_search.c`, `.py`** — the C kernel, now also with the re-check: exact scores of the candidates straight from the files.
* **`experiments/agentmem_exact.py`** — what the store is held against, written separately: exact search with one memory per task, and what a store that forgets must still contain.
* **`experiments/stage_c2.py`**, `experiments/b2_killloop.py` — the steps, the eight checks, the verdict; the kill loop now also with forgetting.
""")
for rel in ("agentmem/rule.py", "agentmem/store.py", "turboquant/cpu_search.c", "turboquant/cpu_search.py",
            "experiments/agentmem_exact.py", "experiments/b2_killloop.py", "experiments/stage_c2.py"):
    nb.writefile(rel)

nb.md(r"""
## 2 · Verification tests — plus all earlier tests
| What | How |
|---|---|
| one memory per task | equal to a walk through the complete exact ranking in plain Python (exact search, 1 and 3 bits); a task that fills the whole first re-check does not hide the others |
| forgetting | what is kept equals a separate implementation in plain integers; 20 batches, 7 batches and one shot keep the same memories with the same codes; within budget after every add |
| crashes | a failure at **every** file operation of `forget`, of an `add` that forgets and of a budget cut that forgets; 6 × `kill -9` while forgetting |
| re-check in C | every one of the 63,488 finite float16 values converted exactly; equal vectors tie exactly; a file that ends too early raises an error |
| old stores | a store written before C2 opens and answers as before |
| stage (generated data) | passes; a rerun repeats nothing; lost stores are filled again with the same numbers; a leak, a wrong forgetting rule and changed plain answers **are each caught** |
""")
for rel in ("tests/test_agentmem_store.py", "tests/test_cpu_search.py", "tests/test_agentmem_exact.py",
            "tests/test_b2_killloop.py", "tests/test_stage_c2.py"):
    nb.writefile(rel)
nb.code(r"""
import os, platform, re, subprocess, sys, time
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
        print('\n==== Failing tests (send me everything from here on) ====')
        print('\n'.join(failed))
        print('--- what went wrong, and where:')
        print('\n'.join([l for l in r.stdout.splitlines() if re.match(r'E   |(tests|experiments|agentmem|turboquant)/\S+:\d+: ', l)][:40]))
    assert r.returncode == 0, 'Gate FAILED — do not continue to the run'
    write_json_atomic('results/tests_passed.json', {**fp, 'summary': summary, 'when': time.strftime('%Y-%m-%d %H:%M')})
print('\nAll tests (Stages 1–8b, A1b, A3, A4, A5, B1, B2, B2b, C1, C2): GATE PASSED')
""")

nb.md(rf"""
## 3 · Status — what is already done
No download and no token: C2 uses the embeddings of A3 and C1.
""")
nb.code(rf"""
from experiments import stage_c2 as C2
C2.print_status(C2.status(synthetic={SYN}))
""")

nb.md(r"""
## 4 · The run
Runs in a separate process and streams its log here; restarts by itself after a crash while restarts make progress. ■ stops it — everything saved is kept. After a disconnect: **Run all**.

What to expect: `0 · inputs`; per model `build` (every memory at 1 bit), `tune-ref`, `tune-4` … `tune-1`; then `chosen on the tuning questions`; per model `f32` and `f64` (stores that must forget), `fold-0` … `fold-9` (the new questions), `reopen`; for Qwen3 `latency`; the kill loop; the report.
""")
nb.code(rf"""
import sys
from experiments import stage_c2 as C2
from experiments.supervise import child_env, run_supervised
res = run_supervised([sys.executable, '-u', '-m', 'experiments.stage_c2'] + {"['--synthetic']" if LOCAL else "[]"},
                     progress=lambda: C2.progress_count(synthetic={SYN}), max_attempts=8, wait_s=30, env=child_env())
print('\nAttempts:', [(a['attempt'], a['exit_code'], a['new_results'], round(a['minutes'], 1)) for a in res['attempts']])
C2.print_status(C2.status(synthetic={SYN}))
assert res['ok'], ('Checks failed — do not proceed; send me the log above and results/c2/report.json (if written)' if res['checks_failed'] else
                   'The run stopped before the end: everything saved is kept. Fix the cause shown above if any, then run this cell again.')
""")

nb.md(rf"""
## 5 · Reading the results
* **the store** — one line per store. `Hit@5` is what the store finds, `exact` what a perfect search over the same memories finds: the two should be almost equal. `full-1` holds everything at 1 bit; `f32` and `f64` had 1/32 and 1/64 of the RAM and had to forget.
* **one per task − plain** — how much more often a useful fix is found when no task appears twice. The interval should stay above 0.
* **equal RAM** — for each budget: ours, then what 8-bit and float16 reach in their best case. A margin whose interval includes 0 means *no proven difference*.
* **L2** — a looser rule for "useful" (any step of a successful attempt on the same file).
* **ms per question** — `first re-check` is how many candidates are read from disk at first; more are read only when five different tasks are not among them.
* **NOT MET is a result too.** Then the store still works, and the README says what does not hold.

## 6 · Gate checklist
- [ ] **Tests: {N_GPU} passed** (GPU runtime)
- [ ] all checks `[PASS]`, `ALL CHECKS PASS`
- [ ] send `results/c2/report.json` and the printed report of section 4; `results/c2/per_question.npz` as well if it uploads easily
""")
nb.save("Stage_C2_Store.ipynb", gpu="T4")
