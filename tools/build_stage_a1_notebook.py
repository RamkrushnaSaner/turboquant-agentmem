"""Generate notebooks/Stage_A1_DataAudit.ipynb. Usage: python build_stage_a1_notebook.py <project_dir> [--local]"""
import sys

from nbtools import NotebookBuilder

nb = NotebookBuilder(sys.argv[1], "--local" in sys.argv)
LOCAL = nb.local
N_TESTS = 473

nb.md(rf"""
# TurboQuant-AgentMem · Phase 1 · A1b — data audit of SWE-smith (extended)
**Why this step.** Phase 1 asks: *with a fixed memory budget, is an agent better off remembering more (compressed) or remembering more precisely?* Before designing that experiment we check, on every row of the data, that the data can carry it. Problems found here cost minutes; found later they would cost a wasted GPU run.

**What it reads** (pinned to one commit each, so every run reads identical bytes — ASSUMPTIONS M1):
* `SWE-bench/SWE-smith-trajectories` @ 08e109b4 — coding-agent attempts: 4 splits (`tool`, `xml`, `ticks`, `train`) × 8 files.
* `SWE-bench/SWE-smith` @ ea6d7173 — the tasks: bug report and the patch that introduces the bug (its files are the files a fix must touch — ASSUMPTIONS M2).

**What it answers**
| | question | why it matters |
|---|---|---|
| 1 | Can every conversation be split into steps (thought, action, observation)? | a step is one memory; parse rate ≥ 0.999 is a gate |
| 2 | How much do the splits repeat the same tasks? | near-copies in memory and questions would inflate results |
| 3 | Can every attempt be joined to its task, and does its task text match the bug report? | questions and labels come from the task dataset |
| 4 | For a solved task, how often do *other* solved tasks in the same repository touch a shared file? | whether "a useful past fix exists" happens often enough to measure |
| 5 | How long are steps and bug reports? | the embedding models' input limits |
| 6 | How often is the agent's own patch empty or about other files? | why labels come from the task dataset |
| 7 | **A1b:** are repeated trajectory ids exact copies? is `train` a copy of `xml`? | the first run found 4,510 repeated ids; copies must count once |
| 8 | **A1b:** do solved attempts edit the files of their task's bug patch? (gate ≥ 0.8) | validates the label "a useful past fix touches the same file" |
| 9 | **A1b:** which steps touch those files? do attempts of one task share one bug report? how long is a step without its long output? | step-level labels, questions, embedding lengths |

**First run (A1):** 8 of 9 checks passed; "trajectory ids unique" failed with 4,510 repeated ids, and the agent's own patches turned out to be mostly about other files — RESULTS.md. A1b answers rows 7–9 below; the code changed, so the whole audit runs again (≈ 5–10 minutes after the download).

**Runtime:** any — **no GPU is needed** (a CPU runtime saves your GPU time). Downloads ≈ 4 GB to the runtime's local disk. Each data file's results are saved to Drive when the file is done; after a disconnect, **Run all** continues with the next file (at most one file is repeated).

**Gate:** **Tests: {N_TESTS} passed**, all `[PASS]` lines, `ALL CHECKS PASS`. Then send me `results/a1/report.json` (it includes parsed examples so I can check the parser on real data by eye) and the printed output.
""")
nb.environment(gpu=None)
nb.require_previous(["experiments/stage8b_report.py", "tests/test_stage8b_t4_recovery.py", "experiments/checkpoint.py",
                     "experiments/supervise.py"], "Stage 8b")
nb.code(r"""
!pip -q install "transformers==5.25.0" accelerate "rouge-score==0.1.2" "faiss-cpu>=1.13.1" h5py "rouge==1.0.1" "fuzzywuzzy==0.18.0" "jieba==0.42.1" pyarrow huggingface_hub
import pyarrow, huggingface_hub
print('pyarrow', pyarrow.__version__, '| huggingface_hub', huggingface_hub.__version__)
""")
for rel in ("README.md", "docs/SPEC.md", "docs/ASSUMPTIONS.md", "docs/ROADMAP.md", "docs/RESULTS.md"):
    nb.writefile(rel)

nb.md(r"""
## 1 · Reading SWE-smith — `experiments/swesmith.py`
Pinned revisions and file names; downloads; reading Parquet files a batch at a time; parsing one conversation into steps (structured tool calls and plain-text formats; SWE-agent demonstration turns skipped; an unreadable conversation is counted with its error, never guessed); the bug report inside `<pr_description>`; the files of a diff; repository, commit and bug type from a task id.
""")
nb.writefile("experiments/swesmith.py")
nb.md(r"""
## 2 · The audit — `experiments/stage_a1_audit.py`
Step A reads the task table; step B audits each trajectory file and saves its result (`results/a1/partials/`); step C aggregates, checks and reports. The SHA-256 of every data file is recorded, and a later session checks that it audits identical files.
""")
nb.writefile("experiments/stage_a1_audit.py")

nb.md(r"""
## 3 · Verification tests (A1 gate) — plus all earlier tests
| What | How |
|---|---|
| pinned data | revisions are full commit hashes; 32 + 11 file names; the task columns never include the huge test lists |
| identifiers | task ids → repository / commit / bug type (also with dots in a name); the tasks' `repo` column |
| patches | files of multi-file diffs, new and deleted files, diffs without git headers, empty patches |
| conversations | structured tool calls and plain text; several observation messages joined; instructions before the first action ignored; demonstration turns skipped; four kinds of unreadable input rejected |
| audit | records per row, the same seeded sample twice, parsed examples; the label count on a hand-made case with a known answer (shared file, other repository, identical patch, unsolved task) |
| whole run | generated files with the real schemas: all checks pass, known split overlaps found; a crash after 5 files repeats only the unfinished file and gives the same report; unreadable conversations and changed data files make their checks fail |
| A1b | files opened by the editor in its command-line, XML (either parameter order, unclosed) and JSON forms, shell edits not seen; repeated ids classified as exact copies or different conversations, copies counted once; `train` recognised as a copy; the label check fails when solved attempts edit other files |

Skipped when it already passed for exactly this code and these library versions.
""")
nb.writefile("tests/test_a1_audit.py")
nb.code(r"""
import os, platform, subprocess, sys, time
import torch, transformers
from experiments.checkpoint import code_fingerprint, read_json, write_json_atomic
os.makedirs('results', exist_ok=True)
fp = {'code': code_fingerprint('.'), 'torch': torch.__version__, 'transformers': transformers.__version__,
      'python': platform.python_version()}
stamp = read_json('results/tests_passed.json', {}) or {}
if all(stamp.get(k) == v for k, v in fp.items()) and os.path.exists('results/last_test_summary.txt'):
    print(f"Already passed for exactly this code and these library versions ({stamp['when']}) — not repeated.")
    print('Tests:', stamp['summary'])
else:
    r = subprocess.run([sys.executable, '-m', 'pytest', 'tests/', '-q', '-rs', '--color=no', '-p', 'no:cacheprovider',
                        '-W', 'ignore::scipy.integrate.IntegrationWarning'], capture_output=True, text=True)
    print(r.stdout[-8000:]); print(r.stderr[-2000:])
    summary = ([l for l in r.stdout.splitlines() if (' passed' in l or ' failed' in l)][-1:] or ['no summary line found'])[0]
    with open('results/last_test_summary.txt', 'w') as f:
        f.write(summary + '\n')
    assert r.returncode == 0, 'Gate FAILED — do not continue to the run'
    write_json_atomic('results/tests_passed.json', {**fp, 'summary': summary, 'when': time.strftime('%Y-%m-%d %H:%M')})
print('\nAll tests (Stages 1–8b, A1b): GATE PASSED')
""")

nb.md(r"""
## 4 · Settings
The data goes to the runtime's local disk (`/content/hf_data`, fast, ≈ 4 GB; downloaded again in a new session, which takes a few minutes) — only the audit's results go to Drive. Both datasets are public: no token needed. If an `HF_TOKEN` secret exists it is used (faster downloads), never printed.
""")
if not LOCAL:
    nb.code(r"""
import os
os.environ['TQ_LOCAL_DATA'] = '/content/hf_data'
try:
    from google.colab import userdata
    _tok = userdata.get('HF_TOKEN')
    if _tok:
        os.environ['HF_TOKEN'] = _tok
        print('HF_TOKEN secret found (used for downloads).')
    del _tok
except Exception:
    print('No HF_TOKEN secret — fine, the datasets are public.')
""")
else:
    nb.code(r"""
import os
os.environ.setdefault('TQ_LOCAL_DATA', os.path.join(os.getcwd(), 'data_local'))
""")

SYN = "True" if LOCAL else "False"
nb.md(r"""
## 5 · Status — what is already done
Reads the saved files only. In a new session it shows where the audit will continue.
""")
nb.code(rf"""
from experiments import stage_a1_audit as A1
A1.print_status(A1.status(synthetic={SYN}))
""")

args = "['--synthetic']" if LOCAL else "[]"
nb.md(r"""
## 6 · The audit
Runs in a separate process and streams its log here; after a crash it restarts by itself while restarts make progress (an attempt that saves nothing is tried once more, then it stops and shows the error). ■ stops it too — everything saved is kept.
""")
nb.code(rf"""
import sys
from IPython.display import Image, display
from experiments import stage_a1_audit as A1
from experiments.supervise import child_env, run_supervised
res = run_supervised([sys.executable, '-u', '-m', 'experiments.stage_a1_audit'] + {args},
                     progress=lambda: A1.progress_count(synthetic={SYN}), max_attempts=4, wait_s=20, env=child_env())
print('\nAttempts:', [(a['attempt'], a['exit_code'], a['new_results']) for a in res['attempts']])
A1.print_status(A1.status(synthetic={SYN}))
assert res['ok'], ('Audit checks failed — do not proceed' if res['checks_failed'] else
                   'The audit stopped before the end: everything saved is kept. Fix the cause shown above if any, then run this cell again.')
display(Image(filename='results/figures/a1{"_synthetic" if LOCAL else ""}_overview.png'))
""")

nb.md(rf"""
## 7 · Reading the results
* **Checks** — the gate. A parse rate below 0.999 means the parser does not understand part of the data: stop, and send me the errors listed in section 2 of the report.
* **1 · Task dataset** — size, repositories, duplicate bug reports or patches (duplicates could leak answers between the memories and the questions).
* **2 · Trajectory splits** — per split: attempts, tasks, solved share, parse rate, join to tasks, whether the task text matches the bug report, total steps (= the number of memories available), and how often a solved attempt's own patch is empty or about other files.
* **3 · Overlap** — how many tasks two splits share (if the splits are the same tasks in other formats, the experiment uses one split).
* **4 · Label feasibility** — for each solved task, how many other solved tasks in the same repository touch a shared file. "≥ 1" is the share of tasks for which a useful past fix exists at all; "P(shares a file | same repo)" shows whether the label is more specific than "same repository".
* **5 · Lengths** — step and bug-report sizes, to choose the embedding models' input lengths.
* **3b (A1b)** — repeated ids (exact copies vs different conversations), tasks whose attempts carry different bug reports, and what solved attempts edit: the share that edits a file of the bug patch (the label check), view-or-edit, no edit at all, the share of steps on those files, and whether the dataset's `patch` column matches the agent's own edits.
* **6 · Examples** — the first steps of a parsed trajectory per split, to check the parser by eye.

Nothing in this report is a result about compression; it only fixes the facts on which A2 designs the experiment.

## 8 · Gate checklist
- [ ] **Tests: {N_TESTS} passed**
- [ ] all `[PASS]` lines, `ALL CHECKS PASS`
- [ ] send `results/a1/report.json`, the printed output of section 6, and `results/figures/a1_overview.png`
""")
nb.save("Stage_A1b_DataAudit.ipynb", gpu="T4")
