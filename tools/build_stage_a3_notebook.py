"""Generate notebooks/Stage_A3_Embeddings.ipynb. Usage: python build_stage_a3_notebook.py <project_dir> [--local]"""
import sys

from nbtools import NotebookBuilder

nb = NotebookBuilder(sys.argv[1], "--local" in sys.argv)
LOCAL = nb.local
N_GPU, N_CPU, N_SKIP = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])

nb.md(rf"""
# TurboQuant-AgentMem · Phase 1 · A3 — the memory set, the questions, and their embeddings
**What this stage makes** (exactly as pre-registered in `docs/AGENTMEM_P1_PROTOCOL.md`):
1. **The memory set** — every step of every past attempt (≈ 600,000 steps) from the `xml` split, each as *thought + action + the first 1,000 characters of what the agent saw*.
2. **The questions** — 1,500 bug reports the memory has never seen (whole groups of near-identical tasks held out together).
3. **The answer key** — for each question, which memories are *useful*: steps of solved attempts in the same repository whose fix shares a file with the question's fix, at the moment they work on that file.
4. **The fingerprints** — every memory and question turned into a vector by two models: **Qwen3-Embedding-0.6B** (primary, 1,024 numbers) and **gte-modernbert-base** (robustness check, 768 numbers).

Nothing here compares compression formats — that is A4. This stage only produces clean, checked inputs for it.

**Runtime.** Any GPU works (T4, L4, A100). The embedding time is set by the GPU — estimates, the log prints a measured "hours left" after the first shard:

| GPU | Qwen3-Embedding-0.6B | gte-modernbert-base | total |
|---|---|---|---|
| T4 | ≈ 4–7 h | ≈ 1–2 h | ≈ 5–9 h |
| L4 | ≈ 2–3.5 h | ≈ 0.5–1 h | ≈ 2.5–4.5 h |
| A100 | ≈ 1 h | ≈ 15–20 min | ≈ 1.5 h |

The corpus step (≈ 10–15 min) needs **no GPU**: on a CPU runtime, **Run all** builds the corpus and stops with *CORPUS READY*; then switch to a GPU runtime and **Run all** again — nothing is repeated.

**Disconnects.** Everything is saved to Drive as it is made: the corpus per data file, the embeddings in shards of 4,096 texts. After a disconnect — even on another GPU type — **Run all** continues with the next unsaved shard (at most one shard, ≈ 2–3 minutes, is repeated). **Drive space:** ≈ 3 GB.

**Gate:** **Tests: {N_GPU} passed** on a GPU runtime ({N_CPU} passed, {N_SKIP} skipped on a CPU runtime), all `[PASS]` lines, `ALL CHECKS PASS`. Then send me `results/a3/report.json`, the printed report and `results/figures/a3_overview.png`.
""")

nb.md("## 0 · Environment")
nb.code(r"""
import platform, torch
print('python', platform.python_version(), '| torch', torch.__version__)
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f'GPU: {p.name} | {p.total_memory/1e9:.1f} GB | compute capability {p.major}.{p.minor}')
    print('Native bfloat16:', p.major >= 8, '| float16 is tried first on every GPU (it is checked against float32).')
else:
    print('No GPU: this run builds and checks the corpus only (≈ 10–15 min), then asks you to switch to a GPU runtime.')
""")
nb._drive_cell()
nb.require_previous(["experiments/swesmith.py", "experiments/stage_a1_audit.py", "experiments/checkpoint.py",
                     "experiments/supervise.py", "tests/test_a1_audit.py"], "A1b data audit")
nb.code(r"""
!pip -q install "transformers==5.25.0" accelerate "rouge-score==0.1.2" "faiss-cpu>=1.13.1" h5py "rouge==1.0.1" "fuzzywuzzy==0.18.0" "jieba==0.42.1" pyarrow huggingface_hub
import pyarrow, huggingface_hub, transformers, tokenizers
print('transformers', transformers.__version__, '| tokenizers', tokenizers.__version__, '| pyarrow', pyarrow.__version__,
      '| huggingface_hub', huggingface_hub.__version__)
""")
for rel in ("README.md", "docs/SPEC.md", "docs/ASSUMPTIONS.md", "docs/ROADMAP.md", "docs/RESULTS.md",
            "docs/AGENTMEM_P1_PROTOCOL.md"):
    nb.writefile(rel)

nb.md(r"""
## 1 · The memory set, the questions and the labels — `experiments/agentmem_data.py`
Parses the 8 `xml` files (each saved as soon as it is done), keeps one copy of each conversation, leaves out attempts whose task is unknown, groups tasks with an identical bug report or bug patch (union–find), draws 1,500 groups with a fixed seed (one question each, the whole group held out), builds the memory (one row per step) and the three labels. The labels are computed twice — through a task index and row by row — and must agree on 200 questions.
""")
nb.writefile("experiments/swesmith.py")
nb.writefile("experiments/agentmem_data.py")
nb.md(r"""
## 2 · The embedding pipeline — `experiments/agentmem_embed.py`
* **Models**, pinned to one commit: Qwen3-Embedding-0.6B (last-token pooling, left padding, an instruction before each question) and gte-modernbert-base (CLS pooling, no prefixes). Inputs cut at 2,048 tokens; vectors L2-normalised, stored as float16.
* **Correctness first:** our batched pipeline must give the same vectors as the model card's own code, one text at a time in float32 (minimum cosine ≥ 0.9999).
* **Precision:** float16 is compared with float32 on 2,000 texts (mean cosine ≥ 0.9999, minimum ≥ 0.999); if it fails, bfloat16 (GPUs with native bf16), else float32. The choice is saved; every shard uses it.
* **Speed and safety:** batches by a token budget, longest texts first (memory problems show up in the first minutes, not after hours); on out-of-memory the budget halves and the batch is retried; a row that overflows is recomputed in float32 and counted.
* **Shards:** 4,096 texts each, written atomically with a manifest line (row count, content hash, time, tokens); a restart skips every saved shard; shards of a different recipe are never mixed.
""")
nb.writefile("experiments/agentmem_embed.py")
nb.writefile("experiments/agentmem_tiny.py")
nb.md(r"""
## 3 · The stage — `experiments/stage_a3.py`
Corpus → per model (Qwen3 first): reference check → precision → questions → memories → final checks (every text embedded once, finite unit vectors, a re-embedding of 250 texts gives the same vectors, overflow share ≤ 0.1 %, ρ) → report and figure.
""")
nb.writefile("experiments/stage_a3.py")

nb.md(r"""
## 4 · Verification tests (A3 gate) — plus all earlier tests
| What | How |
|---|---|
| memory text | thought, action, observation cut at 1,000 characters; the xml `OBSERVATION:` prefix not doubled; Windows line ends |
| files a step touches | editor views and edits, files named in a shell command or a thought; only files of the bug patch count |
| copies, groups, questions | first copy kept; identical reports and identical patches join tasks (empty ones never do); one question per group, the group held out whole; too-short reports never questions; the first attempt's report is the question; seeded and reproducible |
| labels | a hand-made case with a known answer for L1, L2, L3 (unsolved attempt, other repository, no shared file, step on a non-shared file); index vs row-by-row on random data |
| corpus on generated data | all checks pass; counts as generated; a crash after 3 files repeats only the other 5, with identical outputs; failing checks fail |
| encoder | tiny random models with the real architectures: batched = model card code for both models, with and without the instruction; a text alone = in a batch; truncation; out-of-memory halves the budget and finishes with the same vectors; overflowing rows recomputed in float32 |
| precision | float16 first; bfloat16 only on native GPUs; float32 when both disagree; an unsupported precision stops with advice |
| shards | a crash after 3 shards repeats only the rest; a cut-off shard is redone; a cut manifest line is harmless; altered content is detected; another recipe is moved aside, never mixed |
| whole stage | generated data + tiny models end to end: all checks pass; a rerun repeats nothing; a crash during embedding resumes; a failing corpus blocks the embeddings; a reference mismatch stops that model |
| GPU (GPU runtime only) | the float16 CUDA path agrees with float32; the whole stage on this GPU: precision chosen against float32 and runnable here, every shard in it, all checks pass, a rerun repeats nothing |

Skipped when it already passed for exactly this code and these library versions.
""")
nb.writefile("tests/test_a3_embed.py")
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
print('\nAll tests (Stages 1–8b, A1b, A3): GATE PASSED')
""")

nb.md(r"""
## 5 · Settings
Data and model files go to the runtime's local disk (fast; downloaded again in a new session only if still needed — once the corpus is built, the SWE-smith files are not needed any more). Only the results go to Drive. Both datasets and both models are public: no token needed. If an `HF_TOKEN` secret exists it is used (faster downloads), never printed.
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

SYN = "True" if LOCAL else "False"
nb.md(r"""
## 6 · Status — what is already done
Reads the saved files only. In a new session it shows where the run will continue.
""")
nb.code(rf"""
from experiments import stage_a3 as A3
A3.print_status(A3.status(synthetic={SYN}))
""")

nb.md(r"""
## 7 · The run
Runs in a separate process and streams its log here. If the process crashes (not a disconnect) it restarts by itself while restarts make progress. ■ stops it — everything saved is kept. After a disconnect: **Run all**.

What to expect in the log: `1 · corpus` (≈ 10–15 min the first time), then for each model `a · reference check` and `b · precision` (a few minutes), then `c · …` with one line every 5 shards: share of the text done, speed, **hours left**. Then `d · final checks` and the report.
""")
local_args = "['--synthetic']"
nb.code(rf"""
import sys, torch
from IPython.display import Image, display
from experiments import stage_a3 as A3
from experiments.supervise import child_env, run_supervised
GPU = torch.cuda.is_available()
args = {local_args if LOCAL else "[] if GPU else ['--corpus-only']"}
res = run_supervised([sys.executable, '-u', '-m', 'experiments.stage_a3'] + args,
                     progress=lambda: A3.progress_count(synthetic={SYN}), max_attempts=6, wait_s=30, env=child_env())
print('\nAttempts:', [(a['attempt'], a['exit_code'], a['new_results'], round(a['minutes'], 1)) for a in res['attempts']])
A3.print_status(A3.status(synthetic={SYN}))
if not GPU and not {SYN}:
    ok = res['attempts'] and res['attempts'][-1]['exit_code'] == 0 and A3.status()['corpus_ready']
    assert ok, 'The corpus step stopped before the end or failed a check: everything saved is kept. Read the log above.'
    print('\nCORPUS READY. Now: Runtime → Change runtime type → a GPU (T4, L4 or A100) → Run all. Nothing is repeated.')
else:
    assert res['ok'], ('Checks failed — do not proceed; send me the log above and results/a3/report.json' if res['checks_failed'] else
                       'The run stopped before the end: everything saved is kept. Fix the cause shown above if any, then run this cell again.')
    display(Image(filename='results/figures/a3{"_synthetic" if LOCAL else ""}_overview.png'))
""")

nb.md(rf"""
## 8 · Reading the results
* **Corpus** — conversations and steps must equal what A1b counted (23,821 and 721,566): the same data, read the same way. Questions 1,500; *tasks held out* is larger (whole groups). The memory size is what A4 compresses.
* **Labels** — coverage = share of questions with at least one useful memory (L1: solved attempts, steps on a shared file). Questions without one are counted and left out of A4's averages (protocol §5).
* **Per model** — the precision chosen and why; tokens per memory and the share cut at 2,048 tokens; GPU hours; **ρ** (offset share: how much all vectors share a common direction — high ρ is what made mean removal matter for KV caches in Stage 8, SPEC D5).
* **Signal (information only)** — average cosine of a question with its useful memories vs with random memories of the same repository. Useful memories should be closer; this is a sanity check of embeddings and labels together, not a result.
* **Checks** — the gate: reference equality, precision agreement, every text embedded exactly once, unit norms, repeatability, overflow share.

## 9 · Gate checklist
- [ ] **Tests: {N_GPU} passed** (GPU runtime)
- [ ] all `[PASS]` lines, `ALL CHECKS PASS`
- [ ] send `results/a3/report.json`, the printed report of section 7 and `results/figures/a3_overview.png`
""")
nb.save("Stage_A3_Embeddings.ipynb", gpu="T4")
