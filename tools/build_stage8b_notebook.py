"""Generate the Stage 8b notebooks. Usage: python build_stage8b_notebook.py <project_dir> [--local] [--t4]
Without --t4: notebooks/Stage_08b_LongBench.ipynb (L4); with --t4: notebooks/Stage_08b_LongBench_T4.ipynb."""
import base64
import hashlib
import os
import sys

from nbtools import NotebookBuilder

nb = NotebookBuilder(sys.argv[1], "--local" in sys.argv)
LOCAL = nb.local
T4 = "--t4" in sys.argv
N_TESTS = 444
PROFILE, GPU = ("t4", "T4") if T4 else ("l4", "L4")
SFX = "_t4" if T4 else ""
NIAH_N, LB_N = (650, 2340) if T4 else (910, 2340)

if T4:
    nb.md(rf"""
# TurboQuant · Stage 8b on a **T4** — Needle test and LongBench-E on Llama-3.2-3B (§4.2, §4.3, Table 1)
**Why this stage.** Stage 8a2 found that the paper's method loses the hidden sentence on two Qwen models because every cached key carries a large shared offset; removing the prompt's mean first (our extension, A28 — not the paper's method) fixed it. This stage tests a model from the **paper's own family**, Llama-3.2-3B-Instruct, on both of the paper's KV-cache experiments — the working-memory half of the TurboQuant-AgentMem goal (criteria G1 for the paper's method, G1c for ours).

**T4 settings (A32, fixed before the run).** The T4 has 15 GB and no native bf16, so: the model runs in **fp16** after a check that fp16 gives the same next tokens as fp32 (step 0); the needle test goes up to **32k** tokens (4k, 8k, 16k, 24k, 32k); **LongBench-E is unchanged** (same 390 documents, same 31,500-token limit, LongBench's own scoring). When a long prompt leaves too little GPU memory, the exact memory copy waits in CPU RAM while each compressed version is built (identical answers, tested).

| step | what | answers | time on a T4 (estimate) |
|---|---|---|---|
| 0 | fp16 = fp32 check on 5 short prompts | — | ≈ 5 min |
| 1 | checks on one 8k-token prompt (offset ρ, plumbing, theory) | — | ≈ 2 min |
| 2 | Needle-In-A-Haystack: 5 lengths × 10 depths × 13 configurations | {NIAH_N} | ≈ 1 h |
| 3 | A15: which key/value variant pair LongBench-E uses | — | — |
| 4 | LongBench-E: 13 tasks × 30 documents × 6 configurations | {LB_N} | ≈ 6–9 h |
| 5 | report, figures, tables | — | ≈ 1 min |

**Total ≈ 7–10 hours ≈ 8–12 compute units** (≈ 1.2 units per hour). The status cell (section 5) shows the time left from the speed actually measured.

**Nothing finished is ever lost or repeated.** Every answer is written to your Drive the moment it exists; finished steps and settings are kept in a state file; a cut-off line is repaired. If the run crashes inside a live session it restarts by itself (only while restarts make progress). If Colab disconnects, or you stop it to continue another day: reconnect, choose the T4, **Run all** — the tests are not repeated if the code is unchanged, and the run continues from the last saved answer. Keep the tab open (Colab Pro does not run in the background) and **disconnect the runtime when you stop** so it does not keep using units.

**Before you start (once):** on huggingface.co open `meta-llama/Llama-3.2-3B-Instruct`, accept Meta's licence and wait for the approval e-mail; create a **Read** token and add it in Colab's **Secrets** panel (key icon) as `HF_TOKEN`, with notebook access on. Never paste the token into a cell or a chat. If access has not come through, set `TQ_MODEL = 'smollm3-3b'` in section 4.

**Gate:** **GPU: Tesla T4**, **Tests: {N_TESTS} passed**, the model line, `[PASS]` on the fp16 lines, grids `{NIAH_N}/{NIAH_N}` and `{LB_N}/{LB_N}`, report ends with `ALL CHECKS PASS`. Criteria G1 / G1c are *findings*, reported whichever way they come out.
""")
else:
    nb.md(rf"""
# TurboQuant · Stage 8b — Needle test and LongBench-E on Llama-3.2-3B (§4.2, §4.3, Table 1)
**Why this stage.** Stage 8a2 found that the paper's method loses the hidden sentence on two Qwen models because every cached key carries a large shared offset; removing the prompt's mean first (our extension, A28 — not the paper's method) fixed it. Both models were Qwen. This stage tests a model from the **paper's own family**, Llama-3.2-3B-Instruct (a smaller sibling of the paper's Llama-3.1-8B), on both of the paper's KV-cache experiments — the working-memory half of the TurboQuant-AgentMem goal (criteria G1, G1c). On a T4, use `Stage_08b_LongBench_T4.ipynb` instead.

| step | what | answers | time on an L4 (estimate) |
|---|---|---|---|
| 1 | checks on one 8k-token prompt (offset ρ, plumbing, theory) | — | ≈ 1 min |
| 2 | Needle-In-A-Haystack: 7 lengths (4k–48k) × 10 depths × 13 configurations | {NIAH_N} | ≈ 1 h |
| 3 | A15: which key/value variant pair LongBench-E uses | — | — |
| 4 | LongBench-E: 13 tasks × 30 documents × 6 configurations, scored by LongBench's own code | {LB_N} | ≈ 5–7 h |
| 5 | report, figures, tables | — | ≈ 1 min |

**Total ≈ 6–8 hours ≈ 10–13 compute units** (≈ 1.7 units per hour). **GPU:** Runtime → Change runtime type → **L4** (the model runs in bfloat16, which the T4 lacks).

**Nothing finished is ever lost or repeated.** Every answer is written to your Drive the moment it exists; finished steps and settings are kept in a state file. If the run crashes inside a live session it restarts by itself (only while restarts make progress). If Colab disconnects, or you stop it to continue another day: reconnect, choose the L4, **Run all** — it continues from the last saved answer. Keep the tab open and **disconnect the runtime when you stop**.

**Llama access (once):** accept Meta's licence on `meta-llama/Llama-3.2-3B-Instruct` at huggingface.co; add a **Read** token in Colab's **Secrets** panel as `HF_TOKEN` (notebook access on). Never paste the token into a cell or a chat. Without access, set `TQ_MODEL = 'smollm3-3b'` in section 4.

**Gate:** **GPU: NVIDIA L4**, **Tests: {N_TESTS} passed**, the model line, grids `{NIAH_N}/{NIAH_N}` and `{LB_N}/{LB_N}`, report ends with `ALL CHECKS PASS`.
""")
nb.environment(gpu=GPU)
nb.require_previous(["experiments/stage8a2_report.py", "tests/test_stage8a2_diagnosis.py"], "Stage 8a2")
nb.code(r"""
!pip -q install "transformers==5.25.0" accelerate "rouge-score==0.1.2" "faiss-cpu>=1.13.1" h5py "rouge==1.0.1" "fuzzywuzzy==0.18.0" "jieba==0.42.1"
import transformers, faiss
print('transformers', transformers.__version__, '| faiss', faiss.__version__)
""")
for rel in ("README.md", "docs/SPEC.md", "docs/ASSUMPTIONS.md", "docs/ROADMAP.md", "docs/RESULTS.md"):
    nb.writefile(rel)

nb.md(r"""
## 1 · LongBench's own code (vendored unchanged) and our runner — `experiments/longbench.py`
`experiments/longbench_official/` holds files from github.com/THUDM/LongBench @ 2e00731f (MIT licence), byte for byte: the task prompts, generation lengths, the metrics and the scoring script `eval.py` (imported as they are, so every score is computed by LongBench's code), and the generation script `pred.py` (kept as text — the tests compare our generation rules with it). Their SHA-256 hashes are checked here, by the tests and by the report.

`longbench.py` downloads the LongBench data (pinned revision), draws the seeded sample (10 documents per length bucket 0–4k / 4–8k / 8k+ per task), builds each input exactly as `pred.py` does (cut the middle if longer than 31,500 tokens; no chat format for six tasks; for samsum, stop at a newline but not on the first token), runs every configuration from one exact prefill, and saves each answer at once.
""")
nb.code("""
import os
os.makedirs('experiments/longbench_official', exist_ok=True)
""")
for rel in ("experiments/longbench_official/__init__.py", "experiments/longbench_official/NOTICE.md"):
    nb.writefile(rel)
OFFICIAL = ("LICENSE", "metrics.py", "eval.py", "pred.py", "dataset2prompt.json", "dataset2maxlen.json",
            "model2maxlen.json")
blobs = []
for f in OFFICIAL:
    with open(os.path.join(sys.argv[1], "experiments/longbench_official", f), "rb") as fh:
        raw = fh.read()
    b64 = base64.b64encode(raw).decode()
    lines = "\n".join(b64[i:i + 100] for i in range(0, len(b64), 100))
    blobs.append(f"    {f!r}: ({hashlib.sha256(raw).hexdigest()!r}, \"\"\"\n{lines}\n\"\"\"),")
nb.code("""
# LongBench's files, byte for byte (base64: Jupyter would drop metrics.py's whitespace-only line). Readable at
# https://github.com/THUDM/LongBench/tree/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench
import base64, hashlib, os
FILES = {
""" + "\n".join(blobs) + """
}
for name, (sha, b64) in FILES.items():
    raw = base64.b64decode(b64)
    assert hashlib.sha256(raw).hexdigest() == sha, name
    with open(os.path.join('experiments/longbench_official', name), 'wb') as f:
        f.write(raw)
    print(f'{name:<22} {len(raw):>6} bytes · sha256 {sha[:16]}…')
""")
nb.writefile("experiments/longbench.py")

nb.md(r"""
## 2 · Models, memory plan, saving and the report
* `llm.py` — `ExactStore`: the exact memory copy of one prompt, from which every configuration's cache is built. When a long prompt leaves too little GPU memory for a second copy, the exact copy waits in CPU RAM and each configuration's cache is built on the GPU one layer at a time; after an out-of-memory error the answer is retried once that way. Same answers either way (tested). Decoding now stops with an error on any non-finite number (fp16 safety). `fp16_vs_fp32` — the fp16 check.
* `niah.py` — the needle runner uses the memory plan and saves each answer as one closed line.
* `checkpoint.py` — saving that survives disconnects: one line per answer, cut-off lines repaired and skipped, duplicates never counted, state files replaced in one move, one run at a time.
* `supervise.py` — runs the report in a separate process, streams its log, restarts it after a crash while restarts make progress, and stops it when you stop the cell.
* `standins.py` — tiny random Llama and SmolLM3 models for the offline tests (never used for results).
* `stage8b_report.py` — the run: settings profiles (L4: bf16, needle to 48k; T4: fp16, needle to 32k), the steps of the table above with their saved state, the status, the checks, criteria, figures and tables.
""")
for rel in ("experiments/llm.py", "experiments/niah.py", "experiments/checkpoint.py", "experiments/supervise.py",
            "experiments/standins.py", "experiments/stage8b_report.py"):
    nb.writefile(rel)

nb.md(r"""
## 3 · Verification tests (Stage 8b gate) — plus all Stage 1–8a2 tests
| What | How |
|---|---|
| official files | byte-identical to the pinned commit; task list, categories, prompts, generation lengths and max_length agree with them |
| scoring | every task: our score of an example = `eval.py`'s `scorer_e` (first-line rule, best answer, metric, length bucket) |
| inputs | `pred.py`'s rules, read from its text: middle truncation, raw prompt for 6 tasks, samsum's stop tokens and first-token rule, greedy |
| sample, summaries | seeded, stratified, order-independent; average = mean of the 13 tasks (the paper's 50.06 from its category scores); paired bootstrap |
| configurations, criteria | 13 + 6 configurations, bits; A15 rule; G1 / G1c thresholds; the report's checks catch an incomplete run; a wrong prompt format stops it |
| T4 settings | fp16, 4k–32k, own files and version; the GPU checks (a T4 is refused by the L4 settings and pointed here) |
| memory plan | exact copy in CPU RAM ⇒ identical caches and answers (fp32 / fp16, Llama / SmolLM3); when it is used; one retry after out-of-memory |
| recovery | cut-off line repaired; duplicates never counted; state replaced in one move; one run at a time; finished steps reused, redone after a code change; a changed sample stops the run; status and time left; result tables |
| supervisor | restarts only while attempts save something; stops after a failed check; interrupting the cell stops the run |

The suite takes ≈ 3 minutes. It is skipped when it already passed for exactly this code and these library versions (a fingerprint of every file is compared), so resuming does not repeat it.
""")
nb.writefile("tests/test_stage8b_longbench.py")
nb.writefile("tests/test_stage8b_t4_recovery.py")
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
print('\nAll tests (Stages 1–8b): GATE PASSED')
""")

nb.md(rf"""
## 4 · Settings and model access
`TQ_MODEL`: `'llama-3.2-3b'` (default; needs the `HF_TOKEN` secret and Meta's approval) or `'smollm3-3b'` (neither). Each model keeps its own answer files: switching starts that model from zero, switching back continues where it was. `TQ_PROFILE = '{PROFILE}'` selects the {GPU} settings — leave it.
""")
if not LOCAL:
    nb.code(rf"""
import os
TQ_MODEL = 'llama-3.2-3b'          # or 'smollm3-3b'
os.environ['TQ_MODEL'] = TQ_MODEL
os.environ['TQ_PROFILE'] = '{PROFILE}'
os.environ['TQ_DATA_DIR'] = os.path.join(PROJECT_DIR, 'data_cache')     # LongBench data and essays kept on Drive

# Hugging Face token from Colab Secrets (never printed), then an access check before anything long starts
_tok = None
try:
    from google.colab import userdata
    _tok = userdata.get('HF_TOKEN')
except Exception as e:
    print('No HF_TOKEN secret available:', type(e).__name__)
if _tok:
    os.environ['HF_TOKEN'] = _tok
from huggingface_hub import hf_hub_download
_repo = {{'llama-3.2-3b': ('meta-llama/Llama-3.2-3B-Instruct', '0cb88a4f764b7a12671c53f0838cd831a0843b95'),
         'smollm3-3b': ('HuggingFaceTB/SmolLM3-3B', 'a07cc9a04f16550a088caea529712d1d335b0ac1')}}[TQ_MODEL]
try:
    hf_hub_download(_repo[0], 'config.json', revision=_repo[1], token=_tok or None)     # a gated repo refuses this
    print(f'Access to {{_repo[0]}} confirmed.')
except Exception as e:
    raise RuntimeError(f'No access to {{_repo[0]}} ({{type(e).__name__}}). For Llama: accept the licence on its Hugging Face '
                       "page, wait for the approval e-mail, add a Read token as the Colab secret HF_TOKEN with notebook "
                       "access on. Or set TQ_MODEL = 'smollm3-3b'.") from None
del _tok
""")
else:
    nb.code(rf"""
import os
os.environ['TQ_MODEL'] = os.environ.get('TQ_MODEL', 'llama-3.2-3b')
os.environ['TQ_PROFILE'] = '{PROFILE}'
""")

SYN = "True" if LOCAL else "False"
nb.md(r"""
## 5 · Status — what is already done
Read from the saved files only (no GPU). Run this cell any time — also in a new session before the run, to see where it will continue.
""")
nb.code(rf"""
from experiments import stage8b_report as S8
S8.print_status(S8.status(synthetic={SYN}))
""")

args = "['--synthetic']" if LOCAL else "[]"
nb.md(rf"""
## 6 · The run
Runs the steps that are not done yet, in a separate process, streaming its log here. After a crash it restarts by itself while restarts make progress (at most 4 attempts, 30 s apart); an attempt that saves nothing new is not repeated (the same error would come back — read it above). To stop: ■ (interrupt) — the run stops too, everything saved is kept.
""")
nb.code(rf"""
import sys
from IPython.display import Image, display
from experiments import stage8b_report as S8
from experiments.supervise import child_env, run_supervised
res = run_supervised([sys.executable, '-u', '-m', 'experiments.stage8b_report'] + {args},
                     progress=lambda: S8.progress_count(synthetic={SYN}), max_attempts=4, wait_s=30, env=child_env())
print('\nAttempts:', [(a['attempt'], a['exit_code'], a['new_results']) for a in res['attempts']])
S8.print_status(S8.status(synthetic={SYN}))
assert res['ok'], ('Report checks failed — do not proceed' if res['checks_failed'] else
                   'The run stopped before the end: everything saved is kept. Fix the cause shown above if any, then run this cell (or Run all) again.')
for f in ['offsets', 'niah', 'longbench']:
    display(Image(filename=f'results/figures/stage8b{SFX}_{{f}}.png'))
""")

nb.md(rf"""
## 7 · Reading the results
* **Step 0 (T4 only)** — fp16 vs fp32: the share of next-token predictions that agree on five short prompts; must be ≥ 0.95 and finite.
* **Section 1 (ρ)** — the share of each layer's key and value energy that every token has in common, on this model. Stage 8a2 found large key offsets in both Qwen models; this answers whether a Llama model has them too. The second line shows the consequence: the 4-bit key error relative to the part that differs between tokens (D ≈ 0.0093 means no penalty).
* **Section 2 (needle)** — mean recall of each configuration, then by context length. Compare each row with *full*. The A15 line names the key/value variant pair LongBench-E then uses for the paper's settings.
* **Section 3 (LongBench-E)** — scores 0–100 by category and the average over the 13 tasks (Table 1's "Average"); Δ is the difference to the full cache with a 95 % interval from resampling the documents. The paper's numbers are for the 8B model: compare the *differences*, not the levels.
* **Section 4 (criteria)** — G1 = the paper's method, G1c = with mean removal (extension), each MET / NOT MET against thresholds written down before the run.
* **Memory plan** — how many answers were decoded with the exact copy waiting in CPU RAM (expected on a T4 for the longest prompts; answers are identical either way).

Saved on your Drive in `turboquant_project/results/`: `stage8b{SFX}_report.json` (everything), `stage8b{SFX}_niah.csv` and `stage8b{SFX}_longbench.csv` (tables for a spreadsheet), `figures/stage8b{SFX}_*.png`, and every single answer in `stage8b{SFX}/`.

## 8 · Gate checklist
- [ ] **GPU: {"Tesla T4" if T4 else "NVIDIA L4"}** · **Tests: {N_TESTS} passed**
- [ ] `Model: meta-llama/Llama-3.2-3B-Instruct @ 0cb88a4f764b7a12671c53f0838cd831a0843b95` (or SmolLM3-3B @ a07cc9a0…)
- [ ] `[PASS]` on the {"fp16 lines" if T4 else "bf16 and prompt-format lines"}, grids `{NIAH_N}/{NIAH_N}` and `{LB_N}/{LB_N}`, `ALL CHECKS PASS`

Paste the whole output of section 6 and the three figures, and upload `results/stage8b{SFX}_report.json` and the two `.jsonl` files in `results/stage8b{SFX}/` from your Drive.
""")
nb.save("Stage_08b_LongBench_T4.ipynb" if T4 else "Stage_08b_LongBench.ipynb", gpu=GPU)
