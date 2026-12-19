"""Generate notebooks/Stage_08a2_Diagnosis.ipynb. Usage: python build_stage8a2_notebook.py <project_dir> [--local]"""
import sys

from nbtools import NotebookBuilder

nb = NotebookBuilder(sys.argv[1], "--local" in sys.argv)
LOCAL = nb.local
N_TESTS = 388

nb.md(rf"""
# TurboQuant · Stage 8a2 — Why did the needle test fail? (diagnosis)
**Stage 8a's result:** with the full cache, Qwen2.5-3B finds the hidden sentence almost always (recall 0.989). With TurboQuant at 4 bits it scores 0.635, and at the paper's 3.5 and 2.5 bits only 0.2–0.4. The paper reports 0.997 for TurboQuant, equal to the full cache, on Llama-3.1-8B. Yet the compressor's error on Qwen's real keys and values matched the theory exactly, so the quantizer is not broken.

**The suspected cause, in simple terms.** Qwen2.5 adds a fixed bias vector to every key; the paper's Llama model does not. So every key in a layer is "the same big vector + a small part that differs from token to token". Attention ignores anything shared by all keys and only uses the small differing part to find the needle. TurboQuant's error, however, is proportional to the whole key length. If 90 % of a key's energy is the shared part, the error is 10× larger relative to the useful part — a 4-bit compressor then behaves like a 2–3-bit one. (SPEC D5 has the one-line proof.)

**What this stage does (the predictions were written down before running, ASSUMPTIONS A29):**
1. **Measure** how much of each layer's key and value energy is shared by all tokens (ρ), and the 4-bit error relative to the differing part.
2. **Ablations on Qwen2.5-3B:** compress only the keys (values exact) or only the values. And an **extension that is not the paper's method** (A28): store each layer's average key once and compress only *key − average*. If the bias is the cause, this alone should restore the needle.
3. **Control model without the bias:** Qwen3-1.7B (same family, no key bias, no licence step; L5), with the paper's method exactly as written. If the bias is the cause, TurboQuant should match the full cache there, as the paper says.

| | Qwen2.5-3B | Qwen3-1.7B (control) |
|---|---|---|
| key/value bias | yes | no |
| lengths | 4k, 8k, 16k, 32k | 4k, 8k, 16k (T4 memory, L5) |
| depths | 0, 22, 44, 67, 89, 100 % | same |
| configurations | 10 (full; 4b; 4b keys only / values only; 4b with mean removal on keys / keys+values; 3.5b and 2.5b with and without mean removal) | same 10 |

Answers for the four configurations Stage 8a already ran must come out **identical** to Stage 8a's (they are read from your Drive) — a check that this stage measures the same thing.

**Gate:** header **on cuda**, **GPU: Tesla T4**, **Tests: {N_TESTS} passed**, both model lines, grids `240/240` and `180/180`, report ends with `ALL CHECKS PASS`. The predictions are *findings*: they are reported whichever way they come out.

**Time:** about 45–60 minutes on a T4 (two model downloads: ≈ 6.2 GB and ≈ 4 GB to Colab's disk). Every answer is saved to Drive as soon as it is produced; if Colab disconnects, run the notebook again from the top and it continues.
""")
nb.environment()
nb.require_previous(["experiments/stage8a_report.py", "tests/test_stage8a_kvcache.py"], "Stage 8a")
nb.code(r"""
!pip -q install "transformers==5.25.0" accelerate "rouge-score==0.1.2" "faiss-cpu>=1.13.1" h5py
import transformers, faiss
print('transformers', transformers.__version__, '| faiss', faiss.__version__)
""")
for rel in ("README.md", "docs/SPEC.md", "docs/ASSUMPTIONS.md", "docs/ROADMAP.md", "docs/RESULTS.md"):
    nb.writefile(rel)

nb.md(r"""
## 1 · The cache, with an optional extension — `turboquant/kvcache.py`
`KVQuantSpec(..., center=True)` — **not part of the paper** (A28). During the prompt the cache stores, for each layer, KV head and kind, the average vector μ of the prompt's keys (or values), once, in fp16 (128 numbers — not per token). It then compresses x − μ with TurboQuant and adds μ back: x̃ = μ + TurboQuant(x − μ). New tokens use the same μ. With `center=False` (the default) every operation is exactly Stage 8a's, bit for bit.
""")
nb.writefile("turboquant/kvcache.py")
nb.writefile("turboquant/__init__.py")

nb.md(r"""
## 2 · Model plumbing and diagnostics — `llm.py`, `niah.py`, `standins.py`, `kvdiag.py`
* `llm.py`: the control model's id and pinned revision; chat-template options (Qwen3's `enable_thinking=False`, so it answers directly instead of "thinking" first).
* `niah.py`: the needle runner passes those options to the chat template; nothing else changed.
* `standins.py`: a tiny Qwen3 for the offline tests, and a way to give the tiny Qwen2 a large key bias.
* `kvdiag.py`: ρ per layer (share of energy common to all tokens), error relative to the differing part, theory check with or without the mean, and the comparison with Stage 8a's answers.
* `stage8a2_report.py`: the report run in section 4 (written here because the tests also check its checks and predictions).
""")
for rel in ("experiments/llm.py", "experiments/niah.py", "experiments/standins.py", "experiments/kvdiag.py",
            "experiments/stage8a2_report.py"):
    nb.writefile(rel)

nb.md(r"""
## 3 · Verification tests (Stage 8a2 gate) — plus all Stage 1–8a tests
| What | How |
|---|---|
| off by default | no per-token bits added; the mean costs 16 × 128 bits once per layer, head and kind |
| what is stored | μ + TurboQuant(x − μ), equal to independent TurboQuant instances on x − μ, with and without the outlier split; outliers ranked on x − μ |
| streaming | μ is fixed by the prompt; a generated token is stored as μ + TurboQuant(token − μ) |
| theory | 20 quantizers: centred error = Theorem 1 on x − μ; plain error = Theorem 1 on x; their ratio = 1/(1 − ρ) (SPEC D5) |
| planted bias | a tiny model with a large key bias: plain 4-bit error ÷ differing part ≈ 36 × D; with the mean removed ≈ D |
| mechanism | toy attention, 2000 keys: a shared offset alone makes 4-bit keys lose the needle (≈ 0.15 × the exact attention weight); removing the mean restores it (≈ 0.95 ×) |
| equivalence | centred: quantize after an exact prefill = prefill into the cache (tensors, means, tokens) |
| control | the Qwen3 architecture works with the cache (exact copy = `generate`; prefill exact; theory); the non-thinking prompt |
| bookkeeping | chat options reach the template; comparison with Stage 8a (other revisions ignored, last answer counts, cut lines skipped); the report's checks and predictions |
""")
nb.writefile("tests/test_stage8a2_diagnosis.py")
nb.run_all_tests("8a2")

nb.md(r"""
## 4 · The report
1. **fp16 check of the control model** (L4): fp32 vs fp16 on 5 prompts.
2. **Per model, on one 8k-token needle prompt:** ρ for every layer; plumbing checks (exact copy; mean removal after prefill = during prefill); the error on the model's real keys/values = the theory (3 configurations); the 4-bit error relative to the part that differs between tokens.
3. **Needle-In-A-Haystack** for both models (240 + 180 answers), saved per answer to `results/stage8a2/` on Drive.
4. **Comparison with Stage 8a** where the grids overlap, then the **predictions** P1–P4 (A29).

The report module (`experiments/stage8a2_report.py`) was written in section 2.
""")
if not LOCAL:
    nb.code(r"""
import os
CACHE_ON_DRIVE = True
os.environ['TQ_DATA_DIR'] = os.path.join(PROJECT_DIR if CACHE_ON_DRIVE else '/content', 'data_cache')
""")
nb.code(r"""
# Progress saved by earlier runs (if any)
import json, os, collections, glob
files = sorted(glob.glob('results/stage8a2/niah_*.jsonl'))
for path in files:
    rows = []
    for line in open(path):
        try: rows.append(json.loads(line))
        except json.JSONDecodeError: pass
    print(f"{os.path.basename(path)}: {len(rows)} saved answers;", dict(collections.Counter(r['version'] for r in rows)))
    by = collections.defaultdict(list)
    for r in rows: by[r['config']].append(r)
    for c, rr in by.items():
        print(f"  {c:<22} {len(rr):>4} answers · mean decode {sum(r['decode_s'] for r in rr) / len(rr):6.1f} s")
if not files:
    print('no saved answers yet')
""")
args = "['--synthetic']" if LOCAL else "[]"
nb.code(rf"""
import subprocess, sys
from IPython.display import Image, display
p = subprocess.Popen([sys.executable, '-u', '-m', 'experiments.stage8a2_report'] + {args},
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
lines = []
for line in p.stdout:
    print(line, end=''); lines.append(line)
p.wait()
assert p.returncode == 0 and 'ALL CHECKS PASS' in ''.join(lines), 'Checks failed — do not continue'
for f in ['stage8a2_offsets.png', 'stage8a2_recall.png', 'stage8a2_heatmaps.png']:
    display(Image(filename=f'results/figures/{{f}}'))
""")
nb.md(rf"""
## 5 · Reading the results
* **Section 1 (ρ):** the share of each layer's key (and value) energy that every token has in common. The hypothesis needs it to be large for Qwen2.5-3B's keys and small for the control's. The second table shows the consequence directly: the 4-bit error divided by the part of the keys that differs between tokens — without an offset it is D ≈ 0.0093; with one it is D/(1 − ρ).
* **Section 2 (needle):** each configuration's mean recall on both models, then by context length. Read across a row: *keys only* vs *values only* says which half of the cache causes the loss; *Kc / KcVc* (mean removal — the extension) says whether the offset is the reason; the control's plain rows say whether the paper's method works on a model without the bias.
* **Section 3 (predictions P1–P4):** each one is marked SUPPORTED or NOT SUPPORTED against thresholds written down before the run (A29). If all four hold, Stage 8a's gap is explained by the model, not by the TurboQuant code.

## 6 · Gate checklist
- [ ] **on cuda** · **GPU: Tesla T4** · **Tests: {N_TESTS} passed**
- [ ] `Model: Qwen/Qwen2.5-3B-Instruct @ aa8e72537993ba99e69dfaafa59ed015b17504d1` and `Model: Qwen/Qwen3-1.7B @ 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`
- [ ] grids `240/240` and `180/180`, Stage 8a answers reproduced, `ALL CHECKS PASS`

Paste the whole output and the three figures. Then we decide together how Stage 8b (LongBench-E) should run — which model, and whether the extension is reported beside the paper's method.
""")
nb.save("Stage_08a2_Diagnosis.ipynb")
