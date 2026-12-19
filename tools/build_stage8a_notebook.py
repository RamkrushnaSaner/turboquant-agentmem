"""Generate notebooks/Stage_08a_KVCache_NIAH.ipynb. Usage: python build_stage8a_notebook.py <project_dir> [--local]"""
import sys

from nbtools import NotebookBuilder

nb = NotebookBuilder(sys.argv[1], "--local" in sys.argv)
LOCAL = nb.local
N_TESTS = 372

nb.md(rf"""
# TurboQuant · Stage 8a — Quantized KV cache in an LLM, and Needle-In-A-Haystack (§4.2, Fig. 4)
**Paper:** TurboQuant compresses the attention KV cache of an LLM — keys and values, each a 128-number vector per token, head and layer — including the tokens generated during answering. §4.2 hides a sentence (the "needle") in a long document and asks the model to find it; the paper reports TurboQuant (more than 4× compressed) scoring 0.997, the same as the uncompressed cache.

| Paper | This stage | Why |
|---|---|---|
| Llama-3.1-8B-Instruct, 4k–104k tokens | **Qwen2.5-3B-Instruct** (fp16), 4k–32k tokens | 8B does not fit the T4; 32k is Qwen's limit (L1, L2) — chosen by you |
| 2.5-bit: 32 outlier channels @3 + 96 @2 | both that (= 2.25 bits, as written) and 64 @3 + 64 @2 (= 2.5 bits) | the paper's arithmetic does not add up (E1, A12) |
| 3.5-bit: "a different ratio" | 64 @4 + 64 @3 | not given (A13) |
| outliers "following prior work" | QJL's rule: largest mean magnitude over the prompt, per layer and head | A14 |
| variant not stated | keys/values: mse/mse, prod/mse, prod/prod | A15 |
| "recall score" (Fu et al.'s setting) | Fu et al.'s needle, question, insertion; ROUGE-1 recall (+ their F-measure) | A26 |
| baselines KIVI, PolarQuant, SnapKV, PyramidKV | quoted from the paper, not re-run | A27 |

**How quantization is applied (A25):** while reading the prompt, the model attends to the exact keys/values; the cache then keeps only their quantized versions; every generated token's key and value are quantized as soon as they are produced, and the whole answer is generated attending to quantized keys/values — the paper's "quantization during streaming generation".

**Gate:** header **on cuda**, **GPU: Tesla T4**, **Tests: {N_TESTS} passed**, `Model: Qwen/Qwen2.5-3B-Instruct @ aa8e7253…`, report ends with `ALL CHECKS PASS`. The needle scores are the *result* (reported whichever way they come out); the gate checks that the cache does exactly what is described.

**Second version — why the first run hit Colab's limit.** While generating an answer, the cache quantizes every new token in all 36 layers (keys and values, two channel groups). The library's quantizer checks each stored norm (finite, within fp16 range) with a value read back from the GPU — harmless for a database of 100,000 vectors, but here it happened hundreds of times per generated token, forcing the CPU to wait for the GPU each time. The cache now uses a sync-free path with **exactly the same operations, bit-for-bit** (tested for every bit-width, dimension and chunk size); the same checks are collected on the GPU and verified once per answer. Answers already saved on your Drive are reused only after 3 of them are recomputed and come out identical.
""")
nb.environment()
nb.require_previous(["experiments/stage7_timing.py", "tests/test_stage7b_timing.py"], "Stage 7b")
nb.code(r"""
# transformers is pinned: the quantized cache plugs into its cache interface (5.x: model(..., cache=...)).
# FAISS/h5py keep the Stage 7 tests running in the full test suite.
!pip -q install "transformers==5.25.0" accelerate "rouge-score==0.1.2" "faiss-cpu>=1.13.1" h5py
import transformers, faiss
print('transformers', transformers.__version__, '| faiss', faiss.__version__)
""")
for rel in ("README.md", "docs/SPEC.md", "docs/ASSUMPTIONS.md", "docs/ROADMAP.md", "docs/RESULTS.md"):
    nb.writefile(rel)

nb.md(r"""
## 1 · The KV cache — `turboquant/kvcache.py` (library)
A drop-in subclass of transformers' `DynamicCache`. Its `update` hook — called by every attention layer with the new keys/values — quantizes them:
* **Outlier split:** for the paper's 2.5/3.5-bit settings, each head's 128 channels are split into the n channels with the largest mean |value| over the prompt (fixed afterwards) and the rest; each part gets its own TurboQuant instance (own random rotation, codebook for its dimension, norm).
* **Prefill exact, then quantized; generation quantized on insertion** (A25).
* `from_exact(cache, config)` quantizes a cache filled by an exact prefill — identical to prefilling into the quantized cache (tested), and lets one prefill serve every configuration.
* Per-token quantization uses a sync-free path, bit-identical to the library's quantize-then-dequantize; norm checks are deferred to `cache.verify()`, called once per answer.
* `bits_per_token(config)` counts the index bits (the paper's 2.5 / 3.5) and the stored norms.
""")
nb.writefile("turboquant/kvcache.py")
nb.writefile("turboquant/__init__.py")

nb.md(r"""
## 2 · Model plumbing and the needle test — `experiments/llm.py`, `experiments/niah.py`, `experiments/standins.py`
* `llm.py`: loads the pinned model straight onto the GPU in fp16; `prefill` (exact, keeps only the last logits, stops with an error if fp16 overflows), `decode` (greedy), and the fp16-vs-fp32 check (L4).
* `niah.py`: the 49 Paul Graham essays at a pinned commit (≈ 0.65 MB, cached with a checksum); Fu et al.'s needle, question, insertion rule and chat messages; ROUGE-1 scores.
* `standins.py`: a byte tokenizer and a tiny random model with head dimension 128 — used only by the offline tests.
""")
for rel in ("experiments/llm.py", "experiments/niah.py", "experiments/standins.py"):
    nb.writefile(rel)

nb.md(r"""
## 3 · Verification tests (Stage 8a gate) — plus all Stage 1–7b tests
| What | How |
|---|---|
| bits | 2.5 / 2.25 / 3.5 index bits; norms (and γ for prod) counted per part |
| outlier rule | top-n channels by mean \|x\| per head = reference; injected large channels are found |
| split | each part equals an independent TurboQuant instance (own seed, own dimension), both variants |
| prefill | the prompt's logits are bit-identical to the model without a cache; the stored cache equals the quantized prompt keys/values |
| streaming | every generated token is quantized once on insertion, and what attention receives is exactly the stored (quantized) cache |
| equivalence | exact copy = `model.generate` greedy; quantize-after-exact-prefill = prefill-into-quantized-cache (tensors and tokens) |
| theory | cached-vector error = Σ parts D·‖part‖² (Theorem 1; SPEC D3 for prod) over 20 seeds, with heavy outlier channels; a formula that ignores the split fails by 131 standard errors |
| needle | Fu et al.'s insertion (trim, depth, previous '.'), messages, scores; haystack download → cache → checksum |
| speed path | the sync-free path equals `dequant(quant(x))` bit-for-bit (both algorithms, 5 dimension/bit pairs, 1–300 rows, chunked, zero vector); norm checks are deferred, not dropped (fp16 overflow and NaN still raise) |
| resume | earlier answers are carried over only if 3 recomputed ones are identical; a changed answer forces a full recompute; another model revision is never reused |
""")
nb.writefile("tests/test_stage8a_kvcache.py")
nb.run_all_tests("8a")

nb.md(r"""
## 4 · The report
1. **fp16 check (L4):** the same 5 prompts through the fp32 and the fp16 model; next-token predictions must agree.
2. **Cache checks on the real model** (an 8k-token needle prompt): exact copy = exact decoding; quantize-after-prefill = quantized prefill; and the error on Qwen's *real* keys and values = the theory, per part, across all 36 layers × keys/values.
3. **Needle-In-A-Haystack:** 8 lengths (4k–32k) × 10 depths × 13 configurations. One exact prefill per (length, depth) serves all configurations. Each answer is appended to `results/stage8a/niah.jsonl` on Drive as soon as it is produced — if Colab disconnects, run the notebook again from the top and it continues where it stopped.

The model (≈ 6.2 GB) downloads to Colab's disk, not your Drive. The report prints the time remaining after every (length, depth); if Colab's limit is reached again, simply run the notebook again later — finished answers are kept.
""")
nb.writefile("experiments/stage8a_report.py")
if not LOCAL:
    nb.code(r"""
import os
CACHE_ON_DRIVE = True
os.environ['TQ_DATA_DIR'] = os.path.join(PROJECT_DIR if CACHE_ON_DRIVE else '/content', 'data_cache')
""")
nb.code(r"""
# Progress saved by earlier runs (if any): answers per version, and how long they took
import json, os, collections
path = 'results/stage8a/niah.jsonl'
if os.path.exists(path):
    rows = []
    for line in open(path):
        try: rows.append(json.loads(line))
        except json.JSONDecodeError: pass
    print(f"{len(rows)} saved answers;", dict(collections.Counter(r['version'] for r in rows)))
    by = collections.defaultdict(list)
    for r in rows: by[r['config']].append(r)
    for c, rr in by.items():
        print(f"  {c:<26} {len(rr):>4} answers · mean decode {sum(r['decode_s'] for r in rr) / len(rr):6.1f} s")
    pre = collections.defaultdict(list)
    for r in rows: pre[r['length']].append(r['prefill_s'])
    print('  prefill seconds by length:', {k: round(sum(v) / len(v), 1) for k, v in sorted(pre.items())})
else:
    print('no saved answers yet')
""")
args = "['--synthetic']" if LOCAL else "[]"
nb.code(rf"""
import subprocess, sys
from IPython.display import Image, display
p = subprocess.Popen([sys.executable, '-u', '-m', 'experiments.stage8a_report'] + {args},
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
lines = []
for line in p.stdout:
    print(line, end=''); lines.append(line)
p.wait()
assert p.returncode == 0 and 'ALL CHECKS PASS' in ''.join(lines), 'Checks failed — do not continue to Stage 8b'
display(Image(filename='results/figures/stage8a_fig4_niah.png'))
""")
nb.md(rf"""
## 5 · Reading the results
* **Checks:** if the real-K/V theory line passes, TurboQuant behaves on Qwen's actual keys and values (with their outlier channels) exactly as the theorems predict, part by part.
* **Needle table:** one row per configuration — index bits per channel (the paper's 2.5 / 3.5), bits including the stored norms, compression vs fp16, and the mean score over the grid; then the score per context length. Compare each row with **full** (same model, uncompressed cache): the paper's claim is that TurboQuant matches it.
* **Heatmaps (Fig. 4 analogue):** one panel per configuration; darker = needle found. Light cells show where (length, depth) a setting loses the needle.

## 6 · Gate checklist
- [ ] **on cuda** · **GPU: Tesla T4** · **Tests: {N_TESTS} passed**
- [ ] `Model: Qwen/Qwen2.5-3B-Instruct @ aa8e72537993ba99e69dfaafa59ed015b17504d1`
- [ ] Needle grid complete (`1040/1040`) and `ALL CHECKS PASS`

Paste the whole output and the figure. Next: **Stage 8b — LongBench-E** with the (keys, values) variant pair that scores best here (rule fixed in advance, A15).
""")
nb.save("Stage_08a_KVCache_NIAH.ipynb")
