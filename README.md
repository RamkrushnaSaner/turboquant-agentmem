# TurboQuant-AgentMem

[![tests](https://github.com/RamkrushnaSaner/turboquant-agentmem/actions/workflows/tests.yml/badge.svg)](https://github.com/RamkrushnaSaner/turboquant-agentmem/actions/workflows/tests.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![python](https://img.shields.io/badge/python-3.10%2B-blue)

This repository has two parts:

1. **An independent, test-verified implementation of TurboQuant**: A. Zandieh, M. Daliri, M. Hadian, V. Mirrokni,
   *TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate*
   ([arXiv:2504.19874](https://arxiv.org/abs/2504.19874)).
2. **TurboQuant-AgentMem**, research on using TurboQuant as a **compressed long-term memory for AI agents**.

> Not affiliated with Google or the paper's authors. They released no code; everything here is built from the paper
> alone. Each part is checked against the paper's theorems and experiments, including where the results do **not**
> match.

## Contents
* **`turboquant/`**: the library, in PyTorch, for GPU or CPU, with no training or calibration. It contains
  TurboQuant_mse and TurboQuant_prod (with QJL), exact bit-packed storage, a vector-search index, and a compressed KV
  cache for 🤗 Transformers.
* **The paper reproduction**, Stages 1–8b. Each stage has its own tests and pass / fail criteria fixed before its run,
  and was run on a Colab T4.
* **AgentMem Phase 1.** At a fixed memory budget, is an agent better served by remembering *more* experience
  compressed, or *less* at full precision? The rules were pre-registered before any result.

## Results so far
Measured on Colab GPUs. Every number comes from a report in [`results/`](results/), explained in
[`docs/RESULTS.md`](docs/RESULTS.md).

| Stage | What was checked | Result |
|---|---|---|
| 1–5 | Lemma 1, the optimal codebooks, Theorems 1–3 (distortion bounds), QJL unbiasedness, exact storage accounting | all checks pass |
| 6 | §4.1 distortion on DBpedia (d = 1,536) | D_mse at b = 1–4 is 0.363 / 0.117 / 0.035 / 0.0095 (paper ≈ 0.36 / 0.117 / 0.03 / 0.009): **reproduced** |
| 7 | §4.4 nearest-neighbour search vs PQ and RaBitQ | beats PQ on raw GloVe; **not reproduced** vs RaBitQ (ahead or tied everywhere) or on DBpedia (within 1–2.5 points) |
| 8a / 8a2 | KV cache and needle-in-a-haystack, Qwen2.5-3B | **did not transfer** (recall 0.39 at 3.5 bits vs 0.99 for the full cache); diagnosed as extreme key offsets (ρ up to 0.99) |
| 8b | KV cache, needle-in-a-haystack and LongBench-E, Llama-3.2-3B | **transfers**: at 3.5 bits (4.6× smaller cache) needle 0.804 vs 0.811 and LongBench-E 50.49 vs 51.61 (97.8 %); at 2.5 bits 96.3 % |
| A1 | Audit of the SWE-smith agent trajectories | 9 / 9 checks pass; the relevance label is validated (96.8 % of solved attempts edit their bug's file) |
| A2 | Phase 1 protocol | **pre-registered**: [`docs/AGENTMEM_P1_PROTOCOL.md`](docs/AGENTMEM_P1_PROTOCOL.md) |
| A3 | 617,892 agent-step memories, 1,500 held-out bug reports, labels, and embeddings from two models | 22 / 22 checks pass |
| A4 | Equal-budget experiment: 20 formats × 6 budgets × 2 embedding models | **P1-G met**: at ⅛ of the fp32 memory, TurboQuant 3-bit (keeps every memory) finds a useful past fix for 43.2 % of bug reports vs 38.5 % (8-bit) and 32.8 % (fp16); the second model agrees. Usefulness hardly depends on precision; search speed is the open gap (G2 not met) |
| A5 | Deployment rule: which format, bit width and re-check depth for a given RAM budget | **keep every memory compressed, re-check from disk**: at 1/16 of the fp32 RAM, 1-bit TurboQuant with the top 80 re-checked matches exact search over all memories (0.4394 vs 0.4394; fp16 0.258, 8-bit 0.328). [Phase 1 conclusions](docs/AGENTMEM_P1_CONCLUSIONS.md) |
| B1 | Fast search over TurboQuant codes on a T4 (Phase 2) | **G2 met with re-check**: 8.09 ms per search over 617,892 memories at 3 bits (was 212.8 ms), answers identical to A5's; every width ≤ 10 ms. As fast as exact fp16 on the GPU, with 5.3× less memory |
| B2 | The memory store: add, search, delete, survive crashes, run on a CPU (Phase 2) | **answers identical to A5's** (100 %, both models, 3 and 1 bits); every crash test passed (20 kills, a failure at every file operation); GPU 7.93 ms within the repository, 7.77 ms whole memory. **CPU within the repository 11.99 ms: misses its 10 ms target** (a thread clash in the search code, fixed in B2b) |
| B2b | The CPU search without B2's thread clash; a second code layout (Phase 2) | **CPU target met**: 5.52 ms per search within the repository on 2 CPU cores (was 11.94 ms), answers unchanged; the thread clash is confirmed as the main cause. Large repositories (95th percentile 27.05 ms) and whole-memory search (320.6 ms) stay slow on a CPU |
| C1 | What to forget when even 1 bit does not fit, and showing five different attempts instead of one (Phase 3) | rules fixed first ([protocol](docs/AGENTMEM_P3_PROTOCOL.md)); built and tested; the Colab run is pending |

## Quick start
```bash
git clone https://github.com/RamkrushnaSaner/turboquant-agentmem.git
cd turboquant-agentmem
pip install -e .                 # library: torch, numpy, scipy
```
```python
import torch
from turboquant import TurboQuantIndex

X = torch.nn.functional.normalize(torch.randn(10_000, 256), dim=1)   # vectors to store
index = TurboQuantIndex(d=256, b=3, variant="mse", seed=0)           # 3 bits per coordinate, no training
index.add(X)                                                         # vectors can be added at any time
scores, ids = index.search(X[:2], 5)                                 # top 5 by estimated inner product
print(index.nbytes() / len(X), "bytes per vector")                  # 100 vs 1,024 in float32
```
The memory store (Phase 2) keeps an agent's memories on disk, compressed under a RAM budget, safe across crashes:
```python
from agentmem import MemoryStore

store = MemoryStore.create("memory/", dim=256, ram_budget=2e6)       # the width follows Phase 1's rule
ids = store.add(X.numpy(), repos=["owner/repo"] * len(X))           # one segment per add, committed atomically
hits = store.search(X[:2].numpy(), k=5, repo="owner/repo")          # re-checked against the float16 copy
store.delete(ids[:10]); store.close()
store = MemoryStore.open("memory/")                                  # after a restart or a crash
```

## Running the tests
```bash
pip install -e ".[experiments,dev]"
python -m pytest tests/ -q       # 710 tests on a CPU (14 more need a GPU); about 7 minutes
```
GitHub runs the CPU suite on every push ([`.github/workflows/tests.yml`](.github/workflows/tests.yml)).

## Reproducing the experiments
Each stage has a Colab notebook in [`notebooks/`](notebooks/). It writes that stage's code into a project folder on
Google Drive, runs the tests first, then the experiment with checkpointing and automatic resume, and saves its report
to `results/`. Run the notebooks in stage order: an earlier notebook writes the earlier versions of its files.
Requirements:
* **Stage 8b** needs a Hugging Face token with access to Llama-3.2. Keep it in Colab Secrets as `HF_TOKEN`; it is
  never printed or written to a file.
* **The AgentMem notebooks** (A1b, A3, A4) download the pinned SWE-smith data and the two embedding models.
* **The notebooks are generated** by [`tools/`](tools/) (`build_stage*_notebook.py`). The same folder holds the
  offline checks used before every delivery: full synthetic runs, and runs killed and resumed mid-way.

## Documentation
| File | Contents |
|---|---|
| [`docs/SPEC.md`](docs/SPEC.md) | the paper as a specification: algorithms, theorems, experiments, open questions |
| [`docs/ASSUMPTIONS.md`](docs/ASSUMPTIONS.md) | every decision the paper leaves open, with its reason and the test that covers it |
| [`docs/ROADMAP.md`](docs/ROADMAP.md) | stages, verification gates and status |
| [`docs/RESULTS.md`](docs/RESULTS.md) | what each experiment showed, including the mismatches |
| [`docs/AGENTMEM_P1_PROTOCOL.md`](docs/AGENTMEM_P1_PROTOCOL.md) | AgentMem Phase 1: hypotheses, data, labels, formats, budgets, metrics and criteria, fixed before running; dated clarifications and deviations |
| [`docs/AGENTMEM_P1_CONCLUSIONS.md`](docs/AGENTMEM_P1_CONCLUSIONS.md) | AgentMem Phase 1: what it shows, the deployment rule, what it does not show, the Phase 2 brief |

## Pre-registration
The AgentMem Phase 1 protocol was written before any compressed result existed. The first commit (`23705be`, pushed
2026-12-19 while A4 was still running) holds the frozen A4 rules; the results came in a later commit, so the git
history shows the rules came before the results. Any later change is reported as a dated deviation next to the result it affects.

## Repository layout
```
turboquant/      the library
experiments/     stage code: data, evaluation, reports (experiments/longbench_official/ = LongBench's code, MIT)
tests/           test suite (CPU; GPU tests skip automatically)
notebooks/       Colab notebooks, one per stage
results/         reports and figures of the real runs (large files are downloaded by the notebooks, not stored)
docs/            specification, assumptions, roadmap, results, protocol
tools/           notebook builders and offline verification scripts
```

## Citation
To cite this work, use the metadata in [`CITATION.cff`](CITATION.cff), and please also cite the TurboQuant paper
(arXiv:2504.19874).

## Licence and credits
* **Code:** MIT ([`LICENSE`](LICENSE)), © 2026 Ramkrushna Saner.
* **LongBench** evaluation code in `experiments/longbench_official/`: MIT, © THU-KEG & Zhipu AI, vendored unchanged
  (see its `NOTICE.md`).
* **Data and models** are not redistributed. The notebooks download them at pinned revisions: DBpedia OpenAI
  embeddings, GloVe (ann-benchmarks), LongBench, SWE-smith and SWE-smith-trajectories, Qwen3-Embedding-0.6B,
  gte-modernbert-base, Qwen2.5-3B, Qwen3-1.7B and Llama-3.2-3B, each under its own licence.
