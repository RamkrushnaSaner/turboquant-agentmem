# TurboQuant-AgentMem

[![tests](https://github.com/RamkrushnaSaner/turboquant-agentmem/actions/workflows/tests.yml/badge.svg)](https://github.com/RamkrushnaSaner/turboquant-agentmem/actions/workflows/tests.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![python](https://img.shields.io/badge/python-3.11%2B-blue)

1. **TurboQuant**, an independent, tested PyTorch implementation of A. Zandieh, M. Daliri, M. Hadian, V. Mirrokni,
   *TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate*
   ([arXiv:2504.19874](https://arxiv.org/abs/2504.19874)), checked against the paper's theorems and experiments,
   including where the results do **not** match.
2. **AgentMem**, a compressed long-term memory for AI agents built on it: a store that keeps every memory under a RAM
   budget, survives crashes, and searches on a GPU or a CPU.

> Built from the paper alone, without any official code. Not affiliated with Google or the paper's authors.

## Main results
Measured on Colab's Tesla T4 and its 2-core CPU. The memory is 617,892 past steps of coding agents (SWE-smith);
the questions are 9,289 bug reports that have a useful memory. *Hit@5* is the share of them whose top 5 contains a step on a
file of the bug, from an attempt that solved another bug in that file. Numbers are for two embedding models,
Qwen3-Embedding-0.6B and gte-modernbert-base. Times are medians.

* **Every memory fits in 1/16 of the RAM, with nothing lost.** The store at 1 bit, with a re-check from disk, reaches a Hit@5
  of 0.472 and 0.465, the same as exact search over every memory.
* **At equal RAM it finds more than the alternatives.** In that RAM, 8-bit has room for a quarter of the memories and
  reaches at best 0.436 and 0.439; float16 has room for an eighth, 0.398 and 0.407. All 95 % intervals of the margins are
  above 0. With 1/64 of the RAM the store must forget too, and still reaches 0.442 and 0.449.
* **Five different tasks beat the five nearest memories.** Showing at most one memory per past task raises Hit@5 by 3.4 and
  3.1 points.
* **Search is fast.** With one memory per task at 1 bit: 6.90 ms over all memories on a T4, 4.56 ms within one repository on
  two CPU cores. Large repositories, and the whole memory, are slower on a CPU.
* **The store is reliable.** It recovered from 40 of 40 kills, half of them while it was forgetting, and from a failure
  injected at every file operation.
* **The paper is reproduced in part.** The theorems and the distortion figures hold. The recall advantage over RaBitQ
  does not appear here. At the paper's 2.5 and 3.5 bits, a compressed KV cache nearly keeps the quality of Llama-3.2-3B, but
  not that of the two Qwen models tested.

![Useful fixes found at equal RAM](results/figures/c2_equal_ram.png)
*8-bit and float16 at their best: exact search over a random share of the memories. One memory per past task everywhere.*

## Install
```bash
git clone https://github.com/RamkrushnaSaner/turboquant-agentmem.git
cd turboquant-agentmem
pip install .
```
This needs Python 3.11 or later, and installs PyTorch, NumPy and SciPy. The fast CPU search is compiled on first use with
the system's C compiler (`cc`); without one, a slower PyTorch path is used.

## Quick start
A vector index. It needs no training, and vectors can be added at any time:
```python
import torch
from turboquant import TurboQuantIndex

X = torch.nn.functional.normalize(torch.randn(10_000, 256), dim=1)   # vectors to store
index = TurboQuantIndex(d=256, b=3, variant="mse", seed=0)           # 3 bits per coordinate
index.add(X)
scores, ids = index.search(X[:2], 5)                                 # top 5 by estimated inner product
print(index.nbytes() / len(X), "bytes per vector")                   # 100, against 1,024 in float32
```
The memory store, on disk and under a RAM budget:
```python
from agentmem import MemoryStore

store = MemoryStore.create("memory/", dim=256, ram_budget=2e6)       # the budget decides the bit width
ids = store.add(X.numpy(), repos=["owner/repo"] * len(X),            # committed in one step
                tasks=[f"bug-{i // 20}" for i in range(len(X))])
hits = store.search(X[:2].numpy(), k=5, repo="owner/repo",           # re-checked against the float16 copy
                    distinct=True)                                   # five different tasks
store.delete(ids[:10])
store.close()
store = MemoryStore.open("memory/")                                  # after a restart or a crash
```

When not even 1 bit per coordinate fits, the store raises an error, or forgets random single memories if it was created
with `when_full="forget"`; `store.forget(keep=0.5)` does so at any time.

## Results by stage
Each number comes from a report in [`results/`](results/README.md) and is explained in [`docs/RESULTS.md`](docs/RESULTS.md).

**The paper**

| Stage | Question | Result |
|---|---|---|
| 1–5 | Do Lemma 1, the codebooks, Theorems 1–3, QJL and the storage formulas hold? | Yes: all 97 checks pass |
| 6 | §4.1, distortion on DBpedia (d = 1,536) | **Reproduced:** D_mse at 1–4 bits is 0.363 / 0.117 / 0.035 / 0.0095 (paper ≈ 0.36 / 0.117 / 0.03 / 0.009) |
| 7 | §4.4, nearest-neighbour search against PQ and RaBitQ | **Partly:** beats PQ on raw GloVe; on DBpedia it is 0.3–1.4 points behind PQ, and it is behind or level with RaBitQ everywhere |
| 8a, 8a2 | §4.2, KV cache of Qwen2.5-3B, needle-in-a-haystack | **Not reproduced:** recall 0.39 at 3.5 bits against 0.99 for the full cache; traced to a large offset shared by the cached keys |
| 8b | §4.2–4.3, KV cache of Llama-3.2-3B, needle and LongBench-E | **Transfers:** at 3.5 bits (4.27× smaller, computed) needle 0.804 against 0.811, LongBench-E 50.49 against 51.61; one of three fixed criteria missed by 0.12 points |

**AgentMem**

| Stage | Question | Result |
|---|---|---|
| A1–A3 | Is the data sound? Protocol, memories, labels, embeddings from two models | Every check passes; 96.8 % of the attempts that solved a bug edited the file that the label names |
| A4 | At equal RAM, more memories compressed or fewer precise ones? 21 formats, 6 budgets, 2 models | **More memories:** at ⅛ of the float32 RAM, 3-bit TurboQuant has a Hit@5 of 0.432, 8-bit 0.385, float16 0.328. Those two forget whole attempts here; with single steps the margin is far smaller (C1) |
| A5 | Which format for which budget? | Keep every memory, at the widest code that fits, and re-check from disk ([conclusions](docs/AGENTMEM_P1_CONCLUSIONS.md)) |
| B1 | Can the GPU search the codes in 10 ms? | **Yes:** 6.28–8.97 ms for 1–4 bits, answers unchanged |
| B2 | Is the store exact, crash-safe and fast? | Exact and crash-safe; 7.93 ms within a repository on the GPU, but 11.99 ms on the CPU: **target of 10 ms missed** |
| B2b | Was a thread clash the cause? | **Yes:** without it 5.52 ms on the CPU; large repositories stay slow (95th percentile 27.05 ms) |
| C1 | What to forget, and which five memories to show? | One memory per task: **+3.4 and +3.1 points**. The chosen forgetting rule missed its test, so the store forgets single steps at random: keeping half costs 1.0 and 0.0 points |
| C2 | Does the real store do both, and is it still ahead when the others do them too? | **Yes:** answers equal exact search (Recall@5 ≥ 0.9977); at 1/16 of the RAM **+3.6 and +2.6 points** over 8-bit, +7.4 and +5.8 over float16 |

**Limits.** One kind of task (fixing Python bugs), retrieval only (not whether the agent then fixes more bugs), two
embedding models, one GPU type. The KV cache simulates compression, so its savings are computed, not measured.

## Tests
```bash
pip install -e ".[experiments,dev]"
python -m pytest tests/ -q       # about 15 minutes on two CPU cores; tests that need a GPU are skipped
ruff check .
```
GitHub runs both on every push, and the examples above against a normal (non-editable) install.

## Reproducing the experiments
Each stage has a Colab notebook in [`notebooks/`](notebooks/). It writes the code of that stage into a project folder on
Google Drive, runs the tests, then the experiment, which continues after a disconnect, and saves a report.

* **A notebook is a snapshot** of the code that produced its report, so its files can be older than the repository's. Run
  the notebooks in stage order, and in a project folder of their own.
  [`results/README.md`](results/README.md) lists the notebook and the code version behind each report.
* **Stage 8b** needs a Hugging Face token with access to Llama-3.2, stored in Colab Secrets as `HF_TOKEN`.
* **Rules before results.** The questions, checks and pass criteria of each AgentMem stage are written down before its
  run (`docs/AGENTMEM_P*_PROTOCOL.md`), and later changes are listed there with their date. In the git history, the rules of A4
  and of every later stage are committed before the results.

## Repository
| Path | Contents |
|---|---|
| [`turboquant/`](turboquant/) | the library: quantizers, packed storage, index, GPU and CPU search, KV cache for 🤗 Transformers |
| [`agentmem/`](agentmem/) | the memory store and the rule that picks the bit width |
| [`experiments/`](experiments/) | code of the stages; `longbench_official/` is LongBench's own evaluation code |
| [`tests/`](tests/) | tests of the library, the stages and the documentation |
| [`notebooks/`](notebooks/) · [`results/`](results/README.md) | one notebook and one report per stage |
| [`tools/`](tools/) | builder of the current notebook, local notebook runner, two follow-up analyses |
| [`docs/RESULTS.md`](docs/RESULTS.md) | what each stage showed, including the mismatches |
| [`docs/ROADMAP.md`](docs/ROADMAP.md) | stages, gates, criteria, status |
| [`docs/SPEC.md`](docs/SPEC.md) · [`docs/ASSUMPTIONS.md`](docs/ASSUMPTIONS.md) | the paper as a specification, and every decision that it leaves open |
| Protocols: [P1](docs/AGENTMEM_P1_PROTOCOL.md) · [P2](docs/AGENTMEM_P2_PROTOCOL.md) · [P3](docs/AGENTMEM_P3_PROTOCOL.md) | AgentMem's rules, fixed before each run |

## Citation and licence
To cite this work, use [`CITATION.cff`](CITATION.cff), and please also cite the TurboQuant paper.

The code is under the MIT licence ([`LICENSE`](LICENSE)). `experiments/longbench_official/` is LongBench's code, © THU-KEG & Zhipu AI,
MIT, unchanged ([`NOTICE.md`](experiments/longbench_official/NOTICE.md)). Datasets and models are not included: the notebooks download them at
pinned revisions, each under its own licence. The reports quote short excerpts of the data as examples.
