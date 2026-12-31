# Changelog

## Unreleased
**Repository audit (2026-12-29).** Every published number was recomputed from the reports.
* Fixed: a normal `pip install` left out `turboquant/cpu_search.c`, so opening or searching a memory store on a CPU
  failed. Only editable installs worked. GitHub now also tests a normal install with the README's examples.
* Corrected numbers: Stage 8b's cache is 4.27× (3.5 bits) and 5.82× (2.5 bits) smaller, not 4.6× and 6.4×, which left
  out the norms; A3 has 21 checks, not 22; Stage 7b's RaBitQ ratio is ≈ 40–190×, not 60–190×; A1's facts are now those
  of its committed report; and several last-digit roundings. No verdict changed.
* Corrected claims: at 3.5 bits Stage 8b's needle score is close to the full cache, not equal to it; A4's fragile
  questions do not show that precision matters more there; the tag `phase1-preregistered` was never published.
* Changed: PyTorch 2.14 or later, the oldest version that was run (the GPU search's kernels fail their tests with 2.4,
  which was allowed before); Python 3.11 or later (3.10 was never tested).
* Changed: the package installs only `turboquant` and `agentmem`, no longer `experiments`; the deployment rule is defined
  once, in `agentmem/rule.py`.
* Removed: `Stage_08b_LongBench.ipynb` (a variant for another GPU that never ran); the builders of notebooks that have
  run, which would overwrite them with newer code; one-off check scripts. All remain in the git history.
* Added: `results/README.md` (the notebook and the code version behind each report) and `tests/test_docs.py` (numbers,
  links, code versions and packaging are checked on every push).

**AgentMem Phase 3**
* C2 done (2026-12-31), its rules fixed first (protocol P3 §2); all six criteria are met. The memory store gains task
  labels and one memory per task (`add(tasks=…)`, `search(distinct=True)`), forgetting (`forget(keep=…)`,
  `create(when_full="forget")`), and a re-check in C. Stores written before still open. How deep the first re-check goes with
  `distinct` is what C2 chose. At 1/16 of the RAM the store is ahead of 8-bit by 3.6 and 2.6 points of Hit@5 when every
  format forgets single steps and shows one memory per task.
* C1 done (2026-12-29): showing one memory per task is worth +3.4 and +3.1 points of Hit@5 (P3-D met). No forgetting policy
  is adopted (P3-F not met): the store will forget single steps at random.
* Correction from C1: Phase 1's margins over 8-bit and float16 hold when those forget whole attempts. When they forget single
  steps, most of the margin disappears. README, RESULTS, ROADMAP and the Phase 1 conclusions now say so. On C1's new
  questions it is still above 0 at 1/16 of the RAM (`results/c1/margin.json`).
* C1 fixed (2026-12-29): the first run crashed on groups of tasks that span repositories, before anything was measured
  (protocol P3 §1.9). The tests now contain such groups.
* C1 built (2026-12-27): what to forget, and showing five different attempts instead of one.

**AgentMem Phase 2**
* B2b (2026-12-24): the CPU search rotates the question and builds its lookup table in C, without NumPy's threads; codes
  can be stored memory by memory (`layout="memory"`, now the CPU default). The CPU target is met: 5.52 ms.
* B2 (2026-12-23): the memory store `agentmem/` and the CPU search `turboquant/cpu_search.c`. Answers and crash safety as
  required; the CPU target is missed: 11.99 ms, against 10 ms. The first explanation (memory layout alone) was corrected the
  same day: the main cause is a thread clash.
* B1 (2026-12-23): fast GPU search `turboquant/fastsearch.py`: 8.09 ms at 3 bits with re-check.

**AgentMem Phase 1**
* A5 (2026-12-21): the deployment rule and its re-check depths, 80 / 40 / 20 / 10 for 1–4 bits; Phase 1 conclusions.
* A4 (2026-12-19): the equal-budget experiment. P1-G, P1-R and P1-U met; G2 not met.

## 0.9.0 — 2026-12-19 (first public release)
* Library `turboquant/`: TurboQuant_mse, TurboQuant_prod (QJL), bit-packed storage, vector index, KV cache for
  🤗 Transformers.
* Paper reproduction, Stages 1–8b, with reports in `results/`.
* AgentMem Phase 1: data audit (A1), protocol (A2), memories, questions, labels and embeddings (A3); A4 built, with its
  rules fixed.
