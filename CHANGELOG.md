# Changelog

## Unreleased
* AgentMem A4 results (2026-12-19): P1-G, P1-R, P1-U met; G2 not met (search speed, plain 3-bit faithfulness); H3 met;
  the mean-removal prediction (§13) supported; extras X1 and X2. `results/a4/`, `docs/RESULTS.md`.
* AgentMem A5 built (2026-12-19): deployment rule `experiments/agentmem_rule.py`, stage `experiments/stage_a5.py`
  (re-analysis of A4, re-check depth sweep, diagnostic), tests, notebook; protocol §16 fixed first.
* AgentMem A5 results (2026-12-21): re-check depths k(b) = 80 / 40 / 20 / 10 for 1–4 bits; the rule matches choosing
  in hindsight (held-out regret ≤ 0.01) in 11 of 12 cells; Matryoshka option dropped. `RECHECK_DEPTH` set from the run.
  Phase 1 conclusions: `docs/AGENTMEM_P1_CONCLUSIONS.md`. `results/a5/`.
* Phase 2 · B1 built (2026-12-21): `turboquant/fastsearch.py` (bit-plane layout, Triton kernels, re-check), stage
  `experiments/stage_b1.py`, tests, notebook; protocol `docs/AGENTMEM_P2_PROTOCOL.md` §1 fixed first.
* Phase 2 · B1 results (2026-12-23, T4): 38 / 38 checks; B1-S and G2 with re-check met (3 bits: 8.09 ms, Recall@5
  0.9993, 10.6× smaller); G2 as written not met. `results/b1/`.
* Phase 2 · B2 built (2026-12-23): the memory store `agentmem/` (`MemoryStore`: segments + manifest, checksums, lock,
  add / search / delete / compact / set_budget / reopen, the rule as `agentmem/rule.py`), the CPU search
  `turboquant/cpu_search.c` (lookup tables; a portable and an AVX2 implementation, bit-for-bit the same scores, the
  faster chosen at load), the kill loop `experiments/b2_killloop.py`, stage `experiments/stage_b2.py`, tests
  (a failure injected at every file operation of every change), notebook; protocol §2 fixed first. `agentmem` added
  to the package.
* Phase 2 · B2 results (2026-12-23, T4): 22 / 22 checks. The store's codes and answers equal A5's for 100 % of
  questions (both models, 3 bits; 1 bit after re-encoding); CPU = float64 = GPU; reopening, checksums, deleting,
  compaction, 20 / 20 kills and every injected failure pass. B2-A and B2-R MET; B2-S NOT MET: CPU search within the
  repository 11.99 ms (target 10 ms); GPU 7.93 ms within the repository, 7.77 ms whole memory. `results/b2/`.
* B2 correction (2026-12-23): the CPU miss was first put down to the memory layout alone; a test shows the main cause is
  NumPy's OpenBLAS helper thread holding a core after the rotation (`results/b2/cpu_diagnosis.json`). Verdicts unchanged.
* Phase 2 · B2b built (2026-12-23): the CPU search rotates the question and builds its lookup table in C (no BLAS call
  before the kernel); memory-wise codes as an optional RAM layout (`layout="memory"`, same bytes, same scores, same
  files); every store test runs in both layouts; stage `experiments/stage_b2b.py`, notebook; protocol §3 fixed first.
* Phase 2 · B2b results (2026-12-24, Colab T4 runtime): 16 / 16 checks, B2b-A and B2b-S MET. CPU search within the
  repository 5.52 ms (B2's path 11.94 ms in the same run), answers unchanged; the thread clash confirmed as the main
  cause. `DEFAULT_CPU_LAYOUT` is now "memory", by the rule fixed in advance; gte was slower with it. `results/b2b/`.
* Phase 3 · C1 built (2026-12-27): `experiments/agentmem_forget.py` (new questions in folds, five forgetting policies in
  three scopes, seven ways to diversify the top 5, exact search over what is kept), stage `experiments/stage_c1.py`,
  tests (every tool against a plain re-implementation; a policy that peeks is caught), notebook; protocol
  `docs/AGENTMEM_P3_PROTOCOL.md` §1 fixed first, details of §1.8 before any measurement.

## 0.9.0 — 2026-12-19 (first public release)
* Library `turboquant/`: TurboQuant_mse, TurboQuant_prod (QJL), exact bit-packed storage, vector-search index,
  KV cache for 🤗 Transformers.
* Paper reproduction, Stages 1–8b, with reports in `results/` (2026-11-29 → 2026-12-10).
* AgentMem Phase 1: A1 / A1b data audit (2026-12-11), A2 pre-registered protocol (2026-12-11), A3 memory set,
  questions, labels and embeddings (2026-12-17), A4 equal-budget experiment built (2026-12-17; check made float-aware
  2026-12-18, protocol §15) — results pending.
* Tag `phase1-preregistered`: the A4 rules (protocol §14–§15) as frozen before any compressed result.
