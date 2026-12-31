# AgentMem Phase 1 — conclusions (2026-12-21)

**The question.** A coding agent keeps a long-term memory of its past steps: 617,892 steps from SWE-smith bug-fixing
attempts across Python repositories. When a new bug report arrives, does the memory hand back, among its top 5, a past
step from an attempt that worked on the same bug file (Hit@5, label L1)? With a fixed amount of RAM, is it better to keep
**fewer memories at full precision** or **more memories compressed**? Rules: [`AGENTMEM_P1_PROTOCOL.md`](AGENTMEM_P1_PROTOCOL.md)
(fixed before each result). Numbers: [`results/a4/report.json`](../results/a4/report.json),
[`results/a5/report.json`](../results/a5/report.json) and [`RESULTS.md`](RESULTS.md).

## The answer in one paragraph
**Keep every memory, compressed, and keep a float16 copy on disk to re-check the few you return.** At a tight budget,
remembering more beats remembering precisely, on both embedding models (A4). With a re-check, you do not even have to
trade precision away. At **1/16 of the RAM** that fp32 needs for all memories (90.7 MB instead of 1.27 GB at fp16),
TurboQuant 1 bit with the top 80 re-checked gives a Hit@5 of **0.4394 on Qwen3-Embedding-0.6B — the same as exact search
over everything (0.4394)** — and 0.4206 on gte-modernbert (exact: 0.4208). At that budget fp16 gets 0.258 / 0.261 and
8-bit 0.328 / 0.332, because they can only keep part of the memory.

*Update 2026-12-30: these margins are too large. They hold when fp16 and 8-bit forget whole attempts, as A4 made them. Stage
C1 found that forgetting single steps at random is much cheaper: at the same RAM, fp16 then gets about 0.385 / 0.396 and 8-bit
0.416 / 0.418. Keeping everything compressed is still level or ahead, by far less: at 1/16 of the RAM by 0.031 [+0.021, +0.041] /
0.013 [+0.002, +0.025] over 8-bit on C1's new questions ([RESULTS, C1, point 5](RESULTS.md)). The comparisons below are with whole attempts.*

*Update 2026-12-31: when every format also shows one memory per task, the margin at 1/16 of the RAM is 0.036 [+0.023, +0.048] /
0.026 [+0.016, +0.036] over 8-bit and 0.074 / 0.058 over fp16, measured with the real store ([RESULTS, C2](RESULTS.md)).*

## What Phase 1 shows
**1 · The pre-registered decision is go** (§10, A4). At ⅛ of the fp32 RAM, TurboQuant 3 bits beats 8-bit by +0.047
[+0.031, +0.063] and fp16 by +0.104 [+0.084, +0.125] on Qwen3; the second model agrees (+0.046 [+0.031, +0.062] vs 8-bit).
Phase 2 builds the store with TurboQuant as the default format.

**2 · With a re-check, the bit width sets the re-check depth, not the quality** (A5). Re-ranking TurboQuant's top k by
exact score restores exact search's answers. How deep the re-check must go for the top 5 to match exact search
≥ 99 % of the time on both models:

| TurboQuant | k(b), re-checked | Recall@5 at k(b): Qwen3 / gte | without re-check |
|---|---|---|---|
| 1 bit | **80** | 0.9995 / 0.9939 | 0.7319 / 0.6372 |
| 2 bits | **40** | 0.9997 / 0.9935 | 0.7878 / 0.6912 |
| 3 bits | **20** | 0.9994 / 0.9941 | 0.8578 / 0.7816 |
| 4 bits | **10** | 0.9979 / 0.9902 | 0.9136 / 0.8644 |

**3 · The deployment rule** (`experiments/agentmem_rule.py`, §16). Given n memories of dimension d and a RAM budget:
1. if every memory fits at fp16, use fp16 with exact search — no compression;
2. otherwise use TurboQuant at the **largest bit width that keeps every memory**, and re-check its top k(b) (table
   above) against the float16 copy on disk;
3. if even 1 bit cannot keep every memory, keep what fits at 1 bit (which memories to drop is Phase 3's question).

Hit@5 within the repository at A4's six budgets (fraction of the fp32 RAM for all memories), A5's per-question
re-analysis of A4 plus the re-check sweep:

| budget | rule's pick (Qwen3) | rule | fp16 | 8-bit | rule − 8-bit | held-out regret |
|---|---|---|---|---|---|---|
| 1/32 | 1 bit, keeps 86.8 % | 0.417 | 0.198 | 0.259 | +0.158 [+0.137, +0.179] | **+0.017** [+0.001, +0.030] |
| 1/16 | 1 bit, re-check 80 | 0.439 | 0.258 | 0.328 | +0.112 [+0.090, +0.133] | −0.004 |
| ⅛ | 3 bits, re-check 20 | 0.439 | 0.328 | 0.385 | +0.054 [+0.038, +0.071] | −0.005 |
| ¼ | 4 bits, re-check 10 | 0.439 | 0.385 | 0.440 | −0.0004 [−0.0026, +0.0017] | −0.005 |
| ½ | 4 bits, re-check 10 | 0.439 | 0.439 | 0.440 | −0.0005 | −0.005 |
| 1 | fp16 | 0.439 | 0.439 | 0.440 | −0.0005 | −0.005 |

| budget | rule's pick (gte) | rule | fp16 | 8-bit | rule − 8-bit | held-out regret |
|---|---|---|---|---|---|---|
| 1/32 | 1 bit, keeps 85.6 % | 0.419 | 0.208 | 0.261 | +0.158 [+0.137, +0.178] | −0.006 |
| 1/16 | 1 bit, re-check 80 | 0.421 | 0.261 | 0.332 | +0.089 [+0.067, +0.111] | +0.003 |
| ⅛ | 3 bits, re-check 20 | 0.421 | 0.333 | 0.378 | +0.043 [+0.026, +0.060] | +0.003 |
| ¼ | 4 bits, re-check 10 | 0.423 | 0.378 | 0.422 | +0.001 [−0.002, +0.004] | +0.002 |
| ½ | 4 bits, re-check 10 | 0.423 | 0.420 | 0.422 | +0.001 | +0.002 |
| 1 | fp16 | 0.421 | 0.421 | 0.422 | −0.001 | +0.004 |

*Held-out regret*: in each of 1,000 random halvings of the bug reports, the best of A4's formats is picked on one half
and scored against the rule on the other half (mean, and its 2.5–97.5 % range where it matters). It removes the luck of
choosing the winner in hindsight. **The rule is as good as choosing in hindsight (≤ 0.01) in 11 of 12 cells.** The
exception is Qwen3 at 1/32, where binary codes win (0.434 vs 0.417): with no rotation matrix and 4 fewer bytes per
memory, they keep more memories at that budget. On gte, binary codes lose there (0.410 vs 0.419), so the rule keeps
TurboQuant. Where fp16 or 8-bit must leave out a real share of the memories (fp16 up to ¼, 8-bit up to ⅛), the rule
beats them by 0.04–0.22; where they keep all or nearly all, it ties.

**4 · Exact search is not the ceiling, but it is not beaten either** (A5). In A4, compressed search seemed to find useful
fixes slightly more often than exact search on gte. A5 tested this with intervals: **no difference shown on either
model** (§16's reading). On gte only 4 bits is above exact (+0.011 [+0.002, +0.021]); on Qwen3, 1 and 2 bits are
slightly *below* it (−0.012 [−0.024, −0.001] and −0.012 [−0.022, −0.003]), and the re-check closes that (+0.013
[+0.003, +0.022] at 2 bits). Usefulness within the repository moves by about ±1 point with precision, in no consistent
direction.

**5 · Near-duplicate steps crowd the top 5, but that does not explain the differences** (A5 diagnostic, not supported).
Exact search's top 5 comes from at most 2 attempts for 34 % of bug reports on Qwen3 and 23 % on gte. On gte, compressed
search spreads its top 5 over more attempts (1 bit: +0.102 [+0.070, +0.135]), and questions where it spreads gain more
hits (1 bit: +0.032 [+0.002, +0.061]). Both intervals are above 0 at one width of four on gte and at none on Qwen3, short of the 3 of 4 the
reading required. The crowding itself is a lead for Phase 3: return distinct attempts, not five steps of one.

**6 · Two options dropped.** Half the dimensions at 4 bits instead of 2 bits (Matryoshka; A4's X2 had +0.016) gains
only +0.0005 [+0.0000, +0.0015] once both are re-checked, so the rule does not use it. Mean removal (§13) improves
faithfulness without re-check, most where the embeddings share a large mean (ρ 0.53 on gte), but a re-check already
restores exact answers. Its value is a shallower re-check, which A5 did not measure.

## What Phase 1 does not show
* **Speed (G2 not met).** The current index decodes every memory for every question: 212.8 ms per search on a T4,
  against 8.0 ms for exact fp16 matrix multiplication. The re-check adds k random reads of 2d bytes from disk per
  question (1 bit: 80 × 2 KB at d = 1,024). Only the depth-20 re-check was timed (+0.7 ms on Colab).
  *Update 2026-12-23: Phase 2's B1 search meets G2 with re-check — 8.09 ms per search at 3 bits on a T4, every width
  ≤ 10 ms, with the same answers ([RESULTS](RESULTS.md)).*
* **The fallback.** When even 1 bit cannot keep every memory (1/32 here), the rule's re-check was not measured, and which
  memories to give up was a random choice of attempts.
* **Generality.** One task family (Python bug fixing, SWE-smith), retrieval only (not whether the agent then fixes the
  bug), two embedding models, one GPU type. The label is lenient: the median bug report has 31.5 relevant memories.
* **A prospective test.** The rule was designed after seeing A4. The held-out regret guards against picking noise, but
  only new data can test the rule.

## Phase 2 brief
1. **A fast search over the packed codes** (a lookup-table / asymmetric-distance kernel on the GPU and CPU), with G2's
   target of ≤ 10 ms per search at 617,892 memories on a T4, batch 1, and a re-check whose disk reads are measured at
   every k(b).
2. **The store.** Codes in RAM, float16 copy on disk, memories added as they arrive (TurboQuant needs no training). When
   the memory outgrows its budget, the rule picks fewer bits and the codes are re-encoded from the disk copy.
3. **A prospective test of the rule** on data it has not seen: another task family or a later period of trajectories.
4. **Phase 3** — what to forget at the fallback, and returning distinct attempts instead of near-duplicate steps.
