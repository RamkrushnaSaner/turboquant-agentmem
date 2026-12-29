# AgentMem Phase 3 — what to forget, and showing different attempts (protocol)

Rules fixed before the measurements they govern. §1 was fixed on 2026-12-27, before any Phase 3 number exists; the
thresholds were set knowing Phase 1's results (A4's curve for forgetting at random, A5's count of repeated attempts).

**Why.** Phase 1 kept every memory by compressing it. When even 1 bit per coordinate does not fit, something must go, and
Phase 1 let whole attempts go at random: with a quarter of the memories left, exact search finds a useful past fix for
32.8 % of bug reports instead of 43.9 % (Qwen3; gte 33.3 % instead of 42.1 %). And exact search's top 5 comes from at
most 2 attempts for 34 % (Qwen3) and 23 % (gte) of the questions, so an agent often reads the same attempt five times.

**Two questions.** (1) Does showing *different* attempts find useful fixes more often? (2) Which memories can be
forgotten, decided before the next bug is known, so that less is lost than by chance?

**Related work.** REM ([arXiv 2610.27377](https://arxiv.org/abs/2610.27377)) stores one short document per solved
trajectory for coding agents and evicts it from the *context*; it reports no pruning of the store and no diversity
constraint. [arXiv 2606.12945](https://arxiv.org/abs/2606.12945) learns a value for each memory and separates forgetting
that sees the evaluation question from forgetting that does not; only the second is an honest test, and §1 allows only
that. [arXiv 2505.16067](https://arxiv.org/abs/2505.16067) deletes by past use. MMR is Carbonell & Goldstein (1998).

## 1 · C1 — measuring both on exact search (fixed 2026-12-27)

### 1.1 Data
A3's 617,892 memories (one step of one attempt each), its labels' definition (P1 protocol §5: L1 relevant = a solved
attempt on a bug in the same repository that shares a bug-patch file, and the step views, edits or names that file; L2 =
any step of such an attempt; L3 = as L1, unsolved attempts too) and its embeddings, both models (Qwen3-Embedding-0.6B,
gte-modernbert-base). Search is exact (float16 vectors, float64 scores, ties to the lower row) and within the bug's
repository. A5 found re-checked compressed search within 0.01 of exact; C2 tests the real 1-bit store.

### 1.2 Questions
* **Tuning:** A3's 1,500 questions. Their tasks were never in the memory. They have been looked at in A4, A5, B1 and B2,
  so nothing is concluded from them.
* **New:** every group of tasks that *is* in the memory gives one question, by A3's rule (its eligible task with the
  smallest id; the bug report of that task's attempt with the smallest `traj_id`; ≥ 20 characters; the patch names a
  file). The groups are split into **10 folds** (seeded). For a question of fold k the store is S_k: all memories except
  those of every group of fold k. S_k is fixed before anything is scored, and everything a policy uses (below) is
  computed from S_k alone.
* Averages are over questions with at least one relevant memory in their full store (S_k, or everything for the tuning
  questions), per label, as in A4.

### 1.3 Showing different attempts (nothing forgotten)
From the ranked list of a question, its first 200 memories, take memories in order until 5 are taken (10 for Hit@10):

| arm | a memory is skipped when |
|---|---|
| `plain` | never |
| `text` | its text is identical to one already taken |
| `att2`, `att1` | as `text`, or 2 (1) memories of its attempt are already taken |
| `task1` | as `text`, or a memory of its task is already taken |
| `mmr90`, `mmr70`, `mmr50` | not a skip: among the first 50, take next the memory with the highest λ·cos(question, m) − (1 − λ)·max cos(m, taken), λ = 0.9, 0.7, 0.5 |

Measured: Hit@5 (L1; also L2, L3), useful attempts in the top 5 (different attempts with an L1 memory there), different
attempts in the top 5, and the rank of the fifth memory taken (how deep a store must re-check).
**Chosen arm:** the highest Hit@5 on the tuning questions, averaged over the two models; arms within 0.001 of it are
decided by more useful attempts.

### 1.4 Forgetting
Keep the fraction f ∈ {1/2, 1/4, 1/8, 1/16} of S: exactly ⌊f·|S|⌋ memories. A policy gives every memory a value from what
the agent had when it stored it; no solved flag, no bug patch, no label, no evaluation question.

| policy | value (higher = kept) |
|---|---|
| `random-attempts` | whole attempts in a random order while they fit: A4's five orders |
| `random-steps` | single memories at random, five seeds |
| `copies` | − the largest cosine to an earlier memory (lower row) of the same repository |
| `kind` | by the step's own action: 5 edits an existing file · 4 views a file the attempt edits at any time · 3 views another file · 2 searches (grep, find, …) · 1 runs something else · 0 creates a file, submits, or acts on nothing recognised |
| `report` | cosine to the bug report of its own attempt, embedded as a question |
| `use` | Σ 1⁄rank over the past questions that would have retrieved it in their top 100; past questions = the new questions of the groups in S, each searching S without its own group |
| `learned` | a logistic regression on 12 features (`copies`, `report`, log(1 + `use`), the kinds one-hot without 0, relative position in the attempt, log of the attempt's length, log of the text's length, identical-copy flag), ridge 10⁻³, fitted to separate L1-relevant from other memories of the same repository over the tuning questions (each question weighs the same, relevant and other memories half each), with rows and features of S only |

Each value ranks memories in one of three scopes, so 5 × 3 = 15 candidates: over the whole store (`all`); within each
repository, every repository keeping the share f (`repo`); within each attempt, every attempt keeping about f (`att`,
systematic sampling: key (rank + u) ⁄ length with a random u per attempt). Ties are broken at random (seeded).

On the tuning questions `learned` is cross-fitted in 5 parts, so no question scores a policy that was fitted to it.
**Chosen policy:** the highest Hit@5 (L1, `plain`) at f = 1/4 on the tuning questions, averaged over the two models.
Every candidate is also measured on the new questions and reported; only the chosen one is judged.

**Reported separately, not judged:** `solved-first` — solved attempts before unsolved ones, then the chosen policy. L1 and
L2 count solved attempts only, so this flag is partly the label itself; L3 is its fairer reading.

### 1.5 Checks (a failure marks the report failed)
1. **Inputs:** A3's report and every embedding shard verified; A4's code is `bc0476cb59f5eac9` (it makes the random orders).
2. **Questions:** no group of a fold has a memory in S_k; every group is in exactly one fold; no tuning question's group
   is among the new ones; the question's text is its attempt's report.
3. **Labels:** the code for the new questions gives A3's saved labels on A3's questions, exactly; 200 new questions are
   labelled again row by row, by independent code, and agree.
4. **Embeddings of the bug reports:** 250 of A3's questions embedded again agree with A3's (minimum cosine ≥ 0.9999);
   unit norms within 10⁻³; every distinct report embedded once.
5. **Reproduction:** on the tuning questions, exact search over everything and `random-attempts` at 1/2 … 1/16 give A4's
   per-question Hit@5 (`results/a5/per_question.npz`, fp32) for ≥ 99.5 % of questions, means within 0.001.
6. **No peeking:** for one fold, every policy is computed again with that fold's bug reports, questions and labels
   replaced by noise; the kept memories must be identical, for both models.
7. **Budgets:** every policy keeps exactly ⌊f·|S|⌋ memories (`random-attempts`: at most, by less than one attempt).
8. **Metrics:** Hit@5, useful attempts and every arm's list equal a plain re-implementation on 100 questions.
9. The unit tests of the policies, arms and folds pass.

### 1.6 Intervals
Differences are paired by question. 95 % intervals come from 2,000 bootstrap resamples, once over questions and once over
repositories (whole repositories drawn, because their questions share memories). "Above 0" below means both.

### 1.7 Criteria (on the new questions)
* **P3-D — different attempts:** the chosen arm's Hit@5 is at least 0.02 above `plain`, the interval above 0, on both
  models.
* **P3-F — forgetting:** at f = 1/4 with `plain`, on both models, (a) the chosen policy recovers at least half of what
  random forgetting loses: (H_policy − H_random) ⁄ (H_all − H_random) ≥ 0.5; (b) H_policy − H_random has its interval above
  0; (c) under L2, which ignores the files a step touches, the policy is not below random. H_random is the *better* of
  `random-attempts` and `random-steps` on the same questions (mean over five seeds), separately per model and label.

If P3-D is not met the store keeps returning the plain top 5. If P3-F is not met, forgetting falls back to the better
random policy, whose measured cost is then the price of forgetting.

### 1.8 Details settled while building C1 (2026-12-27, before any measurement)
Nothing above changes; these fill gaps that the code had to decide.
* **Ties:** scores are rounded to 2⁻⁴⁰ (≈ 10⁻¹²) before ranking, so that identical vectors tie exactly on any processor
  and the lower row wins, as §1.1 says.
* **`copies`:** a memory whose text is identical to an earlier one has cosine 1 by definition.
* **`kind`:** shell commands are cut at `&&`, `||`, `;`, `|` and line ends (not inside quotes), and each piece is read by
  its first word: `grep`, `find`, `ls` … search; `cat`, `head`, `sed -n` … with a file view it; `sed -i` edits; a
  redirection into a file creates it; `cd`, `echo` … count for nothing; anything else runs something. A step takes its
  highest kind. Editing a file that the same attempt created counts 0, like creating it. Viewing a folder is a search.
* **`report`:** an attempt without a bug report takes the median value of the store.
* **Arms:** where the first 200 memories cannot fill five places, fewer are shown.
* **`learned` on the tuning questions:** its features come from the full store; only the fit is split in five parts.
* **Equal scores in the choice:** the first in the tables' order wins.
* **No peeking (check 6)** also replaces the fold's own memories (vectors, texts, kinds, lengths) by noise, and compares
  the complete keep orders, which is stricter than comparing the kept memories.
* **Reported, not judged:** the chosen policy together with the chosen arm, at every fraction, because that is what C2
  builds into the store.

### 1.9 A crash in the first run, and its fix (2026-12-29, before any measurement)
The first run stopped while computing `use` for the first model. By then it had made the questions and embedded their bug
reports; no value, arm or policy had been scored. The code assumed that a group of tasks lies in one repository, but tasks
of different repositories can share a bug report or a bug patch. A question searches its own repository only (§1.1), so
memories of its group in other repositories are never candidates for it, and the code now skips them there. No rule
changes: such a group is still one question, in one fold, and all of its memories leave that fold's store. The report
states how many groups span repositories.
