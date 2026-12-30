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

## 2 · C2 — both in the real store (fixed 2026-12-30, before any C2 measurement)
**Known when these rules were written:** all of C1, including, on the same new questions with exact search, that one memory
per task adds 0.034 / 0.031 Hit@5 (Qwen3 / gte), and that with the plain top 5 a full store is ahead of a random quarter of
the memories by 0.031 / 0.013 (`results/c1/margin.json`). C2-D and C2-E below are therefore not blind tests. What is
unknown: every answer of the real store, and every margin when *all* stores show one memory per task.

### 2.1 What the store gains (`agentmem/store.py`)
* **Tasks:** `add(…, tasks=[…])` gives a memory a task label (here the SWE-smith instance id). A 64-bit hash of it is
  one more file of the segment, checksummed like the others and read from disk for the candidates only, so the RAM budget
  does not change. A memory without a label is its own task. Stores written before C2 still open.
* **`search(…, distinct=True)`:** one memory per task (C1's arm `task1`). TurboQuant scores → the best D memories → float64
  re-check → down the exact order, taking a memory unless its task is already taken. While fewer than k are found and
  memories are left, D doubles. D starts at a depth fixed per bit width (§2.3). C1's arm also skipped identical texts;
  the store sees no texts, so it does not (the difference is reported).
* **`forget(keep=…)`:** keeps that share, or that number, of the memories and removes the others from RAM and disk, in one
  commit. C1's rule decides which: random single memories. "Random" is a fixed pseudo-random priority of (store seed,
  memory id), the highest kept, so what is kept is a uniform sample that does not depend on how the memories arrived.
* **When even 1 bit does not fit:** `create(…, when_full="forget")` forgets inside the same `add`, down to 90 % of what 1 bit
  can hold, so that not every later `add` has to rewrite the store. After such an `add` the store holds exactly the 90 %
  with the highest priority among everything ever added; until the next one it also holds the newest memories. The default
  stays `when_full="refuse"` (`BudgetError`): forgetting must be asked for.

### 2.2 Data
A3's embeddings, both models, 617,892 memories in A3's order with repository, task and step; A4's run-0 quantizer (as
B2). C1's questions: A3's 1,500 for tuning, the 10,750 new ones for judging, each fold searching a store from which its own
groups' memories were removed with `delete`. Labels, measures and intervals are C1's (§1.1, §1.6). **Exact reference:**
float64 search over the float16 vectors, one memory per task over the *complete* ranking (no cut-off at 200).

RAM budgets, as shares of fp32 for every memory:

| store | budget | what the rule does |
|---|---|---|
| `full` at 4, 3, 2, 1 bits | the least that holds everything at that width; 1/16 for 1 bit | keeps everything |
| `f32` | 1/32 | 1 bit, forgets |
| `f64` | 1/64 | 1 bit, forgets |

Every store is filled in 20 batches. The other formats at the same RAM are represented by their best case: exact search over
the random single steps they have room for (C1's five orders, mean) — 8-bit: 1/4, 1/8, 1/16 of the memories at 1/16, 1/32,
1/64 of the RAM; float16: 1/8, 1/16, 1/32 — and they too show one memory per task.

### 2.3 Choosing D
On the 1,500 tuning questions, within the repository and over the whole memory, D ∈ {1, 2, 4, 8, 16, 32} × k(b), with k(b) the
plain search's depth (80, 40, 20, 10 for 1, 2, 3, 4 bits). Chosen per width: the smallest D whose Recall@5 (share of the
exact reference's five memories that the store also returns) is ≥ 0.995 for both models and both scopes; if none is, the
largest. The four depths go into `agentmem/rule.py`. The new questions are only searched after that.

### 2.4 Checks (a failure marks the report failed)
1. **Inputs:** A4's code is `bc0476cb59f5eac9`; C1's report passes, is real and is `d5afe0762585d5ea`; its corpus, embedded
   bug reports and per-question file are present; A3's inputs verified.
2. **Reference:** its plain top 5 gives C1's saved per-question Hit@5 for ≥ 99.5 % of the new questions, means within 0.001,
   over everything and over C1's random single steps.
3. **No leak:** no answer to a new question comes from its own group.
4. **Tasks:** no two of the memories returned with `distinct` share a task, and fewer than five are returned only where the
   repository has fewer than five tasks.
5. **Forgetting:** after every `add` the store is within its budget; the kept ids equal those of a separate
   re-implementation of the priority rule; 20 batches and one single `add`, both then reduced to the same size, hold the same
   memories with the same codes (≥ 99.99 % of coordinates, as B2).
6. **Reopening:** a reopened store gives identical `distinct` answers; full verification passes; a flipped byte in the task
   file is detected.
7. **Killing:** B2's kill loop (64 batches of 1,000 real memories, 20 × `kill -9`) under a budget that makes the store
   forget. After every kill it opens, verifies, is within budget, and holds exactly the memories expected after the
   committed batches.
8. The unit tests inject a failure at every file operation of `forget`, of an `add` that forgets and of a budget cut that
   forgets; each leaves the store as before or as after.

### 2.5 Criteria (new questions, within the repository, both models)
* **C2-A — answers:** with `distinct`, Recall@5 against the exact reference is ≥ 0.99 and Hit@5 within 0.005 of it, for
  `full` at every width, and for `f32` and `f64` against exact search over the memories they kept.
* **C2-D — different attempts:** at 1 bit, `distinct` finds ≥ 0.02 more Hit@5 than the store's plain top 5, interval above 0.
* **C2-E — equal RAM:** at 1/16 of the RAM, `full` at 1 bit minus the best case of 8-bit, and minus that of float16: both
  intervals above 0. All of them show one memory per task.
* **C2-F — forgetting:** check 5 passes.
* **C2-R — reliability:** checks 6–8 pass.
* **C2-S — speed:** Qwen3, `full` at 3 bits and at 1 bit, `distinct`, one question at a time (B2's timed questions): median
  ≤ 10 ms within the repository on the CPU, within the repository on the GPU, and over the whole memory on the GPU.

**If one is not met:** C2-A — the width's depth is documented as approximate, with its measured recall. C2-D — `distinct` is
not recommended. C2-E — the README's equal-RAM claim is withdrawn for single-step forgetting. C2-F or C2-R — the feature is
not released. C2-S — recorded as missed; the answers stay.

**Reported, not judged:** L2 and L3; useful attempts; `distinct` in C1's arm (with the text rule) against the store's;
the margins at 1/32 and 1/64 of the RAM, where ours forgets too; 95th percentiles; the plain search's times; how long an
`add` that forgets takes. The new questions are not searched over the whole memory.

### 2.6 Details settled while building C2 (2026-12-30, before any measurement)
Nothing above changes; these fill gaps that the code had to decide.
* **The re-check runs in C** (`tq_rescore` in `turboquant/cpu_search.c`): the candidates' float16 vectors are read from the
  files and summed in float64 there. In Python, 640 candidates took most of a question's time. Sums can differ from NumPy's
  in the last bit, so check 1 also requires the *plain* search to give B2's saved answers (3 bits, top 10, both models, within
  the repository and over the whole memory) for ≥ 99.5 % of the tuning questions. It uses one thread (changed the same day,
  still before any measurement): with two, a question waited about 10 ms for the second whenever other programs kept both
  cores busy.
* **Deleted memories go first:** a full store that forgets drops them before it forgets anything else, and needs not forget
  if that is enough.
* **Fold stores:** each measurement opens a copy of the filled store (its files are never changed in place, so the copy shares
  them), re-encoded to the width in question, with the fold's memories deleted. For `f32` and `f64`, "the memories they
  kept" are therefore those without the fold's.
* **Depth before C2 has chosen it:** the library starts at 8 × k(b).
* **Kill loop:** the budget holds 40 % of its 64,000 memories at 1 bit, so the store forgets in more than half of the adds.
  The kills begin three batches after it first forgets, at random moments within three batches of the process's own pace;
  all of them must hit a store that has begun to forget.
* **Another GPU after a disconnect** can round a few codes differently. If a store that was lost cannot be filled again
  identically, that model's steps start again, so that all its numbers come from one store.
