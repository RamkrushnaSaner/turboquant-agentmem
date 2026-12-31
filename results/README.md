# Reports

One report per stage, written by the notebook that ran it on Colab and committed unchanged. What they show is in
[`docs/RESULTS.md`](../docs/RESULTS.md).

| Stage | Notebook | Report | Code version | Checks passed |
|---|---|---|---|---|
| 1 | `Stage_01_Foundations` | [`stage1_report.json`](stage1_report.json) | — | 17 / 17 |
| 2 | `Stage_02_TurboQuant_MSE` | [`stage2_report.json`](stage2_report.json) | — | 22 / 22 |
| 3 | `Stage_03_QJL` | [`stage3_report.json`](stage3_report.json) | — | 23 / 23 |
| 4 | `Stage_04_TurboQuant_Prod` | [`stage4_report.json`](stage4_report.json) | — | 22 / 22 |
| 5 | `Stage_05_Storage` | [`stage5_report.json`](stage5_report.json) | — | 13 / 13 |
| 6 | `Stage_06_Reproduce_4_1` | [`stage6_report.json`](stage6_report.json) | — | 39 / 39 |
| 7 | `Stage_07_Search_4_4` | [`stage7_report.json`](stage7_report.json) | — | 19 / 19 |
| 7b | `Stage_07b_Timing` | [`stage7b_timing.json`](stage7b_timing.json) | — | 10 / 10 |
| 8a | `Stage_08a_KVCache_NIAH` | [`stage8a_report.json`](stage8a_report.json) | `9e1ed4af4d0e3a9b` | 7 / 7 |
| 8a2 | `Stage_08a2_Diagnosis` | [`stage8a2_report.json`](stage8a2_report.json) | `1a2b0c0cabab39cb` | 16 / 16 |
| 8b | `Stage_08b_LongBench_T4` | [`stage8b_t4_report.json`](stage8b_t4_report.json) | `08b67174bd1ffc85` | 12 / 12 |
| A1 | `Stage_A1b_DataAudit` | [`a1/report.json`](a1/report.json) | `fdde27f73a163e73` | 9 / 9 |
| A3 | `Stage_A3_Embeddings` | [`a3/report.json`](a3/report.json) | `d7d3d6c7f332b7ab` | 21 / 21 |
| A4 | `Stage_A4_EqualBudget` | [`a4/report.json`](a4/report.json) | `bc0476cb59f5eac9` | 15 / 15 |
| A5 | `Stage_A5_Rule` | [`a5/report.json`](a5/report.json) | `8d199faf0bb79515` | 12 / 12 |
| B1 | `Stage_B1_FastSearch` | [`b1/report.json`](b1/report.json) | `d4e77236fcc4226b` | 38 / 38 |
| B2 | `Stage_B2_Store` | [`b2/report.json`](b2/report.json) | `7e66b60cc9cefde2` | 22 / 22 |
| B2b | `Stage_B2b_CPU` | [`b2b/report.json`](b2b/report.json) | `cdc395a28854f357` | 16 / 16 |
| C1 | `Stage_C1_Forget` | [`c1/report.json`](c1/report.json) | `d5afe0762585d5ea` | 25 / 25 |
| C2 | `Stage_C2_Store` | [`c2/report.json`](c2/report.json) | `e5967f414fdca68f` | 24 / 24 |

**Checks** say whether the measurement can be trusted. The pass criteria of a stage are separate, and can fail while all
checks pass (as in B2 and C1).

**Code version.** From Stage 8a on, a report stores a SHA-256 over the source files that produced it. The table gives its
first 16 digits; the `code_version()` of the stage names the files. The notebook holds exactly those files, and
`tests/test_docs.py` rebuilds every version in the table from the notebooks. For that reason the notebooks are never
edited, and neither are the library and stage files whose current version still matches a report.

**Other files**
* `stage8a/niah.jsonl`, `stage8b_t4/`: every answer of the KV-cache stages. `niah.jsonl` holds two code versions: the first
  session's 1,001 answers, and the final 1,040, which reuse them after three recomputed answers came out identical.
* `stage8b_t4_*.csv`: the tables of Stage 8b.
* `a5/per_question.npz`: A5's results per question.
* `c1/per_question.npz`: C1's results per question. `c1/margin.json`: compression's margin with intervals, computed from it
  by `tools/c1_margin.py`.
* `c2/per_question.npz`: C2's results per question. `c2/followup.json`: two questions asked after the run, answered from it
  by `tools/c2_followup.py`, which also draws the figure.
* `b2/cpu_diagnosis.json`: the test that found B2's thread clash, made on another machine by `tools/diagnose_b2_cpu.py`.
* `figures/`: the figures that the reports name (A1's was not kept; C1's was redrawn from its
  report by the same code).
