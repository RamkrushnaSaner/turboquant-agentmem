# LongBench (v1) official files — vendored unchanged

Source: https://github.com/THUDM/LongBench, commit `2e00731f8d0bff23dc4325161044d0ed8af94c1e`, folder `LongBench/`
(fetched 2026-12-09). Licence: MIT (see `LICENSE`, Copyright (c) 2023 THU-KEG & Zhipu AI).

Every file is byte-identical to the original (SHA-256 below, checked by `tests/test_stage8b_longbench.py` and by the
Stage 8b report). The notebook writes them from base64, because Jupyter drops whitespace-only lines from cells and
`metrics.py` has one.

| file | origin | SHA-256 |
|---|---|---|
| `metrics.py` | `LongBench/metrics.py` | `e22e2a2662e0f7e683137fa3541f64edb6a801e9138d16d2f3459a6ab9941323` |
| `eval.py` | `LongBench/eval.py` | `1a3acfc25d9b053e9bb75c479f7e385d0cb9989f0f7115346b7d632655967721` |
| `pred.py` | `LongBench/pred.py` — kept as text only (never imported); the tests read its rules | `fdbb0ab2bb68c822fc35126ac050ec60110396bd14fb6d27bed1969f6361835c` |
| `dataset2prompt.json` | `LongBench/config/dataset2prompt.json` | `56d22ad4f382169c2b8a11ff4c982a4a1bea096c8152b0f0b85b64686b157c30` |
| `dataset2maxlen.json` | `LongBench/config/dataset2maxlen.json` | `72966b3c0933e214591637fb085798c5e687ebff4ddaab5d99bbc31120532022` |
| `model2maxlen.json` | `LongBench/config/model2maxlen.json` | `2405c0b85b215a504fb6a8f69c4982db7e2be2d53d177c69891cdcf0fe78f3ce` |

`experiments/longbench.py` imports the metric functions from `metrics.py` and the metric-per-task table from
`eval.py`, so the scores are computed by LongBench's own code. `pred.py` (the generation script) needs a GPU cluster
setup and old model names, so its rules are re-implemented in `longbench.py`; the tests compare them with its text.
