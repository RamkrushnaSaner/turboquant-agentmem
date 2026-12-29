"""What keeping every memory is worth against keeping a random share of single steps, on C1's new questions.

Phase 1 compared formats at equal RAM and made the precise ones forget whole attempts. C1 found that forgetting single
steps is much cheaper, so this script measures the margin again, paired by question, with C1's intervals (2,000 bootstrap
resamples over questions and over repositories). Exact search stands in for every format: a re-checked TurboQuant gives
the same answers (A5), and 8-bit differs from exact search by at most 0.001 Hit@5 (A4).

    python tools/c1_margin.py        # reads results/c1/per_question.npz, writes results/c1/margin.json
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from experiments import agentmem_forget as G  # noqa: E402

LABELS = {"L1": "hit5", "L2": "hit5_L2", "L3": "hit5_L3"}


def main() -> None:
    with open(os.path.join(ROOT, "results", "c1", "report.json"), encoding="utf-8") as f:
        rep = json.load(f)
    z = np.load(os.path.join(ROOT, "results", "c1", "per_question.npz"))
    out = {"version": rep["version"], "models": {}}
    for key, r in rep["models"].items():
        everything, out["models"][key] = z[f"{key}/arms"][G.ARMS.index("plain")], {}
        for j, f in enumerate(G.FRACTION_NAMES):
            steps, row = z[f"{key}/policy/random-steps"][j], {}
            for label, measure in LABELS.items():
                has, m = z[f"has_{label}"], G.MEASURES.index(measure)
                assert abs(everything[has, m].mean(dtype=np.float64) - r["all"][label]) < 1e-9
                row[label] = G.boot((everything - steps)[has, m], z["q_repo"][has])
            out["models"][key][f] = row
    with open(os.path.join(ROOT, "results", "c1", "margin.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    for key, rows in out["models"].items():
        for f, row in rows.items():
            print(key, f, *(f"{x} {b['diff']:+.3f} [{b['lo_repo']:+.3f}, {b['hi_repo']:+.3f}]" for x, b in row.items()))


if __name__ == "__main__":
    main()
