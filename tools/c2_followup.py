"""Two questions asked after C2 had run, on its per-question results, and the figure of its equal-RAM test.

* What does forgetting cost? The stores that had to forget (1/32 and 1/64 of fp32's RAM) minus the full store.
* How much less RAM for the same answers? Ours in 1/64 of the RAM minus the best case of 8-bit in 1/16.

One memory per task everywhere; paired by question, with C1's intervals. Exploratory: not part of the protocol.

    python tools/c2_followup.py      # reads results/c2/, writes results/c2/followup.json, results/figures/c2_equal_ram.png
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
PAIRS = {"f32 - full": ("f32/distinct", "full-1/distinct"), "f64 - full": ("f64/distinct", "full-1/distinct"),
         "f64 - 8-bit at 1/16": ("f64/distinct", "exact/1/4/distinct")}
TITLES = {"qwen3-0.6b": "Qwen3-Embedding-0.6B", "gte-modernbert": "gte-modernbert-base"}


def followup(rep: dict, z) -> dict:
    from experiments.agentmem_forget import boot

    out = {"version": rep["version"], "models": {}}
    for key in rep["models"]:
        out["models"][key] = {
            name: {L: boot((z[f"{key}/{a}"] - z[f"{key}/{b}"])[z[f"has_{L}"], j], z["q_repo"][z[f"has_{L}"]])
                   for j, L in enumerate(("L1", "L2", "L3"))} for name, (a, b) in PAIRS.items()}
    return out


def draw(rep: dict):
    """Hit@5 against the RAM budget: our store, the best case of 8-bit and of float16. Returns the figure."""
    import matplotlib.pyplot as plt

    budgets = ["1/64", "1/32", "1/16"]
    look = {"ours": ("TurboQuant, 1 bit", "#0B5FA5", "o", "-", 2.2), "8-bit": ("8-bit", "#6B6B6B", "s", "--", 1.4),
            "float16": ("float16", "#6B6B6B", "^", ":", 1.4)}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
    for ax, (key, r) in zip(axes, rep["models"].items()):
        ax.axhline(r["exact"]["all/distinct"]["hit5"], color="#9A9A9A", lw=0.8, zorder=1)
        for who, (name, color, marker, dash, width) in look.items():
            y = [r["margins"][b][who]["hit5"] for b in budgets]
            ax.plot(range(3), y, dash, color=color, marker=marker, ms=6, lw=width, zorder=3)
            keeps = [r["share_held"].get(r["margins"][b]["ours"]["store"], 1) if who == "ours" else
                     1 / int(r["margins"][b][who]["keeps"][2:]) for b in budgets]
            for x, v, k in zip(range(3), y, keeps):
                ax.annotate("12.5%" if k == 1 / 8 else f"{k:.0%}", (x, v), (0, -13), textcoords="offset points", ha="center", va="center", fontsize=7, color=color)
            if ax is axes[1]:
                ax.annotate(name, (2, y[2]), (10, 0), textcoords="offset points", va="center", fontsize=9, color=color)
        ax.set_title(TITLES[key], loc="left", fontsize=9)
        ax.set_xticks(range(3), budgets)
        ax.set_xlim(-0.25, 2.25)
        ax.set_ylim(0.26, 0.49)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("Bug reports with a useful fix\nin the top 5 (Hit@5)", fontsize=9)
    axes[0].text(-0.22, rep["models"]["qwen3-0.6b"]["exact"]["all/distinct"]["hit5"] + 0.003,
                 "exact search over every memory", fontsize=7, color="#6B6B6B")
    axes[0].text(2.22, 0.263, "small labels: share of the memories kept", fontsize=7, color="#6B6B6B", ha="right")
    fig.supxlabel("RAM, as a share of what float32 needs for every memory", fontsize=9)
    fig.tight_layout()
    return fig


def main() -> None:
    with open(os.path.join(ROOT, "results", "c2", "report.json"), encoding="utf-8") as f:
        rep = json.load(f)
    out = followup(rep, np.load(os.path.join(ROOT, "results", "c2", "per_question.npz")))
    with open(os.path.join(ROOT, "results", "c2", "followup.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    for key, rows in out["models"].items():
        for name, row in rows.items():
            print(key, name, *(f"{x} {b['diff']:+.3f} [{b['lo_repo']:+.3f}, {b['hi_repo']:+.3f}]" for x, b in row.items()))
    draw(rep).savefig(os.path.join(ROOT, "results", "figures", "c2_equal_ram.png"), dpi=200)


if __name__ == "__main__":
    main()
