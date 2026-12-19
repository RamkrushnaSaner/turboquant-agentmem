"""Stage 1 verification report: paper constants vs this implementation, plus figures.

Run from the project root:  python -m experiments.stage1_report
Writes results/stage1_report.json and results/figures/stage1_*.png
"""
from __future__ import annotations

import json
import math
import os
import time

import matplotlib
import numpy as np
import torch
from scipy import stats

import turboquant as tq
from turboquant import codebook as cb
from turboquant import distributions as dist
from turboquant.rotation import random_rotation

matplotlib.use("Agg")  # the report only writes PNG files; the notebook displays them
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
FIGS = os.path.join(RESULTS, "figures")

# Validated categorical slots (light mode), fixed order.
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)


def build_report(device=None) -> dict:
    device = device or tq.default_device()
    t0 = time.time()
    checks = []

    def check(name, ours, paper, ok, note=""):
        checks.append({"check": name, "ours": ours, "paper": paper, "pass": bool(ok), "note": note})

    # --- Paper constants (SPEC §3) ------------------------------------------------------------
    d_hi = 4096
    c1 = cb.solve_codebook(d_hi, 1).centroids[1] * math.sqrt(d_hi)
    check("b=1 centroid × √d (d=4096)", round(float(c1), 4), round(math.sqrt(2 / math.pi), 4),
          abs(c1 - math.sqrt(2 / math.pi)) < 1e-3, "paper: ±√(2/(πd)) for large d")
    c2 = cb.solve_codebook(d_hi, 2).centroids[2:] * math.sqrt(d_hi)
    check("b=2 centroids × √d (d=4096)", [round(float(v), 4) for v in c2], list(cb.PAPER_CENTROIDS_B2),
          abs(c2[0] - 0.453) < 5e-4 and abs(c2[1] - 1.51) < 5e-3)
    tol = {1: 0.01, 2: 0.001, 3: 0.01, 4: 0.001}
    for b, ref in cb.PAPER_MSE_VALUES.items():
        v_hi = cb.solve_codebook(d_hi, b).unit_mse
        v_128 = cb.solve_codebook(128, b).unit_mse
        check(f"D_mse b={b} (d=4096; d=128 shown in note)", round(float(v_hi), 5), ref, abs(v_hi - ref) <= tol[b],
              f"d=128: {v_128:.5f}; Thm1 bound {cb.theorem1_mse_upper_bound(b):.4f}; Thm3 lower {cb.theorem3_mse_lower_bound(b):.4f}")
    for d in (128, 4096):
        h = cb.solve_codebook(d, 4).entropy_bits()
        check(f"index entropy b=4 (d={d})", round(h, 3), 3.8, abs(h - 3.8) < 0.05)
    for b in range(1, 7):
        v = cb.solve_codebook(128, b).unit_mse
        check(f"Thm3 ≤ D_mse ≤ Thm1, b={b} (d=128)", round(v, 6),
              [round(cb.theorem3_mse_lower_bound(b), 6), round(cb.theorem1_mse_upper_bound(b), 6)],
              cb.theorem3_mse_lower_bound(b) <= v <= cb.theorem1_mse_upper_bound(b))

    # --- Lemma 1 on the data path -------------------------------------------------------------
    x = dist.sample_sphere(20000, 128, seed=2024, device=device).double().cpu().numpy()
    p = stats.kstest(x[:, 0], lambda t: dist.cdf(t, 128)).pvalue
    check("KS: sampled coordinate ~ f_X (d=128)", round(p, 4), "> 0.001", p > 1e-3)

    # --- Rotation: worst-case input e1, many independent rotations ------------------------------
    d = 32
    e1 = torch.zeros(d, dtype=torch.float64); e1[0] = 1
    y = np.array([(random_rotation(d, 50_000 + s, dtype=torch.float64) @ e1)[0].item() for s in range(3000)])
    p = stats.kstest(y, lambda t: dist.cdf(t, d)).pvalue
    check("KS: (Π e1)_0 over 3000 rotations ~ f_X (d=32)", round(p, 4), "> 0.001", p > 1e-3,
          "Haar property needed by Theorem 1 (ASSUMPTIONS A1)")
    P = random_rotation(1536, seed=1, dtype=torch.float64)
    err = (P.T @ P - torch.eye(1536, dtype=torch.float64)).abs().max().item()
    check("orthogonality ‖ΠᵀΠ−I‖∞ (d=1536, fp64)", f"{err:.1e}", "< 1e-12", err < 1e-12)

    report = {
        "stage": 1,
        "environment": tq.environment_report(),
        "device_used": str(device),
        "seconds": round(time.time() - t0, 1),
        "all_pass": all(c["pass"] for c in checks),
        "checks": checks,
        "codebooks_d128": {b: cb.solve_codebook(128, b).centroids.tolist() for b in range(1, 5)},
    }
    return report


def make_figures() -> list[str]:
    os.makedirs(FIGS, exist_ok=True)
    paths = []

    # Figure 1 — Lemma 1: exact density vs samples vs Gaussian limit
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, d in zip(axes, (16, 128)):
        xs = dist.sample_sphere(50000, d, seed=1).numpy()[:, 0]
        grid = np.linspace(-4.5, 4.5, 600) / math.sqrt(d)
        ax.hist(xs, bins=90, density=True, color="#d9d9d9", edgecolor="white", linewidth=0.5, label="samples")
        ax.plot(grid, dist.pdf(grid, d), color=C1, linewidth=2, label="exact f_X (Lemma 1)")
        ax.plot(grid, stats.norm.pdf(grid, scale=1 / math.sqrt(d)), color=C2, linewidth=2,
                linestyle=(0, (4, 3)), label="N(0, 1/d) limit")
        ax.set_title(f"One coordinate of a random unit vector, d = {d}", color=INK, fontsize=11, loc="left")
        ax.set_xlabel("coordinate value", color=INK2)
        _style(ax)
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    paths.append(os.path.join(FIGS, "stage1_lemma1_density.png"))
    fig.savefig(paths[-1], dpi=130)

    # Figure 2 — optimal codebooks over the density (d = 128)
    d = 128
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.0), sharey=True)
    grid = np.linspace(-4, 4, 600) / math.sqrt(d)
    for ax, b in zip(axes, (1, 2, 3, 4)):
        c = cb.solve_codebook(d, b)
        ax.fill_between(grid * math.sqrt(d), dist.pdf(grid, d) / math.sqrt(d), color="#ececec")
        for t in c.boundaries:
            ax.axvline(t * math.sqrt(d), color=INK2, linewidth=0.8, linestyle=(0, (2, 2)))
        ax.vlines(c.centroids * math.sqrt(d), 0, dist.pdf(c.centroids, d) / math.sqrt(d), color=C1, linewidth=2)
        ax.set_title(f"b = {b}: {2 ** b} levels, d·C = {c.unit_mse:.4f}", color=INK, fontsize=10, loc="left")
        ax.set_xlabel("√d × coordinate", color=INK2)
        _style(ax)
    axes[0].set_ylabel("density (standardised)", color=INK2)
    fig.tight_layout()
    paths.append(os.path.join(FIGS, "stage1_codebooks.png"))
    fig.savefig(paths[-1], dpi=130)

    # Figure 3 — D_mse vs bit-width against Theorem 1 (upper) and Theorem 3 (lower)
    bs = np.arange(1, 7)
    ours = [cb.solve_codebook(128, int(b)).unit_mse for b in bs]
    up = [cb.theorem1_mse_upper_bound(int(b)) for b in bs]
    lo = [cb.theorem3_mse_lower_bound(int(b)) for b in bs]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(bs, up, color=C2, linewidth=2, linestyle=(0, (4, 3)), marker="s", markersize=7, label="Theorem 1 upper bound")
    ax.plot(bs, ours, color=C1, linewidth=2, marker="o", markersize=8, label="this codebook, d = 128")
    ax.plot(bs, lo, color=C3, linewidth=2, linestyle=(0, (1, 2)), marker="^", markersize=8, label="Theorem 3 lower bound")
    ax.scatter(list(cb.PAPER_MSE_VALUES), list(cb.PAPER_MSE_VALUES.values()), color=INK, marker="x", s=60,
               zorder=5, label="values printed in the paper")
    for series, name in ((up, "Thm 1 upper"), (ours, "ours"), (lo, "Thm 3 lower")):
        ax.annotate(name, (bs[0], series[0]), xytext=(-10, 0), textcoords="offset points", va="center",
                    ha="right", color=INK2, fontsize=9)
    ax.set_yscale("log")
    ax.set_xlabel("bits per coordinate b", color=INK2)
    ax.set_ylabel("D_mse for a unit vector", color=INK2)
    ax.set_title("MSE distortion vs bit-width", color=INK, fontsize=11, loc="left")
    ax.set_xlim(-0.2, 6.4)
    ax.set_xticks(bs)
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    fig.tight_layout()
    paths.append(os.path.join(FIGS, "stage1_distortion_bounds.png"))
    fig.savefig(paths[-1], dpi=130)
    plt.close("all")
    return paths


def print_report(report: dict) -> None:
    print(f"Stage 1 verification on {report['device_used']}  ({report['seconds']} s)")
    env = report["environment"]
    print(f"torch {env['torch']} · GPU: {env.get('gpu', 'none')}\n")
    w = max(len(c["check"]) for c in report["checks"])
    for c in report["checks"]:
        flag = "PASS" if c["pass"] else "FAIL"
        print(f"[{flag}] {c['check']:<{w}}  ours={c['ours']}  paper={c['paper']}" + (f"  ({c['note']})" if c["note"] else ""))
    print("\nALL CHECKS PASS" if report["all_pass"] else "\nSOME CHECKS FAILED — do not proceed to Stage 2")


def main():
    os.makedirs(RESULTS, exist_ok=True)
    report = build_report()
    report["figures"] = make_figures()
    with open(os.path.join(RESULTS, "stage1_report.json"), "w") as f:
        json.dump(report, f, indent=2, default=str)
    print_report(report)
    return report


if __name__ == "__main__":
    main()
