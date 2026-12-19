"""Stage 3 verification report: QJL (Definition 1) against Lemma 4.

Run from the project root:  python -m experiments.stage3_report
Writes results/stage3_report.json and results/figures/stage3_*.png
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
import torch
from scipy import stats

import turboquant as tq
from turboquant.qjl import QJL, QJLConfig

from .plotting import FILL, INK, INK2, MARKERS, SERIES, plt, style

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
FIGS = os.path.join(RESULTS, "figures")


def unit_pair(d, cos, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(d, generator=g, dtype=torch.float64); x /= x.norm()
    z = torch.randn(d, generator=g, dtype=torch.float64); z -= (z @ x) * x; z /= z.norm()
    return x.float(), (cos * x + math.sqrt(1 - cos * cos) * z).float()


def estimates(x, y, K, base_seed):
    d = x.numel()
    out = torch.empty(K, dtype=torch.float64)
    for s in range(K):
        q = QJL(QJLConfig(d=d, seed=base_seed + s))
        out[s] = (y @ q.dequant_signs(q.quant_signs(x))).item()
    return out


def time_ms(fn, device, reps=5):
    fn()
    ts = []
    for _ in range(reps):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter(); fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1e3)
    return float(np.median(ts))


def build_report(device=None) -> dict:
    device = torch.device(device or tq.default_device())
    t0 = time.time()
    checks, data = [], {"cases": {}}

    def check(name, ours, ref, ok, note=""):
        checks.append({"check": name, "ours": ours, "expected": ref, "pass": bool(ok), "note": note})

    # 1–2. Lemma 4: unbiasedness and variance, over independent S
    for d, K in ((16, 4000), (128, 4000), (1536, 400)):
        for cos in (0.0, 0.5, 0.9):
            x, y = unit_pair(d, cos, seed=d + int(10 * cos))
            v = estimates(x, y, K, base_seed=7_000_000 + 100_000 * int(10 * cos) + d)
            m, se = v.mean().item(), v.std().item() / math.sqrt(K)
            var = v.var().item()
            pred = (math.pi / 2 - cos ** 2) / d
            m4 = ((v - v.mean()) ** 4).mean().item()
            se_var = math.sqrt(max(m4 - var ** 2, 1e-30) / K)
            data["cases"][f"d{d}_cos{cos}"] = {"mean": m, "var": var, "pred_var": pred, "bound": math.pi / (2 * d)}
            check(f"unbiased: E<y,x̃>, d={d}, <y,x>={cos} ({K} S draws)", round(m, 4), cos, abs(m - cos) < 4 * se + 1e-12,
                  f"±{se:.1e}")
            check(f"variance: d={d}, <y,x>={cos}", f"{var:.3e}", f"{pred:.3e} (D2); bound {math.pi / (2 * d):.3e}",
                  abs(var - pred) < 5 * se_var and pred <= math.pi / (2 * d) + 1e-15, f"±{se_var:.1e}")

    # 3. why √(π/2): estimator mean with vs without the factor
    x, y = unit_pair(128, 0.6, seed=11)
    v = estimates(x, y, 3000, base_seed=9_000_000)
    ratio = v.mean().item() / 0.6
    check("mean ratio with √(π/2) factor (d=128)", round(ratio, 4), 1.0, abs(ratio - 1) < 0.02)
    check("mean ratio if the factor were dropped", round(ratio * math.sqrt(2 / math.pi), 4),
          round(math.sqrt(2 / math.pi), 4), abs(ratio * math.sqrt(2 / math.pi) - math.sqrt(2 / math.pi)) < 0.02,
          "the bug in the original notebook 3")

    # 4. why Gaussian S: Rademacher on a sparse input
    d, K = 32, 4000
    e1 = torch.zeros(d); e1[0] = 1
    yv = torch.zeros(d); yv[0] = 0.8; yv[1] = 0.6
    g = torch.Generator().manual_seed(0)
    rad = []
    for _ in range(K):
        R = (torch.randint(0, 2, (d, d), generator=g) * 2 - 1).float()
        rad.append((yv @ (math.sqrt(math.pi / 2) / d * (torch.sign(R @ e1) @ R))).item())
    gau = estimates(e1, yv, K, base_seed=9_500_000)
    check("Gaussian S, x=e1: mean ratio", round(gau.mean().item() / 0.8, 4), 1.0,
          abs(gau.mean().item() / 0.8 - 1) < 4 * gau.std().item() / math.sqrt(K) / 0.8)
    check("Rademacher S, x=e1: mean ratio (not the paper's S)", round(float(np.mean(rad)) / 0.8, 4),
          round(math.sqrt(math.pi / 2), 4), abs(float(np.mean(rad)) / 0.8 - math.sqrt(math.pi / 2)) < 0.01,
          "biased by √(π/2): the paper's Gaussian S is required")

    # 5. 1/√d concentration
    sds = {}
    for dd in (64, 256):
        xx, yy = unit_pair(dd, 0.0, seed=dd)
        sds[dd] = estimates(xx, yy, 2000, base_seed=9_800_000 + dd).std().item()
    check("error SD ratio d=64 / d=256", round(sds[64] / sds[256], 3), 2.0, abs(sds[64] / sds[256] - 2) < 0.15)

    # 6. throughput (informational)
    data["timing_ms"] = {}
    n = 100_000 if device.type == "cuda" else 10_000
    for dd in (128, 1536, 3072):
        q = QJL(QJLConfig(d=dd, seed=1), device=device)
        keys = torch.randn(n, dd, device=device)
        queries = torch.randn(64, dd, device=device)
        code = q.quant(keys)
        data["timing_ms"][f"d{dd}_n{n}"] = {
            "quant": round(time_ms(lambda: q.quant(keys), device), 2),
            "scores_64_queries": round(time_ms(lambda: q.inner_products(queries, code), device), 2),
        }
        del q, keys, code
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if device.type == "cuda":
        data["peak_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)

    return {"stage": 3, "environment": tq.environment_report(), "device_used": str(device),
            "seconds": round(time.time() - t0, 1), "all_pass": all(c["pass"] for c in checks),
            "checks": checks, "data": data}


def make_figures() -> list[str]:
    os.makedirs(FIGS, exist_ok=True)
    paths = []
    d, cos = 128, 0.6

    # Figure 1 — error distribution with and without the √(π/2) factor
    x, y = unit_pair(d, cos, seed=21)
    v = estimates(x, y, 5000, base_seed=11_000_000).numpy()
    err = v - cos
    err_nofac = v * math.sqrt(2 / math.pi) - cos
    sd = math.sqrt((math.pi / 2 - cos ** 2) / d)
    grid = np.linspace(-0.55, 0.4, 400)
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    bins = np.linspace(-0.55, 0.4, 70)
    ax.hist(err, bins=bins, density=True, color=SERIES[0], alpha=0.55, label="Definition 1 (with √(π/2))")
    ax.hist(err_nofac, bins=bins, density=True, color=SERIES[1], alpha=0.55, label="factor dropped (biased)")
    ax.plot(grid, stats.norm.pdf(grid, 0, sd), color=INK, lw=1.5, label="N(0, ((π/2) − ⟨y,x⟩²)/d)")
    ax.axvline(0, color=INK2, lw=1)
    ax.text(0.99, 0.97, f"mean error\nwith √(π/2): {err.mean():+.4f}\ndropped: {err_nofac.mean():+.4f}",
            transform=ax.transAxes, ha="right", va="top", color=INK2, fontsize=9)
    style(ax, f"QJL estimation error over 5,000 random S (d = {d}, ⟨y,x⟩ = {cos})", "⟨y, x̃⟩ − ⟨y, x⟩", "density")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    paths.append(os.path.join(FIGS, "stage3_qjl_error.png"))
    fig.savefig(paths[-1], dpi=130)

    # Figure 2 — variance vs <y,x>: exact formula (D2) and Lemma 4 bound
    cs = np.linspace(0, 1, 6)
    var, var_se = [], []
    K = 4000
    for c in cs:
        xx, yy = unit_pair(d, float(c), seed=31 + int(round(10 * c)))
        v = estimates(xx, yy, K, base_seed=12_000_000 + int(round(100 * c)) * 10_000)
        vv = v.var().item()
        m4 = ((v - v.mean()) ** 4).mean().item()
        var.append(vv * d)
        var_se.append(math.sqrt(max(m4 - vv ** 2, 0) / K) * d)
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    cc = np.linspace(0, 1, 200)
    ax.axhline(math.pi / 2, color=SERIES[1], lw=2, ls=(0, (4, 3)), label="Lemma 4 bound  π/2")
    ax.plot(cc, math.pi / 2 - cc ** 2, color=INK2, lw=1.5, label="exact  (π/2) − ⟨y,x⟩²  (D2)")
    ax.errorbar(cs, var, yerr=2 * np.array(var_se), fmt=MARKERS[0], ms=8, color=SERIES[0], capsize=4, lw=1.5,
                label="measured ± 2 SE, 4,000 S per point")
    style(ax, f"QJL variance × d vs ⟨y, x⟩ (d = {d}, unit x and y)", "⟨y, x⟩", "d · Var⟨y, x̃⟩")
    ax.set_ylim(0, 1.8)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout()
    paths.append(os.path.join(FIGS, "stage3_qjl_variance.png"))
    fig.savefig(paths[-1], dpi=130)
    plt.close("all")
    return paths


def print_report(report: dict) -> None:
    env = report["environment"]
    print(f"Stage 3 verification on {report['device_used']}  ({report['seconds']} s)")
    print(f"torch {env['torch']} · GPU: {env.get('gpu', 'none')}\n")
    w = max(len(c["check"]) for c in report["checks"])
    for c in report["checks"]:
        flag = "PASS" if c["pass"] else "FAIL"
        note = f"  ({c['note']})" if c["note"] else ""
        print(f"[{flag}] {c['check']:<{w}}  ours={c['ours']}  expected={c['expected']}{note}")
    print("\nTiming (ms, median of 5):", json.dumps(report["data"]["timing_ms"]))
    if "peak_memory_gb" in report["data"]:
        print("Peak GPU memory (GB):", report["data"]["peak_memory_gb"])
    print("\nALL CHECKS PASS" if report["all_pass"] else "\nSOME CHECKS FAILED — do not proceed to Stage 4")


def main():
    os.makedirs(RESULTS, exist_ok=True)
    report = build_report()
    report["figures"] = make_figures()
    with open(os.path.join(RESULTS, "stage3_report.json"), "w") as f:
        json.dump(report, f, indent=2, default=str)
    print_report(report)
    return report


if __name__ == "__main__":
    main()
