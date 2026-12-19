"""Stage 4 verification report: Algorithm 2 (TurboQuant_prod) against Theorem 2.

Run from the project root:  python -m experiments.stage4_report
Writes results/stage4_report.json and results/figures/stage4_*.png
Figures are synthetic analogues of the paper's Fig. 2 and Fig. 3 (the DBpedia versions are Stage 6).
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
import torch

import turboquant as tq
from turboquant import codebook as cb
from turboquant import distributions as dist
from turboquant.quant_mse import TurboQuantMSE, TurboQuantMSEConfig
from turboquant.quant_prod import TurboQuantProd, TurboQuantProdConfig

from .plotting import INK2, MARKERS, SERIES, plt, style

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
FIGS = os.path.join(RESULTS, "figures")
BITS = (1, 2, 3, 4)


def prod(d, b, seed, device="cpu"):
    return TurboQuantProd(TurboQuantProdConfig(d=d, b=b, seed=seed), device=device)


def mse(d, b, seed, device="cpu"):
    return TurboQuantMSE(TurboQuantMSEConfig(d=d, b=b, seed=seed), device=device)


def unit_pair(d, cos, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(d, generator=g, dtype=torch.float64); x /= x.norm()
    z = torch.randn(d, generator=g, dtype=torch.float64); z -= (z @ x) * x; z /= z.norm()
    return x.float(), (cos * x + math.sqrt(1 - cos * cos) * z).float()


def mean_se(v):
    v = torch.as_tensor(v, dtype=torch.float64).flatten()
    return v.mean().item(), v.std().item() / math.sqrt(v.numel())


def pairs_with_cos(n, d, c, device, seed):
    x = dist.sample_sphere(n, d, seed=seed, device=device)
    z = dist.sample_sphere(n, d, seed=seed + 1, device=device)
    z = z - (z * x).sum(1, keepdim=True) * x
    z = z / z.norm(dim=1, keepdim=True)
    return x, z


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
    checks, data = [], {}

    def check(name, ours, ref, ok, note=""):
        checks.append({"check": name, "ours": ours, "expected": ref, "pass": bool(ok), "note": note})

    # 1. Unbiasedness over independent quantizers (d = 64)
    d, K = 64, 2000
    for b in BITS:
        for cos in (0.0, 0.5, 0.9):
            x, y = unit_pair(d, cos, seed=500 + 10 * b + int(10 * cos))
            v = [(y @ (q := prod(d, b, 20_000_000 + 100_000 * b + 10_000 * int(10 * cos) + s)).dequant_unit(*q.quant_unit(x))).item()
                 for s in range(K)]
            m, se = mean_se(v)
            check(f"unbiased E<y,x̃>  b={b}, <y,x>={cos}  ({K} quantizers)", round(m, 4), cos, abs(m - cos) < 4 * se,
                  f"±{se:.1e}")

    # 2. Distortion vs D3, paper values (E5), Theorem 2 upper / Theorem 3 lower
    data["d_prod"] = {}
    for d, K, n in ((128, 30, 4000), (1536, 20, 2000)):
        x = dist.sample_sphere(n, d, seed=31, device=device)
        y = dist.sample_sphere(n, d, seed=32, device=device)
        for b in BITS:
            per_q = []
            for s in range(K):
                q = prod(d, b, 30_000_000 + 1000 * b + s, device)
                e = ((y * q.dequant(q.quant(x))).sum(1) - (y * x).sum(1)).double()
                per_q.append(d * (e ** 2).mean().item())
            m, se = mean_se(per_q)
            pred = (math.pi / 2 - 1 / d) * cb.solve_codebook(d, b - 1).unit_mse
            up, lo = cb.theorem2_prod_upper_bound(b, d) * d, cb.theorem3_prod_lower_bound(b, d) * d
            data["d_prod"][f"d{d}_b{b}"] = {"measured": m, "se": se, "d3": pred}
            note = f"±{se:.1e}; Thm2 ≤ {up:.3f}, Thm3 ≥ {lo:.4f}"
            if d == 1536:
                note += f"; paper {cb.PAPER_PROD_VALUES[b]} = (π/2)×rounded D_mse (E5)"
            check(f"d·D_prod d={d} b={b} ({K} quantizers)", round(m, 4), round(pred, 4),
                  abs(m - pred) < 4 * se and lo < m < up, note)

    # 3. Same total bits, large inner product: prod unbiased, mse shrunk
    d, K, b, cos = 64, 2000, 2, 0.8
    x, y = unit_pair(d, cos, seed=77)
    vp = [(y @ (q := prod(d, b, 40_000_000 + s)).dequant_unit(*q.quant_unit(x))).item() for s in range(K)]
    vm = [(y @ (q := mse(d, b, 41_000_000 + s)).dequant_unit(q.quant_unit(x))).item() for s in range(K)]
    mp, sp = mean_se(vp)
    mm, sm = mean_se(vm)
    check("b=2, <y,x>=0.8: TurboQuant_prod mean", round(mp, 4), 0.8, abs(mp - 0.8) < 4 * sp, f"±{sp:.1e}")
    exp_m = (1 - cb.solve_codebook(d, b).unit_mse) * cos
    check("b=2, <y,x>=0.8: TurboQuant_mse mean (biased, D1)", round(mm, 4), round(exp_m, 4), abs(mm - exp_m) < 4 * sm,
          f"±{sm:.1e}")

    # 4. Observation O2: which variant has the smaller inner-product error? (single quantizer, many pairs)
    data["o2_crossover"] = {}
    for d, n in ((128, 20000), (1536, 4000)):
        x, z = pairs_with_cos(n, d, 0.0, device, seed=91)
        for b in (2, 3, 4):
            qp, qm = prod(d, b, 92, device), mse(d, b, 93, device)
            xp, xm = qp.dequant(qp.quant(x)), qm.dequant(qm.quant(x))
            row = {}
            for c in (0.0, 0.3, 0.6, 0.9):
                yv = c * x + math.sqrt(1 - c * c) * z
                row[c] = {"prod": d * (((yv * xp).sum(1) - c) ** 2).mean().item(),
                          "mse": d * (((yv * xm).sum(1) - c) ** 2).mean().item()}
            data["o2_crossover"][f"d{d}_b{b}"] = row

    # 5. Throughput (informational)
    data["timing_ms"] = {}
    n = 100_000 if device.type == "cuda" else 10_000
    for dd in (128, 1536, 3072):
        q = prod(dd, 4, 1, device)
        keys = torch.randn(n, dd, device=device)
        queries = torch.randn(64, dd, device=device)
        code = q.quant(keys)
        data["timing_ms"][f"d{dd}_n{n}"] = {
            "quant": round(time_ms(lambda: q.quant(keys), device), 2),
            "dequant": round(time_ms(lambda: q.dequant(code), device), 2),
            "scores_64_queries": round(time_ms(lambda: q.inner_products(queries, code), device), 2),
        }
        del q, keys, code
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if device.type == "cuda":
        data["peak_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)

    return {"stage": 4, "environment": tq.environment_report(), "device_used": str(device),
            "seconds": round(time.time() - t0, 1), "all_pass": all(c["pass"] for c in checks),
            "checks": checks, "data": data}


def make_figures(device=None) -> list[str]:
    device = torch.device(device or tq.default_device())
    os.makedirs(FIGS, exist_ok=True)
    paths = []

    # Figure 1 — analogue of paper Fig. 2 (b = 2, d = 1536): bias and error vs <y,x>
    d, b, n = 1536, 2, 4000
    x, z = pairs_with_cos(n, d, 0.0, device, seed=101)
    qp, qm = prod(d, b, 102, device), mse(d, b, 103, device)
    xp, xm = qp.dequant(qp.quant(x)), qm.dequant(qm.quant(x))
    cs = np.linspace(0, 0.9, 10)
    stats = {k: {"bias": [], "mse": []} for k in ("prod", "mse")}
    for c in cs:
        yv = c * x + math.sqrt(1 - c * c) * z
        for name, xt in (("prod", xp), ("mse", xm)):
            e = (yv * xt).sum(1) - c
            stats[name]["bias"].append(e.mean().item())
            stats[name]["mse"].append(d * (e ** 2).mean().item())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.0))
    for i, (name, label) in enumerate((("prod", "TurboQuant_prod"), ("mse", "TurboQuant_mse"))):
        axes[0].plot(cs, stats[name]["bias"], color=SERIES[i], marker=MARKERS[i], ms=7, lw=1.5, label=label)
        axes[1].plot(cs, stats[name]["mse"], color=SERIES[i], marker=MARKERS[i], ms=7, lw=1.5, label=label)
    D2 = cb.solve_codebook(d, b).unit_mse
    axes[0].plot(cs, -D2 * cs, color=INK2, lw=1, ls=(0, (4, 3)), label="−D_mse(2)·⟨y,x⟩ (D1)")
    axes[0].axhline(0, color="#bdbdbd", lw=1)
    style(axes[0], f"Mean error (bias), b = {b}, d = {d}", "⟨y, x⟩", "mean of ⟨y,x̃⟩ − ⟨y,x⟩")
    style(axes[1], f"Mean squared error × d, b = {b}, d = {d}", "⟨y, x⟩", "d · E(⟨y,x̃⟩ − ⟨y,x⟩)²")
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    paths.append(os.path.join(FIGS, "stage4_fig2_analogue.png"))
    fig.savefig(paths[-1], dpi=130)

    # Figure 2 — analogue of paper Fig. 3: errors vs bit-width with bounds (d = 128, random y)
    d, n = 128, 20000
    x = dist.sample_sphere(n, d, seed=111, device=device)
    y = dist.sample_sphere(n, d, seed=112, device=device)
    bs = np.array(BITS)
    ip = {"prod": [], "mse": []}
    mse_err = {"prod": [], "mse": []}
    for b in BITS:
        for name, q in (("prod", prod(d, b, 113, device)), ("mse", mse(d, b, 114, device))):
            xt = q.dequant(q.quant(x))
            ip[name].append(d * (((y * xt).sum(1) - (y * x).sum(1)) ** 2).mean().item())
            mse_err[name].append(((x - xt) ** 2).sum(1).mean().item())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    ax.plot(bs, [cb.theorem2_prod_upper_bound(b, d) * d for b in BITS], color=SERIES[2], lw=2, ls=(0, (4, 3)),
            label="Theorem 2 upper bound (prod)")
    ax.plot(bs, [cb.theorem3_prod_lower_bound(b, d) * d for b in BITS], color=SERIES[3], lw=2, ls=(0, (1, 2)),
            label="Theorem 3 lower bound")
    for i, name in enumerate(("prod", "mse")):
        ax.plot(bs, ip[name], color=SERIES[i], marker=MARKERS[i], ms=8, lw=1.5, label=f"TurboQuant_{name}")
    ax.set_yscale("log"); ax.set_xticks(bs)
    style(ax, "(a) inner-product error, random y (⟨y,x⟩ ≈ 0, no bias visible)", "bits per coordinate b", "d · D_prod")
    ax.legend(frameon=False, fontsize=9)
    ax = axes[1]
    ax.plot(bs, [cb.theorem1_mse_upper_bound(b) for b in BITS], color=SERIES[2], lw=2, ls=(0, (4, 3)),
            label="Theorem 1 upper bound (mse only)")
    ax.plot(bs, [cb.theorem3_mse_lower_bound(b) for b in BITS], color=SERIES[3], lw=2, ls=(0, (1, 2)),
            label="Theorem 3 lower bound")
    for i, name in enumerate(("prod", "mse")):
        ax.plot(bs, mse_err[name], color=SERIES[i], marker=MARKERS[i], ms=8, lw=1.5, label=f"TurboQuant_{name}")
    ax.set_yscale("log"); ax.set_xticks(bs)
    style(ax, "(b) reconstruction MSE (prod spends 1 bit on unbiasedness)", "bits per coordinate b", "D_mse")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    paths.append(os.path.join(FIGS, "stage4_fig3_analogue.png"))
    fig.savefig(paths[-1], dpi=130)
    plt.close("all")
    return paths


def print_report(report: dict) -> None:
    env = report["environment"]
    summary = os.path.join(RESULTS, "last_test_summary.txt")
    print(f"Stage 4 verification on {report['device_used']}  ({report['seconds']} s)")
    print(f"torch {env['torch']} · GPU: {env.get('gpu', 'none')}")
    if os.path.exists(summary):
        print("Tests:", open(summary).read().strip())
    print()
    w = max(len(c["check"]) for c in report["checks"])
    for c in report["checks"]:
        flag = "PASS" if c["pass"] else "FAIL"
        note = f"  ({c['note']})" if c["note"] else ""
        print(f"[{flag}] {c['check']:<{w}}  ours={c['ours']}  expected={c['expected']}{note}")
    print("\nObservation O2 — d·E(error²) by <y,x> (lower is better), single quantizer:")
    for key, row in report["data"]["o2_crossover"].items():
        cells = "  ".join(f"{c}: mse {v['mse']:.3f} | prod {v['prod']:.3f}" for c, v in row.items())
        print(f"  {key}:  {cells}")
    print("\nTiming (ms, median of 5):", json.dumps(report["data"]["timing_ms"]))
    if "peak_memory_gb" in report["data"]:
        print("Peak GPU memory (GB):", report["data"]["peak_memory_gb"])
    print("\nALL CHECKS PASS" if report["all_pass"] else "\nSOME CHECKS FAILED — do not proceed to Stage 5")


def main():
    os.makedirs(RESULTS, exist_ok=True)
    report = build_report()
    report["figures"] = make_figures()
    with open(os.path.join(RESULTS, "stage4_report.json"), "w") as f:
        json.dump(report, f, indent=2, default=str)
    print_report(report)
    return report


if __name__ == "__main__":
    main()
