"""Stage 2 verification report: Algorithm 1 (TurboQuant_mse) against Theorem 1.

Run from the project root:  python -m experiments.stage2_report
Writes results/stage2_report.json and results/figures/stage2_*.png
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

from .plotting import INK2, MARKERS, SERIES, plt, style

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
FIGS = os.path.join(RESULTS, "figures")
BITS = (1, 2, 3, 4)


def make(d, b, seed, device, **kw):
    return TurboQuantMSE(TurboQuantMSEConfig(d=d, b=b, seed=seed, **kw), device=device)


def mean_se(v):
    v = torch.as_tensor(v).double().flatten()
    return v.mean().item(), v.std().item() / math.sqrt(v.numel())


def fixed_input_errors(x, b, K, base_seed):
    d = x.numel()
    out = torch.empty(K)
    for s in range(K):
        q = make(d, b, base_seed + s, "cpu")
        out[s] = ((x - q.dequant_unit(q.quant_unit(x))) ** 2).sum()
    return out


def time_ms(fn, device, reps=5):
    fn()  # warm-up
    times = []
    for _ in range(reps):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t) * 1e3)
    return float(np.median(times))


def build_report(device=None) -> dict:
    device = torch.device(device or tq.default_device())
    t0 = time.time()
    checks, data = [], {}

    def check(name, ours, ref, ok, note=""):
        checks.append({"check": name, "ours": ours, "paper_or_prediction": ref, "pass": bool(ok), "note": note})

    # 1. Theorem 1 on random inputs, one quantizer, d = 128 and the paper's d = 1536
    data["random_inputs"] = {}
    tol = {1: 0.01, 2: 0.001, 3: 0.01, 4: 0.001}
    for d, n in ((128, 20000), (1536, 4000)):
        for b in BITS:
            q = make(d, b, 7, device)
            x = dist.sample_sphere(n, d, seed=8, device=device)
            m, se = mean_se(((x - q.dequant_unit(q.quant_unit(x))) ** 2).sum(dim=1))
            pred = cb.solve_codebook(d, b).unit_mse
            data["random_inputs"][f"d{d}_b{b}"] = m
            ok = abs(m - pred) < 4 * se + 1e-6 and cb.theorem3_mse_lower_bound(b) < m < cb.theorem1_mse_upper_bound(b)
            note = f"d·C={pred:.5f}, ±{se:.1e}"
            ref = round(pred, 5)
            if d == 1536:
                ok = ok and abs(m - cb.PAPER_MSE_VALUES[b]) <= tol[b]
                note += f"; paper {cb.PAPER_MSE_VALUES[b]}"
            check(f"D_mse random inputs d={d} b={b}", round(m, 5), ref, ok, note)

    # 2. Theorem 1 for fixed worst-case inputs over independent quantizers (d = 64)
    d = 64
    e1 = torch.zeros(d); e1[0] = 1
    out = torch.ones(d); out[:2] = 50.0; out /= out.norm()
    data["worst_case"] = {}
    for name, x in (("basis e1", e1), ("2 outlier channels", out)):
        for b in BITS:
            errs = fixed_input_errors(x, b, 3000, 10_000 * b)
            m, se = mean_se(errs)
            pred = cb.solve_codebook(d, b).unit_mse
            data["worst_case"][f"{name}_b{b}"] = m
            check(f"D_mse fixed input '{name}' b={b} (3000 quantizers)", round(m, 5), round(pred, 5),
                  abs(m - pred) < 4 * se and m < cb.theorem1_mse_upper_bound(b), f"±{se:.1e}")

    # 3. Inner-product bias: E<y,x̃> = (1 − D_mse)<y,x>  (SPEC D1); paper: 2/π at b = 1, large d
    g = torch.Generator().manual_seed(5)
    x = torch.randn(d, generator=g); x /= x.norm()
    z = torch.randn(d, generator=g); z -= (z @ x) * x; z /= z.norm()
    y = 0.8 * x + 0.6 * z
    for b in BITS:
        vals = torch.empty(2000)
        for s in range(2000):
            q = make(d, b, 50_000 + 3000 * b + s, "cpu")
            vals[s] = y @ q.dequant_unit(q.quant_unit(x))
        m, se = mean_se(vals / 0.8)
        pred = 1 - cb.solve_codebook(d, b).unit_mse
        check(f"inner-product factor E<y,x̃>/<y,x> b={b} (d=64)", round(m, 4), round(pred, 4), abs(m - pred) < 4 * se,
              f"±{se:.1e}")
    f1 = 1 - cb.solve_codebook(4096, 1).unit_mse
    check("b=1 factor at d=4096 vs paper 2/π", round(f1, 5), round(2 / math.pi, 5), abs(f1 - 2 / math.pi) < 1e-3)

    # 4. float32 data path vs float64 reference (A10)
    xs = dist.sample_sphere(20000, 128, seed=31, dtype=torch.float64)
    q64, q32 = make(128, 4, 5, "cpu", compute_dtype=torch.float64), make(128, 4, 5, device)
    frac = (q64.quant_unit(xs) != q32.quant_unit(xs.float()).cpu()).float().mean().item()
    check("fp32 vs fp64: fraction of indices that differ (b=4)", f"{frac:.1e}", "< 1e-4", frac < 1e-4)

    # 5. Observation O1: single-input, single-Π fluctuation (informational)
    data["single_instance_relative_sd_d128"] = {}
    for b in BITS:
        e = fixed_input_errors(torch.nn.functional.one_hot(torch.tensor(0), 128).float(), b, 500, 70_000 * b)
        data["single_instance_relative_sd_d128"][b] = round((e.std() / e.mean()).item(), 3)

    # 6. Throughput on this device (informational; ASSUMPTIONS L3)
    data["timing_ms"] = {}
    n = 100_000 if device.type == "cuda" else 10_000
    for dd in (128, 1536, 3072):
        qq = make(dd, 4, 1, device)
        xx = torch.randn(n, dd, device=device)
        code = qq.quant(xx)
        data["timing_ms"][f"d{dd}_n{n}"] = {
            "quant": round(time_ms(lambda: qq.quant(xx), device), 2),
            "dequant": round(time_ms(lambda: qq.dequant(code), device), 2),
        }
        del qq, xx, code
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if device.type == "cuda":
        data["peak_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)

    return {
        "stage": 2,
        "environment": tq.environment_report(),
        "device_used": str(device),
        "seconds": round(time.time() - t0, 1),
        "all_pass": all(c["pass"] for c in checks),
        "checks": checks,
        "data": data,
    }


def make_figures(device=None) -> list[str]:
    device = torch.device(device or tq.default_device())
    os.makedirs(FIGS, exist_ok=True)
    paths = []

    # Figure 1 — Theorem 1 on the data path (d = 128)
    d, bs = 128, np.arange(1, 6)
    analytic = [cb.solve_codebook(d, int(b)).unit_mse for b in bs]
    emp_rand, emp_e1 = [], []
    e1 = torch.zeros(d); e1[0] = 1
    for b in bs:
        q = make(d, int(b), 3, device)
        x = dist.sample_sphere(20000, d, seed=4, device=device)
        emp_rand.append(((x - q.dequant_unit(q.quant_unit(x))) ** 2).sum(1).mean().item())
        emp_e1.append(fixed_input_errors(e1, int(b), 400, 90_000 * int(b)).mean().item())
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(bs, [cb.theorem1_mse_upper_bound(int(b)) for b in bs], color=SERIES[1], lw=2, ls=(0, (4, 3)),
            label="Theorem 1 upper bound")
    ax.plot(bs, analytic, color=INK2, lw=1.2, label="d·C(f_X, b) (Stage 1)")
    ax.plot(bs, [cb.theorem3_mse_lower_bound(int(b)) for b in bs], color=SERIES[2], lw=2, ls=(0, (1, 2)),
            label="Theorem 3 lower bound")
    ax.scatter(bs, emp_rand, color=SERIES[0], marker="o", s=60, zorder=5, label="measured: 20k random unit vectors")
    ax.scatter(bs + 0.12, emp_e1, color=SERIES[3], marker="D", s=50, zorder=5,
               label="measured: fixed e₁, 400 quantizers")
    ax.set_yscale("log")
    ax.set_xticks(bs)
    style(ax, "Algorithm 1 on the GPU: measured MSE vs Theorem 1 (d = 128)", "bits per coordinate b",
          "D_mse for a unit vector")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    paths.append(os.path.join(FIGS, "stage2_theorem1.png"))
    fig.savefig(paths[-1], dpi=130)

    # Figure 2 — inner-product bias of the MSE quantizer (cf. paper Fig. 2b)
    a_vals = np.linspace(0, 0.9, 10)
    n = 20000
    x = dist.sample_sphere(n, d, seed=10, device=device)
    z = dist.sample_sphere(n, d, seed=11, device=device)
    z = z - (z * x).sum(1, keepdim=True) * x
    z = z / z.norm(dim=1, keepdim=True)
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.plot([0, 0.9], [0, 0.9], color="#bdbdbd", lw=1.2, label="unbiased (identity)")
    for i, b in enumerate(BITS):
        q = make(d, b, 20 + b, device)
        xt = q.dequant_unit(q.quant_unit(x))
        means = [((a * x + math.sqrt(1 - a * a) * z) * xt).sum(1).mean().item() for a in a_vals]
        slope = 1 - cb.solve_codebook(d, b).unit_mse
        ax.plot(a_vals, slope * a_vals, color=SERIES[i], lw=1.2, ls=(0, (4, 3)))
        ax.plot(a_vals, means, color=SERIES[i], lw=0, marker=MARKERS[i], ms=7,
                label=f"b = {b}: measured, dashed = (1 − D_mse)·⟨y,x⟩, slope {slope:.3f}")
        if b in (1, 4):
            ax.annotate(f"b = {b}", (a_vals[-1], means[-1]), xytext=(8, 0), textcoords="offset points",
                        va="center", color=INK2, fontsize=9)
    style(ax, "TurboQuant_mse shrinks inner products (d = 128)", "true ⟨y, x⟩", "mean estimated ⟨y, x̃⟩")
    ax.set_xlim(-0.02, 1.0)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    paths.append(os.path.join(FIGS, "stage2_inner_product_bias.png"))
    fig.savefig(paths[-1], dpi=130)
    plt.close("all")
    return paths


def print_report(report: dict) -> None:
    env = report["environment"]
    print(f"Stage 2 verification on {report['device_used']}  ({report['seconds']} s)")
    print(f"torch {env['torch']} · GPU: {env.get('gpu', 'none')} · TF32 matmul: {env['matmul_allow_tf32']}\n")
    w = max(len(c["check"]) for c in report["checks"])
    for c in report["checks"]:
        flag = "PASS" if c["pass"] else "FAIL"
        note = f"  ({c['note']})" if c["note"] else ""
        print(f"[{flag}] {c['check']:<{w}}  ours={c['ours']}  expected={c['paper_or_prediction']}{note}")
    print("\nSingle-input relative SD of the error over Π (d=128, observation O1):",
          report["data"]["single_instance_relative_sd_d128"])
    print("Timing (ms, median of 5):", json.dumps(report["data"]["timing_ms"]))
    if "peak_memory_gb" in report["data"]:
        print("Peak GPU memory (GB):", report["data"]["peak_memory_gb"])
    print("\nALL CHECKS PASS" if report["all_pass"] else "\nSOME CHECKS FAILED — do not proceed to Stage 3")


def main():
    os.makedirs(RESULTS, exist_ok=True)
    report = build_report()
    report["figures"] = make_figures()
    with open(os.path.join(RESULTS, "stage2_report.json"), "w") as f:
        json.dump(report, f, indent=2, default=str)
    print_report(report)
    return report


if __name__ == "__main__":
    main()
