"""Stage 5 verification report: exact storage, stored-float precision, entropy remark, Theorem 3
gap, and end-to-end T4 throughput with packed codes.

Run from the project root:  python -m experiments.stage5_report
Writes results/stage5_report.json and results/figures/stage5_*.png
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
from turboquant.entropy import huffman_average_length, index_entropy, index_probabilities
from turboquant.packing import pack_bits, packed_nbytes, unpack_bits
from turboquant.quant_mse import TurboQuantMSE, TurboQuantMSEConfig
from turboquant.quant_prod import TurboQuantProd, TurboQuantProdConfig
from turboquant.storage import (compression_ratio, pack_mse_code, pack_prod_code, storage_bits_per_vector,
                                unpack_mse_code, unpack_prod_code)

from .plotting import INK, INK2, MARKERS, SERIES, plt, style

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
FIGS = os.path.join(RESULTS, "figures")


def quantizer(variant, d, b, seed, device, norm_dtype=torch.float32):
    if variant == "mse":
        return TurboQuantMSE(TurboQuantMSEConfig(d=d, b=b, seed=seed, norm_dtype=norm_dtype), device=device)
    return TurboQuantProd(TurboQuantProdConfig(d=d, b=b, seed=seed, norm_dtype=norm_dtype), device=device)


def pack(variant, code, b):
    return pack_mse_code(code, b) if variant == "mse" else pack_prod_code(code, b)


def unpack(variant, p):
    return unpack_mse_code(p) if variant == "mse" else unpack_prod_code(p)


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

    # 1. packing round trip at scale on the device
    n_rows = 100_000 if device.type == "cuda" else 10_000
    ok_all = True
    for b in range(0, 9):
        v = torch.randint(0, max(2 ** b, 1), (n_rows, 128), dtype=torch.uint8, device=device)
        p = pack_bits(v, b)
        ok_all &= p.shape[-1] == packed_nbytes(128, b) and torch.equal(unpack_bits(p, b, 128), v)
    check(f"pack/unpack exact for b = 0…8 ({n_rows} × 128 on {device.type})", ok_all, True, ok_all)

    # 2. measured bytes == formula, both variants, fp16 and fp32 stored floats
    mism = []
    for d in (128, 1536, 3072):
        x = torch.randn(1000, d, device=device)
        for nd in (torch.float16, torch.float32):
            for variant in ("mse", "prod"):
                for b in (1, 2, 3, 4):
                    q = quantizer(variant, d, b, 1, device, nd)
                    measured = pack(variant, q.quant(x), b).nbytes() * 8
                    if measured != 1000 * storage_bits_per_vector(d, b, variant, nd):
                        mism.append((d, str(nd), variant, b))
    check("measured bytes = formula (d ∈ {128,1536,3072}, b 1–4, both variants, fp16/fp32)", len(mism), 0,
          not mism, "count of mismatches")
    check("index bits per vector = b·d (paper's B = b·d), d = 128, b = 4",
          storage_bits_per_vector(128, 4, "mse", torch.float16) - 16, 4 * 128,
          storage_bits_per_vector(128, 4, "mse", torch.float16) - 16 == 512)

    # 3. stored-float precision (A4)
    data["norm_dtype_effect"] = {}
    d, n = 128, 20000
    g = torch.Generator().manual_seed(5)
    xs = (dist.sample_sphere(n, d, seed=6) * torch.exp(torch.randn(n, 1, generator=g) * 2)).to(device)
    for variant in ("mse", "prod"):
        for b in (2, 4):
            errs = {}
            for nd in (torch.float32, torch.float16, torch.bfloat16):
                q = quantizer(variant, d, b, 7, device, nd)
                xt = q.dequant(q.quant(xs))
                errs[str(nd).replace("torch.", "")] = (((xs - xt) ** 2).sum(1) / (xs ** 2).sum(1)).mean().item()
            data["norm_dtype_effect"][f"{variant}_b{b}"] = errs
            inc16 = errs["float16"] / errs["float32"] - 1
            check(f"fp16 stored floats: relative error increase, {variant} b={b}", f"{inc16:+.1e}", "|·| < 1e-3",
                  abs(inc16) < 1e-3, f"bf16: {errs['bfloat16'] / errs['float32'] - 1:+.1e}")

    # 4. the paper's entropy remark
    for dd in (128, 1536):
        H = index_entropy(dd, 4)
        L = huffman_average_length(index_probabilities(dd, 4))
        check(f"index entropy b=4, d={dd}", round(H, 3), 3.8, abs(H - 3.8) < 0.05)
        check(f"Huffman saving at b=4, d={dd} (not used, as in the paper)", f"{(1 - L / 4) * 100:.2f}%", "≈ 5%",
              0.04 < 1 - L / 4 < 0.06, f"avg code length {L:.3f} bits")

    # 5. Theorem 3 gap
    gaps = {b: cb.solve_codebook(1536, b).unit_mse / cb.theorem3_mse_lower_bound(b) for b in range(1, 7)}
    data["theorem3_gap"] = gaps
    check("D_mse / Thm 3 lower bound at b=1 (d=1536)", round(gaps[1], 4), "≈ 1.45 (paper)", abs(gaps[1] - 1.45) < 0.01)
    check("gap increases with b and stays < √3π/2", [round(g, 3) for g in gaps.values()],
          f"< {math.sqrt(3) * math.pi / 2:.4f}",
          all(gaps[b] < gaps[b + 1] for b in range(1, 6)) and gaps[6] < math.sqrt(3) * math.pi / 2)

    # 6. storage table and end-to-end throughput with packed codes (informational)
    data["storage_table_d128"] = {}
    for variant in ("mse", "prod"):
        for b in (2, 3, 4):
            for nd in (torch.float16, torch.float32):
                bits = storage_bits_per_vector(128, b, variant, nd)
                data["storage_table_d128"][f"{variant}_b{b}_{str(nd).replace('torch.', '')}"] = {
                    "bits_per_coord": bits / 128, "bytes_per_vector": bits / 8,
                    "ratio_vs_fp16": round(compression_ratio(128, b, variant, nd), 3)}
    data["timing_ms"] = {}
    n = 100_000 if device.type == "cuda" else 10_000
    for dd in (128, 1536, 3072):
        keys = torch.randn(n, dd, device=device)
        queries = torch.randn(64, dd, device=device)
        for variant in ("mse", "prod"):
            q = quantizer(variant, dd, 4, 1, device, torch.float16)
            p = pack(variant, q.quant(keys), 4)
            data["timing_ms"][f"{variant}_d{dd}_n{n}"] = {
                "quant+pack": round(time_ms(lambda: pack(variant, q.quant(keys), 4), device), 2),
                "unpack+dequant": round(time_ms(lambda: q.dequant(unpack(variant, p)), device), 2),
                "unpack+scores_64q": round(time_ms(lambda: q.inner_products(queries, unpack(variant, p)), device), 2),
                "stored_MB": round(p.nbytes() / 1e6, 2),
                "fp16_MB": round(n * dd * 2 / 1e6, 2),
            }
            del q, p
        del keys
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if device.type == "cuda":
        data["peak_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)

    return {"stage": 5, "environment": tq.environment_report(), "device_used": str(device),
            "seconds": round(time.time() - t0, 1), "all_pass": all(c["pass"] for c in checks),
            "checks": checks, "data": data}


def make_figures() -> list[str]:
    os.makedirs(FIGS, exist_ok=True)
    paths = []
    d = 128

    # Figure 1 — where the bits go (d = 128, fp16 stored floats)
    rows = []
    for variant in ("mse", "prod"):
        for b in (2, 3, 4):
            idx_bits = b if variant == "mse" else b - 1
            sign_bits = 0 if variant == "mse" else 1
            float_bits = (16 if variant == "mse" else 32) / d
            rows.append((f"TurboQuant_{variant}  b = {b}", idx_bits, sign_bits, float_bits))
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ylabels = [r[0] for r in rows][::-1]
    y = np.arange(len(rows))
    vals = np.array([r[1:] for r in rows][::-1])
    left = np.zeros(len(rows))
    names = ["index bits (codebook)", "QJL sign bit", "stored floats (‖x‖, γ) in fp16"]
    for j in range(3):
        ax.barh(y, vals[:, j], left=left, color=SERIES[j], edgecolor="white", linewidth=2, height=0.62, label=names[j])
        left += vals[:, j]
    for yi, tot in zip(y, left):
        ax.text(tot + 0.06, yi, f"{tot:.3f} bits  ·  {16 / tot:.2f}× smaller than FP16", va="center", color=INK2,
                fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels(ylabels, color=INK, fontsize=9)
    ax.set_xlim(0, 7.2)
    style(ax, "Stored bits per coordinate, measured after packing (d = 128)", "bits per coordinate")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.45, -0.16), ncol=3)
    fig.tight_layout()
    paths.append(os.path.join(FIGS, "stage5_bits_breakdown.png"))
    fig.savefig(paths[-1], dpi=130)

    # Figure 2 — entropy remark: fixed-length vs Huffman vs entropy
    bs = np.arange(1, 7)
    H = [index_entropy(d, int(b)) for b in bs]
    L = [huffman_average_length(index_probabilities(d, int(b))) for b in bs]
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    ax.plot(bs, (bs - np.array(L)) / bs * 100, color=SERIES[0], marker=MARKERS[0], ms=8, lw=1.8,
            label="Huffman code (optimal prefix code)")
    ax.plot(bs, (bs - np.array(H)) / bs * 100, color=SERIES[1], marker=MARKERS[1], ms=7, lw=1.5, ls=(0, (4, 3)),
            label="entropy limit")
    ax.axhline(5, color="#bdbdbd", lw=1)
    ax.text(1.05, 5.15, "paper: “about 5 %” at b = 4", color=INK2, fontsize=9, va="bottom")
    ax.set_xticks(bs)
    style(ax, "Possible saving from entropy-coding the indices (d = 128) — not used, as in the paper",
          "bits per coordinate b", "saving vs fixed b bits (%)")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    paths.append(os.path.join(FIGS, "stage5_entropy.png"))
    fig.savefig(paths[-1], dpi=130)
    plt.close("all")
    return paths


def print_report(report: dict) -> None:
    env = report["environment"]
    summary = os.path.join(RESULTS, "last_test_summary.txt")
    print(f"Stage 5 verification on {report['device_used']}  ({report['seconds']} s)")
    print(f"torch {env['torch']} · GPU: {env.get('gpu', 'none')}")
    if os.path.exists(summary):
        print("Tests:", open(summary).read().strip())
    print()
    w = max(len(c["check"]) for c in report["checks"])
    for c in report["checks"]:
        flag = "PASS" if c["pass"] else "FAIL"
        note = f"  ({c['note']})" if c["note"] else ""
        print(f"[{flag}] {c['check']:<{w}}  ours={c['ours']}  expected={c['expected']}{note}")
    print("\nStorage at d = 128 (bits/coord · ratio vs FP16):")
    for k, v in report["data"]["storage_table_d128"].items():
        print(f"  {k:<18} {v['bits_per_coord']:.4f} bits · {v['ratio_vs_fp16']}×")
    print("\nThroughput with packed codes (ms, median of 5; b = 4, fp16 stored floats):")
    for k, v in report["data"]["timing_ms"].items():
        print(f"  {k}: {json.dumps(v)}")
    if "peak_memory_gb" in report["data"]:
        print("Peak GPU memory (GB):", report["data"]["peak_memory_gb"])
    print("\nALL CHECKS PASS" if report["all_pass"] else "\nSOME CHECKS FAILED — do not proceed to Stage 6")


def main():
    os.makedirs(RESULTS, exist_ok=True)
    report = build_report()
    report["figures"] = make_figures()
    with open(os.path.join(RESULTS, "stage5_report.json"), "w") as f:
        json.dump(report, f, indent=2, default=str)
    print_report(report)
    return report


if __name__ == "__main__":
    main()
