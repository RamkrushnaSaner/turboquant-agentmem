"""Stage 7b: the paper's Table 2 (4-bit quantization time) with TurboQuant's time split into its parts.

Why: Stage 7 timed `TurboQuantIndex(...).add(X)` as one block, which includes the one-time construction of
the quantizer (the random rotation Π — a float64 QR on the CPU — and for TurboQuant_prod the matrix S).
That cost does not depend on the data and is paid once per quantizer, not per database, so it is now
reported separately:
  setup            construct the quantizer (Π [, S], codebook) — once per (d, b, seed)
  quantize         Algorithm 1 / 2 on all 100,000 vectors (codes in memory)          — per database
  quantize + pack  the same plus Stage 5 bit-packing (= what the index stores)        — per database
All GPU times are synchronised medians after a warm-up. The CPU baselines (FAISS RaBitQ, and FAISS PQ at
d = 200) are re-timed with every CPU core (Stage 7's subprocess ran FAISS with 1 thread).

Run: python -m experiments.stage7_timing [--synthetic]
Writes results/stage7b_timing.json
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch

import turboquant as tq
from turboquant import codebook as cb
from turboquant.quant_mse import TurboQuantMSE, TurboQuantMSEConfig
from turboquant.quant_prod import TurboQuantProd, TurboQuantProdConfig
from turboquant.storage import pack_mse_code, pack_prod_code

from .baselines import faiss_pq, faiss_rabitq, sync
from .stage7_report import A100_PEAK_TFLOPS, PAPER_TABLE2, STAGE_DIR, load

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
NAMES = ("glove200", "dbpedia1536", "dbpedia3072")


def _median(fn, device, reps):
    ts = []
    for _ in range(reps):
        sync(device)
        t = time.perf_counter()
        fn()
        sync(device)
        ts.append(time.perf_counter() - t)
    return float(np.median(ts)), [float(t) for t in ts]


def time_turboquant(X: torch.Tensor, b: int, variant: str, device, reps: int = 5, seed: int = 1) -> dict:
    d = X.shape[1]
    cfg = dict(d=d, b=b, seed=seed)
    make = ((lambda: TurboQuantMSE(TurboQuantMSEConfig(**cfg), device=device)) if variant == "mse"
            else (lambda: TurboQuantProd(TurboQuantProdConfig(**cfg), device=device)))
    pack = pack_mse_code if variant == "mse" else pack_prod_code
    make()                                                     # warm-up: codebook cache, CUDA context
    t_setup, _ = _median(make, device, 3)
    q = make()
    step = max(1, (1 << 24) // d)                              # the same chunking as TurboQuantIndex.add

    def quantize():
        for s in range(0, X.shape[0], step):
            q.quant(X[s:s + step])

    def quantize_pack():
        for s in range(0, X.shape[0], step):
            pack(q.quant(X[s:s + step]), b)

    quantize(); quantize_pack()                                # warm-up kernels
    t_q, all_q = _median(quantize, device, reps)
    t_qp, all_qp = _median(quantize_pack, device, reps)
    return {"setup_s": t_setup, "quantize_s": t_q, "quantize_pack_s": t_qp, "quantize_runs": all_q,
            "quantize_pack_runs": all_qp, "n": X.shape[0], "per_vector_us": t_qp / X.shape[0] * 1e6}


def time_cpu_baselines(X: torch.Tensor, Q: torch.Tensor, b: int, with_pq: bool) -> dict:
    import faiss

    threads = os.cpu_count() or 1
    faiss.omp_set_num_threads(threads)
    r = faiss_rabitq(X, Q[:10], b, 1)
    out = {"threads": faiss.omp_get_max_threads(), "rabitq_train_s": r["train_s"], "rabitq_encode_s": r["encode_s"]}
    if with_pq:
        p = faiss_pq(X, Q[:10], b, 1, max_points_per_centroid=None)
        out.update({"pq_faiss_train_s": p["train_s"], "pq_faiss_encode_s": p["encode_s"]})
    return out


def stage7_combined(name: str, synthetic: bool):
    """Stage 7's single-block TurboQuant times (setup + quantize + pack) and its data checksum, if saved."""
    path = os.path.join(STAGE_DIR, f"{name}{'_synthetic' if synthetic else ''}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        r = json.load(f)["result"]
    return {"mse_s": r["timing"]["turboquant_mse_s"], "prod_s": r["timing"]["turboquant_prod_s"],
            "db_sha256": r["info"].get("db_sha256"), "rabitq_s": r["runs"]["raw"]["methods"]["rabitq_b4"]["train_s"]
            + r["runs"]["raw"]["methods"]["rabitq_b4"]["encode_s"], "faiss_threads": r["runs"]["raw"]["methods"]["rabitq_b4"].get("threads")}


def run(synthetic: bool = False, device=None, log=print) -> dict:
    device = torch.device(device or tq.default_device())
    out = {}
    for name in NAMES:
        data = load(name, synthetic, log)
        X = torch.from_numpy(data.db).to(device)
        Q = torch.from_numpy(data.queries).to(device)
        d = X.shape[1]
        res = {"d": d, "n": X.shape[0], "db_sha256": data.meta.get("db_sha256")}
        for variant in ("mse", "prod"):
            res[variant] = time_turboquant(X, 4, variant, device)
        res["rotation_flops"] = 2.0 * X.shape[0] * d * d
        res["cpu"] = time_cpu_baselines(X, Q, 4, with_pq=(name == "glove200"))
        res["stage7"] = stage7_combined(name, synthetic)
        out[name] = res
        log(f"  [{name}] setup mse {res['mse']['setup_s']:.3f} s · quantize {res['mse']['quantize_s']:.4f} s · "
            f"quantize+pack {res['mse']['quantize_pack_s']:.4f} s")
        del X, Q
    return out


def build_checks(R: dict, synthetic: bool) -> list:
    checks = []

    def check(name, ours, ref, ok, note=""):
        checks.append({"check": name, "ours": ours, "expected": ref, "pass": bool(ok), "note": note})

    for name, r in R.items():
        s7 = r["stage7"]
        same = s7 is not None and s7["db_sha256"] == r["db_sha256"]
        check(f"[{name}] same data as Stage 7 (database checksum)", same, True, same or synthetic,
              "Stage 7 result not found" if s7 is None else "")
        ok = all(r[v]["setup_s"] > 0 and 0 < r[v]["quantize_s"] <= r[v]["quantize_pack_s"] * 1.2 for v in ("mse", "prod"))
        check(f"[{name}] timing split is consistent (quantize ≤ quantize + pack)", ok, True, ok)
        check(f"[{name}] FAISS uses every CPU core", r["cpu"]["threads"], os.cpu_count(), r["cpu"]["threads"] == os.cpu_count())
    if not synthetic:
        ratio = R["dbpedia3072"]["mse"]["quantize_s"] / R["dbpedia1536"]["mse"]["quantize_s"]
        check("quantize time grows like d² (dense rotation): d = 3072 vs 1536", f"×{ratio:.2f}", "×4 (2.5–6)",
              2.5 <= ratio <= 6.0, "the work is 2·n·d² FLOPs")
    return checks


def print_report(report: dict) -> None:
    env, R = report["environment"], report["timing"]
    print(f"\nStage 7b timing on {report['device']}" + ("  — SYNTHETIC DATA" if report["synthetic"] else ""))
    print(f"torch {env['torch']} · GPU: {env.get('gpu', 'none')} · CPU cores {os.cpu_count()}")
    summary = os.path.join(RESULTS, "last_test_summary.txt")
    if os.path.exists(summary):
        print("Tests:", open(summary).read().strip())
    print()
    w = max(len(c["check"]) for c in report["checks"])
    for c in report["checks"]:
        note = f"  ({c['note']})" if c["note"] else ""
        print(f"[{'PASS' if c['pass'] else 'FAIL'}] {c['check']:<{w}}  ours={c['ours']}  expected={c['expected']}{note}")
    print("\nTable 2 (4-bit), seconds for the whole database. TurboQuant split into one-time setup and per-database work:")
    print(f"  {'dataset':<12} {'variant':<5} {'setup (once)':>12} {'quantize':>10} {'quant+pack':>11} {'µs/vector':>10}   "
          f"{'Stage 7 block':>13}")
    for name, r in R.items():
        for v in ("mse", "prod"):
            t = r[v]
            s7 = r["stage7"][f"{v}_s"] if r["stage7"] else float("nan")
            print(f"  {name:<12} {v:<5} {t['setup_s']:>12.4f} {t['quantize_s']:>10.4f} {t['quantize_pack_s']:>11.4f} "
                  f"{t['per_vector_us']:>10.3f}   {s7:>13.4f}")
    print("\nCPU baselines with every core (Stage 7 used FAISS's thread count of that run):")
    for name, r in R.items():
        c = r["cpu"]
        p = PAPER_TABLE2.get(r["d"])
        line = (f"  {name:<12} RaBitQ train+encode {c['rabitq_train_s'] + c['rabitq_encode_s']:.1f} s "
                f"({c['threads']} threads; Stage 7: {r['stage7']['rabitq_s']:.1f} s with {r['stage7']['faiss_threads']} thread(s))"
                if r["stage7"] else f"  {name:<12} RaBitQ train+encode {c['rabitq_train_s'] + c['rabitq_encode_s']:.1f} s")
        if "pq_faiss_train_s" in c:
            line += f" · FAISS PQ train+encode {c['pq_faiss_train_s'] + c['pq_faiss_encode_s']:.1f} s"
        if p and not report["synthetic"]:
            line += f"   paper (PQ / RaBitQ / TurboQuant): {p[0]} / {p[1]} / {p[2]}"
        print(line)
    print("\nQ1 with the per-database time (quantize only):")
    for name, r in R.items():
        t = r["mse"]["quantize_s"]
        p = PAPER_TABLE2.get(r["d"])
        line = (f"  d={r['d']}: rotation {r['rotation_flops'] / 1e9:.3g} GFLOP; quantize {t * 1e3:.1f} ms on this device "
                f"({r['rotation_flops'] / t / 1e12:.2f} TFLOP/s incl. everything)")
        if p and not report["synthetic"]:
            line += (f"; the paper's {p[2]} s would need {r['rotation_flops'] / p[2] / 1e12:.0f} TFLOP/s "
                     f"(A100 peaks: " + ", ".join(f"{k} {v:g}" for k, v in A100_PEAK_TFLOPS.items()) + ")")
        print(line)
    print("\nALL CHECKS PASS" if report["all_pass"] else "\nSOME CHECKS FAILED — do not proceed to Stage 8")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    synthetic = "--synthetic" in argv
    os.makedirs(RESULTS, exist_ok=True)
    R = run(synthetic=synthetic)
    report = {"stage": "7b", "environment": tq.environment_report(), "device": str(tq.default_device()),
              "synthetic": synthetic, "timing": R}
    report["checks"] = build_checks(R, synthetic)
    report["all_pass"] = all(c["pass"] for c in report["checks"])
    with open(os.path.join(RESULTS, "stage7b_timing.json"), "w") as f:
        json.dump(report, f, indent=1, default=float)
    print_report(report)
    return report


if __name__ == "__main__":
    main()
