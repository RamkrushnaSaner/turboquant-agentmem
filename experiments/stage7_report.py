"""Stage 7: reproduce the paper's §4.4 — nearest-neighbour search (Fig. 5) and quantization time (Table 2).

Run from the project root:
    python -m experiments.stage7_report                        # all datasets (cached samples; downloads once)
    python -m experiments.stage7_report --datasets glove200,dbpedia1536
    python -m experiments.stage7_report --synthetic            # offline pipeline check only (NOT a reproduction)
    python -m experiments.stage7_report --fresh                # ignore saved per-dataset results
Environment: TQ_DATA_DIR (cache folder, default <project>/data_cache).
Each dataset's results are saved to results/stage7/<name>.json as soon as it finishes, so an
interrupted Colab session resumes where it stopped (results are reused only if the code is unchanged).
Writes results/stage7_report.json and results/figures/stage7_*.png
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch

import turboquant as tq
from turboquant.index import TurboQuantIndex

from . import data_dbpedia, data_glove
from .plotting import INK, INK2, MARKERS, SERIES, plt, style
from .section44 import KS, ground_truth, run_dataset, time_median

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
STAGE_DIR = os.path.join(RESULTS, "stage7")
FIGS = os.path.join(RESULTS, "figures")
BITS = (2, 4)
PAPER_TABLE2 = {200: (37.04, 597.25, 0.0007), 1536: (239.75, 2267.59, 0.0013), 3072: (494.42, 3957.19, 0.0021)}
A100_PEAK_TFLOPS = {"FP32": 19.5, "TF32 tensor": 156.0, "FP16/BF16 tensor": 312.0}   # NVIDIA A100 datasheet (dense)
DATASETS = {
    "glove200": {"label": "GloVe, d = 200", "expect": (100_000, 10_000, 200)},
    "dbpedia1536": {"label": "OpenAI3, d = 1536", "expect": (100_000, 1_000, 1536)},
    "dbpedia3072": {"label": "OpenAI3, d = 3072", "expect": (100_000, 1_000, 3072)},
}
METHODS = [("turboquant_mse", "TurboQuant_mse"), ("turboquant_prod", "TurboQuant_prod"),
           ("pq", "PQ (LUT256)"), ("rabitq", "RaBitQ")]


def code_version() -> str:
    h = hashlib.sha256()
    for rel in ("experiments/section44.py", "experiments/baselines.py", "turboquant/index.py",
                "turboquant/quant_mse.py", "turboquant/quant_prod.py", "turboquant/qjl.py", "experiments/stage7_report.py"):
        with open(os.path.join(ROOT, rel), "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


def load(name: str, synthetic: bool, log=print):
    cache = os.environ.get("TQ_DATA_DIR", os.path.join(ROOT, "data_cache"))
    if name == "glove200":
        if synthetic:                    # small: the GPU k-means runs on the CPU in the offline check
            return data_glove.synthetic_sample(n_db=3000, n_q=300)
        return data_glove.load_or_prepare(cache_dir=cache, log=log)
    d = 1536 if name == "dbpedia1536" else 3072
    if synthetic:
        return data_dbpedia.synthetic_sample(d=d, n_db=1000 if d == 1536 else 600, n_q=50)
    return data_dbpedia.load_or_prepare(d=d, n_db=100_000, n_q=1_000, seed=0, cache_dir=cache, log=log)


def cached_data_sha(name: str) -> str | None:
    """SHA-256 of the cached database sample (from its metadata file), or None if not cached yet."""
    cache = os.environ.get("TQ_DATA_DIR", os.path.join(ROOT, "data_cache"))
    if name == "glove200":
        path = os.path.join(cache, "glove200_ann_db100000_seed0_meta.json")
    else:
        d = 1536 if name == "dbpedia1536" else 3072
        path = os.path.join(cache, f"dbpedia_openai3_large_{d}_db100000_q1000_seed0_meta.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f).get("db_sha256")


def gt_vs_faiss(X: torch.Tensor, Q: torch.Tensor, gt: dict, n: int = 500) -> dict:
    """Float64 ground truth vs FAISS exact float32 search (IndexFlatIP) on the first n queries."""
    import faiss

    n = min(n, Q.shape[0])
    Xn, Qn = X.cpu().numpy(), Q[:n].cpu().numpy()
    index = faiss.IndexFlatIP(X.shape[1]); index.add(Xn)
    _, I = index.search(Qn, 1)
    ids = torch.from_numpy(I[:, 0]).to(gt["ids"].device)
    ok = ((gt["ids"][:n] == ids[:, None]) & gt["valid"][:n]).any(1)
    # a disagreement is acceptable only if FAISS's pick is a float32 near-tie of the true maximum
    picked = (Q[:n].double() * X[ids].double()).sum(1)
    gap = gt["vals"][:n, 0] - picked
    real = (~ok) & (gap > 1e-5 * gt["vals"][:n, 0].abs().clamp_min(1.0))
    return {"n": n, "disagree": int((~ok).sum()), "real_disagree": int(real.sum())}


def timing_4bit(X: torch.Tensor, device) -> dict:
    """Table 2 analogue: time to quantize the whole database at 4 bits (TurboQuant: synchronized GPU time)."""
    d = X.shape[1]
    out = {}
    for variant in ("mse", "prod"):
        def add():
            TurboQuantIndex(d, 4, variant, seed=1, device=device).add(X)
        add()                                                       # warm-up (CUDA kernels, codebook cache)
        out[f"turboquant_{variant}_s"] = time_median(add, device, reps=3)
    qr = torch.randn(d, d, device=device)

    def rotate_only():
        for s in range(0, X.shape[0], max(1, (1 << 24) // d)):
            X[s:s + max(1, (1 << 24) // d)] @ qr.T
    rotate_only()
    out["rotation_only_s"] = time_median(rotate_only, device, reps=3)
    out["rotation_flops"] = 2.0 * X.shape[0] * d * d
    return out


def run_one(name: str, synthetic: bool, device, log=print) -> dict:
    t0 = time.time()
    data = load(name, synthetic, log)
    X = torch.from_numpy(data.db).to(device)
    Q = torch.from_numpy(data.queries).to(device)
    xn = X.norm(dim=1)
    info = {"source": data.meta.get("source"), "revision": data.meta.get("revision") or data.meta.get("file_sha256"),
            "n_db": X.shape[0], "n_q": Q.shape[0], "d": X.shape[1],
            "finite": bool(torch.isfinite(X).all() and torch.isfinite(Q).all()),
            "ids_unique": len(set(data.db_ids.tolist())) == X.shape[0],
            "disjoint": (len(set(data.db_ids.tolist()) & set(data.q_ids.tolist())) == 0) if name != "glove200" else None,
            "db_norm_min": xn.min().item(), "db_norm_max": xn.max().item(), "zero_vectors": int((xn == 0).sum()),
            "db_sha256": data.meta.get("db_sha256")}
    log(f"[{name}] {info['n_db']} × {info['d']} database, {info['n_q']} queries; norms "
        f"{info['db_norm_min']:.3f}–{info['db_norm_max']:.3f}")
    res = {"info": info, "runs": {}}
    res["runs"]["raw"] = run_dataset(name, X, Q, BITS, device, faiss_pq_cpu=(name == "glove200"), log=log)
    res["gt_check"] = gt_vs_faiss(X, Q, ground_truth(X, Q))
    if name == "glove200":                       # A22 sensitivity: the dataset's own (angular) metric
        Xn = X / xn.clamp_min(1e-30)[:, None]
        Qn = Q / Q.norm(dim=1).clamp_min(1e-30)[:, None]
        res["runs"]["normalized"] = run_dataset(name + "_normalized", Xn, Qn, BITS, device, log=log)
    res["timing"] = timing_4bit(X, device)
    res["seconds"] = round(time.time() - t0, 1)
    return res


# ---------------------------------------------------------------------------------- checks
def build_checks(R: dict, synthetic: bool) -> list:
    checks = []

    def check(name, ours, ref, ok, note=""):
        checks.append({"check": name, "ours": ours, "expected": ref, "pass": bool(ok), "note": note})

    for name, res in R.items():
        info, M = res["info"], res["runs"]["raw"]["methods"]
        exp = DATASETS[name]["expect"]
        got = (info["n_db"], info["n_q"], info["d"])
        check(f"[{name}] data: database / queries / d", "/".join(map(str, got)),
              "SYNTHETIC" if synthetic else "/".join(map(str, exp)), synthetic or got == exp)
        ok = info["finite"] and info["ids_unique"] and info["disjoint"] is not False
        check(f"[{name}] data: finite values, unique ids" + (", database ∩ queries = ∅" if info["disjoint"] is not None else ""),
              ok, True, ok)
        g = res["gt_check"]
        check(f"[{name}] ground truth (float64) = FAISS exact search (first {g['n']} queries)",
              f"{g['real_disagree']} real / {g['disagree']} total", "0 real", g["real_disagree"] == 0,
              "a disagreement counts as real only if not a float32 near-tie")
        cons = all(r["search_consistent"] for v in ("mse", "prod") for b in BITS for r in M[f"turboquant_{v}_b{b}"]["runs"])
        check(f"[{name}] TurboQuant index: streamed top-k = top-k of all scores", cons, True, cons)
        bad = []
        for b in BITS:
            for v in ("mse", "prod"):
                r = M[f"turboquant_{v}_b{b}"]
                if abs(r["bytes_per_vector"] * 8 - r["formula_bits"]) > 1e-9 * r["formula_bits"] + (8 if info["d"] % 8 else 0):
                    bad.append(f"{v} b={b}")
            if M[f"pq_b{b}"]["bytes_per_vector"] * 8 != b * info["d"]:
                bad.append(f"pq b={b}")
        check(f"[{name}] storage: measured bytes = formula (TurboQuant); PQ index bits = b·d (same as TurboQuant)",
              "ok" if not bad else ", ".join(bad), "ok", not bad)
        mono = all(all(r["recall"][k1] <= r["recall"][k2] + 1e-12 for k1, k2 in zip(KS, KS[1:]))
                   for run in res["runs"].values() for r in run["methods"].values())
        check(f"[{name}] Recall@1@k non-decreasing in k (every method)", mono, True, mono)
        if f"pq_faiss_b{BITS[0]}" in M:
            ratios = []
            for b in BITS:
                g = np.mean([r["train_mse"] for r in M[f"pq_b{b}"]["runs"]])
                f = np.mean([r["train_mse"] for r in M[f"pq_faiss_b{b}"]["runs"]])
                ratios.append(g / f)
            ok = all(0.98 <= r <= 1.02 for r in ratios)
            check(f"[{name}] GPU k-means PQ reaches FAISS's training error (mean of {len(M[f'pq_b{BITS[0]}']['runs'])} seeds each)",
                  ", ".join(f"{b}-bit {r:.4f}" for b, r in zip(BITS, ratios)), "ratio 0.98–1.02", ok,
                  "validates the GPU PQ used for d = 1536/3072; recall of both is printed below")
    return checks


# ---------------------------------------------------------------------------------- figures
def _dev_label(env: dict) -> str:
    g = env.get("gpu")
    return "T4" if g and "T4" in g else (g or "CPU")


def _pq_time(m: dict) -> float:
    return float(np.mean([r["train_s"] + r["encode_s"] for r in m["runs"]]))


def make_figures(R: dict, synthetic: bool, dev: str = "T4") -> list:
    os.makedirs(FIGS, exist_ok=True)
    names = [n for n in DATASETS if n in R]
    tag = "  ·  SYNTHETIC stand-in data" if synthetic else ""
    fig, axes = plt.subplots(len(BITS), len(names), figsize=(5.2 * len(names), 4.3 * len(BITS)), squeeze=False)
    for j, name in enumerate(names):
        M = R[name]["runs"]["raw"]["methods"]
        for i, b in enumerate(BITS):
            ax = axes[i][j]
            for c, (key, label) in enumerate(METHODS):
                rr = M[f"{key}_b{b}"]
                r = rr["recall"]
                ax.plot(KS, [r[k] for k in KS], color=SERIES[c], marker=MARKERS[c], ms=6, lw=1.6, label=label)
                if len(rr["runs"]) > 1:
                    ax.fill_between(KS, [rr["recall_min"][k] for k in KS], [rr["recall_max"][k] for k in KS],
                                    color=SERIES[c], alpha=0.18, linewidth=0)
            ax.set_xscale("log", base=2); ax.set_xticks(KS); ax.set_xticklabels([str(k) for k in KS])
            ax.set_ylim(min(0.4, ax.get_ylim()[0]), 1.01)
            style(ax, f"{DATASETS[name]['label']} · {b}-bit", "k (top-k retrieved)" if i == len(BITS) - 1 else None,
                  "Recall@1@k" if j == 0 else None)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=10)
    fig.suptitle("Fig. 5 analogue — nearest-neighbour recall at equal index bits per coordinate "
                 "(TurboQuant, PQ: mean of 3 seeds, band = min–max)" + tag,
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    paths = [os.path.join(FIGS, "stage7_fig5_recall.png")]
    fig.savefig(paths[-1], dpi=120)

    # Table 2 analogue (log scale): seconds to build the 4-bit index of the database
    fig, ax = plt.subplots(figsize=(10, 4.6))
    groups = [(f"TurboQuant_mse ({dev})", lambda r: r["timing"]["turboquant_mse_s"]),
              (f"TurboQuant_prod ({dev})", lambda r: r["timing"]["turboquant_prod_s"]),
              (f"PQ, GPU k-means ({dev})", lambda r: _pq_time(r["runs"]["raw"]["methods"]["pq_b4"])),
              ("RaBitQ, FAISS (CPU)", lambda r: r["runs"]["raw"]["methods"]["rabitq_b4"]["train_s"]
               + r["runs"]["raw"]["methods"]["rabitq_b4"]["encode_s"])]
    x = np.arange(len(names))
    w = 0.2
    for c, (label, fn) in enumerate(groups):
        vals = [fn(R[n]) for n in names]
        ax.bar(x + (c - 1.5) * w, vals, width=w - 0.02, color=SERIES[c], label=label)
    for j, n in enumerate(names):
        p = PAPER_TABLE2.get(R[n]["info"]["d"])
        if p and not synthetic:
            for c, v in ((2, p[0]), (3, p[1]), (0, p[2])):
                ax.plot(x[j] + (c - 1.5) * w, v, marker="D", color=INK, ms=6, ls="none",
                        label="paper (A100 machine)" if (j == 0 and c == 2) else None)
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels([DATASETS[n]["label"] for n in names])
    style(ax, "Table 2 analogue — time to quantize the 100,000-vector database at 4 bits (seconds, log scale)",
          None, "seconds")
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    fig.tight_layout()
    paths.append(os.path.join(FIGS, "stage7_table2_timing.png"))
    fig.savefig(paths[-1], dpi=120)
    plt.close("all")
    return paths


# ---------------------------------------------------------------------------------- output
def print_report(report: dict) -> None:
    env, R, synthetic = report["environment"], report["datasets"], report["synthetic"]
    dev = _dev_label(env)
    summary = os.path.join(RESULTS, "last_test_summary.txt")
    print(f"\nStage 7 verification on {report['device']}  ({report['seconds']} s)"
          + ("  — SYNTHETIC DATA: pipeline check only, not a reproduction" if synthetic else ""))
    print(f"torch {env['torch']} · GPU: {env.get('gpu', 'none')} · FAISS {report.get('faiss')} "
          f"({report.get('faiss_threads')} CPU threads)")
    if os.path.exists(summary):
        print("Tests:", open(summary).read().strip())
    for name, res in R.items():
        i = res["info"]
        print(f"Data [{name}]: {i['source']} @ {str(i['revision'])[:16]} · database {i['n_db']} × {i['d']}, "
              f"queries {i['n_q']}, norms {i['db_norm_min']:.3f}–{i['db_norm_max']:.3f}, zero vectors {i['zero_vectors']}"
              + (" (cached result)" if res.get("cached") else ""))
    print()
    w = max(len(c["check"]) for c in report["checks"])
    for c in report["checks"]:
        note = f"  ({c['note']})" if c["note"] else ""
        print(f"[{'PASS' if c['pass'] else 'FAIL'}] {c['check']:<{w}}  ours={c['ours']}  expected={c['expected']}{note}")
    print("\nFig. 5 — Recall@1@k (k = " + ", ".join(map(str, KS)) + "); index bits per coordinate are equal within "
          "each block (TurboQuant also stores 1–2 floats per vector, RaBitQ its correction factors — see bytes/vector)")
    for name, res in R.items():
        for run_name, run in res["runs"].items():
            nq = res["info"]["n_q"]
            print(f"  {name}{'' if run_name == 'raw' else ' (normalised: A22 sensitivity)'} — binomial SE ≤ "
                  f"{0.5 / math.sqrt(nq):.3f}")
            for b in BITS:
                for key, label in METHODS + ([("pq_faiss", "PQ (FAISS CPU)")] if f"pq_faiss_b{b}" in run["methods"] else []):
                    r = run["methods"][f"{key}_b{b}"]
                    spread = max(r["recall_max"][k] - r["recall_min"][k] for k in KS)
                    print(f"    {b}-bit {label:<17} " + " ".join(f"{r['recall'][k]:.3f}" for k in KS)
                          + f"   bytes/vector {r['bytes_per_vector']:.1f}"
                          + (f"   seed spread ≤ {spread:.3f} ({len(r['runs'])} seeds)" if len(r["runs"]) > 1 else ""))
    print("\nPaper claim (§4.4): TurboQuant's recall ≥ PQ's and RaBitQ's. Per dataset and bit-width, number of k "
          f"(of {len(KS)}) where each TurboQuant variant's mean recall is ≥ the baseline's "
          "[and where even its worst seed beats the baseline's best]:")
    for name, res in R.items():
        M = res["runs"]["raw"]["methods"]
        for b in BITS:
            parts = []
            for v in ("mse", "prod"):
                t = M[f"turboquant_{v}_b{b}"]["recall"]
                for base in ("pq", "rabitq"):
                    o = M[f"{base}_b{b}"]["recall"]
                    tmin, omax = M[f"turboquant_{v}_b{b}"]["recall_min"], M[f"{base}_b{b}"]["recall_max"]
                    clear = sum(tmin[k] > omax[k] for k in KS)
                    parts.append(f"{v} vs {base}: {sum(t[k] >= o[k] for k in KS)}/{len(KS)} [{clear}]")
            print(f"  {name} {b}-bit: " + " · ".join(parts))
    print("\nTable 2 — seconds to quantize the 100,000-vector database at 4 bits (paper: PQ / RaBitQ / TurboQuant on its machine)")
    for name, res in R.items():
        d, T, M = res["info"]["d"], res["timing"], res["runs"]["raw"]["methods"]
        p = PAPER_TABLE2.get(d)
        line = (f"  d={d}: TurboQuant mse {T['turboquant_mse_s']:.4f} · prod {T['turboquant_prod_s']:.4f} ({dev}) | "
                f"PQ GPU k-means {_pq_time(M['pq_b4']):.1f} ({dev}) | "
                f"RaBitQ {M['rabitq_b4']['train_s'] + M['rabitq_b4']['encode_s']:.1f} (CPU)")
        if "pq_faiss_b4" in M:
            line += f" | PQ FAISS {_pq_time(M['pq_faiss_b4']):.1f} (CPU)"
        print(line + (f"   paper: {p[0]} / {p[1]} / {p[2]}" if p else ""))
    print("\nQ1 — can the paper's TurboQuant times be 100,000 dense rotations? FLOPs = 2·n·d² for the rotation alone:")
    for name, res in R.items():
        d, T = res["info"]["d"], res["timing"]
        p = PAPER_TABLE2.get(d)
        ours = T["rotation_flops"] / T["rotation_only_s"] / 1e12
        line = f"  d={d}: {T['rotation_flops'] / 1e9:.3g} GFLOP; {dev} rotation-only {T['rotation_only_s'] * 1e3:.1f} ms ({ours:.2f} TFLOP/s)"
        if p and res["info"]["n_db"] == 100_000:
            need = T["rotation_flops"] / p[2] / 1e12
            line += (f"; paper's {p[2]} s would need {need:.0f} TFLOP/s vs A100 peaks "
                     + ", ".join(f"{k} {v:g}" for k, v in A100_PEAK_TFLOPS.items()))
        print(line)
    if "peak_memory_gb" in report:
        print("Peak GPU memory (GB):", report["peak_memory_gb"])
    print("\nALL CHECKS PASS" if report["all_pass"] else "\nSOME CHECKS FAILED — do not proceed to Stage 8")


def main(argv=None):
    import faiss

    argv = sys.argv[1:] if argv is None else argv
    synthetic, fresh = "--synthetic" in argv, "--fresh" in argv
    names = list(DATASETS)
    for a in argv:
        if a.startswith("--datasets"):
            names = (a.split("=", 1)[1] if "=" in a else argv[argv.index(a) + 1]).split(",")
    device = tq.default_device()
    os.makedirs(STAGE_DIR, exist_ok=True)
    version = code_version()
    t0 = time.time()
    R = {}
    for name in names:
        path = os.path.join(STAGE_DIR, f"{name}{'_synthetic' if synthetic else ''}.json")
        if not fresh and os.path.exists(path):
            with open(path) as f:
                saved = json.load(f)
            same_data = synthetic or saved["result"]["info"].get("db_sha256") == cached_data_sha(name)
            if saved.get("code_version") == version and same_data:
                saved["result"]["cached"] = True
                R[name] = _restore_keys(saved["result"])
                print(f"[{name}] using saved result from an earlier run ({path})")
                continue
        res = run_one(name, synthetic, device)
        with open(path, "w") as f:
            json.dump({"code_version": version, "result": res}, f, default=float)
        R[name] = _restore_keys(json.loads(json.dumps(res, default=float)))
    report = {"stage": 7, "environment": tq.environment_report(), "device": str(device), "synthetic": synthetic,
              "faiss": faiss.__version__, "faiss_threads": faiss.omp_get_max_threads(), "datasets": R,
              "seconds": round(time.time() - t0, 1)}
    if device.type == "cuda":
        report["peak_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    report["checks"] = build_checks(R, synthetic)
    report["all_pass"] = all(c["pass"] for c in report["checks"])
    report["figures"] = make_figures(R, synthetic, _dev_label(report["environment"]))
    with open(os.path.join(RESULTS, "stage7_report.json"), "w") as f:
        json.dump(report, f, indent=1, default=float)
    print_report(report)
    return report


def _restore_keys(res: dict) -> dict:
    """JSON turns the integer k of recall dictionaries into strings; turn them back."""
    for run in res["runs"].values():
        for r in run["methods"].values():
            for key in ("recall", "recall_min", "recall_max"):
                r[key] = {int(k): v for k, v in r[key].items()}
            for run_ in r["runs"]:
                run_["recall"] = {int(k): v for k, v in run_["recall"].items()}
    return res


if __name__ == "__main__":
    main()
