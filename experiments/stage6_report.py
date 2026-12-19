"""Stage 6: reproduce the paper's §4.1 (Figs. 1–3) on DBpedia OpenAI3 embeddings, d = 1536.

Run from the project root:
    python -m experiments.stage6_report              # real data (cached sample; downloads once if missing)
    python -m experiments.stage6_report --synthetic  # offline pipeline check only (NOT a reproduction)
Environment: TQ_DATA_DIR (cache folder, default <project>/data_cache), TQ_K (quantizers, default 20).
Writes results/stage6_report.json and results/figures/stage6_*.png

Paper (§4.1): 100,000 database vectors, 1,000 queries, all 10⁸ inner products, b = 1…4,
TurboQuant_prod vs TurboQuant_mse. Fig. 1 error histograms; Fig. 2 error vs inner product at b = 2;
Fig. 3 inner-product error and MSE vs b with the Theorem 1–3 bounds.

Every number is checked against an exact prediction (SPEC §8: D1, D3, D4), in expectation over the
quantizer's randomness. K independent quantizers per (variant, b) — separate seed streams for every
setting, so the settings are also independent of each other — give a mean and a standard error;
a check passes when |mean − prediction| ≤ t·SE + 0.1 %·|prediction| with t the Student-t quantile at
two-sided α = 10⁻⁴ (per-bin checks: α = 10⁻⁴ / number of bins, Bonferroni). The 0.1 % floor covers the
float32 data path (A10: measured effects ~10⁻⁷) with a wide margin. Paper bounds are checked as stated.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import torch
from scipy import stats

import turboquant as tq
from turboquant import codebook as cb
from turboquant.quant_mse import TurboQuantMSE, TurboQuantMSEConfig
from turboquant.quant_prod import TurboQuantProd, TurboQuantProdConfig
from turboquant.seeding import derive_seed

from .data_dbpedia import load_or_prepare, synthetic_sample
from .plotting import INK, INK2, MARKERS, SERIES, plt, style
from .section41 import c_bin_edges, evaluate, predict_mse, predict_prod, residual_moments

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
FIGS = os.path.join(RESULTS, "figures")
BITS = (1, 2, 3, 4)
N_BINS = 20
H_BINS = 1000                           # Fig. 1 histogram bins over the full (guaranteed) range
SEED_BASE = 6000                        # quantizer seeds: derive_seed(6000, variant, b, k), k = 0 … K − 1
REL_FLOOR = 1e-3
ALPHA = 1e-4


def make(variant, d, b, seed, device):
    if variant == "mse":
        return TurboQuantMSE(TurboQuantMSEConfig(d=d, b=b, seed=seed), device=device)
    return TurboQuantProd(TurboQuantProdConfig(d=d, b=b, seed=seed), device=device)


def h_range(d, b, scale):
    """Histogram range per b, shared by both variants: ≥ 8 SD of prod's error, and mse's maximum bias
    D·‖x‖‖y‖ plus 8 SD (scale = max‖x‖·max‖y‖). Coverage is verified by the under/overflow counters."""
    Dp, Dm = cb.solve_codebook(d, b - 1).unit_mse, cb.solve_codebook(d, b).unit_mse
    lim = scale * max(8 * math.sqrt(math.pi / 2 * Dp / d), Dm + 8 * math.sqrt(Dm / d))
    return (-lim, lim)


def run(synthetic: bool = False, device=None, K: int | None = None, log=print) -> dict:
    device = torch.device(device or tq.default_device())
    K = K or int(os.environ.get("TQ_K", 20))
    t0 = time.time()
    if synthetic:
        data = synthetic_sample(d=1536, n_db=5000, n_q=100)
        log("Using the SYNTHETIC stand-in dataset (pipeline check only — not the paper's data).")
    else:
        data = load_or_prepare(d=1536, n_db=100_000, n_q=1_000, seed=0,
                               cache_dir=os.environ.get("TQ_DATA_DIR", os.path.join(ROOT, "data_cache")), log=log)
    X = torch.from_numpy(data.db).to(device)
    Y = torch.from_numpy(data.queries).to(device)
    d = X.shape[1]
    T = Y @ X.T
    edges = c_bin_edges(T, n_bins=N_BINS)
    xn, yn = X.norm(dim=1), Y.norm(dim=1)
    sub = T.flatten()[:: max(1, T.numel() // 1_000_000)].double().cpu()
    info = {
        "source": data.meta.get("source"), "revision": data.meta.get("revision"),
        "n_db": X.shape[0], "n_q": Y.shape[0], "d": d,
        "db_norm_min": xn.min().item(), "db_norm_max": xn.max().item(),
        "q_norm_min": yn.min().item(), "q_norm_max": yn.max().item(),
        "ids_disjoint": len(set(data.db_ids.tolist()) & set(data.q_ids.tolist())) == 0,
        "ids_unique": len(set(data.db_ids.tolist())) == X.shape[0] and len(set(data.q_ids.tolist())) == Y.shape[0],
        "finite": bool(torch.isfinite(X).all() and torch.isfinite(Y).all()),
        "c_quantiles": {str(p): round(torch.quantile(sub, p).item(), 4) for p in (0.01, 0.25, 0.5, 0.75, 0.99)},
        "c_min": T.min().item(), "c_max": T.max().item(),
        "db_sha256": data.meta.get("db_sha256"), "queries_sha256": data.meta.get("queries_sha256"),
    }
    log(f"Data: {info['n_db']} × {d} database, {info['n_q']} queries; true ⟨y,x⟩ median {info['c_quantiles']['0.5']}")
    moments = {b: residual_moments(d, b, n_samples=50_000, seed=0, device=device) for b in range(0, max(BITS) + 1)}
    scale = info["db_norm_max"] * info["q_norm_max"]
    results = {}
    for variant in ("mse", "prod"):
        for b in BITS:
            per = []
            for s in range(K):
                q = make(variant, d, b, derive_seed(SEED_BASE, variant, b, s), device)
                per.append(evaluate(q, X, Y, T, edges, h_range(d, b, scale), h_bins=H_BINS))
                del q
            results[f"{variant}_b{b}"] = per
            log(f"  {variant} b={b}: {K} quantizers done ({time.time() - t0:.0f} s)")
    out = {"info": info, "moments": moments, "results": results, "K": K, "seconds": round(time.time() - t0, 1),
           "device": str(device), "synthetic": synthetic}
    if device.type == "cuda":
        out["peak_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    return out


# ---------------------------------------------------------------------------------- checks
def _compare(vals, pred, tcrit, abs_floor=0.0):
    """vals: (K,) or (K, nb); pred: scalar or (nb,). Returns (mean, se, worst ratio |dev|/allowed)."""
    vals = np.asarray(vals, dtype=np.float64)
    m = vals.mean(0)
    se = vals.std(0, ddof=1) / math.sqrt(vals.shape[0])
    allowed = tcrit * se + REL_FLOOR * np.abs(pred) + abs_floor
    ratio = np.abs(m - pred) / allowed
    return m, se, float(np.max(ratio))


def build_checks(run_out: dict) -> list:
    d, K, R, M = run_out["info"]["d"], run_out["K"], run_out["results"], run_out["moments"]
    t1 = stats.t.ppf(1 - ALPHA / 2, K - 1)
    tb = stats.t.ppf(1 - ALPHA / 2 / N_BINS, K - 1)
    checks = []

    def check(name, ours, ref, ok, note=""):
        checks.append({"check": name, "ours": ours, "expected": ref, "pass": bool(ok), "note": note})

    def arr(key, field):
        return np.array([r[field] for r in R[key]])

    def barr(key, field):
        return np.array([r["bins"][field] for r in R[key]])

    info = run_out["info"]
    sizes_ok = run_out["synthetic"] or (info["n_db"] == 100_000 and info["n_q"] == 1_000)
    check("data: database / query sizes (paper: 100,000 / 1,000)", f"{info['n_db']} / {info['n_q']}",
          "100000 / 1000" if not run_out["synthetic"] else "SYNTHETIC", sizes_ok)
    ok = info["finite"] and info["ids_disjoint"] and info["ids_unique"]
    check("data: finite values; ids unique; database ∩ queries = ∅", ok, True, ok)
    for b in range(0, max(BITS) + 1):
        m = M[b]
        if b > 0:
            dev = abs(m["D_mc"] - m["D"])
            check(f"Monte Carlo D at b={b} vs exact d·C(f_X,b) (consistency of V)", round(m["D_mc"], 5),
                  round(m["D"], 5), dev < 4.5 * m["D_mc_se"] + 1e-9, f"±{m['D_mc_se']:.1e}; V = {m['V']:.3e} ± {m['V_se']:.1e}")

    for b in BITS:
        D_b, D_p = M[b]["D"], M[b - 1]["D"]
        # ---------------- Algorithm 1 (TurboQuant_mse)
        key = f"mse_b{b}"
        m, se, r = _compare(arr(key, "relative_mse"), D_b, t1)
        ok = r <= 1 and cb.theorem3_mse_lower_bound(b) <= m <= cb.theorem1_mse_upper_bound(b)
        check(f"Alg.1 b={b}: ‖x−x̃‖²/‖x‖² vs d·C(f_X,b); within Thm 3 / Thm 1 bounds", round(m, 5), round(D_b, 5), ok,
              f"±{se:.1e}; bounds [{cb.theorem3_mse_lower_bound(b):.4f}, {cb.theorem1_mse_upper_bound(b):.4f}]; "
              f"paper ≈ {cb.PAPER_MSE_VALUES[b]}")
        m, se, r = _compare(arr(key, "slope"), -D_b, t1)
        check(f"Alg.1 b={b}: bias slope of error on ⟨y,x⟩ vs −D_mse(b) (D1)", round(m, 5), round(-D_b, 5), r <= 1,
              f"±{se:.1e}")
        c2 = arr(key, "mean_cos2").mean()
        _, pred = predict_mse(0.0, c2, d, M[b])
        m, se, r = _compare(d * arr(key, "mean_en2"), d * pred, t1)
        check(f"Alg.1 b={b}: d·E[err²/(‖x‖²‖y‖²)] vs D4 prediction", round(m, 4), round(d * pred, 4), r <= 1,
              f"±{se:.1e}; bias part d·D²·E[cos²] = {d * D_b ** 2 * c2:.4f}")
        bc, bc2 = barr(key, "mean_cos")[0], barr(key, "mean_cos2")[0]
        pm, p2 = predict_mse(bc, bc2, d, M[b])
        _, _, r1 = _compare(barr(key, "mean_en"), pm, tb)
        _, _, r2 = _compare(barr(key, "mean_en2"), p2, tb)
        check(f"Alg.1 b={b}: per-bin mean and 2nd moment of error vs D1/D4 ({N_BINS} bins)",
              f"worst {max(r1, r2):.2f}", "≤ 1", max(r1, r2) <= 1, "worst |dev| / allowed over bins")
        # ---------------- Algorithm 2 (TurboQuant_prod)
        key = f"prod_b{b}"
        pred = (math.pi / 2 - 1 / d) * D_p
        m, se, r = _compare(arr(key, "relative_mse"), pred, t1)
        check(f"Alg.2 b={b}: ‖x−x̃‖²/‖x‖² vs (π/2 − 1/d)·D_mse(b−1) (D3)", round(m, 4), round(pred, 4), r <= 1,
              f"±{se:.1e}")
        m, se, r = _compare(arr(key, "slope"), 0.0, t1, abs_floor=REL_FLOOR * D_b)
        check(f"Alg.2 b={b}: bias slope vs 0 (Thm 2, unbiased)", f"{m:+.1e}", 0.0, r <= 1,
              f"±{se:.1e}; Alg.1 at b={b}: {-D_b:.4f}")
        c2 = arr(key, "mean_cos2").mean()
        pred = predict_prod(c2, d, M[b - 1])
        m, se, r = _compare(d * arr(key, "mean_en2"), d * pred, t1)
        lo, hi = d * cb.theorem3_prod_lower_bound(b, d), d * cb.theorem2_prod_upper_bound(b, d)
        check(f"Alg.2 b={b}: d·E[err²/(‖x‖²‖y‖²)] vs D3+D4; within Thm 3 / Thm 2 bounds", round(m, 4),
              round(d * pred, 4), r <= 1 and lo <= m <= hi,
              f"±{se:.1e}; bounds [{lo:.4f}, {hi:.3f}]; paper (random y) {cb.PAPER_PROD_VALUES[b]}")
        bc, bc2 = barr(key, "mean_cos")[0], barr(key, "mean_cos2")[0]
        _, _, r1 = _compare(barr(key, "mean_en"), np.zeros_like(bc), tb,
                            abs_floor=REL_FLOOR * D_b * np.abs(bc))
        _, _, r2 = _compare(barr(key, "mean_en2"), predict_prod(bc2, d, M[b - 1]), tb)
        check(f"Alg.2 b={b}: per-bin mean 0 and 2nd moment (flat) vs D3+D4 ({N_BINS} bins)",
              f"worst {max(r1, r2):.2f}", "≤ 1", max(r1, r2) <= 1, "worst |dev| / allowed over bins")
    worst = 0.0
    for key in R:
        for res in R[key]:
            h = res["hist"]
            worst = max(worst, (h["under"] + h["over"]) / res["pairs"])
    check("Fig. 1 histogram ranges contain every error", f"{worst:.1e}", "0", worst == 0.0, "out-of-range fraction")
    return checks


# ---------------------------------------------------------------------------------- figures
def make_figures(run_out: dict) -> list:
    os.makedirs(FIGS, exist_ok=True)
    R, d, M = run_out["results"], run_out["info"]["d"], run_out["moments"]
    tag = "  ·  SYNTHETIC stand-in data" if run_out["synthetic"] else "  ·  DBpedia OpenAI3, d = 1536"
    paths = []

    # Figure 1 — error distributions, one quantizer, all pairs (paper Fig. 1)
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(2, 4, figsize=(15, 6.2), sharex="col")
    for j, b in enumerate(BITS):            # zoom each column to the occupied range (symmetric about 0)
        lim = 0.0
        for variant in ("prod", "mse"):
            h = R[f"{variant}_b{b}"][0]["hist"]
            nz = np.nonzero(np.array(h["counts"]))[0]
            e = np.linspace(h["lo"], h["hi"], len(h["counts"]) + 1)
            lim = max(lim, abs(e[nz[0]]), abs(e[nz[-1] + 1]))
        axes[0][j].set_xlim(-1.05 * lim, 1.05 * lim)
        axes[1][j].xaxis.set_major_locator(MaxNLocator(5, symmetric=True))
    for i, variant in enumerate(("prod", "mse")):
        for j, b in enumerate(BITS):
            ax = axes[i][j]
            res = R[f"{variant}_b{b}"][0]
            h = res["hist"]
            counts = np.array(h["counts"])
            e = np.linspace(h["lo"], h["hi"], len(counts) + 1)
            ax.bar(e[:-1], counts / counts.sum() / np.diff(e), width=np.diff(e), align="edge",
                   color=SERIES[i], linewidth=0)
            ax.axvline(0, color=INK2, lw=0.8)
            ax.text(0.97, 0.95, f"mean {res['mean_error']:+.4f}\nSD {math.sqrt(max(res['mean_sq_error'] - res['mean_error'] ** 2, 0)):.4f}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color=INK2)
            style(ax, f"TurboQuant_{variant} · b = {b}", "⟨y,x̃⟩ − ⟨y,x⟩" if i == 1 else None,
                  "density" if j == 0 else None)
    fig.suptitle("Fig. 1 analogue — inner-product error over all query–database pairs (one quantizer)" + tag,
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    paths.append(os.path.join(FIGS, "stage6_fig1_error_hist.png"))
    fig.savefig(paths[-1], dpi=120)

    # Figure 2 — b = 2: error mean ± SD per inner-product bin (paper Fig. 2)
    b = 2
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), sharey=True)
    for k, (variant, color, marker) in enumerate((("prod", SERIES[0], MARKERS[0]), ("mse", SERIES[1], MARKERS[1]))):
        ax = axes[k]
        bins = R[f"{variant}_b{b}"][0]["bins"]
        c = np.array(bins["mean_c"])
        m = np.array(bins["mean_e"])
        sd = np.sqrt(np.maximum(np.array(bins["var_e"]), 0))
        ax.fill_between(c, m - sd, m + sd, color=color, alpha=0.2, linewidth=0, label="measured mean ± 1 SD")
        ax.plot(c, m, color=color, marker=marker, ms=6, lw=1.5, label="measured mean")
        if variant == "mse":
            ax.plot(c, -M[b]["D"] * c, color=INK2, lw=1.2, ls=(0, (4, 3)), label="prediction −D_mse(2)·⟨y,x⟩ (D1)")
        else:
            ax.axhline(0, color=INK2, lw=1.2, ls=(0, (4, 3)), label="prediction 0 (Theorem 2)")
        style(ax, f"({'a' if k == 0 else 'b'}) TurboQuant_{variant} · b = 2", "true ⟨y,x⟩ (mean of bin)",
              "⟨y,x̃⟩ − ⟨y,x⟩" if k == 0 else None)
        ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    fig.suptitle(f"Fig. 2 analogue — error vs inner product, {N_BINS} equal-count bins of all pairs (one quantizer)" + tag,
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    paths.append(os.path.join(FIGS, "stage6_fig2_error_vs_ip.png"))
    fig.savefig(paths[-1], dpi=120)

    # Figure 3 — errors vs bit-width with bounds (paper Fig. 3); K-quantizer means
    bs = np.array(BITS)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    ax = axes[0]
    ax.plot(bs, [cb.theorem2_prod_upper_bound(b, d) for b in BITS], color=SERIES[2], lw=2, ls=(0, (4, 3)),
            label="Theorem 2 upper bound (applies to prod)")
    ax.plot(bs, [cb.theorem3_prod_lower_bound(b, d) for b in BITS], color=SERIES[3], lw=2, ls=(0, (1, 2)),
            label="Theorem 3 lower bound (any quantizer)")
    for i, variant in enumerate(("prod", "mse")):
        vals = [np.mean([r["mean_en2"] for r in R[f"{variant}_b{b}"]]) for b in BITS]
        ax.plot(bs, vals, color=SERIES[i], marker=MARKERS[i], ms=8, lw=1.5, label=f"TurboQuant_{variant}")
    ax.set_yscale("log"); ax.set_xticks(bs)
    style(ax, "(a) inner-product error", "bits per coordinate b", "E[(⟨y,x̃⟩ − ⟨y,x⟩)²] / (‖x‖²‖y‖²)")
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax = axes[1]
    ax.plot(bs, [cb.theorem1_mse_upper_bound(b) for b in BITS], color=SERIES[2], lw=2, ls=(0, (4, 3)),
            label="Theorem 1 upper bound (applies to mse)")
    ax.plot(bs, [cb.theorem3_mse_lower_bound(b) for b in BITS], color=SERIES[3], lw=2, ls=(0, (1, 2)),
            label="Theorem 3 lower bound (any quantizer)")
    for i, variant in enumerate(("prod", "mse")):
        vals = [np.mean([r["relative_mse"] for r in R[f"{variant}_b{b}"]]) for b in BITS]
        ax.plot(bs, vals, color=SERIES[i], marker=MARKERS[i], ms=8, lw=1.5, label=f"TurboQuant_{variant}")
    ax.set_yscale("log"); ax.set_xticks(bs)
    style(ax, "(b) reconstruction MSE", "bits per coordinate b", "‖x − x̃‖² / ‖x‖²")
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.suptitle(f"Fig. 3 analogue — error vs bit-width with the theoretical bounds (mean of {run_out['K']} quantizers)" + tag,
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    paths.append(os.path.join(FIGS, "stage6_fig3_bounds.png"))
    fig.savefig(paths[-1], dpi=120)
    plt.close("all")
    return paths


# ---------------------------------------------------------------------------------- output
def print_report(report: dict) -> None:
    env, ro = report["environment"], report["run"]
    info = ro["info"]
    summary = os.path.join(RESULTS, "last_test_summary.txt")
    print(f"Stage 6 verification on {ro['device']}  ({ro['seconds']} s, K = {ro['K']} quantizers per setting)"
          + ("  — SYNTHETIC DATA: pipeline check only, not a reproduction" if ro["synthetic"] else ""))
    print(f"torch {env['torch']} · GPU: {env.get('gpu', 'none')}")
    if os.path.exists(summary):
        print("Tests:", open(summary).read().strip())
    print(f"Data: {info['source']} @ {info['revision']}")
    print(f"      database {info['n_db']} × {info['d']}, queries {info['n_q']}; sha256 db {str(info['db_sha256'])[:12]}… "
          f"queries {str(info['queries_sha256'])[:12]}…")
    print(f"      norms: database {info['db_norm_min']:.6f}–{info['db_norm_max']:.6f}, queries "
          f"{info['q_norm_min']:.6f}–{info['q_norm_max']:.6f}")
    print(f"      true ⟨y,x⟩: min {info['c_min']:.3f}, quantiles {json.dumps(info['c_quantiles'])}, max {info['c_max']:.3f}\n")
    w = max(len(c["check"]) for c in report["checks"])
    for c in report["checks"]:
        flag = "PASS" if c["pass"] else "FAIL"
        note = f"  ({c['note']})" if c["note"] else ""
        print(f"[{flag}] {c['check']:<{w}}  ours={c['ours']}  expected={c['expected']}{note}")
    R = ro["results"]
    print("\nPaper §4.1 comparison — d·E[(⟨y,x̃⟩−⟨y,x⟩)²/(‖x‖²‖y‖²)], mean of K quantizers (lower is better):")
    for b in BITS:
        p = ro["info"]["d"] * np.mean([r["mean_en2"] for r in R[f"prod_b{b}"]])
        m = ro["info"]["d"] * np.mean([r["mean_en2"] for r in R[f"mse_b{b}"]])
        print(f"  b={b}: prod {p:8.4f} · mse {m:8.4f} → {'prod' if p < m else 'mse'} lower")
    b2 = [r["bins"] for r in R["prod_b2"]][0]
    v = np.array(b2["var_e"])
    print(f"Fig. 2(a), prod b=2: error SD across the {N_BINS} bins {np.sqrt(v.min()):.4f}–{np.sqrt(v.max()):.4f} (flat); "
          f"mse b=2 mean error {np.array(R['mse_b2'][0]['bins']['mean_e'])[0]:+.4f} → "
          f"{np.array(R['mse_b2'][0]['bins']['mean_e'])[-1]:+.4f} across bins (bias grows with ⟨y,x⟩)")
    if "peak_memory_gb" in ro:
        print("Peak GPU memory (GB):", ro["peak_memory_gb"])
    print("\nALL CHECKS PASS" if report["all_pass"] else "\nSOME CHECKS FAILED — do not proceed to Stage 7")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    os.makedirs(RESULTS, exist_ok=True)
    run_out = run(synthetic="--synthetic" in argv)
    checks = build_checks(run_out)
    report = {"stage": 6, "environment": tq.environment_report(), "run": run_out, "checks": checks,
              "all_pass": all(c["pass"] for c in checks)}
    report["figures"] = make_figures(run_out)
    for per in run_out["results"].values():          # full histograms are kept for the plotted quantizer only
        for res in per[1:]:
            res["hist"].pop("counts", None)
    with open(os.path.join(RESULTS, "stage6_report.json"), "w") as f:
        json.dump(report, f, indent=1, default=str)
    print_report(report)
    return report


if __name__ == "__main__":
    main()
