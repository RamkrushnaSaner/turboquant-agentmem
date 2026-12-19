"""Stage 8a: TurboQuant KV cache in Qwen2.5-3B-Instruct — checks on real keys/values and the paper's §4.2
Needle-In-A-Haystack (Fig. 4).

Run from the project root:
    python -m experiments.stage8a_report              # real model (downloads ~6.2 GB once per Colab session)
    python -m experiments.stage8a_report --synthetic  # offline pipeline check: tiny random model (NOT a result)
Needle-In-A-Haystack results are appended per case to results/stage8a/niah.jsonl, so an interrupted session
resumes where it stopped (results are reused only for the same code and model revision).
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
from scipy import stats

import turboquant as tq
from turboquant.kvcache import KVCacheConfig, KVQuantSpec, TurboQuantKVCache, bits_per_token, expected_error_ratio

from . import llm, niah
from .niah import _chat, eos_ids, run_niah
from .plotting import INK, INK2, SERIES, plt, style

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
STAGE_DIR = os.path.join(RESULTS, "stage8a")
FIGS = os.path.join(RESULTS, "figures")
HEAD_DIM = 128
PAPER_NIAH = {"Full cache": 0.997, "TurboQuant": 0.997, "PolarQuant": 0.995, "KIVI": 0.981, "PyramidKV": 0.895,
              "SnapKV": 0.858}


def S(bits, variant, n_out=0, bits_out=None):
    return KVQuantSpec(bits=bits, variant=variant, n_outlier=n_out, bits_outlier=bits_out)


def configs() -> list:
    """Full cache + the paper's settings (A12/A13) for three key/value variant pairs (A15) + plain references."""
    out = [KVCacheConfig(None, None, name="full")]
    paper = [("2.5b 64/64", (2, 64, 3)), ("2.25b 32/96", (2, 32, 3)), ("3.5b 64/64", (3, 64, 4))]
    for kv in (("mse", "mse"), ("prod", "mse"), ("prod", "prod")):
        for label, (b, n, bo) in paper:
            out.append(KVCacheConfig(S(b, kv[0], n, bo), S(b, kv[1], n, bo), name=f"{label} K{kv[0]}/V{kv[1]}"))
    for b in (2, 3, 4):
        out.append(KVCacheConfig(S(b, "mse"), S(b, "mse"), name=f"{b}b K mse/V mse"))
    return out


def code_version() -> str:
    h = hashlib.sha256()
    for rel in ("turboquant/kvcache.py", "experiments/llm.py", "experiments/niah.py", "turboquant/quant_mse.py",
                "turboquant/quant_prod.py", "turboquant/qjl.py"):
        with open(os.path.join(ROOT, rel), "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------------- theory on real K/V
def kv_theory_check(exact, cfg: KVCacheConfig) -> dict:
    q = TurboQuantKVCache.from_exact(exact, cfg)
    ratios = []
    for i, (le, lq) in enumerate(zip(exact.layers, q.layers)):
        for kind, xe, xq, spec in (("keys", le.keys, lq.keys, cfg.keys), ("values", le.values, lq.values, cfg.values)):
            meas = ((xe.float() - xq.float()) ** 2).sum().item() / (xe.float() ** 2).sum().item()
            pred = expected_error_ratio(spec, xe, q.outliers.get((i, kind)))
            ratios.append({"layer": i, "kind": kind, "measured": meas, "predicted": pred, "ratio": meas / pred})
    r = np.array([x["ratio"] for x in ratios])
    se = r.std(ddof=1) / math.sqrt(len(r))
    return {"n": len(r), "mean_ratio": float(r.mean()), "se": float(se), "min": float(r.min()), "max": float(r.max()),
            "allowed": float(stats.t.ppf(1 - 0.5e-3, len(r) - 1) * se + 0.01), "detail": ratios}


# ---------------------------------------------------------------------------------- NIAH
# ---------------------------------------------------------------------------------- run
def run(synthetic: bool, log=print) -> dict:
    device = tq.default_device()
    os.makedirs(STAGE_DIR, exist_ok=True)
    cfgs = configs()
    t0 = time.time()
    out = {"synthetic": synthetic, "configs": [c.name for c in cfgs]}
    if synthetic:
        from .standins import ByteTokenizer, tiny_qwen2
        tok = ByteTokenizer()
        m32 = tiny_qwen2(dtype=torch.float32).to(device)
        prompts = ["The quick brown fox jumps over the lazy dog.", "Rotations make coordinates nearly independent."]
        out["fp16"] = _fp16_check_local(m32, tok, prompts, device)
        model = tiny_qwen2(dtype=torch.float16 if device.type == "cuda" else torch.float32).to(device)
        hay = {"text": " ".join(f"Sentence number {i} talks about essays and startups." for i in range(400)),
               "sha256": "synthetic", "source": "SYNTHETIC"}
        lengths, depths, max_new = (512, 1024), (0, 50, 100), 8
        out["model"] = {"id": "tiny random Qwen2 (stand-in)", "revision": None}
    else:
        prompts = ["What is the capital of France?", "Explain in one sentence what a hash table is.",
                   "Write the first five prime numbers.", "Translate 'good morning' into Spanish.",
                   "What does GPU stand for?"]
        log("fp16 sanity check (ASSUMPTIONS L4): same prompts in fp32 and fp16 …")
        out["fp16"] = llm.fp16_sanity(llm.MODEL_ID, llm.MODEL_REVISION, prompts, device, log=log)
        model, tok = llm.load_model(device=device)
        hay = niah.load_haystack(os.environ.get("TQ_DATA_DIR", os.path.join(ROOT, "data_cache")), log=log)
        lengths, depths, max_new = niah.LENGTHS, niah.DEPTHS, niah.MAX_NEW_TOKENS
        out["model"] = {"id": llm.MODEL_ID, "revision": llm.MODEL_REVISION}
    out["haystack"] = {k: v for k, v in hay.items() if k != "text"}
    eos = eos_ids(model, tok)
    dev = next(model.parameters()).device

    # plumbing + theory checks on one real prompt
    Lc = lengths[min(1, len(lengths) - 1)]
    ids = _chat(tok, niah.build_messages(niah.build_context(tok, hay["text"], Lc, 50)), dev)
    exact, first = llm.prefill(model, ids)
    a = llm.decode(model, llm.copy_cache(exact), first, max_new, eos)
    ref_cache = llm.copy_cache(exact)
    b = llm.decode(model, ref_cache, first, max_new, eos)
    c_direct = TurboQuantKVCache.create(cfgs[1])
    with torch.no_grad():
        model(input_ids=ids, cache=c_direct, use_cache=True, logits_to_keep=1)
    c_from = TurboQuantKVCache.from_exact(exact, cfgs[1])
    same = max(max((x.keys.float() - y.keys.float()).abs().max().item(), (x.values.float() - y.values.float()).abs().max().item())
               for x, y in zip(c_direct.layers, c_from.layers))
    out["plumbing"] = {"prompt_tokens": int(ids.shape[1]), "copy_equals_exact": a == b, "direct_vs_from_exact_maxdiff": same}
    out["theory"] = {}
    for c in (cfgs[1], cfgs[7]):                     # 2.5b 64/64 Kmse/Vmse and Kprod/Vprod
        out["theory"][c.name] = kv_theory_check(exact, c)
    del exact, ref_cache, c_direct, c_from
    out["bits"] = {c.name: bits_per_token(c, HEAD_DIM) for c in cfgs}
    log(f"checks done ({time.time() - t0:.0f} s); Needle-In-A-Haystack: {len(lengths)} lengths × {len(depths)} depths × "
        f"{len(cfgs)} configurations")
    path = os.path.join(STAGE_DIR, "niah_synthetic.jsonl" if synthetic else "niah.jsonl")
    version = code_version() + ("" if synthetic else "-" + llm.MODEL_REVISION[:8])
    out["niah"] = run_niah(model, tok, hay["text"], cfgs, lengths, depths, path, version, max_new, log=log)
    out["grid"] = {"lengths": list(lengths), "depths": list(depths), "max_new_tokens": max_new}
    out["seconds"] = round(time.time() - t0, 1)
    if torch.cuda.is_available():
        out["peak_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    return out


@torch.no_grad()
def _fp16_check_local(m32, tok, prompts, device):
    m16 = type(m32)(m32.config).to(device)
    m16.load_state_dict(m32.state_dict())
    m16 = m16.half() if device.type == "cuda" else m16
    a = [m32(input_ids=_chat(tok, [{"role": "user", "content": p}], device)).logits[0].float() for p in prompts]
    b = [m16(input_ids=_chat(tok, [{"role": "user", "content": p}], device)).logits[0].float() for p in prompts]
    agree = sum(int((x.argmax(-1) == y.argmax(-1)).sum()) for x, y in zip(a, b))
    total = sum(x.shape[0] for x in a)
    return {"positions": total, "top1_agreement": agree / total, "fp16_finite": all(bool(torch.isfinite(y).all()) for y in b),
            "max_rel_logit_diff": max(float((x - y).abs().max() / x.abs().max()) for x, y in zip(a, b))}


# ---------------------------------------------------------------------------------- checks, figures, report
def summarize(rows, cfgs) -> dict:
    out = {}
    for c in cfgs:
        rr = [r for r in rows if r["config"] == c]
        out[c] = {"n": len(rr), "recall": float(np.mean([r["recall"] for r in rr])) if rr else float("nan"),
                  "fmeasure": float(np.mean([r["fmeasure"] for r in rr])) if rr else float("nan")}
    return out


def _klabel(L: int) -> str:
    return f"{L // 1000}k" if L >= 1000 and L % 1000 == 0 else str(L)


def build_checks(R: dict) -> list:
    checks = []

    def check(name, ours, ref, ok, note=""):
        checks.append({"check": name, "ours": ours, "expected": ref, "pass": bool(ok), "note": note})

    f = R["fp16"]
    ok = f["fp16_finite"] and f["top1_agreement"] >= 0.95
    check("L4: fp16 model = fp32 model (next-token argmax over all prompt positions)", f"{f['top1_agreement']:.3f}",
          "≥ 0.95, finite", ok, f"{f['positions']} positions, max relative logit difference {f['max_rel_logit_diff']:.1e}")
    p = R["plumbing"]
    check("cache: an exact copy decodes exactly like the exact cache", p["copy_equals_exact"], True, p["copy_equals_exact"])
    check("cache: quantizing after an exact prefill = prefilling into the quantized cache",
          f"max |Δ| {p['direct_vs_from_exact_maxdiff']:.1e}", "0", p["direct_vs_from_exact_maxdiff"] == 0.0)
    for name, t in R["theory"].items():
        ok = abs(t["mean_ratio"] - 1) <= t["allowed"]
        check(f"real K/V error = theory (Thm 1 / D3, per part), {name}", f"{t['mean_ratio']:.4f}",
              f"1 ± {t['allowed']:.3f}", ok, f"{t['n']} (layer, kind) rotations; range {t['min']:.3f}–{t['max']:.3f}")
    want = {"2.5b 64/64": 2.5, "2.25b 32/96": 2.25, "3.5b 64/64": 3.5, "2b": 2.0, "3b": 3.0, "4b": 4.0}
    bad = [n for n, bb in R["bits"].items() if n != "full" and abs(bb["per_coordinate_index"] - want[n.split(" K")[0]]) > 1e-9]
    check("bits per coordinate (index) as configured", "ok" if not bad else ", ".join(bad), "ok", not bad)
    expected = len(R["grid"]["lengths"]) * len(R["grid"]["depths"]) * len(R["configs"])
    have = len({(r["length"], r["depth"], r["config"]) for r in R["niah"]})
    check("Needle-In-A-Haystack grid complete", f"{have}/{expected}", f"{expected}", have == expected)
    return checks


def make_figures(R: dict) -> list:
    os.makedirs(FIGS, exist_ok=True)
    cfgs, L, P = R["configs"], R["grid"]["lengths"], R["grid"]["depths"]
    tag = "  ·  SYNTHETIC tiny random model" if R["synthetic"] else "  ·  Qwen2.5-3B-Instruct"
    cols = 5
    rows = math.ceil(len(cfgs) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.3 * cols, 2.9 * rows), squeeze=False)
    summ = summarize(R["niah"], cfgs)
    for k, c in enumerate(cfgs):
        ax = axes[k // cols][k % cols]
        grid = np.full((len(P), len(L)), np.nan)
        for r in R["niah"]:
            if r["config"] == c:
                grid[P.index(r["depth"]), L.index(r["length"])] = r["recall"]
        im = ax.imshow(grid, cmap="Blues", vmin=0, vmax=1, aspect="auto", origin="upper")
        ax.set_xticks(range(len(L))); ax.set_xticklabels([_klabel(x) for x in L], fontsize=7)
        ax.set_yticks(range(len(P))); ax.set_yticklabels([f"{x}%" for x in P], fontsize=7)
        ax.set_title(f"{c}\nmean recall {summ[c]['recall']:.3f}", fontsize=8.5, color=INK)
        for s in ax.spines.values():
            s.set_visible(False)
    for k in range(len(cfgs), rows * cols):
        axes[k // cols][k % cols].axis("off")
    fig.suptitle("Fig. 4 analogue — Needle-In-A-Haystack recall (x: context length, y: needle depth; darker = better)" + tag,
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 0.94, 1))
    cax = fig.add_axes([0.955, 0.2, 0.01, 0.6])
    fig.colorbar(im, cax=cax).set_label("ROUGE-1 recall of the needle", color=INK2)
    paths = [os.path.join(FIGS, "stage8a_fig4_niah.png")]
    fig.savefig(paths[-1], dpi=110)
    plt.close("all")
    return paths


def print_report(report: dict) -> None:
    R, env = report["run"], report["environment"]
    print(f"\nStage 8a verification on {report['device']}  ({R['seconds']} s)"
          + ("  — SYNTHETIC tiny random model: pipeline check only, not a result" if R["synthetic"] else ""))
    print(f"torch {env['torch']} · GPU: {env.get('gpu', 'none')} · transformers {report['transformers']}")
    summary = os.path.join(RESULTS, "last_test_summary.txt")
    if os.path.exists(summary):
        print("Tests:", open(summary).read().strip())
    print(f"Model: {R['model']['id']} @ {R['model']['revision']}")
    print(f"Haystack: {R['haystack'].get('source')} · sha256 {str(R['haystack'].get('sha256'))[:12]}")
    print(f"Grid: lengths {R['grid']['lengths']} × depths {R['grid']['depths']}, ≤ {R['grid']['max_new_tokens']} new tokens\n")
    w = max(len(c["check"]) for c in report["checks"])
    for c in report["checks"]:
        note = f"  ({c['note']})" if c["note"] else ""
        print(f"[{'PASS' if c['pass'] else 'FAIL'}] {c['check']:<{w}}  ours={c['ours']}  expected={c['expected']}{note}")
    summ = summarize(R["niah"], R["configs"])
    print("\nNeedle-In-A-Haystack — mean over the grid (ROUGE-1 recall of the needle; F-measure as in Fu et al.):")
    print(f"  {'configuration':<26} {'bits/coord (index, +norms)':>27} {'×fp16':>6} {'recall':>7} {'F':>6}")
    for c in R["configs"]:
        bb = R["bits"][c]
        print(f"  {c:<26} {bb['per_coordinate_index']:>12.3f} {bb['per_coordinate_total']:>14.3f} "
              f"{bb['compression_vs_fp16']:>6.2f} {summ[c]['recall']:>7.3f} {summ[c]['fmeasure']:>6.3f}")
    print("\n  by context length (recall):  " + " ".join(f"{_klabel(L):>6}" for L in R["grid"]["lengths"]))
    for c in R["configs"]:
        vals = [np.mean([r["recall"] for r in R["niah"] if r["config"] == c and r["length"] == L]) for L in R["grid"]["lengths"]]
        print(f"  {c:<26}   " + " ".join(f"{v:>6.3f}" for v in vals))
    print("\n  Paper (Llama-3.1-8B-Instruct, 4k–104k, compression ratio 0.25): " +
          ", ".join(f"{k} {v}" for k, v in PAPER_NIAH.items()))
    if "peak_memory_gb" in R:
        print("Peak GPU memory (GB):", R["peak_memory_gb"])
    print("\nALL CHECKS PASS" if report["all_pass"] else "\nSOME CHECKS FAILED — do not proceed to Stage 8b")


def main(argv=None):
    import transformers

    argv = sys.argv[1:] if argv is None else argv
    os.makedirs(RESULTS, exist_ok=True)
    R = run(synthetic="--synthetic" in argv)
    report = {"stage": "8a", "environment": tq.environment_report(), "device": str(tq.default_device()),
              "transformers": transformers.__version__, "run": R}
    report["checks"] = build_checks(R)
    report["all_pass"] = all(c["pass"] for c in report["checks"])
    report["figures"] = make_figures(R)
    with open(os.path.join(RESULTS, "stage8a_report.json"), "w") as f:
        json.dump(report, f, indent=1, default=float)
    print_report(report)
    return report


if __name__ == "__main__":
    main()
