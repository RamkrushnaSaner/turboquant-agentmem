"""Stage 8a2 — diagnosis: why Needle-In-A-Haystack failed on Qwen2.5-3B-Instruct in Stage 8a.

Stage 8a: full cache 0.989, TurboQuant 4-bit 0.635, the paper's 3.5/2.5-bit settings 0.2–0.4, while the error on
the model's real keys and values matched the theory. Hypothesis (ASSUMPTIONS A29): Qwen2.5's key-projection bias
gives every cached key a large shared offset; TurboQuant's error is D·‖x‖², so relative to the part of the key that
differs between tokens — the part attention uses to find the needle — it is amplified by 1/(1 − ρ) (SPEC D5).
The paper's model (Llama-3.1-8B) has no such bias. Tested here, with predictions fixed before the run (A29):
  1. geometry — ρ per layer for keys and values, and the measured 4-bit error relative to the token-varying part;
  2. ablations on Qwen2.5-3B — keys only / values only quantized; and the EXTENSION (A28, not the paper's method)
     that quantizes x − μ (μ = the prompt's mean per layer and head);
  3. a control model without the bias, Qwen3-1.7B (ASSUMPTIONS L5), with the paper's method unchanged.

Run from the project root:
    python -m experiments.stage8a2_report              # real models (Qwen2.5-3B ≈ 6.2 GB, Qwen3-1.7B ≈ 4 GB)
    python -m experiments.stage8a2_report --synthetic  # offline pipeline check: tiny random models (NOT a result)
Answers are appended per case to results/stage8a2/niah_<model>.jsonl, so an interrupted session resumes.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch

import turboquant as tq
from turboquant.kvcache import KVCacheConfig, KVQuantSpec, TurboQuantKVCache, bits_per_token, center_bits

from . import kvdiag, llm, niah
from .niah import _chat, eos_ids, run_niah
from .plotting import INK, INK2, SERIES, plt, style

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
STAGE_DIR = os.path.join(RESULTS, "stage8a2")
STAGE8A_DIR = os.path.join(RESULTS, "stage8a")
FIGS = os.path.join(RESULTS, "figures")
HEAD_DIM = 128
DEPTHS = (0, 22, 44, 67, 89, 100)            # 6 of Fu et al.'s 10 depths (every other one, both ends) ⊂ Stage 8a's
MODELS = {
    "qwen2.5-3b": {"id": llm.MODEL_ID, "revision": llm.MODEL_REVISION, "chat": {}, "label": "Qwen2.5-3B",
                   "lengths": (4000, 8000, 16000, 32000)},
    "qwen3-1.7b": {"id": llm.CONTROL_ID, "revision": llm.CONTROL_REVISION, "chat": llm.CONTROL_CHAT,
                   "label": "Qwen3-1.7B (control)", "lengths": (4000, 8000, 16000)},       # ≤ 16k: T4 memory (L5)
}
PRIMARY, CONTROL = "qwen2.5-3b", "qwen3-1.7b"
CHECK_CFGS = ("3.5b 64/64 Kmse/Vmse", "3.5b 64/64 KcVc", "4b KcVc")      # theory on real K/V
PLUMB_CFG = "3.5b 64/64 KcVc"
MARGIN, GAP = 0.05, 0.10                    # pre-registered thresholds (A29)


def configs() -> list:
    """Names shared with Stage 8a mean the same configuration (its answers are compared). 'c' = the mean-removal
    extension (A28) on keys (Kc) or keys and values (KcVc). All TurboQuant_mse (Stage 8a's best pair, A15)."""
    def S(b, n=0, bo=None, c=False):
        return KVQuantSpec(bits=b, variant="mse", n_outlier=n, bits_outlier=bo, center=c)
    return [KVCacheConfig(None, None, name="full"),
            KVCacheConfig(S(4), S(4), name="4b K mse/V mse"),
            KVCacheConfig(S(4), None, name="4b K only"),
            KVCacheConfig(None, S(4), name="4b V only"),
            KVCacheConfig(S(4, c=True), S(4), name="4b Kc"),
            KVCacheConfig(S(4, c=True), S(4, c=True), name="4b KcVc"),
            KVCacheConfig(S(3, 64, 4), S(3, 64, 4), name="3.5b 64/64 Kmse/Vmse"),
            KVCacheConfig(S(3, 64, 4, True), S(3, 64, 4, True), name="3.5b 64/64 KcVc"),
            KVCacheConfig(S(2, 64, 3), S(2, 64, 3), name="2.5b 64/64 Kmse/Vmse"),
            KVCacheConfig(S(2, 64, 3, True), S(2, 64, 3, True), name="2.5b 64/64 KcVc")]


EXPECTED_BITS = {"full": 16.0, "4b K mse/V mse": 4.0, "4b K only": 10.0, "4b V only": 10.0, "4b Kc": 4.0,
                 "4b KcVc": 4.0, "3.5b 64/64 Kmse/Vmse": 3.5, "3.5b 64/64 KcVc": 3.5, "2.5b 64/64 Kmse/Vmse": 2.5,
                 "2.5b 64/64 KcVc": 2.5}


def code_version() -> str:
    h = hashlib.sha256()
    for rel in ("turboquant/kvcache.py", "experiments/llm.py", "experiments/niah.py", "turboquant/quant_mse.py",
                "turboquant/quant_prod.py", "turboquant/qjl.py"):
        with open(os.path.join(ROOT, rel), "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


def _free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------------- one model
def diagnose(key, model, tok, hay, cfgs, lengths, depths, max_new, chat, synthetic, log=print) -> dict:
    t0 = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    by = {c.name: c for c in cfgs}
    eos = eos_ids(model, tok)
    dev = next(model.parameters()).device
    out = {}

    # one real prompt: geometry, plumbing, theory
    Lc = lengths[min(1, len(lengths) - 1)]
    ids = _chat(tok, niah.build_messages(niah.build_context(tok, hay, Lc, 50)), dev, **chat)
    text = tok.decode(ids[0].tolist(), skip_special_tokens=False)
    out["prompt"] = {"tokens": int(ids.shape[1]), "tail": text[-40:],
                     "thinking_disabled": text.endswith("<think>\n\n</think>\n\n") if chat.get("enable_thinking") is False
                     else None}
    if out["prompt"]["thinking_disabled"] is False:          # fail fast: answers would start with a long "thinking" part
        raise RuntimeError(f"{key}: the chat template did not switch to non-thinking mode (prompt ends with "
                           f"{out['prompt']['tail']!r}) — stopping before the needle test")
    exact, first = llm.prefill(model, ids)
    out["geometry"] = kvdiag.cache_geometry(exact)
    a = llm.decode(model, llm.copy_cache(exact), first, max_new, eos)
    cfg = by[PLUMB_CFG]
    direct = TurboQuantKVCache.create(cfg)
    with torch.no_grad():
        model(input_ids=ids, cache=direct, use_cache=True, logits_to_keep=1)
    frm = TurboQuantKVCache.from_exact(exact, cfg)
    diff = max(max((x.keys.float() - y.keys.float()).abs().max().item(), (x.values.float() - y.values.float()).abs().max().item())
               for x, y in zip(direct.layers, frm.layers))
    same_mu = all(torch.equal(direct.centers[k], frm.centers[k]) for k in frm.centers) and direct.centers.keys() == frm.centers.keys()
    del direct, frm
    out["theory"] = {n: kvdiag.theory_check(exact, by[n]) for n in CHECK_CFGS}
    for n in CHECK_CFGS:
        out["theory"][n].pop("detail")
    out["amplification"] = {}
    for n in ("4b K mse/V mse", "4b KcVc"):
        q = TurboQuantKVCache.from_exact(exact, by[n])
        out["amplification"][n] = {kind: kvdiag.relative_error(exact, q, kind) for kind in ("keys", "values")}
        del q
    b = llm.decode(model, exact, first, max_new, eos)          # the exact cache itself (consumed last)
    out["plumbing"] = {"prompt_tokens": int(ids.shape[1]), "copy_equals_exact": a == b,
                       "centered_direct_vs_from_exact_maxdiff": diff, "centers_equal": bool(same_mu)}
    del exact
    _free()
    log(f"  {key}: geometry, plumbing and theory checks done ({time.time() - t0:.0f} s)")

    # Needle-In-A-Haystack
    path = os.path.join(STAGE_DIR, f"niah_{key}{'_synthetic' if synthetic else ''}.jsonl")
    version = code_version() + ("" if synthetic else "-" + MODELS[key]["revision"][:8])
    out["niah"] = run_niah(model, tok, hay, cfgs, lengths, depths, path, version, max_new, log=log, chat_kwargs=chat)
    out["lengths"] = list(lengths)
    out["seconds"] = round(time.time() - t0, 1)
    if torch.cuda.is_available():
        out["peak_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    return out


def run(synthetic: bool, log=print) -> dict:
    device = tq.default_device()
    os.makedirs(STAGE_DIR, exist_ok=True)
    cfgs = configs()
    t0 = time.time()
    R = {"synthetic": synthetic, "configs": [c.name for c in cfgs], "depths": list(DEPTHS), "models": {}}
    if synthetic:
        from .stage8a_report import _fp16_check_local
        from .standins import ByteTokenizer, tiny_qwen2, tiny_qwen3
        tok = ByteTokenizer()
        dt = torch.float16 if device.type == "cuda" else torch.float32
        prompts = ["The quick brown fox jumps over the lazy dog.", "Rotations make coordinates nearly independent."]
        R["fp16_control"] = _fp16_check_local(tiny_qwen3(dtype=torch.float32).to(device), tok, prompts, device)
        hay = " ".join(f"Sentence number {i} talks about essays and startups." for i in range(400))
        R["haystack"] = {"sha256": "synthetic", "source": "SYNTHETIC"}
        depths, max_new = (0, 50, 100), 8                      # Stage 8a's synthetic grid (answers compared)
        plan = [(PRIMARY, lambda: tiny_qwen2(dtype=dt).to(device), (512, 1024), {}),
                (CONTROL, lambda: tiny_qwen3(dtype=dt).to(device), (512, 1024), {"enable_thinking": False})]
        R["depths"] = list(depths)
        toks = {k: tok for k in MODELS}
    else:
        prompts = ["What is the capital of France?", "Explain in one sentence what a hash table is.",
                   "Write the first five prime numbers.", "Translate 'good morning' into Spanish.",
                   "What does GPU stand for?"]
        log(f"fp16 sanity check of the control model {llm.CONTROL_ID} (ASSUMPTIONS L4/L5) …")
        R["fp16_control"] = llm.fp16_sanity(llm.CONTROL_ID, llm.CONTROL_REVISION, prompts, device, log=log,
                                            chat_kwargs=llm.CONTROL_CHAT)
        _free()
        h = niah.load_haystack(os.environ.get("TQ_DATA_DIR", os.path.join(ROOT, "data_cache")), log=log)
        hay = h["text"]
        R["haystack"] = {k: v for k, v in h.items() if k != "text"}
        depths, max_new = DEPTHS, niah.MAX_NEW_TOKENS
        toks, plan = {}, []
        for key in (PRIMARY, CONTROL):
            m = MODELS[key]
            plan.append((key, (lambda m=m: llm.load_model(m["id"], m["revision"], device=device)), m["lengths"], m["chat"]))
    for key, load, lengths, chat in plan:
        t = time.time()
        loaded = load()
        model, tk = (loaded if isinstance(loaded, tuple) else (loaded, toks[key]))
        log(f"{key}: model ready ({time.time() - t:.0f} s); {len(lengths)} lengths × {len(depths)} depths × "
            f"{len(cfgs)} configurations")
        res = diagnose(key, model, tk, hay, cfgs, lengths, depths, max_new, chat, synthetic, log=log)
        res.update({"id": "tiny random stand-in" if synthetic else MODELS[key]["id"],
                    "revision": None if synthetic else MODELS[key]["revision"], "label": MODELS[key]["label"]})
        R["models"][key] = res
        del model, loaded
        _free()
    R["max_new_tokens"] = max_new
    prev = os.path.join(STAGE8A_DIR, "niah_synthetic.jsonl" if synthetic else "niah.jsonl")
    R["regression"] = kvdiag.compare_with_previous(R["models"][PRIMARY]["niah"], prev,
                                                   None if synthetic else "-" + llm.MODEL_REVISION[:8])
    R["bits"] = {c.name: bits_per_token(c, HEAD_DIM) for c in cfgs}
    R["center_bits"] = {c.name: center_bits(c, HEAD_DIM) for c in cfgs}
    R["seconds"] = round(time.time() - t0, 1)
    return R


# ---------------------------------------------------------------------------------- summaries
def recall(rows, config, length=None) -> float:
    v = [r["recall"] for r in rows if r["config"] == config and (length is None or r["length"] == length)]
    return float(np.mean(v)) if v else float("nan")


def geometry_summary(geo) -> dict:
    out = {}
    for kind in ("keys", "values"):
        rho = np.array([g[kind]["rho"] for g in geo])
        out[kind] = {"median": float(np.median(rho)), "max": float(rho.max()), "argmax": int(rho.argmax()),
                     "layer0": float(rho[0]), "per_layer": rho.tolist()}
    return out


def predictions(R: dict) -> list:
    """The pre-registered predictions of ASSUMPTIONS A29, evaluated on this run (findings, not gate checks)."""
    P, C = R["models"][PRIMARY], R["models"][CONTROL]
    gp, gc_ = geometry_summary(P["geometry"]), geometry_summary(C["geometry"])
    rp = lambda n: recall(P["niah"], n)
    rc = lambda n: recall(C["niah"], n)
    out = []

    def pred(name, claim, ok, evidence):
        out.append({"name": name, "claim": claim, "supported": bool(ok), "evidence": evidence})

    pred("P1", "Qwen2.5-3B's cached keys carry a large shared offset (median layer ρ_K ≥ 0.5, above its values' and the control's keys')",
         gp["keys"]["median"] >= 0.5 and gp["keys"]["median"] > gp["values"]["median"] and gp["keys"]["median"] > gc_["keys"]["median"],
         f"median ρ_K {gp['keys']['median']:.3f} (values {gp['values']['median']:.3f}; control keys {gc_['keys']['median']:.3f})")
    pred("P2", f"keys, not values, cause the failure (4b V only ≥ full − {MARGIN}; 4b K only ≤ 4b V only − {GAP})",
         rp("4b V only") >= rp("full") - MARGIN and rp("4b K only") <= rp("4b V only") - GAP,
         f"full {rp('full'):.3f} · V only {rp('4b V only'):.3f} · K only {rp('4b K only'):.3f}")
    pred("P3", f"removing the offset restores recall (4b KcVc and 3.5b KcVc ≥ full − {MARGIN})",
         rp("4b KcVc") >= rp("full") - MARGIN and rp("3.5b 64/64 KcVc") >= rp("full") - MARGIN,
         f"full {rp('full'):.3f} · 4b KcVc {rp('4b KcVc'):.3f} · 3.5b KcVc {rp('3.5b 64/64 KcVc'):.3f} "
         f"(plain: 4b {rp('4b K mse/V mse'):.3f}, 3.5b {rp('3.5b 64/64 Kmse/Vmse'):.3f})")
    pred("P4", f"without the offset the paper's method works unchanged (control: 4b and 3.5b ≥ full − {MARGIN})",
         rc("4b K mse/V mse") >= rc("full") - MARGIN and rc("3.5b 64/64 Kmse/Vmse") >= rc("full") - MARGIN,
         f"control full {rc('full'):.3f} · 4b {rc('4b K mse/V mse'):.3f} · 3.5b {rc('3.5b 64/64 Kmse/Vmse'):.3f} "
         f"· 2.5b {rc('2.5b 64/64 Kmse/Vmse'):.3f}")
    return out


def build_checks(R: dict) -> list:
    checks = []

    def check(name, ours, ref, ok, note=""):
        checks.append({"check": name, "ours": ours, "expected": ref, "pass": bool(ok), "note": note})

    f = R["fp16_control"]
    check("L4: control model fp16 = fp32 (next-token argmax over all prompt positions)", f"{f['top1_agreement']:.3f}",
          "≥ 0.95, finite", f["fp16_finite"] and f["top1_agreement"] >= 0.95,
          f"{f['positions']} positions, max relative logit difference {f['max_rel_logit_diff']:.1e}")
    for key, M in R["models"].items():
        lab = M["label"].split(" ")[0]
        p = M["plumbing"]
        check(f"{lab}: an exact copy decodes exactly like the exact cache", p["copy_equals_exact"], True, p["copy_equals_exact"])
        check(f"{lab}: mean removal, quantize after prefill = quantized prefill",
              f"max |Δ| {p['centered_direct_vs_from_exact_maxdiff']:.1e}, μ equal {p['centers_equal']}", "0, True",
              p["centered_direct_vs_from_exact_maxdiff"] == 0.0 and p["centers_equal"])
        for name, t in M["theory"].items():
            check(f"{lab}: real K/V error = theory (Thm 1 per part; on x − μ if centred), {name}", f"{t['mean_ratio']:.4f}",
                  f"1 ± {t['allowed']:.3f}", abs(t["mean_ratio"] - 1) <= t["allowed"],
                  f"{t['n']} (layer, kind) rotations; range {t['min']:.3f}–{t['max']:.3f}")
        if M["prompt"]["thinking_disabled"] is not None:
            check(f"{lab}: prompt in non-thinking mode (empty <think></think> block)", M["prompt"]["thinking_disabled"], True,
                  M["prompt"]["thinking_disabled"])
        expected = len(M["lengths"]) * len(R["depths"]) * len(R["configs"])
        have = len({(r["length"], r["depth"], r["config"]) for r in M["niah"]})
        check(f"{lab}: Needle-In-A-Haystack grid complete", f"{have}/{expected}", f"{expected}", have == expected)
    g = R["regression"]
    if g["available"]:
        check("Qwen2.5-3B: same answers as Stage 8a where the grids overlap", f"{g['identical']}/{g['shared']}",
              "≥ 95% identical", g["shared"] > 0 and g["fraction"] >= 0.95, ", ".join(g["configs"]))
    else:
        check("Qwen2.5-3B: same answers as Stage 8a where the grids overlap", "not compared", "Stage 8a answers",
              True, f"{g['path']} not found in this folder")
    bad = [n for n, b in R["bits"].items() if abs(b["per_coordinate_index"] - EXPECTED_BITS[n]) > 1e-9]
    bad += [n for n, cb in R["center_bits"].items()
            if cb != {k: (16 * HEAD_DIM if ("Kc" in n and k == "keys") or ("Vc" in n and k == "values") else 0)
                      for k in ("keys", "values")}]
    check("bits per coordinate (index) and one-off mean storage as configured", "ok" if not bad else ", ".join(bad), "ok", not bad)
    return checks


# ---------------------------------------------------------------------------------- figures
def _klabel(L: int) -> str:
    return f"{L // 1000}k" if L >= 1000 and L % 1000 == 0 else str(L)


def make_figures(R: dict) -> list:
    os.makedirs(FIGS, exist_ok=True)
    tag = "  ·  SYNTHETIC tiny random models" if R["synthetic"] else ""
    paths = []
    # 1 — offset share per layer
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, (key, M) in zip(axes, R["models"].items()):
        g = geometry_summary(M["geometry"])
        for c, kind in enumerate(("keys", "values")):
            ax.plot(range(len(g[kind]["per_layer"])), g[kind]["per_layer"], color=SERIES[c], marker="o", ms=3.5, lw=1.6,
                    label=f"{kind} (median {g[kind]['median']:.2f})")
        style(ax, M["label"], "layer", "ρ = ‖mean‖² / mean ‖x‖²" if key == PRIMARY else None)
        ax.set_ylim(0, 1.02)
        ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    fig.suptitle("Share of each cached key/value's energy that is common to every token (ρ; SPEC D5)" + tag,
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    paths.append(os.path.join(FIGS, "stage8a2_offsets.png")); fig.savefig(paths[-1], dpi=110); plt.close(fig)

    # 2 — recall per configuration, both models
    cfgs = R["configs"]
    fig, ax = plt.subplots(figsize=(9.5, 0.42 * len(cfgs) + 1.9))
    y = np.arange(len(cfgs))
    h = 0.38
    for c, (key, M) in enumerate(R["models"].items()):
        vals = [recall(M["niah"], n) for n in cfgs]
        ax.barh(y + (c - 0.5) * h, vals, height=h - 0.04, color=SERIES[c], label=M["label"])
        for yi, v in zip(y, vals):
            ax.text(v + 0.01, yi + (c - 0.5) * h, f"{v:.2f}", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(y); ax.set_yticklabels(cfgs, fontsize=9); ax.invert_yaxis()
    ax.set_xlim(0, 1.1)
    style(ax, "Needle-In-A-Haystack: mean ROUGE-1 recall over the grid" + tag, "recall (1 = needle always found)")
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    fig.tight_layout()
    paths.append(os.path.join(FIGS, "stage8a2_recall.png")); fig.savefig(paths[-1], dpi=110); plt.close(fig)

    # 3 — heatmaps (depth × length) per model and configuration
    cols = 5
    rows_per = math.ceil(len(cfgs) / cols)
    nm = len(R["models"])
    fig, axes = plt.subplots(rows_per * nm, cols, figsize=(3.0 * cols, 2.5 * rows_per * nm), squeeze=False)
    P = R["depths"]
    im = None
    for m, (key, M) in enumerate(R["models"].items()):
        L = M["lengths"]
        for k, n in enumerate(cfgs):
            ax = axes[m * rows_per + k // cols][k % cols]
            grid = np.full((len(P), len(L)), np.nan)
            for r in M["niah"]:
                if r["config"] == n:
                    grid[P.index(r["depth"]), L.index(r["length"])] = r["recall"]
            im = ax.imshow(grid, cmap="Blues", vmin=0, vmax=1, aspect="auto")
            ax.set_xticks(range(len(L))); ax.set_xticklabels([_klabel(x) for x in L], fontsize=7)
            ax.set_yticks(range(len(P))); ax.set_yticklabels([f"{x}%" for x in P], fontsize=7)
            ax.set_title(f"{M['label'].split(' ')[0]} · {n}\nmean {recall(M['niah'], n):.3f}", fontsize=8, color=INK)
            for s in ax.spines.values():
                s.set_visible(False)
        for k in range(len(cfgs), rows_per * cols):
            axes[m * rows_per + k // cols][k % cols].axis("off")
    fig.suptitle("Needle-In-A-Haystack recall (x: context length, y: needle depth; darker = better)" + tag,
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 0.94, 1))
    cax = fig.add_axes([0.955, 0.25, 0.01, 0.5])
    fig.colorbar(im, cax=cax).set_label("ROUGE-1 recall of the needle", color=INK2)
    paths.append(os.path.join(FIGS, "stage8a2_heatmaps.png")); fig.savefig(paths[-1], dpi=100); plt.close(fig)
    return paths


# ---------------------------------------------------------------------------------- report
def print_report(report: dict) -> None:
    R, env = report["run"], report["environment"]
    print(f"\nStage 8a2 diagnosis on {report['device']}  ({R['seconds']} s)"
          + ("  — SYNTHETIC tiny random models: pipeline check only, not a result" if R["synthetic"] else ""))
    print(f"torch {env['torch']} · GPU: {env.get('gpu', 'none')} · transformers {report['transformers']}")
    summary = os.path.join(RESULTS, "last_test_summary.txt")
    if os.path.exists(summary):
        print("Tests:", open(summary).read().strip())
    for key, M in R["models"].items():
        print(f"Model: {M['id']} @ {M['revision']}  — {M['label']}, lengths {[_klabel(x) for x in M['lengths']]}")
    print(f"Haystack: {R['haystack'].get('source')} · sha256 {str(R['haystack'].get('sha256'))[:12]}")
    print(f"Depths {R['depths']}, ≤ {R['max_new_tokens']} new tokens\n")
    w = max(len(c["check"]) for c in report["checks"])
    for c in report["checks"]:
        note = f"  ({c['note']})" if c["note"] else ""
        print(f"[{'PASS' if c['pass'] else 'FAIL'}] {c['check']:<{w}}  ours={c['ours']}  expected={c['expected']}{note}")

    print("\n1 · Offset shared by every token (ρ = ‖mean‖² / mean‖x‖², per layer, pooled over KV heads; SPEC D5)")
    print(f"  {'model':<22} {'keys: median':>13} {'max (layer)':>13} {'layer 0':>8}   {'values: median':>15} {'max (layer)':>13}")
    for key, M in R["models"].items():
        g = geometry_summary(M["geometry"])
        print(f"  {M['label']:<22} {g['keys']['median']:>13.3f} {g['keys']['max']:>8.3f} ({g['keys']['argmax']:>2}) "
              f"{g['keys']['layer0']:>8.3f}   {g['values']['median']:>15.3f} {g['values']['max']:>8.3f} ({g['values']['argmax']:>2})")
    from turboquant import codebook as cb
    D4 = cb.solve_codebook(HEAD_DIM, 4).unit_mse
    print(f"\n  4-bit error ÷ the energy that differs between tokens, Σ‖x − x̃‖² / Σ‖x − μ‖² "
          f"(no offset → D = {D4:.4f}; offset → D/(1 − ρ)):")
    print(f"  {'model':<22} {'keys plain':>11} {'keys centred':>13} {'values plain':>13} {'values centred':>15}")
    for key, M in R["models"].items():
        A = M["amplification"]
        p, c = A["4b K mse/V mse"], A["4b KcVc"]
        print(f"  {M['label']:<22} {p['keys']['vs_varying']:>11.4f} {c['keys']['vs_varying']:>13.4f} "
              f"{p['values']['vs_varying']:>13.4f} {c['values']['vs_varying']:>15.4f}"
              f"   (keys ×{p['keys']['vs_varying'] / D4:.1f} of D)")

    print("\n2 · Needle-In-A-Haystack — mean ROUGE-1 recall over the grid (c = mean removal, extension A28)")
    names = list(R["models"])
    print(f"  {'configuration':<22} {'bits/coord':>10} " + " ".join(f"{R['models'][k]['label'].split(' ')[0]:>11}" for k in names))
    for n in R["configs"]:
        print(f"  {n:<22} {R['bits'][n]['per_coordinate_index']:>10.2f} "
              + " ".join(f"{recall(R['models'][k]['niah'], n):>11.3f}" for k in names))
    for key, M in R["models"].items():
        print(f"\n  {M['label']} — recall by context length")
        print(f"  {'configuration':<22} " + " ".join(f"{_klabel(L):>6}" for L in M["lengths"]))
        for n in R["configs"]:
            print(f"  {n:<22} " + " ".join(f"{recall(M['niah'], n, L):>6.3f}" for L in M["lengths"]))

    print("\n3 · Predictions fixed before this run (ASSUMPTIONS A29) — findings, not gate checks")
    preds = report["predictions"]
    for p in preds:
        print(f"  [{'SUPPORTED' if p['supported'] else 'NOT SUPPORTED'}] {p['name']}: {p['claim']}\n      {p['evidence']}")
    if all(p["supported"] for p in preds):
        print("  → Diagnosis confirmed: Stage 8a's failure comes from Qwen2.5's key offset, not from the TurboQuant code;"
              "\n    on a model without the offset the paper's method works unchanged.")
    else:
        print("  → Not all predictions hold: the offset alone does not explain Stage 8a (see which ones failed).")
    g = R["regression"]
    if g["available"]:
        print(f"\nStage 8a answers reproduced: {g['identical']}/{g['shared']} identical ({', '.join(g['configs'])})")
    for key, M in R["models"].items():
        if "peak_memory_gb" in M:
            print(f"Peak GPU memory, {M['label']}: {M['peak_memory_gb']} GB")
    print("\nALL CHECKS PASS" if report["all_pass"] else "\nSOME CHECKS FAILED — do not proceed")


def main(argv=None):
    import transformers

    argv = sys.argv[1:] if argv is None else argv
    os.makedirs(RESULTS, exist_ok=True)
    R = run(synthetic="--synthetic" in argv)
    report = {"stage": "8a2", "environment": tq.environment_report(), "device": str(tq.default_device()),
              "transformers": transformers.__version__, "run": R}
    report["checks"] = build_checks(R)
    report["all_pass"] = all(c["pass"] for c in report["checks"])
    report["predictions"] = predictions(R)
    report["figures"] = make_figures(R)
    with open(os.path.join(RESULTS, "stage8a2_report.json"), "w") as f:
        json.dump(report, f, indent=1, default=float)
    print_report(report)
    return report


if __name__ == "__main__":
    main()
