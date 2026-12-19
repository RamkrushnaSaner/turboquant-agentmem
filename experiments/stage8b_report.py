"""Stage 8b — §4.2 and §4.3 on a small model without key bias: Needle-In-A-Haystack and LongBench-E (Table 1).

Model (ASSUMPTIONS L6), chosen with the environment variable TQ_MODEL: "llama-3.2-3b" (default; the paper's family,
needs Meta's licence and an HF token) or "smollm3-3b" (no licence step).
Settings profile (TQ_PROFILE; A32): "l4" (default) — bf16, the model's native precision, needle prompts up to 48k
tokens, on a GPU with native bf16 (Colab L4); "t4" — fp16 (after the fp16 = fp32 check, ASSUMPTIONS L4), needle
prompts up to 32k tokens, on a 15 GB T4. Everything else is the same in both.

0. (t4) fp16 = fp32 on short prompts.  1. One 8k-token needle prompt: the offset share ρ of the cached keys/values per
layer (SPEC D5), plumbing and theory.  2. Needle-In-A-Haystack: Fu et al.'s 10 depths; the paper's settings for the
three (K, V) variant pairs (A15 selects one), 4-bit, and the mean-removal extension (A28; "c", TurboQuant_mse).
3. LongBench-E (A30): 30 examples per task, seeded and length-stratified; full cache, the paper's 2.25 / 2.5 / 3.5-bit
settings with the A15 pair, and 2.5 / 3.5 bits with mean removal (A31).  4. Criteria G1 (the paper's method) and G1c
(with mean removal), fixed before the run (ROADMAP) — findings, not gates.

    python -m experiments.stage8b_report              # real model on the GPU
    python -m experiments.stage8b_report --synthetic  # offline pipeline check with tiny random models (NOT a result)
    python -m experiments.stage8b_report --status     # what is done so far (reads the saved files only)

Recovery: every answer is appended to results/stage8b[_t4]/*.jsonl the moment it exists, finished steps are kept in
state_<model>.json; a new run continues where the last one stopped and repeats nothing (experiments/checkpoint.py).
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
from . import longbench as lb
from .checkpoint import RunLock, read_json, read_jsonl, write_json_atomic
from .niah import _chat, eos_ids, run_niah
from .plotting import INK, INK2, SERIES, plt, style

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
FIGS = os.path.join(RESULTS, "figures")
HEAD_DIM = 128
MODELS = {
    "llama-3.2-3b": {"id": "meta-llama/Llama-3.2-3B-Instruct", "revision": "0cb88a4f764b7a12671c53f0838cd831a0843b95",
                     "chat": {"date_string": "26 Jul 2024"}, "label": "Llama-3.2-3B-Instruct", "gated": True,
                     "prompt_must": ("Today Date: 26 Jul 2024",),
                     "prompt_end": "<|start_header_id|>assistant<|end_header_id|>\n\n"},
    "smollm3-3b": {"id": "HuggingFaceTB/SmolLM3-3B", "revision": "a07cc9a04f16550a088caea529712d1d335b0ac1",
                   "chat": {"enable_thinking": False}, "label": "SmolLM3-3B", "gated": False,
                   "prompt_must": ("/no_think", "<think>"), "prompt_end": "</think>"},
}
LENGTHS = (4000, 8000, 16000, 24000, 32000, 40000, 48000)
PROFILES = {
    "l4": {"dtype": "bfloat16", "lengths": LENGTHS, "suffix": "", "gpu": "L4", "units_per_hour": 1.71,
           "label": "L4 settings (bf16, needle prompts to 48k)"},
    "t4": {"dtype": "float16", "lengths": LENGTHS[:5], "suffix": "_t4", "gpu": "T4", "units_per_hour": 1.19,
           "label": "T4 settings (fp16, needle prompts to 32k)", "min_gpu_gib": 14.0},
}
FP16_PROMPTS = ["What is the capital of France?", "Explain in one sentence what a hash table is.",
                "Write the first five prime numbers.", "Translate 'good morning' into Spanish.", "What does GPU stand for?"]
PRIOR_S = {"l4": {"niah": 4.0, "longbench": 8.0}, "t4": {"niah": 5.0, "longbench": 10.0}}   # s per answer, before data
PAPER = (("2.5b 64/64", (2, 64, 3)), ("2.25b 32/96", (2, 32, 3)), ("3.5b 64/64", (3, 64, 4)))
PAIRS = (("mse", "mse"), ("prod", "mse"), ("prod", "prod"))
EXT = ("3.5b 64/64 KcVc", "2.5b 64/64 KcVc")
# Colab units per hour (PROFILES): L4 1.71, T4 1.19 — March 2026 (mccormickml.com); estimates only
PAPER_TABLE1 = {"Full Cache": 50.06, "TurboQuant 3.5": 50.06, "TurboQuant 2.5": 49.44}   # Llama-3.1-8B-Instruct
NEEDLE_MARGIN, LB_MARGIN_35, LB_MARGIN_25 = 0.05, 1.0, 2.0                               # G1 / G1c (ROADMAP)


def S(b, v="mse", n=0, bo=None, c=False):
    return KVQuantSpec(bits=b, variant=v, n_outlier=n, bits_outlier=bo, center=c)


def niah_configs() -> list:
    out = [KVCacheConfig(None, None, name="full"), KVCacheConfig(S(4), S(4), name="4b K mse/V mse")]
    for k, v in PAIRS:
        for label, (b, n, bo) in PAPER:
            out.append(KVCacheConfig(S(b, k, n, bo), S(b, v, n, bo), name=f"{label} K{k}/V{v}"))
    out += [KVCacheConfig(S(3, "mse", 64, 4, True), S(3, "mse", 64, 4, True), name=EXT[0]),
            KVCacheConfig(S(2, "mse", 64, 3, True), S(2, "mse", 64, 3, True), name=EXT[1])]
    return out


def a15_select(rows: list) -> dict:
    """A15: the (K, V) pair with the best mean needle recall over the paper's three settings."""
    means = {}
    for k, v in PAIRS:
        names = [f"{label} K{k}/V{v}" for label, _ in PAPER]
        vals = [r["recall"] for r in rows if r["config"] in names]
        means[f"{k}/{v}"] = float(np.mean(vals)) if vals else float("nan")
    best = max(means, key=lambda p: (means[p], p == "mse/mse"))           # tie → mse/mse
    return {"pair": best, "means": means}


def longbench_configs(pair: str) -> list:
    k, v = pair.split("/")
    by = {c.name: c for c in niah_configs()}
    return [by["full"]] + [by[f"{label} K{k}/V{v}"] for label, _ in PAPER] + [by[EXT[0]], by[EXT[1]]]


def code_version() -> str:
    h = hashlib.sha256()
    for rel in ("turboquant/kvcache.py", "experiments/llm.py", "experiments/niah.py", "experiments/longbench.py",
                "turboquant/quant_mse.py", "turboquant/quant_prod.py", "turboquant/qjl.py",
                "experiments/longbench_official/metrics.py", "experiments/longbench_official/eval.py",
                "experiments/longbench_official/dataset2prompt.json", "experiments/longbench_official/dataset2maxlen.json"):
        with open(os.path.join(ROOT, rel), "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


OFFICIAL_SHA = {"metrics.py": "e22e2a2662e0f7e683137fa3541f64edb6a801e9138d16d2f3459a6ab9941323",
                "eval.py": "1a3acfc25d9b053e9bb75c479f7e385d0cb9989f0f7115346b7d632655967721",
                "pred.py": "fdbb0ab2bb68c822fc35126ac050ec60110396bd14fb6d27bed1969f6361835c",
                "dataset2prompt.json": "56d22ad4f382169c2b8a11ff4c982a4a1bea096c8152b0f0b85b64686b157c30",
                "dataset2maxlen.json": "72966b3c0933e214591637fb085798c5e687ebff4ddaab5d99bbc31120532022",
                "model2maxlen.json": "2405c0b85b215a504fb6a8f69c4982db7e2be2d53d177c69891cdcf0fe78f3ce"}


def official_files_check() -> dict:
    """SHA-256 of each vendored LongBench file = the file at the pinned commit (byte for byte)."""
    out = {}
    for f, sha in OFFICIAL_SHA.items():
        with open(os.path.join(lb.OFFICIAL, f), "rb") as fh:
            out[f] = hashlib.sha256(fh.read()).hexdigest() == sha
    return out


def native_bf16() -> bool:
    """bf16 in hardware (Ampere or newer). torch.cuda.is_bf16_supported() also says True on a T4, where bf16 is
    only emulated, so the compute capability is checked instead."""
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


def _free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def settings() -> tuple:
    """(model key, profile) from TQ_MODEL / TQ_PROFILE, validated."""
    key = os.environ.get("TQ_MODEL", "llama-3.2-3b")
    if key not in MODELS:
        raise ValueError(f"TQ_MODEL must be one of {sorted(MODELS)}")
    profile = os.environ.get("TQ_PROFILE", "l4")
    if profile not in PROFILES:
        raise ValueError(f"TQ_PROFILE must be one of {sorted(PROFILES)}")
    return key, profile


def paths(key: str, profile: str, synthetic: bool = False) -> dict:
    sfx = PROFILES[profile]["suffix"]
    d = os.path.join(RESULTS, f"stage8b{sfx}")
    tag = f"{key}{'_synthetic' if synthetic else ''}"
    return {"dir": d, "niah": os.path.join(d, f"niah_{tag}.jsonl"), "longbench": os.path.join(d, f"longbench_{tag}.jsonl"),
            "state": os.path.join(d, f"state_{tag}.json"), "report": os.path.join(RESULTS, f"stage8b{sfx}_report.json"),
            "fig": f"stage8b{sfx}", "csv": os.path.join(RESULTS, f"stage8b{sfx}")}


def run_version(key: str, profile: str, synthetic: bool) -> str:
    """Code fingerprint + dtype + model revision: answers are reused only under exactly this version."""
    dt = PROFILES[profile]["dtype"]
    return code_version() + f"-{dt}" + ("" if synthetic else "-" + MODELS[key]["revision"][:8])


def saved_answers(key: str | None = None, profile: str | None = None, synthetic: bool = False) -> int:
    """Answers saved under the current version (needle + LongBench) — the supervisor's progress measure."""
    if key is None or profile is None:
        key, profile = settings()
    P, v = paths(key, profile, synthetic), run_version(key, profile, synthetic)
    n = len(read_jsonl(P["niah"], key=lambda r: (r["length"], r["depth"], r["config"]),
                       keep=lambda r: r.get("version") == v)[0])
    return n + len(read_jsonl(P["longbench"], key=lambda r: (r["task"], r["id"], r["config"]),
                              keep=lambda r: r.get("version") == v)[0])


def progress_count(key: str | None = None, profile: str | None = None, synthetic: bool = False) -> int:
    """Saved answers + finished steps under the current version — what the supervisor watches between attempts."""
    if key is None or profile is None:
        key, profile = settings()
    st = read_json(paths(key, profile, synthetic)["state"], {}) or {}
    steps = len(st.get("steps", {})) if st.get("version") == run_version(key, profile, synthetic) else 0
    return saved_answers(key, profile, synthetic) + steps


def model_seconds(niah_rows: list, lb_rows: list) -> dict:
    """GPU time spent on saved answers, across sessions: each prompt's prefill once, plus every decode."""
    n_pre = {(r["length"], r["depth"]): r.get("prefill_s", 0) for r in niah_rows}
    l_pre = {(r["task"], r["id"]): r.get("prefill_s", 0) for r in lb_rows}
    return {"niah": sum(n_pre.values()) + sum(r.get("decode_s", 0) for r in niah_rows),
            "longbench": sum(l_pre.values()) + sum(r.get("decode_s", 0) for r in lb_rows)}


def status(key: str | None = None, profile: str | None = None, synthetic: bool = False) -> dict:
    """What is finished, from the saved files only (no GPU, no model)."""
    if key is None or profile is None:
        key, profile = settings()
    P, v, prof = paths(key, profile, synthetic), run_version(key, profile, synthetic), PROFILES[profile]
    lengths = (512, 1024) if synthetic else prof["lengths"]
    n_depth = 3 if synthetic else len(niah.DEPTHS)
    n_total = len(lengths) * n_depth * len(niah_configs())
    nrows = read_jsonl(P["niah"], key=lambda r: (r["length"], r["depth"], r["config"]),
                       keep=lambda r: r.get("version") == v)[0]
    lrows = read_jsonl(P["longbench"], key=lambda r: (r["task"], r["id"], r["config"]),
                       keep=lambda r: r.get("version") == v)[0]
    st = read_json(P["state"], {}) or {}
    steps = st.get("steps", {}) if st.get("version") == v else {}
    sample = steps.get("longbench_sample")
    l_total = (sum(len(x) for x in sample.values()) if sample else 13 * 30) * len(longbench_configs("mse/mse"))
    sec = model_seconds(nrows, lrows)
    per = {k: (sec[k] / len(rr) if rr else PRIOR_S[profile][k]) for k, rr in (("niah", nrows), ("longbench", lrows))}
    left = per["niah"] * max(0, n_total - len(nrows)) + per["longbench"] * max(0, l_total - len(lrows))
    report = read_json(P["report"], {}) or {}
    report_done = report.get("run", {}).get("version") == v
    return {"model": MODELS[key]["label"], "profile": prof["label"], "version": v,
            "steps": {"fp16_check": ("done" if "fp16_check" in steps else "to do") if profile == "t4" else "not needed",
                      "prompt_checks": "done" if "prompt_checks" in steps else "to do",
                      "niah": (len(nrows), n_total), "a15": steps.get("a15", {}).get("pair"),
                      "longbench": (len(lrows), l_total),
                      "report": ("ALL CHECKS PASS" if report.get("all_pass") else "SOME CHECKS FAILED") if report_done else "to do"},
            "hours_done": (sec["niah"] + sec["longbench"]) / 3600, "hours_left": left / 3600,
            "units_per_hour": prof["units_per_hour"], "measured": {k: bool(r) for k, r in (("niah", nrows), ("longbench", lrows))},
            "sessions": len(st.get("sessions", [])) if st.get("version") == v else 0}


def print_status(st: dict | None = None) -> None:
    st = status() if st is None else st
    s, u = st["steps"], st["units_per_hour"]
    print(f"Stage 8b — {st['model']} · {st['profile']} · version {st['version']}")
    rows = [("0", "fp16 = fp32 check (T4 only)", s["fp16_check"]),
            ("1", "checks on one 8k-token prompt", s["prompt_checks"]),
            ("2", "Needle-In-A-Haystack", f"{s['niah'][0]} / {s['niah'][1]} answers"
             + ("  ✓" if s["niah"][0] >= s["niah"][1] else "")),
            ("3", "A15: (K, V) pair for LongBench-E", s["a15"] or "after step 2"),
            ("4", "LongBench-E", f"{s['longbench'][0]} / {s['longbench'][1]} answers"
             + ("  ✓" if s["longbench"][0] >= s["longbench"][1] else "")),
            ("5", "report and figures", s["report"])]
    for n, name, val in rows:
        print(f"  {n}  {name:<36} {val}")
    est = "" if all(st["measured"].values()) else " (partly a prior estimate until answers are measured)"
    print(f"  GPU time on saved answers: {st['hours_done']:.1f} h ≈ {st['hours_done'] * u:.1f} units · "
          f"left: ≈ {st['hours_left']:.1f} h ≈ {st['hours_left'] * u:.1f} units{est}")


# ---------------------------------------------------------------------------------- one prompt: checks
def prompt_checks(model, tok, hay, length, chat, must, end, max_new) -> dict:
    by = {c.name: c for c in niah_configs()}
    dev = next(model.parameters()).device
    eos = eos_ids(model, tok)
    ids = _chat(tok, niah.build_messages(niah.build_context(tok, hay, length, 50)), dev, **chat)
    text = tok.decode(ids[0].tolist(), skip_special_tokens=False)
    fmt = None if must is None else (all(m in text for m in must) and text.rstrip().endswith(end.rstrip()))
    exact, first = llm.prefill(model, ids)
    out = {"prompt": {"tokens": int(ids.shape[1]), "tail": text[-60:], "format_ok": fmt},
           "geometry": kvdiag.cache_geometry(exact)}
    a = llm.decode(model, llm.copy_cache(exact), first, max_new, eos)
    cfg = by[EXT[0]]
    direct = TurboQuantKVCache.create(cfg)
    with torch.no_grad():
        model(input_ids=ids, cache=direct, use_cache=True, logits_to_keep=1)
    frm = TurboQuantKVCache.from_exact(exact, cfg)
    diff = max(max((x.keys.float() - y.keys.float()).abs().max().item(), (x.values.float() - y.values.float()).abs().max().item())
               for x, y in zip(direct.layers, frm.layers))
    same_mu = direct.centers.keys() == frm.centers.keys() and all(torch.equal(direct.centers[k], frm.centers[k]) for k in frm.centers)
    del direct, frm
    out["theory"] = {}
    for n in ("3.5b 64/64 Kmse/Vmse", EXT[0]):
        t = kvdiag.theory_check(exact, by[n])
        t.pop("detail")
        out["theory"][n] = t
    out["amplification"] = {}
    for n, cfg4 in (("4b", by["4b K mse/V mse"]), ("4b KcVc", KVCacheConfig(S(4, c=True), S(4, c=True), name="4b KcVc"))):
        q = TurboQuantKVCache.from_exact(exact, cfg4)
        out["amplification"][n] = {kind: kvdiag.relative_error(exact, q, kind) for kind in ("keys", "values")}
        del q
    b = llm.decode(model, exact, first, max_new, eos)
    out["plumbing"] = {"copy_equals_exact": a == b, "centered_direct_vs_from_exact_maxdiff": diff, "centers_equal": bool(same_mu)}
    del exact
    _free()
    return out


def require_format(pc: dict, label: str) -> None:
    """Fail fast, before hours of answers in the wrong prompt format (wrong date, a thinking block, …)."""
    if pc["prompt"]["format_ok"] is False:
        raise RuntimeError(f"{label}: the chat prompt is not in the expected format (ends with "
                           f"{pc['prompt']['tail']!r}) — stopping before the needle test")


# ---------------------------------------------------------------------------------- synthetic data
def synthetic_longbench(n_per_bucket: int = 1) -> dict:
    """Tiny fake LongBench-E examples (all 13 tasks, every length bucket) for the offline pipeline check."""
    rng = np.random.default_rng(0)
    words = "alpha beta gamma delta paragraph code report news dialogue question answer".split()
    data = {}
    for t in lb.TASKS:
        rows = []
        for i, length in enumerate([1000, 2000, 5000, 6000, 9000, 12000] * n_per_bucket):
            n = 40 + 30 * (i % 6)
            ctx = " ".join(rng.choice(words, n)) + f" Paragraph {i % 5 + 1}."
            ans = {"trec": ["Location"], "passage_retrieval_en": [f"Paragraph {i % 5 + 1}"], "passage_count": [str(i % 7 + 1)],
                   "lcc": ["return x + 1"], "repobench-p": ["y = f(x)"]}.get(t, [str(rng.choice(words))])
            rows.append({"input": f"question {i} about {t}?", "context": ctx, "answers": ans, "length": length,
                         "all_classes": ["Location", "Number", "Person"] if t == "trec" else None, "_id": f"{t}-{i:03d}",
                         "dataset": f"{t}_e", "language": "en"})
        data[t] = lb.sample(rows, t, per_bucket=n_per_bucket)
    return data


# ---------------------------------------------------------------------------------- run
def _gpu_ok(profile: str) -> str:
    """The GPU this profile needs is present; returns its name."""
    if profile == "l4":
        if not native_bf16():
            raise RuntimeError("The L4 settings run the model in bfloat16, its native precision: choose a GPU with "
                               "native bf16, compute capability ≥ 8.0 (Colab: Runtime → Change runtime type → L4). "
                               "A T4 only emulates bf16: slow, and 15 GB is too little for the 48k-token prompts — "
                               "use the T4 notebook (TQ_PROFILE = 't4') there.")
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("No GPU: Runtime → Change runtime type → T4 GPU.")
        gib = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        if gib < PROFILES[profile]["min_gpu_gib"]:
            raise RuntimeError(f"The T4 settings need a GPU with ≥ {PROFILES[profile]['min_gpu_gib']} GiB; this one "
                               f"has {gib:.1f} GiB.")
    return torch.cuda.get_device_name(0)


def _load(M: dict, dtype, device):
    try:
        return llm.load_model(M["id"], M["revision"], dtype=dtype, device=device)
    except Exception as e:                                         # noqa: BLE001 — explain the usual cause
        if M["gated"]:
            raise RuntimeError(f"Could not load {M['id']} ({type(e).__name__}: {e}). It is gated: accept Meta's licence "
                               "on its Hugging Face page, add a Read token as the Colab secret HF_TOKEN and re-run "
                               "the token cell — or set TQ_MODEL = 'smollm3-3b'.") from e
        raise


def run(synthetic: bool, log=print) -> dict:
    key, profile = settings()
    with RunLock(f"tq_stage8b_{os.getuid() if hasattr(os, 'getuid') else 0}"):
        return _run(key, profile, synthetic, log)


def _run(key: str, profile: str, synthetic: bool, log) -> dict:
    M, prof = MODELS[key], PROFILES[profile]
    dtype = getattr(torch, prof["dtype"])
    device = tq.default_device()
    P = paths(key, profile, synthetic)
    os.makedirs(P["dir"], exist_ok=True)
    version = run_version(key, profile, synthetic)
    t0 = time.time()
    R = {"synthetic": synthetic, "model_key": key, "label": M["label"], "profile": profile,
         "profile_label": prof["label"], "id": "tiny random stand-in" if synthetic else M["id"],
         "revision": None if synthetic else M["revision"], "version": version}
    gpu = None if synthetic else _gpu_ok(profile)

    # -- saved state: finished steps are reused only under exactly this version
    st = read_json(P["state"], {}) or {}
    if st.get("version") != version:
        if st:
            log(f"Saved steps are from another code version ({st.get('version')}): steps 0–1 are redone; saved "
                f"answers of other versions are not reused (needle answers only after a 3-answer identity check).")
        st = {"version": version, "model": M["id"], "revision": M["revision"], "profile": profile, "steps": {},
              "sessions": []}
    st["sessions"].append({"start": time.strftime("%Y-%m-%d %H:%M:%S"), "gpu": gpu, "synthetic": synthetic})
    save = lambda: write_json_atomic(P["state"], st, indent=1, default=float)
    save()
    steps = st["steps"]

    # -- step 0 (T4 settings): fp16 = fp32 on short prompts (ASSUMPTIONS L4), before the long run in fp16
    if profile == "t4":
        if "fp16_check" not in steps:
            log("Step 0 · fp16 = fp32 check on short prompts (ASSUMPTIONS L4) …")
            if synthetic:
                from .standins import ByteTokenizer, tiny_llama, tiny_smollm3
                mk = tiny_llama if key == "llama-3.2-3b" else tiny_smollm3
                steps["fp16_check"] = llm.fp16_vs_fp32(lambda dt: mk(dtype=dt).to(device), ByteTokenizer(),
                                                       FP16_PROMPTS, device, log=log)
            else:
                from transformers import AutoTokenizer
                tk = AutoTokenizer.from_pretrained(M["id"], revision=M["revision"])
                steps["fp16_check"] = llm.fp16_vs_fp32(lambda dt: llm._from_pretrained(M["id"], M["revision"], dt, device),
                                                       tk, FP16_PROMPTS, device, chat_kwargs=M["chat"], log=log)
            save()
        else:
            log("Step 0 · fp16 = fp32 check: done in an earlier session (kept).")
        R["fp16_check"] = steps["fp16_check"]
        f = R["fp16_check"]
        if not f["fp16_finite"]:
            raise FloatingPointError("fp16 gives non-finite logits for this model: run the L4 notebook instead.")

    # -- model and data
    if synthetic:
        from .standins import ByteTokenizer, tiny_llama, tiny_smollm3
        tok = ByteTokenizer()
        model = (tiny_llama if key == "llama-3.2-3b" else tiny_smollm3)(dtype=dtype).to(device)
        hay = " ".join(f"Sentence number {i} talks about essays and startups." for i in range(400))
        R["haystack"] = {"sha256": "synthetic", "source": "SYNTHETIC"}
        lengths, depths, max_new, check_len = (512, 1024), (0, 50, 100), 8, 1024
        chat, must, end = {}, None, None
        data, R["longbench_data"] = synthetic_longbench(1), {"sha256": "synthetic", "revision": None}
        max_length, gen_cap = 600, 4
        offload = True if profile == "t4" else "auto"     # the synthetic T4 check runs the CPU-RAM path every time
    else:
        log(f"Loading {M['id']} @ {M['revision'][:8]} in {prof['dtype']} …")
        model, tok = _load(M, dtype, device)
        cache_dir = os.environ.get("TQ_DATA_DIR", os.path.join(ROOT, "data_cache"))
        h = niah.load_haystack(cache_dir, log=log)
        hay = h["text"]
        R["haystack"] = {k: v for k, v in h.items() if k != "text"}
        lengths, depths, max_new, check_len = prof["lengths"], niah.DEPTHS, niah.MAX_NEW_TOKENS, 8000
        chat, must, end = M["chat"], M["prompt_must"], M["prompt_end"]
        info = lb.download(cache_dir, log=log)
        R["longbench_data"] = {"sha256": info["sha256"], "revision": info["revision"]}
        data = {t: lb.sample(lb.load_task(info["path"], t), t) for t in lb.TASKS}
        max_length, gen_cap = lb.MAX_LENGTH, None
        offload = "auto"
    R["dtype"] = str(next(model.parameters()).dtype)
    R["gpu"] = gpu
    R["longbench_sample"] = {t: [ex["_id"] for ex in data[t]] for t in data}
    if steps.get("longbench_sample") not in (None, R["longbench_sample"]):
        raise RuntimeError("The LongBench-E sample differs from the saved one (data changed?) — stopping so that "
                           "answers to two different samples are never mixed.")
    steps["longbench_sample"] = R["longbench_sample"]
    save()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # -- step 1: one prompt — format, plumbing, theory, geometry
    if "prompt_checks" not in steps:
        log(f"Step 1 · {M['label']}: checks on one {check_len}-token needle prompt …")
        steps["prompt_checks"] = prompt_checks(model, tok, hay, check_len, chat, must, end, max_new)
        require_format(steps["prompt_checks"], M["label"])
        save()
    else:
        log("Step 1 · checks on one prompt: done in an earlier session (kept).")
        require_format(steps["prompt_checks"], M["label"])
    R["checks_prompt"] = steps["prompt_checks"]

    # -- step 2: needle test
    ncfg = niah_configs()
    log(f"Step 2 · Needle-In-A-Haystack: {len(lengths)} lengths × {len(depths)} depths × {len(ncfg)} configurations")
    R["niah"] = run_niah(model, tok, hay, ncfg, lengths, depths, P["niah"], version, max_new, log=log,
                         chat_kwargs=chat, offload=offload)

    # -- step 3: A15
    R["a15"] = a15_select(R["niah"])
    steps["a15"] = R["a15"]
    save()
    lcfg = longbench_configs(R["a15"]["pair"])
    log(f"Step 3 · A15: (K, V) = {R['a15']['pair']} (mean needle recall {R['a15']['means']})")

    # -- step 4: LongBench-E
    log("Step 4 · LongBench-E")
    R["longbench"] = lb.run_longbench(model, tok, data, lcfg, P["longbench"], version, max_length=max_length,
                                      chat_kwargs=chat, gen_cap=gen_cap, log=log, offload=offload)
    R.update(niah_configs=[c.name for c in ncfg], longbench_configs=[c.name for c in lcfg], lengths=list(lengths),
             depths=list(depths), max_new_tokens=max_new, max_length=max_length)
    R["bits"] = {c.name: bits_per_token(c, HEAD_DIM) for c in ncfg}
    R["center_bits"] = {c.name: center_bits(c, HEAD_DIM) for c in ncfg}
    R["official_files"] = official_files_check()
    R["seconds"] = round(time.time() - t0, 1)
    R["model_seconds"] = model_seconds(R["niah"], R["longbench"])
    R["offloaded"] = {"niah": sum(bool(r.get("offloaded")) for r in R["niah"]),
                      "longbench": sum(bool(r.get("offloaded")) for r in R["longbench"])}
    R["sessions"] = len(st["sessions"])
    if torch.cuda.is_available():
        R["peak_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    st["sessions"][-1]["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save()
    del model
    _free()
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


def criteria(R: dict) -> list:
    """G1 (the paper's method, A15 pair) and G1c (mean removal), as fixed in ROADMAP before the run."""
    k, v = R["a15"]["pair"].split("/")
    p35, p25 = f"3.5b 64/64 K{k}/V{v}", f"2.5b 64/64 K{k}/V{v}"
    S_ = lb.summarize(R["longbench"], R["longbench_configs"])
    full_n, full_lb = recall(R["niah"], "full"), S_["full"]["average"]
    out = []

    def crit(name, claim, ours, ok):
        out.append({"name": name, "claim": claim, "ours": ours, "met": bool(ok)})

    for tag, c35, c25 in (("G1", p35, p25), ("G1c", EXT[0], EXT[1])):
        n35 = recall(R["niah"], c35)
        crit(f"{tag} (i)", f"needle recall, {c35} ≥ full − {NEEDLE_MARGIN}", f"{n35:.3f} vs full {full_n:.3f}",
             n35 >= full_n - NEEDLE_MARGIN)
        a35, a25 = S_[c35]["average"], S_[c25]["average"]
        crit(f"{tag} (ii)", f"LongBench-E average, {c35} ≥ full − {LB_MARGIN_35}", f"{a35:.2f} vs full {full_lb:.2f}",
             a35 >= full_lb - LB_MARGIN_35)
        crit(f"{tag} (iii)", f"LongBench-E average, {c25} ≥ full − {LB_MARGIN_25}", f"{a25:.2f} vs full {full_lb:.2f}",
             a25 >= full_lb - LB_MARGIN_25)
    return out


def build_checks(R: dict) -> list:
    checks = []

    def check(name, ours, ref, ok, note=""):
        checks.append({"check": name, "ours": ours, "expected": ref, "pass": bool(ok), "note": note})

    want = "torch." + PROFILES[R["profile"]]["dtype"]
    check(f"model runs in {PROFILES[R['profile']]['dtype']} ({R['profile_label']})", R["dtype"], want, R["dtype"] == want)
    if "fp16_check" in R:
        f = R["fp16_check"]
        check("L4: fp16 model = fp32 model (next-token argmax over all prompt positions)", f"{f['top1_agreement']:.3f}",
              "≥ 0.95, finite", f["fp16_finite"] and f["top1_agreement"] >= 0.95,
              f"{f['positions']} positions, max relative logit difference {f['max_rel_logit_diff']:.1e}")
    p = R["checks_prompt"]
    if p["prompt"]["format_ok"] is not None:
        check("chat prompt in the model's format (fixed date / non-thinking)", p["prompt"]["format_ok"], True,
              p["prompt"]["format_ok"], repr(p["prompt"]["tail"][-40:]))
    pl = p["plumbing"]
    check("an exact copy decodes exactly like the exact cache", pl["copy_equals_exact"], True, pl["copy_equals_exact"])
    check("mean removal: quantize after prefill = quantized prefill",
          f"max |Δ| {pl['centered_direct_vs_from_exact_maxdiff']:.1e}, μ equal {pl['centers_equal']}", "0, True",
          pl["centered_direct_vs_from_exact_maxdiff"] == 0.0 and pl["centers_equal"])
    for name, t in p["theory"].items():
        check(f"real K/V error = theory (Thm 1 per part; on x − μ if centred), {name}", f"{t['mean_ratio']:.4f}",
              f"1 ± {t['allowed']:.3f}", abs(t["mean_ratio"] - 1) <= t["allowed"],
              f"{t['n']} (layer, kind) rotations; range {t['min']:.3f}–{t['max']:.3f}")
    exp_n = len(R["lengths"]) * len(R["depths"]) * len(R["niah_configs"])
    have_n = len({(r["length"], r["depth"], r["config"]) for r in R["niah"]})
    check("Needle-In-A-Haystack grid complete", f"{have_n}/{exp_n}", f"{exp_n}", have_n == exp_n)
    want = {(t, i, c) for t, ids in R["longbench_sample"].items() for i in ids for c in R["longbench_configs"]}
    have = {(r["task"], r["id"], r["config"]) for r in R["longbench"]}
    check("LongBench-E sample complete (every example × configuration)", f"{len(have & want)}/{len(want)}",
          f"{len(want)}", want <= have)
    over = [r for r in R["longbench"] if r["prompt_tokens"] > R["max_length"] + 256]
    check("LongBench-E inputs within max_length (+ chat format)", f"{len(over)} over", "0 over", not over,
          f"max_length {R['max_length']}")
    of = R["official_files"]
    check("LongBench official files unchanged", "ok" if all(of.values()) else str(of), "ok", all(of.values()))
    expected = {"full": 16.0, "4b K mse/V mse": 4.0}
    for label, (b, n, bo) in PAPER:
        for k, v in PAIRS:
            expected[f"{label} K{k}/V{v}"] = (n * bo + (HEAD_DIM - n) * b) / HEAD_DIM
    expected.update({EXT[0]: 3.5, EXT[1]: 2.5})
    bad = [n for n, b in R["bits"].items() if abs(b["per_coordinate_index"] - expected[n]) > 1e-9]
    bad += [n for n, cb in R["center_bits"].items()
            if cb != ({"keys": 2048, "values": 2048} if n in EXT else {"keys": 0, "values": 0})]
    check("bits per coordinate (index) and one-off mean storage as configured", "ok" if not bad else ", ".join(bad), "ok", not bad)
    return checks


# ---------------------------------------------------------------------------------- figures
def _klabel(L: int) -> str:
    return f"{L // 1000}k" if L >= 1000 and L % 1000 == 0 else str(L)


def make_figures(R: dict, summary: dict, cis: dict) -> list:
    os.makedirs(FIGS, exist_ok=True)
    pre = "stage8b" + PROFILES[R["profile"]]["suffix"]
    tag = ("  ·  SYNTHETIC tiny random model" if R["synthetic"] else "") + ("  ·  T4 settings" if R["profile"] == "t4" else "")
    paths = []
    # 1 — offset share per layer
    g = geometry_summary(R["checks_prompt"]["geometry"])
    fig, ax = plt.subplots(figsize=(8, 4))
    for c, kind in enumerate(("keys", "values")):
        ax.plot(range(len(g[kind]["per_layer"])), g[kind]["per_layer"], color=SERIES[c], marker="o", ms=3.5, lw=1.6,
                label=f"{kind} (median {g[kind]['median']:.2f})")
    style(ax, f"{R['label']}: share of each cached vector's energy common to every token (ρ)" + tag, "layer",
          "ρ = ‖mean‖² / mean ‖x‖²")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    fig.tight_layout()
    paths.append(os.path.join(FIGS, f"{pre}_offsets.png")); fig.savefig(paths[-1], dpi=110); plt.close(fig)

    # 2 — needle heatmaps
    cfgs, L, P = R["niah_configs"], R["lengths"], R["depths"]
    cols = 5
    rows_ = math.ceil(len(cfgs) / cols)
    fig, axes = plt.subplots(rows_, cols, figsize=(3.2 * cols, 2.9 * rows_), squeeze=False)
    im = None
    for k, n in enumerate(cfgs):
        ax = axes[k // cols][k % cols]
        grid = np.full((len(P), len(L)), np.nan)
        for r in R["niah"]:
            if r["config"] == n:
                grid[P.index(r["depth"]), L.index(r["length"])] = r["recall"]
        im = ax.imshow(grid, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(L))); ax.set_xticklabels([_klabel(x) for x in L], fontsize=7)
        ax.set_yticks(range(len(P))); ax.set_yticklabels([f"{x}%" for x in P], fontsize=7)
        ax.set_title(f"{n}\nmean {recall(R['niah'], n):.3f}", fontsize=8, color=INK)
        for s in ax.spines.values():
            s.set_visible(False)
    for k in range(len(cfgs), rows_ * cols):
        axes[k // cols][k % cols].axis("off")
    fig.suptitle(f"{R['label']} — Needle-In-A-Haystack recall (x: context length, y: needle depth; darker = better)" + tag,
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 0.94, 1))
    cax = fig.add_axes([0.955, 0.25, 0.01, 0.5])
    fig.colorbar(im, cax=cax).set_label("ROUGE-1 recall of the needle", color=INK2)
    paths.append(os.path.join(FIGS, f"{pre}_niah.png")); fig.savefig(paths[-1], dpi=100); plt.close(fig)

    # 3 — LongBench-E: average per configuration and the category table
    names = R["longbench_configs"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 0.5 * len(names) + 2.2), gridspec_kw={"width_ratios": [1, 1.4]})
    y = np.arange(len(names))
    avgs = [summary[n]["average"] for n in names]
    a1.barh(y, avgs, color=[SERIES[0] if n == "full" else (SERIES[1] if n in EXT else SERIES[2]) for n in names], height=0.6)
    for yi, n, v in zip(y, names, avgs):
        ci = cis.get(n)
        lab = f"{v:.2f}" + ("" if ci is None else f"  (Δ {ci['diff']:+.2f}, 95% {ci['lo']:+.2f}…{ci['hi']:+.2f})")
        a1.text(v + 0.8, yi, lab, va="center", fontsize=8, color=INK2)
    a1.set_yticks(y); a1.set_yticklabels(names, fontsize=9); a1.invert_yaxis()
    a1.set_xlim(0, max(max(avgs) * 1.6, 1) if avgs else 1)
    style(a1, "LongBench-E average over 13 tasks" + tag, "score (0–100)")
    from matplotlib.patches import Patch
    a1.legend(handles=[Patch(color=SERIES[0], label="full cache"), Patch(color=SERIES[2], label="paper's method"),
                       Patch(color=SERIES[1], label="mean removal (extension, A28)")],
              frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    tab = np.array([[summary[n]["categories"].get(c, np.nan) for c in lb.CATEGORIES] for n in names])
    a2.imshow(tab, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            a2.text(j, i, f"{tab[i, j]:.1f}", ha="center", va="center", fontsize=8,
                    color="white" if tab[i, j] > 60 else INK)
    a2.set_xticks(range(len(lb.CATEGORIES))); a2.set_xticklabels(lb.CATEGORIES, fontsize=8)
    a2.set_yticks(range(len(names))); a2.set_yticklabels(names, fontsize=8)
    a2.set_title("score by category (mean of its tasks)", fontsize=10, color=INK)
    for s in a2.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    paths.append(os.path.join(FIGS, f"{pre}_longbench.png")); fig.savefig(paths[-1], dpi=110); plt.close(fig)
    return paths


# ---------------------------------------------------------------------------------- tables
def export_csv(report: dict, prefix: str) -> list:
    """Two plain tables for spreadsheets: needle recall (per configuration × length) and LongBench-E (per
    configuration × task, categories, average, Δ vs full with its 95 % interval)."""
    import csv

    R = report["run"]
    out = [prefix + "_niah.csv", prefix + "_longbench.csv"]
    with open(out[0], "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["configuration", "bits_per_coordinate", "mean_recall"] + [f"recall_{_klabel(L)}" for L in R["lengths"]])
        for n in R["niah_configs"]:
            w.writerow([n, R["bits"][n]["per_coordinate_index"], round(recall(R["niah"], n), 4)]
                       + [round(recall(R["niah"], n, L), 4) for L in R["lengths"]])
    S_ = report["longbench_summary"]
    with open(out[1], "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["configuration"] + list(lb.TASKS) + list(lb.CATEGORIES) + ["average", "delta_vs_full", "ci95_low", "ci95_high"])
        for n in R["longbench_configs"]:
            ci = report["longbench_ci"].get(n, {"diff": 0.0, "lo": 0.0, "hi": 0.0})
            w.writerow([n] + [round(S_[n]["tasks"].get(t, float("nan")), 2) for t in lb.TASKS]
                       + [round(S_[n]["categories"].get(c, float("nan")), 2) for c in lb.CATEGORIES]
                       + [round(S_[n]["average"], 2), round(ci["diff"], 2), round(ci["lo"], 2), round(ci["hi"], 2)])
    return out


# ---------------------------------------------------------------------------------- report
def print_report(report: dict) -> None:
    R, env = report["run"], report["environment"]
    u = PROFILES[R["profile"]]["units_per_hour"]
    ms = sum(R["model_seconds"].values())
    print(f"\nStage 8b on {report['device']} — {R['profile_label']}"
          + ("  — SYNTHETIC tiny random model: pipeline check only, not a result" if R["synthetic"] else ""))
    print(f"GPU time on all answers: {ms / 3600:.2f} h over {R['sessions']} session(s)"
          + ("" if R["synthetic"] else f" ≈ {ms / 3600 * u:.1f} Colab units at ≈ {u} units/h")
          + f" · this session {R['seconds'] / 3600:.2f} h")
    print(f"torch {env['torch']} · GPU: {env.get('gpu', 'none')} · transformers {report['transformers']} · dtype {R['dtype']}")
    summary_f = os.path.join(RESULTS, "last_test_summary.txt")
    if os.path.exists(summary_f):
        print("Tests:", open(summary_f).read().strip())
    print(f"Model: {R['id']} @ {R['revision']}  ({R['label']})")
    print(f"Haystack: {R['haystack'].get('source')} · LongBench data.zip @ {R['longbench_data']['revision']} · "
          f"sha256 {str(R['longbench_data']['sha256'])[:12]} · official code {lb.LB_CODE}")
    print(f"Needle grid: lengths {[_klabel(x) for x in R['lengths']]} × depths {R['depths']}; LongBench-E: "
          f"{sum(len(v) for v in R['longbench_sample'].values())} examples, max_length {R['max_length']}\n")
    w = max(len(c["check"]) for c in report["checks"])
    for c in report["checks"]:
        note = f"  ({c['note']})" if c["note"] else ""
        print(f"[{'PASS' if c['pass'] else 'FAIL'}] {c['check']:<{w}}  ours={c['ours']}  expected={c['expected']}{note}")

    g = geometry_summary(R["checks_prompt"]["geometry"])
    A = R["checks_prompt"]["amplification"]
    print(f"\n1 · Offset in the cached vectors (ρ; SPEC D5): keys median {g['keys']['median']:.3f}, layer 0 "
          f"{g['keys']['layer0']:.3f}, max {g['keys']['max']:.3f} (layer {g['keys']['argmax']}); values median "
          f"{g['values']['median']:.3f}")
    print(f"  4-bit key error ÷ token-varying energy: plain {A['4b']['keys']['vs_varying']:.4f} · mean-removed "
          f"{A['4b KcVc']['keys']['vs_varying']:.4f}  (no offset → D = 0.0093)")

    print("\n2 · Needle-In-A-Haystack — mean ROUGE-1 recall")
    print(f"  {'configuration':<24} {'bits':>5} {'mean':>6}   " + " ".join(f"{_klabel(L):>6}" for L in R["lengths"]))
    for n in R["niah_configs"]:
        print(f"  {n:<24} {R['bits'][n]['per_coordinate_index']:>5.2f} {recall(R['niah'], n):>6.3f}   "
              + " ".join(f"{recall(R['niah'], n, L):>6.3f}" for L in R["lengths"]))
    print(f"  A15: (K, V) = {R['a15']['pair']}  — mean recall over the paper's settings: "
          + ", ".join(f"{p} {v:.3f}" for p, v in R["a15"]["means"].items()))

    S_ = report["longbench_summary"]
    print("\n3 · LongBench-E (score 0–100; average over 13 tasks; Δ vs full with a paired-bootstrap 95% interval)")
    print(f"  {'configuration':<24} " + " ".join(f"{c[:9]:>9}" for c in lb.CATEGORIES) + f" {'average':>8}   Δ vs full")
    for n in R["longbench_configs"]:
        ci = report["longbench_ci"].get(n)
        d = "" if ci is None else f"{ci['diff']:+.2f} [{ci['lo']:+.2f}, {ci['hi']:+.2f}]"
        print(f"  {n:<24} " + " ".join(f"{S_[n]['categories'].get(c, float('nan')):>9.2f}" for c in lb.CATEGORIES)
              + f" {S_[n]['average']:>8.2f}   {d}")
    print("  Paper, Table 1 (Llama-3.1-8B-Instruct — another model, for context only): full 50.06 · TurboQuant 3.5 bits "
          "50.06 · 2.5 bits 49.44")

    print("\n4 · Criteria fixed before the run (ROADMAP G1, G1c) — findings, not gate checks")
    for c in report["criteria"]:
        print(f"  [{'MET' if c['met'] else 'NOT MET'}] {c['name']}: {c['claim']}  ({c['ours']})")
    o = R["offloaded"]
    print(f"\nMemory plan: exact cache kept in CPU RAM while decoding for {o['niah']} needle and {o['longbench']} "
          f"LongBench answers (identical answers either way; llm.ExactStore)"
          + (f" · peak GPU memory this session {R['peak_memory_gb']} GB" if "peak_memory_gb" in R else ""))
    print("\nALL CHECKS PASS" if report["all_pass"] else "\nSOME CHECKS FAILED — do not proceed")


def main(argv=None):
    import transformers

    argv = sys.argv[1:] if argv is None else argv
    os.makedirs(RESULTS, exist_ok=True)
    if "--status" in argv:
        print_status(status(synthetic="--synthetic" in argv))
        return None
    R = run(synthetic="--synthetic" in argv)
    report = {"stage": "8b", "environment": tq.environment_report(), "device": str(tq.default_device()),
              "transformers": transformers.__version__, "run": R}
    report["checks"] = build_checks(R)
    report["all_pass"] = all(c["pass"] for c in report["checks"])
    report["longbench_summary"] = lb.summarize(R["longbench"], R["longbench_configs"])
    report["longbench_ci"] = {n: lb.paired_bootstrap(R["longbench"], "full", n) for n in R["longbench_configs"] if n != "full"}
    report["criteria"] = criteria(R)
    report["figures"] = make_figures(R, report["longbench_summary"], report["longbench_ci"])
    P = paths(R["model_key"], R["profile"], R["synthetic"])
    report["tables"] = export_csv(report, P["csv"])
    write_json_atomic(P["report"], report, indent=1, default=float)
    print_report(report)
    print(f"Saved: {os.path.relpath(P['report'], ROOT)} · " + " · ".join(os.path.relpath(t, ROOT) for t in report["tables"]))
    return report


if __name__ == "__main__":
    main()
