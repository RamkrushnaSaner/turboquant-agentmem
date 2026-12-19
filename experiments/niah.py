"""Needle-In-A-Haystack for the paper's §4.2 (ASSUMPTIONS A26).

The paper (and PolarQuant, same authors and baselines) "follow the same setting from Fu et al." and report a
"recall score". From Fu et al.'s public code (FranxYao/Long-Context-Data-Engineering, eval/needle):
  needle   "The best thing to do in San Francisco is eat a sandwich and sit in Dolores Park on a sunny day."
           (wrapped in newlines), question "What is the best thing to do in San Francisco?"
  haystack Paul Graham essays, repeated until long enough; 200-token buffer below the target length
  insertion at depth p: position int(len·p/100), moved back to the previous '.' token; appended at 100 %
  depths 10 points linearly 0–100 %; at most 50 new tokens
  chat models: system "You are a helpful AI bot that answers questions for a user. Keep your response short
  and direct", then the context, then the question + "Don't give information outside the document or repeat
  your findings. The document definitely contains the answer, and I'm 100% sure."
Fu et al. score ROUGE-1 F-measure ×10; the papers report a recall in [0, 1], so the main score here is
ROUGE-1 recall of the needle (stemmed), with the F-measure reported beside it.
Haystack text: the 49 essays of gkamradt/LLMTest_NeedleInAHaystack at a pinned commit, sorted by file name.
Context lengths: 4k–32k tokens (Qwen2.5-3B's limit; the paper's 104k does not fit — ASSUMPTIONS L2).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.request

import numpy as np
import torch

from turboquant.kvcache import TurboQuantKVCache

from . import llm

NEEDLE = "\nThe best thing to do in San Francisco is eat a sandwich and sit in Dolores Park on a sunny day.\n"
QUESTION = "What is the best thing to do in San Francisco?"
SYSTEM = "You are a helpful AI bot that answers questions for a user. Keep your response short and direct"
INSTRUCTION = ("Don't give information outside the document or repeat your findings. "
               "The document definitely contains the answer, and I'm 100% sure.")
HAYSTACK_COMMIT = "021385d68d3202e37893e9d3cd29011c569abe30"
HAYSTACK_BASE = (f"https://raw.githubusercontent.com/gkamradt/LLMTest_NeedleInAHaystack/{HAYSTACK_COMMIT}"
                 "/needlehaystack/PaulGrahamEssays/")
ESSAYS = ("addiction aord apple avg before bias boss copy corpdev desres diff ecw founders foundervisa gap gba gh "
          "goodtaste hubs iflisp island know langdes laundry love mod newideas nft philosophy popular pow rootsoflisp "
          "rss siliconvalley startuplessons submarine sun superangels todo unions useful vb vcsqueeze vw want web20 "
          "weird wisdom worked").split()
BUFFER = 200
MAX_NEW_TOKENS = 50
DEPTHS = tuple(int(round(x)) for x in np.linspace(0, 100, 10))
LENGTHS = (4000, 8000, 12000, 16000, 20000, 24000, 28000, 32000)

__all__ = ["NEEDLE", "QUESTION", "load_haystack", "build_context", "build_messages", "score", "DEPTHS", "LENGTHS",
           "run_niah", "eos_ids"]


def load_haystack(cache_dir: str = "data_cache", base_url: str = HAYSTACK_BASE, names=ESSAYS, log=print) -> dict:
    """The essays concatenated in name order; cached with its SHA-256. Returns {'text', 'sha256', 'source'}."""
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"paulgraham_essays_{HAYSTACK_COMMIT[:12]}.txt")
    if os.path.exists(path + ".json"):
        with open(path, encoding="utf-8") as f:
            text = f.read()
        with open(path + ".json") as f:
            meta = json.load(f)
        if hashlib.sha256(text.encode("utf-8")).hexdigest() != meta["sha256"]:
            raise ValueError(f"cached haystack {path} fails its checksum — delete it")
        return {"text": text, **meta}
    parts = []
    for n in names:
        req = urllib.request.Request(base_url + n + ".txt", headers={"User-Agent": "turboquant-reproduction"})
        with urllib.request.urlopen(req, timeout=60) as r:
            parts.append(r.read().decode("utf-8"))
    text = "".join(parts)
    meta = {"sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "source": base_url, "files": len(parts),
            "chars": len(text)}
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    with open(path + ".json", "w") as f:
        json.dump(meta, f, indent=2)
    log(f"  haystack: {len(parts)} essays, {len(text):,} characters, sha256 {meta['sha256'][:12]}")
    return {"text": text, **meta}


def build_context(tok, haystack: str, context_len: int, depth: int) -> str:
    """Fu et al.'s insertion: haystack tokens repeated to length, trimmed to (context_len − buffer − needle),
    needle inserted at the last '.' at or before depth·len/100 (appended at depth 100)."""
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    target = context_len - BUFFER
    hay = enc(haystack)
    while len(hay) < target:
        hay = hay + hay
    needle = enc(NEEDLE)
    ctx = hay[: max(0, target - len(needle))]
    if depth >= 100:
        new = ctx + needle
    else:
        period = set(enc("."))
        pos = int(len(ctx) * depth / 100)
        while pos > 0 and ctx[pos - 1] not in period:
            pos -= 1
        new = ctx[:pos] + needle + ctx[pos:]
    return tok.decode(new)


def build_messages(context: str) -> list:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": context},
            {"role": "user", "content": f"{QUESTION} {INSTRUCTION}"}]


def score(response: str, needle: str = NEEDLE) -> dict:
    """ROUGE-1 (stemmed) of the response against the needle: recall (main) and F-measure (Fu et al.)."""
    from rouge_score import rouge_scorer

    s = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=True).score(needle.strip(), response)["rouge1"]
    return {"recall": float(s.recall), "fmeasure": float(s.fmeasure)}


# ---------------------------------------------------------------------------------- the grid (resumable)
def eos_ids(model, tok):
    e = model.generation_config.eos_token_id if getattr(model, "generation_config", None) is not None else None
    ids = set(e if isinstance(e, (list, tuple)) else ([e] if e is not None else []))
    ids.add(tok.eos_token_id)
    return sorted(i for i in ids if i is not None)


def _one(model, tok, hay, L, p, cfg, max_new, eos, dev, chat_kwargs=None):
    ids = _chat(tok, build_messages(build_context(tok, hay, L, p)), dev, **(chat_kwargs or {}))
    store, first = llm.ExactStore.prefill(model, ids, max_new=max_new)
    return tok.decode(store.answer(model, cfg, first, max_new, eos), skip_special_tokens=True)


def run_niah(model, tok, hay: str, cfgs, lengths, depths, path, version, max_new, log=print, chat_kwargs=None,
             offload="auto") -> list:
    """Resumable grid. Rows from an earlier code version (same model revision) are carried over only if
    3 of them, recomputed now, give identical answers; otherwise they are recomputed. `chat_kwargs` go to the
    chat template (Stage 8a2: Qwen3's enable_thinking=False). `offload`: where the exact cache waits while each
    configuration decodes ("auto": CPU RAM only if the GPU is short of memory; llm.ExactStore)."""
    from .checkpoint import append_jsonl, read_jsonl, repair_jsonl

    ck = chat_kwargs or {}
    by_name = {c.name: c for c in cfgs}
    rev = version.split("-")[-1] if "-" in version else None
    repair_jsonl(path)                                  # a line cut off by a disconnect: skipped and recomputed
    cell = lambda r: (r["version"], r["length"], r["depth"], r["config"])
    found, _ = read_jsonl(path, key=cell)
    rows = [r for r in found if r.get("version") == version]
    old = [r for r in found if r.get("version") != version and rev and str(r.get("version", "")).endswith("-" + rev)
           and r.get("config") in by_name]
    eos = eos_ids(model, tok)
    dev = next(model.parameters()).device
    done = {(r["length"], r["depth"], r["config"]) for r in rows}
    old = [r for r in old if (r["length"], r["depth"], r["config"]) not in done]
    if old:
        old.sort(key=lambda r: (r["length"], r["depth"], r["config"]))
        picks = [old[0], old[len(old) // 2], old[-1]] if len(old) >= 3 else old
        same = all(_one(model, tok, hay, r["length"], r["depth"], by_name[r["config"]], max_new, eos, dev, ck) == r["response"]
                   for r in picks)
        log(f"  {len(old)} answers from an earlier code version: {len(picks)} recomputed now are "
            f"{'identical → carried over' if same else 'DIFFERENT → all recomputed'}")
        if same:
            for r in old:
                if (r["length"], r["depth"], r["config"]) in done:
                    continue
                r = {**r, "carried_from": r["version"], "version": version}
                append_jsonl(path, r); rows.append(r)
                done.add((r["length"], r["depth"], r["config"]))
    total = len(lengths) * len(depths) * len(cfgs)
    t0, new_rows = time.time(), 0
    for L in lengths:
        for p in depths:
            todo = [c for c in cfgs if (L, p, c.name) not in done]
            if not todo:
                continue
            ids = _chat(tok, build_messages(build_context(tok, hay, L, p)), dev, **ck)
            t = time.time()
            store, first = llm.ExactStore.prefill(model, ids, max_new=max_new, offload=offload)
            t_pre = time.time() - t
            for c in todo:
                t = time.time()
                toks = store.answer(model, c, first, max_new, eos)
                text = tok.decode(toks, skip_special_tokens=True)
                r = {"version": version, "length": L, "depth": p, "config": c.name, "prompt_tokens": int(ids.shape[1]),
                     "response": text, **score(text), "new_tokens": len(toks), "prefill_s": t_pre,
                     "decode_s": time.time() - t, "offloaded": store.offloaded}
                append_jsonl(path, r); rows.append(r)
                done.add((L, p, c.name)); new_rows += 1
            del store
            llm.free_memory()
            el = time.time() - t0
            left = total - len(done)
            eta = el / new_rows * left if new_rows else float("nan")
            log(f"  NIAH {L:>6} tokens, depth {p:>3}%: prefill {t_pre:.1f} s · {len(done)}/{total} answers · "
                f"elapsed {el / 60:.0f} min · ≈ {eta / 60:.0f} min left")
    return rows


def _chat(tok, msgs, device, **chat_kwargs):
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=False, **chat_kwargs)
    if isinstance(ids, dict) or hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    return torch.as_tensor(ids).to(device)
