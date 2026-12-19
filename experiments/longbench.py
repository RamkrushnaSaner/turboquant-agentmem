"""LongBench-E for Stage 8b (§4.3, Table 1).

Everything that defines the benchmark comes from LongBench's own code (THUDM/LongBench @ 2e00731f, MIT), vendored
unchanged in `experiments/longbench_official/`: the prompt of each task (dataset2prompt.json), its generation length
(dataset2maxlen.json), the metric per task (eval.py's `dataset2metric`), the metrics themselves (metrics.py), and the
scoring rules of eval.py (first line only for trec / triviaqa / samsum; best score over the reference answers; ×100;
length buckets 0–4k / 4–8k / 8k+ by the `length` field). The official pred.py rules are re-implemented here and
tested against its source: truncation in the middle to `max_length` tokens, the raw prompt (no chat format) for
trec / triviaqa / samsum / lsht / lcc / repobench-p, greedy decoding, and for samsum: stop at the tokenizer's EOS
or "\\n", but not on the first generated token (generate's min_length = prompt + 1).

Documented choices (ASSUMPTIONS A30): the model's own chat template replaces pred.py's per-model `build_chat` (which
has no entry for current models); max_length 31,500 tokens (pred.py's value for 32k models; the L4's memory, L6);
a seeded sample of 30 examples per task, 10 per length bucket. Table 1's "Average" is the mean over the 13 tasks
(it reproduces the paper's 50.06 for the full cache from its category scores; categories are task means).
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import sys
import time
import zipfile

import numpy as np
import torch

from turboquant.seeding import derive_seed

from . import llm

HERE = os.path.dirname(os.path.abspath(__file__))
OFFICIAL = os.path.join(HERE, "longbench_official")
LB_REPOS = ("THUDM/LongBench", "zai-org/LongBench")
LB_REVISION = "5e628be450b7e67fb7ae6e201bd6d8f7056f7672"           # dataset repo commit (data.zip)
LB_CODE = "github.com/THUDM/LongBench @ 2e00731f8d0bff23dc4325161044d0ed8af94c1e"
TASKS = ("qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "gov_report", "multi_news", "trec", "triviaqa",
         "samsum", "passage_count", "passage_retrieval_en", "lcc", "repobench-p")          # pred.py's LongBench-E list
CATEGORY = {"qasper": "SingleQA", "multifieldqa_en": "SingleQA", "hotpotqa": "MultiQA", "2wikimqa": "MultiQA",
            "gov_report": "Summarization", "multi_news": "Summarization", "trec": "Few shot", "triviaqa": "Few shot",
            "samsum": "Few shot", "passage_count": "Synthetic", "passage_retrieval_en": "Synthetic", "lcc": "Code",
            "repobench-p": "Code"}
CATEGORIES = ("SingleQA", "MultiQA", "Summarization", "Few shot", "Synthetic", "Code")
NO_CHAT = ("trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p")                       # pred.py
FIRST_LINE = ("trec", "triviaqa", "samsum", "lsht")                                          # eval.py
MAX_LENGTH = 31500
BUCKETS = ("0-4k", "4-8k", "8k+")
PER_BUCKET = 10
SAMPLE_SEED = 8200


# ---------------------------------------------------------------------------------- the official code
def _load(name, path, extra_modules=None):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    saved = {k: sys.modules.get(k) for k in (extra_modules or {})}
    sys.modules.update(extra_modules or {})
    try:
        spec.loader.exec_module(mod)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    return mod


_OFF = {}


def official():
    """(metrics module, eval module) — LongBench's files, imported as they are."""
    if not _OFF:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                      # fuzzywuzzy's "slow pure-python" notice
            metrics = _load("longbench_official_metrics", os.path.join(OFFICIAL, "metrics.py"))
            ev = _load("longbench_official_eval", os.path.join(OFFICIAL, "eval.py"), {"metrics": metrics})
        _OFF.update(metrics=metrics, eval=ev)
    return _OFF["metrics"], _OFF["eval"]


def prompts() -> dict:
    with open(os.path.join(OFFICIAL, "dataset2prompt.json")) as f:
        return json.load(f)


def max_gen() -> dict:
    with open(os.path.join(OFFICIAL, "dataset2maxlen.json")) as f:
        return json.load(f)


def bucket(length: int) -> str:
    return "0-4k" if length < 4000 else ("4-8k" if length < 8000 else "8k+")


def score(task: str, pred: str, answers, all_classes) -> float:
    """eval.py's per-example rule: first line for some tasks, best metric over the reference answers (0–1)."""
    _, ev = official()
    if task in FIRST_LINE:
        pred = pred.lstrip("\n").split("\n")[0]
    s = 0.0
    for gt in answers:
        s = max(s, ev.dataset2metric[task](pred, gt, all_classes=all_classes))
    return float(s)


# ---------------------------------------------------------------------------------- data
def download(cache_dir: str, log=print) -> dict:
    """data.zip of the LongBench dataset repo at a pinned revision (cached); returns path and sha256."""
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, "longbench_data.zip")
    if not os.path.exists(path):
        from huggingface_hub import hf_hub_download
        err = None
        for repo in LB_REPOS:
            try:
                log(f"downloading LongBench data.zip from {repo} @ {LB_REVISION[:8]} …")
                got = hf_hub_download(repo_id=repo, filename="data.zip", repo_type="dataset", revision=LB_REVISION)
                with open(got, "rb") as src, open(path + ".part", "wb") as dst:
                    dst.write(src.read())
                os.replace(path + ".part", path)
                err = None
                break
            except Exception as e:                                # noqa: BLE001 — try the next name of the repo
                err = e
        if err is not None:
            raise err
    with open(path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    return {"path": path, "sha256": sha, "revision": LB_REVISION}


def load_task(zip_path: str, task: str) -> list:
    """All LongBench-E examples of a task (data/<task>_e.jsonl inside data.zip)."""
    with zipfile.ZipFile(zip_path) as z:
        name = next(n for n in z.namelist() if n.endswith(f"{task}_e.jsonl"))
        with z.open(name) as f:
            return [json.loads(line) for line in io.TextIOWrapper(f, encoding="utf-8") if line.strip()]


def sample(rows: list, task: str, per_bucket: int = PER_BUCKET, seed: int = SAMPLE_SEED) -> list:
    """Seeded, length-stratified sample: `per_bucket` examples from each of 0–4k / 4–8k / 8k+ (by `length`); a
    bucket with too few examples is filled from the others. Deterministic: rows ordered by _id before drawing."""
    rows = sorted(rows, key=lambda r: r["_id"])
    chosen = []
    for b in BUCKETS:
        pool = [r for r in rows if bucket(r["length"]) == b]
        rng = np.random.default_rng(derive_seed(seed, task, b))
        k = min(per_bucket, len(pool))
        chosen += [pool[i] for i in sorted(rng.choice(len(pool), size=k, replace=False))] if k else []
    short = per_bucket * len(BUCKETS) - len(chosen)
    if short > 0:
        ids = {r["_id"] for r in chosen}
        rest = [r for r in rows if r["_id"] not in ids]
        rng = np.random.default_rng(derive_seed(seed, task, "fill"))
        k = min(short, len(rest))
        chosen += [rest[i] for i in sorted(rng.choice(len(rest), size=k, replace=False))] if k else []
    return chosen


# ---------------------------------------------------------------------------------- inputs (pred.py's rules)
def build_input(tok, task: str, ex: dict, max_length: int, chat_kwargs: dict | None, device) -> tuple:
    """pred.py: format the task prompt, truncate the middle to max_length tokens, chat format except NO_CHAT."""
    prompt = prompts()[task].format(**ex)
    ids = tok(prompt, truncation=False, return_tensors="pt").input_ids[0]
    truncated = len(ids) > max_length
    if truncated:
        half = int(max_length / 2)
        prompt = tok.decode(ids[:half], skip_special_tokens=True) + tok.decode(ids[-half:], skip_special_tokens=True)
    if task not in NO_CHAT:
        out = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                      return_tensors="pt", return_dict=False, **(chat_kwargs or {}))
        if isinstance(out, dict) or hasattr(out, "input_ids"):
            out = out["input_ids"]
        input_ids = torch.as_tensor(out)
    else:
        input_ids = tok(prompt, truncation=False, return_tensors="pt").input_ids
    return input_ids.to(device), truncated


def stop_ids(tok, task: str, eos: list) -> list:
    """pred.py: samsum passes eos_token_id=[tokenizer.eos_token_id, the "\\n" token] to generate (replacing the model's
    own list); every other task uses the model's generation config (`eos`)."""
    if task == "samsum":
        return sorted({tok.eos_token_id, tok.encode("\n", add_special_tokens=False)[-1]})
    return list(eos)


# ---------------------------------------------------------------------------------- the run
def run_longbench(model, tok, data: dict, cfgs, path: str, version: str, max_length: int = MAX_LENGTH,
                  chat_kwargs: dict | None = None, gen_cap: int | None = None, log=print, offload="auto") -> list:
    """Resumable: one JSON line per (task, example, configuration). One exact prefill per example; every
    configuration decodes from its own cache built from it (the full cache from an exact copy). Rows of other
    code versions are not reused. `offload`: where the exact cache waits while each configuration decodes ("auto":
    CPU RAM only if the GPU is short of memory; llm.ExactStore)."""
    from .checkpoint import append_jsonl, read_jsonl, repair_jsonl
    from .niah import eos_ids

    repair_jsonl(path)                                         # a line cut off by a disconnect: skipped, recomputed
    rows, _ = read_jsonl(path, key=lambda r: (r["task"], r["id"], r["config"]),
                         keep=lambda r: r.get("version") == version)
    done = {(r["task"], r["id"], r["config"]) for r in rows}
    eos = eos_ids(model, tok)
    dev = next(model.parameters()).device
    gens = max_gen()
    todo = [(t, ex) for t in data for ex in data[t] if any((t, ex["_id"], c.name) not in done for c in cfgs)]
    total, t0 = len(todo), time.time()
    log(f"  LongBench-E: {sum(len(v) for v in data.values())} examples × {len(cfgs)} configurations; "
        f"{len(rows)} answers saved, {total} examples to go")
    for n, (task, ex) in enumerate(todo, 1):
        ids, truncated = build_input(tok, task, ex, max_length, chat_kwargs, dev)
        stops = stop_ids(tok, task, eos)
        g = gens[task] if gen_cap is None else min(gens[task], gen_cap)
        t = time.time()
        store, first = llm.ExactStore.prefill(model, ids, banned_first=stops if task == "samsum" else (),  # min_length
                                              max_new=g, offload=offload)
        pre = time.time() - t
        for cfg in cfgs:
            if (task, ex["_id"], cfg.name) in done:
                continue
            t = time.time()
            toks = store.answer(model, cfg, first, g, stops)
            pred = tok.decode(toks, skip_special_tokens=True)
            r = {"version": version, "task": task, "id": ex["_id"], "length": ex["length"], "bucket": bucket(ex["length"]),
                 "config": cfg.name, "pred": pred, "answers": ex["answers"], "all_classes": ex["all_classes"],
                 "score": score(task, pred, ex["answers"], ex["all_classes"]), "new_tokens": len(toks),
                 "prompt_tokens": int(ids.shape[1]), "truncated": truncated, "prefill_s": round(pre, 3),
                 "decode_s": round(time.time() - t, 3), "offloaded": store.offloaded}
            append_jsonl(path, r)
            rows.append(r)
            done.add((task, ex["_id"], cfg.name))
        del store
        llm.free_memory()
        el = time.time() - t0
        if n == 1 or n % 10 == 0 or n == total:
            log(f"  LongBench {task:<20} {n}/{total} examples · elapsed {el / 60:.0f} min · "
                f"≈ {el / n * (total - n) / 60:.0f} min left")
    return rows


# ---------------------------------------------------------------------------------- scores
def summarize(rows: list, configs: list) -> dict:
    """Per configuration: score per task (mean × 100), per category (mean of its tasks), per length bucket
    (pooled over tasks, eval.py's scorer_e per task then averaged), and the average over the 13 tasks."""
    out = {}
    for c in configs:
        rr = [r for r in rows if r["config"] == c]
        tasks = {t: 100 * float(np.mean([r["score"] for r in rr if r["task"] == t]))
                 for t in TASKS if any(r["task"] == t for r in rr)}
        cats = {k: float(np.mean([v for t, v in tasks.items() if CATEGORY[t] == k]))
                for k in CATEGORIES if any(CATEGORY[t] == k for t in tasks)}
        buckets = {}
        for b in BUCKETS:
            per_task = [100 * float(np.mean(s)) for t in tasks
                        if (s := [r["score"] for r in rr if r["task"] == t and r["bucket"] == b])]
            buckets[b] = float(np.mean(per_task)) if per_task else float("nan")
        out[c] = {"tasks": tasks, "categories": cats, "buckets": buckets,
                  "average": float(np.mean(list(tasks.values()))) if tasks else float("nan"),
                  "n": len(rr)}
    return out


def paired_bootstrap(rows: list, base: str, other: str, n_boot: int = 2000, seed: int = 0) -> dict:
    """95% interval of average(other) − average(base): resample the examples of each task with replacement (the
    same examples for both configurations), recompute the task means and their average."""
    by = {}
    for r in rows:
        if r["config"] in (base, other):
            by.setdefault(r["task"], {}).setdefault(r["id"], {})[r["config"]] = r["score"]
    diffs = {t: np.array([v[other] - v[base] for v in d.values() if base in v and other in v]) for t, d in by.items()}
    diffs = {t: d for t, d in diffs.items() if len(d)}
    point = 100 * float(np.mean([d.mean() for d in diffs.values()]))
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        boots[i] = np.mean([d[rng.integers(0, len(d), len(d))].mean() for d in diffs.values()])
    lo, hi = np.percentile(100 * boots, [2.5, 97.5])
    return {"diff": point, "lo": float(lo), "hi": float(hi), "tasks": len(diffs)}
