"""Stage 8b gate — LongBench-E as LongBench's own code defines it, the Stage 8b configurations, selection rule and
criteria, and the two new architectures (Llama, SmolLM3) with the cache; offline, with tiny stand-in models.

Checked: the vendored LongBench files are byte-identical to the pinned commit (JSON: same content); our task list,
categories, prompts, generation lengths and max_length agree with them; each example is scored exactly as eval.py's
scorer_e scores it (first-line rule, best answer, metric per task, length buckets); pred.py's rules as written in its
source (truncation in the middle, raw prompt for six tasks, samsum's stop tokens and min_length) are what
`longbench.py` does; the sample is seeded, stratified and order-independent; answers are saved and resumed; the
summary, the paired bootstrap, the A15 selection and the pre-registered criteria compute what they say; the report's
checks catch an incomplete run; the Llama and SmolLM3 stand-ins work with the cache in fp32 and bf16.
"""
import hashlib
import json
import os
import re

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("rouge")
pytest.importorskip("fuzzywuzzy")
pytest.importorskip("jieba")

from experiments import llm, niah                                              # noqa: E402
from experiments import longbench as lb                                        # noqa: E402
from experiments import stage8b_report as S                                   # noqa: E402
from experiments.standins import IM_END, ByteTokenizer, tiny_llama, tiny_smollm3   # noqa: E402
from turboquant.kvcache import KVCacheConfig, KVQuantSpec, TurboQuantKVCache, bits_per_token   # noqa: E402

PRED = open(os.path.join(lb.OFFICIAL, "pred.py")).read()


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# ---------------------------------------------------------------------------------- the official files
def test_vendored_files_are_the_pinned_official_files():
    for f, h in S.OFFICIAL_SHA.items():
        assert sha(os.path.join(lb.OFFICIAL, f)) == h, f
    assert all(S.official_files_check().values())
    notice = open(os.path.join(lb.OFFICIAL, "NOTICE.md")).read()
    assert lb.LB_CODE.split("@ ")[1] in notice and all(h in notice for h in S.OFFICIAL_SHA.values())


def test_tasks_categories_prompts_and_lengths_agree_with_the_official_files():
    m = re.search(r"if args\.e:\s*datasets = \[(.*?)\]", PRED, re.S)
    assert m and tuple(re.findall(r'"([^"]+)"', m.group(1))) == lb.TASKS                 # pred.py's LongBench-E list
    _, ev = lb.official()
    assert set(lb.TASKS) <= set(ev.dataset2metric)
    assert set(lb.TASKS) <= set(lb.prompts()) and set(lb.TASKS) <= set(lb.max_gen())
    assert set(lb.CATEGORY) == set(lb.TASKS) and set(lb.CATEGORY.values()) == set(lb.CATEGORIES)
    assert [sum(lb.CATEGORY[t] == c for t in lb.TASKS) for c in lb.CATEGORIES] == [2, 2, 2, 3, 2, 2]
    with open(os.path.join(lb.OFFICIAL, "model2maxlen.json")) as f:
        assert lb.MAX_LENGTH == json.load(f)["longchat-v1.5-7b-32k"]                    # the 32k models' value
    assert lb.max_gen()["gov_report"] == 512 and lb.max_gen()["hotpotqa"] == 32


def test_pred_py_rules_are_the_ones_implemented():
    raw = re.search(r'if dataset not in \[(.*?)\]: # chat models', PRED)
    assert raw and tuple(re.findall(r'"([^"]+)"', raw.group(1))) == lb.NO_CHAT
    assert "half = int(max_length/2)" in PRED
    assert ("tokenizer.decode(tokenized_prompt[:half], skip_special_tokens=True)+"
            "tokenizer.decode(tokenized_prompt[-half:], skip_special_tokens=True)") in PRED
    assert "min_length=context_length+1" in PRED
    assert 'eos_token_id=[tokenizer.eos_token_id, tokenizer.encode("\\n", add_special_tokens=False)[-1]]' in PRED
    assert "num_beams=1" in PRED and "do_sample=False" in PRED                           # greedy
    assert "tokenizer.decode(output[context_length:], skip_special_tokens=True)" in PRED
    _, ev = lb.official()
    import inspect
    src = inspect.getsource(ev.scorer_e)
    first = re.search(r'if dataset in \[(.*?)\]:', src)
    assert tuple(re.findall(r'"([^"]+)"', first.group(1))) == lb.FIRST_LINE


# ---------------------------------------------------------------------------------- scoring
CASES = {
    "qasper": ("The answer is BERT.", ["BERT", "a transformer"], None),
    "multifieldqa_en": ("Paris, France", ["Paris"], None),
    "hotpotqa": ("no", ["yes"], None),
    "2wikimqa": ("John Smith Jr", ["John Smith"], None),
    "gov_report": ("The report finds that costs rose.", ["Costs rose sharply, the report finds."], None),
    "multi_news": ("", ["Something happened."], None),
    "trec": ("\nLocation\nNumber", ["Location"], ["Location", "Number", "Person"]),
    "triviaqa": ("Mount Everest\nQuestion: next", ["Everest", "Mt Everest"], None),
    "samsum": ("Anna will call Tom.\nDialogue: more", ["Anna is going to call Tom later."], None),
    "passage_count": ("There are 7 unique paragraphs, 8 maybe", ["7"], None),
    "passage_retrieval_en": ("Paragraph 12", ["Paragraph 12"], None),
    "lcc": ("    return x + 1\n", ["return x + 1"], None),
    "repobench-p": ("y = f(x)", ["y = f(x)"], None),
}


@pytest.mark.filterwarnings("ignore::RuntimeWarning")                  # scorer_e averages its two empty buckets
@pytest.mark.parametrize("task", lb.TASKS)
def test_each_example_is_scored_exactly_like_eval_py(task):
    _, ev = lb.official()
    pred, answers, classes = CASES[task]
    for length in (100, 5000, 20000):
        official = ev.scorer_e(task, [pred], [answers], [length], classes)[lb.bucket(length)]
        assert round(100 * lb.score(task, pred, answers, classes), 2) == official


def test_scoring_rules():
    assert lb.score("passage_retrieval_en", "Paragraph 3", ["Paragraph 3"], None) == 1.0
    assert lb.score("trec", "\nLocation\nPerson", ["Location"], ["Location", "Person"]) == 1.0          # first line
    assert lb.score("trec", "Person\nLocation", ["Location"], ["Location", "Person"]) == 0.0
    assert lb.score("hotpotqa", "Everest", ["K2", "Everest"], None) == 1.0                                # best answer
    assert [lb.bucket(x) for x in (0, 3999, 4000, 7999, 8000, 99999)] == ["0-4k", "0-4k", "4-8k", "4-8k", "8k+", "8k+"]


# ---------------------------------------------------------------------------------- data and inputs
def rows_for(task, n=(14, 12, 4)):
    out, i = [], 0
    for b, k in zip((1000, 5000, 9000), n):
        for _ in range(k):
            out.append({"_id": f"{task}-{i:03d}", "length": b + i, "input": f"q{i}", "context": "c " * 30,
                        "answers": ["a"], "all_classes": None})
            i += 1
    return out


def test_sample_is_seeded_stratified_and_order_independent():
    rows = rows_for("qasper")
    a = lb.sample(rows, "qasper")
    b = lb.sample(list(reversed(rows)), "qasper")
    assert [r["_id"] for r in a] == [r["_id"] for r in b] and len({r["_id"] for r in a}) == 30
    got = [lb.bucket(r["length"]) for r in a]
    assert got.count("0-4k") >= 10 and got.count("4-8k") >= 10 and got.count("8k+") == 4    # short bucket filled
    assert [r["_id"] for r in lb.sample(rows, "hotpotqa")] != [r["_id"] for r in a]          # per-task seed
    full = rows_for("trec", (20, 20, 20))
    s = [lb.bucket(r["length"]) for r in lb.sample(full, "trec")]
    assert s.count("0-4k") == s.count("4-8k") == s.count("8k+") == 10
    assert len(lb.sample(rows_for("lcc", (3, 2, 1)), "lcc")) == 6                             # fewer than 30: all


def test_inputs_follow_pred_py():
    tok = ByteTokenizer()
    ex = {"input": "Who?", "context": "".join(f"[{i:04d}]" for i in range(200)), "answers": ["x"], "all_classes": None}
    ids, trunc = lb.build_input(tok, "hotpotqa", ex, 10_000, None, "cpu")
    text = tok.decode(ids[0].tolist(), skip_special_tokens=False)
    assert not trunc and ids[0, 0].item() == 256                                              # chat format
    assert lb.prompts()["hotpotqa"].format(**ex) in text and text.endswith("assistant\n")
    full = tok.encode(lb.prompts()["hotpotqa"].format(**ex))
    ids, trunc = lb.build_input(tok, "hotpotqa", ex, 301, None, "cpu")
    body = tok.encode(tok.decode(ids[0].tolist()).split("user\n", 1)[1].rsplit("\nassistant", 1)[0])
    assert trunc and body == full[:150] + full[-150:]                                         # middle removed
    ids, trunc = lb.build_input(tok, "lcc", {"context": "def f():\n", "answers": ["x"]}, 10_000, None, "cpu")
    assert ids[0].tolist() == tok.encode(lb.prompts()["lcc"].format(context="def f():\n"))   # raw, no chat
    for t in lb.NO_CHAT:
        if t in lb.TASKS:
            ex2 = {"input": "q", "context": "c", "answers": ["x"], "all_classes": []}
            assert 256 not in lb.build_input(tok, t, ex2, 1000, None, "cpu")[0][0].tolist()


def test_samsum_stop_tokens_and_first_token_rule():
    tok = ByteTokenizer()
    assert lb.stop_ids(tok, "samsum", [IM_END, 999]) == sorted({IM_END, ord("\n")})       # replaces the model's list
    assert lb.stop_ids(tok, "hotpotqa", [IM_END, 999]) == [IM_END, 999]
    m = tiny_llama()
    ids = torch.tensor([tok.encode("Dialogue: hi\nSummary:")])
    with torch.no_grad():
        logits = m(input_ids=ids).logits[0, -1]
    best = int(logits.argmax())
    _, first = llm.prefill(m, ids, banned_first=(best,))
    assert int(first) == int(logits.topk(2).indices[1]) and int(first) != best                # min_length
    _, first = llm.prefill(m, ids)
    assert int(first) == best


def test_answers_are_saved_and_resumed(tmp_path):
    tok, m = ByteTokenizer(), tiny_llama()
    data = {t: [{"_id": f"{t}-{i}", "length": 1000 + 4000 * i, "input": f"q{i}", "context": "c " * 40,
                 "answers": ["c"], "all_classes": ["Location"] if t == "trec" else None} for i in range(2)]
            for t in ("hotpotqa", "trec", "samsum")}
    cfgs = [KVCacheConfig(None, None, name="full"),
            KVCacheConfig(KVQuantSpec(3, "mse", 64, 4, center=True), KVQuantSpec(3, "mse", 64, 4, center=True), name="c")]
    path = str(tmp_path / "lb.jsonl")
    rows = lb.run_longbench(m, tok, data, cfgs, path, "v1", max_length=200, gen_cap=3, log=lambda *a: None)
    assert len(rows) == 12 and {r["bucket"] for r in rows} == {"0-4k", "4-8k"}
    assert all(1 <= r["new_tokens"] <= 3 and r["prompt_tokens"] <= 200 + 40 for r in rows)
    with open(path, "a") as f:
        f.write('{"version": "v1", "task": "hot')                                            # cut by a disconnect
    again = lb.run_longbench(m, tok, data, cfgs, path, "v1", max_length=200, gen_cap=3, log=lambda *a: None)
    assert [r["pred"] for r in again] == [r["pred"] for r in rows]
    assert sum(1 for _ in open(path)) == 13                                                  # nothing recomputed
    other = lb.run_longbench(m, tok, data, cfgs[:1], path, "v2", max_length=200, gen_cap=3, log=lambda *a: None)
    assert len(other) == 6                                                                    # other version ignored


# ---------------------------------------------------------------------------------- summaries
def lb_rows(scores: dict, n=2):
    """scores: config → task → score (0–1); n identical examples per task, alternating buckets."""
    return [{"config": c, "task": t, "id": f"{t}-{i}", "bucket": lb.BUCKETS[i % 3], "score": s}
            for c, ts in scores.items() for t, s in ts.items() for i in range(n)]


def test_summary_average_is_the_mean_over_tasks_and_categories_are_task_means():
    sc = {t: 0.1 * (k % 7) for k, t in enumerate(lb.TASKS)}
    s = lb.summarize(lb_rows({"full": sc}), ["full"])["full"]
    assert s["average"] == pytest.approx(100 * np.mean(list(sc.values())))
    assert s["categories"]["Few shot"] == pytest.approx(100 * np.mean([sc["trec"], sc["triviaqa"], sc["samsum"]]))
    assert s["n"] == 26 and set(s["buckets"]) == {"0-4k", "4-8k", "8k+"}
    # Table 1's check: the paper's category scores for the full cache average to 50.06 over 13 tasks
    cat = {"SingleQA": 45.29, "MultiQA": 45.16, "Summarization": 26.55, "Few shot": 68.38, "Synthetic": 59.54, "Code": 46.28}
    n = {"SingleQA": 2, "MultiQA": 2, "Summarization": 2, "Few shot": 3, "Synthetic": 2, "Code": 2}
    assert round(sum(cat[c] * n[c] for c in cat) / 13, 2) == S.PAPER_TABLE1["Full Cache"]


def test_paired_bootstrap():
    base = {t: 0.5 for t in lb.TASKS}
    same = lb.paired_bootstrap(lb_rows({"full": base, "q": base}), "full", "q")
    assert same == {"diff": 0.0, "lo": 0.0, "hi": 0.0, "tasks": 13}
    rows = lb_rows({"full": base}, n=4)
    rng = np.random.default_rng(0)
    rows += [{**r, "config": "q", "score": r["score"] + rng.normal(0, 0.05)} for r in rows]
    a, b = lb.paired_bootstrap(rows, "full", "q"), lb.paired_bootstrap(rows, "full", "q")
    sm = lb.summarize(rows, ["full", "q"])
    assert a == b and a["lo"] <= a["diff"] <= a["hi"]
    assert a["diff"] == pytest.approx(sm["q"]["average"] - sm["full"]["average"])


# ---------------------------------------------------------------------------------- configurations, A15, criteria
def test_configurations_and_bits():
    names = [c.name for c in S.niah_configs()]
    assert len(names) == 13 and len(set(names)) == 13 and names[0] == "full" and names[-2:] == list(S.EXT)
    for c in S.niah_configs():
        b = bits_per_token(c, 128)["per_coordinate_index"]
        assert b == pytest.approx({"f": 16, "4": 4, "3": 3.5}.get(c.name[0], 2.5 if c.name.startswith("2.5") else 2.25))
        if c.name in S.EXT:
            assert c.keys.center and c.values.center and c.keys.variant == c.values.variant == "mse"
        elif c.keys is not None:
            assert not c.keys.center and not c.values.center
    lc = [c.name for c in S.longbench_configs("prod/mse")]
    assert lc == ["full", "2.5b 64/64 Kprod/Vmse", "2.25b 32/96 Kprod/Vmse", "3.5b 64/64 Kprod/Vmse", *S.EXT]


def test_a15_selects_the_pair_with_the_best_mean_recall():
    def rows(means):
        return [{"config": f"{lab} K{k}/V{v}", "recall": means[f"{k}/{v}"]} for k, v in S.PAIRS for lab, _ in S.PAPER]
    assert S.a15_select(rows({"mse/mse": 0.5, "prod/mse": 0.7, "prod/prod": 0.6}))["pair"] == "prod/mse"
    assert S.a15_select(rows({"mse/mse": 0.7, "prod/mse": 0.7, "prod/prod": 0.7}))["pair"] == "mse/mse"   # tie


def fake_report(needle: dict, lbavg: dict, pair="mse/mse"):
    k, v = pair.split("/")
    names = [c.name for c in S.niah_configs()]
    lens, deps = [512, 1024], [0, 100]
    niah_rows = [{"config": n, "length": L, "depth": d, "recall": needle.get(n, 1.0)} for n in names
                 for L in lens for d in deps]
    lcfg = [c.name for c in S.longbench_configs(pair)]
    lrows = [{**r, "length": 1000, "prompt_tokens": 500, "pred": "", "answers": ["a"]}
             for r in lb_rows({c: {t: lbavg.get(c, 50.0) / 100 for t in lb.TASKS} for c in lcfg}, n=1)]
    good_t = {"mean_ratio": 1.0, "allowed": 0.05, "n": 4, "min": 0.98, "max": 1.02}
    return {"profile": "l4", "profile_label": S.PROFILES["l4"]["label"], "synthetic": False,
            "dtype": "torch.bfloat16", "lengths": lens, "depths": deps, "niah_configs": names,
            "niah": niah_rows, "a15": {"pair": pair}, "longbench_configs": lcfg, "longbench": lrows,
            "longbench_sample": {t: [f"{t}-0"] for t in lb.TASKS}, "max_length": 600,
            "official_files": S.official_files_check(),
            "bits": {c.name: bits_per_token(c, 128) for c in S.niah_configs()},
            "center_bits": {c.name: S.center_bits(c, 128) for c in S.niah_configs()},
            "checks_prompt": {"prompt": {"format_ok": True, "tail": "x"},
                              "plumbing": {"copy_equals_exact": True, "centered_direct_vs_from_exact_maxdiff": 0.0,
                                           "centers_equal": True},
                              "theory": {"3.5b 64/64 Kmse/Vmse": good_t, S.EXT[0]: good_t}}}


def test_criteria_fixed_before_the_run():
    R = fake_report({"3.5b 64/64 Kmse/Vmse": 0.96, S.EXT[0]: 0.90},
                    {"full": 50.0, "3.5b 64/64 Kmse/Vmse": 49.5, "2.5b 64/64 Kmse/Vmse": 48.5,
                     S.EXT[0]: 48.5, S.EXT[1]: 48.5})
    got = {c["name"]: c["met"] for c in S.criteria(R)}
    assert got == {"G1 (i)": True, "G1 (ii)": True, "G1 (iii)": True,
                   "G1c (i)": False, "G1c (ii)": False, "G1c (iii)": True}
    R = fake_report({"3.5b 64/64 Kprod/Vmse": 0.5}, {"full": 50.0, "2.5b 64/64 Kprod/Vmse": 47.0}, pair="prod/mse")
    got = {c["name"]: c["met"] for c in S.criteria(R)}
    assert got["G1 (i)"] is False and got["G1 (iii)"] is False and got["G1 (ii)"] is True    # the A15 pair is used


def test_report_checks_pass_on_a_complete_run_and_catch_an_incomplete_one():
    R = fake_report({}, {})
    checks = S.build_checks(R)
    assert all(c["pass"] for c in checks), [c for c in checks if not c["pass"]]
    assert len(checks) == 11                                   # dtype, prompt, 2 plumbing, 2 theory, 2 grids, length, files, bits
    R["niah"].pop()
    R["longbench"] = [r for r in R["longbench"] if not (r["task"] == "lcc" and r["config"] == "full")]
    R["longbench"][0]["prompt_tokens"] = 10_000
    R["checks_prompt"]["prompt"]["format_ok"] = False
    failed = {c["check"] for c in S.build_checks(R) if not c["pass"]}
    assert failed == {"Needle-In-A-Haystack grid complete", "LongBench-E sample complete (every example × configuration)",
                      "LongBench-E inputs within max_length (+ chat format)",
                      "chat prompt in the model's format (fixed date / non-thinking)"}
    with pytest.raises(RuntimeError, match="expected format"):
        S.require_format(R["checks_prompt"], "Llama-3.2-3B-Instruct")


def test_model_registry(monkeypatch):
    for key, m in S.MODELS.items():
        assert re.fullmatch(r"[0-9a-f]{40}", m["revision"]) and m["prompt_must"] and m["prompt_end"]
    assert S.MODELS["llama-3.2-3b"]["chat"] == {"date_string": "26 Jul 2024"} and S.MODELS["llama-3.2-3b"]["gated"]
    assert S.MODELS["smollm3-3b"]["chat"] == {"enable_thinking": False} and not S.MODELS["smollm3-3b"]["gated"]
    monkeypatch.setenv("TQ_MODEL", "llama-3.1-8b")
    with pytest.raises(ValueError, match="TQ_MODEL"):
        S.run(synthetic=True, log=lambda *a: None)


# ---------------------------------------------------------------------------------- the new architectures
@pytest.mark.parametrize("make", [tiny_llama, tiny_smollm3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_llama_and_smollm3_standins_work_with_the_cache(make, dtype):
    tok, m = ByteTokenizer(), make(dtype=dtype)
    ids = llm.chat_ids(tok, "You answer briefly.", "Rotations spread outliers. " * 10, "cpu")
    exact, first = llm.prefill(m, ids)
    a = llm.decode(m, llm.copy_cache(exact), first, 6, [IM_END])
    with torch.no_grad():
        g = m.generate(ids, max_new_tokens=6, do_sample=False, eos_token_id=IM_END, pad_token_id=IM_END)
    assert a == g[0, ids.shape[1]:].tolist()[:len(a)]                                     # exact copy = generate
    cfg = KVCacheConfig(KVQuantSpec(3, "mse", 64, 4, center=True), KVQuantSpec(3, "mse", 64, 4, center=True), name="c")
    direct = TurboQuantKVCache.create(cfg)
    with torch.no_grad():
        m(input_ids=ids, cache=direct, use_cache=True, logits_to_keep=1)
    frm = TurboQuantKVCache.from_exact(exact, cfg)
    for x, y in zip(direct.layers, frm.layers):
        assert torch.equal(x.keys, y.keys) and torch.equal(x.values, y.values) and x.keys.dtype == dtype
    assert all(torch.equal(direct.centers[k], frm.centers[k]) for k in frm.centers)
    assert all(v.dtype == torch.float32 for v in frm.centers.values())
    q = llm.decode(m, frm, first, 6, [IM_END])
    assert len(q) >= 1


def test_prompt_checks_on_a_standin():
    tok, m = ByteTokenizer(), tiny_llama()
    hay = " ".join(f"Essay sentence {i} is about building things people want." for i in range(300))
    pc = S.prompt_checks(m, tok, hay, 700, {}, ("user\n",), "assistant\n", 4)
    assert pc["prompt"]["format_ok"] is True and pc["plumbing"]["copy_equals_exact"]
    assert pc["plumbing"]["centered_direct_vs_from_exact_maxdiff"] == 0.0 and pc["plumbing"]["centers_equal"]
    assert set(pc["theory"]) == {"3.5b 64/64 Kmse/Vmse", S.EXT[0]} and len(pc["geometry"]) == 2
    bad = S.prompt_checks(m, tok, hay, 700, {}, ("Today Date: 26 Jul 2024",), "assistant\n", 4)
    assert bad["prompt"]["format_ok"] is False


def test_a_t4_is_refused_even_though_torch_reports_bf16(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: True)        # what torch says on a T4
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (7, 5))   # T4
    assert not S.native_bf16()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (8, 9))   # L4
    assert S.native_bf16()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (7, 5))
    monkeypatch.setenv("TQ_MODEL", "llama-3.2-3b")
    with pytest.raises(RuntimeError, match="compute capability"):
        S.run(synthetic=False, log=lambda *a: None)
