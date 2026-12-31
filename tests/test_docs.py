"""The documentation against the repository: published numbers, links, code versions, packaging, README examples.

**Numbers.** Every decimal number and every number with a thousands separator in RESULTS, in the Phase 1 conclusions and
in the README's results must round to a value of the reports that its section cites, or to a value derived from them
(`derived`), or be listed with its source (`STATED`). This catches typos, wrong rounding and stale numbers. It is a net,
not a proof: a wrong number passes if the same report happens to hold it elsewhere.
"""
import bisect
import collections
import functools
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tomllib

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORTS = {"1": "stage1_report", "2": "stage2_report", "3": "stage3_report", "4": "stage4_report", "5": "stage5_report",
           "6": "stage6_report", "7": "stage7_report", "7b": "stage7b_timing", "8a": "stage8a_report",
           "8a2": "stage8a2_report", "8b": "stage8b_t4_report", "A1": "a1/report", "A3": "a3/report", "A4": "a4/report",
           "A5": "a5/report", "B1": "b1/report", "B2": "b2/report", "B2 cause": "b2/cpu_diagnosis", "B2b": "b2b/report",
           "C1": "c1/report", "C1 margin": "c1/margin", "C2": "c2/report", "C2 followup": "c2/followup"}
CONCLUSIONS = "docs/AGENTMEM_P1_CONCLUSIONS.md"


def text(path: str) -> str:
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        return f.read()


@functools.lru_cache(None)
def report(stage: str) -> dict:
    return json.loads(text(f"results/{REPORTS[stage]}.json"))


# ---------------------------------------------------------------------------------- published numbers
def kv_answers(rows: list) -> list:
    """Mean recall and F-measure of the KV-cache answers, per configuration and per length, and the change vs full."""
    by = collections.defaultdict(list)
    for r in rows:
        for key in ((r["config"],), (r["config"], r["length"])):
            by[key + ("recall",)].append(r["recall"])
            by[key + ("f",)].append(r["fmeasure"])
    mean = {k: float(np.mean(v)) for k, v in by.items()}
    return list(mean.values()) + [m - mean[("full", "recall")] for k, m in mean.items() if k[1:] == ("recall",)]


def derived(stage: str) -> list:
    """The numbers that the documentation computes from a report instead of copying them."""
    r = report(stage)
    if stage == "7":                                          # DBpedia, k = 1: PQ and RaBitQ against TurboQuant_mse, points
        methods = [r["datasets"][d]["runs"]["raw"]["methods"] for d in ("dbpedia1536", "dbpedia3072")]
        return [100 * (m[f"{x}_b{b}"]["recall"]["1"] - m[f"turboquant_mse_b{b}"]["recall"]["1"])
                for m in methods for b in (2, 4) for x in ("pq", "rabitq")]
    if stage == "7b":                                         # seconds per method, training and encoding together
        out = []
        for name, t in r["timing"].items():
            pq = report("7")["datasets"][name]["runs"]["raw"]["methods"]["pq_b4"]["runs"]
            cpu = t["cpu"]
            out += [np.mean([x["train_s"] + x["encode_s"] for x in pq]), cpu["rabitq_train_s"] + cpu["rabitq_encode_s"],
                    cpu.get("pq_faiss_train_s", 0) + cpu.get("pq_faiss_encode_s", 0)]
        return out
    if stage == "8a":                                         # A15: mean over the paper's three settings
        rows = r["run"]["niah"]
        pairs = [[x["recall"] for x in rows if x["config"].endswith(p)] for p in ("Kmse/Vmse", "Kprod/Vmse", "Kprod/Vprod")]
        return kv_answers(rows) + [np.mean(p) for p in pairs] + [sum("carried_from" in x for x in rows)]
    if stage == "8a2":
        return [v for m in r["run"]["models"].values() for v in kv_answers(m["niah"])]
    if stage == "8b":
        s, hours = r["longbench_summary"], [v / 3600 for v in r["run"]["model_seconds"].values()]
        full = s["full"]["average"]
        return kv_answers(r["run"]["niah"]) + [100 * v["average"] / full for v in s.values()] + [full - 1, full - 2] \
            + hours + [sum(hours)]
    if stage == "A1":
        models = r["splits"]["xml"]["models"]
        return [v / sum(models.values()) for v in models.values()]
    if stage == "A3":
        mem = [m["final"]["memory"] for m in r["models"].values()]
        return [r["corpus"]["identical_memory_texts"] / mem[0]["rows"]] + [m["truncated"] / m["rows"] for m in mem] \
            + [1 / (1 - m["rho"]) for m in mem] \
            + [sum(x["seconds"] for m in r["models"].values()                  # all GPU work, checks included
                   for x in (m["precision"], m["final"], m["final"]["memory"], m["final"]["queries"])) / 3600]
    if stage == "B2":                                         # fp32 bytes / RAM by the rule; the kill loop's fp16 capacity
        return [617_892 * 1024 * 4 / 248_879_568, r["kill_loop"]["budget"] // 2056]
    if stage == "B2b":
        q, g = (r["models"][m]["latency"]["repo"] for m in ("qwen3-0.6b", "gte-modernbert"))
        b2, fix, mem = (q[a]["median_ms"] for a in ("b2", "fix", "fix-mem"))
        return [b2 - mem, b2 - fix, fix - mem, g["fix-mem"]["p95_ms"] / g["fix"]["p95_ms"]]
    if stage == "C1":
        out = [sum(len(x) for x in ([0] * 1500 for m in r["models"].values() for _ in m["reproduction"]))]
        for key, m in r["models"].items():
            for f, x in m["forgetting"].items():              # points lost by random forgetting; L2 against random steps
                out += [100 * (m["all"]["L1"] - x["policies"][a]["hit5"]) for a in ("random-steps", "random-attempts")]
                out += [p["hit5_L2"] - x["random"]["L2"] for p in x["policies"].values()]
            out += [100 * x["L1"]["diff"] for x in report("C1 margin")["models"][key].values()]
            tuning = r["tuning"][key]["policies"]             # A3's questions: the five seeds, and Phase 1's formats
            steps = {f: np.mean([tuning[f"random-steps#{i}"][f] for i in range(5)]) for f in ("1/2", "1/4", "1/8", "1/16")}
            z = np.load(os.path.join(ROOT, "results", "a5", "per_question.npz"))
            at = z[f"{key}/a4/tq3/hit5_repo"][2][z[f"{key}/mask_L1"].astype(bool)].mean()
            out += [*steps.values(), at - steps["1/2"], at - steps["1/4"]]
        return out
    if stage == "C2":                                         # margins at 1/16 of the RAM and one per task, in points
        return [100 * b["L1"]["diff"] for m in r["models"].values()
                for b in (m["distinct_minus_plain"], *(m["margins"]["1/16"][o]["ours_minus_it"] for o in ("8-bit", "float16")))]
    return []


PAPER_7B = ("37.04", "597.25", "0.0007", "239.75", "2267.59", "0.0013", "494.42", "3957.19", "0.0021")
# (document, section or table row, reports it cites, {number: where it comes from})
SECTIONS = [
    ("docs/RESULTS.md", "## Stage 6 ", ("6",), {}),
    ("docs/RESULTS.md", "## Stage 7 ", ("7",), {"0.003": "largest gap between the two PQs: 0.0028"}),
    ("docs/RESULTS.md", "## Stage 7b ", ("7b", "7"), {
        **dict.fromkeys(PAPER_7B, "the paper's Table 2"), "2,600": "31.49 s / 0.0122 s, d = 200"}),
    ("docs/RESULTS.md", "## Stage 8a ", ("8a",), {}),
    ("docs/RESULTS.md", "## Stage 8a2 ", ("8a2", "8a"), {}),
    ("docs/RESULTS.md", "## Stage 8b ", ("8b", "8a2"), {"49.44": "the paper's Table 1", "50.06": "the paper's Table 1"}),
    ("docs/RESULTS.md", "## AgentMem A1 ", ("A1",), {
        "3.7": "model name", "3.5": "model name", "2,000": "length threshold", "1,000": "length of the memory text"}),
    ("docs/RESULTS.md", "## AgentMem A3 ", ("A3",), {}),
    ("docs/RESULTS.md", "## AgentMem A4 ", ("A4", "A3"), {
        "0.009": "PQ − TurboQuant at 2 bits, 0.4358 − 0.4273", "17.4": "17,421 ms", "1.2": "1.202e-6 s"}),
    ("docs/RESULTS.md", "## AgentMem A5 ", ("A5",), {"0.0014": "independent re-analysis, another bootstrap seed"}),
    ("docs/RESULTS.md", "## AgentMem B1 ", ("B1", "A4", "A5"), {
        "99.93": "1,499 of 1,500 questions", "2,048": "bytes per memory at fp16", "15.5": "2,048 / 132 bytes"}),
    ("docs/RESULTS.md", "## AgentMem B2 ", ("B2", "B2 cause", "B1", "A5"), {}),
    ("docs/RESULTS.md", "## AgentMem B2b ", ("B2b", "B2"), {"1.05": "bar fixed in the protocol, P2 §3"}),
    ("docs/RESULTS.md", "## AgentMem C1 ", ("C1", "C1 margin", "A4", "A5"), {}),
    ("docs/RESULTS.md", "## AgentMem C2 ", ("C2", "C2 followup", "C1", "C1 margin"), {}),
    (CONCLUSIONS, None, ("A3", "A4", "A5", "B1", "C1", "C1 margin", "C2"), {"2.5": "quantile", "97.5": "quantile"}),
    ("README.md", "## Main results", ("C2",), {
        "0.6": "model name", "3.2": "model name", "2.5": "bits", "3.5": "bits"}),
    ("README.md", "| 6 |", ("6",), {}),
    ("README.md", "| 7 |", ("7",), {}),
    ("README.md", "| 8a, 8a2 |", ("8a",), {"2.5": "model name"}),
    ("README.md", "| 8b |", ("8b",), {"3.2": "model name", "0.12": "50.61 − 50.49"}),
    ("README.md", "| A1–A3 |", ("A1",), {}),
    ("README.md", "| A4 |", ("A4",), {}),
    ("README.md", "| B1 |", ("B1",), {}),
    ("README.md", "| B2 |", ("B2",), {}),
    ("README.md", "| B2b |", ("B2b",), {}),
    ("README.md", "| C1 |", ("C1",), {}),
    ("README.md", "| C2 |", ("C2",), {}),
]
NUMBER = re.compile(r"(?<![\w.,§])[+−-]?(\d{1,3}(?:,\d{3})+|\d+\.\d+)(?:e-(\d+))?(?!\w|\.\d)(?:\s?(%|MB|GB|ms|minutes|h\b))?")
SCALES = {"%": 100, "MB": 1e-6, "GB": 1e-9, "ms": 1000, "minutes": 1 / 60, "h": 1 / 3600}


def section(doc: str, start: str | None) -> str:
    s = text(doc)
    if start is None:
        return s
    i = s.index("\n" + start) + 1
    j = s.find("\n## " if start.startswith("##") else "\n", i + 1)
    return s[i:j if j > 0 else None]


@functools.lru_cache(None)
def values(stage: str) -> list:
    """Absolute values of every number in a report, those inside its texts included, and of the derived ones."""
    out = [abs(float(v)) for v in derived(stage)]

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                walk(k)
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, str):
            out.extend(float(m.replace(",", "")) for m in re.findall(r"(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?(?:e-?\d+)?", o))
        elif isinstance(o, (int, float)) and not isinstance(o, bool) and math.isfinite(o):
            out.append(abs(float(o)))
    walk(report(stage))
    return sorted(set(out))


def unsupported(s: str, stages: tuple, stated: dict) -> list:
    s = re.sub(r"`[^`]*`|\]\([^)]*\)|\d{4}-\d\d-\d\d|§\d+(\.\d+)*", " ", s)                 # code, links, dates, sections
    bad = []
    for m in NUMBER.finditer(s):
        number, exponent, unit = m[1], int(m[2] or 0), m[3]
        if number in stated:
            continue
        digits = len(number.partition(".")[2]) + exponent
        v, half = float(number.replace(",", "")) * 10.0 ** -exponent, 0.5 * 10.0 ** -digits * (1 + 1e-6)
        found = False
        for scale in {1, SCALES.get(unit, 1)}:
            for stage in stages:
                known = values(stage)
                i = bisect.bisect_left(known, (v - half) / scale)
                found |= i < len(known) and known[i] <= (v + half) / scale
        if not found:
            bad.append(f"{m[0].strip()} in “…{s[max(0, m.start() - 50):m.end() + 20].strip()}…”".replace("\n", " "))
    return bad


@pytest.mark.parametrize("doc,start,stages,stated", SECTIONS, ids=[f"{d.split('/')[-1]}:{s}" for d, s, _, _ in SECTIONS])
def test_published_numbers_are_in_the_reports(doc, start, stages, stated):
    s = section(doc, start)
    assert not unsupported(s, stages, stated)
    unused = [n for n in stated if n not in s]
    assert not unused, f"listed in SECTIONS but no longer written: {unused}"


def test_a_wrong_number_is_caught():
    s = section("docs/RESULTS.md", "## AgentMem B2b ")
    assert unsupported(s.replace("**5.52 (27.05)**", "**5.57 (27.05)**"), ("B2b", "B2"), {"1.05": ""})


def test_every_results_section_is_checked():
    sections = re.findall(r"^## .*", text("docs/RESULTS.md"), re.M)
    starts = [s for d, s, _, _ in SECTIONS if d == "docs/RESULTS.md"]
    assert [h for h in sections if sum(h.startswith(s) for s in starts) != 1] == []


def test_check_counts():
    """Passed checks, as published in results/README.md (every stage), RESULTS and the README."""
    counts = {}
    for stage in REPORTS:
        if stage not in ("B2 cause", "C1 margin", "C2 followup"):
            checks = report(stage)["checks"]
            counts[stage] = (sum(bool(c["pass"]) for c in checks), len(checks))
    rows = {r[0]: r for r in table("results/README.md")}
    assert {s: tuple(int(x) for x in rows[s][4].split(" / ")) for s in rows} == counts
    for doc, start, stages, _ in SECTIONS:
        if doc == "docs/RESULTS.md":
            m = re.search(r"(\d+) / (\d+) checks pass|All (\d+) checks\s+pass", section(doc, start))
            assert m, start
            assert tuple(int(x) for x in ((m[1], m[2]) if m[1] else (m[3], m[3]))) == counts[stages[0]], start
    total = sum(counts[s][1] for s in "12345")
    assert f"all {total} checks pass" in text("README.md")


# ---------------------------------------------------------------------------------- code versions
def table(doc: str) -> list:
    """Rows of the first table of a document, as lists of cells without code marks."""
    lines = [ln for ln in text(doc).split("\n") if ln.startswith("|")]
    return [[c.strip().strip("`") for c in ln.strip("|").split("|")] for ln in lines[2:]]


VERSION_CODE = {"8a": "stage8a_report", "8a2": "stage8a2_report", "8b": "stage8b_report", "A1": "stage_a1_audit",
                "A3": "stage_a3", "A4": "stage_a4", "A5": "stage_a5", "B1": "stage_b1", "B2": "stage_b2", "B2b": "stage_b2b",
                "C1": "stage_c1", "C2": "stage_c2"}


def reported_version(stage: str) -> str:
    r = report(stage)
    if stage == "8a":
        return r["run"]["niah"][0]["version"][:16]
    if stage == "8a2":
        return r["run"]["models"]["qwen2.5-3b"]["niah"][0]["version"][:16]
    return (r["run"]["version"] if stage == "8b" else r["meta"]["version"] if stage == "A1" else r["version"])[:16]


def test_notebooks_hold_the_code_that_produced_the_reports():
    """Writing the notebooks' files in run order gives, after each notebook, the code version stored in its report."""
    files, seen = {}, {}
    for stage, notebook, _, version, _ in table("results/README.md"):
        for cell in json.loads(text(f"notebooks/{notebook}.ipynb"))["cells"]:
            source = "".join(cell["source"])
            if source.startswith("%%writefile"):
                head, _, body = source.partition("\n")
                files[head.split()[-1]] = body.rstrip("\n") + "\n"
        if stage not in VERSION_CODE:
            assert version == "—"
            continue
        code = files[f"experiments/{VERSION_CODE[stage]}.py"]
        # LongBench's own files are embedded in base64; they are vendored unchanged, so the repository's copy is used.
        names = re.findall(r'"([^"]+)"', re.search(r"def code_version\(\).*?for rel in \((.*?)\):\n", code, re.S)[1])
        h = hashlib.sha256("".join(files[n] if n in files else text(n) for n in names).encode())
        if stage == "A1":                                                      # its version covers the data revisions too
            h.update("".join(re.search(rf'^{k} = "(\w+)"', files["experiments/swesmith.py"], re.M)[1]
                             for k in ("TRAJ_REV", "TASK_REV")).encode())
        seen[stage] = h.hexdigest()[:16]
        assert seen[stage] == reported_version(stage) == version, stage
    assert set(seen) == set(VERSION_CODE)


# ---------------------------------------------------------------------------------- links, paths, tests, packaging
DOCS = ["README.md", "CHANGELOG.md", "results/README.md"] + sorted(
    f"docs/{f}" for f in os.listdir(os.path.join(ROOT, "docs")))


@pytest.mark.parametrize("doc", DOCS)
def test_links_paths_and_test_names_exist(doc):
    s = text(doc)
    links = [ln.split("#")[0] for ln in re.findall(r"\]\(([^)\s]+)\)", s) if not ln.startswith(("http", "#"))]
    missing = [ln for ln in links if ln and not os.path.exists(os.path.join(ROOT, os.path.dirname(doc), ln))]
    if doc != "CHANGELOG.md":                                                  # it also names what was removed
        paths = re.findall(r"`((?:agentmem|docs|experiments|notebooks|results|tests|tools|turboquant)/[\w./-]+\.(?:py|c|md|json|ipynb|npz|png|csv))`", s)
        missing += [p for p in paths if not os.path.exists(os.path.join(ROOT, p)) ]
    names = set(re.findall(r"`(?:test_\w+\.py::)?(test_\w+)`", s))
    missing += [n for n in names if not re.search(rf"def {n}\b", all_tests())]
    assert not missing


@functools.lru_cache(None)
def all_tests() -> str:
    return "\n".join(text(f"tests/{f}") for f in os.listdir(os.path.join(ROOT, "tests")) if f.endswith(".py"))


def test_package_holds_every_library_file():
    """A normal install must contain what the library reads (cpu_search.c was once missing from it)."""
    project = tomllib.loads(text("pyproject.toml"))
    data = project["tool"]["setuptools"]["package-data"]
    assert project["tool"]["setuptools"]["packages"]["find"]["include"] == ["turboquant*", "agentmem*"]
    for package in ("turboquant", "agentmem"):
        other = [f for f in os.listdir(os.path.join(ROOT, package)) if not f.endswith(".py") and f != "__pycache__"]
        assert sorted(other) == sorted(data.get(package, []))
    from turboquant import __version__
    assert __version__ == project["project"]["version"]
    assert f"\nversion: {__version__}\n" in text("CITATION.cff")


def test_readme_examples_run():
    env = {**os.environ, "PYTHONPATH": ROOT}
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "run_readme_examples.py")], capture_output=True,
                       text=True, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "100.0 bytes per vector" in r.stdout
