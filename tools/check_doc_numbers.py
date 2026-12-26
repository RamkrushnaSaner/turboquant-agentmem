"""Check that every decimal number in the Phase 1 conclusions (and the A5–B2 parts of RESULTS / README) is in a report.

    python tools/check_doc_numbers.py

A number written with k decimals passes when some value in results/a3 – b2's report.json rounds to it (as is, as
a percentage ×100, or in MB / GB for byte counts), with or without its sign. Numbers that are not in a report are
listed in ALLOWED with where they come from. Integers without separators (counts such as "3 of 4", depths, budgets)
are not checked. A sanity net against typos, not a proof: each number was also read against the report by hand.
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORTS = ["results/a3/report.json", "results/a4/report.json", "results/a5/report.json", "results/b1/report.json",
           "results/b2/report.json", "results/b2/cpu_diagnosis.json",
           "results/b2b/report.json"]
ALLOWED = {
    "0.01": "held-out regret tolerance, protocol §16",
    "0.95": "G2's Recall@5 bar, protocol",
    "0.0014": "independent re-analysis: largest interval-end difference, all-question comparisons (other seed)",
    "0.011": "independent re-analysis: largest interval-end difference, fragile questions (other seed); also A5 gte 4 bits",
    "0.7": "A4 systems: re-check from disk 213.5 ms − index 212.8 ms",
    "617,892": "memories (A3 / A4 n)", "1,295": "questions with a relevant memory", "1,000": "halvings, protocol §16",
    "1,024": "Qwen3 dimension", "2,000": "bootstrap resamples, protocol §14",
    "2.5": "interval quantile", "97.5": "interval quantile",
    "99.93": "B1: share of questions identical to A5 without re-check, 1,499 / 1,500 (report: 0.9993333)",
    "1.5e-6": "B1: largest kernel-vs-float64 difference (report: 1.46e-6)",
    "0.5": "B1: re-check cost, warm − plain medians, largest 0.47 ms (gte, 1 bit)",
    "1.2": "B1: cold − warm medians, largest 1.23 ms (gte, 1 bit)",
    "320": "T4 memory bandwidth, NVIDIA's specification (GB/s)",
    "30": "B1: codes read per second, plain 3 bits Qwen3: 617,892 × 384 B / 7.91 ms = 30.0 GB/s",
    "5.3": "B1: fp16 bytes / 3-bit bytes per memory, 2,048 / 388",
    "15.5": "B1: fp16 bytes / 1-bit bytes per memory, 2,048 / 132",
    "2,048": "fp16 bytes per memory at d = 1,024", "1,380": "B1 timed questions", "1,500": "questions",
    "14.6": "B2: stage time 875.9 s / 60",
    "10.2": "B2: fp32 bytes / RAM by the rule, Qwen3: 617,892 × 1,024 × 4 / 248,879,568 = 10.17",
    "0.65": "B2: CPU whole-memory median per memory, 400.23 ms / 617,892 = 0.648 µs",
    "1.58": "B2: CPU within-repository median / median repository size, 11.988 ms / 7,583 = 1.58 µs",
    "2.4": "B2: 1.58 / 0.648 = 2.44",
    "4.9": "B2: 7,583 × 0.648 µs = 4.91 ms",
    "28.5": "B2b: stage time 1,709.0 s / 60",
    "6.42": "B2b: b2 − fix-mem, 11.940 − 5.519", "4.71": "B2b: b2 − fix, 11.940 − 7.226", "1.71": "B2b: fix − fix-mem, 7.226 − 5.519",
    "1.33": "B2b: gte memory-wise / plane-wise median, 5.767 / 4.326", "1.20": "B2b: gte the same, p95, 26.882 / 22.315 = 1.205",
    "1.05": "B2b: layout rule's bar, protocol P2 §3",
    "15,937": "B2: kill-loop budget 32,768,000 / 2,056 fp16 bytes per memory (floor)",
}
SECTIONS = [("docs/AGENTMEM_P1_CONCLUSIONS.md", None), ("docs/RESULTS.md", "## AgentMem A5"),
            ("README.md", "| A5 |"), ("docs/RESULTS.md", "## AgentMem B1"), ("README.md", "| B1 |"),
            ("docs/RESULTS.md", "## AgentMem B2 "), ("README.md", "| B2 |"),
            ("docs/RESULTS.md", "## AgentMem B2b"), ("README.md", "| B2b |")]
TOKEN = re.compile(r"(?<![\w.])([+−-]?\d{1,3}(?:,\d{3})+|[+−-]?\d+\.\d+)(\s?%|\s?MB|\s?GB)?")


def values() -> list:
    out = []

    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, (int, float)) and not isinstance(o, bool):
            out.append(float(o))
    for p in REPORTS:
        walk(json.load(open(os.path.join(ROOT, p))))
    return out


def text_of(path: str, start: str | None) -> str:
    s = open(os.path.join(ROOT, path), encoding="utf-8").read()
    if start is None:
        return s
    i = s.index(start)
    j = s.find("\n## ", i + 3) if start.startswith("##") else s.find("\n", i)
    return s[i:j if j > 0 else None]


def matches(tok: str, unit: str, vals: list) -> bool:
    t = tok.replace("−", "-").replace(",", "")
    dec = len(t.split(".")[1]) if "." in t else 0
    x = float(t)
    unit = (unit or "").strip()
    for v in vals:
        for w in ({"%": [v * 100], "MB": [v / 1e6], "GB": [v / 1e9]}.get(unit, [v, v * 100]) if unit else [v]):
            for c in (w, -w):
                if round(c, dec) == x or (dec and round(c, dec) == abs(x) and not t.startswith(("+", "-"))):
                    return True
    return False


def main() -> int:
    vals = values()
    bad, n = [], 0
    for path, start in SECTIONS:
        for line_no, line in enumerate(text_of(path, start).splitlines(), 1):
            for m in TOKEN.finditer(line):
                tok, unit = m.group(1), m.group(2)
                n += 1
                plain = tok.lstrip("+−-")
                if plain in ALLOWED or tok in ALLOWED:
                    continue
                if not matches(tok, unit, vals):
                    bad.append(f"{path}: {tok}{unit or ''}  ← …{line.strip()[:90]}…")
    print(f"{n} numbers checked against {len(vals)} report values; {len(bad)} not found")
    for b in bad:
        print("  NOT FOUND", b)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
