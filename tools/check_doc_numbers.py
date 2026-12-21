"""Check that every decimal number in the Phase 1 conclusions (and the A5 parts of RESULTS / README) appears in a report.

    python tools/check_doc_numbers.py

A number written with k decimals passes when some value in results/a3, a4 or a5's report.json rounds to it (as is, as
a percentage ×100, or in MB / GB for byte counts), with or without its sign. Numbers that are not in a report are
listed in ALLOWED with where they come from. Integers without separators (counts such as "3 of 4", depths, budgets)
are not checked. A sanity net against typos, not a proof: each number was also read against the report by hand.
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORTS = ["results/a3/report.json", "results/a4/report.json", "results/a5/report.json"]
ALLOWED = {
    "0.01": "held-out regret tolerance, protocol §16",
    "0.95": "G2's Recall@5 bar, protocol",
    "0.0014": "independent re-analysis: largest interval-end difference, all-question comparisons (other seed)",
    "0.011": "independent re-analysis: largest interval-end difference, fragile questions (other seed); also A5 gte 4 bits",
    "0.7": "A4 systems: re-check from disk 213.5 ms − index 212.8 ms",
    "617,892": "memories (A3 / A4 n)", "1,295": "questions with a relevant memory", "1,000": "halvings, protocol §16",
    "1,024": "Qwen3 dimension", "2,000": "bootstrap resamples, protocol §14",
    "2.5": "interval quantile", "97.5": "interval quantile",
}
SECTIONS = [("docs/AGENTMEM_P1_CONCLUSIONS.md", None), ("docs/RESULTS.md", "## AgentMem A5"),
            ("README.md", "| A5 |")]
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
