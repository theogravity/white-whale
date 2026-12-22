#!/usr/bin/env python3
"""Session hyperflare-20261221: the compact tables of BENCHMARKS.md's "White Whale vs Hyperflare" section, from
cmp/three_way.json and matrix-cmp.json (bold: the leader of the three, nothing within 2 %). Usage: python3 -I bench_section_tables.py"""
import json
from pathlib import Path
H = Path(__file__).resolve().parent
T = json.loads((H / "cmp" / "three_way.json").read_text()); M = json.loads((H / "matrix-cmp.json").read_text())
SEL = [  # (three_way row, label, decimals)
    ("Cold prefill rate 60k (tok/s, mean of seed sets a and b)", "Cold prefill 60k (tok/s)", 0),
    ("Cold prefill rate 196k (tok/s)", "Cold prefill 196k (tok/s)", 0),
    ("Cold prefill rate 505k (tok/s)", "Cold prefill 505k (tok/s)", 0),
    ("Cold TTFT 60k (s)", "Cold TTFT 60k (s)", 2), ("Cold TTFT 196k (s)", "Cold TTFT 196k (s)", 2),
    ("Cold TTFT 505k (s)", "Cold TTFT 505k (s)", 2),
    ("Warm exact-repeat TTFT 505k (s)", "Warm exact-repeat TTFT 505k (s)", 3),
    ("Six-client 404k cold prime: last first token (s)", "Six-client 404k prime, last first token (s)", 1),
    ("C1 404k coding decode, mean of waves 1-2 (tok/s)", "C1 404k decode (tok/s)", 1),
    ("C6 404k coding decode, mean of waves 1-2 (tok/s)", "C6 404k decode (tok/s)", 1),
    ("25.6k edits C1, measured wave (tok/s)", "25.6k edits C1 (tok/s)", 1),
    ("25.6k edits C6, measured wave (tok/s)", "25.6k edits C6 (tok/s)", 1),
    ("25.6k edits C6, measured wave, median first token (s)", "25.6k edits C6, median first token (s)", 2),
    ("Short coding decode C4 (tok/s)", "Short coding decode C4 (tok/s)", 1),
    ("Short coding decode C6 (tok/s)", "Short coding decode C6 (tok/s)", 1),
    ("400k essays pass 1: decode, mean of 2 waves (tok/s)", "400k essays decode, cold pass (tok/s)", 1),
    ("400k essays pass 2: restore six cached ~401k (s)", "400k essays, restore six cached contexts (s)", 2),
    ("Planning C1, T = 0 (tok/s; Hyperflare samples at T = 1)", "Planning C1, T = 0 (tok/s; Hyperflare sampled at T = 1)", 1),
    ("Planning C1, T = 1, seed base 1000 (tok/s)", "Planning C1, T = 1, seed base 1000 (tok/s)", 1),
    ("Planning C3, T = 1, aggregate (tok/s)", "Planning C3, T = 1, aggregate (tok/s)", 1),
    ("Default (code) set C1, T = 0 (tok/s; Hyperflare samples at T = 1)", "Default set C1, T = 0 (tok/s; Hyperflare sampled at T = 1)", 1),
    ("Default set C1, T = 1, seed base 20261210 (tok/s)", "Default set C1, T = 1 (tok/s)", 1),
    ("Agent turns: tool turns, median TTFT (s)", "Agent turns, tool, median TTFT (s)", 3),
    ("Agent turns: user turns, median TTFT (s)", "Agent turns, user, median TTFT (s)", 3),
    ("400k needles: hits of 5", "400k needles (hits of 5)", 0),
    ("Boot to serving (s)", "Boot to serving (s)", 0),
]
def lead(vals, kind):
    have = {k: v for k, v in vals.items() if v is not None}
    o = sorted(have, key=have.get, reverse=(kind == "r"))
    return o[0] if len(o) > 1 and have[o[1]] and abs(have[o[0]] - have[o[1]]) / have[o[1]] * 100 >= 2 else None
print("| Measure | Hyperflare (2.65 bpw) | White Whale (3 bpw) | vLLM (3 bpw) | Δ Hyperflare vs White Whale |")
print("|---|---:|---:|---:|---:|")
for key, lab, nd in SEL:
    r = T[key]; v = {"h": r["hyperflare"]["mean"], "n": r["white_whale"]["mean"], "v": r["vllm"]["mean"]}
    L = lead(v, r["kind"])
    c = {k: "-" if x is None else (f"**{x:,.{nd}f}**" if k == L else f"{x:,.{nd}f}") for k, x in v.items()}
    vs = " (V1)" if r["vllm"]["basis"] == "V1" else ""
    d = r["delta_vs_ww_pct"]
    print(f"| {lab} | {c['h']} | {c['n']} | {c['v']}{vs} | {'-' if d is None else f'{d:+.0f} %'} |")
print()
print("| Context | | C1 | C2 | C3 | C4 | C5 | C6 |")
print("|---|---|---:|---:|---:|---:|---:|---:|")
for ctx in ["4k", "25k", "32k", "128k", "400k"]:
    rows = {"Hyperflare (2.65 bpw)": [], "White Whale (3 bpw)": [], "Δ": []}
    for c in "123456":
        x = M[f"{ctx}:C{c}"]; h, n, vl = x["hyperflare"], x["white_whale"], x["vllm"]
        L = lead({"h": h, "n": n}, "r")
        rows["Hyperflare (2.65 bpw)"].append("n/a" if h is None else (f"**{h:,.0f}**" if L == "h" else f"{h:,.0f}"))
        rows["White Whale (3 bpw)"].append("n/a" if n is None else (f"**{n:,.0f}**" if L == "n" else f"{n:,.0f}"))
        rows["Δ"].append("-" if h is None else f"{(h - n) / n * 100:+.0f} %")
    first = True
    for name, cells in rows.items():
        print(f"| {'~' + ctx if first else ''} | {name} | " + " | ".join(cells) + " |"); first = False
