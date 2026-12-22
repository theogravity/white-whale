#!/usr/bin/env python3
"""Session hyperflare-tiers-20261221: the report's tables from old_new.json (run old_new_tbl.py first). Bold: the leader
of Hyperflare with White Whale-matched tiers and White Whale (higher rate, lower time), nothing within 2 %. Columns
carry the bit width. Usage: python3 -I report_tables.py"""
import json
from pathlib import Path

D = json.loads((Path(__file__).resolve().parent / "old_new.json").read_text())


def nd(v):
    return 0 if abs(v) >= 100 else 1 if abs(v) >= 10 else 2 if abs(v) >= 1 else 3


def f(v, k):
    return "n/a" if v is None else f"{v:,.{k}f}"


def p(v):
    return "-" if v is None else f"{v:+.1f} %"


def bold(a, b, kind):
    if a is None or b is None or b == 0 or abs(a - b) / abs(b) <= 0.02:
        return False, False
    new_wins = a > b if kind == "r" else a < b
    return new_wins, not new_wins


print("| Fixture | Hyperflare (2.65 bpw), card tiers | Hyperflare (2.65 bpw), WW-matched tiers, H1 / H2 | Hyperflare (2.65 bpw), WW-matched, mean | White Whale (3 bpw) | Δ new vs card tiers | Δ new vs White Whale |")
print("|---|---:|---:|---:|---:|---:|---:|")
for row, r in D["suite"].items():
    if row.startswith("400k needles: hits"):
        kind = "r"
    else:
        kind = r["kind"]
    k = nd(r["white_whale"] if r["white_whale"] is not None else r["old"])
    bn, bw = bold(r["new"], r["white_whale"], kind) if not row.startswith("400k needles: hits") else (False, False)
    runs = " / ".join(f(x, k) for x in r["new_runs"]) or "n/a"
    nv = f(r["new"], k); wv = f(r["white_whale"], k)
    print(f"| {row} | {f(r['old'], k)} | {runs} | {'**' + nv + '**' if bn else nv} | {'**' + wv + '**' if bw else wv} | "
          f"{p(r['delta_new_vs_old_pct'])} | {p(r['delta_new_vs_ww_pct'])} |")
print()
print("| Context | C | Hyperflare (2.65 bpw), card tiers | Valid waves card | Hyperflare (2.65 bpw), WW-matched tiers | Valid waves new | White Whale (3 bpw) | Δ new vs card tiers | Δ new vs White Whale | Per client: new / White Whale |")
print("|---|---:|---:|---|---:|---|---:|---:|---:|---|")
for cell, r in D["matrix"].items():
    ctx, c = cell.split(":")
    bn, bw = bold(r["new"], r["white_whale"], "r")
    nv, wv = f(r["new"], 0), f(r["white_whale"], 0)
    vo = " / ".join(map(str, r["valid_old"] or [])); vn = " / ".join(map(str, r["valid_new"] or []))
    print(f"| ~{ctx} | {c[1:]} | {f(r['old'], 0)} | {vo} | {'**' + nv + '**' if bn else nv} | {vn} | {'**' + wv + '**' if bw else wv} | "
          f"{p(r['delta_new_vs_old_pct'])} | {p(r['delta_new_vs_ww_pct'])} | {f(r['per_client_new'], 0)} / {f(r['per_client_ww'], 0)} |")
