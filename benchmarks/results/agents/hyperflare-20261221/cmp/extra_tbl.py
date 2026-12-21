#!/usr/bin/env python3
"""Session cmp-20261221: cmp-20261220's extra_tbl.py, bold = the leader against V1 only (higher rate, lower time; none
when |Δ against V1| < 2 %). Session cmp-20261220 extra rows (from runs.jsonl, final_tbl.py's output): cold prefill rates per run (prompt tokens /
TTFT, mean of seed sets a and b; old cmp-1214 rows used the same definition), and for every prefill-dominated row the
Delta against vLLM run V1 alone (V2 ran with the Engram tables 40-43 % resident against V1's 71-73 %).
Delta % = (White Whale mean - vLLM value) / vLLM value. Usage: python3 -I extra_tbl.py <dir>"""
import json, sys
from pathlib import Path
from statistics import mean
d = Path(sys.argv[1])
R = {r["label"]: r for r in map(json.loads, (d / "runs.jsonl").read_text().splitlines())}
N, V = ["N1", "N2"], ["V1", "V2"]
rate = lambda sz: lambda r: mean([r[f"pa_{sz}_rate"], r[f"pb_{sz}_rate"]])
ttft = lambda sz: lambda r: mean([r[f"pa_{sz}_ttft"], r[f"pb_{sz}_ttft"]])
rows = [(f"Cold prefill rate {sz} (tok/s)", rate(sz), "{:,.0f}") for sz in ("60k", "196k", "505k")]
rows += [(f"Cold TTFT {sz} (s)", ttft(sz), "{:.2f}") for sz in ("60k", "196k", "505k")]
rows += [("Six-client 404k prime: last first token (s)", lambda r: r["prime_last_ttft"], "{:.1f}"),
         ("Prime aggregate prefill rate (tok/s)", lambda r: r["prime_rate"], "{:,.0f}"),
         ("Second cold 6 x 404k (C6 wave 0, s)", lambda r: r["c6_w0_ttft_max"], "{:.1f}"),
         ("400k essays pass 1: cold prime (s)", lambda r: r["e400k_prime_s"], "{:.1f}"),
         ("400k needles: mean s per request", lambda r: mean(map(float, r["n400_s"])) if isinstance(r["n400_s"], list) else None, "{:.1f}")]
print("| Row | WW N1 / N2 | WW mean | vLLM V1 / V2 | vLLM mean | Δ % (means) | Δ % against V1 |")
print("|---|---:|---:|---:|---:|---:|---:|")
for name, f, fmt in rows:
    try:
        n = [f(R[x]) for x in N]; v = [f(R[x]) for x in V]
    except Exception as e:
        print(f"| {name} | n/a ({e}) |"); continue
    nm, vm = mean(n), mean(v)
    d1 = 100 * (nm - v[0]) / v[0]; rate = "tok/s" in name
    lead = None if abs(d1) < 2 else ("ww" if (d1 > 0) == rate else "v")
    fn = f"**{fmt.format(nm)}**" if lead == "ww" else fmt.format(nm); f1 = f"**{fmt.format(v[0])}**" if lead == "v" else fmt.format(v[0])
    print(f"| {name} | {' / '.join(fmt.format(x) for x in n)} | {fn} | {f1} / {fmt.format(v[1])} | "
          f"{fmt.format(vm)} | {100 * (nm - vm) / vm:+.1f} % | {d1:+.1f} % |")
