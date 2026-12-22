#!/usr/bin/env python3
"""Session cmp-20261221: decode-matrix summary: White Whale M1 / M2 (this session) against vLLM V1b / V2 (session
decode-matrix, 2026-12-16) and against White Whale N1 / N2 of 2026-12-16; run-to-run spread; first tokens and primes.
Reads matrix.json (this dir, analysis/decode_matrix.py --json) and ../session-decode-matrix-20261216/matrix.json."""
import json
from pathlib import Path
from statistics import mean
here = Path(__file__).resolve().parent
m = json.load(open(here / "matrix.json")); o = json.load(open(here.parent / "session-decode-matrix-20261216" / "matrix.json"))
C = ["4k", "25k", "32k", "128k", "400k"]; K = [str(c) for c in range(1, 7)]
def mm(d, runs, ctx, c, f="agg"):
    return mean(d[r][ctx]["cells"][c][f] for r in runs)
for f in ("agg", "client"):
    ds = {(ctx, c): (mm(m, ["M1", "M2"], ctx, c, f) - mm(o, ["V1b", "V2"], ctx, c, f)) / mm(o, ["V1b", "V2"], ctx, c, f) * 100 for ctx in C for c in K}
    ch = {(ctx, c): (mm(m, ["M1", "M2"], ctx, c, f) - mm(o, ["N1", "N2"], ctx, c, f)) / mm(o, ["N1", "N2"], ctx, c, f) * 100 for ctx in C for c in K}
    print(f"[{f}] vs vLLM: all {min(ds.values()):+.1f} to {max(ds.values()):+.1f} %; C1 {min(ds[x, '1'] for x in C):+.1f} to {max(ds[x, '1'] for x in C):+.1f} %; "
          f"C6 {min(ds[x, '6'] for x in C):+.1f} to {max(ds[x, '6'] for x in C):+.1f} %; C5 {min(ds[x, '5'] for x in C):+.1f} to {max(ds[x, '5'] for x in C):+.1f} %")
    print(f"[{f}] vs White Whale 2026-12-16: {min(ch.values()):+.1f} to {max(ch.values()):+.1f} % (mean {mean(ch.values()):+.2f} %)")
sp = {(ctx, c): abs(m["M1"][ctx]["cells"][c]["agg"] - m["M2"][ctx]["cells"][c]["agg"]) / mm(m, ["M1", "M2"], ctx, c) * 100 for ctx in C for c in K}
w = max(sp, key=sp.get)
print(f"run-to-run spread M1/M2 (agg): max {sp[w]:.1f} % ({w}), mean {mean(sp.values()):.2f} %")
ww = [mm(m, ["M1", "M2"], x, c) for x in C for c in K]
print(f"White Whale aggregate range {min(ww):.0f}-{max(ww):.0f}; C1 {min(mm(m,['M1','M2'],x,'1') for x in C):.0f}-{max(mm(m,['M1','M2'],x,'1') for x in C):.0f}; C6 {min(mm(m,['M1','M2'],x,'6') for x in C):.0f}-{max(mm(m,['M1','M2'],x,'6') for x in C):.0f}")
pc = [mm(m, ["M1", "M2"], x, c, "client") for x in C for c in K]
print(f"White Whale per-client range {min(pc):.0f}-{max(pc):.0f}")
for x in C:
    t = sorted(mm(m, ["M1", "M2"], x, c, "ttft") for c in K)
    print(f"{x}: warm first token median over C1-C6 {(t[2]+t[3])/2:.2f} s; prime last first token M1/M2 {m['M1'][x]['prime']['last_first_s']:.1f} / {m['M2'][x]['prime']['last_first_s']:.1f} s (12-16 N1/N2 {o['N1'][x]['prime']['last_first_s']:.1f} / {o['N2'][x]['prime']['last_first_s']:.1f}; V1b/V2 {o['V1b'][x]['prime']['last_first_s']:.1f} / {o['V2'][x]['prime']['last_first_s']:.1f})")
    print(f"   C5->C6 agg {(mm(m,['M1','M2'],x,'6')-mm(m,['M1','M2'],x,'5'))/mm(m,['M1','M2'],x,'5')*100:+.1f} %")
