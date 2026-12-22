#!/usr/bin/env python3
"""Session hyperflare-20261221: decode matrix, Hyperflare HM1 / HM2 (this session, runs/ via analysis/decode_matrix.py
--json matrix.json) against White Whale M1 / M2 (session cmp-20261221, its matrix.json) and vLLM V1b / V2 (session
decode-matrix-20261216, its matrix.json). Per cell: aggregate tok/s mean over the runs that have the cell (Hyperflare: a
cell is missing when no measured wave passed the fixture's overlap rule), valid measured waves per Hyperflare run, the
mean first-token spread (s) of Hyperflare's measured waves, Δ % against White Whale and vLLM.
Prints markdown and writes matrix-cmp.json. Usage: python3 -I matrix_cmp.py"""
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
A = HERE.parent
HF = json.loads((HERE / "matrix.json").read_text())
WW = json.loads((A / "session-cmp-20261221" / "matrix.json").read_text())
VL = json.loads((A / "session-decode-matrix-20261216" / "matrix.json").read_text())
H, N, V = [r for r in ("HM1", "HM2") if r in HF], ["M1", "M2"], ["V1b", "V2"]
CTX = ["4k", "25k", "32k", "128k", "400k"]
C = [str(c) for c in range(1, 7)]


def m(d, runs, ctx, c, f="agg"):
    v = [d[r][ctx]["cells"][c][f] for r in runs if d[r][ctx]["cells"].get(c)]
    return mean(v) if v else None


out = {}
print("| Context | C | Hyperflare (2.65 bpw) | valid waves (per run) | first-token spread s | White Whale (3 bpw) | vLLM (3 bpw) | Δ HF vs WW | Δ HF vs vLLM | per-client HF / WW / vLLM |")
print("|---|---:|---:|---|---:|---:|---:|---:|---:|---|")
for ctx in CTX:
    for c in C:
        h, n, v = m(HF, H, ctx, c), m(WW, N, ctx, c), m(VL, V, ctx, c)
        waves = [((HF[r][ctx]["cells"].get(c) or {}).get("waves") or 0) for r in H]
        spread = m(HF, H, ctx, c, "first_spread_s")
        dw = (h - n) / n * 100 if h is not None and n else None
        dv = (h - v) / v * 100 if h is not None and v else None
        vals = {"h": h, "n": n, "v": v}
        have = {k: x for k, x in vals.items() if x is not None}
        o = sorted(have, key=have.get, reverse=True)
        lead = o[0] if len(o) > 1 and abs(have[o[0]] - have[o[1]]) / have[o[1]] * 100 >= 2 else None
        cell = {k: "n/a" if x is None else (f"**{x:,.0f}**" if k == lead else f"{x:,.0f}") for k, x in vals.items()}
        pc = [m(HF, H, ctx, c, "client"), m(WW, N, ctx, c, "client"), m(VL, V, ctx, c, "client")]
        pcs = " / ".join("n/a" if x is None else f"{x:,.0f}" for x in pc)
        out[f"{ctx}:C{c}"] = dict(hyperflare=h, white_whale=n, vllm=v, hyperflare_valid_waves=waves,
                                  per_client=dict(hyperflare=pc[0], white_whale=pc[1], vllm=pc[2]),
                                  hyperflare_first_spread_s=spread, delta_vs_ww_pct=dw, delta_vs_vllm_pct=dv)
        print(f"| ~{ctx} | {c} | {cell['h']} | {' / '.join(map(str, waves))} | {'-' if spread is None else f'{spread:.1f}'} | "
              f"{cell['n']} | {cell['v']} | {'-' if dw is None else f'{dw:+.1f} %'} | {'-' if dv is None else f'{dv:+.1f} %'} | {pcs} |")
(HERE / "matrix-cmp.json").write_text(json.dumps(out, indent=1))
