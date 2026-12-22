#!/usr/bin/env python3
"""Session hyperflare-20261221: three-way comparison table. Hyperflare H1 / H2 (this session) against White Whale N1 / N2
(session cmp-20261221) and vLLM V1 / V2 (session cmp-20261220, recomputed in cmp-20261221's runs.jsonl / app_runs.jsonl).
Rows and getters: session cmp-20261221's two_run_tbl.py. Per row: the three means, Δ % of Hyperflare against White Whale
and against vLLM (Δ = (Hyperflare - other) / other; time rows: negative = Hyperflare faster; rate rows: positive =
Hyperflare faster). Prefill-dominated rows compare with vLLM's like-for-like run V1 (cmp-20261221's convention), every
other row with the V1 / V2 mean. Bold: the leading engine of the three (higher rate, lower time), nothing when the best
two are within 2 %. Also writes three_way.json (engine -> row -> mean, run values).
Usage: python3 -I three_way_tbl.py            (paths fixed: this dir and ../../session-cmp-20261221/cmp)"""
import json
import sys
from pathlib import Path
from statistics import mean

HD = Path(__file__).resolve().parent
WD = HD.parents[1] / "session-cmp-20261221" / "cmp"
H, N, V = ["H1", "H2"], ["N1", "N2"], ["V1", "V2"]


def load(d, name):
    p = d / name
    return {r["label"]: r for r in map(json.loads, p.read_text().splitlines())} if p.exists() else {}


RUNS = load(WD, "runs.jsonl") | load(HD, "runs.jsonl")
APPS = load(WD, "app_runs.jsonl") | load(HD, "app_runs.jsonl")
VD = HD.parents[1] / "session-cmp-20261220" / "cmp"  # vLLM's raw client files (cmp-20261221 linked them, not committed)
DIR = {L: (HD if L.startswith("H") else VD if L.startswith("V") else WD) for L in H + N + V}


def cold(sz):
    return lambda L: mean([RUNS[L][f"pa_{sz}_ttft"], RUNS[L][f"pb_{sz}_ttft"]])


def coldrate(sz):
    return lambda L: mean([RUNS[L][f"pa_{sz}_rate"], RUNS[L][f"pb_{sz}_rate"]])


def arm(a, k="decode_tok_s"):
    return lambda L: ((APPS.get(L) or {}).get("arms", {}).get(a) or {}).get(k)


def turn(c):
    return lambda L: (((APPS.get(L) or {}).get("turn") or {}).get(c) or {}).get("median")


def cold25(L):
    p = DIR[L] / f"{L}-c6-25k-c6.jsonl"
    if not p.exists():
        return None
    w = [json.loads(x) for x in p.read_text().splitlines() if x.startswith("{")]
    w = [x for x in w if "rows" in x and x.get("wave") == 0]
    return max(y["first_s"] - y["began_s"] for y in w[0]["rows"]) if w else None


def run(k):
    return lambda L: (RUNS.get(L) or {}).get(k)


def runf(f):
    def g(L):
        try:
            return f(RUNS[L])
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            return None
    return g


P = "p"  # prefill-dominated: compare with vLLM V1
ROWS = [  # label, getter, kind (t time / r rate), decimals, vLLM column (P = V1 only)
    ("Cold prefill rate 60k (tok/s, mean of seed sets a and b)", runf(lambda r: mean([r["pa_60k_rate"], r["pb_60k_rate"]])), "r", 0, P),
    ("Cold prefill rate 196k (tok/s)", runf(lambda r: mean([r["pa_196k_rate"], r["pb_196k_rate"]])), "r", 0, P),
    ("Cold prefill rate 505k (tok/s)", runf(lambda r: mean([r["pa_505k_rate"], r["pb_505k_rate"]])), "r", 0, P),
    ("Cold TTFT 60k (s)", runf(lambda r: mean([r["pa_60k_ttft"], r["pb_60k_ttft"]])), "t", 2, P),
    ("Cold TTFT 196k (s)", runf(lambda r: mean([r["pa_196k_ttft"], r["pb_196k_ttft"]])), "t", 2, P),
    ("Cold TTFT 505k (s)", runf(lambda r: mean([r["pa_505k_ttft"], r["pb_505k_ttft"]])), "t", 2, P),
    ("Warm exact-repeat TTFT 60k (s)", run("pw_60k_ttft"), "t", 3, None),
    ("Warm exact-repeat TTFT 196k (s)", run("pw_196k_ttft"), "t", 3, None),
    ("Warm exact-repeat TTFT 505k (s)", run("pw_505k_ttft"), "t", 3, None),
    ("Six-client 404k cold prime: last first token (s)", run("prime_last_ttft"), "t", 1, P),
    ("Six-client 404k cold prime: mean TTFT (s)", run("prime_ttft_mean"), "t", 1, P),
    ("Six-client 404k cold prime: first client's TTFT (s)", run("prime_ttft_min"), "t", 1, P),
    ("Prime aggregate prefill rate (tok/s)", run("prime_rate"), "r", 0, P),
    ("Second cold 6 x 404k prefill (C6 wave 0, last first token, s)", run("c6_w0_ttft_max"), "t", 1, P),
    ("C1 404k coding decode, mean of waves 1-2 (tok/s)", run("c1_mean"), "r", 1, None),
    ("C6 404k coding decode, mean of waves 1-2 (tok/s)", run("c6_mean"), "r", 1, None),
    ("C6 404k first token after the prime, slowest client (s)", run("c6_w1_ttft_max"), "t", 2, None),
    ("C1 404k first token (s)", run("c1_w1_ttft_max"), "t", 2, None),
    ("25.6k edits C1, measured wave (tok/s)", run("k25c1_med"), "r", 1, None),
    ("25.6k edits C6, measured wave (tok/s)", run("k25c6_med"), "r", 1, None),
    ("Six concurrent cold 25.6k edits sharing a prefix, slowest first token (s)", cold25, "t", 2, None),
    ("25.6k edits C6, measured wave, median first token (s)", run("k25c6_ttft"), "t", 2, None),
    ("Short coding decode C1, median of 6 waves (tok/s)", run("s1_med"), "r", 1, None),
    ("Short coding decode C4 (tok/s)", run("s4_med"), "r", 1, None),
    ("Short coding decode C6 (tok/s)", run("s6_med"), "r", 1, None),
    ("400k essays pass 1: cold prime of six ~401k (s)", run("e400k_prime_s"), "t", 1, P),
    ("400k essays pass 1: decode, mean of 2 waves (tok/s)", runf(lambda r: mean(r["e400k_waves"])), "r", 1, None),
    ("400k essays pass 2: restore six cached ~401k (s)", run("e400k2_prime_s"), "t", 2, None),
    ("400k essays pass 2: decode, mean of 2 waves (tok/s)", runf(lambda r: mean(r["e400k2_waves"])), "r", 1, None),
    ("400k needles: hits of 5", run("n400_ok"), "r", 0, None),
    ("400k needles: mean s per request", runf(lambda r: mean(r["n400_s"])), "t", 1, P),
    ("Planning C1, T = 0 (tok/s; Hyperflare samples at T = 1)", arm("plan-t0"), "r", 1, None),
    ("Planning C1, T = 1, seed base 1000 (tok/s)", arm("plan-t1-s1000"), "r", 1, None),
    ("Planning C1, T = 1, seed base 20261210 (tok/s)", arm("plan-t1-s20261210"), "r", 1, None),
    ("Planning C3, T = 1, aggregate (tok/s)", arm("plan-c3-t1-s1000", "aggregate_tok_s"), "r", 1, None),
    ("Default (code) set C1, T = 0 (tok/s; Hyperflare samples at T = 1)", arm("code-t0"), "r", 1, None),
    ("Default set C1, T = 1, seed base 20261210 (tok/s)", arm("code-t1-s20261210"), "r", 1, None),
    ("Agent turns: tool turns, median TTFT (s)", turn("tool"), "t", 3, None),
    ("Agent turns: user turns, median TTFT (s)", turn("user"), "t", 3, None),
    ("Agent turns: all requests, median TTFT (s)", turn("all"), "t", 3, None),
    ("Boot to serving (s)", run("boot_s"), "t", 0, None),
]


def f(v, nd):
    return "-" if v is None else f"{v:,.{nd}f}"


def m(vals):
    vals = [v for v in vals if v is not None]
    return mean(vals) if vals else None


out = {}
print("| Fixture | Hyperflare (2.65 bpw) H1 / H2 | Hyperflare mean | White Whale (3 bpw) mean | vLLM (3 bpw) | Δ HF vs WW | Δ HF vs vLLM |")
print("|---|---:|---:|---:|---:|---:|---:|")
for name, g, kind, nd, vcol in ROWS:
    hv = [g(L) for L in H]; nv = [g(L) for L in N]; vv = [g(L) for L in (V[:1] if vcol == P else V)]
    mh, mn, mv = m(hv), m(nv), m(vv)
    out[name] = dict(kind=kind, hyperflare=dict(mean=mh, runs=hv), white_whale=dict(mean=mn, runs=nv),
                     vllm=dict(mean=mv, runs=vv, basis="V1" if vcol == P else "V1/V2 mean"))
    dw = (mh - mn) / mn * 100 if mh is not None and mn else None
    dv = (mh - mv) / mv * 100 if mh is not None and mv else None
    out[name].update(delta_vs_ww_pct=dw, delta_vs_vllm_pct=dv)
    vals = {"h": mh, "n": mn, "v": mv}
    have = {k: x for k, x in vals.items() if x is not None}
    lead = None
    if len(have) >= 2:
        order = sorted(have, key=lambda k: have[k], reverse=(kind == "r"))
        a, b = have[order[0]], have[order[1]]
        if b and abs(a - b) / b * 100 >= 2:
            lead = order[0]
    cell = {k: (f"**{f(x, nd)}**" if k == lead else f(x, nd)) for k, x in vals.items()}
    vlab = " (V1)" if vcol == P else ""
    print(f"| {name} | {' / '.join(f(x, nd) for x in hv)} | {cell['h']} | {cell['n']} | {cell['v']}{vlab} | "
          f"{'-' if dw is None else f'{dw:+.1f} %'} | {'-' if dv is None else f'{dv:+.1f} %'} |")
(HD / "three_way.json").write_text(json.dumps(out, indent=1))
