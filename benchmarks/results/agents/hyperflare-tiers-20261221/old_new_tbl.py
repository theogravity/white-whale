#!/usr/bin/env python3
"""Session hyperflare-tiers-20261221: Hyperflare with White Whale-matched KV cache tiers (this session, H1 / H2, HM1 / HM2)
against Hyperflare with the model card's tiers (session hyperflare-20261221) and White Whale (session cmp-20261221, the
values that session's report used; not re-run). Inputs: this dir's cmp/three_way.json, matrix-cmp.json,
llmbench/llmbench.json and the same files of ../hyperflare-20261221. Per row: old Hyperflare mean, new Hyperflare mean
(runs), White Whale mean, Δ new vs old, Δ new vs White Whale (Δ = (a - b) / b; time rows: negative = new faster).
Prints markdown; writes old_new.json. Usage: python3 -I old_new_tbl.py"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "hyperflare-20261221"


def j(p):
    return json.loads(p.read_text()) if p.exists() else {}


def pct(a, b):
    return None if a is None or b in (None, 0) else 100 * (a - b) / b


def f(v, nd):
    if v is None:
        return "n/a"
    return f"{v:,.{nd}f}"


def fp(v):
    return "-" if v is None else f"{v:+.1f} %"


def nd_for(v):
    if v is None:
        return 1
    return 0 if abs(v) >= 100 else 1 if abs(v) >= 10 else 2 if abs(v) >= 1 else 3


out = {"suite": {}, "matrix": {}, "llmbench": {}}
T_new, T_old = j(HERE / "cmp" / "three_way.json"), j(OLD / "cmp" / "three_way.json")
print("| Fixture | Hyperflare card tiers (old) | Hyperflare WW-matched tiers (new) H1 / H2 | new mean | White Whale (3 bpw) | Δ new vs old | Δ new vs WW |")
print("|---|---:|---:|---:|---:|---:|---:|")
for row, o in T_old.items():
    n = T_new.get(row, {})
    ho, ww = o["hyperflare"]["mean"], o["white_whale"]["mean"]
    hn = n.get("hyperflare", {}).get("mean")
    runs = n.get("hyperflare", {}).get("runs", [])
    k = nd_for(ww if ww is not None else ho)
    rs = " / ".join(f(r, k) for r in runs) if runs else "n/a"
    out["suite"][row] = {"kind": o["kind"], "old": ho, "new": hn, "new_runs": runs, "white_whale": ww,
                         "delta_new_vs_old_pct": pct(hn, ho), "delta_new_vs_ww_pct": pct(hn, ww)}
    print(f"| {row} | {f(ho, k)} | {rs} | {f(hn, k)} | {f(ww, k)} | {fp(pct(hn, ho))} | {fp(pct(hn, ww))} |")

M_new, M_old = j(HERE / "matrix-cmp.json"), j(OLD / "matrix-cmp.json")
print()
print("| Context | C | Hyperflare old | valid waves old | Hyperflare new | valid waves new | first-token spread new (s) | White Whale | Δ new vs old | Δ new vs WW | per client new / WW |")
print("|---|---:|---:|---|---:|---|---:|---:|---:|---:|---|")
for cell, o in M_old.items():
    n = M_new.get(cell, {})
    ctx, c = cell.split(":")
    hn, ho, ww = n.get("hyperflare"), o.get("hyperflare"), o.get("white_whale")
    vo = " / ".join(map(str, o.get("hyperflare_valid_waves", [])))
    vn = " / ".join(map(str, n.get("hyperflare_valid_waves", [])))
    sp = n.get("hyperflare_first_spread_s")
    pc = n.get("per_client", {})
    out["matrix"][cell] = {"old": ho, "new": hn, "white_whale": ww, "valid_old": o.get("hyperflare_valid_waves"),
                           "valid_new": n.get("hyperflare_valid_waves"), "spread_new_s": sp,
                           "per_client_new": pc.get("hyperflare"), "per_client_ww": pc.get("white_whale"),
                           "delta_new_vs_old_pct": pct(hn, ho), "delta_new_vs_ww_pct": pct(hn, ww)}
    print(f"| ~{ctx} | {c[1:]} | {f(ho, 0)} | {vo} | {f(hn, 0)} | {vn} | {f(sp, 1) if sp is not None else '-'} | {f(ww, 0)} | "
          f"{fp(pct(hn, ho))} | {fp(pct(hn, ww))} | {f(pc.get('hyperflare'), 0)} / {f(pc.get('white_whale'), 0)} |")

L_new, L_old = j(HERE / "llmbench" / "llmbench.json"), j(OLD / "llmbench" / "llmbench.json")
if L_new:
    print()
    print("| llm-inference-bench | Hyperflare old | Hyperflare new | Δ new vs old |")
    print("|---|---:|---:|---:|")
    for ctx, v in L_old.get("prefill", {}).items():
        a, b = v.get("hyperflare"), L_new.get("prefill", {}).get(ctx, {}).get("hyperflare")
        out["llmbench"][f"prefill:{ctx}"] = {"old": a, "new": b, "delta_pct": pct(b, a)}
        print(f"| prefill {int(ctx) // 1024}k (tok/s) | {f(a, 0)} | {f(b, 0)} | {fp(pct(b, a))} |")
    for key, v in L_old.get("decode", {}).items():
        a = v["aggregate_tok_s"].get("hyperflare")
        b = L_new.get("decode", {}).get(key, {}).get("aggregate_tok_s", {}).get("hyperflare")
        ctx, c = key.split(":")
        out["llmbench"][f"decode:{key}"] = {"old": a, "new": b, "delta_pct": pct(b, a)}
        print(f"| decode ctx {ctx} C{c} (tok/s) | {f(a, 1)} | {f(b, 1)} | {fp(pct(b, a))} |")
    go, gn = L_old.get("gsm8k", {}).get("hyperflare"), L_new.get("gsm8k", {}).get("hyperflare")
    out["llmbench"]["gsm8k"] = {"old": go, "new": gn}
(HERE / "old_new.json").write_text(json.dumps(out, indent=1))
