#!/usr/bin/env python3
"""Session hyperflare-20261221: llm-inference-bench (local-inference-lab, tool 0.9.2, commit 13ffdf5) side by side:
Hyperflare (this session, run H1, on a fresh boot after the suite) against White Whale and vLLM (session
llm-inference-bench-20261221, the same commands; White Whale = production, vLLM = the user's stack). One run per engine.
Prints markdown: standalone cold prefill (client tok/s), sustained decode aggregate tok/s and TTFT p50 per context and
concurrency, GSM8K-200 at concurrency 6. Bold: the leading engine (higher rate, lower time; nothing within 2 %).
Writes llmbench.json. Usage: python3 -I llmbench_cmp.py"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OTHER = Path("/home/theo/src/ww-llmbench/benchmarks/results/agents/llm-inference-bench-20261221")
SRC = {"hyperflare": (HERE / "H1-decode.json", HERE / "H1-gsm8k.json"),
       "white_whale": (OTHER / "ww" / "decode.json", OTHER / "ww" / "gsm8k.json"),
       "vllm": (OTHER / "vllm" / "decode.json", OTHER / "vllm" / "gsm8k.json")}
ORDER = ["hyperflare", "white_whale", "vllm"]
HEAD = {"hyperflare": "Hyperflare (2.65 bpw)", "white_whale": "White Whale (3 bpw)", "vllm": "vLLM (3 bpw)"}
D = {e: json.loads(p.read_text()) for e, (p, _) in SRC.items() if p.exists()}
G = {e: json.loads(g.read_text()) for e, (_, g) in SRC.items() if g.exists()}


def bold(vals, higher, nd):
    have = {k: v for k, v in vals.items() if v is not None}
    lead = None
    if len(have) >= 2:
        o = sorted(have, key=have.get, reverse=higher)
        if have[o[1]] and abs(have[o[0]] - have[o[1]]) / have[o[1]] * 100 >= 2:
            lead = o[0]
    return {k: "-" if v is None else (f"**{v:,.{nd}f}**" if k == lead else f"{v:,.{nd}f}") for k, v in vals.items()}


out = {"prefill": {}, "decode": {}, "gsm8k": {}}
print("| Cold prefill (standalone) | " + " | ".join(f"{HEAD[e]} tok/s" for e in ORDER) + " | Δ HF vs WW |")
print("|---|" + "---:|" * (len(ORDER) + 1))
for ctx in ("32768", "131072"):
    vals = {e: (D[e]["prefill"].get(ctx) or {}).get("client_tok_per_sec") if e in D else None for e in ORDER}
    out["prefill"][ctx] = vals
    c = bold(vals, True, 0)
    dl = (vals["hyperflare"] - vals["white_whale"]) / vals["white_whale"] * 100 if vals["hyperflare"] and vals["white_whale"] else None
    print(f"| {int(ctx) // 1024}k | " + " | ".join(c[e] for e in ORDER) + f" | {'-' if dl is None else f'{dl:+.1f} %'} |")
print()
print("| Context | C | " + " | ".join(f"{HEAD[e]} tok/s" for e in ORDER) + " | Δ HF vs WW | " + " | ".join(f"{HEAD[e].split(' (')[0]} TTFT p50 s" for e in ORDER) + " |")
print("|---|---:|" + "---:|" * (2 * len(ORDER) + 1))
for ctx in (0, 65536, 131072):
    for conc in (1, 2, 4, 6):
        rows = {e: next((r for r in D[e]["results"] if r["context_tokens"] == ctx and r["concurrency"] == conc), None) if e in D else None for e in ORDER}
        tps = {e: (r or {}).get("aggregate_tps") for e, r in rows.items()}
        ttft = {e: (r or {}).get("ttft_p50") for e, r in rows.items()}
        out["decode"][f"{ctx}:{conc}"] = dict(aggregate_tok_s=tps, ttft_p50_s=ttft,
                                              errors={e: (r or {}).get("num_errors") for e, r in rows.items()})
        a, b = bold(tps, True, 1), bold(ttft, False, 3)
        dl = (tps["hyperflare"] - tps["white_whale"]) / tps["white_whale"] * 100 if tps["hyperflare"] and tps["white_whale"] else None
        print(f"| {'0' if not ctx else f'{ctx // 1024}k'} | {conc} | " + " | ".join(a[e] for e in ORDER)
              + f" | {'-' if dl is None else f'{dl:+.1f} %'} | " + " | ".join(b[e] for e in ORDER) + " |")
print()
print("| GSM8K-200, concurrency 6 | " + " | ".join(HEAD[e] for e in ORDER) + " |")
print("|---|" + "---:|" * len(ORDER))
acc = {e: G[e]["accuracy"] for e in ORDER if e in G}
out["gsm8k"] = {e: dict(correct=a["correct"], scored=a["scored"], accuracy=a["accuracy"], wilson95=[a["wilson95_low"], a["wilson95_high"]]) for e, a in acc.items()}
print("| Correct (Wilson 95 %) | " + " | ".join(f"{acc[e]['correct']} / {acc[e]['scored']} = {acc[e]['accuracy'] * 100:.1f} % ({acc[e]['wilson95_low'] * 100:.1f}–{acc[e]['wilson95_high'] * 100:.1f})" for e in ORDER) + " |")
out["engines_detected"] = {e: D[e]["metadata"].get("engine") for e in D}
(HERE / "llmbench.json").write_text(json.dumps(out, indent=1))
