#!/usr/bin/env python3
"""Tables for session llm-inference-bench-prod-20261221 (production White Whale): the tool's aggregate against White Whale's server-side counts.

Usage: python3 analyze.py   (reads tool/decode.json, tool/metrics-poll.jsonl; prints Markdown)
Server side, two ways per cell: the tool's own Prometheus validation (server_gen_throughput: the
vllm:generation_tokens_total alias over its measured window) and the engine's JSON generated_tokens counter,
polled every 2 s and interpolated over the cell window (the tool's `ready` event + measurement_wall_seconds), as in
session llm-inference-bench-20261221.
"""
import datetime as dt
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent / "tool"


def ctx_label(c):
    return "0" if c == 0 else f"{c // 1024}k"


def cell_windows(d):
    day = d["metadata"]["timestamp"][:10]
    ready = {}
    for e in d.get("event_log", []):
        m = re.match(r"(\d\d:\d\d:\d\d) ready C=(\d+) ctx=(\S+)", e)
        if m:
            ready[(int(m.group(2)), m.group(3))] = dt.datetime.fromisoformat(f"{day}T{m.group(1)}").timestamp()
    out = {}
    for r in d["results"]:
        key = (r["concurrency"], ctx_label(r["context_tokens"]))
        if key in ready:
            out[(r["concurrency"], r["context_tokens"])] = (ready[key], ready[key] + r["measurement_wall_seconds"])
    return out


def interp(poll, t, key):
    prev = None
    for row in poll:
        if row["t"] >= t:
            if prev is None:
                return row[key]
            f = (t - prev["t"]) / (row["t"] - prev["t"])
            return prev[key] + f * (row[key] - prev[key])
        prev = row
    return prev[key] if prev else None


def main():
    d = json.loads((HERE / "decode.json").read_text())
    md = d["metadata"]
    print(f"Tool {md.get('version')}, engine detected: {md.get('engine')}, metrics available: "
          f"{md.get('metrics_available')}, temperature {md.get('temperature')}, max_tokens {md.get('max_tokens')}, "
          f"ignore_eos {md.get('ignore_eos')}\n")
    poll = [json.loads(x) for x in (HERE / "metrics-poll.jsonl").read_text().splitlines() if x.strip()]
    windows = cell_windows(d)
    print("| Context | C | Tool aggregate tok/s | Source | Tool server (Prometheus) tok/s | Δ tool vs Prometheus | "
          "JSON poll tok/s | Δ tool vs JSON poll | Output tokens avg | Requests done | Accept len (tool) |")
    print("|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    worst = 0.0
    for r in sorted(d["results"], key=lambda r: (r["context_tokens"], r["concurrency"])):
        c, ctx = r["concurrency"], r["context_tokens"]
        agg, srv = r["aggregate_tps"], r.get("server_gen_throughput") or 0.0
        w = windows.get((c, ctx))
        js = None
        if w:
            js = (interp(poll, w[1], "generated_tokens") - interp(poll, w[0], "generated_tokens")) / (w[1] - w[0])
        d1 = 100 * (agg / srv - 1) if srv else None
        d2 = 100 * (agg / js - 1) if js else None
        for x in (d1, d2):
            if x is not None:
                worst = max(worst, abs(x))
        fmt = lambda x: "n/a" if x is None else f"{x:+.1f} %"
        print(f"| {ctx_label(ctx)} | {c} | {agg:.1f} | {r['aggregate_source']} | {srv:.1f} | {fmt(d1)} | "
              f"{'n/a' if js is None else f'{js:.1f}'} | {fmt(d2)} | {r['output_seq_len_avg']:.0f} | "
              f"{r['completed_request_count']} | {r.get('server_spec_accept_length') or 0:.2f} |")
    print(f"\nLargest |Δ|: {worst:.1f} %\n")
    print("Prefill (standalone cold profile):\n")
    print("| Context | Prompt tokens | TTFT s | Client tok/s | N | Method | Server tok/s | Server valid |")
    print("|---|---:|---:|---:|---:|---|---:|---|")
    for k, v in sorted(d.get("prefill", {}).items(), key=lambda kv: int(kv[0])):
        sv = v.get("server_validation") or {}
        print(f"| {ctx_label(int(k))} | {v.get('prompt_tokens', 0):,} | {v.get('ttft_seconds', 0):.2f} | "
              f"{v.get('tok_per_sec', 0):,.0f} | {v.get('samples')} | {v.get('method')} | "
              f"{sv.get('tok_per_sec', 0) or 0:,.0f} | {sv.get('method', 'none')} {sv.get('invalid_reason', '')} |")


if __name__ == "__main__":
    main()
