#!/usr/bin/env python3
"""Tables of session owner-window-critical-path: held sweep (run1/H1.jsonl) and cold bracket (run2/*.jsonl).
usage: python3 -I table.py [RUN_DIR...]"""
import json, os, statistics, sys

here = os.path.dirname(os.path.abspath(__file__))


def rows(path):
    return [json.loads(l) for l in open(path) if l.startswith("{")] if os.path.exists(path) else []


def held(run):
    data = rows(os.path.join(run, "H1.jsonl"))
    if not data:
        return
    arms = []
    for d in data:
        if d["arm"] not in arms:
            arms.append(d["arm"])
    print(f"held sweep {run}: arm, TTFT s per prompt, mean, tok/s (prompt tokens / TTFT)")
    for a in arms:
        t = [d["ttft_s"] for d in data if d["arm"] == a]
        tok = statistics.mean(d["prompt_tokens"] / d["ttft_s"] for d in data if d["arm"] == a)
        print(f"  {a:5s} {' '.join(f'{x:.3f}' for x in t)}  mean {statistics.mean(t):.3f}  {tok:,.0f}")


def bracket(run):
    labels = [f[:-6] for f in sorted(os.listdir(run)) if f.endswith(".jsonl") and not f.startswith("H1")
              and "-" not in f]
    if not labels:
        return
    print(f"cold bracket {run}: label seed tokens TTFT tok/s content reasoning")
    for lab in labels:
        for d in rows(os.path.join(run, lab + ".jsonl")) + rows(os.path.join(run, lab + "-505k.jsonl")):
            print(f"  {lab:4s} {d['seed']:>7} {d['prompt_tokens']:>7} {d['ttft_s']:7.3f} {d['prompt_tokens']/d['ttft_s']:8,.0f}"
                  f" {d.get('content_sha256','')[:12]} {d.get('reasoning_sha256','')[:12]}")
        p = rows(os.path.join(run, lab + "-plan.jsonl"))
        for d in p:
            if d.get("summary"):
                print(f"  {lab:4s} planning sha {d.get('sha256','')[:12]}")


for run in sys.argv[1:] or [os.path.join(here, "run1"), os.path.join(here, "run2")]:
    if os.path.isdir(run):
        held(run)
        bracket(run)
