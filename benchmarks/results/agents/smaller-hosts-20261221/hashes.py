#!/usr/bin/env python3
"""Session smaller-hosts-20261221: decode rows (content + reasoning hashes per wave / client) of a run directory against
session decode-matrix N1 (the reference session cmp-20261221's M1 / M2 matched 345 / 345), and the cold prompts against
session cmp-20261221 N1 / N2 set b. Usage: hashes.py DIR CFG"""
import json, sys
from pathlib import Path
here = Path(__file__).resolve().parent
ref = here.parent / "session-decode-matrix-20261216" / "runs"
cmp = here.parent / "session-cmp-20261221" / "cmp"
d, cfg = Path(sys.argv[1]), sys.argv[2]
def rows(p):
    if not p.exists():
        return None
    out = []
    for l in p.read_text().splitlines():
        if l.startswith("{"):
            r = json.loads(l)
            for x in r.get("rows", []):
                out.append((r.get("wave"), x.get("client"), x.get("content_sha256"), x.get("reasoning_sha256")))
    return out
for ctx in ["25k", "400k"]:
    for part in ["prime", "c1", "c6"]:
        a, b = rows(d / f"{cfg}-{ctx}-{part}.jsonl"), rows(ref / f"N1-{ctx}-{part}.jsonl")
        if a is None or b is None:
            continue
        same = sum(x == y for x, y in zip(a, b))
        print(f"{ctx}-{part}: {same} / {min(len(a), len(b))} rows equal to decode-matrix N1 ({len(a)} rows run)")
refs = {}
for n in ("N1", "N2"):
    for l in (cmp / f"{n}-b.jsonl").read_text().splitlines():
        r = json.loads(l); refs.setdefault(r["seed"], []).append((r["content_sha256"], r["reasoning_sha256"], r["ttft_s"]))
p = d / "cold.jsonl"
if p.exists():
    for l in p.read_text().splitlines():
        if not l.startswith("{"):
            continue
        r = json.loads(l); rr = refs.get(r["seed"], [])
        eq = all((r["content_sha256"], r["reasoning_sha256"]) == x[:2] for x in rr) and bool(rr)
        print(f"cold seed {r['seed']} ({r['prompt_tokens']} tokens): ttft {r['ttft_s']:.2f} s (256 GB N1 / N2: "
              f"{' / '.join(f'{x[2]:.2f}' for x in rr)}); hashes equal to N1 and N2: {eq}")
