#!/usr/bin/env python3
"""Session cmp-20261221: decode-matrix output identity of runs M1 / M2 (this session, white-whale:c346924) against
session decode-matrix's N1 (2026-12-16, white-whale:413f851): content + reasoning hashes per row, every wave incl.
warm-up and the prime. Usage: python3 -I matrix_hashes.py RUN..."""
import json, sys
from pathlib import Path
here = Path(__file__).resolve().parent
ref = here.parent / "session-decode-matrix-20261216" / "runs"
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
for run in sys.argv[1:]:
    same = tot = 0; diff = []
    for ctx in ["4k", "25k", "32k", "128k", "400k"]:
        for part in ["prime"] + [f"c{c}" for c in range(1, 7)]:
            a, b = rows(here / "runs" / f"{run}-{ctx}-{part}.jsonl"), rows(ref / f"N1-{ctx}-{part}.jsonl")
            if a is None or b is None:
                continue
            for x, y in zip(a, b):
                tot += 1; same += x == y
                if x != y:
                    diff.append(f"{ctx}-{part} wave {x[0]} client {x[1]}")
    print(f"{run}: {same} / {tot} rows equal to decode-matrix N1" + (f"; differ: {diff[:10]}" if diff else ""))
