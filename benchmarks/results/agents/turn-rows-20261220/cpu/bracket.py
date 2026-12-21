#!/usr/bin/env python3
"""bracket.py RUN_DIR: per C3 run of session turn-rows, the computed rows of later requests by cause (rows.py
classify), their prefill seconds (engine `prefill tokens= reused= seconds=` lines matched to the rows) and the
restore kinds (`prefix grid restore=` lines)."""
import collections
import gzip
import json
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rows  # noqa: E402

out = Path(sys.argv[1])
print("| Run | Later requests | Rows / later request | Min gap | Crossing | Previous output | New message | "
      "Prefill s / later request (mean, p50) | Restore kinds (turn / own / last_prefix / grid / last_compute) |")
print("|---|---:|---:|---:|---:|---:|---:|---|---|")
for arm in ("C1a", "C1b", "Xa", "Xb", "C2a", "C2b"):
    j = out / f"c3-{arm}.jsonl"
    if not j.exists():
        continue
    cats, kinds, per = rows.classify(str(j))
    later = [(r["prompt_tokens"], r.get("restored") or 0) for t in rows.tasks(str(j)) for r in t["rows"][1:]]
    n = len(later)
    secs, kind = {}, collections.Counter()
    for line in gzip.open(out / f"c3-{arm}.engine.log.gz", "rt", errors="replace"):
        m = re.search(r"prefill tokens=(\d+) reused=(\d+) seconds=([\d.]+)", line)
        if m:
            secs[(int(m[1]), int(m[2]))] = float(m[3])
        m = re.search(r"prefix grid restore=([a-z_-]+) tokens=\d+ prompt=(\d+)", line)
        if m:
            kind[m[1]] += 1
    s = [secs[k] for k in later if k in secs]
    f = lambda c: f"{cats[c] / n:.0f}"
    print(f"| {arm} | {n} | {sum(p - r for p, r in later) / n:.0f} | {f('min-gap')} | {f('crossing')} | "
          f"{f('previous output')} | {f('new message')} | {st.mean(s):.3f}, {st.median(s):.3f} (n {len(s)}) | "
          f"{kind['turn']} / {kind['own-output-exact']} / {kind['last_prefix']} / {kind['grid']} / {kind['last_compute']} |")
