#!/usr/bin/env python3
"""Session cmp-20261221: White Whale output hashes of this session's runs against session cmp-20261220's N1 (image
3688164, decode-KV reuse off). Every hash field of runs.jsonl (final_tbl.py) and the per-task hashes of app_runs.jsonl
(app_tbl.py). Fixtures that extend a previous answer (planning / default sets after their first request, agent
turns, planning C3, the essays' second pass waves) may differ by design: WW_PREFIX_OWN_OUTPUT_KV=1 restores decode KV.
Usage: python3 -I cmp_hashes.py <dir> RUN...   (reads ../../session-cmp-20261220/cmp/{runs,app_runs}.jsonl as the reference)"""
import json, sys
from pathlib import Path
d = Path(sys.argv[1]).resolve(); runs = sys.argv[2:]
ref_d = d.parents[1] / "session-cmp-20261220" / "cmp"
def load(p):
    return {r["label"]: r for r in map(json.loads, p.read_text().splitlines())}
new, ref = load(d / "runs.jsonl"), load(ref_d / "runs.jsonl")
anew, aref = load(d / "app_runs.jsonl"), load(ref_d / "app_runs.jsonl")
R = ref["N1"]
keys = sorted(k for k in R if k.endswith("_hash") or k.endswith("_sig"))
for L in runs:
    n = new[L]
    same = [k for k in keys if n.get(k) == R.get(k)]
    diff = [k for k in keys if n.get(k) != R.get(k)]
    print(f"{L} runs.jsonl: {len(same)} / {len(keys)} hash fields equal to cmp-20261220 N1; differ: {diff or 'none'}")
    for arm, a in sorted((anew[L].get("arms") or {}).items()):
        b = (aref["N1"].get("arms") or {}).get(arm) or {}
        hn, hr = a.get("task_hashes") or a.get("hashes"), b.get("task_hashes") or b.get("hashes")
        if hn is None:
            hn = {k: v for k, v in a.items() if "hash" in k}; hr = {k: v for k, v in b.items() if "hash" in k}
        print(f"  app {arm}: {'equal' if hn == hr else 'DIFFER'} ({str(hn)[:90]} | ref {str(hr)[:60]})")
