#!/usr/bin/env python3
"""Cold prompt arms (cold.sh): per seed, TTFT and whether the output (reasoning + content hash) equals session
cmp-1214's production reference (N1/N2 of benchmarks/results/agents/session-cmp-1214-20261215/cmp) and the other arms.
usage: cold_cmp.py <cold dir> [arm ...]"""
import glob, json, os, sys
def rows(f):
    out = {}
    for l in open(f):
        if l.startswith("{"):
            d = json.loads(l)
            if isinstance(d.get("ttft_s"), (int, float)):
                out[d["seed"]] = (d["prompt_tokens"], d["ttft_s"], d.get("reasoning_sha256", "")[:12], d.get("content_sha256", "")[:12])
    return out
ref = {}
for f in glob.glob("/home/theo/llm/white-whale/benchmarks/results/agents/session-cmp-1214-20261215/cmp/N1-*.jsonl"):
    ref.update(rows(f))
d = sys.argv[1]
arms = sys.argv[2:] or sorted(os.path.basename(f)[:-6] for f in glob.glob(os.path.join(d, "*.jsonl")) if "planning" not in f)
data = {a: rows(os.path.join(d, a + ".jsonl")) for a in arms}
seeds = sorted({s for a in data.values() for s in a})
print(f"{'seed':>7} {'tokens':>7} " + " ".join(f"{a:>14}" for a in arms))
for s in seeds:
    toks = next(v[s][0] for v in data.values() if s in v)
    cells = []
    for a in arms:
        v = data[a].get(s)
        if not v:
            cells.append(f"{'-':>14}"); continue
        same = "=" if s in ref and ref[s][2:] == v[2:] else ("?" if s not in ref else "DIFF")
        cells.append(f"{v[1]:9.2f} s {same:>3}")
    print(f"{s:>7} {toks:>7} " + " ".join(cells))
print("= output hashes equal to session cmp-1214's production outputs")
