#!/usr/bin/env python3
"""Arm table of session prime-regression-20261220: python3 -I table.py [DIR] (default: this directory)."""
import json, re, sys
from pathlib import Path
D = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent)
PRIME_REF = ["1aaacc0f", "8f09b580", "5d7f1662", "88a83d2a", "5ce94bd7", "a104425f"]  # warm_bracket.py
KEYS = [("scratch_recoveries", "recov"), ("prompt_sync_diet_pool_allocations", "pool_alloc"),
        ("prompt_sync_diet_oom_reuses", "oom_reuse"), ("expert_cache.evictions", "evict"),
        ("meminfo_cache.invalidations", "meminv"), ("prompt_sync_diet_chunks", "chunks")]

def flat(x, p="", o=None):
    o = {} if o is None else o
    if isinstance(x, dict):
        for k, v in x.items():
            flat(v, f"{p}.{k}" if p else k, o)
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        o[p] = x
    return o

ends = {}
for line in (D / "run.log").read_text().splitlines():
    m = re.search(r" end (\S+) rc=(\d+) prime_wall_s=([\d.]+) fatal=(\d+) xid_after=(\d+)", line)
    if m:
        ends[m[1]] = dict(rc=int(m[2]), wall=float(m[3]), fatal=int(m[4]), xid=int(m[5]))
print("| Arm | Flags off / set | Prime wall (s) | First token mean / min / max (s) | Hashes | "
      + " | ".join(k[1] for k in KEYS) + " | Min free MiB GPU1 / GPU2 | Fatal | Xid |")
print("|---|---|" + "---:|" * 2 + "---|" + "---:|" * len(KEYS) + "---|---:|---:|")
for label, e in ends.items():
    try:
        r = json.loads((D / f"{label}.prime.jsonl").read_text().splitlines()[0])
    except Exception:
        r = {}
    hashes = [x["sha256"][:8] for x in r.get("rows", [])]
    prompts = (D / f"{label}.prompts.jsonl").exists()
    ok = "— (prompts)" if prompts else ("ok" if hashes == PRIME_REF else ("MISMATCH " + ",".join(hashes)))
    b = flat(json.loads((D / f"{label}.metrics-before.json").read_text() or "{}"))
    a = flat(json.loads((D / f"{label}.metrics-after.json").read_text() or "{}"))
    deltas = [a.get(k, 0) - b.get(k, 0) if k in a else None for k, _ in KEYS]
    mins = {}
    for line in (D / f"{label}.vram").read_text().splitlines():
        for g, f in re.findall(r"(\d+), (\d+)", line):
            mins[g] = min(mins.get(g, 1 << 30), int(f))
    flags = (D / f"{label}.flags").read_text().strip() if (D / f"{label}.flags").exists() else ""
    off = " ".join(x.split("=")[0].replace("WW_", "") + "=" + x.split("=")[1] for x in flags.split()
                   if x.endswith("=0") or "FLOOR" in x) or "none (production)"
    ttft = "—" if prompts else "/".join(f"{r.get(k, 0):.1f}" for k in ("ttft_mean_s", "ttft_min_s", "ttft_max_s"))
    print(f"| {label} | {off} | {e['wall']:.1f} | {ttft} | {ok} | "
          + " | ".join("—" if d is None else f"{d:,.0f}" for d in deltas)
          + f" | {mins.get('1', '?')} / {mins.get('2', '?')} | {e['fatal']} | {e['xid']} |")

# Single cold prompts (mode prompts): TTFT per prompt and the content / reasoning hashes (identity across arms).
rows = [(lab, D / f"{lab}.prompts.jsonl") for lab in ends if (D / f"{lab}.prompts.jsonl").exists()]
if rows:
    print("\n| Arm | 60k a / b (s) | 196k a / b (s) | 60k mean | 196k mean | Content hashes (8) |")
    print("|---|---:|---:|---:|---:|---|")
    for lab, p in rows:
        recs = {(r["words"], r["seed"]): r for r in map(json.loads, p.read_text().splitlines())}
        g = lambda w, s: recs.get((w, s), {}).get("ttft_s", float("nan"))
        a60, b60, a196, b196 = g(19000, 602041), g(19000, 5817), g(62000, 602042), g(62000, 5818)
        hs = ",".join(recs[k]["content_sha256"][:8] + "/" + recs[k]["reasoning_sha256"][:4] for k in sorted(recs))
        print(f"| {lab} | {a60:.2f} / {b60:.2f} | {a196:.2f} / {b196:.2f} | {(a60 + b60) / 2:.2f} | {(a196 + b196) / 2:.2f} | {hs} |")
