"""Bracket table with TTFT and tok/s per arm (CPU only). usage: bracket_rates.py <bracket dir> LABEL..."""
import json, os, statistics, sys
out, labels = sys.argv[1], sys.argv[2:]
SIZE = {602041: "60k", 5817: "60k", 602042: "196k", 5818: "196k", 602043: "505k"}
rows = {}
for l in labels:
    for name in (f"{l}.jsonl", f"{l}-505k.jsonl"):
        p = os.path.join(out, name)
        if os.path.exists(p):
            for line in open(p):
                if line.startswith("{"):
                    d = json.loads(line)
                    rows.setdefault(l, []).append(d)
print("| Arm | 60k TTFT s (602041 / 5817) | 60k mean | 60k tok/s | 196k TTFT s (602042 / 5818) | 196k mean | 196k tok/s | 505k TTFT s | 505k tok/s |")
print("|---|---|---:|---:|---|---:|---:|---:|---:|")
means = {}
for l in labels:
    by = {d["seed"]: d for d in rows.get(l, [])}
    cells = [l]
    for size, seeds in (("60k", (602041, 5817)), ("196k", (602042, 5818))):
        t = [by[s]["ttft_s"] for s in seeds if s in by]
        r = [by[s]["prompt_tokens"] / by[s]["ttft_s"] for s in seeds if s in by]
        cells += [" / ".join(f"{x:.3f}" for x in t), f"{statistics.mean(t):.3f}" if t else "—", f"{statistics.mean(r):,.0f}" if r else "—"]
        means[(l, size)] = statistics.mean(t) if t else None
    if 602043 in by:
        d = by[602043]
        cells += [f"{d['ttft_s']:.2f}", f"{d['prompt_tokens'] / d['ttft_s']:,.0f}"]
        means[(l, "505k")] = d["ttft_s"]
    else:
        cells += ["—", "—"]
    print("| " + " | ".join(cells) + " |")
print()
for l in labels:
    if l.startswith("X"):
        for size in ("60k", "196k", "505k"):
            x = means.get((l, size))
            if x is None:
                continue
            parts = [f"{c} {100 * (x / means[(c, size)] - 1):+.1f} %" for c in labels if c.startswith("C") and means.get((c, size))]
            print(f"- {l} {size}: " + ", ".join(parts))
cs = [c for c in labels if c.startswith("C")]
for size in ("60k", "196k"):
    v = [means[(c, size)] for c in cs if means.get((c, size))]
    if len(v) >= 2:
        print(f"- control spread {size}: {100 * (max(v) / min(v) - 1):.2f} %")
