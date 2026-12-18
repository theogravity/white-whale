"""TTFT / tok/s per arm and size (mean of the two seeds at 60k and 196k; 505k one prompt), deltas against the
neighbouring controls, and the hash comparison against C1. usage: table.py"""
import json
import os

here = os.path.dirname(os.path.abspath(__file__))
# (label, file, kind): run 1's "C2" ran with the mirror on (the flag was inherited from M1): it is M2 here.
arms = [("C1", "out/C1.jsonl", "control"), ("M2", "out/C2.jsonl", "mirror"),
        ("C3", "out2/C3.jsonl", "control"), ("M3", "out2/M3.jsonl", "mirror"), ("C4", "out2/C4.jsonl", "control")]
size = {19000: "60k", 62000: "196k", 160000: "505k"}
rows, hashes = {}, {}
for label, path, kind in arms:
    per = {}
    for line in open(os.path.join(here, path)):
        if not line.startswith("{"):
            continue
        d = json.loads(line)
        assert d["passed"], (label, d["seed"])
        per.setdefault(size[d["words"]], []).append((d["ttft_s"], d["prompt_tokens"]))
        hashes.setdefault(d["seed"], {})[label] = (d["content_sha256"], d["reasoning_sha256"])
    rows[label] = {k: (sum(t for t, _ in v) / len(v), sum(n / t for t, n in v) / len(v)) for k, v in per.items()}
print("| Arm | 60k TTFT s | 60k tok/s | 196k TTFT s | 196k tok/s | 505k TTFT s | 505k tok/s |")
print("|---|---:|---:|---:|---:|---:|---:|")
for label, _, kind in arms:
    r = rows[label]
    cells = " | ".join(f"{r[k][0]:.2f} | {r[k][1]:,.0f}" for k in ("60k", "196k", "505k"))
    print(f"| {label} ({kind}) | {cells} |")
print()
for m, cs in (("M3", ("C3", "C4")), ("M2", ("C1", "C3"))):
    for k in ("60k", "196k", "505k"):
        c = sum(rows[x][k][0] for x in cs) / 2
        print(f"{m} vs mean({'/'.join(cs)}) {k}: {rows[m][k][0]:.3f} vs {c:.3f} s = {100 * (rows[m][k][0] / c - 1):+.1f} %"
              f" (controls {rows[cs[0]][k][0]:.2f} / {rows[cs[1]][k][0]:.2f})")
print()
ok = all(len(set(v.values())) == 1 for v in hashes.values())
print("hashes (content, reasoning) equal across all arms per seed:", ok, {s: len(v) for s, v in hashes.items()})
