#!/usr/bin/env python3
"""Session decode-400k-bisect (2026-12-20) tables: aggregate tok/s per run and cell (the decode matrix's statistic,
harness/analysis/decode_matrix.cell), hash identity per row against decode-check N1, free-VRAM floor per GPU in the
400k client-count windows (250 ms sampler, windows from <run>.meta), expert-cache deltas per context call (/metrics)
and the 15 s host sampler's IO pressure / Dirty / Engram residency during the 400k windows.
usage: tables_bisect.py RUN[:DIR] ...   (default DIR = this session's runs/)"""
import csv
import json
import sys
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "harness" / "analysis"))
from decode_matrix import cell, load  # noqa: E402

CHECK = HERE.parent / "decode-check-20261220" / "runs"
CL = [1, 2, 3, 4, 5, 6]


def runs():
    for a in sys.argv[1:]:
        r, _, d = a.partition(":")
        yield r, Path(d) if d else HERE / "runs"


def windows(d, r):
    w = {}
    for line in open(d / f"{r}.meta"):
        if line.startswith("window "):
            _, lab, a, b = line.split()[:4]
            w[lab] = (int(a), int(b))
    return w


def hashes(d, r, x, c):
    return [(row["start_function"], row["prompt_sha256"], row.get("reasoning_sha256"), row.get("content_sha256"))
            for rec in load(d / f"{r}-{x}-c{c}.jsonl") for row in rec.get("rows", [])]


def vram_floor(d, r, w, x):
    out = {}
    p = d / f"{r}.vram250.csv"
    if not p.exists():
        return out
    import datetime
    for row in csv.reader(open(p)):
        try:
            t = datetime.datetime.strptime(row[0].strip(), "%Y/%m/%d %H:%M:%S.%f").replace(
                tzinfo=datetime.timezone(datetime.timedelta(hours=-8))).timestamp()
            g, free = int(row[1]), int(row[2])
        except (ValueError, IndexError):
            continue
        for c in CL:
            a, b = w.get(f"{r}-{x}-c{c}", (0, -1))
            if a <= t <= b:
                k = (g, c)
                out[k] = min(out.get(k, 1 << 30), free)
    return out


def ec(d, r, x, prev):
    try:
        a = json.load(open(d / f"{r}.metrics-{prev}.json"))["expert_cache"]
        b = json.load(open(d / f"{r}.metrics-ctx-{x}.json"))["expert_cache"]
    except (OSError, KeyError, ValueError):
        return None
    return {k: b[k] - a[k] for k in ("misses", "evictions", "cold_from_host")} | {"capacity": b["capacity"]}


print("| Run | image | ~25k C1 | ~400k C1 | C2 | C3 | C4 | C5 | C6 | hashes vs check N1 | 400k misses | capacity | floor GPU1/2 MiB (cell) |")
print("|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|")
for r, d in runs():
    meta = open(d / f"{r}.meta").read()
    img = meta.split("image=")[1].split()[0] if "image=" in meta else "?"
    c25 = cell(load(d / f"{r}-25k-c1.jsonl"))
    cs = [cell(load(d / f"{r}-400k-c{c}.jsonl")) for c in CL]
    same = all(hashes(d, r, x, c) == hashes(CHECK, "N1", x, c) for x in ("25k", "400k") for c in CL)
    w = windows(d, r)
    vf = vram_floor(d, r, w, "400k")
    fl = []
    for g in (1, 2):
        v = [(f, c) for (gg, c), f in vf.items() if gg == g]
        fl.append(f"{min(v)[0]:,} (C{min(v)[1]})" if v else "n/a")
    e = ec(d, r, "400k", "ctx-25k")
    f = lambda z: "n/a" if z is None else f"{z['agg']:.1f}"
    print(f"| {r} | {img} | {f(c25)} | **{f(cs[0])}** | " + " | ".join(f(z) for z in cs[1:]) +
          f" | {'identical' if same else 'DIFFER'} | {format(e['misses'], ',') if e else 'n/a'} | {e['capacity'] if e else 'n/a'} | {' / '.join(fl)} |")

print("\nHost sampler during the ~400k measured windows (C1-C6):\n")
for r, d in runs():
    p = d / f"{r}.host15.txt"
    if not p.exists():
        continue
    w = windows(d, r)
    a, b = w[f"{r}-400k-c1"][0], w[f"{r}-400k-c6"][1]
    rows = []
    for line in open(p):
        kv = dict(x.split("=", 1) for x in line.split() if "=" in x)
        if a - 15 <= int(kv["t"]) <= b:
            rows.append(kv)
    if rows:
        io = [float(x["io"].split("=")[1]) if "=" in x["io"] else float(x["io"]) for x in rows]
        print(f"- {r}: io some avg10 {min(io):.1f}–{max(io):.1f} %, Dirty {min(int(x['dirty_kb']) for x in rows)/2**20:.1f}–"
              f"{max(int(x['dirty_kb']) for x in rows)/2**20:.1f} GiB, Engram resident "
              f"{min(int(x['engram_res_pages']) for x in rows)/2**30:.1f} GiB, major faults +{int(rows[-1]['pgmajfault'])-int(rows[0]['pgmajfault'])}")
