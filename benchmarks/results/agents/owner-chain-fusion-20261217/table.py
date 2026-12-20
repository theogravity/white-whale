#!/usr/bin/env python3
"""Arm table of the owner-chain-fusion bracket. usage: table.py <session out dir> LABEL...
TTFT per prompt, mean per size (60k, 196k: two seeds; 505k: one), prefill rate = prompt tokens / TTFT, content and
reasoning hashes (12 hex), /metrics prompt_fuse_chain deltas over the arm, minimum free VRAM per GPU in the timed prompts."""
import json, os, sys

out, labels = sys.argv[1], sys.argv[2:]
SIZE = {602041: "60k", 5817: "60k", 602042: "196k", 5818: "196k", 602043: "505k"}
REF = {602041: "3fc17bbcefdd", 5817: "c9381c90daa7", 602042: "0875c8c13364", 5818: "9cd7e4e2545f"}


def rows(label):
    r = []
    for name in (f"{label}.jsonl", f"{label}-505k.jsonl"):
        p = os.path.join(out, name)
        if os.path.exists(p):
            r += [json.loads(l) for l in open(p) if l.startswith("{")]
    return r


def metrics(label, which):
    try:
        return json.load(open(os.path.join(out, f"{label}.metrics-{which}.json")))
    except Exception:
        return {}


def vram(label):
    """Minimum free VRAM per GPU (host index) inside the timed prompts (meta prompts_start .. prompts_end)."""
    import datetime, re
    p = os.path.join(out, f"{label}.vram")
    low = {}
    try:
        meta = open(os.path.join(out, f"{label}.meta")).read()
        t0 = datetime.datetime.fromisoformat(re.search(r"prompts_start (\S+)", meta).group(1)).replace(tzinfo=None)
        m = re.search(r"prompts_end (\S+)", meta)
        t1 = datetime.datetime.fromisoformat(m.group(1)).replace(tzinfo=None) if m else None
    except Exception:
        return low
    import gzip
    src = open(p) if os.path.exists(p) else gzip.open(p + ".gz", "rt") if os.path.exists(p + ".gz") else None
    if src:
        for line in src:
            f = [x.strip() for x in line.split(",")]
            if len(f) != 3 or not f[2].isdigit():
                continue
            ts = datetime.datetime.strptime(f[0][:19], "%Y/%m/%d %H:%M:%S")
            if ts >= t0 and (t1 is None or ts <= t1):
                low[f[1]] = min(low.get(f[1], 1 << 30), int(f[2]))
    return low


means = {}
print("| Arm | 60k TTFT s | 60k tok/s | 196k TTFT s | 196k tok/s | 505k TTFT s | 505k tok/s | hashes vs cmp-1214 |")
print("|---|---:|---:|---:|---:|---:|---:|---|")
for label in labels:
    r = rows(label)
    by = {}
    for x in r:
        by.setdefault(SIZE.get(x["seed"], str(x["seed"])), []).append(x)
    cells = []
    for size in ("60k", "196k", "505k"):
        xs = by.get(size, [])
        if xs:
            t = sum(x["ttft_s"] for x in xs) / len(xs)
            rate = sum(x["prompt_tokens"] / x["ttft_s"] for x in xs) / len(xs)
            means[(label, size)] = t
            cells += [f"{t:.2f}", f"{rate:,.0f}"]
        else:
            cells += ["—", "—"]
    ok = all(x["content_sha256"][:12] == REF[x["seed"]] for x in r if x["seed"] in REF)
    print(f"| {label} | " + " | ".join(cells) + f" | {'equal' if ok else 'DIFFER'} |")
print()
print("Per prompt:")
for label in labels:
    for x in rows(label):
        print(f"  {label} seed {x['seed']} tokens {x['prompt_tokens']} ttft {x['ttft_s']:.3f} content "
              f"{x['content_sha256'][:12]} reasoning {x['reasoning_sha256'][:12]} started {x.get('requests_started')}")
print()
for label in labels:
    a, b = metrics(label, "before").get("prompt_fuse_chain") or {}, metrics(label, "after").get("prompt_fuse_chain") or {}
    d = {k: b.get(k, 0) - a.get(k, 0) for k in b} if b else {}
    print(f"  {label}: prompt_fuse_chain delta {d or 'absent'}; min free VRAM MiB in the timed prompts {vram(label)}")
print()
cs = [l for l in labels if l.startswith("C")]
xs = [l for l in labels if l.startswith("X")]
for size in ("60k", "196k", "505k"):
    ctl = [means[(c, size)] for c in cs if (c, size) in means]
    for x in xs:
        if ctl and (x, size) in means:
            m = sum(ctl) / len(ctl)
            print(f"  {x} vs mean of {'/'.join(c for c in cs if (c, size) in means)} at {size}: "
                  f"{means[(x, size)]:.2f} vs {m:.2f} s = {100 * (means[(x, size)] / m - 1):+.1f} %")
