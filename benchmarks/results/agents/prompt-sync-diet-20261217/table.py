#!/usr/bin/env python3
"""Arm table of the prompt-sync-diet bracket (copied from session cold-prefetch-copy-hide). usage: table.py <session out dir> LABEL..."""
import json, os, sys

out, labels = sys.argv[1], sys.argv[2:]
SIZES = {602041: "60k", 5817: "60k", 602042: "196k", 5818: "196k", 602043: "505k"}


def rows(label):
    r = []
    for name in (f"{label}.jsonl", f"{label}-505k.jsonl"):
        p = os.path.join(out, name)
        if os.path.exists(p):
            r += [json.loads(l) for l in open(p) if l.startswith("{")]
    return r


def metrics(label, which):
    p = os.path.join(out, f"{label}.metrics-{which}.json")
    try:
        return json.load(open(p))
    except Exception:
        return {}


def window(label):
    """(prompts_start, end of the timed prompts) from the arm's meta, as naive local datetimes."""
    from datetime import datetime
    a = b = None
    for line in open(os.path.join(out, f"{label}.meta")):
        k, _, v = line.strip().partition(" ")
        if k in ("prompts_start", "plan_start", "done") and v:
            t = datetime.fromisoformat(v.split()[0]).replace(tzinfo=None)
            if k == "prompts_start":
                a = t
            elif b is None:
                b = t
    return a, b


def vram_floor(label, timed=False):
    """Minimum free MiB per GPU over the arm (boot to teardown), or over the timed prompts only."""
    from datetime import datetime
    p = os.path.join(out, f"{label}.vram")
    lo = {}
    if not os.path.exists(p):
        return lo
    a, b = window(label) if timed else (None, None)
    for line in open(p):
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 3 and parts[2].isdigit():
            if timed:
                t = datetime.strptime(parts[0], "%Y/%m/%d %H:%M:%S.%f")
                if a is None or t < a or (b is not None and t > b):
                    continue
            lo[parts[1]] = min(lo.get(parts[1], 1 << 30), int(parts[2]))
    return lo


ref = {d["seed"]: (d.get("content_sha256"), d.get("reasoning_sha256")) for d in rows(labels[0])}
print(f"{'arm':5} {'60k s1':>7} {'60k s2':>7} {'60k mean':>8} {'196k s1':>8} {'196k s2':>8} {'196k mean':>9} "
      f"{'tok/s 196k':>10} {'505k':>6} ident plan         diet: chunks fences allocs staged waits joins moves kept mirrors  vram_min_MiB")
for lab in labels:
    rs = rows(lab)
    by = {}
    for d in rs:
        by.setdefault(SIZES.get(d["seed"], "?"), []).append(d)
    t60 = [d["ttft_s"] for d in by.get("60k", [])]
    t196 = [d["ttft_s"] for d in by.get("196k", [])]
    tok196 = [d["prompt_tokens"] / d["ttft_s"] for d in by.get("196k", [])]
    big_t = [d["ttft_s"] for d in by.get("505k", [])]
    ident = all(ref.get(d["seed"]) == (d.get("content_sha256"), d.get("reasoning_sha256")) for d in rs
                if d["seed"] in ref) and bool(rs)
    plan = ""
    pp = os.path.join(out, f"{lab}-plan.jsonl")
    if os.path.exists(pp):
        for l in open(pp):
            try:
                d = json.loads(l)
            except ValueError:
                continue
            if d.get("summary"):
                plan = d["sha256"][:12]
    a, b = metrics(lab, "before"), metrics(lab, "prompts")
    keys = ("chunks", "layer_fences", "pool_allocations", "staged_uploads", "staged_waits", "peer_index_joins",
            "peer_moves", "host_waits_kept", "mirror_allocs")
    cp = " ".join(str(b.get("prompt_sync_diet_" + k, 0) - a.get("prompt_sync_diet_" + k, 0))
                  if "prompt_sync_diet_chunks" in b else "-" for k in keys)
    f = lambda xs, i: f"{xs[i]:.2f}" if len(xs) > i else "-"
    m = lambda xs: f"{sum(xs) / len(xs):.2f}" if xs else "-"
    print(f"{lab:5} {f(t60, 0):>7} {f(t60, 1):>7} {m(t60):>8} {f(t196, 0):>8} {f(t196, 1):>8} {m(t196):>9} "
          f"{(sum(tok196) / len(tok196) if tok196 else 0):>10.0f} {f(big_t, 0):>6} "
          f"{'yes' if ident else 'NO':5} {plan:12} {cp:>26}  {vram_floor(lab, True)} all {vram_floor(lab)}")
