#!/usr/bin/env python3
"""Arm table of the prompt-small-levers bracket (benchmarks/harness/plans/prompt-small-levers.md), from session
request-fixed-cost's table.py (prompt_small_levers counters and prefill tok/s added).
usage: table.py <out dir> LABEL...      the full table
       table.py --summary <out dir> LABEL   one line for session.log
Per arm: TTFT per size (60k, 196k: two seeds; 505k: one), content hashes against this session's first control (C1;
DIFFER stops the session) and against session cmp-1214 (informational: the candidate's own bracket gates its levers),
planning hash, scratch recoveries and OOM retries, minimum free VRAM per GPU in the timed prompts, lever counters
(sync diet, fuse chain, owner window incl. x_push_early*)."""
import datetime
import gzip
import json
import os
import re
import sys

SIZE = {602041: "60k", 5817: "60k", 602042: "196k", 5818: "196k", 602043: "505k"}
REF = {602041: "3fc17bbcefdd", 5817: "c9381c90daa7", 602042: "0875c8c13364", 5818: "9cd7e4e2545f",
       602043: "46cdedc48ca4"}
PLAN_REF = "61da3309f2d4"


def rows(out, label):
    r = []
    for name in (f"{label}.jsonl", f"{label}-505k.jsonl"):
        p = os.path.join(out, name)
        if os.path.exists(p):
            r += [json.loads(line) for line in open(p) if line.startswith("{")]
    return r


def metrics(out, label, which):
    try:
        return json.load(open(os.path.join(out, f"{label}.metrics-{which}.json")))
    except (OSError, ValueError):
        return {}


def plan_hash(out, label):
    try:
        for line in open(os.path.join(out, f"{label}-plan.jsonl")):
            d = json.loads(line)
            if d.get("summary"):
                return d["sha256"][:12]
    except (OSError, ValueError):
        pass
    return None


def vram(out, label):
    low = {}
    try:
        meta = open(os.path.join(out, f"{label}.meta")).read()
        t0 = datetime.datetime.fromisoformat(re.search(r"prompts_start (\S+)", meta).group(1)).replace(tzinfo=None)
        m = re.search(r"prompts_end (\S+)", meta)
        t1 = datetime.datetime.fromisoformat(m.group(1)).replace(tzinfo=None) if m else None
    except (OSError, AttributeError):
        return low
    p = os.path.join(out, f"{label}.vram")
    src = open(p) if os.path.exists(p) else gzip.open(p + ".gz", "rt") if os.path.exists(p + ".gz") else None
    for line in src or []:
        f = [x.strip() for x in line.split(",")]
        if len(f) != 3 or not f[2].isdigit():
            continue
        ts = datetime.datetime.strptime(f[0][:19], "%Y/%m/%d %H:%M:%S")
        if ts >= t0 and (t1 is None or ts <= t1):
            low[f[1]] = min(low.get(f[1], 1 << 30), int(f[2]))
    return low


def delta(a, b, keys):
    return {k: b.get(k, 0) - a.get(k, 0) for k in keys if isinstance(b.get(k), (int, float))}


def counters(out, label):
    before, prompts, after = (metrics(out, label, w) for w in ("before", "prompts", "after"))
    rec = ("scratch_recoveries", "scratch_recovery_failures", "oom_retries")
    flat = [{**m, "oom_retries": (m.get("errors") or {}).get("oom_retries", 0)} for m in (before, prompts, after)]
    d = {"prompts": delta(flat[0], flat[1], rec), "arm": delta(flat[0], flat[2], rec)}
    sd = [k for k in after if k.startswith("prompt_sync_diet_")]
    d["sync_diet"] = delta(before, after, sd)
    for key in ("prompt_fuse_chain", "owner_window", "prompt_small_levers"):
        a, b = before.get(key) or {}, after.get(key) or {}
        d[key] = delta(a, b, b.keys()) if b else {}
    ow = after.get("owner_window") or {}
    for k in ("route_read_sm", "route_read_sm_verified", "route_read_sm_mismatches", "hot_before_cold_groups",
              "x_push_early", "x_push_early_slices", "x_push_early_free", "x_push_early_declined",
              "route_split", "route_split_verified", "route_split_mismatches"):
        if k in after:   # flattened form
            d["owner_window"][k] = after[k] - before.get(k, 0)
        elif k in ow:
            d["owner_window"].setdefault(k, ow[k] - (before.get("owner_window") or {}).get(k, 0))
    return d


def recovery_bursts(out, label):
    """`scratch recovery: pooled-scratch` server-log lines grouped into bursts (lines < 1 s apart: one prompt chunk,
    review 2026-12-19 A): (lines, bursts, max lines per burst). Fusion without the release fix: 36-40 per planning
    chunk; with it, expected 0-6 as flag off."""
    p = os.path.join(out, f"{label}.server.log")
    src = open(p, errors="replace") if os.path.exists(p) else \
        gzip.open(p + ".gz", "rt", errors="replace") if os.path.exists(p + ".gz") else None
    stamps = []
    for line in src or []:
        if "scratch recovery: pooled-scratch" in line:
            try:
                stamps.append(datetime.datetime.fromisoformat(line.split()[0][:26]))
            except ValueError:
                pass
    bursts = []
    for i, t in enumerate(stamps):
        if i and (t - stamps[i - 1]).total_seconds() < 1.0:
            bursts[-1] += 1
        else:
            bursts.append(1)
    return len(stamps), len(bursts), max(bursts, default=0)


def control_hashes(out):
    """The session's first control (C1): seed -> content hash."""
    return {x["seed"]: x["content_sha256"][:12] for x in rows(out, "C1")}


def summary(out, label):
    r = rows(out, label)
    ctl = control_hashes(out)
    parts = []
    for x in r:
        h = x["content_sha256"][:12]
        tag = "" if ctl.get(x["seed"]) in (None, h) else ":DIFFER"
        if REF.get(x["seed"]) not in (None, h):
            tag += ":not-cmp1214"
        parts.append(f"{SIZE.get(x['seed'], x['seed'])}:{x['ttft_s']:.2f}s:{h}{tag}")
    ph = plan_hash(out, label)
    if ph:
        # Production (five flags) keeps 61da3309f2d4 (session router-early-fp8-push P2): a different hash is DIFFER.
        parts.append(f"plan:{ph}" + ("" if ph == PLAN_REF else ":DIFFER"))
    c = counters(out, label)
    parts.append(f"recoveries prompts/arm {c['prompts'].get('scratch_recoveries', '?')}/{c['arm'].get('scratch_recoveries', '?')}")
    n, b, m = recovery_bursts(out, label)
    parts.append(f"pooled-scratch {n} in {b} bursts (max {m})")
    for k in ("route_read_sm_mismatches", "route_split_mismatches"):
        mism = c["owner_window"].get(k, 0)
        if mism:
            parts.append(f"{k}:{mism}:DIFFER")
    parts.append(f"levers {c['prompt_small_levers'] or 'absent'}")
    return " ".join(parts)


def table(out, labels):
    means = {}
    ctl = control_hashes(out)
    print("| Arm | 60k TTFT s | 196k TTFT s | 505k TTFT s | 60k / 196k prefill tok/s | hashes vs C1 | hashes vs cmp-1214 | planning | scratch recoveries prompts / arm | errors.oom_retries prompts / arm | min free VRAM MiB (timed) |")
    print("|---|---:|---:|---:|---:|---|---|---|---:|---:|---|")
    for label in labels:
        r = rows(out, label)
        by = {}
        for x in r:
            by.setdefault(SIZE.get(x["seed"], str(x["seed"])), []).append(x)
        cells = []
        for size in ("60k", "196k", "505k"):
            xs = by.get(size, [])
            if xs:
                means[(label, size)] = sum(x["ttft_s"] for x in xs) / len(xs)
                cells.append(f"{means[(label, size)]:.2f}")
            else:
                cells.append("—")
        rate = []
        for size in ("60k", "196k"):
            xs = by.get(size, [])
            rate.append(f"{sum(x['prompt_tokens'] / x['ttft_s'] for x in xs) / len(xs):,.0f}" if xs else "—")
        cells.append(" / ".join(rate))
        ok = all(x["content_sha256"][:12] == REF[x["seed"]] for x in r if x["seed"] in REF)
        same = all(x["content_sha256"][:12] == ctl[x["seed"]] for x in r if x["seed"] in ctl)
        ph = plan_hash(out, label) or "—"
        c = counters(out, label)
        rec = f"{c['prompts'].get('scratch_recoveries', '?')} / {c['arm'].get('scratch_recoveries', '?')}"
        oom = f"{c['prompts'].get('oom_retries', '?')} / {c['arm'].get('oom_retries', '?')}"
        print(f"| {label} | " + " | ".join(cells) + f" | {'equal' if same and r else 'DIFFER' if r else '—'} | "
              f"{'equal' if ok and r else 'differ' if r else '—'} | {ph} | "
              f"{rec} | {oom} | {vram(out, label)} |")
    print("\nPer prompt:")
    for label in labels:
        for x in rows(out, label):
            print(f"  {label} seed {x['seed']} tokens {x['prompt_tokens']} ttft {x['ttft_s']:.3f} content "
                  f"{x['content_sha256'][:12]} reasoning {x['reasoning_sha256'][:12]}")
    print("\nPooled-scratch recoveries in the server log (bursts = lines < 1 s apart, about one prompt chunk):")
    for label in labels:
        n, b, m = recovery_bursts(out, label)
        print(f"  {label}: {n} lines in {b} bursts, max {m} per burst")
    print("\nLever counters (whole arm):")
    for label in labels:
        c = counters(out, label)
        print(f"  {label}: prompt_small_levers {c['prompt_small_levers'] or 'absent'}")
    print("\nEach X arm against its two neighbouring controls (verdict rule in the plan: faster than BOTH, outside ~1 %):")
    order = list(labels)
    for i, x in enumerate(order):
        if not x.startswith("X"):
            continue
        left = next((order[j] for j in range(i - 1, -1, -1) if order[j].startswith("C")), None)
        right = next((order[j] for j in range(i + 1, len(order)) if order[j].startswith("C")), None)
        for size in ("60k", "196k", "505k"):
            if (x, size) not in means:
                continue
            vs = [f"{c} {100 * (means[(x, size)] / means[(c, size)] - 1):+.1f} %" for c in (left, right)
                  if c and (c, size) in means]
            print(f"  {x} {size} {means[(x, size)]:.2f} s: " + ", ".join(vs))


if __name__ == "__main__":
    if sys.argv[1] == "--summary":
        print(summary(sys.argv[2], sys.argv[3]))
    else:
        table(sys.argv[1], sys.argv[2:])
