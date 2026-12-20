#!/usr/bin/env python3
"""Arm table of the collect-wait bracket (benchmarks/harness/plans/collect-wait.md; adapted from the
prefill-round2-combo table).
usage: table.py <out dir> LABEL...      the full table
       table.py --summary <out dir> LABEL   one line for session.log
Per arm: TTFT per size (60k, 196k: two seeds each), content hashes against session cmp-1214 (exact arms must match;
the owner-share arms XS* are recorded only), planning hash, scratch recoveries and allocation OOM retries, minimum free
VRAM per GPU in the timed prompts, lever counters (owner window incl. cold_after_x_*, owner_share_* with the
realised owner row share), and the quality suite against session cmp-1214's N2 run and the in-session control."""
import datetime
import gzip
import json
import os
import pathlib
import re
import sys

SIZE = {602041: "60k", 5817: "60k", 602042: "196k", 5818: "196k", 602043: "505k"}
REF = {602041: "3fc17bbcefdd", 5817: "c9381c90daa7", 602042: "0875c8c13364", 5818: "9cd7e4e2545f",
       602043: "46cdedc48ca4"}
PLAN_REF = "61da3309f2d4"
N2_PROBE = pathlib.Path(__file__).resolve().parents[1] / "session-cmp-1214-20261215/cmp/N2-quality-probe.jsonl"
# Items known to flip between engines of equal quality (BENCHMARKS.md "Quality"; 0-based probe order): GSM8K
# item 100, HumanEval/32.
KNOWN = {("gsm8k", 100), ("humaneval", 32)}
OW_KEYS = ("route_read_sm", "route_read_sm_verified", "route_read_sm_mismatches", "hot_before_cold_groups",
           "cold_after_x_groups", "cold_after_x_inert", "owner_share_layers", "owner_share_rows",
           "owner_share_primary_rows_parity", "owner_share_primary_rows", "owner_share_moved_rows",
           "owner_share_moved_experts")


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
    for key in ("prompt_fuse_chain", "owner_window"):
        a, b = before.get(key) or {}, after.get(key) or {}
        d[key] = delta(a, b, b.keys()) if b else {}
    ow = after.get("owner_window") or {}
    for k in OW_KEYS:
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


def probe(path):
    """Per item of the quality probe: {(task, index): ok}."""
    seen, res = {}, {}
    try:
        for line in open(path):
            if line.startswith("{"):
                d = json.loads(line)
                i = seen.get(d["task"], 0)
                seen[d["task"]] = i + 1
                res[(d["task"], i)] = bool(d.get("ok"))
    except (OSError, ValueError, KeyError):
        return {}
    return res


def quality(out, label, ref_label=None):
    """Scores and the items that differ from N2 (and from the in-session control), the known two excluded."""
    mine = probe(os.path.join(out, f"{label}-quality-probe.jsonl"))
    if not mine:
        return None
    score = {t: (sum(v for (tt, _), v in mine.items() if tt == t), sum(1 for (tt, _) in mine if tt == t))
             for t in ("gsm8k", "humaneval")}
    res = {"score": score}
    for name, ref in (("N2", probe(N2_PROBE)), (ref_label, probe(os.path.join(out, f"{ref_label}-quality-probe.jsonl"))
                                                if ref_label else {})):
        if name and ref:
            diff = sorted(k for k in mine if k in ref and mine[k] != ref[k])
            res[f"vs_{name}"] = {"differ": diff, "outside_known": [k for k in diff if k not in KNOWN]}
    needles = {}
    for nd in ("100k", "400k", "100k-2k"):
        try:
            needles[nd] = next((f"{d.get('hits')}/{d.get('of')}" for d in
                                (json.loads(line) for line in open(os.path.join(out, f"{label}-qneedles-{nd}.jsonl"))
                                 if line.startswith("{")) if d.get("kind") == "summary"), None)
        except (OSError, ValueError):
            pass
    res["needles"] = needles
    return res


def realised_share(ow):
    rows = ow.get("owner_share_rows", 0)
    if not rows:
        return None
    return round(ow.get("owner_share_primary_rows_parity", 0) / rows, 4), round(ow.get("owner_share_primary_rows", 0) / rows, 4)


def summary(out, label):
    r = rows(out, label)
    tag = ":differs(quality-gated)" if label.startswith("XS") else ":DIFFER"
    parts = [f"{SIZE.get(x['seed'], x['seed'])}:{x['ttft_s']:.2f}s:{x['content_sha256'][:12]}"
             + ("" if REF.get(x["seed"]) in (None, x["content_sha256"][:12]) else tag) for x in r]
    ph = plan_hash(out, label)
    if ph:
        parts.append(f"plan:{ph}" + ("" if ph == PLAN_REF else ":DIFFER"))
    c = counters(out, label)
    parts.append(f"recoveries prompts/arm {c['prompts'].get('scratch_recoveries', '?')}/{c['arm'].get('scratch_recoveries', '?')}")
    n, b, m = recovery_bursts(out, label)
    parts.append(f"pooled-scratch {n} in {b} bursts (max {m})")
    mism = c["owner_window"].get("route_read_sm_mismatches", 0)
    if mism:
        parts.append(f"route_read_sm_mismatches:{mism}:DIFFER")
    ow = c["owner_window"]
    if ow.get("cold_after_x_groups") or ow.get("cold_after_x_inert"):
        parts.append(f"cold_after_x {ow.get('cold_after_x_groups', 0)} groups, {ow.get('cold_after_x_inert', 0)} inert")
    share = realised_share(ow)
    if share:
        parts.append(f"owner row share parity {share[0]} -> placed {share[1]}")
    q = quality(out, label)
    if q:
        parts.append(f"quality {q['score']} needles {q['needles']}")
    return " ".join(parts)


def table(out, labels):
    means = {}
    print("| Arm | 60k TTFT s | 196k TTFT s | 505k TTFT s | hashes vs cmp-1214 | planning | scratch recoveries prompts / arm | errors.oom_retries prompts / arm | min free VRAM MiB (timed) |")
    print("|---|---:|---:|---:|---|---|---:|---:|---|")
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
        ok = all(x["content_sha256"][:12] == REF[x["seed"]] for x in r if x["seed"] in REF)
        ph = plan_hash(out, label) or "—"
        c = counters(out, label)
        rec = f"{c['prompts'].get('scratch_recoveries', '?')} / {c['arm'].get('scratch_recoveries', '?')}"
        oom = f"{c['prompts'].get('oom_retries', '?')} / {c['arm'].get('oom_retries', '?')}"
        print(f"| {label} | " + " | ".join(cells) + f" | {'equal' if ok and r else 'DIFFER' if r else '—'} | {ph} | "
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
        print(f"  {label}: sync_diet {c['sync_diet'] or 'absent'}; fuse_chain {c['prompt_fuse_chain'] or 'absent'}; "
              f"owner_window {c['owner_window'] or 'absent'}")
    print("\nOwner share (WW_PROMPT_OWNER_SHARE): primary row share by the parity rule -> after the placement:")
    for label in labels:
        share = realised_share(counters(out, label)["owner_window"])
        if share:
            print(f"  {label}: {share[0]} -> {share[1]}")
    controls = [x for x in labels if x.startswith("C") and quality(out, x)]
    print("\nQuality (GSM8K-200, HumanEval-164 per item against N2 of session cmp-1214 and the in-session control; "
          f"known flips {sorted(KNOWN)} excluded from 'outside_known'):")
    for label in labels:
        q = quality(out, label, controls[-1] if controls and controls[-1] != label else None)
        if q:
            print(f"  {label}: {json.dumps(q)}")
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
