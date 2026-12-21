#!/usr/bin/env python3
"""rows.py: computed prompt rows per planning request and their causes (session turn-rows, CPU only).

usage: rows.py classify FILE...      per run: requests, computed rows (mean, p10/50/90), rows by cause
       rows.py sim [--ends] FILE...  restore model of the turn-clip rule (WW_PREFIX_TURN_MIN_GAP, WW_PREFIX_TURN_END_GAP)
                                     against the observed restores, and the model for other gaps
       rows.py time LOG JSONL        fit prefill seconds = a + b * rows on the warm requests of one run

Inputs: tools/app_build.py output (one JSON line per task with `rows`: prompt_tokens, restored, output_tokens).
Causes (a request with a previous request in its conversation; prev = that request):
  - new message: tokens the client added after the previous output (P - prev P - prev output);
  - previous output: the previous response the client re-sent, recomputed because nothing restorable covers it;
  - min gap: rows of the previous prompt above the restore point, below prev last_prefix (= floor64(prev P - 1),
    which the previous request stored): prev last_prefix was no turn clip of this prompt (closer than the gap to
    the clip below it);
  - grid crossing: the same, when this prompt's last full chunk moved past the previous one (the restore falls to a
    chunk multiple);
  - first: a conversation's first request (cold or restored from another conversation's shared prefix).
"""
import gzip
import json
import re
import sys
from collections import Counter

CH = 12288


def f64(x):
    return x // 64 * 64


def tasks(path):
    for line in open(path):
        d = json.loads(line)
        if isinstance(d, dict) and "rows" in d:
            yield d


def classify(path):
    cats, kinds, per = Counter(), Counter(), []
    for t in tasks(path):
        prev = None
        for r in t["rows"]:
            P, R = r["prompt_tokens"], r.get("restored") or 0
            c = P - R
            per.append(c)
            if prev is None:
                cats["first"] += c
                kinds["first"] += 1
                prev = r
                continue
            pP, pO = prev["prompt_tokens"], prev["output_tokens"]
            plp = f64(pP - 1)
            new = max(0, P - pP - pO)
            lc_prev, lc = (pP - 1) // CH * CH, (P - 1) // CH * CH
            if R >= plp:
                kind, rest = "at-prev-end", c
            else:
                lost = plp - R
                kind = "crossing" if (lc > lc_prev and R <= lc_prev and R % CH == 0) else "min-gap"
                cats[kind] += lost
                rest = c - lost
            cats["new message"] += min(max(rest, 0), new)
            cats["previous output"] += max(0, rest - new)
            kinds[kind] += 1
            prev = r
    return cats, kinds, per


def q(xs, f):
    xs = sorted(xs)
    return xs[int(f * (len(xs) - 1))]


def cmd_classify(files):
    print("| Run | Requests | Rows / request | p10 / p50 / p90 | First | Previous output | Crossing | Min gap | New message |")
    print("|---|---:|---:|---|---:|---:|---:|---:|---:|")
    for f in files:
        cats, kinds, per = classify(f)
        tot = sum(per)
        pct = lambda k: f"{cats[k] / tot * 100:.1f} %"
        print(f"| {f.rsplit('/', 1)[-1]} | {len(per)} | {tot / len(per):.0f} | {q(per, .1)} / {q(per, .5)} / {q(per, .9)} | "
              f"{pct('first')} | {pct('previous output')} | {pct('crossing')} | {pct('min-gap')} | {pct('new message')} |")


def clips_for(P, cands, gs, ge):
    lc, lp, prev, out = (P - 1) // CH * CH, f64(P - 1), (P - 1) // CH * CH, []
    for at, kind in sorted(cands):
        if at >= lp:
            break
        if at > lc and at >= prev + (gs if kind == "s" else ge):
            out.append(at)
            prev = at
    return out


def sim(path, gs, ge, ends):
    tot = steps = n = obs = agree = 0
    for t in tasks(path):
        cands, stored = [], set()
        for k, r in enumerate(t["rows"]):
            P = r["prompt_tokens"]
            lp, lc = f64(P - 1), (P - 1) // CH * CH
            clips = clips_for(P, cands, gs, ge)
            if k:
                ok = [s for s in stored if (s in clips or (s % CH == 0 and s <= lc) or s == lp) and s < P]
                R = max(ok) if ok else 0
                tot += P - R
                n += 1
                obs += P - (r.get("restored") or 0)
                agree += R == (r.get("restored") or 0)
                steps += sum(1 for x in clips if x > R) + (lp > R) + 1
            stored.update(range(CH, lc + 1, CH))
            stored.add(lp)
            if ends:
                ecl = {e for e, kk in cands if kk == "e"}
                stored.update(x for x in clips if x in ecl)
            cands.append((lp, "s"))
            if ends:
                cands.append((f64(P + r["output_tokens"] + 1), "e"))
    return tot, n, steps, obs, agree


def cmd_sim(files, ends, a=0.163, b=0.000102):
    print("| Start gap | End gap | Rows / request | Steps / request | Model prefill s / request | Restores as observed |")
    print("|---:|---:|---:|---:|---:|---|")
    for gs, ge in [(1024, 1024), (512, 1024), (256, 1024), (128, 1024), (256, 256), (128, 128)]:
        if not ends and ge != 1024:
            continue
        T = N = S = O = A = 0
        for f in files:
            t, n, s, o, ag = sim(f, gs, ge, ends)
            T, N, S, O, A = T + t, N + n, S + s, O + o, A + ag
        print(f"| {gs} | {ge if ends else '–'} | {T / N:.0f} (observed {O / N:.0f}) | {S / N:.2f} | "
              f"{(a / 2 * S + b * T) / N:.3f} | {A} / {N} |")


def cmd_time(log, jsonl):
    want = {(r["prompt_tokens"], r.get("restored") or 0) for t in tasks(jsonl) for r in t["rows"]}
    pts = []
    opener = gzip.open if log.endswith(".gz") else open
    for line in opener(log, "rt"):
        m = re.search(r"prefill tokens=(\d+) reused=(\d+) seconds=([\d.]+)", line)
        if m and (int(m[1]), int(m[2])) in want and int(m[1]) - int(m[2]) < 20000:
            pts.append((int(m[1]) - int(m[2]), float(m[3])))
    n = len(pts)
    sx, sy = sum(p[0] for p in pts), sum(p[1] for p in pts)
    sxx, sxy = sum(p[0] ** 2 for p in pts), sum(p[0] * p[1] for p in pts)
    b = (n * sxy - sx * sy) / (n * sxx - sx * sx)
    print(f"n={n} a={(sy - b * sx) / n:.3f} s b={b * 1000:.4f} ms/row")


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "classify":
        cmd_classify(args)
    elif cmd == "sim":
        ends = "--ends" in args
        cmd_sim([a for a in args if a != "--ends"], ends)
    elif cmd == "time":
        cmd_time(*args)
