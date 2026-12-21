#!/usr/bin/env python3
"""summ.py: speed tables of session reuse-decode-kv (benchmarks/harness/plans/reuse-decode-kv.md; CPU only).

Adapted from turn-rows-20261220/summ.py (branch experiment/turn-rows).

  summ.py --line OUT LABEL   one log line for a run
  summ.py --table OUT        the bracket tables (c3-<arm><a|b>, ud1-<arm>, c1-<arm>, e25-<arm>, plan1-<arm>)

Per C3 run (c3_split.py's layout: <label>.jsonl, .engine.log.gz, .metrics-before.json, .metrics-after.json):
per-client decode tok/s and the others-prefilling share (analysis/c3_split.py), aggregate tok/s, computed prompt rows
per request (all requests; the conversations' later requests), TTFT by class (user = a later turn's first request,
tool = request > 0, prefilling = >= 1,024 computed rows), per-task hashes.
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "harness" / "analysis"))
import c3_split  # noqa: E402
import gzip  # noqa: E402
import re  # noqa: E402

PREFILLING_ROWS = 1024
ARMS = ("C1", "X", "C2")


def q(xs, f):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(f * (len(xs) - 1))))] if xs else None


KINDS = ("own-output-kv", "own-output-derived", "own-output-exact", "turn", "grid", "last_prefix", "last_compute",
         "pow2")


def kinds(out: Path, label: str) -> dict:
    """Admission restore kinds of a run (the engine's `prefix grid restore=` lines, foreground only)."""
    log = out / f"{label}.engine.log.gz"
    counts = {}
    if log.exists():
        for ln in gzip.open(log, "rt", errors="replace"):
            m = re.search(r"prefix grid restore=(\S+) .*rows_saved=(\d+)(.*)$", ln)
            if m and "idle" not in m.group(3):
                counts[m.group(1)] = counts.get(m.group(1), 0) + 1
    return counts


def edits(out: Path, label: str) -> dict | None:
    """25.6k edits: whole-wave tok/s of the measured waves and the content / reasoning hashes per wave."""
    p = out / f"{label}.jsonl"
    if not p.exists():
        return None
    waves = [json.loads(ln) for ln in open(p) if ln.startswith("{") and '"wave"' in ln]
    measured = [w for w in waves if not w.get("warmup")]
    return dict(whole=[w.get("whole_wave_tok_s") for w in measured], upstream=[w.get("upstream_tok_s") for w in measured],
                hashes=[sorted((r["start_function"], r["content_sha256"][:8], r["reasoning_sha256"][:8])
                               for r in w["rows"]) for w in waves],
                functions=all(r.get("first_function_present", True) for w in waves for r in w["rows"]))


def records(out: Path, label: str):
    recs = [json.loads(line) for line in open(out / f"{label}.jsonl") if line.strip().startswith("{")]
    tasks = [r for r in recs if r.get("task") and "rows" in r]
    summary = ([r for r in recs if r.get("aggregate_tok_s") is not None or r.get("hashes")] or [{}])[-1]
    return tasks, summary


def computed(x):
    return x["prompt_tokens"] - (x.get("restored") or x.get("cached_tokens") or 0)


def run(out: Path, label: str, split=True) -> dict:
    tasks, summary = records(out, label)
    rows = [x | {"client": t.get("client", 0)} for t in tasks for x in t["rows"]]
    later = [x for t in tasks for x in t["rows"][1:]]
    classes = {
        "user": [x["ttft_s"] for x in rows if x["turn"] > 0 and x["request"] == 0],
        "tool": [x["ttft_s"] for x in rows if x["request"] > 0],
        "prefilling": [x["ttft_s"] for x in rows if computed(x) >= PREFILLING_ROWS],
        "later": [x["ttft_s"] for x in later],
    }
    r = {
        "label": label,
        "aggregate": summary.get("aggregate_tok_s"),
        "decode_tok_s": summary.get("decode_tok_s"),
        "output_tokens": summary.get("output_tokens"),
        "rows_all": st.mean(computed(x) for x in rows) if rows else None,
        "rows_later": st.mean(computed(x) for x in later) if later else None,
        "rows_later_p50": q([computed(x) for x in later], 0.5),
        "requests": len(rows),
        "ttft": {k: (st.mean(v) if v else None, q(v, 0.5), len(v)) for k, v in classes.items()},
        "sha": (summary.get("sha256") or "")[:12],
        "task_sha": {t["task"] + (f"@{t.get('client')}" if t.get("client") is not None else ""): t["sha256"][:12]
                     for t in tasks},
    }
    if split:
        log = out / f"{label}.engine.log.gz"
        m0, m1 = out / f"{label}.metrics-before.json", out / f"{label}.metrics-after.json"
        s = c3_split.analyse(label, out / f"{label}.jsonl", log if log.exists() else None,
                             m0 if m0.exists() else None, m1 if m1.exists() else None)
        r["per_client"] = s["per_client_mean_tok_s"]
        r["overlap"] = s["overlap_share_mean"]
    return r


def fmt(x, d=2):
    return "–" if x is None else f"{x:.{d}f}"


def line(out: Path, label: str) -> str:
    if label.startswith("e25-"):
        e = edits(out, label)
        return f"whole-wave {e['whole']} upstream {e['upstream']} functions {e['functions']}" if e else "–"
    c3 = label.startswith("c3-")
    r = run(out, label, split=c3)
    t = r["ttft"]
    head = (f"per-client {fmt(r.get('per_client'), 1)} agg {fmt(r['aggregate'], 1)} overlap "
            f"{fmt(100 * r['overlap'], 1) if r.get('overlap') is not None else '–'} % " if c3 else
            f"decode {fmt(r['decode_tok_s'], 1)} tok/s ")
    return (head + f"rows/req {fmt(r['rows_all'], 0)} (later {fmt(r['rows_later'], 0)}) TTFT tool/user med "
            f"{fmt(t['tool'][1])}/{fmt(t['user'][1])} s out {r['output_tokens']} sha {r['sha']} kinds {kinds(out, label)}")


def table(out: Path) -> str:
    L = ["# reuse-decode-kv session tables", "", "## Planning C3, T = 1", "",
         "| Arm | Seed base | Per-client tok/s | Aggregate tok/s | Others prefilling % | Rows / request (all / later, later p50) | "
         "TTFT later mean / p50 s | TTFT tool p50 s | TTFT user p50 s | TTFT prefilling mean s (n) | own-kv / derived "
         "restores | sha |",
         "|---|---:|---:|---:|---:|---|---|---:|---:|---|---|---|"]
    for arm in ARMS:
        for half, seed in (("a", 1000), ("b", 20261210)):
            lab = f"c3-{arm}{half}"
            if not (out / f"{lab}.jsonl").exists():
                continue
            r = run(out, lab)
            t = r["ttft"]
            L.append(f"| {arm} | {seed} | {fmt(r['per_client'], 1)} | {fmt(r['aggregate'], 1)} | "
                     f"{fmt(100 * r['overlap'], 1)} | {fmt(r['rows_all'], 0)} / {fmt(r['rows_later'], 0)}, "
                     f"{r['rows_later_p50']} | {fmt(t['later'][0])} / {fmt(t['later'][1])} | {fmt(t['tool'][1])} | "
                     f"{fmt(t['user'][1])} | {fmt(t['prefilling'][0])} ({t['prefilling'][2]}) | "
                     f"{kinds(out, lab).get('own-output-kv', 0)} / {kinds(out, lab).get('own-output-derived', 0)} | "
                     f"{r['sha']} |")
    for title, prefix in (("Agent-turn closed loop (ud1: H1 greedy C1, history 40,000, user delay 2 s, exact re-send)",
                           "ud1"), ("Planning C1, T = 1, seed base 777", "c1")):
        L += ["", f"## {title}", "",
              "| Arm | Decode tok/s | Wall s (sum of tasks) | Rows / request (later) | TTFT later mean s | TTFT tool p50 s | "
              "TTFT user p50 s | Requests | own-kv / derived | sha |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---|---|"]
        for arm in ARMS:
            lab = f"{prefix}-{arm}"
            if (out / f"{lab}.jsonl").exists():
                r = run(out, lab, split=False)
                t = r["ttft"]
                tasks, _ = records(out, lab)
                wall = sum(x.get("wall_s") or 0 for x in tasks)
                k = kinds(out, lab)
                L.append(f"| {arm} | {fmt(r['decode_tok_s'], 1)} | {fmt(wall, 1)} | {fmt(r['rows_later'], 0)} | "
                         f"{fmt(t['later'][0])} | {fmt(t['tool'][1])} | {fmt(t['user'][1])} | {r['requests']} | "
                         f"{k.get('own-output-kv', 0)} / {k.get('own-output-derived', 0)} | {r['sha']} |")
    L += ["", "## 25.6k edits, C6, one warm-up and one measured wave (single-turn: hashes must equal across arms)", "",
          "| Arm | Whole-wave tok/s | Upstream tok/s | Requested functions | Hashes = C1 |", "|---|---|---|---|---|"]
    base = edits(out, "e25-C1")
    for arm in ARMS:
        e = edits(out, f"e25-{arm}")
        if e:
            same = "–" if not base else ("yes" if e["hashes"] == base["hashes"] else "NO")
            L.append(f"| {arm} | {', '.join(fmt(x, 1) for x in e['whole'])} | {', '.join(fmt(x, 1) for x in e['upstream'])} "
                     f"| {'all' if e['functions'] else 'MISSING'} | {same} |")
    L += ["", "## Identity", "", "| Arm | plan1 sha (ref 621a01bf3ed2) |", "|---|---|"]
    for arm in ARMS:
        p = out / f"plan1-{arm}.jsonl"
        sha = run(out, f"plan1-{arm}", split=False)["task_sha"] if p.exists() else {}
        L.append(f"| {arm} | {', '.join(sha.values()) or '–'} |")
    return "\n".join(L) + "\n"


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[0] == "--line":
        print(line(Path(argv[1]), argv[2]))
    elif len(argv) == 2 and argv[0] == "--table":
        print(table(Path(argv[1])))
    else:
        print(__doc__, file=sys.stderr)
        return 64
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
