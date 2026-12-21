#!/usr/bin/env python3
"""summ.py: tables of session turn-rows (benchmarks/harness/plans/turn-rows.md; CPU only).

Adapted from mixed-step-20261220/summ.py (branch experiment/mixed-step).

  summ.py --line OUT LABEL   one log line for a run
  summ.py --table OUT        the bracket tables (c3-<arm><a|b>, ud1-<arm>, cold-<arm>, plan1-<arm>, K)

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
sys.path.insert(0, str(HERE / "cpu"))
import c3_split  # noqa: E402
import rows as rows_mod  # noqa: E402

PREFILLING_ROWS = 1024
ARMS = ("C1", "X", "C2")


def q(xs, f):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(f * (len(xs) - 1))))] if xs else None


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
    c3 = label.startswith("c3-")
    r = run(out, label, split=c3)
    t = r["ttft"]
    head = (f"per-client {fmt(r.get('per_client'), 1)} agg {fmt(r['aggregate'], 1)} overlap "
            f"{fmt(100 * r['overlap'], 1) if r.get('overlap') is not None else '–'} % " if c3 else
            f"decode {fmt(r['decode_tok_s'], 1)} tok/s ")
    return (head + f"rows/req {fmt(r['rows_all'], 0)} (later {fmt(r['rows_later'], 0)}) TTFT tool/user med "
            f"{fmt(t['tool'][1])}/{fmt(t['user'][1])} s out {r['output_tokens']} sha {r['sha']}")


def table(out: Path) -> str:
    L = ["# turn-rows session tables", "", "## Planning C3, T = 1", "",
         "| Arm | Seed base | Per-client tok/s | Aggregate tok/s | Others prefilling % | Rows / request (all / later, later p50) | "
         "TTFT later mean / p50 s | TTFT tool p50 s | TTFT user p50 s | TTFT prefilling mean s (n) | sha |",
         "|---|---:|---:|---:|---:|---|---|---:|---:|---|---|"]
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
                     f"{fmt(t['user'][1])} | {fmt(t['prefilling'][0])} ({t['prefilling'][2]}) | {r['sha']} |")
    L += ["", "## Agent-turn closed loop (ud1: H1 greedy C1, history 40,000, user delay 2 s, exact re-send)", "",
          "| Arm | Decode tok/s | Rows / request (later) | TTFT tool p50 s | TTFT user p50 s | Requests | sha |",
          "|---|---:|---:|---:|---:|---:|---|"]
    for arm in ARMS:
        lab = f"ud1-{arm}"
        if (out / f"{lab}.jsonl").exists():
            r = run(out, lab, split=False)
            t = r["ttft"]
            L.append(f"| {arm} | {fmt(r['decode_tok_s'], 1)} | {fmt(r['rows_later'], 0)} | {fmt(t['tool'][1])} | "
                     f"{fmt(t['user'][1])} | {r['requests']} | {r['sha']} |")
    L += ["", "## Identity and guards", "", "| Arm | plan1 sha (ref 621a01bf3ed2) | Cold ~60k TTFT s |", "|---|---|---:|"]
    for arm in ARMS:
        p = out / f"plan1-{arm}.jsonl"
        sha = run(out, f"plan1-{arm}", split=False)["task_sha"] if p.exists() else {}
        ttft = None
        c = out / f"cold-{arm}.jsonl"
        if c.exists():
            for ln in open(c):
                if ln.startswith("{") and "ttft_s" in ln:
                    ttft = json.loads(ln)["ttft_s"]
        L.append(f"| {arm} | {', '.join(sha.values()) or '–'} | {fmt(ttft, 3)} |")
    k = out / "K-resend.jsonl"
    if k.exists():
        L += ["", "## Exactness: cold re-sends of X's restored requests (K)", "",
              "| Pick | Prompt | Warm restored | Cold restored | Same output |", "|---|---:|---:|---:|---|"]
        for ln in open(k):
            d = json.loads(ln)
            p = d["pick"]
            L.append(f"| {p['task']}#{p['index']} | {d['prompt']} | {p['restored']} | {d['restored']} | "
                     f"{'yes' if d['same'] else 'NO'} |")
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
