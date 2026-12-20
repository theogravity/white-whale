#!/usr/bin/env python3
"""summ.py: tables of session mixed-step (benchmarks/harness/plans/mixed-step.md; CPU only).

Adapted from interleave-revival-20261219/summ.py (branch experiment/interleave-revival): the prefill-flags bracket
(production prompt-path flags on = C, off = F) on planning C3 T = 1.

  summ.py --line OUT LABEL   one log line for a run: per-client mean tok/s, aggregate, counters, session sha
  summ.py --table OUT        the T = 1 bracket of session.sh (one held boot, P- runs)
  summ.py --table2 OUT       the T = 1 bracket of session2.sh (one cold boot per arm, R- runs)

Per run (c3_split.py's layout: <label>.jsonl, .engine.log.gz, .metrics-before.json, .metrics-after.json):
  - per-client decode tok/s and the others-prefilling overlap share (analysis/c3_split.py);
  - aggregate tok/s (app_build's session tokens / wall);
  - TTFT by request class: first (turn 0, request 0), user (a later turn's first request), tool (request > 0), and
    of prefilling requests (>= 1,024 computed rows);
  - per-task hashes (summary `hashes`, task@project keys).
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "harness" / "analysis"))
import c3_split  # noqa: E402

PREFILLING_ROWS = 1024
P_ARMS = ("C1a", "C1b", "Fa", "Fb", "C2a", "C2b")
R_ARMS = ("C1a", "C1b", "Fa", "Fb", "C2a", "C2b")  # session2.sh: one cold boot per arm (C1, F, C2)


def q(xs, f):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(f * (len(xs) - 1))))] if xs else None


def records(out: Path, label: str):
    recs = [json.loads(line) for line in open(out / f"{label}.jsonl") if line.strip()]
    tasks = [r for r in recs if r.get("task") and "rows" in r]
    summary = ([r for r in recs if r.get("summary")] or [{}])[-1]
    return tasks, summary


def run(out: Path, label: str) -> dict:
    tasks, summary = records(out, label)
    rows = [x | {"client": t.get("client", 0)} for t in tasks for x in t["rows"]]

    def computed(x):
        return x["prompt_tokens"] - (x.get("restored") or x.get("cached_tokens") or 0)

    classes = {
        "first": [x["ttft_s"] for x in rows if x["turn"] == 0 and x["request"] == 0],
        "user": [x["ttft_s"] for x in rows if x["turn"] > 0 and x["request"] == 0],
        "tool": [x["ttft_s"] for x in rows if x["request"] > 0],
        "prefilling": [x["ttft_s"] for x in rows if computed(x) >= PREFILLING_ROWS],
    }
    log = out / f"{label}.engine.log.gz"
    m0, m1 = out / f"{label}.metrics-before.json", out / f"{label}.metrics-after.json"
    split = c3_split.analyse(label, out / f"{label}.jsonl", log if log.exists() else None,
                             m0 if m0.exists() else None, m1 if m1.exists() else None)
    return {
        "label": label,
        "per_client": [round(o["tok_s"], 1) for _, o in sorted(split["clients"].items())],
        "per_client_mean": split["per_client_mean_tok_s"],
        "overlap": split["overlap_share_mean"],
        "aggregate": summary.get("aggregate_tok_s"),
        "output_tokens": summary.get("output_tokens"),
        "wall_s": summary.get("wall_s"),
        "ttft": {k: (st.mean(v) if v else None, q(v, 0.5), q(v, 0.95), len(v)) for k, v in classes.items()},
        "sha": (summary.get("sha256") or "")[:12],
        "hashes": summary.get("hashes") or {},
    }


def fmt(x, d=2):
    return "–" if x is None else f"{x:.{d}f}"


def line(out: Path, label: str) -> str:
    r = run(out, label)
    return (f"per-client {fmt(r['per_client_mean'], 1)} ({' / '.join(map(str, r['per_client']))}) agg "
            f"{fmt(r['aggregate'], 1)} overlap {fmt(100 * r['overlap'], 1)} % prefilling TTFT "
            f"{fmt(r['ttft']['prefilling'][0])} s (n {r['ttft']['prefilling'][3]}) out {r['output_tokens']} "
            f"wall {fmt(r['wall_s'], 1)} sha {r['sha']}")


def table(out: Path, prefix: str = "P", arms=P_ARMS, title: str = "one held boot") -> str:
    lines = [f"# mixed-step session tables: prefill flags on (C) / off (F), planning C3 T = 1, {title}", "",
             "| Arm | Seed base | per-client tok/s | aggregate tok/s | output tokens | wall s | others prefilling % | "
             "TTFT prefilling s (n) | TTFT user s | TTFT tool s | sha |",
             "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|"]
    for arm in arms:
        if not (out / f"{prefix}-{arm}.jsonl").exists():
            continue
        r = run(out, f"{prefix}-{arm}")
        t = r["ttft"]
        seed = 1000 if arm.endswith("a") else 20261210
        lines.append(
            f"| {arm} | {seed} | {fmt(r['per_client_mean'], 1)} | {fmt(r['aggregate'], 1)} | {r['output_tokens']} | "
            f"{fmt(r['wall_s'], 1)} | {fmt(100 * r['overlap'], 1)} | {fmt(t['prefilling'][0])} ({t['prefilling'][3]}) | "
            f"{fmt(t['user'][0])} | {fmt(t['tool'][0])} | {r['sha']} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[0] == "--line":
        print(line(Path(argv[1]), argv[2]))
    elif len(argv) == 2 and argv[0] == "--table":
        print(table(Path(argv[1])))
    elif len(argv) == 2 and argv[0] == "--table2":
        print(table(Path(argv[1]), "R", R_ARMS, "one cold boot per arm (fresh regime)"))
    else:
        print(__doc__, file=sys.stderr)
        return 64
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
