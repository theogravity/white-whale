#!/usr/bin/env python3
"""summ.py: tables of the interleave-revival session (benchmarks/harness/plans/interleave-revival.md; CPU only).

  summ.py --line OUT LABEL   one log line for a run: per-client mean tok/s, aggregate, counters, session sha
  summ.py --identity OUT     the identity verdict of step I (pairs IA/IB, IC/ID, IE/IF); prints DIFFER on a failure
  summ.py --table OUT        the report tables (identity, the T = 1 bracket per arm, closed loop, guards pointer)

Per run (c3_split.py's layout: <label>.jsonl, .engine.log.gz, .metrics-before.json, .metrics-after.json):
  - per-client decode tok/s and the others-prefilling overlap share (analysis/c3_split.py);
  - aggregate tok/s (app_build's session tokens / wall);
  - TTFT by request class: first (turn 0, request 0), user (a later turn's first request), tool (request > 0), and
    of prefilling requests (>= 1,024 computed rows);
  - the `/metrics` prefill_interleave deltas and the fallback rate (fallback_whole_chunks / eligible_chunks);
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
COUNTERS = ("rounds", "eligible_chunks", "chunks", "subchunks", "yielded_decode_steps", "fallback_whole_chunks",
            "fallback_finished_early", "fallback_delay_cap", "fallback_other_prompt", "fallback_path", "delay_ms")
IDENTITY_PAIRS = (("IA-off-fresh", "IB-on-replay"), ("IC-on-fresh", "ID-off-replay"), ("IE-off-fresh", "IF-off-replay"))
P_ARMS = ("C1", "X1024a", "X512a", "C2", "X512b", "X1024b", "C3")
T_ARMS = ("TC1", "TX1", "TC2", "TX2")


def q(xs, f):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(f * (len(xs) - 1))))] if xs else None


def records(out: Path, label: str):
    recs = [json.loads(line) for line in open(out / f"{label}.jsonl") if line.strip()]
    tasks = [r for r in recs if r.get("task") and "rows" in r]
    summary = ([r for r in recs if r.get("summary")] or [{}])[-1]
    return tasks, summary


def counters(out: Path, label: str) -> dict:
    def pick(name):
        p = out / f"{label}.metrics-{name}.json"
        return (json.load(open(p)).get("prefill_interleave") or {}) if p.exists() and p.stat().st_size else {}
    a, b = pick("before"), pick("after")
    d = {k: (b.get(k) or 0) - (a.get(k) or 0) for k in COUNTERS}
    d["fallback_rate"] = d["fallback_whole_chunks"] / d["eligible_chunks"] if d["eligible_chunks"] else None
    return d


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
        "counters": counters(out, label),
        "sha": (summary.get("sha256") or "")[:12],
        "hashes": summary.get("hashes") or {},
    }


def fmt(x, d=2):
    return "–" if x is None else f"{x:.{d}f}"


def line(out: Path, label: str) -> str:
    r = run(out, label)
    c = r["counters"]
    return (f"per-client {fmt(r['per_client_mean'], 1)} ({' / '.join(map(str, r['per_client']))}) agg "
            f"{fmt(r['aggregate'], 1)} overlap {fmt(100 * r['overlap'], 1)} % prefilling TTFT "
            f"{fmt(r['ttft']['prefilling'][0])} s chunks {c['chunks']}/{c['eligible_chunks']} yields "
            f"{c['yielded_decode_steps']} fallback rate {fmt(c['fallback_rate'])} sha {r['sha']}")


def identity(out: Path) -> str:
    parts = []
    for a, b in IDENTITY_PAIRS:
        if not (out / f"{a}.jsonl").exists() or not (out / f"{b}.jsonl").exists():
            parts.append(f"{a}/{b} MISSING DIFFER")
            continue
        ha, hb = run(out, a)["hashes"], run(out, b)["hashes"]
        same = sum(1 for k in ha if hb.get(k) == ha[k])
        ok = ha and same == len(ha) == len(hb)
        parts.append(f"{a}/{b} {same}/{len(ha)} {'same' if ok else 'DIFFER'}")
    on = run(out, "IC-on-fresh")["counters"] if (out / "IC-on-fresh.jsonl").exists() else {}
    if not on.get("chunks"):
        parts.append("IC-on-fresh sliced no chunk: NOT A TEST (DIFFER)")
    else:
        parts.append(f"IC-on-fresh sliced {on['chunks']} chunks, {on['yielded_decode_steps']} yields")
    return "; ".join(parts)


def merged(out: Path, name: str, halves) -> dict | None:
    rs = [run(out, h) for h in halves if (out / f"{h}.jsonl").exists()]
    if not rs:
        return None
    toks = sum(r["output_tokens"] or 0 for r in rs)
    wall = sum(r["wall_s"] or 0 for r in rs)
    ttft = {}
    for k in rs[0]["ttft"]:
        n = sum(r["ttft"][k][3] for r in rs)
        mean = sum((r["ttft"][k][0] or 0) * r["ttft"][k][3] for r in rs) / n if n else None
        ttft[k] = (mean, n)
    cnt = {k: sum(r["counters"][k] or 0 for r in rs) for k in COUNTERS}
    cnt["fallback_rate"] = cnt["fallback_whole_chunks"] / cnt["eligible_chunks"] if cnt["eligible_chunks"] else None
    return {"name": name, "per_client_mean": st.mean(r["per_client_mean"] for r in rs),
            "overlap": st.mean(r["overlap"] for r in rs), "aggregate": toks / wall if wall else None,
            "ttft": ttft, "counters": cnt}


def table(out: Path) -> str:
    lines = ["# interleave-revival session tables", "", "## Identity (step I)", "", identity(out), ""]
    lines += ["## T = 1 bracket (step P; both planning halves per arm, own seed base)", "",
              "| Arm | per-client tok/s | aggregate tok/s | others prefilling % | TTFT prefilling s (n) | "
              "TTFT user s | TTFT tool s | chunks / eligible | yields | fallback rate | early / cap / budget / path |"
              " delay s |", "|---|---:|---:|---:|---|---:|---:|---|---:|---:|---|---:|"]
    for arm in P_ARMS:
        m = merged(out, arm, (f"P-{arm}-h1", f"P-{arm}-h2"))
        if not m:
            continue
        c, t = m["counters"], m["ttft"]
        lines.append(
            f"| {arm} | {fmt(m['per_client_mean'], 1)} | {fmt(m['aggregate'], 1)} | {fmt(100 * m['overlap'], 1)} | "
            f"{fmt(t['prefilling'][0])} ({t['prefilling'][1]}) | {fmt(t['user'][0])} | {fmt(t['tool'][0])} | "
            f"{c['chunks']} / {c['eligible_chunks']} | {c['yielded_decode_steps']} | {fmt(c['fallback_rate'])} | "
            f"{c['fallback_finished_early']} / {c['fallback_delay_cap']} / {c['fallback_other_prompt']} / "
            f"{c['fallback_path']} | {fmt(c['delay_ms'] / 1000, 1)} |")
    lines += ["", "## Closed loop (step T; H1, user think time 2 s)", "",
              "| Arm | per-client tok/s | aggregate tok/s | TTFT user s | TTFT tool s | TTFT prefilling s | chunks | "
              "fallback rate |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in T_ARMS:
        m = merged(out, arm, (f"T-{arm}",))
        if not m:
            continue
        c, t = m["counters"], m["ttft"]
        lines.append(f"| {arm} | {fmt(m['per_client_mean'], 1)} | {fmt(m['aggregate'], 1)} | {fmt(t['user'][0])} | "
                     f"{fmt(t['tool'][0])} | {fmt(t['prefilling'][0])} | {c['chunks']} | {fmt(c['fallback_rate'])} |")
    lines += ["", "Guards (C1 / C6 phases plan1, app, c6 on C / X1024 / C): `W/report.md`.", ""]
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[0] == "--line":
        print(line(Path(argv[1]), argv[2]))
    elif len(argv) == 2 and argv[0] == "--identity":
        print(identity(Path(argv[1])))
    elif len(argv) == 2 and argv[0] == "--table":
        print(table(Path(argv[1])))
    else:
        print(__doc__, file=sys.stderr)
        return 64
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
