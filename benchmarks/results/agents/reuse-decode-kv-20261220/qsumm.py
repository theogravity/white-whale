#!/usr/bin/env python3
"""qsumm.py: quality tables of session reuse-decode-kv (benchmarks/harness/plans/reuse-decode-kv.md; CPU only).

  qsumm.py OUT [REF_DIR]   tables for the Q boot's probes, flag ON against OFF (REF_DIR: a directory with the
                           comparison session's N2-quality-probe.jsonl / N2-qneedles-*.jsonl, item-for-item reference)

Tables: the sandboxed GSM8K-200 + HumanEval-164 probe per item (ok, answer, output tokens: ON = OFF item for item is the
non-extending identity check at scale), chained GSM8K (quality_multiturn.py --compare), own_recall (own_recall.py
--compare), needles --own-turn, the harness needles (ON) against the reference, the app default set's transcripts
(task_check: tool-call arguments that parse, files written, Python files that parse, length stops), and the own-output
counters of each half.
"""
from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]


def jl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in open(path) if ln.strip().startswith("{")]


def probe_table(out: Path) -> list[str]:
    on, off = jl(out / "probe-ON.jsonl"), jl(out / "probe-OFF.jsonl")
    L = ["## GSM8K-200 + HumanEval-164 (greedy, thinking off, sandboxed probe)", "",
         "| Task | ON correct | OFF correct | Items | Same ok / answer / output tokens (ON vs OFF) |", "|---|---:|---:|---:|---|"]
    for task in ("gsm8k", "humaneval"):
        a = [r for r in on if r.get("task") == task]
        b = [r for r in off if r.get("task") == task]
        n = min(len(a), len(b))
        same = sum(a[i].get("ok") == b[i].get("ok") and a[i].get("pred") == b[i].get("pred")
                   and a[i].get("out_tokens") == b[i].get("out_tokens") for i in range(n))
        L.append(f"| {task} | {sum(bool(r.get('ok')) for r in a)} | {sum(bool(r.get('ok')) for r in b)} | {n} | "
                 f"{same} / {n} |")
    return L


def compare(tool: list[str], a: Path, b: Path) -> dict | None:
    if not (a.exists() and b.exists()):
        return None
    r = subprocess.run(["python3", "-I", *tool, "--compare", str(a), str(b)], capture_output=True, text=True)
    try:
        return json.loads(r.stdout)
    except json.JSONDecodeError:
        return {"error": (r.stdout + r.stderr)[-400:]}


def restored_share(path: Path) -> str:
    rows = [r for r in jl(path) if r.get("prompt_tokens") and not r.get("summary")]
    later = [r for r in rows if (r.get("step") or r.get("turn") or 0) > 0]
    p = sum(r["prompt_tokens"] for r in later)
    return f"{sum(r.get('restored') or 0 for r in later) / p:.3f}" if p else "–"


def task_check(tr: Path) -> dict:
    """The app transcripts: per conversation, tool calls whose arguments parse as JSON, write_file calls, Python files
    that parse (ast.parse only: nothing runs), and assistant turns."""
    c = dict(tasks=0, calls=0, bad_args=0, writes=0, py=0, py_ok=0, assistant=0, empty=0)
    for f in sorted(tr.glob("*.json")) if tr.exists() else []:
        c["tasks"] += 1
        for m in json.load(open(f))["messages"]:
            if m.get("role") != "assistant":
                continue
            c["assistant"] += 1
            c["empty"] += not (m.get("content") or m.get("tool_calls"))
            for call in m.get("tool_calls") or []:
                c["calls"] += 1
                try:
                    args = json.loads(call["function"]["arguments"])
                except (json.JSONDecodeError, TypeError):
                    c["bad_args"] += 1
                    continue
                if call["function"]["name"] == "write_file" and isinstance(args, dict):
                    c["writes"] += 1
                    if str(args.get("path", "")).endswith(".py"):
                        c["py"] += 1
                        try:
                            ast.parse(args.get("content") or "")
                            c["py_ok"] += 1
                        except SyntaxError:
                            pass
    return c


def app_lengths(out: Path, label: str) -> tuple[int, int, str]:
    recs = [r for r in jl(out / f"{label}.jsonl") if r.get("task") and "rows" in r]
    rows = [x for r in recs for x in r["rows"]]
    summ = ([r for r in jl(out / f"{label}.jsonl") if r.get("summary")] or [{}])[-1]
    return sum(x.get("finish") == "length" for x in rows), len(rows), (summ.get("sha256") or "")[:12]


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__, file=sys.stderr)
        return 64
    out = Path(argv[0])
    ref = Path(argv[1]) if len(argv) > 1 else None
    L = ["# reuse-decode-kv quality tables", ""] + probe_table(out)
    ch = compare([str(REPO / "benchmarks/harness/quality_multiturn.py")], out / "chain-OFF.jsonl", out / "chain-ON.jsonl")
    L += ["", "## Chained GSM8K (--chain 4 --n 200 --exemplars 8; A = OFF, B = ON)", "", "```", json.dumps(ch, indent=1), "```",
          f"Restored share of later prompts: OFF {restored_share(out / 'chain-OFF.jsonl')}, ON "
          f"{restored_share(out / 'chain-ON.jsonl')}"]
    rc = compare([str(REPO / "tools/own_recall.py")], out / "recall-OFF.jsonl", out / "recall-ON.jsonl")
    L += ["", "## own_recall, 8 conversations x 20 turns, 20k-token document (A = OFF, B = ON)", "", "```",
          json.dumps(rc, indent=1), "```"]
    L += ["", "## Needles --own-turn (seed 4102, ~100k)", "", "| Flag | Both right | Needle | Own fact |", "|---|---:|---:|---:|"]
    for s in ("ON", "OFF"):
        rows = [r for r in jl(out / f"ownturn-{s}.out") if "depth" in r]
        L.append(f"| {s} | {sum(r['ok'] for r in rows)} / {len(rows)} | {sum(r['needle'] for r in rows)} | "
                 f"{sum(r['own_fact'] for r in rows)} |")
    L += ["", "## Harness needles, flag ON (single-turn: answers must equal the reference)", "",
          "| Set | Found | Same answers as reference |", "|---|---:|---|"]
    for lab, refname in (("qn400-ON", "N2-qneedles-400k.jsonl"), ("qn100-ON", "N2-qneedles-100k.jsonl")):
        rows = [r for r in jl(out / f"{lab}.out") if "depth" in r]
        refrows = [r for r in jl(ref / refname)] if ref else []
        same = "–" if not refrows else str([r["answer"] for r in rows] == [r["answer"] for r in refrows if "depth" in r])
        L.append(f"| {lab} | {sum(r['ok'] for r in rows)} / {len(rows)} | {same} |")
    L += ["", "## App default set, greedy C1 (transcripts)", "",
          "| Flag | Tasks | Tool calls | Bad arguments | write_file | .py files parse | Empty turns | Length stops / requests | sha |",
          "|---|---:|---:|---:|---:|---|---:|---|---|"]
    for s in ("ON", "OFF"):
        c = task_check(out / f"app-{s}-tr")
        n_len, n_req, sha = app_lengths(out, f"app-{s}")
        L.append(f"| {s} | {c['tasks']} | {c['calls']} | {c['bad_args']} | {c['writes']} | {c['py_ok']} / {c['py']} | "
                 f"{c['empty']} | {n_len} / {n_req} | {sha} |")
    L += ["", "## Own-output counters (/metrics own_output, after each half)", ""]
    for s in ("ON", "OFF"):
        for when in ("before", "after"):
            p = out / f"q{s}-{when}.metrics.json"
            if p.exists():
                o = json.load(open(p)).get("own_output") or {}
                L.append(f"- {s} {when}: " + ", ".join(f"{k} {o.get(k)}" for k in (
                    "kv", "kv_stores", "kv_restores", "kv_restore_rows_saved", "kv_reused_decode_rows", "kv_prefer_exact",
                    "kv_parent_missing", "kv_derived_restores")))
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
