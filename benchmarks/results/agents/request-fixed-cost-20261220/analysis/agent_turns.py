"""Closed-loop agent turns per arm (plan §6 part B): median TTFT of tool and user turns, the first requests' TTFT,
every request's TTFT median, and the session wall (sum of the four tasks' wall_s). usage: agent_turns.py <dir> LABEL..."""
import json, os, statistics, sys
out, labels = sys.argv[1], sys.argv[2:]
print("| Arm | tool turns: n, median TTFT s | user turns: n, median TTFT s | first requests: TTFT s | all: median TTFT s | session wall s (ud1 + ud2) | output tokens | hashes |")
print("|---|---|---|---|---:|---:|---:|---|")
for l in labels:
    rows, wall, toks, hashes = [], 0.0, 0, []
    for h in ("ud1", "ud2"):
        p = os.path.join(out, f"{l}-{h}.jsonl")
        if not os.path.exists(p):
            p = os.path.join(out, f"{l}-app-{h}.jsonl")
        if not os.path.exists(p):
            continue
        for line in open(p):
            d = json.loads(line)
            if "rows" in d and "task" in d:
                rows += d["rows"]; wall += d["wall_s"]; toks += d["output_tokens"]; hashes.append(d["sha256"][:8])
    by = lambda c: [r["ttft_s"] for r in rows if r.get("class") == c]  # noqa: E731
    med = lambda v: f"{len(v)}, {statistics.median(v):.3f}" if v else "—"  # noqa: E731
    first = by("first")
    print(f"| {l} | {med(by('tool'))} | {med(by('user'))} | {' / '.join(f'{x:.2f}' for x in first)} | "
          f"{statistics.median([r['ttft_s'] for r in rows]):.3f} | {wall:.1f} | {toks} | {' '.join(hashes)} |")
    print(f"<!-- {l} classes: { {c: len(by(c)) for c in set(r.get('class') for r in rows)} } -->")
