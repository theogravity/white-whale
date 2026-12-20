"""Fixed per-request part vs per-token slope of cold TTFT (CPU only), from request_breakdown.py's parse.
usage: fixed_vs_slope.py <server.log> <client.jsonl>
Per request (ms): outside the engine, session start -> first chunk, the first step's extra over a full skip step,
the extra of the other full-chunk decoder steps, the extra of the last (partial) prompt step, the tail step, the host
gaps between steps; their sum = the fixed part; the slope = a full skip step per 1k tokens."""
import json, re, statistics, sys
sys.argv = sys.argv  # parse like request_breakdown
log, client = sys.argv[1], sys.argv[2]
reqs = [json.loads(l) for l in open(client) if l.startswith("{")]
cur, steps, seconds = {}, {}, {}
for line in open(log):
    m = re.search(r"prefill-timing pos=(\d+) rows=(\d+) skip_decoder=(\w+) prompt=(\d+) reused=(\d+) .*?total_ms=([\d.]+) gap_ms=([\d.]+)", line)
    if m:
        p = int(m.group(4))
        st = dict(pos=int(m.group(1)), rows=int(m.group(2)), dec=m.group(3) == "false", total=float(m.group(6)), gap=float(m.group(7)),
                  defer="defer_decoder=1" in line)
        if int(m.group(5)) == 0 and st["pos"] == 0:
            cur[p] = []
        cur.setdefault(p, []).append(st)
        continue
    m = re.search(r"prefill tokens=(\d+) reused=(\d+) seconds=([\d.]+)", line)
    if m and int(m.group(2)) == 0 and int(m.group(1)) in cur:
        p = int(m.group(1))
        steps.setdefault(p, []).append(cur.pop(p)); seconds.setdefault(p, []).append(float(m.group(3)))
C = 12288
print("| prompt | seed | TTFT | outside | start->chunk | first-step extra | other full decoder steps (n: extra) | last step extra (rows) | tail (rows) | gaps | fixed | fixed % | slope ms/1k | deferred steps |")
print("|---:|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|")
for r in reqs:
    p = r["prompt_tokens"]
    if not steps.get(p):
        continue
    st, sec = steps[p].pop(0), seconds[p].pop(0)
    ttft = r["ttft_s"] * 1000
    skip = statistics.mean(s["total"] for s in st[1:] if s["rows"] == C and not s["dec"])
    tail = st[-1] if st[-1]["rows"] <= 128 else None
    body = [s for s in st if s is not tail]
    last = body[-1] if body[-1]["rows"] < C else None
    first_x = st[0]["total"] - skip
    others = [s["total"] - skip for s in body[1:] if s["rows"] == C and s["dec"]]
    last_x = last["total"] - skip * last["rows"] / C if last else 0
    gaps = sum(s["gap"] for s in st[1:])
    outside = ttft - sec * 1000
    lead = sec * 1000 - sum(s["total"] for s in st) - gaps
    t = tail["total"] if tail else 0
    fixed = outside + lead + first_x + sum(others) + last_x + t + gaps
    print(f"| {p} | {r['seed']} | {ttft:.0f} | {outside:.0f} | {lead:.0f} | {first_x:.0f} | {len(others)}: {sum(others):.0f} | {last_x:.0f} ({last['rows'] if last else 0}) | {t:.0f} ({tail['rows'] if tail else 0}) | {gaps:.0f} | {fixed:.0f} | {100*fixed/ttft:.1f} | {skip/C*1000:.1f} | {sum(s['defer'] for s in st)} |")
