"""Per-request TTFT breakdown of cold prompts (CPU only), from a server log with WW_PREFILL_TIMING=1 and the arm's
client rows (cold_prefill.py jsonl).

Per request: every prompt step (pos, rows, decoder layers run or skipped, total_ms, gap_ms before it, MoE ms, cold
experts read from host) and the request parts:
  outside  = client TTFT - the engine's `prefill tokens=N seconds=S` (HTTP, template, tokenizer, prefix lookup and
             session setup before `Session::started`, first-token emission and streaming)
  lead     = S - sum(step totals) - sum(gaps after the first step) (session start -> first chunk, the first
             token's sampling after the last step)
  decoder  = per decoder step (not the tail) its total minus the mean of the full skip steps of the same request
  tail     = the last step when it has fewer than 129 rows
  gaps     = the host time between steps (store issue at a checkpoint, scheduler)
usage: request_breakdown.py <server.log> <client.jsonl>
"""
import json, re, statistics, sys

log, client = sys.argv[1], sys.argv[2]
reqs = [json.loads(l) for l in open(client) if l.startswith("{")]
steps, seconds = {}, {}
cur = {}
for line in open(log):
    m = re.search(r"prefill-timing pos=(\d+) rows=(\d+) skip_decoder=(\w+) prompt=(\d+) reused=(\d+) .*?total_ms=([\d.]+) gap_ms=([\d.]+) attention_ms=([\d.]+) moe_ms=([\d.]+).*cold_from_host=(\d+)", line)
    if m:
        p = int(m.group(4))
        st = dict(pos=int(m.group(1)), rows=int(m.group(2)), dec=m.group(3) == "false", total=float(m.group(6)),
                  gap=float(m.group(7)), attn=float(m.group(8)), moe=float(m.group(9)), host=int(m.group(10)))
        if int(m.group(5)) == 0 and st["pos"] == 0:
            cur[p] = []
        cur.setdefault(p, []).append(st)
        continue
    m = re.search(r"prefill tokens=(\d+) reused=(\d+) seconds=([\d.]+)", line)
    if m and int(m.group(2)) == 0:
        p = int(m.group(1))
        if p in cur:
            steps.setdefault(p, []).append(cur.pop(p))
            seconds.setdefault(p, []).append(float(m.group(3)))
summary = []
for r in reqs:
    p = r["prompt_tokens"]
    if not steps.get(p):
        continue
    st, sec = steps[p].pop(0), seconds[p].pop(0)
    ttft = r["ttft_s"] * 1000
    print(f"\n## prompt {p} (seed {r['seed']}): client TTFT {ttft:.0f} ms, engine {sec*1000:.0f} ms, {len(st)} steps")
    print("| pos | rows | decoder | total ms | gap ms before | attention ms | moe ms | cold from host |")
    print("|---:|---:|---|---:|---:|---:|---:|---:|")
    for s in st:
        print(f"| {s['pos']} | {s['rows']} | {'yes' if s['dec'] else 'no'} | {s['total']:.1f} | {s['gap']:.1f} | {s['attn']:.1f} | {s['moe']:.1f} | {s['host']} |")
    full = [s for s in st if s["rows"] == max(x["rows"] for x in st)]
    skip = [s["total"] for s in st[1:] if not s["dec"] and s["rows"] >= 12288]
    base = statistics.mean(skip) if skip else None
    tail = st[-1] if st[-1]["rows"] <= 128 else None
    body = [s for s in st if s is not tail]
    dec_extra = [s["total"] - base * s["rows"] / 12288 for s in body[1:] if s["dec"]] if base else []
    gaps = sum(s["gap"] for s in st[1:])
    lead = sec * 1000 - sum(s["total"] for s in st) - gaps
    row = dict(prompt=p, seed=r["seed"], ttft=ttft, engine=sec * 1000, outside=ttft - sec * 1000, lead=lead,
               steps=len(st), skip_mean=base, first=st[0]["total"], dec_n=len(dec_extra), dec_extra=sum(dec_extra),
               tail=tail["total"] if tail else 0.0, tail_rows=tail["rows"] if tail else 0, gaps=gaps,
               tail_gap=tail["gap"] if tail else 0.0)
    summary.append(row)
    print(f"skip-step mean {base:.1f} ms; decoder extras (rows-scaled) {[round(x,1) for x in dec_extra]}; gaps {gaps:.1f} ms")
print("\n## Summary (ms)")
print("| prompt | seed | client TTFT | outside engine | lead | first step | full skip step | decoder steps | decoder extra | tail rows | tail step | gaps |")
print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for s in summary:
    print(f"| {s['prompt']} | {s['seed']} | {s['ttft']:.0f} | {s['outside']:.0f} | {s['lead']:.0f} | {s['first']:.0f} | {s['skip_mean']:.0f} | {s['dec_n']} | {s['dec_extra']:.0f} | {s['tail_rows']} | {s['tail']:.0f} | {s['gaps']:.0f} |")
