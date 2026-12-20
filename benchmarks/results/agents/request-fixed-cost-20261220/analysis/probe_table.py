"""probe.py rows as a table (s): TTFT, token 2, token 32, total; per size. usage: probe_table.py FILE..."""
import json, sys
rows = [json.loads(l) for f in sys.argv[1:] for l in open(f)]
print("| Arm | Size | TTFT | token 2 | token 32 | total | tokens | finish | deferred steps |")
print("|---|---|---:|---:|---:|---:|---:|---|---:|")
for r in rows:
    size = "60k" if r["max_tokens"] in (512, 64) else "196k"
    f = lambda k: f"{r[k]:.3f}" if r[k] is not None else "—"  # noqa: E731
    print(f"| {r['arm']} | {size} ({r['tag']}) | {f('ttft_s')} | {f('t2_s')} | {f('t32_s')} | {f('total_s')} | "
          f"{r['completion_tokens']} | {r['finish']} | {r['counters'].get('defer_decoder_steps', 0)} |")
