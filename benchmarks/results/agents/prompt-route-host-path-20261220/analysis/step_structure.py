"""Per-request step structure of a cold prompt (CPU only).

1. From a server log with WW_PREFILL_TIMING=1 lines: each step of one cold prompt (pos, rows, whether the decoder
   layers 21-39 ran, total_ms, gap_ms before it).
2. For prompt sizes: the steps cold prefill runs (src/model.rs checkpoints(), plan_step(), skip_replay_chunk() with
   WW_PREFILL_BOUNDED_REPLAY=1 and chunk 12288): how many run the decoder layers, and the tail step.
usage: step_structure.py <server.log> <prompt tokens> [size ...]
"""
import re, sys, statistics
log, prompt = sys.argv[1], int(sys.argv[2])
sizes = [int(x) for x in sys.argv[3:]] or [60050, 195738, 504976]
rows = []
for line in open(log):
    m = re.search(r"prefill-timing pos=(\d+) rows=(\d+) skip_decoder=(\w+) prompt=(\d+) .*?total_ms=([\d.]+) gap_ms=([\d.]+)", line)
    if m and int(m.group(4)) == prompt:
        rows.append((int(m.group(1)), int(m.group(2)), m.group(3) == "false", float(m.group(5)), float(m.group(6))))
print(f"prompt {prompt}: {len(rows)} steps (pos, rows, decoder, total_ms, gap_ms)")
for r in rows:
    print("  %7d %6d %-5s %7.1f %6.1f" % r)
full = [r for r in rows if r[1] == 12288 and r[0] > 0]
pairs = []
for i, r in enumerate(full):
    if r[2]:
        nb = [o for o in full if not o[2] and abs(o[0] - r[0]) == 12288]
        if nb:
            pairs.append(r[3] - statistics.mean(o[3] for o in nb))
if pairs:
    print(f"decoder step extra vs neighbouring skip steps (ms): {[round(p, 1) for p in pairs]} median {statistics.median(pairs):.1f}")

CHUNK, BLOCK = 12288, 64
def checkpoints(p):
    lc, lp = (p - 1) // CHUNK * CHUNK, (p - 1) // BLOCK * BLOCK
    last, pts, b = min(lc, lp), [], CHUNK
    while b < last:
        if b >= 256 and b % BLOCK == 0: pts.append(b)
        b *= 2
    if lc > 0 and lc % BLOCK == 0 and (not pts or pts[-1] != lc): pts.append(lc)
    if lp > 0 and (not pts or pts[-1] != lp): pts.append(lp)
    return sorted(set(pts))
def steps(p):
    pts, pos, out = checkpoints(p), 0, []
    while pos < p:
        stop = next((x for x in pts if x > pos), None)
        horizon = stop or p
        n = min(CHUNK, p - pos, (stop - pos) if stop else CHUNK)
        skip = n > 128 and pos + n + 128 < horizon
        out.append((pos, n, not skip)); pos += n
    return out
print("\nsteps per prompt size (chunk 12288, bounded replay)")
print("  tokens   steps  decoder-steps  tail rows")
for p in sizes:
    st = steps(p)
    print(f"  {p:7d} {len(st):6d} {sum(1 for s in st if s[2]):14d} {st[-1][1]:10d}")
