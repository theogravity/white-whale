#!/usr/bin/env python3
"""Pair / serial ratio from a held boot's server log (pairs.sh): per arm (delimited by the logline-<arm>-<seed>
markers), the prefill-timing lines of its prompt steps. A same-session pair step (rows = 2 x chunk, same=1) is
compared with the two single chunks at the same positions in the S arms of the same boot (mean over S arms).
usage: pair_ratio.py <out dir> [chunk]"""
import collections, glob, gzip, os, re, statistics, sys

out = sys.argv[1]
chunk = int(sys.argv[2]) if len(sys.argv) > 2 else 12288
logs = glob.glob(os.path.join(out, "*.server.log.gz")) + glob.glob(os.path.join(out, "*.server.log"))
lines = (gzip.open(logs[0], "rt", errors="replace") if logs[0].endswith(".gz") else open(logs[0], errors="replace")).read().splitlines()
marks = []
for f in glob.glob(os.path.join(out, "logline-*")):
    arm_seed = os.path.basename(f)[len("logline-"):]
    marks.append((int(open(f).read().split()[0]), arm_seed))
marks.sort()
arms = []
for i, (start, name) in enumerate(marks):
    end = marks[i + 1][0] if i + 1 < len(marks) else len(lines)
    arms.append((name, lines[start:end]))
kv = re.compile(r"(\w+)=([^\s]+)")
def steps(block):
    for l in block:
        if "prefill-timing" not in l or "lanes=2 a:" in l:
            continue
        d = dict(kv.findall(l.split("prefill-timing", 1)[1]))
        yield d
single = collections.defaultdict(list)
pairs = collections.defaultdict(lambda: collections.defaultdict(list))
for name, block in arms:
    arm = name.split("-")[0]
    for d in steps(block):
        pos, rows, ms = int(d["pos"]), int(d["rows"]), float(d["total_ms"])
        prompt = int(d.get("prompt", 0))
        if arm == "S" and rows == chunk:
            single[(prompt // 1000, pos)].append(ms)
        if d.get("same") == "1":
            pairs[arm][(prompt // 1000, pos)].append((ms, d.get("threaded")))
print(f"{'arm':4} {'prompt':>7} {'pos':>7} {'pair ms':>8} {'2 singles ms':>12} {'ratio':>6}")
summary = collections.defaultdict(list)
for arm, by in sorted(pairs.items()):
    for (pk, pos), vals in sorted(by.items()):
        for ms, thr in vals:
            a = single.get((pk, pos)); b = single.get((pk, pos + chunk))
            if not a or not b:
                # S arms ran other seeds: match the prompt size class by the nearest prompt length
                cands = [k for k in single if k[1] == pos and abs(k[0] - pk) <= 1]
                candb = [k for k in single if k[1] == pos + chunk and abs(k[0] - pk) <= 1]
                a = [v for k in cands for v in single[k]]; b = [v for k in candb for v in single[k]]
            if not a or not b:
                print(f"{arm:4} {pk:>6}k {pos:>7} {ms:8.1f} {'-':>12}")
                continue
            ref = statistics.mean(a) + statistics.mean(b)
            summary[arm].append(ms / ref)
            print(f"{arm:4} {pk:>6}k {pos:>7} {ms:8.1f} {ref:12.1f} {ms / ref:6.3f}")
for arm, r in summary.items():
    print(f"{arm}: pair / two singles mean {statistics.mean(r):.3f} (min {min(r):.3f}, max {max(r):.3f}, n {len(r)})")
# Single-chunk arms other than S (e.g. L = WW_ROUTER_DRAIN_LAZY): chunk time relative to S at the same positions.
other = collections.defaultdict(list)
for name, block in arms:
    arm = name.split("-")[0]
    if arm == "S":
        continue
    for d in steps(block):
        pos, rows, ms = int(d["pos"]), int(d["rows"]), float(d["total_ms"])
        if d.get("same") == "1" or rows != chunk:
            continue
        ref = single.get((int(d.get("prompt", 0)) // 1000, pos))
        if ref:
            other[arm].append(ms / statistics.mean(ref))
for arm, r in sorted(other.items()):
    print(f"{arm}: single chunk / S chunk at the same position, mean {statistics.mean(r):.3f} (n {len(r)})")
