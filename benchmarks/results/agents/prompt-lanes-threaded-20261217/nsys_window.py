#!/usr/bin/env python3
"""Per-window GPU accounting of an nsys capture (sqlite): per device kernel-busy time, both-GPUs-busy, one alone,
neither; copy link time by kind (P2P, H2D, D2H, D2D) and the part during which neither GPU ran a kernel
("exposed"). Rates are per second of the window; `--per N` divides by N chunks (count from a once-per-chunk kernel,
`--chunk-kernel NAME`, when given). usage: nsys_window.py <capture.sqlite> [--chunk-kernel NAME]"""
import argparse, collections, sqlite3
ap = argparse.ArgumentParser(); ap.add_argument("db"); ap.add_argument("--chunk-kernel", default=None)
a = ap.parse_args()
db = sqlite3.connect(a.db)
names = dict(db.execute("select id, value from StringIds"))
k = [(d, s, b, e, names.get(n, "?")) for d, s, b, e, n in db.execute("select deviceId, streamId, start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL")]
m = db.execute("select deviceId, srcDeviceId, dstDeviceId, copyKind, start, end, bytes from CUPTI_ACTIVITY_KIND_MEMCPY").fetchall() \
    if any(r[0] == "CUPTI_ACTIVITY_KIND_MEMCPY" for r in db.execute("select name from sqlite_master")) else []
t0 = min(x[2] for x in k); t1 = max(x[3] for x in k); span = (t1 - t0) / 1e6
def merge(iv):
    out = []
    for b, e in sorted(iv):
        if out and b <= out[-1][1]: out[-1][1] = max(out[-1][1], e)
        else: out.append([b, e])
    return out
def total(iv): return sum(e - b for b, e in iv) / 1e6
def inter(x, y):
    i = j = 0; out = []
    while i < len(x) and j < len(y):
        b = max(x[i][0], y[j][0]); e = min(x[i][1], y[j][1])
        if e > b: out.append([b, e])
        if x[i][1] < y[j][1]: i += 1
        else: j += 1
    return out
def minus(x, y):  # x \ y
    out = []; j = 0
    for b, e in x:
        cur = b
        while j < len(y) and y[j][1] <= cur: j += 1
        jj = j
        while jj < len(y) and y[jj][0] < e:
            if y[jj][0] > cur: out.append([cur, y[jj][0]])
            cur = max(cur, y[jj][1]); jj += 1
        if cur < e: out.append([cur, e])
    return out
devs = sorted({x[0] for x in k})
busy = {d: merge([(b, e) for dd, s, b, e, n in k if dd == d]) for d in devs}
anyk = merge([iv for d in devs for iv in busy[d]])
both = inter(busy[devs[0]], busy[devs[1]]) if len(devs) > 1 else []
chunks = None
if a.chunk_kernel:
    chunks = sum(1 for d, s, b, e, n in k if d == devs[0] and n == a.chunk_kernel)
per = (lambda v: v / chunks) if chunks else (lambda v: v / span * 1000)
unit = f"ms per chunk ({chunks} chunks)" if chunks else "ms per second"
print(f"window {span:.0f} ms; {unit}")
for d in devs: print(f"  GPU {d} busy {per(total(busy[d])):.1f}")
print(f"  both {per(total(both)):.1f}; GPU {devs[0]} alone {per(total(minus(busy[devs[0]], busy[devs[1]]))):.1f}; GPU {devs[1]} alone {per(total(minus(busy[devs[1]], busy[devs[0]]))):.1f}; neither {per(span - total(anyk)):.1f}")
kinds = {1: "H2D", 2: "D2H", 8: "D2D", 10: "P2P"}
by = collections.defaultdict(list)
for dev, src, dst, kind, b, e, n in m:
    label = kinds.get(kind, str(kind))
    if label == "P2P": label = f"P2P {src}->{dst}"
    elif label in ("H2D", "D2H", "D2D"): label = f"{label} dev {dev}"
    by[label].append((b, e))
for label, iv in sorted(by.items()):
    mm = merge(iv)
    print(f"  copy {label:14s} link {per(total(mm)):7.1f}  exposed {per(total(minus(mm, anyk))):7.1f}")
