#!/usr/bin/env python3
"""Per-layer owner-window critical path of prompt chunks (docs/notes/owner-window-critical-path-2026-12-17.md).

Usage: python3 -I nsys_owner_window.py CAPTURE.sqlite [--layers]

Anchors every full prompt layer at the end of its `route_topk_kernel` on GPU 0 (t = 0) and reports, per layer, in ms:
  owner_start  end of the last 15.7 MB attention-output half copy (1 -> 0) before the router (owner-only window start)
  push         the 125.8 MB x push (0 -> 1): start / end
  d2h          the 0.59 MB route read-back: start / end
  host_routes  end of the engine thread's blocking call that returns right after the read-back (the router wait)
  host_desc    start of the first `ep_cold` / `ep_hot` NVTX range (host routes + descriptors done, first group issued)
  shared       the shared expert on GPU 0's legacy stream: first kernel after the read-back to the last kernel before
               the first expert-group kernel on that stream
  exp0 / exp1  first expert-group kernel (`recipe_rows`) on GPU 0 / GPU 1 (any stream)
  hot0 / hot1  first hot-group `recipe_rows` on each GPU's main stream (the stream of the shared expert / attention)
  idle0        GPU 0 idle time (no kernel on any stream) between the top-k end and hot0
  idle1        GPU 1 idle time between owner_start and exp1
  desc_wait0   the hot group's descriptor H2D on GPU 0: start - its API call (head-of-line wait of the copy)
Needs CUDA API + kernels + copies + NVTX (WW_NVTX=1). Medians over layers, then per chunk (x 20 layers).
"""
import bisect
import collections
import sqlite3
import statistics
import sys

PUSH = 125829120
D2H = 589824
HALF = 15728640


def union(iv, lo, hi):
    """Busy time of intervals `iv` (sorted by start) clipped to [lo, hi]."""
    busy, cur_s, cur_e = 0, None, None
    for s, e in iv:
        s, e = max(s, lo), min(e, hi)
        if e <= s:
            continue
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                busy += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        busy += cur_e - cur_s
    return busy


def main(path, per_layer=False):
    db = sqlite3.connect(path)
    names = dict(db.execute("select id, value from StringIds"))
    kern = collections.defaultdict(list)   # device -> [(start, end, stream, name, corr)]
    for s, e, d, st, n, c in db.execute(
            "select start, end, deviceId, streamId, shortName, correlationId from CUPTI_ACTIVITY_KIND_KERNEL"):
        kern[d].append((s, e, st, names[n], c))
    for d in kern:
        kern[d].sort()
    kstart = {d: [k[0] for k in v] for d, v in kern.items()}
    busy_iv = {d: sorted((k[0], k[1]) for k in v) for d, v in kern.items()}
    copies = sorted(db.execute(
        "select start, end, bytes, copyKind, deviceId, streamId, correlationId from CUPTI_ACTIVITY_KIND_MEMCPY"))
    api = {}
    rt = db.execute("select start, end, nameId, globalTid, correlationId from CUPTI_ACTIVITY_KIND_RUNTIME").fetchall()
    main_tid = collections.Counter(r[3] for r in rt).most_common(1)[0][0]
    for s, e, n, g, c in rt:
        api[c] = (s, e, names[n], g)
    blocking = sorted((s, e) for s, e, n, g, c in rt if g == main_tid and (
        'Synchronize' in names[n] or names[n].startswith('cudaMemcpy_')))
    blocking_end = [b[1] for b in blocking]
    nvtx = sorted((s, e, t) for s, e, t, g in db.execute(
        "select start, end, coalesce(text, (select value from StringIds where id = textId)), globalTid "
        "from NVTX_EVENTS where eventType = 59 and end is not null") if g == main_tid and t in ('ep_cold', 'ep_hot'))
    nvtx_start = [n[0] for n in nvtx]
    topk = [k for k in kern[0] if k[3] == 'route_topk_kernel']
    pushes = [c for c in copies if c[2] == PUSH and c[4] == 0]
    reads = [c for c in copies if c[2] == D2H and c[3] == 2 and c[4] == 0]
    halves = [c for c in copies if c[2] == HALF and c[4] == 1]
    rows = []
    for k in topk:
        t0 = k[1]
        ms = lambda t: (t - t0) / 1e6 if t is not None else float('nan')
        # read-back: first 0.59 MB D2H after the top-k
        i = bisect.bisect_left(reads, (t0,))
        if i >= len(reads) or reads[i][0] > t0 + 20e6:
            continue
        rd = reads[i]
        # push: the 125.8 MB copy that overlaps [t0 - 5 ms, read start]
        push = next((p for p in pushes if p[0] < rd[0] and p[1] > t0 - 5e6), None)
        # owner-only window start: last attention-output half before the top-k
        hs = [h for h in halves if h[1] < t0 and h[1] > t0 - 15e6]
        owner_start = hs[-1][1] if hs else None
        # host route wait: first blocking call on the engine thread ending at/after the read-back end
        j = bisect.bisect_left(blocking_end, rd[1])
        host_routes = blocking[j][1] if j < len(blocking) and blocking[j][1] < rd[1] + 5e6 else None
        # first group range after the routes
        n = bisect.bisect_left(nvtx_start, host_routes or rd[1])
        host_desc = nvtx[n][0] if n < len(nvtx) and nvtx[n][0] < rd[1] + 20e6 else None
        # expert kernels
        def first(dev, pred, lo):
            a = bisect.bisect_left(kstart[dev], lo)
            for kk in kern[dev][a:a + 4000]:
                if kk[0] > lo + 40e6:
                    break
                if pred(kk):
                    return kk
            return None
        main0 = k[2]
        e0 = first(0, lambda kk: kk[3] == 'recipe_rows', rd[1])
        e1 = first(1, lambda kk: kk[3] == 'recipe_rows', t0 - 2e6)
        h0 = first(0, lambda kk: kk[3] == 'recipe_rows' and kk[2] == main0, rd[1])
        if e0 is None or e1 is None or h0 is None:
            continue
        # GPU 1 main stream = the stream of the attention kernels there
        att1 = first(1, lambda kk: kk[3] == 'sparse_mla_prefill_mg_dual_kernel', t0 - 30e6)
        main1 = att1[2] if att1 else None
        h1 = first(1, lambda kk: kk[3] == 'recipe_rows' and kk[2] == main1, t0 - 2e6)
        # shared expert: kernels on GPU 0's main stream between the read-back end and hot0
        a = bisect.bisect_left(kstart[0], rd[1])
        sh = [kk for kk in kern[0][a:a + 200] if kk[2] == main0 and kk[0] < h0[0]]
        sh_s = sh[0][0] if sh else None
        # the shared expert ends at its last scatter before any expert descriptor copy; take the last kernel
        # that starts before e0 or before the first gap > 0.5 ms
        sh_e = None
        for x in sh:
            if sh_e is not None and x[0] - sh_e > 0.5e6:
                break
            sh_e = x[1]
        idle0 = (h0[0] - t0 - union(busy_iv[0][bisect.bisect_left(busy_iv[0], (t0 - 30e6,)):
                                                bisect.bisect_left(busy_iv[0], (h0[0],))], t0, h0[0])) / 1e6
        lo1 = owner_start or t0
        idle1 = (e1[0] - lo1 - union(busy_iv[1][bisect.bisect_left(busy_iv[1], (lo1 - 30e6,)):
                                               bisect.bisect_left(busy_iv[1], (e1[0],))], lo1, e1[0])) / 1e6
        # descriptor H2D right before hot0 on GPU 0's main stream
        dc = [c for c in copies if c[4] == 0 and c[5] == main0 and c[3] == 1 and c[1] <= h0[0] and c[1] > h0[0] - 1e6]
        desc_wait0 = (dc[-1][0] - api[dc[-1][6]][1]) / 1e6 if dc and dc[-1][6] in api else float('nan')
        rows.append(dict(
            owner_start=ms(owner_start), push_s=ms(push[0] if push else None), push_e=ms(push[1] if push else None),
            d2h_s=ms(rd[0]), d2h_e=ms(rd[1]), host_routes=ms(host_routes), host_desc=ms(host_desc),
            shared_s=ms(sh_s), shared_e=ms(sh_e), exp0=ms(e0[0]), hot0=ms(h0[0]), exp1=ms(e1[0]),
            hot1=ms(h1[0]) if h1 else float('nan'), idle0=idle0, idle1=idle1, desc_wait0=desc_wait0))
    if not rows:
        print(f"{path}: no layers matched")
        return
    keys = list(rows[0])
    print(f"{path}: {len(rows)} layers (t = 0 at route_topk end on GPU 0; ms)")
    print(f"{'event':12s} {'median':>8s} {'p10':>8s} {'p90':>8s}")
    for key in keys:
        v = sorted(r[key] for r in rows if r[key] == r[key])
        if not v:
            continue
        p = lambda q: v[min(len(v) - 1, int(q * len(v)))]
        print(f"{key:12s} {statistics.median(v):8.3f} {p(0.1):8.3f} {p(0.9):8.3f}")
    if per_layer:
        print(" ".join(f"{k:>9s}" for k in keys))
        for r in rows:
            print(" ".join(f"{r[k]:9.3f}" for k in keys))


if __name__ == "__main__":
    main(sys.argv[1], '--layers' in sys.argv[2:])
