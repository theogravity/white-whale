#!/usr/bin/env python3
"""Host-wait attribution of an nsys capture (sqlite export, nsys-lanes.yml: CUDA API trace with backtraces of sync
calls over 500 us). Per host thread: total time in blocking CUDA calls (event / stream / device sync, synchronous
memcpy) and the engine call sites (first frames outside the CUDA libraries) that account for it.
usage: host_waits.py <capture.sqlite> [top]"""
import collections, sqlite3, sys

db = sqlite3.connect(sys.argv[1])
top = int(sys.argv[2]) if len(sys.argv) > 2 else 12
tables = {r[0] for r in db.execute("select name from sqlite_master where type='table'")}
names = dict(db.execute("select id, value from StringIds"))
blocking = ("cudaEventSynchronize", "cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaMemcpy_", "cudaMemcpy",
            "cudaStreamWaitEvent_noop")
rows = db.execute("select globalTid, nameId, start, end, callchainId from CUPTI_ACTIVITY_KIND_RUNTIME").fetchall()
t0 = min(r[2] for r in rows); t1 = max(r[3] for r in rows)
span = (t1 - t0) / 1e6
chains = collections.defaultdict(list)
if "CUDA_CALLCHAINS" in tables:
    cols = [c[1] for c in db.execute("pragma table_info(CUDA_CALLCHAINS)")]
    sym = "symbol" if "symbol" in cols else cols[2]
    for cid, depth, s in db.execute(f"select id, stackDepth, {sym} from CUDA_CALLCHAINS order by id, stackDepth"):
        chains[cid].append(names.get(s, str(s)))
per = collections.defaultdict(lambda: collections.Counter())
sites = collections.defaultdict(lambda: collections.Counter())
for tid, nid, a, b, cid in rows:
    n = names.get(nid, "?")
    # CUPTI lists each runtime call twice (the plain name and the versioned `_vNNNN` entry); keep the plain one.
    if "_v" in n:
        continue
    base = n
    if not any(base.startswith(x) for x in ("cudaEventSynchronize", "cudaStreamSynchronize", "cudaDeviceSynchronize")) \
            and base not in ("cudaMemcpy",):
        continue
    ms = (b - a) / 1e6
    per[tid][base] += ms
    if cid and cid in chains:
        frames = [f for f in chains[cid] if not f.startswith(("libcuda", "cuda", "__", "0x")) and "libcudart" not in f]
        key = " < ".join(frames[:3]) if frames else "?"
        sites[tid][key] += ms
print(f"capture span {span:.0f} ms")
for tid in sorted(per, key=lambda t: -sum(per[t].values())):
    tot = sum(per[tid].values())
    print(f"thread {tid & 0xffffff}: blocking {tot:.0f} ms ({100 * tot / span:.0f} % of the span): " +
          ", ".join(f"{k} {v:.0f}" for k, v in per[tid].most_common()))
    for k, v in sites[tid].most_common(top):
        print(f"    {v:8.1f} ms  {k}")
