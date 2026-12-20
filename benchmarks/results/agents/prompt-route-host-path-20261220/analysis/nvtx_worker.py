"""Per layer (t = 0 at route_topk end on GPU 0): engine ep_groups start (just before the worker spawn), the worker's
first CUDA call, the worker's and the engine's ep_hot range start (after their group_lists)."""
import sqlite3, sys, bisect, statistics, collections
db = sqlite3.connect(sys.argv[1])
names = dict(db.execute("select id,value from StringIds"))
rt = sorted((s, g) for s, g in db.execute("select start,globalTid from CUPTI_ACTIVITY_KIND_RUNTIME"))
engine = collections.Counter(g for _, g in rt).most_common(1)[0][0]
first = {}
for s, g in rt:
    if g != engine and g not in first: first[g] = s
nv = collections.defaultdict(list)
for s, e, g, t, tid in db.execute("select start,end,globalTid,text,textId from NVTX_EVENTS where end is not null"):
    nv[(t if t is not None else names.get(tid), g == engine)].append((s, g))
for k in nv: nv[k].sort()
topk = sorted(e for e, n, d in db.execute("select k.end, s.value, k.deviceId from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName=s.id") if n == 'route_topk_kernel' and d == 0)
print("ranges:", sorted({k[0] for k in nv})[:20])
R = collections.defaultdict(list)
for t0 in topk:
    def nxt(key):
        v = nv.get(key, []); i = bisect.bisect_left(v, (t0,)); return v[i] if i < len(v) and v[i][0] < t0 + 10e6 else None
    eg = nxt(("ep_groups", True)); wh = nxt(("ep_hot", False)); eh = nxt(("ep_hot", True))
    if not (eg and wh and eh): continue
    fc = first.get(wh[1])
    R["engine ep_groups start (spawn)"].append((eg[0] - t0) / 1e6)
    if fc: R["worker first CUDA call"].append((fc - t0) / 1e6)
    R["worker ep_hot start"].append((wh[0] - t0) / 1e6)
    R["engine ep_hot start"].append((eh[0] - t0) / 1e6)
    R["worker: spawn -> ep_hot"].append((wh[0] - eg[0]) / 1e6)
    R["engine: spawn -> ep_hot"].append((eh[0] - eg[0]) / 1e6)
print(sys.argv[1].split('/')[-1], len(R["worker ep_hot start"]), "layers; ms")
for k, v in R.items():
    v = sorted(v); print(f"  {k:34s} median {statistics.median(v):6.3f} p10 {v[len(v)//10]:6.3f} p90 {v[9*len(v)//10]:6.3f}")
