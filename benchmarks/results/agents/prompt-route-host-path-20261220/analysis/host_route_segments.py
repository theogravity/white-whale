"""Per-layer host segments of the prompt route path (nsys sqlite).
t = 0 at route_topk end on GPU 0. Segments: routes on host (engine wait returns)
-> first cudaMemGetInfo (CPU: decode, order, partition) -> end of the last
cudaMemGetInfo before GPU 0's hot launch (capacity queries) -> GPU 0 hot
recipe_rows API; peer worker first API -> worker hot recipe_rows API."""
import sqlite3, sys, bisect, statistics, collections
db = sqlite3.connect(sys.argv[1])
names = dict(db.execute("select id,value from StringIds"))
rt = sorted((s, e, g, names[n], c) for s, e, g, n, c in db.execute(
    "select start,end,globalTid,nameId,correlationId from CUPTI_ACTIVITY_KIND_RUNTIME"))
engine = collections.Counter(r[2] for r in rt).most_common(1)[0][0]
kn = {c: (names[n], d, s, e) for s, e, n, d, c in db.execute("select start,end,shortName,deviceId,correlationId from CUPTI_ACTIVITY_KIND_KERNEL")}
topk = sorted(v[3] for v in kn.values() if v[0] == 'route_topk_kernel' and v[1] == 0)
eng = [r for r in rt if r[2] == engine]; es = [r[0] for r in eng]
first = {}
for r in rt:
    if r[2] != engine and r[2] not in first: first[r[2]] = r
wk = sorted((r[0], g) for g, r in first.items())
byt = collections.defaultdict(list)
for r in rt:
    if r[2] != engine: byt[r[2]].append(r)
S = collections.defaultdict(list)
for t0 in topk:
    i = bisect.bisect_left(es, t0 - 3e6)
    seq = [r for r in eng[i:i + 3000] if r[0] < t0 + 15e6]
    w = next((r for r in seq if r[3].startswith('cudaEventSynchronize') and r[1] >= t0), None)
    if not w: continue
    R = w[1]
    after = [r for r in seq if r[0] >= R]
    hot = next((r for r in after if r[4] in kn and kn[r[4]][0] == 'recipe_rows'), None)
    if not hot: continue
    caps = [r for r in after if r[3].startswith('cudaMemGetInfo') and r[0] < hot[0]]
    j = bisect.bisect_left(wk, (R,))
    if j >= len(wk) or wk[j][0] > hot[0] + 5e6: continue
    wt = wk[j][1]
    whot = next((r for r in byt[wt] if r[4] in kn and kn[r[4]][0] == 'recipe_rows'), None)
    if not whot: continue
    ms = lambda t: (t - t0) / 1e6
    S['routes on host'].append(ms(R))
    if caps:
        S['CPU routes->first MemGetInfo'].append((caps[0][0] - R) / 1e6)
        S['capacity calls (first..last MemGetInfo)'].append((caps[-1][1] - caps[0][0]) / 1e6)
        S['last MemGetInfo -> gpu0 hot API'].append((hot[0] - caps[-1][1]) / 1e6)
    S['gpu0 hot API'].append(ms(hot[0]))
    S['peer worker first API'].append(ms(wk[j][0]))
    S['peer hot API'].append(ms(whot[0]))
    S['peer hot API - routes on host'].append((whot[0] - R) / 1e6)
    S['gpu0 hot API - routes on host'].append((hot[0] - R) / 1e6)
    S['peer hot kernel start'].append(ms(kn[whot[4]][2]))
print(sys.argv[1], len(S['routes on host']), "layers; ms")
for k, v in S.items():
    v = sorted(v); print(f"  {k:42s} median {statistics.median(v):6.3f} p10 {v[len(v)//10]:6.3f} p90 {v[9*len(v)//10]:6.3f}")
