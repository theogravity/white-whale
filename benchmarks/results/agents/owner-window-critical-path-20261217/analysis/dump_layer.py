import sqlite3, sys, collections
db = sqlite3.connect(sys.argv[1]); idx = int(sys.argv[2]); before=float(sys.argv[3]); after=float(sys.argv[4])
names = dict(db.execute("select id,value from StringIds"))
topk = sorted(db.execute("select k.start,k.end from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName=s.id where s.value='route_topk_kernel' and k.deviceId=0"))
t0 = topk[idx][1]
lo, hi = t0 - before*1e6, t0 + after*1e6
ev = []
for s,e,d,st,n,c in db.execute("select start,end,deviceId,streamId,shortName,correlationId from CUPTI_ACTIVITY_KIND_KERNEL where end>? and start<?", (lo,hi)):
    ev.append((s,e,f"K d{d} s{st}", names[n], c))
for s,e,d,st,b,k,c in db.execute("select start,end,deviceId,streamId,bytes,copyKind,correlationId from CUPTI_ACTIVITY_KIND_MEMCPY where end>? and start<?", (lo,hi)):
    if b>100000: ev.append((s,e,f"C d{d} s{st}", f"copy kind{k} {b/1e6:.1f}MB", c))
rt = db.execute("select start,end,nameId,globalTid,correlationId from CUPTI_ACTIVITY_KIND_RUNTIME where end>? and start<?", (lo,hi)).fetchall()
main = collections.Counter(r[0] for r in db.execute("select globalTid from CUPTI_ACTIVITY_KIND_RUNTIME")).most_common(1)[0][0]
for s,e,n,g,c in rt:
    if g==main and e-s>40000: ev.append((s,e,"API main", names[n], c))
for s,e,t,g in db.execute("select start,end,coalesce(text,(select value from StringIds where id=textId)),globalTid from NVTX_EVENTS where end>? and start<? and eventType=59",(lo,hi)):
    if g==main: ev.append((s,e,"NVTX", t, 0))
for s,e,w,n,c in sorted(ev):
    print(f"{(s-t0)/1e6:8.3f} {(e-t0)/1e6:8.3f} {(e-s)/1e6:7.3f} {w:12s} {n[:50]} c{c}")
