import sqlite3, sys, collections
db = sqlite3.connect(sys.argv[1]); idx=int(sys.argv[2]); lo_ms=float(sys.argv[3]); hi_ms=float(sys.argv[4]); minus=float(sys.argv[5]) if len(sys.argv)>5 else 0.005
names = dict(db.execute("select id,value from StringIds"))
topk = sorted(db.execute("select k.start,k.end from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName=s.id where s.value='route_topk_kernel' and k.deviceId=0"))
t0 = topk[idx][1]
for s,e,n,g,c in db.execute("select start,end,nameId,globalTid,correlationId from CUPTI_ACTIVITY_KIND_RUNTIME where end>? and start<? order by start",(t0+lo_ms*1e6,t0+hi_ms*1e6)):
    if (e-s)/1e6>=minus: print(f"{(s-t0)/1e6:8.3f} {(e-t0)/1e6:8.3f} {(e-s)/1e6:7.3f} tid{g%100000:6d} {names[n][:40]} c{c}")
