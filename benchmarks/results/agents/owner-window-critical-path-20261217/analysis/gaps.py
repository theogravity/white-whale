import sqlite3, sys, collections
db = sqlite3.connect(sys.argv[1]); dev=int(sys.argv[2])
names = dict(db.execute("select id,value from StringIds"))
ev = sorted((s,e,names[n]) for s,e,n in db.execute("select start,end,shortName from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=?",(dev,)))
# merged busy with last kernel name
gaps = collections.defaultdict(lambda:[0,0.0])
cur_e=None; cur_n=None; tot=0
t_lo, t_hi = ev[0][0], ev[-1][1]
for s,e,n in ev:
    if cur_e is not None and s>cur_e:
        g=(s-cur_e)/1e6
        if g>0.02:
            key=(cur_n,n); gaps[key][0]+=1; gaps[key][1]+=g; tot+=g
    if cur_e is None or e>cur_e: cur_e=e; cur_n=n
chunks = len([1 for s,e,n in ev if n=='route_topk_kernel'])/20 if dev==0 else None
span=(t_hi-t_lo)/1e6
print(f"device {dev}: span {span:.0f} ms, idle gaps >20us total {tot:.0f} ms")
for k,v in sorted(gaps.items(), key=lambda x:-x[1][1])[:25]:
    print(f"{v[1]:8.1f} ms {v[0]:5d}x  avg {v[1]/v[0]:.3f}  after {k[0][:30]:30s} before {k[1][:30]}")
