import sys, sqlite3, collections
sys.path.insert(0,'/home/theo/src/ww-fuse-chain/benchmarks/harness/analysis')
import nsys_prefill as P
db=sqlite3.connect(sys.argv[1]); sess=db.execute("select utcEpochNs from TARGET_INFO_SESSION_START_TIME").fetchone()[0]
S=dict(db.execute("select id,value from StringIds"))
K=db.execute("select start,end,deviceId,streamId,shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
k0=min(k[0] for k in K); k1=max(k[1] for k in K)
ch=[c for c in P.log_chunks(sys.argv[2],sess) if c['start']>=k0 and c['end']<=k1 and c['rows']==12288]
idx=P.Index(K)
tot=collections.Counter(); alone=collections.Counter(); cnt=collections.Counter()
for c in ch:
    A,B=c['start'],c['end']
    ks=idx.window(A,B)
    b1=P.union(P.clip([(k[0],k[1]) for k in ks if k[2]==1],A,B))
    for s,e,d,st,n in ks:
        if d!=0: continue
        iv=P.clip([(s,e)],A,B)
        if not iv: continue
        nm=S[n]; tot[nm]+=P.total(iv); cnt[nm]+=1
        alone[nm]+=P.total(P.minus(iv,b1))
nc=len(ch)
print("chunks",nc)
fam=collections.defaultdict(lambda:[0,0])
for nm,v in tot.most_common():
    f=P.fam(nm); fam[f][0]+=v; fam[f][1]+=alone[nm]
for f,(v,a) in sorted(fam.items(),key=lambda x:-x[1][0]): print(f"FAM {f:15s} {v/1e6/nc:7.1f} ms/chunk, GPU1-idle {a/1e6/nc:6.1f}")
for nm,v in tot.most_common(60):
    print(f"{v/1e6/nc:7.2f} ms/chunk  alone {alone[nm]/1e6/nc:6.2f}  n/chunk {cnt[nm]/nc:6.1f}  {P.fam(nm):14s} {nm[:60]}")
