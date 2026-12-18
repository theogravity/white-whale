import sqlite3, sys, bisect, statistics, collections
db = sqlite3.connect(sys.argv[1])
names = dict(db.execute("select id,value from StringIds"))
K = {d: sorted((s,e,names[n],st) for s,e,n,st in db.execute("select start,end,shortName,streamId from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=?",(d,))) for d in (0,1)}
KS = {d:[k[0] for k in K[d]] for d in K}
up = {d: sorted((s,e) for s,e in db.execute("select start,end from CUPTI_ACTIVITY_KIND_MEMCPY where deviceId=? and bytes=13315584",(d,))) for d in (0,1)}
inb1 = sorted((s,e) for s,e,b,dv,k in db.execute("select start,end,bytes,deviceId,copyKind from CUPTI_ACTIVITY_KIND_MEMCPY") if (dv==1 and b==13315584) or (dv==0 and k==10 and b in (125829120,25165824,31457280,7250944)))
def union(iv, lo, hi):
    tot=0; ce=None; cs=None
    for s,e in iv:
        s=max(s,lo); e=min(e,hi)
        if e<=s: continue
        if ce is None or s>ce:
            if ce is not None: tot+=ce-cs
            cs,ce=s,e
        else: ce=max(ce,e)
    if ce is not None: tot+=ce-cs
    return tot
topk=[k for k in K[0] if k[2]=='route_topk_kernel']
R=collections.defaultdict(list)
for k in topk:
    t0=k[1]
    a0=bisect.bisect_left(KS[0],t0); a1=bisect.bisect_left(KS[1],t0-3e6)
    # GPU1 expert span: first recipe_rows after t0-3ms to reduce_rows_h
    g1=[x for x in K[1][a1:a1+3000] if x[0]<t0+40e6]
    try:
        f1=next(x for x in g1 if x[2]=='recipe_rows')
        red=next(x for x in g1 if x[2]=='reduce_rows_h' and x[0]>f1[0])
    except StopIteration: continue
    g0=[x for x in K[0][a0:a0+3000] if x[0]<t0+40e6]
    try:
        f0=next(x for x in g0 if x[2]=='recipe_rows')
        last0=max(x[1] for x in g0 if x[2]=='recipe_scatter' and x[0]<red[0]+2e6)
        fp=[x for x in g0 if x[2]=='finish_peer' and x[0]>f0[0]]
        fpe=fp[3][1] if len(fp)>=4 else None
    except (StopIteration, ValueError): continue
    last1=red[0]
    R['exp1_start'].append((f1[0]-t0)/1e6)
    R['peer_moe_end(reduce start)'].append((last1-t0)/1e6)
    R['peer_moe_busy'].append(union([(x[0],x[1]) for x in g1],f1[0],last1)/1e6)
    R['peer_upload_link_busy'].append(union(up[1],f1[0]-3e6,last1)/1e6)
    R['peer_inbound_idle_t0..moe_end'].append((last1-t0-union(inb1,t0,last1))/1e6)
    R['gpu0_moe_end(last scatter)'].append((last0-t0)/1e6)
    R['gpu0_upload_busy t0..end'].append(union(up[0],t0,last0)/1e6)
    R['gpu0 busy t0..end'].append(union([(x[0],x[1]) for x in g0],t0,last0)/1e6)
    if fpe: R['finish_peer4 end'].append((fpe-t0)/1e6)
for k,v in R.items():
    v=sorted(v); print(f"{k:34s} median {statistics.median(v):7.3f} mean {statistics.mean(v):7.3f} p10 {v[len(v)//10]:7.3f} p90 {v[9*len(v)//10]:7.3f} n={len(v)}")
