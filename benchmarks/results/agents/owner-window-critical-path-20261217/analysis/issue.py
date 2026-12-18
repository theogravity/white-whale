import sqlite3, sys, bisect, statistics, collections
db = sqlite3.connect(sys.argv[1])
names = dict(db.execute("select id,value from StringIds"))
api = {c:(s,e,g) for s,e,c,g in db.execute("select start,end,correlationId,globalTid from CUPTI_ACTIVITY_KIND_RUNTIME")}
K = {d: sorted((s,e,names[n],st,c) for s,e,n,st,c in db.execute("select start,end,shortName,streamId,correlationId from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=?",(d,))) for d in (0,1)}
KS = {d:[k[0] for k in K[d]] for d in K}
up1 = sorted((s,e,c) for s,e,c in db.execute("select start,end,correlationId from CUPTI_ACTIVITY_KIND_MEMCPY where deviceId=1 and bytes=13315584"))
up0 = sorted((s,e,c) for s,e,c in db.execute("select start,end,correlationId from CUPTI_ACTIVITY_KIND_MEMCPY where deviceId=0 and bytes=13315584"))
push = sorted((s,e) for s,e in db.execute("select start,end from CUPTI_ACTIVITY_KIND_MEMCPY where deviceId=0 and bytes=125829120"))
R=collections.defaultdict(list)
topk=[k for k in K[0] if k[2]=='route_topk_kernel']
att1s=None
for k in topk:
    t0=k[1]; ms=lambda t:(t-t0)/1e6
    a1=bisect.bisect_left(KS[1],t0-2e6)
    g1=[x for x in K[1][a1:a1+3000] if x[0]<t0+30e6]
    att=[x for x in K[1][bisect.bisect_left(KS[1],t0-30e6):a1] if x[2]=='sparse_mla_prefill_mg_dual_kernel']
    if not att: continue
    main1=att[-1][3]
    try:
        f1=next(x for x in g1 if x[2]=='recipe_rows')
        h1=next(x for x in g1 if x[2]=='recipe_rows' and x[3]==main1)
    except StopIteration: continue
    a0=bisect.bisect_left(KS[0],t0)
    g0=[x for x in K[0][a0:a0+3000] if x[0]<t0+30e6]
    h0=next((x for x in g0 if x[2]=='recipe_rows' and x[3]==k[3]),None)
    f0=next((x for x in g0 if x[2]=='recipe_rows'),None)
    i=bisect.bisect_left(up1,(t0,)); u1=up1[i] if i<len(up1) else None
    i=bisect.bisect_left(up0,(t0,)); u0=up0[i] if i<len(up0) else None
    p=[x for x in push if x[0]<t0 and x[1]>t0-3e6]
    if p: R['push_end'].append(ms(p[-1][1]))
    if u1: R['peer first upload start'].append(ms(u1[0])); R['peer first upload API'].append(ms(api[u1[2]][0]))
    if u0: R['gpu0 first upload start'].append(ms(u0[0])); R['gpu0 first upload API'].append(ms(api[u0[2]][0]))
    R['peer first expert kernel'].append(ms(f1[0])); R['peer first expert API'].append(ms(api[f1[4]][0]))
    R['peer hot kernel'].append(ms(h1[0])); R['peer hot API'].append(ms(api[h1[4]][0]))
    if h0: R['gpu0 hot kernel'].append(ms(h0[0])); R['gpu0 hot API'].append(ms(api[h0[4]][0]))
    if f0: R['gpu0 first expert kernel'].append(ms(f0[0])); R['gpu0 first expert API'].append(ms(api[f0[4]][0]))
for k,v in R.items():
    v=sorted(v); print(f"{k:28s} median {statistics.median(v):7.3f} p10 {v[len(v)//10]:7.3f} p90 {v[9*len(v)//10]:7.3f} n={len(v)}")
