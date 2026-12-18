"""Layer-cycle segments on the owner (GPU 0) between landmarks, median over layers 3-13 of every full chunk.
R: route_topk end; E: first expert kernel (either GPU) after R; X: last GPU-0 expert kernel end before the tail;
F: first finish_peer start; Q: scatter_result_b16 (wq_b) start; W: FFN boundary start (interleave or expand_prepare_halves);
R': next route_topk end."""
import sys, sqlite3, statistics as st
sys.path.insert(0,'/home/theo/src/ww-fuse-chain/benchmarks/harness/analysis')
import nsys_prefill as P
db=sqlite3.connect(sys.argv[1]); sess=db.execute("select utcEpochNs from TARGET_INFO_SESSION_START_TIME").fetchone()[0]
S=dict(db.execute("select id,value from StringIds"))
K=db.execute("select start,end,deviceId,shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
k0=min(k[0] for k in K); k1=max(k[1] for k in K)
ch=[c for c in P.log_chunks(sys.argv[2],sess) if c['start']>=k0 and c['end']<=k1 and c['rows']==12288]
idx=P.Index(K)
segs={k:[] for k in ('R->E host+readback','E->F experts','F->Q owner tail','Q->W attention','W->R ffn window','cycle')}
for c in ch:
    ks=sorted(k for k in idx.window(c['start'],c['end']) if c['start']<=k[0]<=c['end'])
    d0=[k for k in ks if k[2]==0]
    tops=[k for k in d0 if S[k[3]]=='route_topk_kernel']
    for L in range(3,14):
        if L+1>=len(tops): break
        r0=tops[L][1]; r1=tops[L+1][1]
        win=[k for k in ks if r0<=k[0]<r1]
        fam=lambda k: P.fam(S[k[3]])
        E=min((k[0] for k in win if fam(k)=='expert_ep' and S[k[3]] not in ('unpack_weight',)), default=None)
        F=min((k[0] for k in win if k[2]==0 and S[k[3]]=='finish_peer'), default=None)
        Q=min((k[0] for k in win if k[2]==0 and S[k[3]]=='scatter_result_b16'), default=None)
        W=min((k[0] for k in win if k[2]==0 and S[k[3]] in ('interleave','expand_prepare_halves') and (Q is None or k[0]>Q)), default=None)
        if None in (E,F,Q,W): continue
        for name,(a,b) in zip(segs,[(r0,E),(E,F),(F,Q),(Q,W),(W,r1),(r0,r1)]):
            segs[name].append((b-a)/1e6)
for k,v in segs.items():
    print(f"{k:22s} n={len(v):3d} median {st.median(v):7.3f} ms  mean {st.mean(v):7.3f}")
