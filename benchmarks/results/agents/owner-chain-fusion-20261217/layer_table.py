"""Typical owner (GPU 0) layer cycle from a P1-style capture: median per kernel step over the fused layers."""
import sys, sqlite3, statistics as st, collections
sys.path.insert(0,'/home/theo/src/ww-fuse-chain/benchmarks/harness/analysis')
import nsys_prefill as P
db=sqlite3.connect(sys.argv[1]); sess=db.execute("select utcEpochNs from TARGET_INFO_SESSION_START_TIME").fetchone()[0]
S=dict(db.execute("select id,value from StringIds"))
K=db.execute("select start,end,deviceId,streamId,shortName,gridX,gridY from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
k0=min(k[0] for k in K); k1=max(k[1] for k in K)
chunks=[c for c in P.log_chunks(sys.argv[2],sess) if c['start']>=k0 and c['end']<=k1 and c['rows']==12288]
idx=P.Index(K)
COLL={'expert_ep':'experts (EXL3 groups)','attn_core':'attention core','indexer':'attention core','compress':'attention core','other':None}
def label(n):
    f=P.fam(n)
    if n in ('recipe_jobs',): return 'experts (EXL3 groups)'
    if n in ('transform_heads','flash_window_pages','flash_compressed_pages','pool_pair_rows','pack_compressor'): return 'attention core'
    if n=='unpack_weight': return None  # tiny weight unpack before each GEMM, folded into the GEMM
    if f in COLL: return COLL[f] or n
    if f=='dense_gemm': return 'GEMM'
    return n
seqs=[]
for c in chunks:
    A,B=c['start'],c['end']
    ks=[k for k in idx.window(A,B) if k[2]==0 and k[0]>=A and k[1]<=B]
    ks.sort()
    tops=[i for i,k in enumerate(ks) if S[k[4]]=='route_topk_kernel']
    peer=[k for k in idx.window(A,B) if k[2]==1]
    b1=P.union([(k[0],k[1]) for k in peer])
    for L in range(3,14):   # cycle ending at layer L's router: L-1 experts, L-1 tail, L attention, L FFN window
        if L>=len(tops): break
        seg=ks[tops[L-1]+1:tops[L]+1]
        out=[]
        for s,e,d,stm,n,gx,gy in seg:
            nm=label(S[n])
            if nm is None: continue
            side = stm!=7
            if out and out[-1]['n']==nm and out[-1]['side']==side:
                o=out[-1]; o['e']=e; o['busy']+=e-s
            else: out.append(dict(n=nm,s=s,e=e,busy=e-s,side=side))
        # peer idle inside [s,e] of each step
        for o in out:
            o['peer_idle']=P.total(P.minus([(o['s'],o['e'])],b1))
        seqs.append(out)
# align by names sequence
sig=collections.Counter(tuple(o['n']+('*' if o['side'] else '') for o in s) for s in seqs)
best,cnt=sig.most_common(1)[0]
print(f"cycles {len(seqs)}, most common signature in {cnt}")
use=[s for s in seqs if tuple(o['n']+('*' if o['side'] else '') for o in s)==best]
n=len(best)
for i in range(n):
    d=[(s[i]['e']-s[i]['s'])/1e6 for s in use]; b=[s[i]['busy']/1e6 for s in use]
    g=[((s[i+1]['s']-s[i]['e'])/1e6 if i+1<n else 0) for s in use]
    pi=[s[i]['peer_idle']/(s[i]['e']-s[i]['s']+1) for s in use]
    print(f"{i:3d} {best[i]:28s} span {st.median(d):6.3f} busy {st.median(b):6.3f} gap_after {st.median(g):6.3f} peer_idle {st.median(pi)*100:4.0f}%")
