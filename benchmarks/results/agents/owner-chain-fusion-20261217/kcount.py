"""GPU-0 kernels per full 12,288-row chunk: total count, and count + ms of the chain kernels."""
import sys, sqlite3, collections
sys.path.insert(0,'/home/theo/src/ww-fuse-chain/benchmarks/harness/analysis')
import nsys_prefill as P
db=sqlite3.connect(sys.argv[1]); sess=db.execute("select utcEpochNs from TARGET_INFO_SESSION_START_TIME").fetchone()[0]
S=dict(db.execute("select id,value from StringIds"))
K=db.execute("select start,end,deviceId,shortName from CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
k0=min(k[0] for k in K); k1=max(k[1] for k in K)
ch=[c for c in P.log_chunks(sys.argv[2],sess) if c['start']>=k0 and c['end']<=k1 and c['rows']==12288]
idx=P.Index(K)
n=collections.Counter(); ms=collections.Counter(); tot=0
for c in ch:
    for s,e,d,nm in idx.window(c['start'],c['end']):
        if d!=0 or not (c['start']<=s<=c['end']): continue
        tot+=1; n[S[nm]]+=1; ms[S[nm]]+=(e-s)/1e6
N=len(ch)
print(f"chunks {N}: GPU-0 kernels per chunk {tot/N:.0f}")
for k in ('interleave','expand_prepare_v2','expand_prepare_halves','f32_to_half_kernel','finish_peer','prepare','hc_proj_parts','quantize_input'):
    print(f"  {k:24s} {n[k]/N:6.1f} per chunk  {ms[k]/N:7.2f} ms")
