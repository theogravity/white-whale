#!/usr/bin/env python3
"""usage: nsys_callchains_v0.py <capture.sqlite> <api,api,...> [frames]

Calls and host time per CUDA API grouped by their backtrace (capture with `--cudabacktrace=memory:N,sync:N`), with
Rust v0 symbols (`_R...`) shortened to their last identifiers (nsys_callchains.py expects legacy `white_whale::`
names). Written for docs/notes/prompt-sync-diet-2026-12-17.md (step 1 capture). Read-only."""
import sqlite3,collections,sys,re,subprocess
db=sqlite3.connect(f"file:{sys.argv[1]}?mode=ro",uri=True)
names=dict(db.execute("select id,value from StringIds"))
apis=sys.argv[2].split(',')
depth=int(sys.argv[3]) if len(sys.argv)>3 else 4
chains=collections.defaultdict(list)
for cid,sym,d in db.execute("select id,symbol,stackDepth from CUDA_CALLCHAINS order by id,stackDepth"):
    chains[cid].append(names.get(sym,'?'))
SKIP={'white_whale','std','core','alloc','anyhow','sys','backtrace','thread','lifecycle','result','Result','Error','unix','Thread','new','thread_start','ops','function','FnOnce','call_once','closure','spawn_unchecked'}
def rust(f):
    if not f.startswith('_R'):
        return f.split('(')[0]
    ids=[]; i=0; n=len(f)
    while i<n:
        if f[i].isdigit() and (i==0 or not f[i-1].isdigit()):
            j=i
            while j<n and f[j].isdigit(): j+=1
            k=int(f[i:j]); s=j+1 if j<n and f[j]=='_' else j
            ident=f[s:s+k]
            if len(ident)==k and k>0 and re.match(r'^[A-Za-z_][A-Za-z0-9_]*$',ident):
                ids.append(ident); i=s+k; continue
        i+=1
    ids=[x for x in ids if x not in SKIP and not re.match(r'^(h[0-9a-f]{16}|Cs.*)$',x)]
    return '::'.join(ids[-3:]) if ids else f[:40]
def short(fs):
    out=[]
    for f in fs:
        if f.startswith(('0x','libcuda','__','cuda')) or 'libcudart' in f: continue
        r=rust(f)
        if out and out[-1]==r: continue
        out.append(r[:90])
        if len(out)>=depth: break
    return ' < '.join(out)
c=collections.Counter(); t=collections.Counter()
for s,e,n,cid in db.execute("select start,end,nameId,callchainId from CUPTI_ACTIVITY_KIND_RUNTIME where callchainId is not null"):
    nm=names[n].split('_v')[0]
    if nm in apis:
        k=(nm,short(chains[cid])); c[k]+=1; t[k]+=e-s
for k,v in sorted(t.items(), key=lambda kv:(kv[0][0],-kv[1])): print(f"{c[k]:5d} {v/1e6:8.1f} ms  {k[0]:22} {k[1]}")
