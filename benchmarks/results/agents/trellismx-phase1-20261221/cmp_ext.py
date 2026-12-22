import struct, json, numpy as np, hashlib
S='/mnt/models/dsv41-flash-1214-trellismx-2.65-source/trellismx_tp2/layer-000-rank-0.safetensors'
SEG='/mnt/models/dsv41-flash-1214-trellismx-2.65-flare/weights/shard-00/extents-experts-seg-000.safetensors'
def open_st(p):
    f=open(p,'rb'); n=struct.unpack('<Q',f.read(8))[0]; h=json.loads(f.read(n)); h.pop('__metadata__',None); return f,8+n,h
DT={'I16':np.int16,'U8':np.uint8,'U16':np.uint16,'F16':np.float16,'U32':np.uint32}
sf,sb,sh=open_st(S)
def T(name):
    a,b=sh[name]['data_offsets']; sf.seek(sb+a); return np.frombuffer(sf.read(b-a),dtype=DT[sh[name]['dtype']]).reshape(sh[name]['shape'])
rate=T('expert_rate_u8'); slot=T('expert_slot_u16')
print('rate codes layer0 rank0', np.bincount(rate), 'first 8', rate[:8], slot[:8])
ent=np.load('/tmp/tmx/ext_r0.npy')
gf,gb,gh=open_st(SEG)
names={0:'k2',1:'p25',2:'k3',3:'k4'}
ok=0
for e in [0,1,2,3,4,5,100,383]:
    r=names[int(rate[e])]; s=int(slot[e])
    w13=T(f'w13_trellis_{r}'); w2=T(f'w2_trellis_{r}')
    cand=np.concatenate([w13[0,s].ravel(),w13[1,s].ravel(),w2[s].ravel()]).tobytes()
    seg,_,off,n=ent[e]
    assert seg==0
    gf.seek(gb+int(off)); ext=gf.read(int(n))
    print(e,r,s,len(cand)==len(ext), cand==ext, hashlib.sha256(ext).hexdigest()[:12], hashlib.sha256(cand).hexdigest()[:12])
