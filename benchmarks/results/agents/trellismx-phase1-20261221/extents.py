import struct, json, numpy as np, hashlib
D='/mnt/models/dsv41-flash-1214-trellismx-2.65-flare/deployments/gb202-tp2-pool/rank-0/extents-tiered_moe-dir.safetensors'
def payload(p):
    f=open(p,'rb'); n=struct.unpack('<Q',f.read(8))[0]; h=json.loads(f.read(n)); return f, 8+n, h
f,base,h=payload(D); a,b=h['flare.payload']['data_offsets']; f.seek(base+a); raw=f.read(b-a)
ent=np.frombuffer(raw,dtype=np.dtype([('seg','<u4'),('res','<u4'),('off','<u8'),('n','<u8')]))
print(len(ent), ent[:6], ent[380:390])
print('unique seg first 400', np.unique(ent['seg'][:400]))
print('nbytes set layer0', sorted(set(ent['n'][:384].tolist())))
np.save('/tmp/tmx/ext_r0.npy', ent)
