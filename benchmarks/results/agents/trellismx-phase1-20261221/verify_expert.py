"""CPU check: decode TrellisMX experts from the source sidecar (layer 0, rank 0), undo the
coupled H512/H128 boundary, and compare with the official 1214 MXFP4 expert weights."""
import struct, json, sys, urllib.request
import numpy as np
S='/mnt/models/dsv41-flash-1214-trellismx-2.65-source/trellismx_tp2/layer-000-rank-0.safetensors'
OFF='https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/main/model-00003-of-00048.safetensors'
DT={'I16':np.int16,'U8':np.uint8,'U16':np.uint16,'F16':np.float16,'U32':np.uint32,'I8':np.int8}
f=open(S,'rb'); n=struct.unpack('<Q',f.read(8))[0]; sh=json.loads(f.read(n)); meta=sh.pop('__metadata__'); sb=8+n
def T(name):
    a,b=sh[name]['data_offsets']; f.seek(sb+a); return np.frombuffer(f.read(b-a),dtype=DT[sh[name]['dtype']]).reshape(sh[name]['shape'])
def rng(url,a,n): return urllib.request.urlopen(urllib.request.Request(url,headers={'Range':f'bytes={a}-{a+n-1}'})).read()
on=struct.unpack('<Q',rng(OFF,0,8))[0]; oh=json.loads(rng(OFF,8,on)); ob=8+on
def OT(name):
    a,b=oh[name]['data_offsets']; return np.frombuffer(rng(OFF,ob+a,b-a),dtype=DT.get(oh[name]['dtype'],np.uint8)).reshape(oh[name]['shape'])
E2M1=np.array([0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6],np.float32)
def official(e,w,low_first=True):
    q=OT(f'layers.0.ffn.experts.{e}.{w}.weight').view(np.uint8); s=OT(f'layers.0.ffn.experts.{e}.{w}.scale').view(np.uint8)
    lo=E2M1[q&15]; hi=E2M1[q>>4]
    v=np.stack([lo,hi] if low_first else [hi,lo],-1).reshape(q.shape[0],-1)
    return v*np.exp2(s.astype(np.float32)-127).repeat(32,1)
# ---- CSF scales
def csf(prefix,shape):
    rb=T(prefix+'_scale_csf_base'); bp=T(prefix+'_scale_csf_bitplane'); ex=T(prefix+'_scale_csf_exceptions'); ix=T(prefix+'_scale_csf_exc_index')
    rows=int(np.prod(shape[:-1])); cols=shape[-1]
    bits=np.unpackbits(bp,axis=1,bitorder='little')[:,:cols]
    out=(rb[:,None].astype(np.int16)+bits).astype(np.uint8).reshape(-1)
    out[ix.astype(np.int64)]=ex
    return out.reshape(shape)
E=384; HID=5120; LOC=1152
w13s=csf('w13',(E,2*LOC,HID//32)); w2s=csf('w2',(E,HID,LOC//32))
# ---- trellis decode
lanes=np.arange(32); POSR=np.zeros(256,int); POSC=np.zeros(256,int)
for l in range(32):
    r=l%4; n0=2*(l//8)+((l>>2)&1); ks=(2*r,2*r+1,2*r+8,2*r+9)
    for j in range(8): POSR[l*8+j]=n0+(8 if j>=4 else 0); POSC[l*8+j]=ks[j%4]
def stream_bits(words):  # [T, nwords] int16 -> [T, nbits] MSB-first after int16 pair swap
    w=words.view(np.uint16).reshape(words.shape[0],-1,2)[:,:,::-1].reshape(words.shape[0],-1)
    return np.unpackbits(w.astype('>u2').view(np.uint8).reshape(words.shape[0],-1),axis=1)
def symbols(words,k):
    b=stream_bits(words); T_=b.shape[0]; nsym=b.shape[1]//k
    b=b.reshape(T_,nsym,k); return (b*(1<<np.arange(k-1,-1,-1))).sum(-1)
def states(sym,k):
    st=np.zeros_like(sym,dtype=np.int64)
    for lag in range((16+k-1)//k): st|=np.roll(sym,lag,axis=1).astype(np.int64)<<(lag*k)
    return st&0xFFFF
def law_h(s):
    p=(s.astype(np.uint64)*0xCBAC1FED)&0xFFFFFFFF; x=(p&0x8FFF8FFF)^0x3B603B60
    lo=(x&0xFFFF).astype(np.uint16).view(np.float16); hi=(x>>16).astype(np.uint16).view(np.float16)
    return (lo+hi).astype(np.float16)
E4M3=np.array(sorted({(1+m/8)*2.0**(e-7) if e else m*2.0**-9 for e in range(16) for m in range(8) if not(e==15 and m==7)}),np.float64)
def q_e4m3(v):  # RNE-ish nearest on grid (ties rare)
    a=np.minimum(np.abs(v.astype(np.float64)),448.0); i=np.clip(np.searchsorted(E4M3,a),1,len(E4M3)-1)
    pick=np.where(a-E4M3[i-1]<=E4M3[i]-a,E4M3[i-1],E4M3[i]); return np.sign(v)*pick
G2=np.array([0,.5,1,1.5,2,3,4,6])
def q_e2m1(v):
    a=np.abs(v.astype(np.float32)*np.float32(1.4)); i=np.abs(a[...,None]-G2).argmin(-1); return np.sign(v)*G2[i]
def decode(words,rate,alpha):
    T_=words.shape[0]
    if rate=='p25':
        sym=symbols(words,5); st=states(sym,5)  # [T,128]
        mix=(st*1664525+1013904223)&0xFFFF
        allst=np.stack([st,mix],-1).reshape(T_,256)
    else:
        k={'k2':2,'k3':3,'k4':4}[rate]; allst=states(symbols(words,k),k)
    h=law_h(allst)
    v=q_e4m3(h.astype(np.float32)*2) if alpha=='e4m3' else q_e2m1(h)
    tile=np.zeros((T_,16,16)); tile[:,POSR,POSC]=v; return tile
def dense(tiles4,k16,n16,rate,alpha):  # tiles4 [k16,n16,words]
    t=decode(tiles4.reshape(k16*n16,-1),rate,alpha).reshape(k16,n16,16,16)
    return t.transpose(1,2,0,3).reshape(n16*16,k16*16)
def hblk(m,size,axis):  # normalized Sylvester Hadamard over blocks of `axis`
    m=np.moveaxis(m,axis,-1).astype(np.float64); sh_=m.shape; w=m.reshape(-1,size).copy(); s=1
    while s<size:
        w=w.reshape(-1,size//(2*s),2,s); a=w[:,:,0,:].copy(); b=w[:,:,1,:].copy(); w[:,:,0,:]=a+b; w[:,:,1,:]=a-b; w=w.reshape(-1,size); s*=2
    return np.moveaxis((w/np.sqrt(size)).reshape(sh_),-1,axis)
suh=T('gate_up_suh_fp16').astype(np.float64); svh=T('down_svh_fp16').astype(np.float64); inter=T('intermediate_scales_fp16').astype(np.float64)
rate_u8=T('expert_rate_u8'); slot=T('expert_slot_u16'); NAMES=['k2','p25','k3','k4']
def cos_rows(a,b): return (np.sum(a*b,1)/np.linalg.norm(a,axis=1)/np.linalg.norm(b,axis=1))
def check(e,alpha,gate_first=True,low_first=True):
    rate=NAMES[rate_u8[e]]; s=int(slot[e]); w13=T(f'w13_trellis_{rate}'); w2=T(f'w2_trellis_{rate}')
    G=dense(w13[0,s],320,72,rate,alpha); U=dense(w13[1,s],320,72,rate,alpha); D=dense(w2[s],72,320,rate,alpha)
    sc=w13s[e].astype(np.float64)-127
    gs,us=(sc[:LOC],sc[LOC:]) if gate_first else (sc[LOC:],sc[:LOC])
    G=G*np.exp2(gs).repeat(32,1); U=U*np.exp2(us).repeat(32,1); D=D*np.exp2(w2s[e].astype(np.float64)-127).repeat(32,1)
    # input boundary  x' = H128(suh * H512(x));  W_in = W_phys @ H128 @ Dsuh @ H512
    Gin=hblk(hblk(G,128,1)*suh,512,1); Uin=hblk(hblk(U,128,1)*suh,512,1)
    raw=np.stack([Gin.reshape(LOC//32,32,HID),Uin.reshape(LOC//32,32,HID)],1).reshape(2*LOC,HID)
    scale_raw=np.stack([inter[e,:LOC].reshape(-1,32),inter[e,LOC:2*LOC].reshape(-1,32)],1).reshape(-1)
    pre=hblk(hblk(raw,128,0)*scale_raw[:,None],128,0)
    Wg,Wu=pre[0::2],pre[1::2]
    # down: out = H512(svh*H128(D @ H128(dsuh*H128(act))))
    dsuh=inter[e,2*LOC:]
    Dd=hblk(hblk(D,128,0)*svh[:,None],512,0)
    Dd=hblk(hblk(Dd,128,1)*dsuh,128,1)
    W1=official(e,'w1',low_first)[:LOC]; W3=official(e,'w3',low_first)[:LOC]; W2=official(e,'w2',low_first)[:,:LOC]
    cg=cos_rows(Wg,W1); cu=cos_rows(Wu,W3); cd=cos_rows(Dd,W2)
    return rate, np.median(cg), np.median(cu), np.median(cd), np.linalg.norm(Wg)/np.linalg.norm(W1)
for e in [int(x) for x in sys.argv[1:]]:
    for alpha in ['e2m1','e4m3']:
        for gf in [True,False]:
            print(e, alpha, 'gate_first' if gf else 'up_first', ['%.4f'%x if isinstance(x,float) else x for x in check(e,alpha,gf)])
