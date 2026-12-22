import json,struct,urllib.request,hashlib
OFF='https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/main/model-00047-of-00048.safetensors'
def rng(url,a,n):
    return urllib.request.urlopen(urllib.request.Request(url,headers={'Range':f'bytes={a}-{a+n-1}'})).read()
hn=struct.unpack('<Q',rng(OFF,0,8))[0]; base=8+hn
def local(p,off,n):
    with open(p,'rb') as f:
        h=struct.unpack('<Q',f.read(8))[0]; f.seek(8+h+off); return f.read(n)
W='/mnt/models/dsv41-flash-1214-trellismx-2.65-flare/weights/'
s0rows=49152757248//256
for (lp,loff,ooff,label) in [
    (W+'shard-00/engram-0-weights.safetensors',0,0,'w rows0'),
    (W+'shard-00/engram-0-weights.safetensors',1000000*256,1000000*256,'w row1e6'),
    (W+'shard-01/engram-0-weights.safetensors',0,s0rows*256,'w shard1 row0'),
    (W+'shard-00/engram-0-scales.safetensors',0,98305579008,'s rows0'),
    (W+'shard-01/engram-0-scales.safetensors',8*5000,98305579008+(s0rows+5000)*8,'s shard1 row5000'),
]:
    a=local(lp,loff,4096); b=rng(OFF,base+ooff,4096)
    print(label, a==b, a[:16].hex(), b[:16].hex())
