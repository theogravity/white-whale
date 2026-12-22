import sys, json, struct
sys.path.insert(0,'/tmp/tmx/gen')
import core_pb2, zstandard
from google.protobuf import text_format
M='/mnt/models/dsv41-flash-1214-trellismx-2.65-flare/model.safetensors'
def tensors(p):
    with open(p,'rb') as f:
        n=struct.unpack('<Q',f.read(8))[0]; h=json.loads(f.read(n)); base=8+n
        h.pop('__metadata__',None)
        return h, base
def read(name):
    h,base=tensors(M); a,b=h[name]['data_offsets']
    with open(M,'rb') as f: f.seek(base+a); return f.read(b-a)
pc=core_pb2.ProtectedCore(); pc.ParseFromString(read('flare.manifest'))
cb=core_pb2.CoreBody(); cb.ParseFromString(pc.core_body)
def body(sig, cls):
    o=cls()
    if sig.body: o.ParseFromString(sig.body)
    else:
        raw=read('flare.body.'+sig.external_body.sha256.hex()); o.ParseFromString(zstandard.ZstdDecompressor().decompress(raw, max_output_size=sig.external_body.decoded_nbytes))
    return o
deps=[body(d,core_pb2.DeploymentBody) for d in pc.deployments]
ranks=[(r.deployment, r.rank, body(r,core_pb2.RankBody)) for r in pc.ranks]
