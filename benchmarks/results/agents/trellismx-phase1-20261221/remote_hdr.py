import sys, json, struct, urllib.request
R='local-inference-lab/DeepSeek-V4.1-Flash-1214-TrellisMX-2.65bpw-FLARE'
def get(url, a, b):
    req=urllib.request.Request(url, headers={'Range':f'bytes={a}-{b}'})
    return urllib.request.urlopen(req).read()
def hdr(rev, path):
    url=f'https://huggingface.co/{R}/resolve/{rev}/{path}'
    n=struct.unpack('<Q',get(url,0,7))[0]
    return json.loads(get(url,8,8+n-1)), url, 8+n
if __name__=='__main__':
    h,_,_=hdr(sys.argv[1], sys.argv[2]); json.dump(h, open(sys.argv[3],'w'))
    print(len(h))
