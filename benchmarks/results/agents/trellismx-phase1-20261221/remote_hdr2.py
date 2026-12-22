import sys, json, struct, urllib.request
def get(url, a, b):
    return urllib.request.urlopen(urllib.request.Request(url, headers={'Range':f'bytes={a}-{b}'})).read()
repo,rev,path,out=sys.argv[1:5]
url=f'https://huggingface.co/{repo}/resolve/{rev}/{path}'
n=struct.unpack('<Q',get(url,0,7))[0]
json.dump(json.loads(get(url,8,8+n-1)),open(out,'w')); print('ok',path)
