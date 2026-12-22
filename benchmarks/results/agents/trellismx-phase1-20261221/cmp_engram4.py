exec(open('/tmp/tmx/scripts/cmp_engram.py').read().split('s0rows=')[0])
W='/mnt/models/dsv41-flash-1214-trellismx-2.65-flare/weights/'
primes=[16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183, 16000189, 16000207, 16000211, 16000253, 16000277, 16000289, 16000307, 16000321, 16000339, 16000381, 16000393, 16000399, 16000403, 16000409, 16000447, 16000463]
offs=[0, 192002958, 16000057, 208003037, 32000138, 224003134, 48000259, 240003263, 64000392, 256003446, 80000581, 272003653, 96000792, 288003906, 112001069, 304004195, 128001376, 320004516, 144001715, 336004897, 160002108, 352005296, 176002511, 368005705]
import itertools
official=[0]+list(itertools.accumulate(primes))[:-1]
S0=192002958
for head in [1,2,7,23]:
    for r in [0,12345,primes[head]-1]:
        g=offs[head]+r
        f=W+('shard-00' if g<S0 else 'shard-01')+'/engram-0-weights.safetensors'
        lr=g if g<S0 else g-S0
        a=local(f,lr*256,256); b=rng(OFF,base+(official[head]+r)*256,256)
        print('head',head,'row',r,a==b)
