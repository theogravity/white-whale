exec(open('/tmp/tmx/scripts/manifest.py').read())
t=deps[1].engram.tables[0]
h=t.hash
print('orders',list(h.orders)); print('primes',list(h.primes)); print('offsets',list(h.offsets)); print('mult',list(h.multipliers)[:8])
