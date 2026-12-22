exec(open('/tmp/tmx/scripts/manifest.py').read())
for d in deps:
  for t in d.engram.tables:
    print(d.deployment_id,'layer',t.layer,'rows',t.rows,'w',t.embedding_width,'sb',t.scale_block,'enc',t.encoding,'hash',t.hash.method,list(t.hash.orders)[:12])
    for s in t.shards: print('   shard rank',s.rank,'first',s.first_row,'rows',s.rows,'w',s.weights.slice.nbytes,'off',s.weights.slice.offset)
