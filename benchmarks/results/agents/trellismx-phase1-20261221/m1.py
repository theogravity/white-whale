exec(open('/tmp/tmx/scripts/manifest.py').read())
print('model_identity',cb.model_identity,'hw',cb.hardware_identity, 'fmt', cb.format_version)
for d in deps:
    print('DEP',d.deployment_id,d.tensor_parallel,list(d.architecture), 'ranks',len(d.ranks))
for di,r,rb in ranks:
    cat=core_pb2.PreparedWeightCatalog()
    if rb.compressed_prepared_weights.zstd:
        cat.ParseFromString(zstandard.ZstdDecompressor().decompress(rb.compressed_prepared_weights.zstd,max_output_size=rb.compressed_prepared_weights.decoded_nbytes))
    else: cat=rb.prepared_weights
    print('RANK',deps[di].deployment_id,r,'allocs',len(rb.allocations),'inits',len(rb.initializers),'views',len(cat.views),'strided',len(rb.strided_initializers),'ext',len(rb.external_extents))
