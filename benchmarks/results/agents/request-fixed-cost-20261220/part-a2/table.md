| Arm | 60k TTFT s | 196k TTFT s | 505k TTFT s | hashes vs C1 | hashes vs cmp-1214 | planning | scratch recoveries prompts / arm | errors.oom_retries prompts / arm | min free VRAM MiB (timed) |
|---|---:|---:|---:|---|---|---|---:|---:|---|
| LC1 | — | — | — | — | — | — | ? / 13 | -2 / 13 | {'1': 122, '2': 138} |
| LX | — | — | — | — | — | — | ? / 15 | -1 / 15 | {'1': 346, '2': 372} |
| LC2 | — | — | — | — | — | — | ? / 15 | -3 / 15 | {'1': 422, '2': 640} |

Per prompt:

Pooled-scratch recoveries in the server log (bursts = lines < 1 s apart, about one prompt chunk):
  LC1: 0 lines in 0 bursts, max 0 per burst
  LX: 1 lines in 1 bursts, max 1 per burst
  LC2: 0 lines in 0 bursts, max 0 per burst

Lever counters (whole arm):
  LC1: sync_diet {'prompt_sync_diet_chunks': 46, 'prompt_sync_diet_layer_fences': 2292, 'prompt_sync_diet_pool_allocations': 461, 'prompt_sync_diet_oom_reuses': 3, 'prompt_sync_diet_pool_kept': 327, 'prompt_sync_diet_staged_uploads': 564, 'prompt_sync_diet_staged_waits': 0, 'prompt_sync_diet_staged_slots': 1, 'prompt_sync_diet_peer_index_joins': 102, 'prompt_sync_diet_peer_moves': 92, 'prompt_sync_diet_host_waits_kept': 0, 'prompt_sync_diet_mirror_allocs': 9, 'prompt_sync_diet_avoided_per_chunk': 1.700000000000001}; fuse_chain {'ffn_layers': 840, 'ffn_slices': 3360, 'ffn_declined': 560, 'half_reused': 840, 'attn_layers': 714, 'attn_declined': 524}; owner_window {'route_read_sm': 1240, 'route_read_sm_verified': 0, 'route_read_sm_mismatches': 0, 'hot_before_cold_groups': 8756, 'x_push_early': 840, 'x_push_early_slices': 3360, 'x_push_early_free': 840, 'x_push_early_declined': 0}
  LX: sync_diet {'prompt_sync_diet_chunks': 62, 'prompt_sync_diet_layer_fences': 2268, 'prompt_sync_diet_pool_allocations': 557, 'prompt_sync_diet_oom_reuses': 1, 'prompt_sync_diet_pool_kept': 396, 'prompt_sync_diet_staged_uploads': 564, 'prompt_sync_diet_staged_waits': 0, 'prompt_sync_diet_staged_slots': 1, 'prompt_sync_diet_peer_index_joins': 102, 'prompt_sync_diet_peer_moves': 92, 'prompt_sync_diet_host_waits_kept': 0, 'prompt_sync_diet_mirror_allocs': 9, 'prompt_sync_diet_avoided_per_chunk': -0.8300000000000001}; fuse_chain {'ffn_layers': 840, 'ffn_slices': 3360, 'ffn_declined': 560, 'half_reused': 840, 'attn_layers': 714, 'attn_declined': 524}; owner_window {'route_read_sm': 1240, 'route_read_sm_verified': 0, 'route_read_sm_mismatches': 0, 'hot_before_cold_groups': 8346, 'x_push_early': 840, 'x_push_early_slices': 3360, 'x_push_early_free': 840, 'x_push_early_declined': 0}
  LC2: sync_diet {'prompt_sync_diet_chunks': 46, 'prompt_sync_diet_layer_fences': 2288, 'prompt_sync_diet_pool_allocations': 462, 'prompt_sync_diet_oom_reuses': 4, 'prompt_sync_diet_pool_kept': 558, 'prompt_sync_diet_staged_uploads': 564, 'prompt_sync_diet_staged_waits': 0, 'prompt_sync_diet_staged_slots': 1, 'prompt_sync_diet_peer_index_joins': 102, 'prompt_sync_diet_peer_moves': 92, 'prompt_sync_diet_host_waits_kept': 0, 'prompt_sync_diet_mirror_allocs': 9, 'prompt_sync_diet_avoided_per_chunk': 1.700000000000001}; fuse_chain {'ffn_layers': 840, 'ffn_slices': 3360, 'ffn_declined': 560, 'half_reused': 840, 'attn_layers': 714, 'attn_declined': 524}; owner_window {'route_read_sm': 1240, 'route_read_sm_verified': 0, 'route_read_sm_mismatches': 0, 'hot_before_cold_groups': 8773, 'x_push_early': 840, 'x_push_early_slices': 3360, 'x_push_early_free': 840, 'x_push_early_declined': 0}

Each X arm against its two neighbouring controls (verdict rule in the plan: faster than BOTH, outside ~1 %):
