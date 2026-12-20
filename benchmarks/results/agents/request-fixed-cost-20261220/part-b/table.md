| Arm | 60k TTFT s | 196k TTFT s | 505k TTFT s | hashes vs C1 | hashes vs cmp-1214 | planning | scratch recoveries prompts / arm | errors.oom_retries prompts / arm | min free VRAM MiB (timed) |
|---|---:|---:|---:|---|---|---|---:|---:|---|
| AC1 | — | — | — | — | — | — | ? / 45 | -4 / 45 | {'1': 160, '2': 358} |
| AX | — | — | — | — | — | — | ? / 41 | -1 / 41 | {'1': 274, '2': 84} |
| AC2 | — | — | — | — | — | — | ? / 46 | -3 / 46 | {'1': 16, '2': 230} |

Per prompt:

Pooled-scratch recoveries in the server log (bursts = lines < 1 s apart, about one prompt chunk):
  AC1: 10 lines in 5 bursts, max 3 per burst
  AX: 9 lines in 4 bursts, max 3 per burst
  AC2: 11 lines in 6 bursts, max 2 per burst

Lever counters (whole arm):
  AC1: sync_diet {'prompt_sync_diet_chunks': 89, 'prompt_sync_diet_layer_fences': 4489, 'prompt_sync_diet_pool_allocations': 2882, 'prompt_sync_diet_oom_reuses': 11, 'prompt_sync_diet_pool_kept': 1456, 'prompt_sync_diet_staged_uploads': 1017, 'prompt_sync_diet_staged_waits': 0, 'prompt_sync_diet_staged_slots': 0, 'prompt_sync_diet_peer_index_joins': 129, 'prompt_sync_diet_peer_moves': 178, 'prompt_sync_diet_host_waits_kept': 0, 'prompt_sync_diet_mirror_allocs': 3, 'prompt_sync_diet_avoided_per_chunk': 0.4800000000000004}; fuse_chain {'ffn_layers': 300, 'ffn_slices': 1200, 'ffn_declined': 3260, 'half_reused': 300, 'attn_layers': 357, 'attn_declined': 2847}; owner_window {'route_read_sm': 2080, 'route_read_sm_verified': 0, 'route_read_sm_mismatches': 0, 'hot_before_cold_groups': 9723, 'x_push_early': 300, 'x_push_early_slices': 1200, 'x_push_early_free': 293, 'x_push_early_declined': 0}
  AX: sync_diet {'prompt_sync_diet_chunks': 92, 'prompt_sync_diet_layer_fences': 4487, 'prompt_sync_diet_pool_allocations': 2773, 'prompt_sync_diet_oom_reuses': 6, 'prompt_sync_diet_pool_kept': 1330, 'prompt_sync_diet_staged_uploads': 1017, 'prompt_sync_diet_staged_waits': 0, 'prompt_sync_diet_staged_slots': 1, 'prompt_sync_diet_peer_index_joins': 129, 'prompt_sync_diet_peer_moves': 178, 'prompt_sync_diet_host_waits_kept': 0, 'prompt_sync_diet_mirror_allocs': 3, 'prompt_sync_diet_avoided_per_chunk': 1.0199999999999996}; fuse_chain {'ffn_layers': 300, 'ffn_slices': 1200, 'ffn_declined': 3260, 'half_reused': 300, 'attn_layers': 357, 'attn_declined': 2847}; owner_window {'route_read_sm': 2080, 'route_read_sm_verified': 0, 'route_read_sm_mismatches': 0, 'hot_before_cold_groups': 9508, 'x_push_early': 300, 'x_push_early_slices': 1200, 'x_push_early_free': 293, 'x_push_early_declined': 0}
  AC2: sync_diet {'prompt_sync_diet_chunks': 89, 'prompt_sync_diet_layer_fences': 4506, 'prompt_sync_diet_pool_allocations': 2869, 'prompt_sync_diet_oom_reuses': 7, 'prompt_sync_diet_pool_kept': 1658, 'prompt_sync_diet_staged_uploads': 1017, 'prompt_sync_diet_staged_waits': 0, 'prompt_sync_diet_staged_slots': 0, 'prompt_sync_diet_peer_index_joins': 129, 'prompt_sync_diet_peer_moves': 178, 'prompt_sync_diet_host_waits_kept': 0, 'prompt_sync_diet_mirror_allocs': 3, 'prompt_sync_diet_avoided_per_chunk': 0.4800000000000004}; fuse_chain {'ffn_layers': 300, 'ffn_slices': 1200, 'ffn_declined': 3260, 'half_reused': 300, 'attn_layers': 357, 'attn_declined': 2847}; owner_window {'route_read_sm': 2080, 'route_read_sm_verified': 0, 'route_read_sm_mismatches': 0, 'hot_before_cold_groups': 9563, 'x_push_early': 300, 'x_push_early_slices': 1200, 'x_push_early_free': 293, 'x_push_early_declined': 0}

Each X arm against its two neighbouring controls (verdict rule in the plan: faster than BOTH, outside ~1 %):
