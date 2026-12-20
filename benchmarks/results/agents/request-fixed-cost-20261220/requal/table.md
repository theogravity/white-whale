| Arm | 60k TTFT s | 196k TTFT s | 505k TTFT s | hashes vs C1 | hashes vs cmp-1214 | planning | scratch recoveries prompts / arm | errors.oom_retries prompts / arm | min free VRAM MiB (timed) |
|---|---:|---:|---:|---|---|---|---:|---:|---|
| RC1 | 4.03 | 12.72 | — | equal | equal | — | ? / 0 | -3 / 0 | {'1': 414, '2': 1236} |
| RX | 3.83 | 12.37 | — | equal | equal | — | ? / 0 | -4 / 0 | {'1': 542, '2': 984} |
| RC2 | 4.03 | 12.70 | — | equal | equal | — | ? / 0 | -2 / 0 | {'1': 868, '2': 778} |

Per prompt:
  RC1 seed 602041 tokens 60050 ttft 4.049 content 3fc17bbcefdd reasoning 8c669b5d8170
  RC1 seed 602042 tokens 195738 ttft 12.798 content 0875c8c13364 reasoning e3f6adc30492
  RC1 seed 5817 tokens 60165 ttft 4.014 content c9381c90daa7 reasoning c328fff838c2
  RC1 seed 5818 tokens 195668 ttft 12.643 content 9cd7e4e2545f reasoning 00bf28f57af8
  RX seed 602041 tokens 60050 ttft 3.859 content 3fc17bbcefdd reasoning 8c669b5d8170
  RX seed 602042 tokens 195738 ttft 12.431 content 0875c8c13364 reasoning e3f6adc30492
  RX seed 5817 tokens 60165 ttft 3.806 content c9381c90daa7 reasoning c328fff838c2
  RX seed 5818 tokens 195668 ttft 12.304 content 9cd7e4e2545f reasoning 00bf28f57af8
  RC2 seed 602041 tokens 60050 ttft 4.050 content 3fc17bbcefdd reasoning 8c669b5d8170
  RC2 seed 602042 tokens 195738 ttft 12.770 content 0875c8c13364 reasoning e3f6adc30492
  RC2 seed 5817 tokens 60165 ttft 4.009 content c9381c90daa7 reasoning c328fff838c2
  RC2 seed 5818 tokens 195668 ttft 12.624 content 9cd7e4e2545f reasoning 00bf28f57af8

Pooled-scratch recoveries in the server log (bursts = lines < 1 s apart, about one prompt chunk):
  RC1: 0 lines in 0 bursts, max 0 per burst
  RX: 0 lines in 0 bursts, max 0 per burst
  RC2: 0 lines in 0 bursts, max 0 per burst

Lever counters (whole arm):
  RC1: sync_diet {'prompt_sync_diet_chunks': 46, 'prompt_sync_diet_layer_fences': 2320, 'prompt_sync_diet_pool_allocations': 206, 'prompt_sync_diet_oom_reuses': 0, 'prompt_sync_diet_pool_kept': 457, 'prompt_sync_diet_staged_uploads': 564, 'prompt_sync_diet_staged_waits': 0, 'prompt_sync_diet_staged_slots': 1, 'prompt_sync_diet_peer_index_joins': 102, 'prompt_sync_diet_peer_moves': 92, 'prompt_sync_diet_host_waits_kept': 0, 'prompt_sync_diet_mirror_allocs': 9, 'prompt_sync_diet_avoided_per_chunk': 1.700000000000001}; fuse_chain {'ffn_layers': 840, 'ffn_slices': 3360, 'ffn_declined': 560, 'half_reused': 840, 'attn_layers': 714, 'attn_declined': 524}; owner_window {'route_read_sm': 1240, 'route_read_sm_verified': 0, 'route_read_sm_mismatches': 0, 'hot_before_cold_groups': 8751, 'x_push_early': 840, 'x_push_early_slices': 3360, 'x_push_early_free': 840, 'x_push_early_declined': 0}
  RX: sync_diet {'prompt_sync_diet_chunks': 62, 'prompt_sync_diet_layer_fences': 2274, 'prompt_sync_diet_pool_allocations': 258, 'prompt_sync_diet_oom_reuses': 0, 'prompt_sync_diet_pool_kept': 147, 'prompt_sync_diet_staged_uploads': 564, 'prompt_sync_diet_staged_waits': 0, 'prompt_sync_diet_staged_slots': 1, 'prompt_sync_diet_peer_index_joins': 102, 'prompt_sync_diet_peer_moves': 92, 'prompt_sync_diet_host_waits_kept': 0, 'prompt_sync_diet_mirror_allocs': 9, 'prompt_sync_diet_avoided_per_chunk': -0.8300000000000001}; fuse_chain {'ffn_layers': 840, 'ffn_slices': 3360, 'ffn_declined': 560, 'half_reused': 840, 'attn_layers': 714, 'attn_declined': 524}; owner_window {'route_read_sm': 1240, 'route_read_sm_verified': 0, 'route_read_sm_mismatches': 0, 'hot_before_cold_groups': 8397, 'x_push_early': 840, 'x_push_early_slices': 3360, 'x_push_early_free': 840, 'x_push_early_declined': 0}
  RC2: sync_diet {'prompt_sync_diet_chunks': 46, 'prompt_sync_diet_layer_fences': 2314, 'prompt_sync_diet_pool_allocations': 171, 'prompt_sync_diet_oom_reuses': 0, 'prompt_sync_diet_pool_kept': 201, 'prompt_sync_diet_staged_uploads': 564, 'prompt_sync_diet_staged_waits': 0, 'prompt_sync_diet_staged_slots': 1, 'prompt_sync_diet_peer_index_joins': 102, 'prompt_sync_diet_peer_moves': 92, 'prompt_sync_diet_host_waits_kept': 0, 'prompt_sync_diet_mirror_allocs': 9, 'prompt_sync_diet_avoided_per_chunk': 1.700000000000001}; fuse_chain {'ffn_layers': 840, 'ffn_slices': 3360, 'ffn_declined': 560, 'half_reused': 840, 'attn_layers': 714, 'attn_declined': 524}; owner_window {'route_read_sm': 1240, 'route_read_sm_verified': 0, 'route_read_sm_mismatches': 0, 'hot_before_cold_groups': 8724, 'x_push_early': 840, 'x_push_early_slices': 3360, 'x_push_early_free': 840, 'x_push_early_declined': 0}

Each X arm against its two neighbouring controls (verdict rule in the plan: faster than BOTH, outside ~1 %):
