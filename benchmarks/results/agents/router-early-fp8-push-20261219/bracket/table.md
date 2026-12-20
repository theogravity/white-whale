| Arm | 60k TTFT s | 196k TTFT s | 505k TTFT s | hashes vs C1 | hashes vs cmp-1214 | planning | scratch recoveries prompts / arm | errors.oom_retries prompts / arm | min free VRAM MiB (timed) |
|---|---:|---:|---:|---|---|---|---:|---:|---|
| C1 | 4.13 | 12.93 | — | equal | equal | — | ? / 0 | -1 / 0 | {'1': 852, '2': 1080} |
| XS2 | 4.11 | 12.74 | 34.10 | equal | equal | — | ? / 0 | 0 / 0 | {'1': 586, '2': 1086} |
| XS1 | 4.11 | 12.97 | — | equal | equal | — | ? / 0 | 0 / 0 | {'1': 732, '2': 1344} |
| C2 | 4.12 | 12.97 | 34.82 | equal | equal | — | ? / 1 | -1 / 1 | {'1': 318, '2': 680} |
| P2 | — | — | — | — | — | 61da3309f2d4 | ? / 276 | 0 / 276 | {'1': 40, '2': 142} |

Per prompt:
  C1 seed 602041 tokens 60050 ttft 4.192 content 3fc17bbcefdd reasoning 8c669b5d8170
  C1 seed 602042 tokens 195738 ttft 13.007 content 0875c8c13364 reasoning e3f6adc30492
  C1 seed 5817 tokens 60165 ttft 4.068 content c9381c90daa7 reasoning c328fff838c2
  C1 seed 5818 tokens 195668 ttft 12.860 content 9cd7e4e2545f reasoning 00bf28f57af8
  XS2 seed 602041 tokens 60050 ttft 4.157 content 3fc17bbcefdd reasoning 8c669b5d8170
  XS2 seed 602042 tokens 195738 ttft 12.805 content 0875c8c13364 reasoning e3f6adc30492
  XS2 seed 5817 tokens 60165 ttft 4.073 content c9381c90daa7 reasoning c328fff838c2
  XS2 seed 5818 tokens 195668 ttft 12.675 content 9cd7e4e2545f reasoning 00bf28f57af8
  XS2 seed 602043 tokens 504976 ttft 34.097 content 46cdedc48ca4 reasoning 21168506aa61
  XS1 seed 602041 tokens 60050 ttft 4.152 content 3fc17bbcefdd reasoning 8c669b5d8170
  XS1 seed 602042 tokens 195738 ttft 13.018 content 0875c8c13364 reasoning e3f6adc30492
  XS1 seed 5817 tokens 60165 ttft 4.077 content c9381c90daa7 reasoning c328fff838c2
  XS1 seed 5818 tokens 195668 ttft 12.930 content 9cd7e4e2545f reasoning 00bf28f57af8
  C2 seed 602041 tokens 60050 ttft 4.165 content 3fc17bbcefdd reasoning 8c669b5d8170
  C2 seed 602042 tokens 195738 ttft 13.012 content 0875c8c13364 reasoning e3f6adc30492
  C2 seed 5817 tokens 60165 ttft 4.067 content c9381c90daa7 reasoning c328fff838c2
  C2 seed 5818 tokens 195668 ttft 12.937 content 9cd7e4e2545f reasoning 00bf28f57af8
  C2 seed 602043 tokens 504976 ttft 34.821 content 46cdedc48ca4 reasoning 21168506aa61

Pooled-scratch recoveries in the server log (bursts = lines < 1 s apart, about one prompt chunk):
  C1: 1 lines in 1 bursts, max 1 per burst
  XS2: 0 lines in 0 bursts, max 0 per burst
  XS1: 0 lines in 0 bursts, max 0 per burst
  C2: 1 lines in 1 bursts, max 1 per burst
  P2: 263 lines in 12 bursts, max 26 per burst

Lever counters (whole arm):
  C1: sync_diet {'prompt_sync_diet_chunks': 46, 'prompt_sync_diet_layer_fences': 2261, 'prompt_sync_diet_pool_allocations': 762, 'prompt_sync_diet_staged_uploads': 564, 'prompt_sync_diet_staged_waits': 0, 'prompt_sync_diet_staged_slots': 1, 'prompt_sync_diet_peer_index_joins': 102, 'prompt_sync_diet_peer_moves': 92, 'prompt_sync_diet_host_waits_kept': 0, 'prompt_sync_diet_mirror_allocs': 9, 'prompt_sync_diet_avoided_per_chunk': 1.700000000000001}; fuse_chain {'ffn_layers': 840, 'ffn_slices': 3360, 'ffn_declined': 560, 'half_reused': 840, 'attn_layers': 714, 'attn_declined': 524}; owner_window {'route_read_sm': 1240, 'route_read_sm_verified': 0, 'route_read_sm_mismatches': 0, 'hot_before_cold_groups': 8720, 'x_push_early': 0, 'x_push_early_slices': 0, 'x_push_early_free': 0, 'x_push_early_declined': 0}
  XS2: sync_diet {'prompt_sync_diet_chunks': 89, 'prompt_sync_diet_layer_fences': 4153, 'prompt_sync_diet_pool_allocations': 1244, 'prompt_sync_diet_staged_uploads': 1086, 'prompt_sync_diet_staged_waits': 0, 'prompt_sync_diet_staged_slots': 1, 'prompt_sync_diet_peer_index_joins': 222, 'prompt_sync_diet_peer_moves': 178, 'prompt_sync_diet_host_waits_kept': 0, 'prompt_sync_diet_mirror_allocs': 15, 'prompt_sync_diet_avoided_per_chunk': 2.0900000000000016}; fuse_chain {'ffn_layers': 1660, 'ffn_slices': 6640, 'ffn_declined': 780, 'half_reused': 1660, 'attn_layers': 1428, 'attn_declined': 712}; owner_window {'route_read_sm': 2240, 'route_read_sm_verified': 0, 'route_read_sm_mismatches': 0, 'hot_before_cold_groups': 16285, 'x_push_early': 1660, 'x_push_early_slices': 6640, 'x_push_early_free': 1660, 'x_push_early_declined': 0}
  XS1: sync_diet {'prompt_sync_diet_chunks': 46, 'prompt_sync_diet_layer_fences': 2284, 'prompt_sync_diet_pool_allocations': 789, 'prompt_sync_diet_staged_uploads': 564, 'prompt_sync_diet_staged_waits': 0, 'prompt_sync_diet_staged_slots': 1, 'prompt_sync_diet_peer_index_joins': 102, 'prompt_sync_diet_peer_moves': 92, 'prompt_sync_diet_host_waits_kept': 0, 'prompt_sync_diet_mirror_allocs': 9, 'prompt_sync_diet_avoided_per_chunk': 1.700000000000001}; fuse_chain {'ffn_layers': 840, 'ffn_slices': 3360, 'ffn_declined': 560, 'half_reused': 840, 'attn_layers': 714, 'attn_declined': 524}; owner_window {'route_read_sm': 1240, 'route_read_sm_verified': 0, 'route_read_sm_mismatches': 0, 'hot_before_cold_groups': 8732, 'x_push_early': 840, 'x_push_early_slices': 3360, 'x_push_early_free': 0, 'x_push_early_declined': 0}
  C2: sync_diet {'prompt_sync_diet_chunks': 89, 'prompt_sync_diet_layer_fences': 4227, 'prompt_sync_diet_pool_allocations': 1187, 'prompt_sync_diet_staged_uploads': 1086, 'prompt_sync_diet_staged_waits': 0, 'prompt_sync_diet_staged_slots': 1, 'prompt_sync_diet_peer_index_joins': 222, 'prompt_sync_diet_peer_moves': 178, 'prompt_sync_diet_host_waits_kept': 0, 'prompt_sync_diet_mirror_allocs': 15, 'prompt_sync_diet_avoided_per_chunk': 2.0900000000000016}; fuse_chain {'ffn_layers': 1660, 'ffn_slices': 6640, 'ffn_declined': 780, 'half_reused': 1660, 'attn_layers': 1428, 'attn_declined': 712}; owner_window {'route_read_sm': 2240, 'route_read_sm_verified': 0, 'route_read_sm_mismatches': 0, 'hot_before_cold_groups': 16070, 'x_push_early': 0, 'x_push_early_slices': 0, 'x_push_early_free': 0, 'x_push_early_declined': 0}
  P2: sync_diet {'prompt_sync_diet_chunks': 69, 'prompt_sync_diet_layer_fences': 3449, 'prompt_sync_diet_pool_allocations': 12974, 'prompt_sync_diet_staged_uploads': 800, 'prompt_sync_diet_staged_waits': 0, 'prompt_sync_diet_staged_slots': 0, 'prompt_sync_diet_peer_index_joins': 108, 'prompt_sync_diet_peer_moves': 138, 'prompt_sync_diet_host_waits_kept': 0, 'prompt_sync_diet_mirror_allocs': 29, 'prompt_sync_diet_avoided_per_chunk': 0.7099999999999991}; fuse_chain {'ffn_layers': 660, 'ffn_slices': 2640, 'ffn_declined': 2100, 'half_reused': 660, 'attn_layers': 612, 'attn_declined': 1872}; owner_window {'route_read_sm': 1520, 'route_read_sm_verified': 0, 'route_read_sm_mismatches': 0, 'hot_before_cold_groups': 9575, 'x_push_early': 660, 'x_push_early_slices': 2640, 'x_push_early_free': 655, 'x_push_early_declined': 0}

Each X arm against its two neighbouring controls (verdict rule in the plan: faster than BOTH, outside ~1 %):
  XS2 60k 4.11 s: C1 -0.4 %, C2 -0.0 %
  XS2 196k 12.74 s: C1 -1.5 %, C2 -1.8 %
  XS2 505k 34.10 s: C2 -2.1 %
  XS1 60k 4.11 s: C1 -0.4 %, C2 -0.0 %
  XS1 196k 12.97 s: C1 +0.3 %, C2 -0.0 %
