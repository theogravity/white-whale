| Arm | 60k TTFT s | 196k TTFT s | 505k TTFT s | hashes vs C1 | hashes vs cmp-1214 | planning | scratch recoveries prompts / arm | errors.oom_retries prompts / arm | min free VRAM MiB (timed) |
|---|---:|---:|---:|---|---|---|---:|---:|---|
| C1 | 4.11 | 12.78 | — | equal | equal | — | ? / 0 | 0 / 0 | {'1': 586, '2': 762} |
| X | 4.08 | 12.75 | 34.33 | equal | equal | — | ? / 1 | -2 / 1 | {'1': 206, '2': 882} |
| C2 | 4.09 | 12.77 | 34.19 | equal | equal | — | ? / 0 | 0 / 0 | {'1': 886, '2': 250} |
| PV | — | — | — | — | — | 61da3309f2d4 | ? / 275 | -1 / 275 | {'1': 66, '2': 576} |

Per prompt:
  C1 seed 602041 tokens 60050 ttft 4.156 content 3fc17bbcefdd reasoning 8c669b5d8170
  C1 seed 602042 tokens 195738 ttft 12.846 content 0875c8c13364 reasoning e3f6adc30492
  C1 seed 5817 tokens 60165 ttft 4.059 content c9381c90daa7 reasoning c328fff838c2
  C1 seed 5818 tokens 195668 ttft 12.721 content 9cd7e4e2545f reasoning 00bf28f57af8
  X seed 602041 tokens 60050 ttft 4.127 content 3fc17bbcefdd reasoning 8c669b5d8170
  X seed 602042 tokens 195738 ttft 12.747 content 0875c8c13364 reasoning e3f6adc30492
  X seed 5817 tokens 60165 ttft 4.031 content c9381c90daa7 reasoning c328fff838c2
  X seed 5818 tokens 195668 ttft 12.756 content 9cd7e4e2545f reasoning 00bf28f57af8
  X seed 602043 tokens 504976 ttft 34.326 content 46cdedc48ca4 reasoning 21168506aa61
  C2 seed 602041 tokens 60050 ttft 4.138 content 3fc17bbcefdd reasoning 8c669b5d8170
  C2 seed 602042 tokens 195738 ttft 12.844 content 0875c8c13364 reasoning e3f6adc30492
  C2 seed 5817 tokens 60165 ttft 4.051 content c9381c90daa7 reasoning c328fff838c2
  C2 seed 5818 tokens 195668 ttft 12.694 content 9cd7e4e2545f reasoning 00bf28f57af8
  C2 seed 602043 tokens 504976 ttft 34.192 content 46cdedc48ca4 reasoning 21168506aa61

Pooled-scratch recoveries in the server log (bursts = lines < 1 s apart, about one prompt chunk):
  C1: 0 lines in 0 bursts, max 0 per burst
  X: 2 lines in 1 bursts, max 2 per burst
  C2: 0 lines in 0 bursts, max 0 per burst
  PV: 265 lines in 14 bursts, max 26 per burst

Lever counters (whole arm):
  C1: sync_diet {'prompt_sync_diet_chunks': 46, 'prompt_sync_diet_layer_fences': 2261, 'prompt_sync_diet_pool_allocations': 1042, 'prompt_sync_diet_staged_uploads': 564, 'prompt_sync_diet_staged_waits': 0, 'prompt_sync_diet_staged_slots': 1, 'prompt_sync_diet_peer_index_joins': 102, 'prompt_sync_diet_peer_moves': 92, 'prompt_sync_diet_host_waits_kept': 0, 'prompt_sync_diet_mirror_allocs': 9, 'prompt_sync_diet_avoided_per_chunk': 1.700000000000001}; fuse_chain {'ffn_layers': 840, 'ffn_slices': 3360, 'ffn_declined': 560, 'half_reused': 840, 'attn_layers': 714, 'attn_declined': 524}; owner_window {'route_read_sm': 1240, 'route_read_sm_verified': 0, 'route_read_sm_mismatches': 0, 'hot_before_cold_groups': 8772, 'x_push_early': 840, 'x_push_early_slices': 3360, 'x_push_early_free': 840, 'x_push_early_declined': 0, 'route_split': 0, 'route_split_verified': 0, 'route_split_mismatches': 0}
  X: sync_diet {'prompt_sync_diet_chunks': 89, 'prompt_sync_diet_layer_fences': 4173, 'prompt_sync_diet_pool_allocations': 1362, 'prompt_sync_diet_staged_uploads': 1086, 'prompt_sync_diet_staged_waits': 0, 'prompt_sync_diet_staged_slots': 1, 'prompt_sync_diet_peer_index_joins': 222, 'prompt_sync_diet_peer_moves': 178, 'prompt_sync_diet_host_waits_kept': 0, 'prompt_sync_diet_mirror_allocs': 15, 'prompt_sync_diet_avoided_per_chunk': 2.0900000000000016}; fuse_chain {'ffn_layers': 1660, 'ffn_slices': 6640, 'ffn_declined': 780, 'half_reused': 1660, 'attn_layers': 1428, 'attn_declined': 712}; owner_window {'route_read_sm': 2240, 'route_read_sm_verified': 0, 'route_read_sm_mismatches': 0, 'hot_before_cold_groups': 16265, 'x_push_early': 1660, 'x_push_early_slices': 6640, 'x_push_early_free': 1660, 'x_push_early_declined': 0, 'route_split': 2240, 'route_split_verified': 0, 'route_split_mismatches': 0}
  C2: sync_diet {'prompt_sync_diet_chunks': 89, 'prompt_sync_diet_layer_fences': 4183, 'prompt_sync_diet_pool_allocations': 1227, 'prompt_sync_diet_staged_uploads': 1086, 'prompt_sync_diet_staged_waits': 0, 'prompt_sync_diet_staged_slots': 1, 'prompt_sync_diet_peer_index_joins': 222, 'prompt_sync_diet_peer_moves': 178, 'prompt_sync_diet_host_waits_kept': 0, 'prompt_sync_diet_mirror_allocs': 15, 'prompt_sync_diet_avoided_per_chunk': 2.0900000000000016}; fuse_chain {'ffn_layers': 1660, 'ffn_slices': 6640, 'ffn_declined': 780, 'half_reused': 1660, 'attn_layers': 1428, 'attn_declined': 712}; owner_window {'route_read_sm': 2240, 'route_read_sm_verified': 0, 'route_read_sm_mismatches': 0, 'hot_before_cold_groups': 16257, 'x_push_early': 1660, 'x_push_early_slices': 6640, 'x_push_early_free': 1660, 'x_push_early_declined': 0, 'route_split': 0, 'route_split_verified': 0, 'route_split_mismatches': 0}
  PV: sync_diet {'prompt_sync_diet_chunks': 69, 'prompt_sync_diet_layer_fences': 3491, 'prompt_sync_diet_pool_allocations': 12208, 'prompt_sync_diet_staged_uploads': 800, 'prompt_sync_diet_staged_waits': 0, 'prompt_sync_diet_staged_slots': 0, 'prompt_sync_diet_peer_index_joins': 108, 'prompt_sync_diet_peer_moves': 138, 'prompt_sync_diet_host_waits_kept': 0, 'prompt_sync_diet_mirror_allocs': 28, 'prompt_sync_diet_avoided_per_chunk': 0.7099999999999991}; fuse_chain {'ffn_layers': 660, 'ffn_slices': 2640, 'ffn_declined': 2100, 'half_reused': 660, 'attn_layers': 612, 'attn_declined': 1872}; owner_window {'route_read_sm': 1520, 'route_read_sm_verified': 0, 'route_read_sm_mismatches': 0, 'hot_before_cold_groups': 9539, 'x_push_early': 660, 'x_push_early_slices': 2640, 'x_push_early_free': 655, 'x_push_early_declined': 0, 'route_split': 1520, 'route_split_verified': 1520, 'route_split_mismatches': 0}

Each X arm against its two neighbouring controls (verdict rule in the plan: faster than BOTH, outside ~1 %):
  X 60k 4.08 s: C1 -0.7 %, C2 -0.4 %
  X 196k 12.75 s: C1 -0.2 %, C2 -0.1 %
  X 505k 34.33 s: C2 +0.4 %
