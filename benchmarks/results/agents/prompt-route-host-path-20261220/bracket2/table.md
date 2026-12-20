| Arm | 60k TTFT s | 196k TTFT s | 505k TTFT s | hashes vs C1 | hashes vs cmp-1214 | planning | scratch recoveries prompts / arm | errors.oom_retries prompts / arm | min free VRAM MiB (timed) |
|---|---:|---:|---:|---|---|---|---:|---:|---|
| C1 | 4.07 | 12.76 | — | equal | equal | — | ? / 1 | 0 / 1 | {'1': 784, '2': 774} |
| X2 | 4.10 | 12.76 | 33.91 | equal | equal | — | ? / 0 | 0 / 0 | {'1': 528, '2': 868} |
| C2 | 4.08 | 12.77 | 34.00 | equal | equal | — | ? / 0 | 0 / 0 | {'1': 680, '2': 1090} |
| PV2 | — | — | — | — | — | 61da3309f2d4 | ? / 277 | -1 / 277 | {'1': 72, '2': 332} |

Per prompt:
  C1 seed 602041 tokens 60050 ttft 4.104 content 3fc17bbcefdd reasoning 8c669b5d8170
  C1 seed 602042 tokens 195738 ttft 12.865 content 0875c8c13364 reasoning e3f6adc30492
  C1 seed 5817 tokens 60165 ttft 4.029 content c9381c90daa7 reasoning c328fff838c2
  C1 seed 5818 tokens 195668 ttft 12.648 content 9cd7e4e2545f reasoning 00bf28f57af8
  X2 seed 602041 tokens 60050 ttft 4.089 content 3fc17bbcefdd reasoning 8c669b5d8170
  X2 seed 602042 tokens 195738 ttft 12.802 content 0875c8c13364 reasoning e3f6adc30492
  X2 seed 5817 tokens 60165 ttft 4.103 content c9381c90daa7 reasoning c328fff838c2
  X2 seed 5818 tokens 195668 ttft 12.721 content 9cd7e4e2545f reasoning 00bf28f57af8
  X2 seed 602043 tokens 504976 ttft 33.914 content 46cdedc48ca4 reasoning 21168506aa61
  C2 seed 602041 tokens 60050 ttft 4.118 content 3fc17bbcefdd reasoning 8c669b5d8170
  C2 seed 602042 tokens 195738 ttft 12.903 content 0875c8c13364 reasoning e3f6adc30492
  C2 seed 5817 tokens 60165 ttft 4.041 content c9381c90daa7 reasoning c328fff838c2
  C2 seed 5818 tokens 195668 ttft 12.639 content 9cd7e4e2545f reasoning 00bf28f57af8
  C2 seed 602043 tokens 504976 ttft 34.005 content 46cdedc48ca4 reasoning 21168506aa61

Pooled-scratch recoveries in the server log (bursts = lines < 1 s apart, about one prompt chunk):
  C1: 0 lines in 0 bursts, max 0 per burst
  X2: 0 lines in 0 bursts, max 0 per burst
  C2: 0 lines in 0 bursts, max 0 per burst
  PV2: 265 lines in 14 bursts, max 25 per burst

Lever counters (whole arm):
  C1: sync_diet {'prompt_sync_diet_chunks': 46, 'prompt_sync_diet_layer_fences': 2292, 'prompt_sync_diet_pool_allocations': 765, 'prompt_sync_diet_staged_uploads': 564, 'prompt_sync_diet_staged_waits': 0, 'prompt_sync_diet_staged_slots': 1, 'prompt_sync_diet_peer_index_joins': 102, 'prompt_sync_diet_peer_moves': 92, 'prompt_sync_diet_host_waits_kept': 0, 'prompt_sync_diet_mirror_allocs': 9, 'prompt_sync_diet_avoided_per_chunk': 1.700000000000001}; fuse_chain {'ffn_layers': 840, 'ffn_slices': 3360, 'ffn_declined': 560, 'half_reused': 840, 'attn_layers': 714, 'attn_declined': 524}; owner_window {'route_read_sm': 1240, 'route_read_sm_verified': 0, 'route_read_sm_mismatches': 0, 'hot_before_cold_groups': 8615, 'x_push_early': 840, 'x_push_early_slices': 3360, 'x_push_early_free': 840, 'x_push_early_declined': 0, 'route_split': 0, 'route_split_verified': 0, 'route_split_mismatches': 0}
  X2: sync_diet {'prompt_sync_diet_chunks': 89, 'prompt_sync_diet_layer_fences': 4203, 'prompt_sync_diet_pool_allocations': 1180, 'prompt_sync_diet_staged_uploads': 1086, 'prompt_sync_diet_staged_waits': 0, 'prompt_sync_diet_staged_slots': 1, 'prompt_sync_diet_peer_index_joins': 222, 'prompt_sync_diet_peer_moves': 178, 'prompt_sync_diet_host_waits_kept': 0, 'prompt_sync_diet_mirror_allocs': 15, 'prompt_sync_diet_avoided_per_chunk': 2.0900000000000016}; fuse_chain {'ffn_layers': 1660, 'ffn_slices': 6640, 'ffn_declined': 780, 'half_reused': 1660, 'attn_layers': 1428, 'attn_declined': 712}; owner_window {'route_read_sm': 2240, 'route_read_sm_verified': 0, 'route_read_sm_mismatches': 0, 'hot_before_cold_groups': 16555, 'x_push_early': 1660, 'x_push_early_slices': 6640, 'x_push_early_free': 1660, 'x_push_early_declined': 0, 'route_split': 2240, 'route_split_verified': 0, 'route_split_mismatches': 0}
  C2: sync_diet {'prompt_sync_diet_chunks': 89, 'prompt_sync_diet_layer_fences': 4195, 'prompt_sync_diet_pool_allocations': 1104, 'prompt_sync_diet_staged_uploads': 1086, 'prompt_sync_diet_staged_waits': 0, 'prompt_sync_diet_staged_slots': 1, 'prompt_sync_diet_peer_index_joins': 222, 'prompt_sync_diet_peer_moves': 178, 'prompt_sync_diet_host_waits_kept': 0, 'prompt_sync_diet_mirror_allocs': 15, 'prompt_sync_diet_avoided_per_chunk': 2.0900000000000016}; fuse_chain {'ffn_layers': 1660, 'ffn_slices': 6640, 'ffn_declined': 780, 'half_reused': 1660, 'attn_layers': 1428, 'attn_declined': 712}; owner_window {'route_read_sm': 2240, 'route_read_sm_verified': 0, 'route_read_sm_mismatches': 0, 'hot_before_cold_groups': 16272, 'x_push_early': 1660, 'x_push_early_slices': 6640, 'x_push_early_free': 1660, 'x_push_early_declined': 0, 'route_split': 0, 'route_split_verified': 0, 'route_split_mismatches': 0}
  PV2: sync_diet {'prompt_sync_diet_chunks': 69, 'prompt_sync_diet_layer_fences': 3483, 'prompt_sync_diet_pool_allocations': 12211, 'prompt_sync_diet_staged_uploads': 800, 'prompt_sync_diet_staged_waits': 0, 'prompt_sync_diet_staged_slots': 0, 'prompt_sync_diet_peer_index_joins': 108, 'prompt_sync_diet_peer_moves': 138, 'prompt_sync_diet_host_waits_kept': 0, 'prompt_sync_diet_mirror_allocs': 27, 'prompt_sync_diet_avoided_per_chunk': 0.7099999999999991}; fuse_chain {'ffn_layers': 660, 'ffn_slices': 2640, 'ffn_declined': 2100, 'half_reused': 660, 'attn_layers': 612, 'attn_declined': 1872}; owner_window {'route_read_sm': 1520, 'route_read_sm_verified': 0, 'route_read_sm_mismatches': 0, 'hot_before_cold_groups': 9569, 'x_push_early': 660, 'x_push_early_slices': 2640, 'x_push_early_free': 655, 'x_push_early_declined': 0, 'route_split': 1520, 'route_split_verified': 1520, 'route_split_mismatches': 0}

Each X arm against its two neighbouring controls (verdict rule in the plan: faster than BOTH, outside ~1 %):
  X2 60k 4.10 s: C1 +0.7 %, C2 +0.4 %
  X2 196k 12.76 s: C1 +0.0 %, C2 -0.1 %
  X2 505k 33.91 s: C2 -0.3 %
