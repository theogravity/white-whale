| Arm | 60k TTFT s | 196k TTFT s | 505k TTFT s | hashes vs C1 | hashes vs cmp-1214 | planning | scratch recoveries prompts / arm | errors.oom_retries prompts / arm | min free VRAM MiB (timed) |
|---|---:|---:|---:|---|---|---|---:|---:|---|
| C1 | 4.02 | 12.69 | — | equal | equal | — | ? / 0 | -1 / 0 | {'1': 780, '2': 820} |
| X | 3.84 | 12.40 | 33.77 | equal | equal | — | ? / 1 | -1 / 1 | {'1': 1010, '2': 592} |
| C2 | 4.02 | 12.65 | 33.89 | equal | equal | — | ? / 0 | -3 / 0 | {'1': 896, '2': 726} |
| PV | — | — | — | — | — | 61da3309f2d4 | ? / 76 | -3 / 76 | {'1': 42, '2': 386} |
| PC | — | — | — | — | — | 61da3309f2d4 | ? / 75 | -3 / 75 | {'1': 34, '2': 306} |

Per prompt:
  C1 seed 602041 tokens 60050 ttft 4.051 content 3fc17bbcefdd reasoning 8c669b5d8170
  C1 seed 602042 tokens 195738 ttft 12.758 content 0875c8c13364 reasoning e3f6adc30492
  C1 seed 5817 tokens 60165 ttft 3.995 content c9381c90daa7 reasoning c328fff838c2
  C1 seed 5818 tokens 195668 ttft 12.616 content 9cd7e4e2545f reasoning 00bf28f57af8
  X seed 602041 tokens 60050 ttft 3.857 content 3fc17bbcefdd reasoning 8c669b5d8170
  X seed 602042 tokens 195738 ttft 12.453 content 0875c8c13364 reasoning e3f6adc30492
  X seed 5817 tokens 60165 ttft 3.828 content c9381c90daa7 reasoning c328fff838c2
  X seed 5818 tokens 195668 ttft 12.350 content 9cd7e4e2545f reasoning 00bf28f57af8
  X seed 602043 tokens 504976 ttft 33.771 content 46cdedc48ca4 reasoning 21168506aa61
  C2 seed 602041 tokens 60050 ttft 4.054 content 3fc17bbcefdd reasoning 8c669b5d8170
  C2 seed 602042 tokens 195738 ttft 12.731 content 0875c8c13364 reasoning e3f6adc30492
  C2 seed 5817 tokens 60165 ttft 3.989 content c9381c90daa7 reasoning c328fff838c2
  C2 seed 5818 tokens 195668 ttft 12.570 content 9cd7e4e2545f reasoning 00bf28f57af8
  C2 seed 602043 tokens 504976 ttft 33.890 content 46cdedc48ca4 reasoning 21168506aa61

Pooled-scratch recoveries in the server log (bursts = lines < 1 s apart, about one prompt chunk):
  C1: 0 lines in 0 bursts, max 0 per burst
  X: 0 lines in 0 bursts, max 0 per burst
  C2: 0 lines in 0 bursts, max 0 per burst
  PV: 19 lines in 9 bursts, max 3 per burst
  PC: 17 lines in 9 bursts, max 3 per burst

Lever counters (whole arm):
  C1: sync_diet {'prompt_sync_diet_chunks': 48, 'prompt_sync_diet_layer_fences': 2414, 'prompt_sync_diet_pool_allocations': 200, 'prompt_sync_diet_oom_reuses': 0, 'prompt_sync_diet_pool_kept': 462, 'prompt_sync_diet_staged_uploads': 584, 'prompt_sync_diet_staged_waits': 0, 'prompt_sync_diet_staged_slots': 0, 'prompt_sync_diet_peer_index_joins': 102, 'prompt_sync_diet_peer_moves': 96, 'prompt_sync_diet_host_waits_kept': 0, 'prompt_sync_diet_mirror_allocs': 9, 'prompt_sync_diet_avoided_per_chunk': 1.5700000000000003}; fuse_chain {'ffn_layers': 840, 'ffn_slices': 3360, 'ffn_declined': 640, 'half_reused': 840, 'attn_layers': 714, 'attn_declined': 596}; owner_window {'route_read_sm': 1240, 'route_read_sm_verified': 0, 'route_read_sm_mismatches': 0, 'hot_before_cold_groups': 8746, 'x_push_early': 840, 'x_push_early_slices': 3360, 'x_push_early_free': 840, 'x_push_early_declined': 0}
  X: sync_diet {'prompt_sync_diet_chunks': 113, 'prompt_sync_diet_layer_fences': 4324, 'prompt_sync_diet_pool_allocations': 510, 'prompt_sync_diet_oom_reuses': 0, 'prompt_sync_diet_pool_kept': 440, 'prompt_sync_diet_staged_uploads': 1106, 'prompt_sync_diet_staged_waits': 0, 'prompt_sync_diet_staged_slots': 1, 'prompt_sync_diet_peer_index_joins': 222, 'prompt_sync_diet_peer_moves': 182, 'prompt_sync_diet_host_waits_kept': 0, 'prompt_sync_diet_mirror_allocs': 15, 'prompt_sync_diet_avoided_per_chunk': 0.11999999999999922}; fuse_chain {'ffn_layers': 1660, 'ffn_slices': 6640, 'ffn_declined': 860, 'half_reused': 1660, 'attn_layers': 1428, 'attn_declined': 784}; owner_window {'route_read_sm': 2240, 'route_read_sm_verified': 0, 'route_read_sm_mismatches': 0, 'hot_before_cold_groups': 16148, 'x_push_early': 1660, 'x_push_early_slices': 6640, 'x_push_early_free': 1660, 'x_push_early_declined': 0}
  C2: sync_diet {'prompt_sync_diet_chunks': 91, 'prompt_sync_diet_layer_fences': 4322, 'prompt_sync_diet_pool_allocations': 208, 'prompt_sync_diet_oom_reuses': 0, 'prompt_sync_diet_pool_kept': 704, 'prompt_sync_diet_staged_uploads': 1106, 'prompt_sync_diet_staged_waits': 0, 'prompt_sync_diet_staged_slots': 1, 'prompt_sync_diet_peer_index_joins': 222, 'prompt_sync_diet_peer_moves': 182, 'prompt_sync_diet_host_waits_kept': 0, 'prompt_sync_diet_mirror_allocs': 15, 'prompt_sync_diet_avoided_per_chunk': 1.9999999999999982}; fuse_chain {'ffn_layers': 1660, 'ffn_slices': 6640, 'ffn_declined': 860, 'half_reused': 1660, 'attn_layers': 1428, 'attn_declined': 784}; owner_window {'route_read_sm': 2240, 'route_read_sm_verified': 0, 'route_read_sm_mismatches': 0, 'hot_before_cold_groups': 16310, 'x_push_early': 1660, 'x_push_early_slices': 6640, 'x_push_early_free': 1660, 'x_push_early_declined': 0}
  PV: sync_diet {'prompt_sync_diet_chunks': 76, 'prompt_sync_diet_layer_fences': 3546, 'prompt_sync_diet_pool_allocations': 3882, 'prompt_sync_diet_oom_reuses': 15, 'prompt_sync_diet_pool_kept': 1095, 'prompt_sync_diet_staged_uploads': 800, 'prompt_sync_diet_staged_waits': 0, 'prompt_sync_diet_staged_slots': 1, 'prompt_sync_diet_peer_index_joins': 108, 'prompt_sync_diet_peer_moves': 138, 'prompt_sync_diet_host_waits_kept': 0, 'prompt_sync_diet_mirror_allocs': 3, 'prompt_sync_diet_avoided_per_chunk': 0.4599999999999991}; fuse_chain {'ffn_layers': 660, 'ffn_slices': 2640, 'ffn_declined': 2100, 'half_reused': 660, 'attn_layers': 612, 'attn_declined': 1872}; owner_window {'route_read_sm': 1520, 'route_read_sm_verified': 0, 'route_read_sm_mismatches': 0, 'hot_before_cold_groups': 10980, 'x_push_early': 660, 'x_push_early_slices': 2640, 'x_push_early_free': 655, 'x_push_early_declined': 0}
  PC: sync_diet {'prompt_sync_diet_chunks': 69, 'prompt_sync_diet_layer_fences': 3555, 'prompt_sync_diet_pool_allocations': 3878, 'prompt_sync_diet_oom_reuses': 19, 'prompt_sync_diet_pool_kept': 991, 'prompt_sync_diet_staged_uploads': 800, 'prompt_sync_diet_staged_waits': 0, 'prompt_sync_diet_staged_slots': 0, 'prompt_sync_diet_peer_index_joins': 108, 'prompt_sync_diet_peer_moves': 138, 'prompt_sync_diet_host_waits_kept': 0, 'prompt_sync_diet_mirror_allocs': 3, 'prompt_sync_diet_avoided_per_chunk': 0.7099999999999991}; fuse_chain {'ffn_layers': 660, 'ffn_slices': 2640, 'ffn_declined': 2100, 'half_reused': 660, 'attn_layers': 612, 'attn_declined': 1872}; owner_window {'route_read_sm': 1520, 'route_read_sm_verified': 0, 'route_read_sm_mismatches': 0, 'hot_before_cold_groups': 11016, 'x_push_early': 660, 'x_push_early_slices': 2640, 'x_push_early_free': 655, 'x_push_early_declined': 0}

Each X arm against its two neighbouring controls (verdict rule in the plan: faster than BOTH, outside ~1 %):
  X 60k 3.84 s: C1 -4.5 %, C2 -4.5 %
  X 196k 12.40 s: C1 -2.2 %, C2 -2.0 %
  X 505k 33.77 s: C2 -0.4 %
