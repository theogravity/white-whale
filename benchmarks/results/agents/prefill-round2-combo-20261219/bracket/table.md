| Arm | 60k TTFT s | 196k TTFT s | 505k TTFT s | hashes vs cmp-1214 | planning | scratch recoveries prompts / arm | errors.oom_retries prompts / arm | min free VRAM MiB (timed) |
|---|---:|---:|---:|---|---|---:|---:|---|
| C1 | 4.60 | 14.33 | — | equal | — | 0 / 0 | 0 / 0 | {'1': 930, '2': 818} |
| XA | 4.13 | 12.97 | 34.57 | equal | — | 0 / 0 | 0 / 0 | {'1': 632, '2': 954} |
| XB | 4.31 | 13.46 | — | equal | — | 0 / 0 | 0 / 0 | {'1': 544, '2': 626} |
| C2 | 4.57 | 14.43 | 40.34 | equal | — | 1 / 1 | 1 / 1 | {'1': 552, '2': 786} |
| XR | 4.60 | 14.61 | — | equal | — | 1 / 1 | 1 / 1 | {'1': 404, '2': 606} |
| XH | 4.45 | 14.10 | — | equal | — | 0 / 0 | 0 / 0 | {'1': 576, '2': 694} |
| C3 | 4.61 | 15.04 | — | equal | — | 2 / 2 | 2 / 2 | {'1': 750, '2': 424} |
| PC | — | — | — | — | 61da3309f2d4 | 0 / 59 | 0 / 59 | {'1': 1692, '2': 1412} |
| PA | — | — | — | — | 61da3309f2d4 | 0 / 275 | 0 / 275 | {'1': 1694, '2': 1536} |
| PB | — | — | — | — | 61da3309f2d4 | 0 / 272 | 0 / 272 | {'1': 1590, '2': 784} |
| PR | — | — | — | — | 61da3309f2d4 | 0 / 326 | 0 / 326 | {'1': 1970, '2': 1568} |
| PH | — | — | — | — | 61da3309f2d4 | 0 / 69 | 0 / 69 | {'1': 1280, '2': 1396} |

Per prompt:
  C1 seed 602041 tokens 60050 ttft 4.661 content 3fc17bbcefdd reasoning 8c669b5d8170
  C1 seed 602042 tokens 195738 ttft 14.417 content 0875c8c13364 reasoning e3f6adc30492
  C1 seed 5817 tokens 60165 ttft 4.541 content c9381c90daa7 reasoning c328fff838c2
  C1 seed 5818 tokens 195668 ttft 14.237 content 9cd7e4e2545f reasoning 00bf28f57af8
  XA seed 602041 tokens 60050 ttft 4.177 content 3fc17bbcefdd reasoning 8c669b5d8170
  XA seed 602042 tokens 195738 ttft 13.032 content 0875c8c13364 reasoning e3f6adc30492
  XA seed 5817 tokens 60165 ttft 4.082 content c9381c90daa7 reasoning c328fff838c2
  XA seed 5818 tokens 195668 ttft 12.912 content 9cd7e4e2545f reasoning 00bf28f57af8
  XA seed 602043 tokens 504976 ttft 34.572 content 46cdedc48ca4 reasoning 21168506aa61
  XB seed 602041 tokens 60050 ttft 4.337 content 3fc17bbcefdd reasoning 8c669b5d8170
  XB seed 602042 tokens 195738 ttft 13.571 content 0875c8c13364 reasoning e3f6adc30492
  XB seed 5817 tokens 60165 ttft 4.286 content c9381c90daa7 reasoning c328fff838c2
  XB seed 5818 tokens 195668 ttft 13.358 content 9cd7e4e2545f reasoning 00bf28f57af8
  C2 seed 602041 tokens 60050 ttft 4.613 content 3fc17bbcefdd reasoning 8c669b5d8170
  C2 seed 602042 tokens 195738 ttft 14.443 content 0875c8c13364 reasoning e3f6adc30492
  C2 seed 5817 tokens 60165 ttft 4.534 content c9381c90daa7 reasoning c328fff838c2
  C2 seed 5818 tokens 195668 ttft 14.408 content 9cd7e4e2545f reasoning 00bf28f57af8
  C2 seed 602043 tokens 504976 ttft 40.343 content 46cdedc48ca4 reasoning 21168506aa61
  XR seed 602041 tokens 60050 ttft 4.602 content 3fc17bbcefdd reasoning 8c669b5d8170
  XR seed 602042 tokens 195738 ttft 14.506 content 0875c8c13364 reasoning e3f6adc30492
  XR seed 5817 tokens 60165 ttft 4.593 content c9381c90daa7 reasoning c328fff838c2
  XR seed 5818 tokens 195668 ttft 14.716 content 9cd7e4e2545f reasoning 00bf28f57af8
  XH seed 602041 tokens 60050 ttft 4.486 content 3fc17bbcefdd reasoning 8c669b5d8170
  XH seed 602042 tokens 195738 ttft 14.195 content 0875c8c13364 reasoning e3f6adc30492
  XH seed 5817 tokens 60165 ttft 4.421 content c9381c90daa7 reasoning c328fff838c2
  XH seed 5818 tokens 195668 ttft 14.006 content 9cd7e4e2545f reasoning 00bf28f57af8
  C3 seed 602041 tokens 60050 ttft 4.618 content 3fc17bbcefdd reasoning 8c669b5d8170
  C3 seed 602042 tokens 195738 ttft 14.553 content 0875c8c13364 reasoning e3f6adc30492
  C3 seed 5817 tokens 60165 ttft 4.610 content c9381c90daa7 reasoning c328fff838c2
  C3 seed 5818 tokens 195668 ttft 15.528 content 9cd7e4e2545f reasoning 00bf28f57af8

Pooled-scratch recoveries in the server log (bursts = lines < 1 s apart, about one prompt chunk):
  C1: 0 lines in 0 bursts, max 0 per burst
  XA: 1 lines in 1 bursts, max 1 per burst
  XB: 1 lines in 1 bursts, max 1 per burst
  C2: 0 lines in 0 bursts, max 0 per burst
  XR: 4 lines in 1 bursts, max 4 per burst
  XH: 0 lines in 0 bursts, max 0 per burst
  C3: 0 lines in 0 bursts, max 0 per burst
  PC: 45 lines in 12 bursts, max 6 per burst
  PA: 264 lines in 13 bursts, max 25 per burst
  PB: 264 lines in 11 bursts, max 46 per burst
  PR: 318 lines in 17 bursts, max 65 per burst
  PH: 48 lines in 15 bursts, max 6 per burst

Lever counters (whole arm):
  C1: sync_diet absent; fuse_chain absent; owner_window absent
  XA: sync_diet {'prompt_sync_diet_chunks': 89, 'prompt_sync_diet_layer_fences': 4181, 'prompt_sync_diet_pool_allocations': 1189, 'prompt_sync_diet_staged_uploads': 1086, 'prompt_sync_diet_staged_waits': 0, 'prompt_sync_diet_staged_slots': 1, 'prompt_sync_diet_peer_index_joins': 222, 'prompt_sync_diet_peer_moves': 178, 'prompt_sync_diet_host_waits_kept': 0, 'prompt_sync_diet_mirror_allocs': 15, 'prompt_sync_diet_avoided_per_chunk': 2.0900000000000016}; fuse_chain {'ffn_layers': 1660, 'ffn_slices': 6640, 'ffn_declined': 780, 'half_reused': 1660, 'attn_layers': 1428, 'attn_declined': 712}; owner_window {'route_read_sm': 2240, 'route_read_sm_verified': 0, 'route_read_sm_mismatches': 0, 'hot_before_cold_groups': 16388}
  XB: sync_diet {'prompt_sync_diet_chunks': 46, 'prompt_sync_diet_layer_fences': 2271, 'prompt_sync_diet_pool_allocations': 803, 'prompt_sync_diet_staged_uploads': 564, 'prompt_sync_diet_staged_waits': 0, 'prompt_sync_diet_staged_slots': 1, 'prompt_sync_diet_peer_index_joins': 102, 'prompt_sync_diet_peer_moves': 92, 'prompt_sync_diet_host_waits_kept': 0, 'prompt_sync_diet_mirror_allocs': 9, 'prompt_sync_diet_avoided_per_chunk': 1.700000000000001}; fuse_chain {'ffn_layers': 840, 'ffn_slices': 3360, 'ffn_declined': 560, 'half_reused': 840, 'attn_layers': 714, 'attn_declined': 524}; owner_window absent
  C2: sync_diet absent; fuse_chain absent; owner_window absent
  XR: sync_diet absent; fuse_chain absent; owner_window {'route_read_sm': 1240, 'route_read_sm_verified': 0, 'route_read_sm_mismatches': 0, 'hot_before_cold_groups': 0}
  XH: sync_diet absent; fuse_chain absent; owner_window {'route_read_sm': 0, 'route_read_sm_verified': 0, 'route_read_sm_mismatches': 0, 'hot_before_cold_groups': 9280}
  C3: sync_diet absent; fuse_chain absent; owner_window absent
  PC: sync_diet absent; fuse_chain absent; owner_window absent
  PA: sync_diet {'prompt_sync_diet_chunks': 69, 'prompt_sync_diet_layer_fences': 3512, 'prompt_sync_diet_pool_allocations': 12769, 'prompt_sync_diet_staged_uploads': 800, 'prompt_sync_diet_staged_waits': 0, 'prompt_sync_diet_staged_slots': 0, 'prompt_sync_diet_peer_index_joins': 108, 'prompt_sync_diet_peer_moves': 138, 'prompt_sync_diet_host_waits_kept': 0, 'prompt_sync_diet_mirror_allocs': 28, 'prompt_sync_diet_avoided_per_chunk': 0.7099999999999991}; fuse_chain {'ffn_layers': 660, 'ffn_slices': 2640, 'ffn_declined': 2100, 'half_reused': 660, 'attn_layers': 612, 'attn_declined': 1872}; owner_window {'route_read_sm': 1520, 'route_read_sm_verified': 0, 'route_read_sm_mismatches': 0, 'hot_before_cold_groups': 9508}
  PB: sync_diet {'prompt_sync_diet_chunks': 69, 'prompt_sync_diet_layer_fences': 3531, 'prompt_sync_diet_pool_allocations': 12303, 'prompt_sync_diet_staged_uploads': 800, 'prompt_sync_diet_staged_waits': 0, 'prompt_sync_diet_staged_slots': 0, 'prompt_sync_diet_peer_index_joins': 108, 'prompt_sync_diet_peer_moves': 138, 'prompt_sync_diet_host_waits_kept': 0, 'prompt_sync_diet_mirror_allocs': 28, 'prompt_sync_diet_avoided_per_chunk': 0.7099999999999991}; fuse_chain {'ffn_layers': 660, 'ffn_slices': 2640, 'ffn_declined': 2100, 'half_reused': 660, 'attn_layers': 612, 'attn_declined': 1872}; owner_window absent
  PR: sync_diet absent; fuse_chain absent; owner_window {'route_read_sm': 1720, 'route_read_sm_verified': 1720, 'route_read_sm_mismatches': 0, 'hot_before_cold_groups': 0}
  PH: sync_diet absent; fuse_chain absent; owner_window {'route_read_sm': 0, 'route_read_sm_verified': 0, 'route_read_sm_mismatches': 0, 'hot_before_cold_groups': 12105}

Each X arm against its two neighbouring controls (verdict rule in the plan: faster than BOTH, outside ~1 %):
  XA 60k 4.13 s: C1 -10.2 %, C2 -9.7 %
  XA 196k 12.97 s: C1 -9.5 %, C2 -10.1 %
  XA 505k 34.57 s: C2 -14.3 %
  XB 60k 4.31 s: C1 -6.3 %, C2 -5.7 %
  XB 196k 13.46 s: C1 -6.0 %, C2 -6.7 %
  XR 60k 4.60 s: C2 +0.5 %, C3 -0.4 %
  XR 196k 14.61 s: C2 +1.3 %, C3 -2.9 %
  XH 60k 4.45 s: C2 -2.6 %, C3 -3.5 %
  XH 196k 14.10 s: C2 -2.2 %, C3 -6.2 %
