| Arm | 60k TTFT s | 196k TTFT s | 505k TTFT s | hashes vs cmp-1214 | planning | scratch recoveries prompts / arm | errors.oom_retries prompts / arm | min free VRAM MiB (timed) |
|---|---:|---:|---:|---|---|---:|---:|---|
| C1 | 4.19 | 12.96 | — | equal | — | 1 / 1 | 1 / 1 | {'1': 516, '2': 920} |
| XD | 4.10 | 12.86 | — | equal | 61da3309f2d4 | 0 / 279 | 0 / 279 | {'1': 1100, '2': 934} |
| XS53 | 4.02 | 12.54 | — | equal | — | 0 / 572 | 0 / 572 | {'1': 858, '2': 812} |
| XS56 | 4.03 | 12.71 | — | equal | — | 0 / 581 | 0 / 581 | {'1': 396, '2': 996} |
| C2 | 4.13 | 12.94 | — | equal | — | 0 / 394 | 0 / 394 | {'1': 790, '2': 890} |

Per prompt:
  C1 seed 602041 tokens 60050 ttft 4.152 content 3fc17bbcefdd reasoning 8c669b5d8170
  C1 seed 602042 tokens 195738 ttft 13.054 content 0875c8c13364 reasoning e3f6adc30492
  C1 seed 5817 tokens 60165 ttft 4.222 content c9381c90daa7 reasoning c328fff838c2
  C1 seed 5818 tokens 195668 ttft 12.866 content 9cd7e4e2545f reasoning 00bf28f57af8
  XD seed 602041 tokens 60050 ttft 4.135 content 3fc17bbcefdd reasoning 8c669b5d8170
  XD seed 602042 tokens 195738 ttft 12.919 content 0875c8c13364 reasoning e3f6adc30492
  XD seed 5817 tokens 60165 ttft 4.069 content c9381c90daa7 reasoning c328fff838c2
  XD seed 5818 tokens 195668 ttft 12.810 content 9cd7e4e2545f reasoning 00bf28f57af8
  XS53 seed 602041 tokens 60050 ttft 4.053 content 3fc17bbcefdd reasoning 8c669b5d8170
  XS53 seed 602042 tokens 195738 ttft 12.620 content 0875c8c13364 reasoning 57faa59428c6
  XS53 seed 5817 tokens 60165 ttft 3.987 content c9381c90daa7 reasoning 381050d326d1
  XS53 seed 5818 tokens 195668 ttft 12.457 content 9cd7e4e2545f reasoning 00bf28f57af8
  XS56 seed 602041 tokens 60050 ttft 4.085 content 3fc17bbcefdd reasoning 8c669b5d8170
  XS56 seed 602042 tokens 195738 ttft 12.768 content 0875c8c13364 reasoning 57faa59428c6
  XS56 seed 5817 tokens 60165 ttft 3.972 content c9381c90daa7 reasoning e6bc04f9167b
  XS56 seed 5818 tokens 195668 ttft 12.650 content 9cd7e4e2545f reasoning e480acd2de2d
  C2 seed 602041 tokens 60050 ttft 4.159 content 3fc17bbcefdd reasoning 8c669b5d8170
  C2 seed 602042 tokens 195738 ttft 12.973 content 0875c8c13364 reasoning e3f6adc30492
  C2 seed 5817 tokens 60165 ttft 4.092 content c9381c90daa7 reasoning c328fff838c2
  C2 seed 5818 tokens 195668 ttft 12.900 content 9cd7e4e2545f reasoning 00bf28f57af8

Pooled-scratch recoveries in the server log (bursts = lines < 1 s apart, about one prompt chunk):
  C1: 0 lines in 0 bursts, max 0 per burst
  XD: 267 lines in 13 bursts, max 25 per burst
  XS53: 567 lines in 4 bursts, max 189 per burst
  XS56: 571 lines in 4 bursts, max 193 per burst
  C2: 381 lines in 4 bursts, max 188 per burst

Lever counters (whole arm):
  C1: sync_diet {'prompt_sync_diet_chunks': 46, 'prompt_sync_diet_layer_fences': 2280, 'prompt_sync_diet_pool_allocations': 764, 'prompt_sync_diet_staged_uploads': 564, 'prompt_sync_diet_staged_waits': 0, 'prompt_sync_diet_staged_slots': 1, 'prompt_sync_diet_peer_index_joins': 102, 'prompt_sync_diet_peer_moves': 92, 'prompt_sync_diet_host_waits_kept': 0, 'prompt_sync_diet_mirror_allocs': 9, 'prompt_sync_diet_avoided_per_chunk': 1.700000000000001}; fuse_chain {'ffn_layers': 840, 'ffn_slices': 3360, 'ffn_declined': 560, 'half_reused': 840, 'attn_layers': 714, 'attn_declined': 524}; owner_window {'route_read_sm': 1240, 'route_read_sm_verified': 0, 'route_read_sm_mismatches': 0, 'hot_before_cold_groups': 8754, 'cold_after_x_groups': 0, 'cold_after_x_inert': 0, 'owner_share_layers': 0, 'owner_share_rows': 0, 'owner_share_primary_rows_parity': 0, 'owner_share_primary_rows': 0, 'owner_share_moved_rows': 0, 'owner_share_moved_experts': 0}
  XD: sync_diet {'prompt_sync_diet_chunks': 115, 'prompt_sync_diet_layer_fences': 5758, 'prompt_sync_diet_pool_allocations': 13767, 'prompt_sync_diet_staged_uploads': 1364, 'prompt_sync_diet_staged_waits': 0, 'prompt_sync_diet_staged_slots': 1, 'prompt_sync_diet_peer_index_joins': 210, 'prompt_sync_diet_peer_moves': 230, 'prompt_sync_diet_host_waits_kept': 0, 'prompt_sync_diet_mirror_allocs': 40, 'prompt_sync_diet_avoided_per_chunk': 1.2300000000000004}; fuse_chain {'ffn_layers': 1500, 'ffn_slices': 6000, 'ffn_declined': 2660, 'half_reused': 1500, 'attn_layers': 1326, 'attn_declined': 2396}; owner_window {'route_read_sm': 2760, 'route_read_sm_verified': 0, 'route_read_sm_mismatches': 0, 'hot_before_cold_groups': 18476, 'cold_after_x_groups': 18543, 'cold_after_x_inert': 0, 'owner_share_layers': 0, 'owner_share_rows': 0, 'owner_share_primary_rows_parity': 0, 'owner_share_primary_rows': 0, 'owner_share_moved_rows': 0, 'owner_share_moved_experts': 0}
  XS53: sync_diet {'prompt_sync_diet_chunks': 1032, 'prompt_sync_diet_layer_fences': 44658, 'prompt_sync_diet_pool_allocations': 58807, 'prompt_sync_diet_staged_uploads': 11107, 'prompt_sync_diet_staged_waits': 0, 'prompt_sync_diet_staged_slots': 1, 'prompt_sync_diet_peer_index_joins': 831, 'prompt_sync_diet_peer_moves': 2064, 'prompt_sync_diet_host_waits_kept': 0, 'prompt_sync_diet_mirror_allocs': 86, 'prompt_sync_diet_avoided_per_chunk': -0.75}; fuse_chain {'ffn_layers': 6160, 'ffn_slices': 24640, 'ffn_declined': 30840, 'half_reused': 6160, 'attn_layers': 5253, 'attn_declined': 27833}; owner_window {'route_read_sm': 13360, 'route_read_sm_verified': 0, 'route_read_sm_mismatches': 0, 'hot_before_cold_groups': 80796, 'cold_after_x_groups': 0, 'cold_after_x_inert': 0, 'owner_share_layers': 13360, 'owner_share_rows': 447221760, 'owner_share_primary_rows_parity': 209854602, 'owner_share_primary_rows': 250191612, 'owner_share_moved_rows': 40337010, 'owner_share_moved_experts': 17643}
  XS56: sync_diet {'prompt_sync_diet_chunks': 1032, 'prompt_sync_diet_layer_fences': 44845, 'prompt_sync_diet_pool_allocations': 48650, 'prompt_sync_diet_staged_uploads': 11107, 'prompt_sync_diet_staged_waits': 0, 'prompt_sync_diet_staged_slots': 1, 'prompt_sync_diet_peer_index_joins': 831, 'prompt_sync_diet_peer_moves': 2064, 'prompt_sync_diet_host_waits_kept': 0, 'prompt_sync_diet_mirror_allocs': 86, 'prompt_sync_diet_avoided_per_chunk': -0.75}; fuse_chain {'ffn_layers': 6160, 'ffn_slices': 24640, 'ffn_declined': 30840, 'half_reused': 6160, 'attn_layers': 5253, 'attn_declined': 27833}; owner_window {'route_read_sm': 13360, 'route_read_sm_verified': 0, 'route_read_sm_mismatches': 0, 'hot_before_cold_groups': 81491, 'cold_after_x_groups': 0, 'cold_after_x_inert': 0, 'owner_share_layers': 13360, 'owner_share_rows': 447221760, 'owner_share_primary_rows_parity': 209890930, 'owner_share_primary_rows': 257970744, 'owner_share_moved_rows': 48079814, 'owner_share_moved_experts': 21317}
  C2: sync_diet {'prompt_sync_diet_chunks': 1032, 'prompt_sync_diet_layer_fences': 44198, 'prompt_sync_diet_pool_allocations': 82793, 'prompt_sync_diet_staged_uploads': 11107, 'prompt_sync_diet_staged_waits': 0, 'prompt_sync_diet_staged_slots': 1, 'prompt_sync_diet_peer_index_joins': 831, 'prompt_sync_diet_peer_moves': 2064, 'prompt_sync_diet_host_waits_kept': 0, 'prompt_sync_diet_mirror_allocs': 74, 'prompt_sync_diet_avoided_per_chunk': -0.75}; fuse_chain {'ffn_layers': 6160, 'ffn_slices': 24640, 'ffn_declined': 30840, 'half_reused': 6160, 'attn_layers': 5253, 'attn_declined': 27833}; owner_window {'route_read_sm': 13360, 'route_read_sm_verified': 0, 'route_read_sm_mismatches': 0, 'hot_before_cold_groups': 77996, 'cold_after_x_groups': 0, 'cold_after_x_inert': 0, 'owner_share_layers': 0, 'owner_share_rows': 0, 'owner_share_primary_rows_parity': 0, 'owner_share_primary_rows': 0, 'owner_share_moved_rows': 0, 'owner_share_moved_experts': 0}

Owner share (WW_PROMPT_OWNER_SHARE): primary row share by the parity rule -> after the placement:
  XS53: 0.4692 -> 0.5594
  XS56: 0.4693 -> 0.5768

Quality (GSM8K-200, HumanEval-164 per item against N2 of session cmp-1214 and the in-session control; known flips [('gsm8k', 100), ('humaneval', 32)] excluded from 'outside_known'):
  XS53: {"score": {"gsm8k": [198, 200], "humaneval": [161, 164]}, "vs_N2": {"differ": [], "outside_known": []}, "vs_C2": {"differ": [], "outside_known": []}, "needles": {"100k": "4/5", "400k": "5/5", "100k-2k": "5/5"}}
  XS56: {"score": {"gsm8k": [198, 200], "humaneval": [161, 164]}, "vs_N2": {"differ": [], "outside_known": []}, "vs_C2": {"differ": [], "outside_known": []}, "needles": {"100k": "5/5", "400k": "5/5", "100k-2k": "5/5"}}
  C2: {"score": {"gsm8k": [198, 200], "humaneval": [161, 164]}, "vs_N2": {"differ": [], "outside_known": []}, "needles": {"100k": "4/5", "400k": "5/5", "100k-2k": "4/5"}}

Each X arm against its two neighbouring controls (verdict rule in the plan: faster than BOTH, outside ~1 %):
  XD 60k 4.10 s: C1 -2.0 %, C2 -0.6 %
  XD 196k 12.86 s: C1 -0.7 %, C2 -0.6 %
  XS53 60k 4.02 s: C1 -4.0 %, C2 -2.6 %
  XS53 196k 12.54 s: C1 -3.3 %, C2 -3.1 %
  XS56 60k 4.03 s: C1 -3.8 %, C2 -2.4 %
  XS56 196k 12.71 s: C1 -1.9 %, C2 -1.8 %
