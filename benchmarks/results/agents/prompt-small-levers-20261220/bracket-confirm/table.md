| Arm | 60k TTFT s | 196k TTFT s | 505k TTFT s | 60k / 196k prefill tok/s | hashes vs C1 | hashes vs cmp-1214 | planning | scratch recoveries prompts / arm | errors.oom_retries prompts / arm | min free VRAM MiB (timed) |
|---|---:|---:|---:|---:|---|---|---|---:|---:|---|
| C1 | 3.95 | 12.49 | — | 15,232 / 15,667 | equal | equal | — | ? / 0 | -3 / 0 | {'1': 610, '2': 826} |
| X1 | 3.94 | 12.26 | — | 15,294 / 15,960 | equal | equal | — | ? / 0 | -1 / 0 | {'1': 722, '2': 824} |
| C2 | 4.02 | 12.50 | — | 14,976 / 15,657 | equal | equal | — | ? / 0 | -1 / 0 | {'1': 800, '2': 866} |
| X2 | 3.78 | 12.18 | — | 15,919 / 16,073 | equal | equal | — | ? / 1 | -1 / 1 | {'1': 572, '2': 740} |
| C3 | 4.02 | 12.41 | — | 14,985 / 15,767 | equal | equal | — | ? / 0 | -1 / 0 | {'1': 996, '2': 1132} |

Per prompt:
  C1 seed 602041 tokens 60050 ttft 4.069 content 3fc17bbcefdd reasoning 8c669b5d8170
  C1 seed 602042 tokens 195738 ttft 12.575 content 0875c8c13364 reasoning e3f6adc30492
  C1 seed 5817 tokens 60165 ttft 3.830 content c9381c90daa7 reasoning c328fff838c2
  C1 seed 5818 tokens 195668 ttft 12.409 content 9cd7e4e2545f reasoning 00bf28f57af8
  X1 seed 602041 tokens 60050 ttft 4.127 content 3fc17bbcefdd reasoning 8c669b5d8170
  X1 seed 602042 tokens 195738 ttft 12.397 content 0875c8c13364 reasoning e3f6adc30492
  X1 seed 5817 tokens 60165 ttft 3.752 content c9381c90daa7 reasoning c328fff838c2
  X1 seed 5818 tokens 195668 ttft 12.130 content 9cd7e4e2545f reasoning 00bf28f57af8
  C2 seed 602041 tokens 60050 ttft 4.206 content 3fc17bbcefdd reasoning 8c669b5d8170
  C2 seed 602042 tokens 195738 ttft 12.596 content 0875c8c13364 reasoning e3f6adc30492
  C2 seed 5817 tokens 60165 ttft 3.838 content c9381c90daa7 reasoning c328fff838c2
  C2 seed 5818 tokens 195668 ttft 12.404 content 9cd7e4e2545f reasoning 00bf28f57af8
  X2 seed 602041 tokens 60050 ttft 3.788 content 3fc17bbcefdd reasoning 8c669b5d8170
  X2 seed 602042 tokens 195738 ttft 12.206 content 0875c8c13364 reasoning e3f6adc30492
  X2 seed 5817 tokens 60165 ttft 3.763 content c9381c90daa7 reasoning c328fff838c2
  X2 seed 5818 tokens 195668 ttft 12.145 content 9cd7e4e2545f reasoning 00bf28f57af8
  C3 seed 602041 tokens 60050 ttft 4.214 content 3fc17bbcefdd reasoning 8c669b5d8170
  C3 seed 602042 tokens 195738 ttft 12.488 content 0875c8c13364 reasoning e3f6adc30492
  C3 seed 5817 tokens 60165 ttft 3.827 content c9381c90daa7 reasoning c328fff838c2
  C3 seed 5818 tokens 195668 ttft 12.338 content 9cd7e4e2545f reasoning 00bf28f57af8

Pooled-scratch recoveries in the server log (bursts = lines < 1 s apart, about one prompt chunk):
  C1: 0 lines in 0 bursts, max 0 per burst
  X1: 0 lines in 0 bursts, max 0 per burst
  C2: 0 lines in 0 bursts, max 0 per burst
  X2: 0 lines in 0 bursts, max 0 per burst
  C3: 0 lines in 0 bursts, max 0 per burst

Lever counters (whole arm):
  C1: prompt_small_levers absent
  X1: prompt_small_levers {'q_epilogue_direct': 1680, 'q_epilogue_declined': 0, 'engram_early_staged': 0, 'engram_early_peer': 0, 'engram_early_finished': 0, 'engram_early_not_ready': 0, 'engram_early_declined': 0}
  C2: prompt_small_levers absent
  X2: prompt_small_levers {'q_epilogue_direct': 1680, 'q_epilogue_declined': 0, 'engram_early_staged': 0, 'engram_early_peer': 0, 'engram_early_finished': 0, 'engram_early_not_ready': 0, 'engram_early_declined': 0}
  C3: prompt_small_levers absent

Each X arm against its two neighbouring controls (verdict rule in the plan: faster than BOTH, outside ~1 %):
  X1 60k 3.94 s: C1 -0.3 %, C2 -2.1 %
  X1 196k 12.26 s: C1 -1.8 %, C2 -1.9 %
  X2 60k 3.78 s: C2 -6.1 %, C3 -6.1 %
  X2 196k 12.18 s: C2 -2.6 %, C3 -1.9 %
