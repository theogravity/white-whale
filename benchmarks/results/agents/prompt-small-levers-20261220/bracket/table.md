| Arm | 60k TTFT s | 196k TTFT s | 505k TTFT s | 60k / 196k prefill tok/s | hashes vs C1 | hashes vs cmp-1214 | planning | scratch recoveries prompts / arm | errors.oom_retries prompts / arm | min free VRAM MiB (timed) |
|---|---:|---:|---:|---:|---|---|---|---:|---:|---|
| C1 | 4.00 | 12.52 | — | 15,066 / 15,636 | equal | equal | — | ? / 0 | -1 / 0 | {'1': 970, '2': 1154} |
| X1 | 3.76 | 12.20 | — | 15,978 / 16,040 | equal | equal | — | ? / 1 | -1 / 1 | {'1': 850, '2': 740} |
| X2 | 3.83 | 12.30 | — | 15,712 / 15,905 | equal | equal | — | ? / 0 | -1 / 0 | {'1': 1326, '2': 820} |
| X12 | 3.75 | 12.14 | — | 16,029 / 16,126 | equal | equal | — | ? / 0 | -3 / 0 | {'1': 898, '2': 758} |
| C2 | 3.84 | 12.36 | — | 15,666 / 15,839 | equal | equal | — | ? / 0 | -2 / 0 | {'1': 1016, '2': 1090} |

Per prompt:
  C1 seed 602041 tokens 60050 ttft 4.158 content 3fc17bbcefdd reasoning 8c669b5d8170
  C1 seed 602042 tokens 195738 ttft 12.618 content 0875c8c13364 reasoning e3f6adc30492
  C1 seed 5817 tokens 60165 ttft 3.834 content c9381c90daa7 reasoning c328fff838c2
  C1 seed 5818 tokens 195668 ttft 12.416 content 9cd7e4e2545f reasoning 00bf28f57af8
  X1 seed 602041 tokens 60050 ttft 3.790 content 3fc17bbcefdd reasoning 8c669b5d8170
  X1 seed 602042 tokens 195738 ttft 12.282 content 0875c8c13364 reasoning e3f6adc30492
  X1 seed 5817 tokens 60165 ttft 3.734 content c9381c90daa7 reasoning c328fff838c2
  X1 seed 5818 tokens 195668 ttft 12.121 content 9cd7e4e2545f reasoning 00bf28f57af8
  X2 seed 602041 tokens 60050 ttft 3.842 content 3fc17bbcefdd reasoning 8c669b5d8170
  X2 seed 602042 tokens 195738 ttft 12.367 content 0875c8c13364 reasoning e3f6adc30492
  X2 seed 5817 tokens 60165 ttft 3.809 content c9381c90daa7 reasoning c328fff838c2
  X2 seed 5818 tokens 195668 ttft 12.242 content 9cd7e4e2545f reasoning 00bf28f57af8
  X12 seed 602041 tokens 60050 ttft 3.761 content 3fc17bbcefdd reasoning 8c669b5d8170
  X12 seed 602042 tokens 195738 ttft 12.208 content 0875c8c13364 reasoning e3f6adc30492
  X12 seed 5817 tokens 60165 ttft 3.739 content c9381c90daa7 reasoning c328fff838c2
  X12 seed 5818 tokens 195668 ttft 12.065 content 9cd7e4e2545f reasoning 00bf28f57af8
  C2 seed 602041 tokens 60050 ttft 3.863 content 3fc17bbcefdd reasoning 8c669b5d8170
  C2 seed 602042 tokens 195738 ttft 12.430 content 0875c8c13364 reasoning e3f6adc30492
  C2 seed 5817 tokens 60165 ttft 3.810 content c9381c90daa7 reasoning c328fff838c2
  C2 seed 5818 tokens 195668 ttft 12.282 content 9cd7e4e2545f reasoning 00bf28f57af8

Pooled-scratch recoveries in the server log (bursts = lines < 1 s apart, about one prompt chunk):
  C1: 0 lines in 0 bursts, max 0 per burst
  X1: 0 lines in 0 bursts, max 0 per burst
  X2: 0 lines in 0 bursts, max 0 per burst
  X12: 0 lines in 0 bursts, max 0 per burst
  C2: 0 lines in 0 bursts, max 0 per burst

Lever counters (whole arm):
  C1: prompt_small_levers absent
  X1: prompt_small_levers {'q_epilogue_direct': 1680, 'q_epilogue_declined': 0, 'engram_early_staged': 0, 'engram_early_peer': 0, 'engram_early_finished': 0, 'engram_early_not_ready': 0, 'engram_early_declined': 0}
  X2: prompt_small_levers {'q_epilogue_direct': 0, 'q_epilogue_declined': 0, 'engram_early_staged': 45, 'engram_early_peer': 45, 'engram_early_finished': 45, 'engram_early_not_ready': 39, 'engram_early_declined': 0}
  X12: prompt_small_levers {'q_epilogue_direct': 1680, 'q_epilogue_declined': 0, 'engram_early_staged': 57, 'engram_early_peer': 57, 'engram_early_finished': 57, 'engram_early_not_ready': 27, 'engram_early_declined': 0}
  C2: prompt_small_levers absent

Each X arm against its two neighbouring controls (verdict rule in the plan: faster than BOTH, outside ~1 %):
  X1 60k 3.76 s: C1 -5.9 %, C2 -1.9 %
  X1 196k 12.20 s: C1 -2.5 %, C2 -1.2 %
  X2 60k 3.83 s: C1 -4.3 %, C2 -0.3 %
  X2 196k 12.30 s: C1 -1.7 %, C2 -0.4 %
  X12 60k 3.75 s: C1 -6.2 %, C2 -2.3 %
  X12 196k 12.14 s: C1 -3.0 %, C2 -1.8 %
