| Arm | 60k TTFT s | 196k TTFT s | 505k TTFT s | 60k / 196k prefill tok/s | hashes vs C1 | hashes vs cmp-1214 | planning | scratch recoveries prompts / arm | errors.oom_retries prompts / arm | min free VRAM MiB (timed) |
|---|---:|---:|---:|---:|---|---|---|---:|---:|---|
| none | — | — | — | — / — | — | — | — | ? / ? | 0 / 0 | {} |

Per prompt:

Pooled-scratch recoveries in the server log (bursts = lines < 1 s apart, about one prompt chunk):
  none: 0 lines in 0 bursts, max 0 per burst

Lever counters (whole arm):
  none: prompt_small_levers absent

Each X arm against its two neighbouring controls (verdict rule in the plan: faster than BOTH, outside ~1 %):
