| Arm | 60k TTFT s | 196k TTFT s | 505k TTFT s | hashes vs C1 | hashes vs cmp-1214 | planning | scratch recoveries prompts / arm | errors.oom_retries prompts / arm | min free VRAM MiB (timed) |
|---|---:|---:|---:|---|---|---|---:|---:|---|
| C1 | — | — | — | — | — | — | ? / ? | 0 / 0 | {} |
| X | — | — | — | — | — | — | ? / ? | 0 / 0 | {} |
| C2 | — | — | — | — | — | — | ? / ? | 0 / 0 | {} |

Per prompt:

Pooled-scratch recoveries in the server log (bursts = lines < 1 s apart, about one prompt chunk):
  C1: 0 lines in 0 bursts, max 0 per burst
  X: 0 lines in 0 bursts, max 0 per burst
  C2: 0 lines in 0 bursts, max 0 per burst

Lever counters (whole arm):
  C1: sync_diet absent; fuse_chain absent; owner_window absent
  X: sync_diet absent; fuse_chain absent; owner_window absent
  C2: sync_diet absent; fuse_chain absent; owner_window absent

Each X arm against its two neighbouring controls (verdict rule in the plan: faster than BOTH, outside ~1 %):
