# mixed-step session tables: prefill flags on (C) / off (F), planning C3 T = 1, one cold boot per arm (fresh regime)

| Arm | Seed base | per-client tok/s | aggregate tok/s | output tokens | wall s | others prefilling % | TTFT prefilling s (n) | TTFT user s | TTFT tool s | sha |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| C1a | 1000 | 114.0 | 254.1 | 163620 | 643.9 | 4.7 | 1.46 (35) | 0.68 | 0.33 | 4f67caac9296 |
| C1b | 20261210 | 113.4 | 286.2 | 171429 | 598.9 | 4.7 | 0.84 (32) | 0.83 | 0.34 | cb686774ff29 |
| Fa | 1000 | 112.6 | 263.4 | 180551 | 685.4 | 4.7 | 1.66 (38) | 0.83 | 0.41 | f0108382ef41 |
| Fb | 20261210 | 112.0 | 281.9 | 157408 | 558.4 | 5.5 | 0.89 (32) | 0.88 | 0.36 | 85b893b040d7 |
| C2a | 1000 | 115.1 | 256.6 | 179622 | 699.9 | 4.5 | 1.46 (37) | 0.73 | 0.37 | b37279ba684b |
| C2b | 20261210 | 110.9 | 288.8 | 158831 | 550.0 | 5.2 | 0.82 (33) | 0.77 | 0.36 | 81d977f278da |

