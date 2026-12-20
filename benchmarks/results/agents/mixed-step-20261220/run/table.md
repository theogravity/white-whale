# mixed-step session tables: prefill flags on (C) / off (F), planning C3 T = 1, one held boot

| Arm | Seed base | per-client tok/s | aggregate tok/s | output tokens | wall s | others prefilling % | TTFT prefilling s (n) | TTFT user s | TTFT tool s | sha |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| C1a | 1000 | 102.8 | 239.8 | 163217 | 680.8 | 4.4 | 0.91 (26) | 0.75 | 0.35 | 3dfc9ba1e198 |
| C1b | 20261210 | 100.6 | 248.3 | 165902 | 668.3 | 4.6 | 0.88 (32) | 0.86 | 0.37 | 9d38257262f6 |
| Fa | 1000 | 112.8 | 278.8 | 163051 | 584.9 | 2.0 | 0.69 (7) | 0.28 | 0.20 | 380f7bf8a48c |
| Fb | 20261210 | 117.0 | 293.8 | 172005 | 585.5 | 1.9 | 1.05 (5) | 0.33 | 0.15 | 60c167f4a5cc |
| C2a | 1000 | 118.7 | 272.6 | 184098 | 675.5 | 1.7 | 0.99 (8) | 0.38 | 0.17 | bf8ee074151e |
| C2b | 20261210 | 119.7 | 293.6 | 165916 | 565.0 | 1.9 | 0.74 (7) | 0.29 | 0.14 | 1b5af8a00b79 |

