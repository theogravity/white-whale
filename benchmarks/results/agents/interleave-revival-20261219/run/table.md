# interleave-revival session tables

## Identity (step I)

IA-off-fresh/IB-on-replay 6/6 same; IC-on-fresh/ID-off-replay 6/6 same; IC-on-fresh sliced 31 chunks, 236 yields

## T = 1 bracket (step P; planning half H1 at C3, own seed base per run)

| Arm | per-client tok/s | aggregate tok/s | others prefilling % | TTFT prefilling s (n) | TTFT user s | TTFT tool s | chunks / eligible | yields | fallback rate | early / cap / budget / path | delay s |
|---|---:|---:|---:|---|---:|---:|---|---:|---:|---|---:|
| C1 | 105.9 | 289.9 | 4.4 | 0.94 (17) | 0.83 | 0.40 | 0 / 0 | 0 | – | 0 / 0 / 0 / 0 | 0.0 |
| X1 | 113.0 | 259.1 | 4.1 | 1.20 (14) | 1.19 | 0.32 | 15 / 15 | 93 | 0.00 | 3 / 3 / 0 / 0 | 2.3 |
| C2 | 111.2 | 289.0 | 3.5 | 0.99 (15) | 1.05 | 0.31 | 0 / 0 | 0 | – | 0 / 0 / 0 / 0 | 0.0 |
| X2 | 106.3 | 286.7 | 4.9 | 1.18 (12) | 0.69 | 0.44 | 16 / 16 | 82 | 0.00 | 4 / 4 / 0 / 0 | 2.5 |
| C3 | 106.6 | 282.4 | 4.8 | 1.04 (16) | 1.07 | 0.34 | 0 / 0 | 0 | – | 0 / 0 / 0 / 0 | 0.0 |

## Closed loop (step T; H1, user think time 2 s)

| Arm | per-client tok/s | aggregate tok/s | TTFT user s | TTFT tool s | TTFT prefilling s | chunks | fallback rate |
|---|---:|---:|---:|---:|---:|---:|---:|

Guards (C1 / C6 phases plan1, app, c6 on C / X1024 / C): `W/report.md`.

