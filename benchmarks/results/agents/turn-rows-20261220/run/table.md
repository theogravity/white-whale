# turn-rows session tables

## Planning C3, T = 1

| Arm | Seed base | Per-client tok/s | Aggregate tok/s | Others prefilling % | Rows / request (all / later, later p50) | TTFT later mean / p50 s | TTFT tool p50 s | TTFT user p50 s | TTFT prefilling mean s (n) | sha |
|---|---:|---:|---:|---:|---|---|---:|---:|---|---|
| C1 | 1000 | 110.7 | 239.3 | 5.9 | 2486 / 1581, 692 | 0.39 / 0.29 | 0.28 | 0.32 | 1.41 (33) | 4c1897d8a07f |
| C1 | 20261210 | 109.9 | 285.8 | 5.4 | 2636 / 2987, 661 | 0.51 / 0.30 | 0.28 | 0.99 | 1.01 (30) | 0a1907d34d31 |
| X | 1000 | 105.4 | 260.0 | 4.5 | 2882 / 1985, 326 | 0.39 / 0.23 | 0.22 | 0.26 | 2.11 (24) | 218d4fe3bea6 |
| X | 20261210 | 103.3 | 278.8 | 4.5 | 2295 / 2611, 305 | 0.46 / 0.24 | 0.23 | 0.98 | 1.10 (23) | 50a28c96cbc2 |
| C2 | 1000 | 107.3 | 237.7 | 4.4 | 2752 / 1869, 685 | 0.41 / 0.28 | 0.27 | 0.32 | 1.52 (34) | e6c04dc80c3f |
| C2 | 20261210 | 98.8 | 265.2 | 4.6 | 2749 / 3133, 735 | 0.57 / 0.32 | 0.29 | 1.05 | 1.02 (30) | f1a36316b942 |

## Agent-turn closed loop (ud1: H1 greedy C1, history 40,000, user delay 2 s, exact re-send)

| Arm | Decode tok/s | Rows / request (later) | TTFT tool p50 s | TTFT user p50 s | Requests | sha |
|---|---:|---:|---:|---:|---:|---|
| C1 | 173.4 | 383 | 0.09 | 0.20 | 15 | a53acd6861f4 |
| X | 196.3 | 362 | 0.09 | 0.20 | 15 | 94485328e9b1 |
| C2 | 190.9 | 383 | 0.09 | 0.19 | 15 | a53acd6861f4 |

## Identity and guards

| Arm | plan1 sha (ref 621a01bf3ed2) | Cold ~60k TTFT s |
|---|---|---:|
| C1 | 621a01bf3ed2 | – |
| X | 621a01bf3ed2 | – |
| C2 | 621a01bf3ed2 | – |

