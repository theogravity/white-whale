# reuse-decode-kv session tables

## Planning C3, T = 1

| Arm | Seed base | Per-client tok/s | Aggregate tok/s | Others prefilling % | Rows / request (all / later, later p50) | TTFT later mean / p50 s | TTFT tool p50 s | TTFT user p50 s | TTFT prefilling mean s (n) | own-kv / derived restores | sha |
|---|---:|---:|---:|---:|---|---|---:|---:|---|---|---|
| C1 | 1000 | 110.0 | 251.0 | 5.7 | 2546 / 1665, 685 | 0.39 / 0.28 | 0.28 | 0.31 | 1.41 (33) | 0 / 0 | e5eca2237aed |
| C1 | 20261210 | 99.0 | 263.0 | 4.8 | 2528 / 2872, 697 | 0.50 / 0.30 | 0.28 | 1.00 | 0.93 (30) | 0 / 0 | 70fd876970f9 |
| X | 1000 | 108.6 | 283.6 | 2.1 | 1344 / 211, 29 | 0.17 / 0.15 | 0.12 | 0.23 | 3.70 (8) | 94 / 0 | 16ae29195b92 |
| X | 20261210 | 115.2 | 298.4 | 1.9 | 196 / 217, 18 | 0.18 / 0.16 | 0.12 | 0.22 | 0.99 (2) | 87 / 1 | 160f73697978 |
| C2 | 1000 | 114.8 | 239.0 | 5.7 | 2686 / 1804, 690 | 0.39 / 0.27 | 0.26 | 0.30 | 1.45 (34) | 0 / 0 | 197ead4d50a6 |
| C2 | 20261210 | 110.7 | 278.0 | 4.8 | 2561 / 2902, 693 | 0.50 / 0.30 | 0.29 | 0.97 | 0.91 (32) | 0 / 0 | a9959e3e7805 |

## Agent-turn closed loop (ud1: H1 greedy C1, history 40,000, user delay 2 s, exact re-send)

| Arm | Decode tok/s | Wall s (sum of tasks) | Rows / request (later) | TTFT later mean s | TTFT tool p50 s | TTFT user p50 s | Requests | own-kv / derived | sha |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| C1 | 192.8 | 212.6 | 383 | 0.20 | 0.09 | 0.19 | 15 | 0 / 0 | a53acd6861f4 |
| X | 194.8 | 208.6 | 70 | 0.16 | 0.08 | 0.19 | 15 | 3 / 0 | 5c7f7c4bef28 |
| C2 | 198.3 | 207.1 | 383 | 0.20 | 0.08 | 0.19 | 15 | 0 / 0 | a53acd6861f4 |

## Planning C1, T = 1, seed base 777

| Arm | Decode tok/s | Wall s (sum of tasks) | Rows / request (later) | TTFT later mean s | TTFT tool p50 s | TTFT user p50 s | Requests | own-kv / derived | sha |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| C1 | 181.3 | 326.4 | 578 | 0.29 | 0.15 | 0.93 | 37 | 0 / 0 | 4f8df322a817 |
| X | 180.8 | 464.0 | 52 | 0.17 | 0.13 | 0.15 | 35 | 19 / 1 | fb108ffec030 |
| C2 | 185.4 | 319.5 | 551 | 0.28 | 0.13 | 0.93 | 37 | 0 / 0 | 4f8df322a817 |

## 25.6k edits, C6, one warm-up and one measured wave (single-turn: hashes must equal across arms)

| Arm | Whole-wave tok/s | Upstream tok/s | Requested functions | Hashes = C1 |
|---|---|---|---|---|
| C1 | 812.8 | 839.0 | all | yes |
| X | 798.5 | 825.0 | all | yes |
| C2 | 829.9 | 857.7 | all | yes |

## Identity

| Arm | plan1 sha (ref 621a01bf3ed2) |
|---|---|
| C1 | 621a01bf3ed2 |
| X | 621a01bf3ed2 |
| C2 | 621a01bf3ed2 |

