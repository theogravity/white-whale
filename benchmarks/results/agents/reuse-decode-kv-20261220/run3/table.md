# reuse-decode-kv session tables

## Planning C3, T = 1

| Arm | Seed base | Per-client tok/s | Aggregate tok/s | Others prefilling % | Rows / request (all / later, later p50) | TTFT later mean / p50 s | TTFT tool p50 s | TTFT user p50 s | TTFT prefilling mean s (n) | own-kv / derived restores | sha |
|---|---:|---:|---:|---:|---|---|---:|---:|---|---|---|

## Agent-turn closed loop (ud1: H1 greedy C1, history 40,000, user delay 2 s, exact re-send)

| Arm | Decode tok/s | Wall s (sum of tasks) | Rows / request (later) | TTFT later mean s | TTFT tool p50 s | TTFT user p50 s | Requests | own-kv / derived | sha |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|

## Planning C1, T = 1, seed base 777

| Arm | Decode tok/s | Wall s (sum of tasks) | Rows / request (later) | TTFT later mean s | TTFT tool p50 s | TTFT user p50 s | Requests | own-kv / derived | sha |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|

## 25.6k edits, C6, one warm-up and one measured wave (single-turn: hashes must equal across arms)

| Arm | Whole-wave tok/s | Upstream tok/s | Requested functions | Hashes = C1 |
|---|---|---|---|---|

## Identity

| Arm | plan1 sha (ref 621a01bf3ed2) |
|---|---|
| C1 | – |
| X | – |
| C2 | – |

