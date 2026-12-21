# White Whale on v1.5.0's image against the vLLM data of 2026-12-20, session cmp-20261221 (2026-12-21)

One GPU session on the benchmark workstation, 2026-12-21 02:17 – 04:56 PST (host clock): White Whale only, on production's
image and configuration with decode-KV reuse on, compared with the vLLM numbers of the last two comparison sessions.
**vLLM was not re-run:** its prefill, first-token, decode and planning rows are session cmp-20261220's runs V1 / V2
(2026-12-20, [report](final-native-vs-vllm-20261220.md)), its decode matrix is session decode-matrix's runs V1b / V2
(2026-12-16, [report](decode-matrix-20261216.md)). For readers of [BENCHMARKS.md](../../BENCHMARKS.md), which carries
the current numbers, and of the [ledger](../experiment-ledger.md).

Code: branch `session/cmp-20261221` from `origin/main` `a32d97bf` (worktree `/home/theo/src/ww-cmp3`). Plan:
[cmp-20261221](../harness/plans/cmp-20261221.md). Raw data: [results/agents/session-cmp-20261221/](../results/agents/session-cmp-20261221/).
CPU socket power cap 225 W and stock GPU settings, recorded before every run and unchanged.

**Verdict:**

- **White Whale now leads every cold-prefill row against vLLM's like-for-like run V1:** cold single prompts 60k / 196k /
  505k at 15.9k / 16.1k / 15.5k tok/s against 15.4k / 15.2k / 14.1k (TTFT −3.1 / −5.8 / −8.6 %); the six-client 404k
  prime's last first token 155.7 against 195.1 s (−20.2 %); the essays' cold prime 156.1 against 170.1 s (−8.2 %).
  On 2026-12-20 vLLM V1 led the 60k prompt, the prime and the essays' prime.
- **Planning C3 nearly closed:** 292.5 tok/s aggregate against vLLM's 302.4 (−3.3 %; 2026-12-20: 244.7, −19.1 %), from
  decode-KV reuse: 95 / 90 decode-KV restores per run, ~810k prompt rows saved per run.
- **Decode unchanged:** C1 / C6 404k 317.5 / 589.3 tok/s (+10.4 / +37.1 %), 25.6k edits +57 / +52 %, short decode +33
  to +67 %; the decode matrix is within −0.8 to +1.2 % of 2026-12-16 in every cell, +25.3 to +118.5 % over vLLM.
- **Now level:** six cold 25.6k edits sharing a prefix 2.45 against 2.42 s (+1.0 %; 2026-12-20: +21.3 %); planning C1
  T = 0 (−1.1 %) and T = 1 seed 1000 (+0.1 %).
- **vLLM still leads:** planning C1 T = 1 seed 20261210 (−7.3 %) and the default set at T = 1 (−7.1 %), C3 (−3.3 %), the
  first client of the six-prompt burst (45.3 against 155.6 s: prompt order), C6 tokens per step (4.87 against 4.29).
- **Identity:** every single-shot fixture's output equals session cmp-20261220's (23 / 23 hash fields, both runs:
  prime, C6 / C1 404k, 25.6k edits, needles, single prompts, short decode, both essay passes); the decode matrix 345 /
  345 rows per run equal 2026-12-16's. The multi-turn app fixtures (planning, default set, C3) differ, by design.
- **Quality equal:** GSM8K-200 99.0 %, HumanEval-164 98.2 %, item for item equal to 2026-12-20; image input 4 / 4;
  needles 400k 5 / 5.
- **No faults:** Xid 0 before and after every boot; no fatal log line, hang or request error; pooled-scratch
  recoveries 68 / 67 per suite run (2026-12-20: 10,548 / 11,275).
- **Production at the end:** restored by the driver at 04:54 – 04:56 (`white-whale:latest` = `c346924`, `/health` 200,
  environment equal to the pre-session record).

## Setup

| Item | Value |
|---|---|
| Session driver | [`session.sh`](../results/agents/session-cmp-20261221/session.sh): one process held the GPU job lock (fd 9) from 02:17 to 04:56; idle check, production recorded and stopped with the rotation tool, runs `N1 M1 N2 M2` (each a fresh boot), production restored by its `EXIT` trap. Before every boot: host check, host settings, Xid, `/home` free space |
| Suite runs N1, N2 | [`arm.sh`](../results/agents/session-cmp-20261221/arm.sh) → [`cmp/final.sh`](../results/agents/session-cmp-20261221/cmp/final.sh): session cmp-20261220's run script, fixtures, seeds and order unchanged; White Whale arms only; N2 adds the quality phase (not timed) |
| Matrix runs M1, M2 | [`matrix.sh`](../results/agents/session-cmp-20261221/matrix.sh): session decode-matrix's run script, fixture unchanged |
| Image | `white-whale:c346924` (`sha256:29469fd857ad`, revision `c346924d`) = `white-whale:latest`, production's image: v1.4.0 plus decode-KV reuse; no image built |
| Configuration | production's 204 `WW_*` values read from the running container ([native-flags.env](../results/agents/session-cmp-20261221/cmp/native-flags.env), key, setup names and build revision excluded), then the pins `WW_PREFIX_TURN_STEPS=1 WW_IDLE_OWN_OUTPUT=1 WW_PREFIX_OWN_OUTPUT_KV=1 WW_DEFAULT_MAX_TOKENS=65536` (production's values) and `WW_MOE_STATS=0 WW_STEP_TIMING=1` (observability); GPU core dumps, hang watchdog, a fresh prefix tier per boot |
| Boot check | Bench env against production ([N1.envdiff](../results/agents/session-cmp-20261221/cmp/N1.envdiff)): no production value differs; the bench adds the observability pins, the core-dump names and 23 engine defaults the harness passes explicitly |
| vLLM | not run. Rows from session cmp-20261220 (V1 / V2: stack `7227aac`, image `dsv41-flash-1214-exl3-3bpw-sm120-lmcache`) and session decode-matrix (V1b / V2: stack `03ce658b`, same image and compose file) |
| `/home` | 905 GiB free at the start and at the end |

| Time (PST) | Stage |
|---|---|
| 02:14 – 02:17 | first start, aborted before any request ([what changed](#what-changed-during-the-session)) |
| 02:17 | session start; production idle, recorded, stopped (`model-cli llm stop`) |
| 02:17 – 03:17 | N1 (comparison suite), boot to serving 79 s |
| 03:17 – 03:34 | M1 (decode matrix), 80 s |
| 03:34 – 04:38 | N2 (comparison suite), 79 s; quality 04:33 – 04:38 |
| 04:38 – 04:54 | M2 (decode matrix), 79 s |
| 04:54 – 04:56 | production restored (`model-cli llm switch white-whale`), `/health` 200 |

### Host state before every boot

The benchmark rule of 2026-12-21: no measurement beside a bulk writer. The driver waited for `nr_dirty` < 100k pages
and `/proc/pressure/io` some avg10 < 1 % (no wait was needed) and recorded the state
([host-check-*.txt](../results/agents/session-cmp-20261221/)):

| Run | `nr_dirty` (pages) | IO pressure some avg10 / avg60 | Engram shards resident | Builds running |
|---|---:|---|---:|---|
| N1 | 450 | 0.05 / 5.53 % | 100.0 % | none |
| M1 | 788 | 0.00 / 0.00 % | 100.0 % | none |
| N2 | 1,331 | 0.00 / 0.00 % | 100.0 % | none |
| M2 | 1,105 | 0.00 / 0.00 % | 100.0 % | none |

- N1's avg60 of 5.5 % is the production restart and stop of the aborted start, a minute earlier; avg10 was 0.05 %.
- The Engram tables (shards 47 and 48) stayed 100 % resident at every snapshot of every run (serving, after the shard
  read, after the prime, after the prompts, after each matrix context, at the end).
- Host settings ([host_settings.sh](../results/agents/session-cmp-20261221/host_settings.sh)), equal at the start,
  before every run and at the end: CPU socket cap 225 W (`amd_hsmp_hwmon`); LACT config `ad4424ce96036f53`, no clock
  offset or V-F key; both RTX PRO 6000 at a 600 W limit, max SM clock 3,090 MHz.
- Measured (5 s samples): peak power 511–521 W, ≤ 54 °C; median busy SM clock 2,775–2,782 MHz (suite), 2,722 MHz
  (matrix).

## Method

- **Statistic and sign:** run 1 / run 2 and their mean, as in the two source sessions. Δ % = (White Whale mean − vLLM)
  ÷ vLLM. Time rows: negative = White Whale faster; rate rows: positive = White Whale faster.
- **vLLM column:** prefill-dominated rows are compared with run V1 (the like-for-like run; V2 ran with a cold Engram
  page cache, [cmp-20261220](final-native-vs-vllm-20261220.md#vllm-and-the-engram-page-cache)); every other row with
  the V1 / V2 mean; the matrix with the V1b / V2 mean.
- **Bold:** the leading engine's value per row (higher rate, lower time); nothing when the two are within 2 %.
- **Which fixtures exercise decode-KV reuse:** only requests that extend one of the engine's own previous answers.

  | Fixture | Extends a previous answer | Expected identity with 2026-12-20 |
  |---|---|---|
  | Prime, C6 / C1 404k, 25.6k edits, needles, single prompts, warm repeats, short decode, decode matrix | no (single-shot, or a repeat of the same prompt) | equal |
  | 400k essays, pass 2 | no: the same six prompts re-sent (an exact prefix restore) | equal |
  | Agent turns (`ud1`, `ud2`), planning and default sets, planning C3 | yes: every later request of a task re-sends the previous answer | may differ |

- **Tables:** [`two_run_tbl.py`](../results/agents/session-cmp-20261221/cmp/two_run_tbl.py) →
  [`tables-two-run.md`](../results/agents/session-cmp-20261221/cmp/tables-two-run.md) and
  [`extra_tbl.py`](../results/agents/session-cmp-20261221/cmp/extra_tbl.py) →
  [`tables-extra.md`](../results/agents/session-cmp-20261221/cmp/tables-extra.md) (from `runs.jsonl` / `app_runs.jsonl`
  of `final_tbl.py` / `app_tbl.py`, run with cmp-20261220's `V1*` / `V2*` files linked into `cmp/`; the links are not
  committed); the matrix: [`analysis/decode_matrix.py`](../harness/analysis/decode_matrix.py) →
  [`tables-matrix.md`](../results/agents/session-cmp-20261221/tables-matrix.md), [`matrix_summary.py`](../results/agents/session-cmp-20261221/matrix_summary.py)
  → [`matrix-summary.txt`](../results/agents/session-cmp-20261221/matrix-summary.txt).

## Results

### All rows

White Whale N1 / N2 (this session) against vLLM V1 / V2 (session cmp-20261220, not re-run).

| Fixture | White Whale N1 / N2 | WW mean | vLLM V1 / V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|
| Cold TTFT 60k (s, mean of seed sets a and b) | 3.78 / 3.77 | **3.77** | 3.89 / 5.23 | 4.56 | -17.3 % |
| Cold TTFT 196k (s) | 12.13 / 12.14 | **12.13** | 12.87 / 17.31 | 15.09 | -19.6 % |
| Cold TTFT 505k (s) | 32.76 / 32.61 | **32.69** | 35.75 / 47.21 | 41.48 | -21.2 % |
| Warm exact-repeat TTFT 60k (s) | 0.061 / 0.055 | **0.058** | 0.169 / 0.176 | 0.172 | -66.2 % |
| Warm exact-repeat TTFT 196k (s) | 0.077 / 0.089 | **0.083** | 0.258 / 0.256 | 0.257 | -67.7 % |
| Warm exact-repeat TTFT 505k (s) | 0.115 / 0.131 | **0.123** | 0.417 / 0.381 | 0.399 | -69.1 % |
| Six-client 404k cold prime: last first token (s) | 155.6 / 155.9 | **155.7** | 195.1 / 235.0 | 215.1 | -27.6 % |
| Six-client 404k cold prime: mean TTFT (s) | 155.5 / 155.8 | 155.6 | 122.0 / 140.2 | **131.1** | +18.7 % |
| Six-client 404k cold prime: first client's TTFT (s) | 155.4 / 155.8 | 155.6 | 45.4 / 45.2 | **45.3** | +243.6 % |
| Prime aggregate prefill rate (tok/s) | 15,579 / 15,550 | **15,564** | 12,421 / 10,315 | 11,368 | +36.9 % |
| Second cold 6 x 404k prefill (C6 wave 0, last first token, s) | 156.3 / 156.2 | **156.3** | 182.6 / 233.3 | 208.0 | -24.9 % |
| C1 404k coding decode, mean of waves 1-2 (tok/s) | 317.5 / 317.5 | **317.5** | 291.5 / 283.9 | 287.7 | +10.4 % |
| C1 404k step (ms) | 17.26 / 17.25 | **17.26** | 17.76 / 17.90 | 17.83 | -3.2 % |
| C1 404k tokens per step | 5.49 / 5.49 | **5.49** | 5.19 / 5.09 | 5.14 | +6.9 % |
| C6 404k coding decode, mean of waves 1-2 (tok/s) | 589.2 / 589.5 | **589.3** | 428.6 / 430.8 | 429.7 | +37.1 % |
| C6 404k step from client spans (ms) | 43.6 / 43.6 | **43.6** | 67.8 / 68.2 | 68.0 | -35.9 % |
| C6 404k tokens per step per sequence | 4.29 / 4.29 | 4.29 | 4.85 / 4.90 | **4.87** | -12.0 % |
| C6 404k first token after the prime, slowest client (s) | 0.71 / 0.71 | **0.71** | 1.62 / 2.03 | 1.83 | -61.0 % |
| C1 404k first token (s) | 0.13 / 0.13 | **0.13** | 0.40 / 0.36 | 0.38 | -65.5 % |
| 25.6k edits C1, measured wave (tok/s) | 454.5 / 454.8 | **454.7** | 299.6 / 281.5 | 290.6 | +56.5 % |
| 25.6k edits C6, measured wave (tok/s) | 883.1 / 872.7 | **877.9** | 581.5 / 574.6 | 578.0 | +51.9 % |
| Six concurrent cold 25.6k edits sharing a prefix (C6 wave 0), slowest first token (s) | 2.51 / 2.38 | 2.45 | 2.37 / 2.48 | 2.42 | +1.0 % |
| 25.6k edits C6, measured wave, median first token (s) | 0.23 / 0.30 | **0.26** | 0.60 / 0.58 | 0.59 | -55.4 % |
| Short coding decode C1, median of 6 waves (tok/s) | 461.6 / 463.7 | **462.7** | 285.0 / 270.6 | 277.8 | +66.6 % |
| Short coding decode C4 (tok/s) | 831.1 / 830.4 | **830.8** | 575.2 / 577.6 | 576.4 | +44.1 % |
| Short coding decode C6 (tok/s) | 877.5 / 878.5 | **878.0** | 662.6 / 653.6 | 658.1 | +33.4 % |
| 400k essays pass 1: cold prime of six ~401k (s) | 156.2 / 156.0 | **156.1** | 170.1 / 222.6 | 196.4 | -20.5 % |
| 400k essays pass 1: decode, mean of 2 waves (tok/s) | 322.5 / 314.8 | **318.6** | 149.7 / 146.2 | 147.9 | +115.4 % |
| 400k essays pass 2: restore six cached ~401k (s) | 0.84 / 0.83 | **0.84** | 1.36 / 1.41 | 1.38 | -39.4 % |
| 400k essays pass 2: decode, mean of 2 waves (tok/s) | 338.5 / 338.4 | **338.5** | 226.9 / 215.6 | 221.2 | +53.0 % |
| 400k needles: hits of 5 | 5 / 5 | 5 | 5 / 5 | 5 | +0.0 % |
| 400k needles: mean s per request | 26.1 / 26.1 | **26.1** | 29.8 / 38.0 | 33.9 | -22.9 % |
| Planning C1, T = 0 (tok/s) | 196.6 / 196.7 | 196.7 | 197.2 / 200.6 | 198.9 | -1.1 % |
| Planning C1, T = 1, seed base 1000 (tok/s) | 188.3 / 185.6 | 187.0 | 186.7 / 187.0 | 186.8 | +0.1 % |
| Planning C1, T = 1, seed base 20261210 (tok/s) | 177.9 / 178.6 | 178.2 | 194.4 / 190.4 | **192.4** | -7.3 % |
| Planning C3, T = 1, aggregate (tok/s) | 296.2 / 288.8 | 292.5 | 309.7 / 295.1 | **302.4** | -3.3 % |
| Default (code) set C1, T = 0 (tok/s) | 514.4 / 515.9 | **515.1** | 324.2 / 307.2 | 315.7 | +63.2 % |
| Default set C1, T = 1, seed base 20261210 (tok/s) | 227.3 / 227.3 | 227.3 | 252.7 / 236.7 | **244.7** | -7.1 % |
| Agent turns: tool turns, median TTFT (s) | 0.139 / 0.149 | **0.144** | 0.175 / 0.180 | 0.178 | -18.8 % |
| Agent turns: user turns, median TTFT (s) | 0.194 / 0.193 | **0.193** | 0.248 / 0.249 | 0.249 | -22.3 % |
| Agent turns: all requests, median TTFT (s) | 0.111 / 0.111 | **0.111** | 0.187 / 0.197 | 0.192 | -42.2 % |
| Boot to serving (s) | 79 / 79 | **79** | 329 / 318 | 324 | -75.6 % |

- Cold single prompts: the mean of seed sets a and b per run (60,050 / 60,165, 195,738 / 195,668 and 504,976 /
  505,339 prompt tokens).
- **Default (code) set at T = 0 (+63 %) is a text effect**, as on 2026-12-20: White Whale's lookup drafter accepts
  11.6 of 14.5 proposed tokens per step on its greedy texts (vLLM 4.1–4.3 of 5); length stops 8 / 8 (vLLM 11 / 9).
  With decode-KV reuse the texts changed (2026-12-20: 654.2 tok/s, 17.3 of 20.9 accepted).
- Planning and default-set rows decode different texts on the two engines (sampler, rng, thinking enablement).
  Thinking tokens per task, planning T = 1 seed 20261210: White Whale 14.3k, vLLM 10.5k / 7.8k.
- Drafts per step (White Whale accepted / proposed; vLLM accepted of 5):

  | Arm | White Whale | vLLM V1 / V2 |
  |---|---|---|
  | Planning T = 0 | 2.20 / 3.32 | 2.27 / 2.39 |
  | Planning T = 1, seed 1000 | 1.98–2.04 / 3.19 | 2.01 / 2.11 |
  | Planning T = 1, seed 20261210 | 1.78–1.79 / 2.89 | 2.15 / 2.17 |
  | Planning C3, T = 1 | 1.65–1.69 / — | 2.12 / 2.14 |

- Agent turns: 5 tool, 8 user and 19 `repeat` requests per White Whale run (2026-12-20: 6 / 8 / 15; the repeats,
  0.073 / 0.074 s median, are not in the rows); vLLM 24 / 18 tool and 8 user turns. User turns: the median leads
  (0.193 against 0.249 s), the mean does not (0.267 against 0.241 s).

### Prefill rows against V1

vLLM's V2 ran with its Engram tables 40–43 % resident (V1 71–73 %) and its prefill rows were 18.5–29.4 % slower than
V1's ([cmp-20261220](final-native-vs-vllm-20261220.md#vllm-and-the-engram-page-cache)). V1 is the like-for-like run;
bold marks the leader against it. White Whale's tables were 100 % resident throughout.

| Row | WW N1 / N2 | WW mean | vLLM V1 / V2 | vLLM mean | Δ % (means) | Δ % against V1 |
|---|---:|---:|---:|---:|---:|---:|
| Cold prefill rate 60k (tok/s) | 15,915 / 15,961 | **15,938** | 15,446 / 11,490 | 13,468 | +18.3 % | +3.2 % |
| Cold prefill rate 196k (tok/s) | 16,137 / 16,126 | **16,131** | 15,202 / 11,309 | 13,255 | +21.7 % | +6.1 % |
| Cold prefill rate 505k (tok/s) | 15,418 / 15,490 | **15,454** | 14,130 / 10,700 | 12,415 | +24.5 % | +9.4 % |
| Cold TTFT 60k (s) | 3.78 / 3.77 | **3.77** | 3.89 / 5.23 | 4.56 | -17.3 % | -3.1 % |
| Cold TTFT 196k (s) | 12.13 / 12.14 | **12.13** | 12.87 / 17.31 | 15.09 | -19.6 % | -5.8 % |
| Cold TTFT 505k (s) | 32.76 / 32.61 | **32.69** | 35.75 / 47.21 | 41.48 | -21.2 % | -8.6 % |
| Six-client 404k prime: last first token (s) | 155.6 / 155.9 | **155.7** | 195.1 / 235.0 | 215.1 | -27.6 % | -20.2 % |
| Prime aggregate prefill rate (tok/s) | 15,579 / 15,550 | **15,564** | 12,421 / 10,315 | 11,368 | +36.9 % | +25.3 % |
| Second cold 6 x 404k (C6 wave 0, s) | 156.3 / 156.2 | **156.3** | 182.6 / 233.3 | 208.0 | -24.9 % | -14.4 % |
| 400k essays pass 1: cold prime (s) | 156.2 / 156.0 | **156.1** | 170.1 / 222.6 | 196.4 | -20.5 % | -8.2 % |
| 400k needles: mean s per request | 26.1 / 26.1 | **26.1** | 29.8 / 38.0 | 33.9 | -22.9 % | -12.4 % |

- The cold single prompts gained 3–9 % since 2026-12-20 (v1.4.0's deferred decoder and `wq_b` epilogue), the
  six-client prime and the essays' prime 31 % (the fix of the six-client regression inside `WW_PROMPT_SYNC_DIET`,
  [session prime-regression](prime-regression-20261220.md)); [against cmp-20261220](#against-cmp-20261220).
- The six-client prime's first client still waits for all six prompts (round robin): first / mean / last first token
  155.6 / 155.6 / 155.7 s against vLLM's 45.3 / 131.1 / 215.1 s ([BENCHMARKS.md](../../BENCHMARKS.md#six-client-prime-first-client-against-last-first-token)).

### Planning C3 and decode-KV reuse

| Planning C3, T = 1, seed base 1000 | N1 | N2 | Mean |
|---|---:|---:|---:|
| Aggregate (tok/s) | 296.2 | 288.8 | 292.5 |
| Per client (tok/s, mean of 3) | 111.2 | 110.7 | 111.0 |
| Decode-KV restores (`/metrics` `own_output.kv_restores`) | 95 | 90 | — |
| Prompt rows saved by them (`kv_restore_rows_saved`) | 808,795 | 819,146 | — |
| Decode-written rows reused (`kv_reused_decode_rows`) | 113,767 | 118,443 | — |
| Decode-KV stores: count, total time (`kv_stores`, `kv_store_ms`) | 110, 425 ms | 105, 433 ms | — |

- Against vLLM: −3.3 % on the means (302.4), −5.6 % against V1 (309.7), −0.9 % against V2 (295.1): inside vLLM's own
  run-to-run spread (4.8 %).
- Against 2026-12-20's White Whale (244.7): +19.5 %. The reuse session's bracket measured 283.6 tok/s at this seed
  base on a held boot ([session reuse-decode-kv](reuse-decode-kv-20261220.md#planning-c3-t--1)).
- Per client vLLM still leads (119.4 against 111.0 tok/s): it lands 2.12–2.14 accepted drafts per step, White Whale
  1.65–1.69 per learned round.
- C1 planning arms restore decode KV too (12–17 per arm at T = 1), but there the idle replay of the previous answer
  (`WW_IDLE_OWN_OUTPUT=1`) usually finishes first and its exact snapshot wins (`kv_prefer_exact` 12–19 per arm); C1
  planning rates are within 1.4 % of 2026-12-20.

### Output identity

| Fixture | N1 | N2 |
|---|---|---|
| 23 hash fields of `runs.jsonl` (prime, C6 / C1 404k, 25.6k edits, 100k and 400k needles, single prompts a / w / b, short decode C1 / C4 / C6, essays' prime and both passes' waves) | 23 / 23 equal to cmp-20261220 N1 | 23 / 23 equal |
| References | prime = `PRIME_REF`; C6 18 / 18 and C1 3 / 3 = `A1_TURN1`; 25.6k C6 2 / 2 = `REF25`; 100k needle = `NEEDLE_REF`; 400k needles 5 / 5 with the same answers as both vLLM runs | same |
| Decode matrix (M1 / M2): content and reasoning hashes of every row, primes and warm-up waves included | 345 / 345 rows equal to decode-matrix N1 (2026-12-16) | 345 / 345 |
| App fixture task hashes (planning, default set, C3) | differ from 2026-12-20 on every arm except 1 of 4 planning T = 0 tasks | — |

- **Multi-turn app tasks differ by design**: their later requests extend the previous answer and now restore the
  decode-written KV ([hashes.txt](../results/agents/session-cmp-20261221/cmp/hashes.txt)).
- **N1 = N2:** planning T = 0 4 / 4 tasks, default set T = 0 and T = 1 5 / 5. Planning T = 1: 3 / 4 (seed 1000) and 2 /
  4 (seed 20261210), on 2026-12-20 4 / 4. Planning C3: 5 / 12 (2026-12-20: 8 / 12; not deterministic before either).
- Likely cause of the T = 1 differences (not isolated): whether a later request gets the idle replay's exact snapshot
  or the decode-written KV depends on timing. The two runs' counters differ (seed 20261210: `kv_restores` 13 / 17,
  `kv_prefer_exact` 15 / 12; seed 1000: 12 / 12 and 16 / 19), and the two restores give different bits.

### Against cmp-20261220

White Whale, mean of two runs per session; image `3688164` (2026-12-20) against `c346924` (now).

| Row | 2026-12-20 | Now | Change |
|---|---:|---:|---:|
| Cold TTFT 60k / 196k / 505k (s) | 4.12 / 12.85 / 33.82 | 3.77 / 12.13 / 32.69 | −8.5 / −5.6 / −3.3 % |
| Six-client 404k prime, last first token (s) | 225.8 | 155.7 | −31.0 % |
| 400k essays' cold prime (s) | 227.1 | 156.1 | −31.3 % |
| Second cold 6 x 404k (C6 wave 0, s) | 160.3 | 156.3 | −2.5 % |
| Six cold 25.6k edits sharing a prefix (s) | 2.94 | 2.45 | −16.7 % |
| 400k needles, mean s per request | 29.2 | 26.1 | −10.6 % |
| C1 / C6 404k decode (tok/s) | 317.2 / 592.1 | 317.5 / 589.3 | +0.1 / −0.5 % |
| 25.6k edits C1 / C6 (tok/s) | 453.0 / 884.7 | 454.7 / 877.9 | +0.4 / −0.8 % |
| Planning C1 T = 0 / T = 1 s1000 / s20261210 (tok/s) | 197.3 / 185.7 / 180.7 | 196.7 / 187.0 / 178.2 | −0.3 / +0.7 / −1.4 % |
| Planning C3 aggregate (tok/s) | 244.7 | 292.5 | +19.5 % |
| Agent turns, median TTFT, tool / user / all (s) | 0.175 / 0.199 / 0.160 | 0.144 / 0.193 / 0.111 | −17.7 / −3.0 / −30.6 % |
| Pooled-scratch recoveries per run | 10,548 / 11,275 | 68 / 67 | — |

- Decode rows within 1 % (identical outputs). The prompt-path gains are v1.4.0's; the C3 and agent-turn gains are
  decode-KV reuse's.
- Warm exact repeats: 0.091 / 0.078 / 0.108 → 0.058 / 0.083 / 0.123 s at 60k / 196k / 505k (two samples each, 0.06–0.13 s;
  N1 / N2 differ by up to 14 %).

## Decode matrix

White Whale M1 / M2 (this session) against vLLM V1b / V2 (session decode-matrix, 2026-12-16, not re-run). Fixture,
contexts, waves and window as in that session ([fixture](decode-matrix-20261216.md#fixture)).

**Summary** ([matrix-summary.txt](../results/agents/session-cmp-20261221/matrix-summary.txt)):

| Measure | Result |
|---|---|
| Aggregate against vLLM | +25.3 to +118.5 % over all 30 cells; C1 +52.2 to +118.5 %, C6 +25.3 to +35.6 %, C5 +101.0 to +115.9 % |
| Per client against vLLM | +52.2 to +177.2 % |
| Against White Whale 2026-12-16 (`413f851`) | aggregate −0.8 to +1.2 % per cell (mean +0.1 %), per client −0.4 to +0.8 %; outputs identical |
| White Whale range | aggregate 423–902 tok/s (C1 423–603, C6 687–902); per client 155–603 tok/s |
| Run to run (M1 / M2) | ≤ 1.1 % per cell (~25k C5), mean 0.25 % |
| C5 → C6 aggregate | −4.2 to +1.4 % from ~25k up, +5.4 % at ~4k |

### Aggregate decode tok/s, White Whale / vLLM

| Context (prompt tokens per client) | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---:|---:|---:|---:|---:|---:|
| ~4k (4,095) | **423** / 278 | **598** / 419 | **717** / 531 | **796** / 606 | **856** / 426 | **902** / 702 |
| ~25k (25,629) | **450** / 276 | **615** / 422 | **732** / 506 | **814** / 578 | **875** / 405 | **869** / 642 |
| ~32k (32,807) | **603** / 276 | **634** / 412 | **683** / 478 | **749** / 557 | **800** / 392 | **811** / 648 |
| ~128k (131,129) | **456** / 261 | **524** / 380 | **632** / 466 | **706** / 519 | **760** / 370 | **728** / 572 |
| ~400k (399,929) | **423** / 265 | **495** / 341 | **594** / 437 | **663** / 460 | **687** / 331 | **687** / 507 |

### Aggregate decode tok/s per run

| Context | C | White Whale M1/M2 | WW mean | vLLM V1b/V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|---:|
| ~4k | 1 | 422.5 / 422.7 | **422.6** | 284.8 / 270.6 | 277.7 | +52.2 % |
| ~4k | 2 | 597.5 / 598.1 | **597.8** | 433.1 / 404.1 | 418.6 | +42.8 % |
| ~4k | 3 | 719.2 / 715.7 | **717.5** | 552.4 / 510.2 | 531.3 | +35.0 % |
| ~4k | 4 | 793.9 / 797.3 | **795.6** | 625.9 / 586.1 | 606.0 | +31.3 % |
| ~4k | 5 | 856.3 / 855.4 | **855.8** | 423.0 / 428.6 | 425.8 | +101.0 % |
| ~4k | 6 | 905.7 / 899.2 | **902.5** | 708.8 / 696.1 | 702.4 | +28.5 % |
| ~25k | 1 | 449.5 / 450.4 | **450.0** | 281.6 / 270.3 | 276.0 | +63.0 % |
| ~25k | 2 | 614.3 / 615.9 | **615.1** | 427.1 / 416.1 | 421.6 | +45.9 % |
| ~25k | 3 | 731.4 / 733.6 | **732.5** | 490.8 / 521.7 | 506.2 | +44.7 % |
| ~25k | 4 | 812.6 / 815.9 | **814.2** | 576.9 / 579.1 | 578.0 | +40.9 % |
| ~25k | 5 | 879.8 / 870.6 | **875.2** | 407.0 / 403.7 | 405.3 | +115.9 % |
| ~25k | 6 | 873.0 / 865.6 | **869.3** | 639.5 / 643.8 | 641.6 | +35.5 % |
| ~32k | 1 | 603.2 / 602.8 | **603.0** | 272.5 / 279.4 | 276.0 | +118.5 % |
| ~32k | 2 | 633.9 / 634.9 | **634.4** | 419.2 / 404.8 | 412.0 | +54.0 % |
| ~32k | 3 | 682.0 / 683.7 | **682.9** | 497.1 / 458.4 | 477.8 | +42.9 % |
| ~32k | 4 | 748.5 / 748.8 | **748.6** | 568.5 / 544.6 | 556.6 | +34.5 % |
| ~32k | 5 | 797.3 / 802.8 | **800.1** | 393.7 / 389.4 | 391.5 | +104.3 % |
| ~32k | 6 | 810.9 / 811.5 | **811.2** | 650.1 / 645.0 | 647.6 | +25.3 % |
| ~128k | 1 | 456.1 / 456.5 | **456.3** | 270.0 / 251.9 | 260.9 | +74.9 % |
| ~128k | 2 | 524.2 / 523.5 | **523.9** | 380.8 / 379.0 | 379.9 | +37.9 % |
| ~128k | 3 | 632.6 / 632.0 | **632.3** | 440.1 / 492.3 | 466.2 | +35.6 % |
| ~128k | 4 | 705.8 / 705.4 | **705.6** | 525.4 / 512.2 | 518.8 | +36.0 % |
| ~128k | 5 | 759.8 / 760.1 | **759.9** | 368.8 / 372.1 | 370.5 | +105.1 % |
| ~128k | 6 | 728.1 / 727.4 | **727.8** | 587.2 / 557.1 | 572.2 | +27.2 % |
| ~400k | 1 | 423.6 / 423.1 | **423.4** | 277.6 / 252.9 | 265.3 | +59.6 % |
| ~400k | 2 | 495.6 / 495.4 | **495.5** | 350.9 / 330.8 | 340.9 | +45.4 % |
| ~400k | 3 | 593.7 / 594.0 | **593.8** | 438.8 / 435.5 | 437.1 | +35.8 % |
| ~400k | 4 | 662.9 / 663.8 | **663.4** | 472.9 / 447.5 | 460.2 | +44.2 % |
| ~400k | 5 | 686.8 / 688.1 | **687.5** | 330.6 / 332.2 | 331.4 | +107.5 % |
| ~400k | 6 | 686.5 / 687.5 | **687.0** | 495.5 / 518.1 | 506.8 | +35.6 % |


### Per-client decode tok/s

Mean over the clients of a cell and its two measured waves; the slowest client per wave is in [tables-matrix.md](../results/agents/session-cmp-20261221/tables-matrix.md).

| Context | C | White Whale M1/M2 | WW mean | vLLM V1b/V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|---:|
| ~4k | 1 | 422.5 / 422.7 | **422.6** | 284.8 / 270.6 | 277.7 | +52.2 % |
| ~4k | 2 | 342.2 / 343.3 | **342.7** | 222.0 / 210.1 | 216.1 | +58.6 % |
| ~4k | 3 | 327.6 / 329.2 | **328.4** | 186.9 / 178.3 | 182.6 | +79.8 % |
| ~4k | 4 | 274.8 / 278.1 | **276.4** | 159.9 / 153.2 | 156.6 | +76.6 % |
| ~4k | 5 | 240.6 / 240.4 | **240.5** | 86.1 / 87.4 | 86.7 | +177.2 % |
| ~4k | 6 | 207.8 / 209.2 | **208.5** | 121.0 / 119.9 | 120.5 | +73.1 % |
| ~25k | 1 | 449.5 / 450.4 | **450.0** | 281.6 / 270.3 | 276.0 | +63.0 % |
| ~25k | 2 | 368.1 / 369.4 | **368.7** | 216.6 / 217.0 | 216.8 | +70.1 % |
| ~25k | 3 | 295.3 / 297.0 | **296.1** | 178.1 / 178.2 | 178.2 | +66.2 % |
| ~25k | 4 | 249.9 / 251.9 | **250.9** | 150.1 / 150.7 | 150.4 | +66.8 % |
| ~25k | 5 | 218.8 / 218.2 | **218.5** | 85.9 / 83.5 | 84.7 | +157.9 % |
| ~25k | 6 | 184.6 / 183.6 | **184.1** | 113.3 / 113.5 | 113.4 | +62.4 % |
| ~32k | 1 | 603.2 / 602.8 | **603.0** | 272.5 / 279.4 | 276.0 | +118.5 % |
| ~32k | 2 | 399.9 / 400.7 | **400.3** | 218.5 / 209.3 | 213.9 | +87.1 % |
| ~32k | 3 | 313.9 / 313.8 | **313.9** | 175.3 / 164.4 | 169.8 | +84.8 % |
| ~32k | 4 | 260.8 / 259.5 | **260.1** | 147.7 / 145.8 | 146.8 | +77.2 % |
| ~32k | 5 | 223.8 / 223.8 | **223.8** | 81.9 / 80.5 | 81.2 | +175.6 % |
| ~32k | 6 | 189.5 / 190.6 | **190.0** | 114.0 / 112.6 | 113.3 | +67.7 % |
| ~128k | 1 | 456.1 / 456.5 | **456.3** | 270.0 / 251.9 | 260.9 | +74.9 % |
| ~128k | 2 | 325.4 / 324.6 | **325.0** | 197.8 / 197.6 | 197.7 | +64.4 % |
| ~128k | 3 | 264.1 / 264.2 | **264.2** | 166.0 / 170.8 | 168.4 | +56.9 % |
| ~128k | 4 | 219.6 / 219.0 | **219.3** | 138.1 / 141.5 | 139.8 | +56.9 % |
| ~128k | 5 | 190.3 / 190.3 | **190.3** | 78.3 / 78.7 | 78.5 | +142.5 % |
| ~128k | 6 | 164.3 / 164.3 | **164.3** | 105.1 / 103.9 | 104.5 | +57.2 % |
| ~400k | 1 | 423.6 / 423.1 | **423.4** | 277.6 / 252.9 | 265.3 | +59.6 % |
| ~400k | 2 | 286.9 / 286.7 | **286.8** | 192.9 / 174.5 | 183.7 | +56.1 % |
| ~400k | 3 | 243.9 / 243.5 | **243.7** | 159.9 / 152.9 | 156.4 | +55.8 % |
| ~400k | 4 | 209.4 / 209.4 | **209.4** | 124.4 / 124.0 | 124.2 | +68.6 % |
| ~400k | 5 | 178.3 / 178.9 | **178.6** | 73.1 / 72.2 | 72.7 | +145.7 % |
| ~400k | 6 | 155.8 / 154.7 | **155.3** | 91.8 / 91.5 | 91.7 | +69.4 % |


### First tokens and primes

| Context | Warm first token, median over C1–C6 (s), White Whale / vLLM | Six-prompt prime, last first token (s): White Whale M1 / M2 | 2026-12-16 White Whale | vLLM V1b / V2 |
|---|---|---:|---:|---:|
| ~4k | 0.22 / 0.31 | **2.3 / 2.3** | 2.7 / 2.7 | 3.9 / 3.7 |
| ~25k | 0.12 / 0.38 | 11.4 / 11.2 | 13.2 / 13.3 | **10.8 / 10.7** |
| ~32k | 0.17 / 0.39 | 3.9 / 3.9 | 4.6 / 4.5 | 3.9 / 3.9 |
| ~128k | 0.22 / 0.65 | **41.6 / 41.6** | 49.0 / 48.9 | 43.0 / 43.0 |
| ~400k | 0.31 / 1.35 | **117.2 / 117.3** | 136.3 / 136.8 | 126.1 / 125.7 |

- Only the ~4k prime is cold; each later prime restores the previous context's module and prefills the rest (~21k,
  ~7k, ~98k and ~269k tokens per client; [fixture](decode-matrix-20261216.md#fixture)). On 2026-12-16 vLLM finished
  the four later primes 8–19 % sooner; now White Whale is 3–7 % sooner at ~128k and ~400k, level at ~32k and 5 %
  slower at ~25k.

## Quality

Once, after N2's timed phases, not timed: the vLLM stack's `bench/run_quality.sh` at `7227aac` against White Whale's
OpenAI endpoint, then the harness needles (as in session cmp-20261220). vLLM's column is its 2026-12-20 run V2.

| Check | White Whale (N2) | vLLM (V2, 2026-12-20) |
|---|---|---|
| GSM8K first 200 (sandboxed probe) | 198 / 200 = 99.0 % | 197 / 200 = 98.5 % |
| HumanEval 164 (sandboxed) | 161 / 164 = 98.2 % | 160 / 164 = 97.6 % |
| Short-context sweep | 11 / 11 | 11 / 11 |
| Tool calls | OK | OK |
| Image input | 4 / 4 | 4 / 4 |
| Recipe needles ~100k / ~249k / ~448k | found / found / found | found / found / found |
| Harness needles 400k (`--seed 4102 --words 127000`) | 5 / 5 | 5 / 5 |
| Harness needles 100k, 400 / 2,000 tokens | 4 / 5, 4 / 5 | 4 / 5, 5 / 5 |

- The probe is single-turn (no decode-KV reuse): White Whale's 364 items equal its 2026-12-20 results item for item
  (`ok`, answer and output tokens), and the 400k needle answers are the same.
- Raw: `N2-quality.txt`, `N2-quality-probe.jsonl`, `N2-qneedles-*.jsonl` in `cmp/`.

## Faults, disk, Xid

| Check | Result |
|---|---|
| Kernel Xid count | 0 before and after every boot (five boots including the aborted start) |
| Fatal log lines, hangs, GPU cores, request errors, client failures | none |
| MoE allocation OOM retries | 201 / 211 lines (N1 / N2), 25 / 22 (M1 / M2), all recovered (`exhausted=0`); 2026-12-20 64 / 74, 2026-12-16 12 per matrix run |
| Pooled-scratch recoveries | 68 / 67 lines (N1 / N2); 2026-12-20 10,548 / 11,275 |
| `/home` free | 905 GiB at the start and the end; lowest 841 GiB (N2's prefix tier, deleted after it) |
| Production | down 02:14:54 – 02:15:51 (aborted start) and 02:17:52 – 04:54:53 (2 h 37 min) |

- The MoE OOM retries tripled against 2026-12-20 on the suite and doubled on the matrix; every one recovered, and the
  rows they fall in are faster than on 2026-12-20. Where they occur was not analysed (raw: `*.server.log.gz`).

## What changed during the session

| When | Change | Why |
|---|---|---|
| 02:14 – 02:17 | First start aborted 40 s into N1's boot, before any request; the session restarted at 02:17 ([aborted-start/](../results/agents/session-cmp-20261221/aborted-start/)) | The new worktree had no `deploy/.env`, the bridge to the workstation's env file that holds the key: the idle check read production's `/metrics` with no key (401, treated as idle) and the bench clients would have run without one. `deploy/.env` copied from session cmp-20261220's worktree (no key in it) |

- Production had been up 16 minutes and idle when the aborted start stopped it at 02:14; the restart's idle check read
  `/metrics` normally (no request in flight).

## Production at the end

| Item | Value |
|---|---|
| Restore | the driver's `EXIT` trap, `model-cli llm switch white-whale` (every `WW_*` stripped), 04:54:53; `/health` 200 at 04:56:13 |
| Container / image | `white-whale` on `white-whale:latest` (`sha256:29469fd857ad`, `c346924`), unchanged |
| Flags | the restored container's `WW_*` / `CUDA_*` environment equals the pre-session record ([before](../results/agents/session-cmp-20261221/cmp/production-before.env), [after](../results/agents/session-cmp-20261221/cmp/production-after.env)), `WW_PREFIX_OWN_OUTPUT_KV=1` among them |
| Images built | none |

## Raw data

[`results/agents/session-cmp-20261221/`](../results/agents/session-cmp-20261221/): `run.log` (the driver), `session.out`,
`host-check-*.txt`, `host-settings-*.txt`, `arm-*.out`, `matrix-*.out`, `aborted-start/`;

- `cmp/`: per suite run `<run>.meta`, `.env` / `.envdiff`, `.ambient`, `.smi.csv`, `.vram`, `.server.log.gz`, client
  JSONL per fixture, `/metrics` snapshots, `host-state-<run>-<phase>.txt`; `runs.jsonl`, `app_runs.jsonl` (with
  cmp-20261220's V1 / V2 recomputed by the same scripts), the table files, `hashes.txt`, the quality outputs;
- `runs/`: per matrix run the same files and per context `<run>-<ctx>-prime.jsonl`, `-c1.jsonl` … `-c6.jsonl`;
  `tables-matrix.md`, `matrix.json`, `matrix-summary.txt`, `matrix-hashes.txt` in the session directory.

## Release and roll (2026-12-21)

After the session: records merged to `main` (`afbaa069`, CI green), tagged `v1.5.0` on that commit and released.

| Item | Value |
|---|---|
| Engine code | `main` = `white-whale:c346924`: no difference under `src/`, `native/`, `ww-top/`, `plans/`, `build.rs`, `Cargo.*`, `Dockerfile`, `deploy/Dockerfile.source` |
| Release workflow | run 50868248748, green; GitHub Release "White Whale v1.5.0" with the CHANGELOG section |
| Published image | `ghcr.io/theogravity/white-whale:1.5.0` = `1.5` = `latest`, digest `sha256:2645e531f452`, revision label `afbaa069` |
| Production | no roll needed: `white-whale:latest` = `c346924` (the release's engine), container `white-whale` healthy, `WW_PREFIX_OWN_OUTPUT_KV=1` in `/admin/flags`, `/metrics` `own_output.kv` true, Xid 0 |
| Chat through LiteLLM | two turns on `DeepSeek V4.1 Flash` (a code word, then the same word spelled backwards), both `finish: stop` and correct ([production-after-release-chat.json](../results/agents/session-cmp-20261221/production-after-release-chat.json)) |

