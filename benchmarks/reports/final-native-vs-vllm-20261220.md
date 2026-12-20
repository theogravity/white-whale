# White Whale vs vLLM on the 1214 pack, session cmp-20261220 (2026-12-20)

One GPU session on the benchmark workstation, 2026-12-20 00:49 – 05:34 PST (host clock). It repeated session cmp-1214's
Part 2 ([report](final-native-vs-vllm-20261215.md)) on the current production image, so the published comparison
comes from one session with both engines measured. For readers of [BENCHMARKS.md](../../BENCHMARKS.md), which carries
the current numbers, and of the [ledger](../experiment-ledger.md).

Code: branch `session/cmp-20261220` from `origin/main` `aea8abf9` (worktree `/home/theo/src/ww-cmp2`). Plan:
[cmp-20261220](../harness/plans/cmp-20261220.md). Raw data: [results/agents/session-cmp-20261220/](../results/agents/session-cmp-20261220/).
CPU socket power cap 225 W, read from `/sys/class/hwmon/hwmon5/power1_cap` before every run. Noise band for C6
decode: ±8 %.

**Verdict:**

- **White Whale wins every decode row again**, within 1.2 % of cmp-1214 on its own side: C1 404k +10.3 %, C6 404k
  +37.8 %, 25.6k edits +56 / +53 %, short decode +33 to +66 %, 400k essays +53 % (second pass). Also warm repeats
  (−47 to −73 %), cached-context restores (0.84 against 1.38 s), user turns (−20 %) and boot time.
- **Cold single prompts: the five prompt-path flags close the gap.** White Whale 4.12 / 12.85 / 33.82 s at 60k / 196k /
  505k (cmp-1214: 4.57 / 14.71 / 39.59 s). Against vLLM run V1, whose page cache matched cmp-1214's: +5.8 % at 60k
  (vLLM faster), −0.2 % at 196k, −5.4 % at 505k (White Whale faster). The two-run means say −10 / −15 / −19 %, but
  vLLM's V2 ran with a depleted page cache ([below](#vllm-and-the-engram-page-cache)).
- **New regression on White Whale: the six-client cold prime and the essays' cold prime are ~25 % slower than in
  cmp-1214** (225.8 against 180.2 s; 227.1 against 181.6 s), in both runs. Free VRAM sat near zero during both
  phases, with ~4,400 pooled-scratch recoveries each (cmp-1214: 2–16). The second cold 6 x 404k wave, on code
  histories, got 11 % faster (160.3 against 180.7 s) ([six-client cold prefill](#six-client-cold-prefill-regressed)).
- **vLLM still wins** the six-client prime's last first token against V1 (195.1 s against 225.8 s), the essays' cold
  prime, planning decode at seed 20261210 (−6.0 %) and C3 (−19.1 %), the six cold 25.6k edits sharing a prefix
  (2.42 against 2.94 s) and the first client of the burst (45.3 against 225.7 s).
- **Now level:** planning T = 0 (−0.8 %) and T = 1 seed 1000 (−0.6 %); tool-turn TTFT 0.175 against 0.178 s.
- **Quality equal within a few items** (greedy, thinking off): GSM8K-200 99.0 against 98.5 %, HumanEval-164 98.2
  against 97.6 %, image input 4 / 4 on both engines (White Whale serves images since v1.3.0). Needles 400k 5 / 5 both.
- **White Whale's outputs equal cmp-1214's** on every hashed fixture (N1 = N2 = cmp-1214 N1), so the speed changes
  come with identical text.
- **No faults:** Xid 0 before and after every boot; no fatal log line, hang or request error.
- **Production at the end:** restored by the session driver with the rotation tool at 05:33 – 05:34 (`white-whale:latest`
  = `3688164`, `/health` 200, flags equal to the pre-session record). At 05:36 another agent's session took the GPU
  job lock and stopped it ([production at the end](#production-at-the-end)).

## Setup

| Item | Value |
|---|---|
| Session driver | [`session.sh`](../results/agents/session-cmp-20261220/session.sh): one process held the GPU job lock (fd 9) from 00:49 to 05:34; idle check, production recorded and stopped with the rotation tool, arms `N1 V1 N2 V2` through [`arm.sh`](../results/agents/session-cmp-20261220/arm.sh), production restored by its `EXIT` trap |
| Run script | cmp-1214's [`final.sh`](../results/agents/session-cmp-20261220/cmp/final.sh), fixtures unchanged; new paths, and `ambient()` also records the CPU cap and the GPU application clocks |
| Image | `white-whale:3688164` (`sha256:dd0247d06552`, revision `3688164e`) = `white-whale:latest`, production's image; no image built |
| Side monitor | [`kcompact_sampler.sh`](../results/agents/session-cmp-20261220/kcompact_sampler.sh) from 01:14 (kcompactd CPU time and compaction counters every 30 s): kcompactd was at 100 % CPU in a one-off `top` sample during N1; it used ~8 min of CPU from 01:14 to the end |
| `/home` | 893 GiB free at the start and at the end |

| Time (PST) | Stage |
|---|---|
| 00:49 | session start; production idle, recorded, stopped (`model-cli llm stop`) |
| 00:49 – 01:55 | N1 (White Whale) |
| 01:55 – 03:01 | V1 (vLLM) |
| 03:01 – 04:12 | N2 (White Whale), quality 04:07 – 04:12 |
| 04:12 – 05:33 | V2 (vLLM), quality 05:27 – 05:33 |
| 05:33 – 05:34 | production restored (`model-cli llm switch white-whale`), `/health` 200 |

## Method

| | White Whale | vLLM |
|---|---|---|
| Stack | `white-whale:3688164` (`v1.3.0` code plus the five prompt-path flags' code; production since 2026-12-19) | [deepseek-flash-v4.1-dual-rtx-6000](https://github.com/theogravity/deepseek-flash-v4.1-dual-rtx-6000) at `7227aac` (clean; README-only commits since cmp-1214's `03ce658b`). Image `dsv41-flash-1214-exl3-3bpw-sm120-lmcache` (`sha256:3689a42b8a15`), compose `compose/docker-compose.yml` (sha256 `774ae611f18d34e7`): both as in cmp-1214 |
| Configuration | Production's own flags: the 224 `WW_*` values of the running production container (key, setup names and build revision excluded; [native-flags.env](../results/agents/session-cmp-20261220/cmp/native-flags.env)) as boot arguments, among them `WW_PROMPT_SYNC_DIET=1`, `WW_PROMPT_FUSE_CHAIN=1`, `WW_ROUTE_READ_SM=1`, `WW_HOT_BEFORE_COLD=1`, `WW_X_PUSH_EARLY=2`, `WW_COLD_PLAN=/plans/cold-planning-1214.json` | The compose file unchanged, plus an override that only sets `DSV41_LMCACHE_DIR` to a fresh directory per run (deleted after it) |
| Added for the run | `WW_STEP_TIMING=1`, `WW_MOE_STATS=0`, GPU core dumps, the hang watchdog, a fresh prefix tier; `WW_PREFIX_TURN_STEPS=1`, `WW_IDLE_OWN_OUTPUT=1`, `WW_DEFAULT_MAX_TOKENS=65536` | Nothing |
| Boot check | Bench container env against production ([N1.envdiff](../results/agents/session-cmp-20261220/cmp/N1.envdiff)): only the observability pin, the core-dump names and `WW_DEFAULT_MAX_TOKENS` differ | — |

- **`WW_DEFAULT_MAX_TOKENS`:** the production container found at the start (started 00:42 by an earlier harness
  restore, not by the rotation tool) had it empty (engine default); the bench boots used 65536, the rotation tool's
  value and cmp-1214's. Every fixture sends its own output limit, so this does not change a measured row.
- **Sequence per run:** as in cmp-1214 (warm-up, prime, C6 / C1 404k, 25.6k edits, 100k needles, single prompts a /
  w / b, short decode, 400k essays twice, 400k needles, agent turns, app fixture), then the quality phase after N2 and
  V2 (not timed).
- **Same for both:** GPUs 1 and 2 (600 W limit, no clock lock, max SM clock 3,090 MHz; peak 511–513 W White Whale,
  542–553 W vLLM; ≤ 54 °C; median busy SM clock 2,790 / 2,835–2,842 MHz); GPU 0 ran Elephant-1 and the desktop; port
  8001 and the same key; CPU socket cap 225 W (225000000 µW before every run).
- **Δ %** = (White Whale mean − vLLM mean) ÷ vLLM mean. For time rows a negative Δ means White Whale is faster; for
  rate rows a positive Δ means White Whale is faster.

## Results

Tables: [`two_run_tbl.py`](../results/agents/session-cmp-20261220/cmp/two_run_tbl.py) →
[`tables-two-run.md`](../results/agents/session-cmp-20261220/cmp/tables-two-run.md) (from
[`tables-final.txt`](../results/agents/session-cmp-20261220/cmp/tables-final.txt) and
[`tables-app.txt`](../results/agents/session-cmp-20261220/cmp/tables-app.txt)); prefill rates and the Δ against V1:
[`extra_tbl.py`](../results/agents/session-cmp-20261220/cmp/extra_tbl.py) →
[`tables-extra.md`](../results/agents/session-cmp-20261220/cmp/tables-extra.md).

| Fixture | White Whale N1 / N2 | WW mean | vLLM V1 / V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|
| Cold TTFT 60k (s, mean of seed sets a and b) | 4.12 / 4.11 | **4.12** | 3.89 / 5.23 | **4.56** | -9.8 % |
| Cold TTFT 196k (s) | 12.86 / 12.84 | **12.85** | 12.87 / 17.31 | **15.09** | -14.8 % |
| Cold TTFT 505k (s) | 33.80 / 33.83 | **33.82** | 35.75 / 47.21 | **41.48** | -18.5 % |
| Warm exact-repeat TTFT 60k (s) | 0.100 / 0.082 | **0.091** | 0.169 / 0.176 | **0.172** | -47.2 % |
| Warm exact-repeat TTFT 196k (s) | 0.077 / 0.079 | **0.078** | 0.258 / 0.256 | **0.257** | -69.7 % |
| Warm exact-repeat TTFT 505k (s) | 0.108 / 0.109 | **0.108** | 0.417 / 0.381 | **0.399** | -72.9 % |
| Six-client 404k cold prime: last first token (s) | 226.0 / 225.6 | **225.8** | 195.1 / 235.0 | **215.1** | +5.0 % |
| Six-client 404k cold prime: mean TTFT (s) | 225.9 / 225.5 | **225.7** | 122.0 / 140.2 | **131.1** | +72.1 % |
| Six-client 404k cold prime: first client's TTFT (s) | 225.8 / 225.5 | **225.7** | 45.4 / 45.2 | **45.3** | +398.3 % |
| Prime aggregate prefill rate (tok/s) | 10,724 / 10,743 | **10,734** | 12,421 / 10,315 | **11,368** | -5.6 % |
| Second cold 6 x 404k prefill (C6 wave 0, last first token, s) | 160.8 / 159.8 | **160.3** | 182.6 / 233.3 | **208.0** | -22.9 % |
| C1 404k coding decode, mean of waves 1-2 (tok/s) | 317.7 / 316.8 | **317.2** | 291.5 / 283.9 | **287.7** | +10.3 % |
| C1 404k step (ms) | 17.25 / 17.29 | **17.27** | 17.76 / 17.90 | **17.83** | -3.1 % |
| C1 404k tokens per step | 5.49 / 5.49 | **5.49** | 5.19 / 5.09 | **5.14** | +6.9 % |
| C6 404k coding decode, mean of waves 1-2 (tok/s) | 592.6 / 591.7 | **592.1** | 428.6 / 430.8 | **429.7** | +37.8 % |
| C6 404k step from client spans (ms) | 43.4 / 43.5 | **43.4** | 67.8 / 68.2 | **68.0** | -36.2 % |
| C6 404k tokens per step per sequence | 4.29 / 4.29 | **4.29** | 4.85 / 4.90 | **4.87** | -12.0 % |
| C6 404k first token after the prime, slowest client (s) | 0.69 / 0.69 | **0.69** | 1.62 / 2.03 | **1.83** | -62.2 % |
| C1 404k first token (s) | 0.13 / 0.13 | **0.13** | 0.40 / 0.36 | **0.38** | -65.3 % |
| 25.6k edits C1, measured wave (tok/s) | 453.2 / 452.8 | **453.0** | 299.6 / 281.5 | **290.6** | +55.9 % |
| 25.6k edits C6, measured wave (tok/s) | 882.0 / 887.4 | **884.7** | 581.5 / 574.6 | **578.0** | +53.0 % |
| Six concurrent cold 25.6k edits sharing a prefix (C6 wave 0), slowest first token (s) | 2.92 / 2.96 | **2.94** | 2.37 / 2.48 | **2.42** | +21.3 % |
| 25.6k edits C6, measured wave, median first token (s) | 0.23 / 0.28 | **0.25** | 0.60 / 0.58 | **0.59** | -57.2 % |
| Short coding decode C1, median of 6 waves (tok/s) | 461.6 / 459.7 | **460.7** | 285.0 / 270.6 | **277.8** | +65.8 % |
| Short coding decode C4 (tok/s) | 827.3 / 827.8 | **827.6** | 575.2 / 577.6 | **576.4** | +43.6 % |
| Short coding decode C6 (tok/s) | 875.7 / 873.3 | **874.5** | 662.6 / 653.6 | **658.1** | +32.9 % |
| 400k essays pass 1: cold prime of six ~401k (s) | 227.6 / 226.7 | **227.1** | 170.1 / 222.6 | **196.4** | +15.7 % |
| 400k essays pass 1: decode, mean of 2 waves (tok/s) | 315.4 / 315.1 | **315.3** | 149.7 / 146.2 | **147.9** | +113.1 % |
| 400k essays pass 2: restore six cached ~401k (s) | 0.86 / 0.81 | **0.84** | 1.36 / 1.41 | **1.38** | -39.6 % |
| 400k essays pass 2: decode, mean of 2 waves (tok/s) | 337.9 / 338.2 | **338.1** | 226.9 / 215.6 | **221.2** | +52.8 % |
| 400k needles: hits of 5 | 5 / 5 | **5** | 5 / 5 | **5** | +0.0 % |
| 400k needles: mean s per request | 29.1 / 29.2 | **29.2** | 29.8 / 38.0 | **33.9** | -14.0 % |
| Planning C1, T = 0 (tok/s) | 197.4 / 197.1 | **197.3** | 197.2 / 200.6 | **198.9** | -0.8 % |
| Planning C1, T = 1, seed base 1000 (tok/s) | 184.6 / 186.9 | **185.7** | 186.7 / 187.0 | **186.8** | -0.6 % |
| Planning C1, T = 1, seed base 20261210 (tok/s) | 179.2 / 182.2 | **180.7** | 194.4 / 190.4 | **192.4** | -6.0 % |
| Planning C3, T = 1, aggregate (tok/s) | 241.8 / 247.5 | **244.7** | 309.7 / 295.1 | **302.4** | -19.1 % |
| Default (code) set C1, T = 0 (tok/s) | 652.8 / 655.6 | **654.2** | 324.2 / 307.2 | **315.7** | +107.2 % |
| Default set C1, T = 1, seed base 20261210 (tok/s) | 233.4 / 237.3 | **235.3** | 252.7 / 236.7 | **244.7** | -3.8 % |
| Agent turns: tool turns, median TTFT (s) | 0.175 / 0.175 | **0.175** | 0.175 / 0.180 | **0.178** | -1.6 % |
| Agent turns: user turns, median TTFT (s) | 0.199 / 0.198 | **0.199** | 0.248 / 0.249 | **0.249** | -20.2 % |
| Agent turns: all requests, median TTFT (s) | 0.162 / 0.157 | **0.160** | 0.187 / 0.197 | **0.192** | -16.7 % |
| Boot to serving (s) | 79 / 95 | **87** | 329 / 318 | **324** | -73.1 % |

- Cold single prompts: the mean of seed sets a and b per run.
- **Default (code) set at T = 0 (+107 %) is a text effect**, as in cmp-1214: both engines hit the output limit on every
  task, and White Whale's greedy text repeats on three of five tasks, where its lookup drafter accepts 17.3 of 20.9
  proposed tokens per step (vLLM 4.1–4.3 of 5). The row compares two different texts.
- Planning and default-set rows decode different texts on the two engines (sampler, rng, thinking enablement).
  Thinking tokens per task, planning T = 1 seed 20261210: White Whale 17.2k, vLLM 10.5k / 7.8k.
- Drafts per step on the app fixture (White Whale accepted / proposed; vLLM accepted of 5):

  | Arm | White Whale | vLLM V1 / V2 |
  |---|---|---|
  | Planning T = 0 | 2.19 / 3.34 | 2.27 / 2.39 |
  | Planning T = 1, seed 1000 | 2.04 / 3.20 | 2.01 / 2.11 |
  | Planning T = 1, seed 20261210 | 1.89 / 3.00 | 2.15 / 2.17 |
  | Planning C3, T = 1 | 1.71–1.73 / 2.6 | 2.12 / 2.14 |

- Agent turns: 6 tool, 8 user and 15 `repeat` requests per White Whale run (the repeats, 0.070 / 0.074 s median, are
  not in the rows); vLLM 24 / 18 tool and 8 user turns.

### Prefill rows against V1

vLLM's two runs differ by 18.5–29.4 % on every prefill-dominated row; its decode rows agree within 0.4–6.2 %. V2 ran with
its Engram tables 40–43 % resident, V1 with 71–73 % (cmp-1214: 64–78 %). V1's cold prompts (3.89 / 12.87 / 35.75 s)
match cmp-1214's vLLM (3.88 / 12.89 / 36.06 s). The rows below give the Δ against V1 beside the two-run means.

| Row | WW N1 / N2 | WW mean | vLLM V1 / V2 | vLLM mean | Δ % (means) | Δ % against V1 |
|---|---:|---:|---:|---:|---:|---:|
| Cold prefill rate 60k (tok/s) | 14,601 / 14,608 | **14,604** | 15,446 / 11,490 | **13,468** | +8.4 % | -5.5 % |
| Cold prefill rate 196k (tok/s) | 15,223 / 15,237 | **15,230** | 15,202 / 11,309 | **13,255** | +14.9 % | +0.2 % |
| Cold prefill rate 505k (tok/s) | 14,944 / 14,932 | **14,938** | 14,130 / 10,700 | **12,415** | +20.3 % | +5.7 % |
| Cold TTFT 60k (s) | 4.12 / 4.11 | **4.12** | 3.89 / 5.23 | **4.56** | -9.8 % | +5.8 % |
| Cold TTFT 196k (s) | 12.86 / 12.84 | **12.85** | 12.87 / 17.31 | **15.09** | -14.8 % | -0.2 % |
| Cold TTFT 505k (s) | 33.80 / 33.83 | **33.82** | 35.75 / 47.21 | **41.48** | -18.5 % | -5.4 % |
| Six-client 404k prime: last first token (s) | 226.0 / 225.6 | **225.8** | 195.1 / 235.0 | **215.1** | +5.0 % | +15.7 % |
| Prime aggregate prefill rate (tok/s) | 10,724 / 10,743 | **10,734** | 12,421 / 10,315 | **11,368** | -5.6 % | -13.6 % |
| Second cold 6 x 404k (C6 wave 0, s) | 160.8 / 159.8 | **160.3** | 182.6 / 233.3 | **208.0** | -22.9 % | -12.2 % |
| 400k essays pass 1: cold prime (s) | 227.6 / 226.7 | **227.1** | 170.1 / 222.6 | **196.4** | +15.7 % | +33.5 % |
| 400k needles: mean s per request | 29.1 / 29.2 | **29.2** | 29.8 / 38.0 | **33.9** | -14.0 % | -2.3 % |

- Read with the page-cache table ([below](#vllm-and-the-engram-page-cache)). The V1 column is the like-for-like
  comparison with cmp-1214; the means are the method's statistic and stay in the tables.

### Six-client cold prefill regressed

| Fixture (White Whale, mean of two runs) | cmp-1214 (`6e82f9a`) | This session (`3688164`) | Change |
|---|---:|---:|---:|
| Six-client 404k prime, last first token (s) | 180.2 | 225.8 | +25.3 % |
| 400k essays pass 1, cold prime of six ~401k (s) | 181.6 | 227.1 | +25.1 % |
| Second cold 6 x 404k, code histories (C6 wave 0, s) | 180.7 | 160.3 | −11.3 % |
| Six cold 25.6k edits sharing a prefix, slowest first token (s) | 2.68 | 2.94 | +9.7 % |
| Cold single prompts 60k / 196k / 505k (s) | 4.57 / 14.71 / 39.59 | 4.12 / 12.85 / 33.82 | −10 / −13 / −15 % |

Free VRAM (1 s samples of `memory.free`, MiB, GPU 1 / GPU 2) and pooled-scratch recoveries in the server log:

| Run | Prime: lowest free | Prime: median free | Essays pass 1: lowest / median free | Pooled-scratch recoveries, prime / essays / whole run |
|---|---:|---:|---:|---:|
| cmp-1214 N1 | 542 / 1,306 | 1,766 / 1,738 | 492–774 / 1,660–1,692 | 5 / 12 / 274 |
| cmp-1214 N2 | 634 / 916 | 1,966 / 1,782 | 572–1,000 / 1,640–1,692 | 2 / 16 / 370 |
| N1 | 6 / 550 | 778 / 610 | 58–436 / 1,168–1,246 | 4,396 / 4,426 / 10,548 |
| N2 | 28 / 514 | 758 / 614 | 38–450 / 784–1,178 | 4,395 / 4,601 / 11,275 |

- The coding wave between the two (C6 wave 0) had no recovery and ~1.5 GiB free; it got faster.
- The outputs are unchanged (prime, essays and every other hash equal cmp-1214's), so this is a speed regression only.
- Not isolated here: the 2026-12-19 brackets that promoted the five flags measured single cold prompts only, never the
  six-client prime or the essays. Which flag, or which interaction with the cold plan, needs the extra ~1 GiB per GPU
  is an open item in the [ledger](../experiment-ledger.md#open-items-2026-12-09).
- The six concurrent cold 25.6k edits (+9.7 %) may share the cause; not checked.

### Against cmp-1214

| Row | White Whale cmp-1214 → now | vLLM cmp-1214 → V1 / V2 |
|---|---|---|
| Cold TTFT 60k / 196k / 505k (s) | 4.57 / 14.71 / 39.59 → 4.12 / 12.85 / 33.82 | 3.88 / 12.89 / 36.06 → 3.89 / 12.87 / 35.75 and 5.23 / 17.31 / 47.21 |
| Six-client 404k prime, last first token (s) | 180.2 → 225.8 | 186.3 → 195.1 / 235.0 |
| C1 / C6 404k decode (tok/s) | 317.4 / 593.2 → 317.2 / 592.1 | 282.1 / 436.8 → 291.5 / 428.6 and 283.9 / 430.8 |
| Planning T = 1, s1000 / s20261210 (tok/s) | 187.6 / 182.7 → 185.7 / 180.7 | 190.5 / 203.8 → 186.8 / 192.4 (means) |
| Planning C3 aggregate (tok/s) | 254.6 → 244.7 | 319.0 → 302.4 (means) |
| Tool / user turn median TTFT (s) | 0.191 / 0.224 → 0.175 / 0.199 | 0.174 / 0.236 → 0.178 / 0.249 |

- White Whale's decode rows are within 1.2 % of cmp-1214 (same text, same step times); planning T = 1 is within
  1.1 %. Planning C3 is −3.9 %; its texts are not deterministic (N1 ≠ N2 in both sessions).
- vLLM's planning rows are 2–6 % lower than in cmp-1214; its texts differ from run to run.

### vLLM and the Engram page cache

Both engines read the two int4 Engram tables (shards 47 and 48, 55.5 GB each) through the page cache. Snapshots
(`fincore`, `/proc/pressure`, `free`; [host-state files](../results/agents/session-cmp-20261220/cmp/)), share of both
shards resident:

| Run | At serving | After the shard read | After the prime | After the cold prompts | At the end | Read time (s) | IO stall, full avg300, after the prime / prompts | Free memory after the prime (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| N1 | 99.6 % | 100.0 % | 100.0 % | 100.0 % | 99.8 % | 6.8 | 1.88 / 0.55 % | 15 |
| V1 | 0.0 % | 0.8 % | 72.7 % | 71.0 % | 71.8 % | 20.4 | 5.31 / 2.45 % | 11 |
| N2 | 88.7 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 27.0 | 2.60 / 0.79 % | — |
| V2 | 0.0 % | 1.1 % | 42.8 % | 41.8 % | 40.1 % | 15.9 | 15.46 / 20.00 % | 2 |

- **The pre-run read again did not warm vLLM** (0.8 / 1.1 % resident right after it), as in cmp-1214.
- **V2's cache was colder than V1's and cmp-1214's.** Its prime left 43 % resident (V1 73 %, cmp-1214 65–73 %), and
  the IO full stall stayed at 15–20 % (V1 2–5 %).
- **Likely cause: another agent's build ran on the host through V2.** A `tools/ww_build.sh` build from the worktree
  `/home/theo/src/ww-prime` (scope `ww-build-784163`) ran 04:12:00 – 05:34:08 (V2: 04:12:01 – 05:33:12). The
  wrapper froze it inside the timed windows only (4 min 26 s CPU, 4.1 GiB memory peak); its memory and file reads
  between the windows compete with the Engram pages. Not proven; no build ran during N1, V1 or N2.
- At N2's start the host load average was 18–22 (other agents' work); N2's decode and cold-prefill rows agree with
  N1's within 0.6 %.
- The two-boot rule allows no third vLLM run, so V2 stays in the means; the [V1 column](#prefill-rows-against-v1)
  shows the comparison at cmp-1214's cache state.

### Quality

Once per engine, after the timed phases of N2 and V2, not timed: the vLLM repository's `bench/run_quality.sh` at
`7227aac` (unchanged since `03ce658b`) against each engine's OpenAI endpoint, then the harness needles
(`tools/needles.py`). Greedy, thinking off for the probe; the needles run with the server's default thinking.

| Check | White Whale (N2) | vLLM (V2) |
|---|---|---|
| GSM8K first 200 (sandboxed probe) | **198 / 200 = 99.0 %** | 197 / 200 = 98.5 % |
| HumanEval 164 (sandboxed) | **161 / 164 = 98.2 %** | 160 / 164 = 97.6 % |
| Short-context sweep | 11 / 11 | 11 / 11 |
| Tool calls | OK | OK |
| Image input | 4 / 4 | 4 / 4 |
| Recipe needles ~100k / ~249k / ~448k | found / found / found | found / found / found |
| Harness needles 400k (`--seed 4102 --words 127000`) | 5 / 5 | 5 / 5 |
| Harness needles 100k, 400 tokens | 4 / 5 | 4 / 5 |
| Harness needles 100k, 2,000 tokens | 4 / 5 | **5 / 5** |

- The probes differ on two items of 364, the same two as in cmp-1214: GSM8K item 100 and HumanEval/32 (vLLM fails
  both). Both fail GSM8K items 93 and 119 and HumanEval/132, /140, /145. Both engines' probe results equal their cmp-1214
  results item for item.
- Both engines miss the 100k needle at depth 0.05 with an empty answer at 400 tokens; at 2,000 tokens vLLM found it this
  time, White Whale did not (as in cmp-1214, where both missed it).
- Image input: White Whale serves images since v1.3.0 (cmp-1214 ran a text-only image and failed this check).
- Raw: `N2-quality.txt`, `V2-quality.txt`, the per-item `*-quality-probe.jsonl`, `*-qneedles-*.jsonl`.

### Stability

- **White Whale bit-exactness:** N1 = N2 on every hashed fixture, and both equal cmp-1214's N1: prime 6/6 = `PRIME_REF`;
  C6 404k 18/18 and C1 3/3 = `A1_TURN1`; 25k C6 2/2 = `REF25`; single prompts, warm repeats, short decode, essays,
  100k (`NEEDLE_REF`) and 400k needles; planning T = 0 `402902b977b2`, planning and default sets at T = 0 and T = 1.
  Planning C3 T = 1 is not deterministic (N1 ≠ N2, as in cmp-1214).
- **vLLM:** prime, 100k and 400k needles, the essays' prime and the cold set-a prompts identical across V1 / V2; most
  decode fixtures, the set-b prompts and the T = 0 app sets differ between runs.
- **Run-to-run spread** (|run 1 − run 2| ÷ mean):

  | Engine | Rows | Spread |
  |---|---|---|
  | White Whale | every decode and cold-prefill row | ≤ 0.6 % |
  | White Whale | planning and default sets, agent turns, warm repeat 196k / 505k | ≤ 3.1 % |
  | White Whale | boot / essays restore / warm repeat 60k / 25.6k C6 median first token | 18.4 / 6.0 / 19.8 / 19.6 % |
  | vLLM | C1, C6, 25.6k C6, short C4 / C6, essays pass 1 decode | ≤ 2.6 % |
  | vLLM | 25.6k C1, short C1, essays pass 2, planning and default sets | 0.2–6.5 % |
  | vLLM | prefill-dominated rows (cold prompts, prime, second wave, essays prime, 400k needles) | 18.5–29.4 % (V2's page cache) |

### Faults, disk, Xid

| Check | Result |
|---|---|
| Kernel Xid count | 0 before and after every boot |
| Fatal log lines, hangs, GPU cores, request errors | none |
| White Whale MoE allocation OOM retries | 64 / 74 lines (N1 / N2), all recovered (`exhausted=0`); cmp-1214 109 / 121 |
| White Whale pooled-scratch recoveries | 10,548 / 11,275 lines, ~85 % of them in the two six-client cold prefills ([above](#six-client-cold-prefill-regressed)) |
| vLLM preemptions | 0 |
| Client failures | V1 / V2: the prime client's exact-length check (vLLM renders the six prompts 26 tokens shorter each), as in every vLLM run; timing unaffected |
| `/home` free | 893 GiB at the start, lowest 828 GiB (N2's prefix tier, deleted after it) |
| Production | down 00:49 – 05:33 PST (4 h 44 min) for this session |

### What was dropped

- Nothing from cmp-1214's Part 2 sequence. Part 1 was not part of this session.
- The LiteLLM-route agent-turn arms (`lite`), as in sessions V and cmp-1214.
- A third vLLM run to replace V2 (the two-boot rule).
- The GPU application clock query: `nvidia-smi` reports it as deprecated on this driver; current, maximum and median
  busy clocks are recorded instead.

### Production at the end

| Item | Value |
|---|---|
| Restore | the session driver's `EXIT` trap, `model-cli llm switch white-whale` (`MODEL_CLI_NO_UPDATE=1`, every `WW_*` stripped), 05:33:13; `/health` 200 at 05:34:48 |
| Container / image | `white-whale` on `white-whale:latest` (`sha256:dd0247d06552`, `3688164`), unchanged |
| Flags | the restored container's `WW_*` values equal the pre-session record ([before](../results/agents/session-cmp-20261220/cmp/production-before.env), [after](../results/agents/session-cmp-20261220/cmp/production-after.env)), except `WW_DEFAULT_MAX_TOKENS` (empty before, 65536 after: the rotation tool's value) and engine defaults that the earlier harness launch passed explicitly and the rotation tool does not |
| After 05:36 | another agent's session (worktree `/home/theo/src/ww-prime`) took the GPU job lock at 05:36:24 and stopped production for a flags-off bracket on the same image. The chat check through LiteLLM therefore reached that session's loading engine (503, [attempt](../results/agents/session-cmp-20261220/production-after-chat-attempt.json)); that session's harness restores production at its end |
| vLLM | container `dsv41-flash-exl3` down; `~/.cache/dsv41-flash-1214-exl3` kept (its own `lmcache/` tier untouched; the per-run tiers deleted) |

## Raw data

[`results/agents/session-cmp-20261220/`](../results/agents/session-cmp-20261220/): `run.log` (the session driver),
`kcompact.log`, `arm-*.out`; in `cmp/`: per run `<run>.meta`, `.env` / `.envdiff`, `.ambient`, `.smi.csv`, `.vram`,
`.server.log.gz`, client JSONL per fixture, `/metrics` or vLLM Prometheus snapshots, `host-state-<run>-<phase>.txt`;
`runs.jsonl`, `app_runs.jsonl`, the four table files and the quality outputs.
