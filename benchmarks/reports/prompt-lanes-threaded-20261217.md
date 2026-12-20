# Session prompt-lanes-threaded: threaded issue and same-session prompt pairs (2026-12-17 14:47 – 16:52 PST)

> Record copied to main 2026-12-20; code and raw data stay on branch `experiment/prompt-lanes-threaded` (not merged).

GPU session for prompt lanes stage 2: lane B issued from its own host thread, and two consecutive chunks of one
session in flight at once. For whoever reopens prompt-path overlap. Design:
[prompt lanes stage 2 note](../../docs/notes/prompt-lanes-threaded-2026-12-17.md); plan:
[prompt-lanes-threaded](https://github.com/theogravity/white-whale/blob/experiment/prompt-lanes-threaded/benchmarks/harness/plans/prompt-lanes-threaded.md); raw data:
[results/agents/prompt-lanes-threaded-20261217/](https://github.com/theogravity/white-whale/tree/experiment/prompt-lanes-threaded/benchmarks/results/agents/prompt-lanes-threaded-20261217/).

**Verdict: rejected; nothing promoted, production unchanged.**

- **Divergence of 2026-11-30 located and fixed.** Both chunks of a `WW_PIPELINE_PREFILL` step shared the indexer
  picks in `AttentionState`; chunk B's layer-2 selection replaced chunk A's before A's layer 3. With a second,
  per-lane set the pipelined step is bit identical to serial ([section 2](#2-the-divergence)).
- **Identity holds** for same-session pairs (one thread and threaded, drafter-observed pairs included) and for
  threaded cross-session pairs: KV snapshots, tokens, cold-prompt hashes and planning task hashes equal
  ([section 3](#3-identity)).
- **No speed-up.** Pair / serial is 1.010–1.059 against the 0.85 gate; cold TTFT is +0.3 to +5.1 % against the same
  image with the flags off ([section 4](#4-pair--serial), [section 5](#5-cold-single-prompts)).
- **Why** ([section 6](#6-why-the-lanes-do-not-overlap)): the two lanes' kernels share GPU 0 for 1–2 % of the time
  in every arm. Host hand-over works once the router wait is released, but the GPUs stay serialised:
  - allocator churn with device-wide syncs (`cudaFree`, `cudaDeviceSynchronize` from the scratch preflight's slot
    pool release), 2.5–9× the single-lane count;
  - about 80 cross-lane publish fences per pair beyond the attention fences.
- **Found on the way:** `RouterDrain::arm` waits for every router read-back before the shared expert is issued
  (`bool::then_some` builds the guard eagerly). Fixing it (`WW_ROUTER_DRAIN_LAZY=1`) is 0.9–3.1 % *slower* on
  single chunks, so the default stays ([section 7](#7-other-levers-measured)).
- **Memory:** lane B holds 5.32 / 3.34 GiB (GPU 0 / 1). Both candidate boots failed the second planning task with a
  lane-B out-of-memory error; the flags-off boot of the same image passed all four ([section 8](#8-memory)).

| Arm (image) | 60k TTFT s | 60k tok/s | 196k TTFT s | 196k tok/s | 505k TTFT s | 505k tok/s |
|---|---:|---:|---:|---:|---:|---:|
| C1 (production `c39f589`) | 4.63 | 12,972 | 15.14 | 12,950 | — | — |
| X (`1d7f7b1`, lanes, same-session, threaded) | 4.77 | 12,609 | 15.01 | 13,038 | 39.90 | 12,656 |
| C2 (`c1b3cdf`, flags off) | 4.59 | 13,092 | 15.10 | 12,988 | 39.13 | 12,906 |
| X2 (`c1b3cdf`, lanes, same-session, threaded) | 4.83 | 12,458 | 15.15 | 12,925 | 40.34 | 12,519 |

60k and 196k: mean of seed sets a and b (cmp-1214's prompts); 505k: one prompt. Tok/s = prompt tokens / TTFT.

## 1. Setup

| Item | Value |
|---|---|
| Branch | `experiment/prompt-lanes-threaded` from `main` `11c29c75` (worktree `/home/theo/src/ww-lanes-threaded`) |
| Images | `white-whale:1d7f7b1` (revision `1985616f`, engine sources = `1d7f7b13`), `white-whale:c1b3cdf` (adds `WW_ROUTER_DRAIN_LAZY`, `WW_RECIPE_DESC_STAGES`), both `LATEST=0`; control C1 = production `white-whale:latest` (`c39f589`) |
| Host | CPU cap `power1_cap` 225000000; GPUs at stock clocks (max 3090 / 14001 MHz, no locks; `clocks-start.txt`) |
| Xid | 0 at the start, 0 after every boot and at the end |
| GPU lock | one session driver (`session.sh`, fd 9) from 14:47 to 16:52; production down 14:47 – 16:52, restored by its exit (`tools/ww up`, health 200) |
| Settings | `production.env` + harness pins (`WW_PREFIX_TURN_STEPS=0`, `WW_THINK_STYLE=none`) + the arm's flags |

Four boots between 15:17 and 15:29 (two held-pair boots, two capture boots) ran without the API key (the worktree has
no `deploy/.env`): the admin endpoints were off, the arms could not flip and `cold_prefill.py` refused to run. All four
were discarded; the scripts now take the production checkout's env file.

## 2. The divergence

GPU test `cuda_pipeline_prefill_selection` (one prompt of 8 × 12,288 + 77 tokens; arms: discarded warm-up, serial,
pipelined with the old shared picks, pipelined with the per-lane set, serial; `WW_ACT_TRACE=1`):

| Arm | KV snapshots vs serial | Tokens | Attention traces of the double step (49,152 / 61,440) |
|---|---|---|---|
| Shared picks (the 2026-11-30 code) | first difference at checkpoint 98,304 | equal | lane A: 17 of 20 layers differ, first `attention layer 3` (sum 4.034e5 vs 3.734e5); lane B: first `attention layer 4` |
| Per-lane picks | identical at every checkpoint | equal | all 20 layers identical in both lanes |

- This is the observation of 2026-11-30 (layers 0–2 identical, lane A's layer 3 first to differ) and its cause:
  layers 3–7 read the picks that `select` wrote at layer 2, and chunk B's layer 2 runs in between.
- The serial arms need a discarded warm-up arm: the first prompt after boot takes other prompt kernel families (the
  known cold-cache class of r80), so the first two serial arms differed until it was added.
- Traces: `T/divergence-attention-traces.txt`; log `T/divergence.log.gz`.

## 3. Identity

| Check | Result |
|---|---|
| `cuda_same_session_lanes_matches_serial` (one prompt, then two; serial / same-session / threaded / cross-session threaded / both, serial again) | passed on `1d7f7b1` and `c1b3cdf` test builds: 8 same-session pairs, 8 threaded pairs, KV snapshots and tokens identical, no lane-tag violation, no pair failure |
| `cuda_prompt_lanes_matches_serial` (stage 1) with `WW_PROMPT_LANES_THREADED=1`, `WW_LANES_TEST_WARM=1` | passed: 4 threaded cross-session pairs, outputs identical |
| Cold prompts (60k a/b, 196k a/b, 505k a) | X and X2: every reasoning and content hash equal to session cmp-1214's production outputs; C1 and C2 too |
| Planning greedy (4 tasks) | C2 (flags off): `61da3309f2d4`; X and X2: task 1 `621a01bf3ed2` (= reference), task 2 failed with out of memory ([section 8](#8-memory)) |

- The drafter observes the last 128 rows before every store point, so without support for it a same-session pair
  could never end at a checkpoint (60k: no pair at all). Lane B now captures its feature rows in the tail as
  `forward_layers` does; the identity test covers such pairs.

## 4. Pair / serial

Held candidate boots, `WW_PROMPT_LANES=2 WW_PREFILL_TIMING=1`, runtime arms; each arm one cold ~60k and one cold
~196k prompt of its own seed. Ratio = a pair step's `total_ms` over the two single chunks at the same positions in the
S arms of the same boot (`pair-ratios.txt`, `pair_ratio.py`).

| Boot | Image, boot settings | PL / P (same-session, one thread) | T (same-session, threaded) | L (single chunks, lazy drain) |
|---|---|---:|---:|---:|
| P | `1d7f7b1` | 1.024 (P) | 1.044 | — |
| Q2 | `c1b3cdf` | 1.010 (PL) | 1.059 | 1.009 |
| Q8 | `c1b3cdf`, `WW_RECIPE_DESC_STAGES=8` | — | 1.047 | 1.026 |
| Q72 | `c1b3cdf`, `WW_MOE_CACHE_GIB=72` | 1.015 (PL) | 1.051 | 1.031 |

- Gate ≤ 0.85: **failed** on every boot.
- Cross-session pairs on boot P (two concurrent cold ~196k prompts): stage 1 (one thread) 28.55 / 28.23 s, threaded
  29.73 / 29.46 s (+4.3 %).
- Lane counters (Q2, one T arm of 7 pairs): 840 baton takes; per lane 4.9 / 3.9 s waiting for the baton, 2.4 / 2.0 s
  in released waits, 0.004 / 0.35 s waiting for the other lane's attention half.

## 5. Cold single prompts

`prompts.sh`, fresh boot and empty prefix tier per arm, cmp-1214's prompts (`cold_cmp.py`):

| Seed | Tokens | C1 | X | C2 | X2 |
|---:|---:|---:|---:|---:|---:|
| 602041 | 60,050 | 4.60 | 4.78 | 4.60 | 4.83 |
| 5817 | 60,165 | 4.66 | 4.75 | 4.58 | 4.82 |
| 602042 | 195,738 | 14.45 | 14.98 | 14.49 | 15.11 |
| 5818 | 195,668 | 15.83 | 15.04 | 15.70 | 15.18 |
| 602043 | 504,976 | — | 39.90 | 39.13 | 40.34 |

- X2 against C2 (same image): 60k +5.1 %, 196k +0.3 %, 505k +3.1 %. The win bar (≥ 10 % lower at 196k) is missed.
- Seed 5818's 196k prompt is ~1.2 s slower than seed 602042's on both flags-off boots; the pairs make the two equal
  (15.04 / 15.18 s), which is within the spread, not a gain.
- With `WW_PROMPT_LANES=2` the asynchronous prefix stores are off (`prompt_lanes < 2` in `store_prefill_in_domain`);
  each X arm pays the synchronous stores (~0.2 s at 196k, r78's per-store costs).

## 6. Why the lanes do not overlap

nsys captures of one cold ~196k prompt per arm, 6 s from position ~49k (`nsys-lanes.yml`: CUDA + NVTX, backtraces of
syncs over 500 µs; boots N = `1d7f7b1`, N2 = `c1b3cdf`; captures in `/tmp/ww-lt-nsys`, they embed the key).

**GPU time (ms per second of window):**

| Capture | GPU 0 busy | GPU 1 busy | both | neither | lane A ∥ lane B on GPU 0 | H2D exposed (GPU 0) |
|---|---:|---:|---:|---:|---|---:|
| N2 S (serial) | 687 | 551 | 416 | 178 | — | 20.4 |
| N2 P (same-session, one thread) | 699 | 558 | 436 | 178 | — | — |
| N2 T (threaded, lazy drain) | 672 | 533 | 428 | 222 | 13–17 ms of 749–1220 ms busy (1–2 %) | 32.5 |

- Two lanes leave GPU utilisation unchanged: their kernels almost never run at the same time on either GPU.
- Exposed P2P copies are unchanged (84.8 / 84.1 ms per s 0→1); exposed H2D grows by 12 ms per s. Link contention is
  real but second to the serialisation.

**Engine-thread blocking (`host-waits-*.txt`):**

| Capture | Blocked | Largest sites |
|---|---:|---|
| N S | 74 % of the span | `RouterDrain::arm` 2,906 ms (48 %), descriptor staging (`upload_descriptors`) 1,161 ms, peer-index finish 210 ms |
| N2 T, lane A | 41 % | released router wait 1,047 ms, `upload_descriptors` 902 ms, `ds_slot_pool_release` (scratch preflight, `cudaDeviceSynchronize`) 399 ms |

**Device-serialising calls in the window (`device-syncs.txt`):**

| Capture | `cudaFree` | `cudaMalloc` | `cudaDeviceSynchronize` | sync `cudaMemcpy` |
|---|---:|---:|---:|---:|
| N2 S | 231 | 253 | 16 | 149 |
| N2 P | 457 | 467 | 52 | 132 |
| N2 T | 803 | 840 | 147 | 130 |

- `cudaFree` and `cudaDeviceSynchronize` wait for both lanes' queued work: with two lanes the device syncs every few
  milliseconds. The preflight releases pooled slot memory under pressure (`ds_slot_pool_release`, 4.7 ms each).
- Publish fences: 1,124 in one T arm of 7 pairs (160 per pair; the attention fences are 80), with 80 fenced slot
  frees per pair. Each makes the other lane's stream wait for this lane's progress, so the MoE halves serialise too.
  A 60 ms GPU 0 window shows it: lane B's experts end at 14 ms, lane A's attention runs 15–44 ms, and lane B
  issues nothing until 60 ms.

## 7. Other levers measured

| Lever | Result | Status |
|---|---|---|
| `WW_ROUTER_DRAIN_LAZY=1` (shared expert issued before the router wait) | single chunks +0.9 / +2.6 / +3.1 % (Q2 / Q8 / Q72) | default off |
| `WW_RECIPE_DESC_STAGES=8` (deeper descriptor staging) | Q8 S arms 4.78 / 4.76 s and 15.13 / 14.94 s against Q2's 4.68 / 4.72 and 14.53 / 14.60 (cross-boot); T 1.047 | default 2 |
| `WW_MOE_CACHE_GIB=72` for the lanes | pair ratios unchanged (PL 1.015, T 1.051); lowest free VRAM 208 / 488 MiB | not adopted; decode cost not measured (no gain to trade) |

- The eager router wait is a defect in intent (the guard's comment says unarmed means no wait), but removing it
  costs time: the host then queues further ahead and the allocator churns more. Recorded, not changed.

## 8. Memory

- Lane B's grow-only prompt buffers: 5.32 / 3.34 GiB (GPU 0 / 1), against r80's 4.91 / 3.05 on the 1017 pack.
  Admission reservations refused: 0.
- Lowest free VRAM on the held boots (`vram.txt`, 2 s samples, all with `WW_PROMPT_LANES=2`): GPU 0 54–532 MiB,
  GPU 1 324–1,382 MiB (P 186 / 324, Q2 54 / 524, Q8 532 / 1,382, Q72 208 / 488).
- **Planning out of memory with lanes.** X (`1d7f7b1`) and X2 (`c1b3cdf`) both failed planning task 2 with HTTP
  errors: `allocating kernel-scratch on device 0 (472726784 bytes): CUDA MoE error 2: out of memory` (X) and
  `same-session prompt pair failed: prompt lane lane=b layer 0: CUDA MoE error 2: out of memory` (X2). C2 (same
  image, flags off) passed all four tasks.
- Likely cause (not tested): admission reserves only what lane B lacks against lane A's *current* buffers. After
  `WW_PROMPT_BUFFER_RELEASE` both are released, so the reservation is about zero, and lane B's growth has no
  evict-and-retry path.

## 9. What remains

The experiment answers the r80 question: a host thread per lane is not enough. A next attempt would need, in order:

1. no device-wide syncs or cross-lane fences per layer: a per-lane transient pool sized at boot (no `cudaFree` /
   `cudaMalloc` churn, no preflight slot-pool releases inside a pair), and fills / table clears that do not publish
   to the other lane every layer;
2. host waits inside the expert dispatch (descriptor staging, peer-index finish) released safely, which needs
   lane-indexed resources instead of swapped ones and an expert-dispatch lock;
3. lane B admission against its measured working set, with evict-and-retry on its growth.

Not verified: a capture of the cross-session threaded pairs (only timed); the decode cost of a smaller expert cache;
racecheck (not feasible at model scale, r80).

## Raw data

`benchmarks/results/agents/prompt-lanes-threaded-20261217/`: `run.log`, `session.sh` and the stage scripts, `T/`
(GPU test logs), `P/`, `Q2/`, `Q8/`, `Q72/` (held boots: per-arm client JSONL, metrics, flags, server log, VRAM),
`cold/` (C1 / X / C2 / X2 prompts and planning), `N/`, `N2/` (capture analyses), `pair-ratios.txt`,
`device-syncs.txt`, analysis scripts (`pair_ratio.py`, `cold_cmp.py`, `trace_cmp.py`, `host_waits.py`,
`nsys_window.py`, `nsys_lanes.py`). Scratch prefix tiers deleted.
