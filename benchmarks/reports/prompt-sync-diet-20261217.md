# Session prompt-sync-diet: host synchronisations off the single-lane prompt path (2026-12-17 17:53 – 20:13 PST host clock)

GPU session for the experiment "remove device-wide synchronisations and synchronous frees from the single-lane
prompt path" (`WW_PROMPT_SYNC_DIET`). For whoever works on cold prefill against vLLM. Design and census:
[prompt sync diet note](../../docs/notes/prompt-sync-diet-2026-12-17.md); plan:
[prompt-sync-diet](../harness/plans/prompt-sync-diet.md); raw data:
[results/agents/prompt-sync-diet-20261217/](../results/agents/prompt-sync-diet-20261217/).

**Verdict: kept, candidate for promotion** (rule of 2026-12-17: bit-identical and faster than both neighbouring
controls at every size measured, no clear regression elsewhere; the 4 % figure in the plan was a target, not a
rejection threshold). Not merged, production unchanged.

- **Identity holds everywhere:** GPU test (off / on / off) passes in both rounds; every cold-prompt content and
  reasoning hash equals the controls' and session cmp-1214's; planning greedy `61da3309f2d4` on X, X2 and C2.
- **Faster than both controls at every size, in both rounds** (mean of two seeds; every X sample below every control
  sample):

  | Round (image) | 60k: X vs controls | 196k: X vs controls | 505k |
  |---|---|---|---|
  | 1 (`7dfbbc3`, levers A–D) | 4.44 s vs 4.60 / 4.58 (−3.5 / −3.1 %) | 14.03 s vs 14.45 / 15.09 (−2.9 / −7.1 %) | 37.25 s (no same-image control) |
  | 2 (`9c20bcd`, A–E) | 4.43 s vs 4.57 / 4.61 (−3.1 / −3.9 %) | 13.90 s vs 15.15 / 14.65 (−8.3 / −5.1 %) | 37.14 s vs C3 38.98 s (−4.7 %) |

  - Both 196k control pairs include the slow seed-5818 prompt (15.84, 15.80, 14.79 s); on seed 602042 alone the gain
    is −2.2 to −3.4 %. The day's cold-prefill run-to-run spread is ~1 %.
- **Syncs per full chunk (layers 0–19, nsys):** `cudaFree` 23.0 → 5.9 → 3.5, `cudaMalloc` 22.4 → 3.75 → 1.0,
  `cudaStreamSynchronize` 5 → 0, synchronous H2D copies 10 → 0, `cudaDeviceSynchronize` 0.5 → 0 (production →
  round 1 → round 2); time with neither GPU busy and no copy 36.5 → 5.8 → 5.6 ms per chunk.
- **Most of the removed idle moves to the router read-back:** GPU 0 / GPU 1 idle −38 / −31 ms per chunk, but the host
  now waits longer for each layer's routes (381 → 507 → 531 ms of waits per chunk). Chunk wall 900 → 866 ms.
- **Decode flat:** planning greedy 202.9 / 203.2 tok/s (X / X2) against 203.1 (C2); warm C1 step 17.18 ms against
  17.27 / 17.13 (spread 0.81 %); decode VRAM floor unchanged.
- **Prompt-phase VRAM floor:** lower on one GPU in each round (round 1 peer 234 MiB free against 684 / 766; round 2
  GPU 1 522 against 1,158 / 544, GPU 2 higher); no failed allocation. Prompt phases have no floor target (operator's
  decision of 2026-12-15), so not counted as a regression.
- **Lever E** (peer-index mirror headroom, round 2) took the mirror frees out (15 mirror allocations in 89 chunks) but
  its own effect is inside the noise (X2 against X: 60k 4.43 / 4.44 s, 196k seed 602042 14.00 / 14.04 s).
- **Xid 0 → 0.**

## 1. Setup

| Item | Value |
|---|---|
| Branch | `experiment/prompt-sync-diet` from `main` `11c29c75` (worktree `/home/theo/src/ww-sync-diet`) |
| Images | round 1 `white-whale:7dfbbc3` (levers A–D), round 2 `white-whale:9c20bcd` (A–D + peer-index mirror headroom E), both `LATEST` not set; every arm of a round, controls included, on that round's image |
| Host | CPU cap `power1_cap` 225000000 on every arm; GPUs at stock clocks (max SM 3090 MHz, 600 W limit; `*.meta`) |
| Xid | 0 at the start, after every boot and at the end |
| Settings | production settings + harness pins (`WW_PREFIX_TURN_STEPS=0`, `WW_THINK_STYLE=none`); a cold boot and an empty prefix tier per arm; the candidate flag unset before every boot (`arm.sh`) |
| Prompts | 5k warm-up, then cold `19000,602041`, `62000,602042`, `19000,5817`, `62000,5818` (the cmp-1214 seeds); `160000,602043` (505k) on `BIG=1` arms |
| GPU lock | one session driver per round (`session.sh`, fd 9); production down 18:46–19:19 (round 1) and 19:53–20:13 (round 2), restored by the driver's exit (`tools/ww up`) |

## 2. Step 1: where the syncs are (no code change)

- Timing source: the cold-prefetch session's production capture P1 (8 full chunks at 74k–160k of a cold 196k prompt).
- Callers: capture A1 (same image and prompt, 17:53–17:56) with backtraces of memory and sync calls over 20 µs.
- Tables: note [§1](../../docs/notes/prompt-sync-diet-2026-12-17.md#1-census-the-synchronising-calls-per-chunk);
  the pool-quarantine mechanism: note [§2](../../docs/notes/prompt-sync-diet-2026-12-17.md#2-why-the-pool-misses).

| Per full chunk, layers 0–19 (P1) | Calls | Host ms | Idle GPU 0 / GPU 1 ms |
|---|---:|---:|---:|
| `cudaFree` | 23.0 | 89.0 | 32.3 / 34.7 |
| `cudaMalloc` | 22.4 | 19.0 | 14.7 / 16.5 |
| synchronous H2D `cudaMemcpy` (rotary tables, Engram; with the initial mix before layer 0) | 10 | 45.0 | 22.4 / 30.7 |
| `cudaStreamSynchronize` (peer-index join, layer-20 hand-off) | 5 | 42.6 | 9.9 / 11.2 |
| `cudaDeviceSynchronize` (scratch preflight) | 0.5 | 5.4 | 0.4 / 2.1 |
| router read-back `cudaEventSynchronize` (kept) | 20 | 381.3 | 56.7 / 134.1 |

## 3. Round 1: levers A–D

### 3.1 Identity

| Check | Result |
|---|---|
| GPU test `cuda_prompt_sync_diet_matches` (discarded warm-up, off / on / off, 3 × 12,288 + 77 tokens) | passed: tokens and KV + DSpark snapshots identical at 4 checkpoints; on arm 5 chunks, 270 layer fences, 59 staged uploads, 3 peer-index joins, 10 hand-offs, 6 pool allocations, 0 host waits kept; off arms count nothing ([G.log](../results/agents/prompt-sync-diet-20261217/bracket/G.log)) |
| Cold prompts | X's four content and reasoning hashes = C1 = C2 = session cmp-1214 |
| Planning greedy | `61da3309f2d4` on X and on C2 |

### 3.2 Cold prompts

TTFT in seconds; tok/s = prompt tokens / TTFT.

| Arm | 60k s1 | 60k s2 | 60k mean | 196k s1 | 196k s2 | 196k mean | 196k tok/s | 505k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C1 | 4.62 | 4.58 | 4.60 | 14.45 | 14.45 | 14.45 | 13,546 | — |
| X (diet) | 4.48 | 4.40 | 4.44 | 14.04 | 14.02 | 14.03 | 13,952 | 37.25 |
| C2 | 4.61 | 4.55 | 4.58 | 14.35 | 15.84 | 15.09 | 13,000 | — |

- X against C1 / C2: 60k −3.5 / −3.1 %; 196k −2.9 / −7.1 %. Per seed X is below every control sample.
- C2's seed-5818 196k prompt (15.84 s) is the slow case the lanes session saw on flags-off boots (~1.2 s slower than
  seed 602042); without it the 196k comparison is −2.9 / −2.2 %.
- 505k: no same-image control in round 1 (round 2 has one); the day's controls on `c39f589` and branch images were
  38.29–40.13 s.
- Win gate (≥ 4 % at 60k and 196k against both controls): **missed** at 60k (−3.1 / −3.5 %).

### 3.3 What the diet removed (N, nsys light, X settings, 8 full chunks)

| Per full chunk, layers 0–19 | P1 (production) | N (diet) |
|---|---:|---:|
| `cudaFree` calls / host ms | 23.0 / 89.0 | 5.9 / 29.6 |
| `cudaMalloc` calls / host ms | 22.4 / 19.0 | 3.75 / 1.0 |
| `cudaStreamSynchronize` | 5.0 | 0 |
| synchronous H2D `cudaMemcpy` | 10 | 0 (1 D2H window read left, 0.01 ms) |
| `cudaDeviceSynchronize` | 0.5 | 0 |
| Neither GPU busy, no copy | 36.5 ms | 5.8 ms |
| GPU 0 / GPU 1 idle | 173.5 / 275.7 ms | 135.9 / 245.1 ms |
| Router read-back wait (host) / idle charged GPU 0 / GPU 1 | 381 / 56.7 / 134.1 ms | 507 / 79.2 / 169.3 ms |
| Chunk wall (mean) | 899.8 ms | 866.3 ms |

- The removed syncs cut the GPUs' idle by 38 / 31 ms per chunk, but about two thirds of it reappears as waits for
  the router read-back: the host now reaches each layer's route wait earlier and waits longer there. Wall −3.7 %.
- The pool fences work: 13.9 transient allocations per diet chunk over X's timed prompts (`/metrics`, 1,233 over 89
  chunks) against 26 per chunk in P1.
- Left: 5.9 frees per chunk, of which the peer-index key mirror's regrow at layers 2 / 8 / 14 costs 26 ms of host time
  (0.75 per layer per chunk; up to 15.7 ms each, a device sync of the busy peer). Round 2 targets it.

### 3.4 Decode and memory

| Check | C (control) | X (diet) |
|---|---|---|
| Planning greedy (decode tok/s, wall) | C2: 203.07, 374.7 s | 202.93, 374.2 s |
| W: warm C1 step ms (C / X / C, one boot, runtime flip) | 17.27 / 17.13 | 17.18 (−0.1 %, control spread 0.81 %) |
| W: C1 VRAM floor, MiB free (GPU 1 / GPU 2) | 3,782 / 2,850 and 3,742 / 2,788 | 3,774 / 2,850 |
| Timed prompts: VRAM floor, MiB free (GPU 1 / GPU 2) | C1 1,290 / 684, C2 694 / 766 | 1,170 / **234** |
| Scratch recoveries in the server log | C1 0, C2 60 (all during planning) | 47 (46 during planning, 1 at the first prompt) |

- Decode is flat; the decode VRAM floor is unchanged.
- The prompt-phase floor on the peer GPU fell by ~450 MiB: the pool now keeps about two layers of prompt transients
  where it used to free and allocate them. No allocation failed and no out-of-memory line appeared.

## 4. Round 2: mirror headroom (E) and a 505k control

Image `white-whale:9c20bcd`; order G, C3 (`BIG=1`), X2 (`PLAN=1`, `BIG=1`), C4, N2 (19:53–20:13).

| Arm | 60k s1 | 60k s2 | 60k mean | 196k s1 | 196k s2 | 196k mean | 196k tok/s | 505k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C3 | 4.59 | 4.56 | 4.57 | 14.50 | 15.80 | 15.15 | 12,939 | 38.98 |
| X2 (diet) | 4.48 | 4.39 | 4.43 | 14.00 | 13.80 | 13.90 | 14,081 | 37.14 |
| C4 | 4.66 | 4.57 | 4.61 | 14.50 | 14.79 | 14.65 | 13,361 | — |

- Identity: G passed (mirror allocations 0 there: the test's mirrors already fit); hashes as round 1; 505k content
  hash equal (`46cdedc48ca4`); planning `61da3309f2d4` (203.2 tok/s, 373.8 s).
- Counters over X2's timed prompts (89 chunks): 16.4 syncs avoided per chunk, 12.6 pool allocations per chunk, 15
  mirror allocations, 0 staging waits, 0 host waits kept.
- N2 (nsys, X2 settings): frees 3.5 and mallocs 1.0 per chunk; wall 865.2 ms per chunk (N 866.3); GPU 0 / GPU 1 idle
  134.9 / 244.3 ms; router read-back waits 531 ms.
- VRAM floor over the timed prompts (MiB free, GPU 1 / GPU 2): C3 1,158 / 600, X2 522 / 958, C4 544 / 804; over X2's
  planning run GPU 1 reached 28 MiB (round 1's C2 planning: 76 MiB; no failed allocation in either).

### 4.1 What is left

- The router read-back now carries the idle: the host waits ~25 ms per layer for the routes before it can issue the
  experts. Session owner-window-critical-path works on that wait (`WW_ROUTE_READ_SM`, same evening).
- The lanes session's lazy router drain (`WW_ROUTER_DRAIN_LAZY`, branch `experiment/prompt-lanes-threaded`) was
  slower because the host ran further ahead and the allocator churned more; with the per-layer pool fences that
  reason may be gone. Not measured.


## 5. Things that went wrong

- The first round-1 run (18:22) stopped at G: the test refused the empty `WW_PREFIX_DIR` that `tools/test_gpu.sh`
  exports (test-only fix `cuda_prompt_sync_diet_matches`; the lanes branch has the same fix for its tests). Its log is
  in `bracket-try1/`. The GPUs then went to two other agents' sessions until 18:46.
- Builds and the round-2 image waited for other agents' harness engines (the build wrapper freezes while a
  pre-protocol session's engine is up).
- The round-2 background waiter matched "failed" in the G summary line ("0 failed") and exited early; the session
  itself was unaffected.

## 6. Not verified

- Round 2 ran no warm decode check (W) and no repeat: stopped at the user's request (usage); round 1's W covers
  levers A–D, and E acts only in prompt chunks.
- compute-sanitizer racecheck: not run (not feasible at model scale, as in r80 and the lanes session); the stream
  orderings were reviewed by hand (note §3).
- Prefix-tier warm restores with the flag (the levers act on computed chunks only).
- Concurrent sessions: the diet is single-lane by construction; batched and mixed steps keep today's path.

## 7. Production

- Each round's driver restored production at its end (`restore.log`: 19:19:56 and 20:13:09, `production running`,
  post-check up). At 20:13 the owner-chain-fusion session took the GPU lock and stopped production for its own
  harness engine (`white-whale-bench`, `white-whale:88a04fd`); its driver restored production at its end. At
  20:16 `tools/ww status`: container `white-whale` on `white-whale:latest` (`c39f589`), healthy, `/health` 200; one
  chat request answered `ok` (35 prompt tokens).
- `white-whale:latest` not moved, no pin changed; images `white-whale:7dfbbc3` and `white-whale:9c20bcd` built with
  `LATEST` unset. Scratch prefix tiers deleted (`bracket/`, `round2/`, the warm bracket's tier in
  `~/.cache/white-whale-bracket/`).
