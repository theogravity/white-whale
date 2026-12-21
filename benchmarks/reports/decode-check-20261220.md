# Session decode-check: decode C1–C6 at ~25k and ~400k on `white-whale:522d84e` (2026-12-20 19:49 – 20:41 PST host clock)

A quick check, for whoever reads the decode table of [BENCHMARKS.md](../../BENCHMARKS.md#decode-by-concurrency-and-context)
or the [ledger](../experiment-ledger.md): did decode regress on `white-whale:522d84e` (production since the F5
promotion: the 2026-12-19/20 prompt-path flags plus `WW_Q_EPILOGUE_BF16=1`)? Baseline: the White Whale runs of
[session decode-matrix](decode-matrix-20261216.md) (2026-12-16, image `413f851`), same pack, fixture and pins.
Plan: [decode-check-20261220](../harness/plans/decode-check-20261220.md); raw data and tables:
[results/agents/decode-check-20261220/](../results/agents/decode-check-20261220/)
([`tables.md`](../results/agents/decode-check-20261220/tables.md), made by
[`compare.py`](../results/agents/decode-check-20261220/compare.py)).

**Verdict:**

- **~25k: no regression.** C3–C6 within −0.3 to +0.6 % of the 12-16 mean; C1 −1.5 % and C2 −1.1 % (outside the
  12-16 run-to-run spread of 0.0 / 0.7 %, but just as low with the new flags off).
- **~400k: decode is 2–3 % lower than on 12-16, and the new flags do not cause it.** C1 −3.0 % with both runs within
  0.2 % of each other in both sessions; the attribution boot O1 (same image, the six prompt-path flags and F5 off)
  gives the same C1 (410.9 against 411.0 tok/s) and −1.8 to −3.0 % on every 400k cell. Something between `413f851` and
  `522d84e` (or the host) costs ~3 % at 400k; this session does not locate it.
- **400k C3–C6, flags on:** −3.6 to −5.8 % against 12-16, but run N2 alone was 2.8–8.4 % below N1 there, and N1
  equals O1 (C4–C6: 650.5 / 665.7 / 669.7 against 649.0 / 672.0 / 669.2 tok/s). One low run, not a flag effect shown
  by this data; the band is wider than 12-16's in these cells.
- **Outputs:** every row of every wave (warm-up included) has the same prompt, reasoning and content hashes in N1, N2,
  O1 and the 12-16 runs: 126 rows per run.
- **No faults:** Xid 0 before and after every boot; no fatal line, hang, request error or failed client. The MoE
  kernel-scratch OOM retries (11 / 10 / 6 lines) all fall in the untimed primes.
- **Host settings unchanged** from start to end of both parts and equal to 12-16's: CPU socket cap 225 W, LACT sha
  `ad4424ce96036f53` (no clock offset, no V-F curve), GPUs 1 and 2 at 600 W, max SM 3,090 MHz; median busy SM clock
  2,730 MHz in every run of both sessions.
- **Production:** `white-whale:latest` (= `522d84e`) restored by the harness restore trap after each part (20:10, 20:41),
  health 200.

## Setup

| Item | Value |
|---|---|
| Image | `white-whale:522d84e` (`sha256:cb4c9d5a01b2`) |
| Runs N1, N2 | `production.env` of `main` `102294d7` (the six prompt-path flags and F5 on; `/admin/flags` checked per boot) plus the matrix's pins `WW_PREFIX_TURN_STEPS=1 WW_IDLE_OWN_OUTPUT=1 WW_DEFAULT_MAX_TOKENS=65536 WW_MOE_STATS=0 WW_STEP_TIMING=1`; container env = production's before the session except the last two pins |
| Run O1 (added) | N's settings with `WW_PROMPT_SYNC_DIET WW_PROMPT_FUSE_CHAIN WW_ROUTE_READ_SM WW_HOT_BEFORE_COLD WW_X_PUSH_EARLY WW_DEFER_CHECKPOINT_DECODER WW_Q_EPILOGUE_BF16` = 0 at boot |
| Fixture | the matrix's: `decode.sh SERVER=external CLIENTS="1 2 3 4 5 6" WAVES=3 VARY=7 MAX_TOKENS=1500 DISTINCT=1 PRIME=1`, ~25k (700 functions, 25,629 tokens) then ~400k (10,080 functions, 399,929 tokens) in one fresh boot; greedy |
| Statistic | aggregate and per-client tok/s as in the matrix (two measured waves per cell); Δ % = (this session's N mean − 12-16 N mean) ÷ 12-16 N mean; spread = \|run 1 − run 2\| ÷ mean |
| VRAM | free VRAM per GPU every 250 ms (`nvidia-smi -lms 250`), cut per client count by the JSONL file's birth and last write |
| Drivers | [`session.sh`](../results/agents/decode-check-20261220/session.sh) (GPU job lock, idle check, `STOP_PRODUCTION=1`, restore trap), [`matrix.sh`](../results/agents/decode-check-20261220/matrix.sh) (one boot; from the matrix's), [`queue.sh`](../results/agents/decode-check-20261220/queue.sh) (exit 75 → retry every 5 min) |

Differences from 12-16 that this session cannot remove:

- The image: `413f851` (v1.0.0 code) against `522d84e` (v1.3.0 image input, the prompt-path work and every merge in
  between).
- The context order: 12-16 ran ~4k, ~25k, ~32k, ~128k, ~400k in one boot; here ~25k then ~400k. The ~400k prime
  restores the ~25k prefix instead of the ~128k one, so the primes and the per-context expert-cache counts differ; the
  measured waves start from warm prefixes in both.
- Date and machine state: four days apart, other agents' sessions on the host between them; the recorded host
  settings and busy clocks are the same.

## Results

Tokens/s; 12-16 = the matrix's White Whale N1 / N2 on `413f851`.

### Aggregate decode tok/s

| Context | C | 12-16 N1 / N2 | 12-16 mean (spread) | N1 / N2 | N mean (spread) | Δ % | O1 flags off | O1 vs 12-16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ~25k | 1 | 449.6 / 449.6 | **449.6** (0.0 %) | 441.0 / 444.7 | **442.9** (0.8 %) | −1.5 % | 444.9 | −1.0 % |
| ~25k | 2 | 620.0 / 615.7 | **617.9** (0.7 %) | 611.3 / 610.5 | **610.9** (0.1 %) | −1.1 % | 610.6 | −1.2 % |
| ~25k | 3 | 728.0 / 729.3 | **728.6** (0.2 %) | 728.7 / 727.6 | **728.1** (0.2 %) | −0.1 % | 727.2 | −0.2 % |
| ~25k | 4 | 814.2 / 815.8 | **815.0** (0.2 %) | 808.9 / 815.8 | **812.3** (0.9 %) | −0.3 % | 796.8 | −2.2 % |
| ~25k | 5 | 868.7 / 878.9 | **873.8** (1.2 %) | 873.4 / 877.1 | **875.2** (0.4 %) | +0.2 % | 850.0 | −2.7 % |
| ~25k | 6 | 858.8 / 867.6 | **863.2** (1.0 %) | 868.2 / 869.3 | **868.7** (0.1 %) | +0.6 % | 857.9 | −0.6 % |
| ~400k | 1 | 424.1 / 423.2 | **423.7** (0.2 %) | 410.6 / 411.3 | **411.0** (0.2 %) | −3.0 % | 410.9 | −3.0 % |
| ~400k | 2 | 496.1 / 495.3 | **495.7** (0.2 %) | 481.4 / 479.0 | **480.2** (0.5 %) | −3.1 % | 483.3 | −2.5 % |
| ~400k | 3 | 594.1 / 593.8 | **594.0** (0.1 %) | 580.7 / 564.9 | **572.8** (2.8 %) | −3.6 % | 579.3 | −2.5 % |
| ~400k | 4 | 663.2 / 663.2 | **663.2** (0.0 %) | 650.5 / 619.1 | **634.8** (4.9 %) | −4.3 % | 649.0 | −2.1 % |
| ~400k | 5 | 689.3 / 688.1 | **688.7** (0.2 %) | 665.7 / 632.4 | **649.0** (5.1 %) | −5.8 % | 672.0 | −2.4 % |
| ~400k | 6 | 689.2 / 673.9 | **681.6** (2.3 %) | 669.7 / 615.8 | **642.8** (8.4 %) | −5.7 % | 669.2 | −1.8 % |

### Per-client decode tok/s

Mean over the clients of a cell and its two measured waves. The slowest client per wave is in `tables.md`
(same pattern: ~25k −1.5 to +0.2 %, ~400k −3.0 to −7.0 %).

| Context | C | 12-16 mean | N1 / N2 | N mean | Δ % | O1 |
|---|---:|---:|---:|---:|---:|---:|
| ~25k | 1 | 449.6 | 441.0 / 444.7 | 442.9 | −1.5 % | 444.9 |
| ~25k | 2 | 369.6 | 366.0 / 365.6 | 365.8 | −1.0 % | 366.1 |
| ~25k | 3 | 296.4 | 293.9 / 296.4 | 295.2 | −0.4 % | 294.9 |
| ~25k | 4 | 250.8 | 249.1 / 251.9 | 250.5 | −0.1 % | 247.1 |
| ~25k | 5 | 218.0 | 216.7 / 218.0 | 217.4 | −0.3 % | 211.6 |
| ~25k | 6 | 184.1 | 183.3 / 183.1 | 183.2 | −0.5 % | 181.1 |
| ~400k | 1 | 423.7 | 410.6 / 411.3 | 411.0 | −3.0 % | 410.9 |
| ~400k | 2 | 286.7 | 275.5 / 277.1 | 276.3 | −3.6 % | 279.6 |
| ~400k | 3 | 243.2 | 237.6 / 229.6 | 233.6 | −4.0 % | 236.8 |
| ~400k | 4 | 209.7 | 204.7 / 192.9 | 198.8 | −5.2 % | 204.3 |
| ~400k | 5 | 178.9 | 170.8 / 164.4 | 167.6 | −6.3 % | 173.6 |
| ~400k | 6 | 155.6 | 151.6 / 140.9 | 146.2 | −6.0 % | 152.5 |

### Decode-phase VRAM floor

Free VRAM (MiB), lowest 250 ms sample in the measured client counts' windows (warm-up and measured waves, C1–C6);
per-cell lowest and second-lowest values are in `tables.md`. 12-16 has only decode.sh's 2 s sampler over the whole
context call including the prime (25k: 1,426–1,518; 400k: 536–1,364, prime-dominated).

| Run | ~25k GPU 1 | ~25k GPU 2 | ~400k GPU 1 | ~400k GPU 2 |
|---|---:|---:|---:|---:|
| N1 | 1,398 (C5, C6) | 1,402 (C4) | 1,212 (C6) | 1,212 (C5) |
| N2 | 1,246 (C6) | 1,438 (C5) | 1,158 (C3) | **988** (C6, two samples) |
| O1 (flags off) | 1,278 (C6) | 1,278 (C6) | 1,280 (C6) | 1,430 (C6) |

- Every boot dips below 1.4 GiB free on at least one GPU during decode at C5–C6, flags on or off.
- The lowest value, 988 MiB on GPU 2, is in N2's 400k C6 cell, the run that was slow at 400k C3–C6. One run; the
  2026-12-20 decode-floor watch item ([ledger open items](../experiment-ledger.md#open-items-2026-12-09)) stays open.
- Free VRAM right after boot, GPU 2: 5,392 MiB in N1 and N2, 7,238 in O1 (12-16: 7,368 / 7,528); GPU 1 9.6–11.2 GiB
  in every run.

### Expert cache

`/metrics` deltas per context call (untimed prime + warm-up + measured waves; the prime dominates at ~400k):

| Run | ~25k misses | ~400k misses | ~400k miss rate |
|---|---:|---:|---:|
| 12-16 N1 / N2 | 16,298 / 16,393 | 22,796 / 22,731 | 0.22 % |
| N1 / N2 | 16,732 / 16,755 | 26,888 / 26,918 | 0.26 % |
| O1 (flags off) | 16,459 | 22,241 | 0.21 % |

- Cache capacity 12,902 experts in every run; the flags-on ~400k count is ~21 % higher than flags off with the same
  prime. These counters cannot split prime from decode (per-wave snapshots would).

### Prime (untimed, for completeness)

Last client's first token of the six-client cold wave: ~25k 11.4 s (N) against 13.3 s (O1, 12-16); ~400k 145.5 /
145.6 s (N) against 169.3 s (O1). The 12-16 ~400k prime (136 s) restored a larger prefix and is not comparable.

## Timeline (PST)

| Time | Stage |
|---|---|
| 18:39 – 19:49 | queued on the GPU job lock (session turn-rows) |
| 19:49 | lock taken, production idle, stopped (`stop_production`) |
| 19:49 – 19:59 | N1 |
| 19:59 – 20:09 | N2 |
| 20:10 | production restored (`tools/ww up`), up |
| 20:15 – 20:30 | queued again (turn-rows guard) |
| 20:30 – 20:40 | O1 (attribution, added after N1 / N2) |
| 20:41 | production restored, health 200 |

## What changed during the session

- The original plan had a baseline arm on `white-whale:c39f589` (B / N / B). The coordinator dropped it before any
  GPU time: the baseline is the 12-16 matrix data, with N run twice.
- O1 was added after N1 / N2 showed the ~400k cells below the 12-16 band, to tell the new flags from older changes.

## Follow-up

- Locate the ~3 % at 400k: one boot each of `413f851` and `c39f589` at ~400k C1 (the clean cell, spread 0.2 %) would
  place it before or after v1.3.0 (image input).
- The ~1.8 GiB less free VRAM on GPU 2 after boot comes with the flags (N against O1, same image), not with the image.
- The 400k C3–C6 dip of N2 and the 988 MiB floor: repeat 400k C3–C6 with the flags on in the next decode session.

## Addendum (2026-12-20 21:55 PST): the ~400k gap is the host

[Session decode-400k-bisect](decode-400k-bisect-20261220.md) booted the 12-16 image `413f851` on this fixture: 411.5
tok/s at ~400k C1 (410.5 with the 12-16 context order), the same as `522d84e` here, so the ~3 % is not an engine
change. N2's dip at ~400k C3–C6 came with the Engram shards' page cache partly evicted (61.6 % resident at the end of
its ~400k call against N1's 99.1 %), not with a smaller expert cache. Details and the host differences: that report.

## Addendum (2026-12-21 01:15 PST): clean-host re-run

With the USB disk write finished, two fresh `522d84e` boots match the 12-16 matrix in every cell (−0.5 to +0.8 %;
~400k C1 423.5 against 423.7 tok/s): [decode-400k-bisect addendum](decode-400k-bisect-20261220.md#addendum-2026-12-21-0052--0112-pst-the-decode-check-on-a-clean-host).
The ~400k deficit above was the host's IO load, not an engine change.
