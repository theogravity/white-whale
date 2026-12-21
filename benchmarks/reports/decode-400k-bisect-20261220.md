# Session decode-400k-bisect: where did ~400k decode lose ~3 %? (2026-12-20 20:58 – 21:51 PST host clock)

For whoever reads the ~400k rows of the [decode check](decode-check-20261220.md) (C1 411.0 tok/s on `522d84e` against
423.7 on the 2026-12-16 [decode matrix](decode-matrix-20261216.md), image `413f851`) or the
[ledger](../experiment-ledger.md). Plan: [decode-400k-bisect-20261220](../harness/plans/decode-400k-bisect-20261220.md);
raw data and tables: [results/agents/decode-400k-bisect-20261220/](../results/agents/decode-400k-bisect-20261220/)
([`tables.md`](../results/agents/decode-400k-bisect-20261220/tables.md), made by
[`tables_bisect.py`](../results/agents/decode-400k-bisect-20261220/tables_bisect.py)).

**Verdict: the host, not the engine.**

- **`413f851` itself no longer reaches 423.7.** The matrix image (same image id `sha256:9687c3a088a4`) gives
  411.5 tok/s at ~400k C1 today (A), and 410.5 with the 12-16 context order 4k → 25k → 32k → 128k → 400k (Q).
  `522d84e` gave 410.6 / 411.3 / 410.9 in the check. The image bisect therefore stops at its first step: there is no
  engine step to find, and `cca4636` / `c39f589` were not booted.
- **The context order is not it:** Q replays the 12-16 order and is 1.5–3.2 % below 12-16 at every context
  (C1: 4k −2.5 %, 25k −2.5 %, 32k −1.5 %, 128k −2.8 %, 400k −3.2 %).
- **Unchanged since 12-16:** kernel `7.0.0-48-generic`, NVIDIA driver 615.71.09, BIOS 12.09, kernel command line,
  CPU cap 225 W, LACT config, GPU caps 600 W / max SM 3,090 MHz, PCIe Gen5 x16 on both cards, power profile
  `balanced` (amd_pstate active, EPP `balance_performance`), THP `madvise`; median busy SM clock 2,730–2,745 MHz
  (check and 12-16: 2,730).
- **Changed since 12-16 (host memory and IO state):**
  - a 4 TB USB disk (ASMedia ASM105x, `sda`) has been written since 2026-12-19 (attached 17:19, absent on 12-16);
    today `dd if=/dev/zero of=/dev/sda` since 16:34;
  - 26–35 GiB of dirty page cache through every run (not drained: `/home` writes ~0 MB/s, `sda` ~120 MB/s);
  - IO pressure `some` 18–29 % (12-16: 0.0–0.3 %), kswapd evicting ~130 MB/s of file cache (30 s sample during Q);
  - uptime 2 days 9 h (12-16: 23–40 min after a boot), 8 GiB swap in use (12-16: 0).
- **The two big outliers are page-cache collapses.** In P (`522d84e`, flags off, the O1 settings) the Engram shards'
  residency fell from 103.3 to 40.0 GiB during the ~400k waves, with 332,186 major faults and 384.0 tok/s at C1
  (−6.5 % against O1). The check's N2, slow at ~400k C3–C6, ended its ~400k call with Engram 61.6 % resident (N1
  99.1 %, O1 96.2 %).
- **The steady ~3 % is not explained by faults alone.** A and Q keep Engram ≥ 95.7 GiB with 60–138 major faults/s
  and still give 410.5–411.5. Run R re-read the shards after the ~400k prime (102.6 GiB resident before, 99.6
  after: the read itself evicted 3 GiB), and residency fell to 86.9 GiB within C1 and 63.8 GiB by C6; R: 407.1. So
  the re-read did not hold the cache, and R does not test residency cleanly. Which host effect costs the 3 % (dirty-page throttling, reclaim and
  IO load on CPU time, memory fragmentation after 2.4 days) is not separated here.
- **Outputs:** every row of every run has the check N1's prompt, reasoning and content hashes (~25k and ~400k, C1–C6).
- **No faults:** Xid 0 before and after every boot; no fatal line, hang, request error or failed client; MoE
  kernel-scratch OOM retries 4–13 lines per boot (primes).
- **Production** (`white-whale:latest` = `522d84e`) restored by the harness restore trap after each of the three
  sessions (21:19, 21:39, 21:51).

## Setup

| Item | Value |
|---|---|
| Driver | the check's `session.sh` / `matrix.sh` (copied), plus `IMAGE_<run>` per run, a 15 s host sampler (`<run>.host15.txt`: IO and memory pressure, Engram page-cache bytes, MemFree, Dirty, `pgmajfault`) and host facts at start and end (`host_facts.sh`) |
| Settings | harness `production.env` of `main` `56145232` + the matrix pins + the seven prompt-path flags = 0 (the check's O1); `413f851` logs the newer names as unknown and ignores them; container env otherwise equal to 12-16's |
| Fixture | the check's: `decode.sh` C1–C6, WAVES=3, VARY=7, 1,500 tokens, DISTINCT=1, PRIME=1, ~25k (700 functions) then ~400k (10,080) in one fresh boot; Q: the 12-16 order (4k:112 25k:700 32k:894 128k:3360 400k:10080) |
| R | A's run with `REWARM=1` (`decode_r.sh`): the two Engram shards are read again after each prime, before the timed window |
| Statistic | aggregate tok/s, two measured waves per cell (`harness/analysis/decode_matrix.cell`), as in the check |

## Results

Aggregate decode tok/s. 12-16 = the matrix's N1 / N2 mean (`413f851`); O1, N1, N2 from the check (same day).

| Run | Image | Order | ~25k C1 | ~400k C1 | C2 | C3 | C4 | C5 | C6 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 12-16 mean | `413f851` | 4k → 400k | 449.6 | **423.7** | 495.7 | 594.0 | 663.2 | 688.7 | 681.6 |
| A | `413f851` | 25k, 400k | 444.8 | **411.5** | 481.7 | 580.1 | 648.8 | 666.9 | 672.5 |
| Q | `413f851` | 4k → 400k | 438.3 | **410.5** | 478.8 | 575.9 | 649.7 | 669.0 | 671.8 |
| R (re-read) | `413f851` | 25k, 400k | 434.7 | **407.1** | 476.6 | 572.7 | 644.1 | 662.5 | 646.4 |
| P | `522d84e` | 25k, 400k | 444.8 | **384.0** | 448.6 | 563.0 | 630.5 | 584.1 | 607.5 |
| check O1 | `522d84e` | 25k, 400k | 444.9 | **410.9** | 483.3 | 579.3 | 649.0 | 672.0 | 669.2 |
| check N1 / N2 | `522d84e` (flags on) | 25k, 400k | 441.0 / 444.7 | **410.6 / 411.3** | 481.4 / 479.0 | 580.7 / 564.9 | 650.5 / 619.1 | 665.7 / 632.4 | 669.7 / 615.8 |

### Host page cache during the ~400k waves

| Run | ~400k C1 | Major faults/s (C1 window) | Major faults/s (C1–C6) | Engram resident, lowest (of 103.3 GiB) | Dirty (GiB) |
|---|---:|---:|---:|---:|---:|
| A | 411.5 | 138 | 77 | 99.5 | 25.9–28.3 |
| Q | 410.5 | 60 | 52 | 95.7 | 26.2–28.4 |
| R | 407.1 | 167 | 308 | 63.8 (86.9 by the end of C1) | 26.5–28.1 |
| P | 384.0 | 3,028 | 1,871 | 40.0 | 26.0–35.5 |

- ~25k windows: 3–123 faults/s, Engram 100.2–103.3 GiB in every run; ~25k C1 still varies 434.7–444.8 across the four
  boots (12-16: 449.6 in both runs).
- Engram eviction comes with free memory rising (P: MemFree 2 → 75 GiB while Engram fell 103 → 40 GiB), so
  something drops clean cache in bulk; no build ran (`ww_build.sh --status`), and two spot checks of the block devices
  showed no other reader. Not identified.
- The 12-16 session recorded Engram residency only at the end of each context (100 % everywhere) and no fault or
  Dirty counts, so the comparison is against the end-of-context values.

## The N1 / N2 spread at ~400k C3–C6 (check, question 2)

- **Not a smaller expert cache:** capacity 12,902 experts in both; ~400k-call misses 26,888 (N1) and 26,918 (N2),
  evictions 26,888 / 26,916, `capacity_free_mib` 5,612 / 5,732.
- **Engram page cache:** at the end of the ~400k call N2 had 61.6 % of the Engram shards resident, N1 99.1 %, O1 96.2 %;
  N2's free memory then was 42 GiB against 1–2 GiB (the bulk-drop pattern of P).
- **Step time:** N2's 256-step `step-timing` lines at 5 sessions show `forward_ms` 43.6–44.1 against 39.5–40.4 (N1)
  and 40.0–40.9 (O1), with `draft_ms` equal: the GPU forward pass, where the Engram gather waits on host reads.
- **VRAM floor:** N2's 988 MiB (GPU 2, C6) is in the same cell; today's boots reach 884–1,246 MiB at C5–C6 with the
  flags off (A 884 MiB on `413f851`, which never had the flags), so the sub-1.4 GiB floor is not new with the flags
  either. The 12-16 matrix sampled only every 2 s.

## Timeline (PST)

| Time | Stage |
|---|---|
| 20:56 | first launch; stopped before any boot (the idle check imported from the removed check worktree; fixed) |
| 20:58 | lock taken, production idle and stopped |
| 20:58 – 21:08 | A (`413f851`) |
| 21:08 – 21:19 | P (`522d84e`); production restored 21:19 |
| 21:20 – 21:38 | Q (`413f851`, 12-16 order); production restored 21:39 |
| 21:40 – 21:50 | R (`413f851`, Engram re-read); production restored 21:51 |

## Follow-up

- Repeat A (one boot, ~10 min) once the USB write has finished (Dirty < 1 GiB, no `sda` writes); if it is still
  ~411, again right after a reboot (the 12-16 matrix ran 23 minutes after one). 423.7 there closes the item as host.
- Harness: record Dirty, block-device write rates and major faults with the host settings, and flag a session that
  starts with a bulk writer running; compare decode only between sessions with equal host state.
- Do not re-baseline BENCHMARKS.md decode rows from today's runs.

## Addendum (2026-12-21 00:52 – 01:12 PST): the decode check on a clean host

The USB disk write ended before 22:30 PST. [Session decode-clean](../harness/plans/decode-clean-20261220.md) re-ran the
check's N1 / N2 (two fresh boots of `white-whale:522d84e`, production's settings, the check's fixture) with the host
facts recorded before every boot. Raw data and tables:
[results/agents/decode-clean-20261220/](../results/agents/decode-clean-20261220/)
([`tables.md`](../results/agents/decode-clean-20261220/tables.md)).

**Verdict: production decode equals the 2026-12-16 matrix in every cell; the ~3 % was the host's IO load.**

| Item | N1 | N2 |
|---|---|---|
| Before the boot: nr_dirty / writeback (pages) | 284 / 0 | 446 / 0 |
| Before the boot: IO pressure `some` avg10 / avg60 | 0.00 / 0.58 % | 0.00 / 0.06 % |
| Before the boot: Engram page cache | 110.67 of 110.91 GB | 110.91 of 110.91 GB |
| ~400k waves: IO pressure, Dirty, Engram lowest | 0.0–1.0 %, 0.0–7.6 GiB, 103.3 GiB | 0.0–0.9 %, 0.0–8.0 GiB, 103.3 GiB |
| ~400k waves: major faults (C1–C6) | 33 | 16 |
| Xid, faults, hangs, request errors | 0 | 0 |

Aggregate decode tok/s against the 12-16 matrix (`413f851`, N1 / N2 mean):

| Context | C | 12-16 mean | 12-21 N1 / N2 | 12-21 mean | Δ % |
|---|---:|---:|---:|---:|---:|
| ~25k | 1 | 449.6 | 448.9 / 448.6 | 448.8 | −0.2 % |
| ~25k | 2 | 617.9 | 614.2 / 615.7 | 614.9 | −0.5 % |
| ~25k | 3 | 728.6 | 735.1 / 734.1 | 734.6 | +0.8 % |
| ~25k | 4 | 815.0 | 817.7 / 817.1 | 817.4 | +0.3 % |
| ~25k | 5 | 873.8 | 878.7 / 878.9 | 878.8 | +0.6 % |
| ~25k | 6 | 863.2 | 870.5 / 864.8 | 867.7 | +0.5 % |
| ~400k | 1 | 423.7 | 423.3 / 423.8 | 423.5 | −0.0 % |
| ~400k | 2 | 495.7 | 494.8 / 494.6 | 494.7 | −0.2 % |
| ~400k | 3 | 594.0 | 593.1 / 594.4 | 593.7 | −0.0 % |
| ~400k | 4 | 663.2 | 663.0 / 663.4 | 663.2 | +0.0 % |
| ~400k | 5 | 688.7 | 687.3 / 688.1 | 687.7 | −0.1 % |
| ~400k | 6 | 681.6 | 686.4 / 687.2 | 686.8 | +0.8 % |

- Every cell within −0.5 to +0.8 % of 12-16 (the matrix's run-to-run spread is up to 2.3 %); N1 / N2 spread ≤ 0.7 %.
  Per-client and slowest-client tables are in `tables.md` (−1.4 to +0.9 %).
- Hashes: every row equals the 12-16 runs and the check's.
- Expert cache: ~400k-call misses 26,904 / 26,687, capacity 12,902 (the check's flags-on N1 / N2: 26,888 / 26,918).
- Decode-phase free-VRAM floor (250 ms): ~400k 1,046 MiB (GPU 1) / 1,296 MiB (GPU 2), ~25k 1,318 / 1,358 MiB: still
  below 1.4 GiB at C3–C6, as in the check; that watch item stays open.
- The `413f851` boot was not needed (the order set by the coordinator: only if ~400k stayed below the band).
- BENCHMARKS.md's decode table (12-16) stays representative; not changed.
- Production (`white-whale:latest` = `522d84e`) restored by the harness at 01:12, health 200.
- Lesson for decode sessions: check nr_dirty and IO pressure before the first boot; a bulk writer costs 3 % at ~400k
  C1 even with the Engram cache resident, and up to 8 % when it collapses.
