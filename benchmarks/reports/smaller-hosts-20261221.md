# Session smaller-hosts-20261221: the 192 GB and 128 GB settings verified under a memory cap (2026-12-21)

Functional check of `deploy/ram-192gb.env` and `deploy/ram-128gb.env` on the 256 GB workstation, for readers of
[docs/requirements.md "Smaller hosts"](../../docs/requirements.md#smaller-hosts-192-gb-and-128-gb). Not a benchmark:
one boot per configuration, every speed number is a **single sample**.

- **Plan:** [smaller-hosts-20261221](../harness/plans/smaller-hosts-20261221.md).
- **Raw data:** [results/agents/smaller-hosts-20261221/](../results/agents/smaller-hosts-20261221/).
- **Image:** `white-whale:latest` = `white-whale:c346924` (v1.5.0, `sha256:29469fd857ad`).
- **Host:** CPU cap 225 W, stock GPU settings, unchanged through the session; Xid 0 → 0.

## Verdict

| Configuration | Cap | Works | Settings file after this session |
|---|---:|---|---|
| 192 GB host, 16 GB reserve | 163 GiB | **Yes** | `WW_SWAP_RAM_MIB=8192`, `WW_ENGRAM_RANDOM_READ=1` (added) |
| 128 GB host, 16 GB reserve | 104 GiB | **Yes, slower** | `WW_SWAP_RAM_MIB=2048`, `WW_PREFIX_RAM_MIB=4096`, `WW_ENGRAM_RANDOM_READ=1` (added) |

- No OOM kill, request error, engine fault or new Xid in any of the eight capped boots.
- Every single-shot output was hash-identical to production's references.
- **One setting added to both files:** `WW_ENGRAM_RANDOM_READ=1` ([Engram readahead](#engram-readahead)). Without it
  the 128 GB host was impractical: cold 196k TTFT 160.5 s.
- **`WW_MAX_SEQS=4` does not help** on 128 GB ([fewer concurrent sessions](#fewer-concurrent-sessions)); not adopted.

## Method

### The memory cap

The engine container ran with a cgroup v2 limit, `mem_limit` = `memswap_limit` (no swap). Cap = host RAM minus the
16 GB reserve (the conservative end of the 8–16 GB the user requires):

| Host | Host RAM | Cap |
|---|---:|---:|
| 192 GB | 178.8 GiB | 163 GiB |
| 128 GB | 119.2 GiB | 104 GiB |

An earlier pass used caps for an 8 GiB reserve (170 / 111 GiB); its data is kept as a
[secondary record](#secondary-record-170--111-gib-caps).

What the cgroup charges, checked on this host (`memory.stat` of the container's cgroup):

- **Pinned host memory is charged, as `shmem`.** The CUDA pinned allocations (cold plan, embedding table, vision
  encoder, staging rings) appear as 63.0 GiB of `shmem` after boot and 64.4 GiB at the end. `unevictable` stayed 0:
  the pinned pages are not on the unevictable list.
- **Page cache is charged to the cgroup whose process first reads a page.** Production at 256 GB showed this: its
  cgroup held 69.8 GiB of `file` (67.6 of it `shmem`) while both Engram shards were 100 % resident, charged to the
  shell that had warmed them.
- So before every boot the driver dropped the pack's page cache (`posix_fadvise(DONTNEED)` on every file,
  `evict.py`; Engram residency 0.0 % after it).
- After boot it read the two Engram shards from inside the container (`docker exec cat`), charged to the cap: the
  state of a host that has been serving for a while.

### Limits of the simulation

- The kernel's own memory outside the cgroup (slab of other cgroups, the GPU driver, other processes) is not simulated.
  The rest of the host had ~80 GiB free, so only cgroup reclaim ran, never global reclaim.
- Dirty-page thresholds are host-wide, sized from 256 GB.
- The NVMe drives, CPU and GPUs are this workstation's.
- The reserve itself was not consumed by other programs.

### Boot and workload

- **Compose:** production's own definition with the settings file last, plus an override (container
  `white-whale-bench`, `restart: "no"`, the cap, a fresh scratch prefix tier):
  `docker compose --env-file deploy/.env --env-file ~/llm/models/.env --env-file deploy/ram-<n>gb.env -f compose.yml -f deploy/profiles/tp2-prefill.yml -f memcap.yml`.
- **Environment against production's:** in the final runs only the settings file's names differ (production had been
  restarted with `tools/ww up`). Against the rotation tool's container (pass A), `compose.yml` also sets 25 names
  the tool's template leaves unset.
- **Host check before every boot:** `nr_dirty` 1,255–2,580 pages, `/proc/pressure/io` some avg10 ≤ 0.30 %, no build
  running.

| Step | Fixture | Gate |
|---|---|---|
| Cold prompts | `tools/cold_prefill.py --timing-only`: 5000,602047 (warm-up), 19000,5817 (60k), 62000,5818 (196k) | Content and reasoning hashes equal to session cmp-20261221 N1 and N2, set b |
| C1 and C6 ~25k | `decode.sh` SERVER=external CLIENTS="1 6" WAVES=2 VARY=7 MAX_TOKENS=1500 DISTINCT=1 PRIME=1 FUNCTIONS=700 | Rows equal to session decode-matrix N1 |
| C1 ~400k | Same, CLIENTS="1" FUNCTIONS=10080 | Same |
| Three-turn chat | `chat3.py`: thinking off, then thinking on with a tool; T = 0 | `kv_reused_decode_rows` rises |
| Image | `image1.py`: one 512 × 512 PNG data URL | 200, the answer names both colours |

- **Sampled every 5 s** (`sampler.sh`): cgroup `memory.current` / `memory.peak` / `memory.stat` / `memory.events`,
  the container's IO and memory pressure, host IO pressure, `nr_dirty`. Engram residency (`fincore`) every 15 s.

## Results at the 16 GB reserve

### Workload

| Measure | 256 GB (production) | 192 GB | 128 GB |
|---|---:|---:|---:|
| Boot (`/metrics` `boot_time_s`) | 93 s | 87 s | 86 s |
| Cold 60k TTFT | 3.82 / 3.78 s | 6.45 s | 11.01 s |
| Cold 196k TTFT | 12.16 / 12.13 s | 15.62 s | 31.07 s |
| C1 ~25k decode | 532 / 533 tok/s | 513 tok/s | 484 tok/s |
| C6 ~25k decode | 932 / 928 tok/s | 873 tok/s | 799 tok/s |
| C1 ~400k decode | 471 / 471 tok/s | 448 tok/s | 402 tok/s |
| Single-shot hashes equal to the references | — | 2 / 2 cold, 23 / 23 decode rows | 2 / 2 cold, 23 / 23 decode rows |
| Three-turn chat: `kv_reused_decode_rows` | +50 | +50 | +50 |
| Image request | answered | answered | answered |

Single samples, not a benchmark. Sources of the 256 GB column:

- TTFT: session cmp-20261221, runs N1 / N2, set b ([report](final-native-vs-vllm-20261221.md)).
- Decode: its matrix runs M1 / M2, first measured wave. The matrix ran C2–C5 between C1 and C6, these runs did not.
- Boot: production's restart at the end of this session, also with the pack out of the page cache.
- Chat and image: production before the session (`prod256-*.json*`).

The reuse rows come from the thinking-off chain's third turn. The thinking-with-tool chain stored a snapshot per
turn but restored none: the re-sent history drops the reasoning, so the prefix no longer matches.

### Memory

| Measure | 192 GB (163 GiB cap) | 128 GB (104 GiB cap) |
|---|---:|---:|
| `memory.peak` | 163.0 GiB (the cap) | 104.0 GiB (the cap) |
| After boot: `memory.current` / `shmem` / Engram resident | 91.8 / 63.0 GiB / 12.3 % | 91.8 / 63.0 GiB / 12.3 % |
| End: `shmem` (pinned) / `anon` / `kernel` | 64.4 / 4.9 / 1.3 GiB | 64.4 / 4.9 / 1.3 GiB |
| Prefix RAM tier at the end | 4.0 of 6 GiB | 4.0 of 4 GiB (full) |
| Swap RAM tier | never used | never used |
| `memory.events`: `max` / `oom` / `oom_kill` | 1,987 / 0 / 0 | 17,021 / 0 / 0 |
| Engram resident during the workload | 71.0–82.3 % | 15.6–25.1 % |
| Peak container memory pressure (some avg10) | 3.6 % | 3.6 % |
| Peak container IO pressure (some avg10) | 24.8 % | 57.7 % |
| Peak `nr_dirty` (prefix-tier disk writes) | 505,847 pages | 505,747 pages |

- **Pinned memory registration succeeded under both caps:** `cold plan: 4900 experts (60.8 GiB) pinned in 24 s`, the
  hot set, the embedding table (1.23 GiB) and the vision encoder (926 MiB) pinned as at 256 GB.
- **What the engine holds:** ~70.6 GiB that reclaim cannot take (`shmem` + `anon` + `kernel`); `anon` includes the
  4 GiB the prefix RAM tier filled. The rest of the cap is page cache, which the cgroup filled to the limit.
- **The cap is always full** once the Engram tables are read: the page cache takes whatever the engine leaves.
- **Engram residency is lower than the budget's page-cache row** (~83 / ~32 GiB): the tables share the page cache
  with the pack's other files and the prefix tier's disk writes.

## Engram readahead

The Engram tables are hashed 128-byte rows. With readahead on (the default, `WW_ENGRAM_RANDOM_READ=0`), a missed row
reads ~128 KiB around it (the drive's `read_ahead_kb` is 128). When the tables do not fit, those extra pages evict
other rows.

| Run | Cap | Cold 60k / 196k TTFT | C1 ~400k | `workingset_refault_file` | `memory.events max` |
|---|---:|---:|---:|---:|---:|
| 192 GB, readahead on | 163 GiB | 10.78 / 17.49 s | 443 tok/s | 31.7 M | 8,439 |
| 192 GB, readahead off | 163 GiB | 6.45 / 15.62 s | 448 tok/s | 6.0 M | 1,987 |
| 128 GB, readahead on | 111 GiB | 46.84 / 160.47 s | 339 tok/s | 323.7 M | 143,276 |
| 128 GB, readahead off | 111 GiB | 10.26 / 24.48 s | 419 tok/s | 31.9 M | 12,962 |

- With readahead on, the 128 GB container's memory pressure (some avg10) peaked at 39.7 % during the workload; off: 2.3 %.
- Outputs are identical either way (the hint changes only how pages are read).
- Both settings files now set `WW_ENGRAM_RANDOM_READ=1`. Production at 256 GB keeps 0: its tables stay fully cached.

## Fewer concurrent sessions

`WW_MAX_SEQS=4` (with readahead off) on the 128 GB configuration, 104 GiB cap, against the same file with six:

| Measure | `WW_MAX_SEQS=6` | `WW_MAX_SEQS=4` |
|---|---:|---:|
| Expert-cache capacity / resident | 12,902 / 12,748 slots | 12,902 / 12,555 slots |
| Cold 60k / 196k TTFT | 11.01 / 31.07 s | 11.09 / 30.96 s |
| C1 ~25k / ~400k | 484 / 402 tok/s | 482 / 398 tok/s |
| C6 ~25k | 799 tok/s | 697 tok/s (71 rotations through the swap tier) |
| `memory.peak`, Engram resident | 104.0 GiB, 15.6–25.1 % | 104.0 GiB, 15.8–24.9 % |

- It does not help: the freed VRAM does not grow the expert cache, whose budget is `WW_MOE_CACHE_GIB` (80 GiB per GPU).
  Host memory is unchanged, so the Engram page cache is too.
- It costs concurrency: six clients share four slots, and two always wait. `WW_MAX_SEQS=3` was therefore not run.

## Secondary record: 170 / 111 GiB caps

The first two passes used caps for an 8 GiB reserve. Pass A's cold-prompt client did not start (a driver bug:
`python3 -I` hid the tools' own modules); its other steps passed and it is kept in `caps-170-111/passA/`.

| Run | Cold 60k / 196k TTFT | C1 ~25k / C6 ~25k / C1 ~400k | Engram resident | `memory.peak` |
|---|---:|---:|---:|---:|
| 192 GB, readahead on, 170 GiB | 6.49 / 13.84 s | 523 / 889 / 450 tok/s | 88.4–96.9 % | 170.0 GiB |
| 128 GB, readahead on, 111 GiB | 46.84 / 160.47 s | 442 / 722 / 339 tok/s | 27.9–44.2 % | 111.0 GiB |
| 128 GB, readahead off, 111 GiB | 10.26 / 24.48 s | 482 / 798 / 419 tok/s | 21.2–32.0 % | 111.0 GiB |

Every run passed the same gates: no OOM kill, no request error, hashes equal.

## Production

- Stopped with `tools/ww down` and restored with `tools/ww up` by the driver's exit trap four times:
  11:42–11:54, 11:54–12:10, 12:11–12:18 and 12:19–12:41 PST.
- At the end: container `white-whale`, `white-whale:latest` (`sha256:29469fd857ad`), healthy.
- `docker inspect` shows `Memory=0`, `MemorySwap=0`; cgroup `memory.max` = `max`.
- Production's settings are unchanged: `WW_SWAP_RAM_MIB=49152`, `WW_PREFIX_RAM_MIB=6144`, `WW_ENGRAM_RANDOM_READ=0`,
  `WW_MAX_SEQS=6`, `WW_PREFIX_OWN_OUTPUT_KV=1`.
- A chat through LiteLLM answered correctly. The Engram shards were read back into the page cache (100 % resident).
