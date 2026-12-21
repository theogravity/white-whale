# Plan: session smaller-hosts-20261221 (2026-12-21)

Functional check of the two smaller-host settings files (`deploy/ram-192gb.env`, `deploy/ram-128gb.env`): does
White Whale boot and serve the workload on a 192 GB and a 128 GB host? Not a benchmark: one boot per configuration,
single samples. Report: [smaller-hosts-20261221](../../reports/smaller-hosts-20261221.md).

- **Simulation:** this host has 256 GB. The engine container gets a cgroup v2 memory cap (`mem_limit` =
  `memswap_limit`, no swap) of host RAM minus the ~8 GiB OS reserve the budget assumes: 170 GiB (192 GB host), 111 GiB
  (128 GB host). The cgroup charges the container's anonymous memory, its pinned shared memory and the page cache its
  own reads fault in. Before each boot the model pack's page cache is dropped (`posix_fadvise(DONTNEED)` per file),
  so the Engram tables are charged to the container when it reads them, not to an earlier reader.
- **Compose:** `compose.yml` + `deploy/profiles/tp2-prefill.yml` (production's definition) with `--env-file
  deploy/.env --env-file ~/llm/models/.env --env-file deploy/ram-<n>gb.env`, image `white-whale:latest`
  (= `c346924`, v1.5.0), plus an override: container `white-whale-bench`, `restart: "no"`, the cap, a fresh scratch
  prefix tier.
- **Driver:** `results/agents/smaller-hosts-20261221/session.sh`: GPU job lock for its whole life, idle check,
  production recorded and stopped with `tools/ww down`, per configuration (192 then 128): host check (`nr_dirty`,
  `/proc/pressure/io`), host settings (225 W), Xid; page-cache drop; boot; Engram warm-up through the container
  (`docker exec cat`, charged to the cap); workload; teardown. The `EXIT` trap restores production with `tools/ww up`
  (no cap) and records `docker inspect` memory limits.

| Step | Fixture | Gate |
|---|---|---|
| Cold prompts | `tools/cold_prefill.py --timing-only` 5000,602047 (warm-up), 19000,5817 (60k), 62000,5818 (196k) | content + reasoning hashes equal session cmp-20261221 N1 / N2 set b |
| C1 / C6 25k | `decode.sh` SERVER=external CLIENTS="1 6" WAVES=2 VARY=7 MAX_TOKENS=1500 DISTINCT=1 PRIME=1 FUNCTIONS=700 | no client error; rows compared with session decode-matrix N1 |
| C1 400k | same, CLIENTS="1" FUNCTIONS=10080 | same |
| Three-turn chat | `chat3.py`: thinking off, T = 0 | `/metrics` `kv_reused_decode_rows` rises |
| Image | `image1.py`: one PNG data-URL request | 200, answer names the colours |

- **Sampled every 5 s:** cgroup `memory.current`, `memory.stat` (anon, file, shmem, unevictable), `memory.events`,
  container `io.pressure` / `memory.pressure`, host `/proc/pressure/io`; Engram residency (`fincore`) every 15 s.
- **Stop rules:** OOM kill, fatal log line, dead container, new Xid, changed host setting: stop the queue, find the
  cause, fix the env file, re-test.
- **Time:** ~25 min per configuration, ~1 h total.

## Changes during the session (2026-12-21)

- **Caps:** the user required a reserve of 8–16 GB for the OS and other programs, verified at the 16 GB end. The
  driver's caps moved from 170 / 111 GiB to 163 / 104 GiB; the earlier runs stay as a secondary record
  (`caps-170-111/`).
- **Trial arms:** `WW_ENGRAM_RANDOM_READ=1` (128 GB cold 196k took 160 s with readahead on) on both configurations, and
  on the user's request `WW_MAX_SEQS=4` on 128 GB (`extra-<run>.env`, passed after the settings file).
- **Driver fixes:** the cold-prompt client runs without `-I` (pass A failed to import its modules); the sampler's
  pressure columns read the right file.
