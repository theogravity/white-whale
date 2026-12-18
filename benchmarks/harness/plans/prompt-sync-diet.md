# Plan: prompt-sync-diet (2026-12-17)

Experiment `WW_PROMPT_SYNC_DIET` (design: [prompt sync diet note](../../../docs/notes/prompt-sync-diet-2026-12-17.md)):
remove device-wide synchronisations and synchronous frees from the single-lane prompt path, bit-exact by
construction. Branch `experiment/prompt-sync-diet`; raw data
`benchmarks/results/agents/prompt-sync-diet-20261217/`.

## Step 1: call-site attribution capture (production image, no code change)

The light capture of session cold-prefetch (`/tmp/ww-cpf/nsys/P1.sqlite`) has no backtraces, so the allocator calls
(`cudaFree`, `cudaMalloc`) and the synchronous copies can only be placed by layer and neighbouring kernels. One
capture with backtraces names their callers.

| Item | Value |
|---|---|
| Image | `white-whale:latest` (= `white-whale:c39f589`, production) |
| Boot | harness `server_up` with production settings + pins, `WW_NVTX=1`, `WW_PREFILL_TIMING=1`, engine under `nsys launch -t cuda,nvtx --cuda-graph-trace=node --cudabacktrace=memory:20000,sync:20000` (`nsys-bt.yml`; output in `/tmp/ww-sd/nsys`) |
| Workload | 5k warm-up (seed 602047), then one cold ~196k prompt (`62000,602042`) with a 6 s capture from +5 s |
| Analysis | `analysis/nsys_sync_census.py` (the census without backtraces), `analysis/nsys_callchains.py` and the note's call-site table |
| Not a measurement | Backtraces slow the host; no timing from this capture is used. No timed window is marked |
| Budget | ~12 min, one boot |

## Step 2: bracket

Written after the implementation; see [Bracket](#bracket).

## Rules

- One session script holds the GPU job lock (fd 9) for the whole run; exit 75 = another agent holds it: retry later.
- `STOP_PRODUCTION=1`; the harness restore trap brings production back; check `tools/ww status`.
- Record `/sys/class/hwmon/hwmon5/power1_cap` (expect 225000000), `nvidia-smi` clocks, Xid count before and after
  every boot; a new Xid stops the session.
- The worktree has no `deploy/.env`: the scripts take the production checkout's env file (`WW_ENV_FILE`), as in
  session prompt-lanes-threaded.
- Every foreground command under 10 minutes; long runs in the background with polls.
