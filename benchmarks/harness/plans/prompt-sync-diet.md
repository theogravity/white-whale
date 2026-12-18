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

## Bracket

Written 2026-12-17 after step 1 and the implementation (design note §1–§5). One image for every arm, controls
included: the branch build `white-whale:<sha>` (`LATEST` not set). Production settings + harness pins
(`WW_PREFIX_TURN_STEPS=0`, `WW_THINK_STYLE=none`); a cold boot and a fresh prefix tier per arm. The flag is
runtime-switchable, but the timed arms boot cold so each measures cold prompts on a fresh engine, as cmp-1214 did.

### Order

Driver `session.sh` in the results directory (one GPU job lock for all steps; nested arms with `NO_RESTORE=1`, one
restore at the end):

| # | Label | Settings | Measures |
|---|---|---|---|
| 0 | G | `tools/test_gpu.sh cuda_prompt_sync_diet_matches` (production.env exported, 336-expert subset plan `cold-test-plan.json` as in session cold-prefetch, no hot pin) | identity off / on / off, every diet site taken |
| 1 | C1 | flag unset | TTFT |
| 2 | X | `WW_PROMPT_SYNC_DIET=1`, `PLAN=1`, `BIG=1` | TTFT, 505k, planning greedy, counters |
| 3 | C2 | flag unset, `PLAN=1` | TTFT, planning greedy (decode and VRAM comparison) |
| 4 | N | X under `nsys launch -t cuda,nvtx` (light), one cold 196k (`62000,700001`), 8 s from +5 s | sync census against P1 |
| 5 | W | `warm_bracket.sh C X:WW_PROMPT_SYNC_DIET=1 C`, `PHASES=c1` | decode sanity: C1 step ms, VRAM floor |

Per timed arm (`arm.sh`, copied from session cold-prefetch):

- 5k warm-up `5000,602047`, then the timed window: cold `19000,602041`, `62000,602042`, `19000,5817`, `62000,5818`
  (the cmp-1214 seeds: two seeds per size; references from cmp-1214 and from session cold-prefetch);
- `/metrics` before and after the prompts (`prompt_sync_diet_*`);
- free VRAM sampled every 250 ms from boot to teardown;
- power cap, clocks, Xid before and after the boot;
- the candidate flag is unset before every boot (session prompt-mirror-h trap).

### Gates

| Gate | Rule |
|---|---|
| Identity | G passes; X's four cold-prompt content and reasoning hashes equal C1's (and cmp-1214's); planning `61da3309f2d4` on X and C2 |
| Win | ≥ 4 % lower TTFT at 60k and at 196k than both controls (mean of the two seeds) |
| Decode | W: X's C1 step ms not worse than both neighbouring controls beyond their spread; VRAM floor reported |
| Faults | Xid count unchanged after every boot; a new Xid stops the session |

### Budget

G ~8 min, C1 ~5 min, X ~13 min, C2 ~11 min, N ~5 min, W ~15 min: ~60 min of GPU time, one session.

## Rules

- One session script holds the GPU job lock (fd 9) for the whole run; exit 75 = another agent holds it: retry later.
- `STOP_PRODUCTION=1`; the harness restore trap brings production back; check `tools/ww status`.
- Record `/sys/class/hwmon/hwmon5/power1_cap` (expect 225000000), `nvidia-smi` clocks, Xid count before and after
  every boot; a new Xid stops the session.
- The worktree has no `deploy/.env`: the scripts take the production checkout's env file (`WW_ENV_FILE`), as in
  session prompt-lanes-threaded.
- Every foreground command under 10 minutes; long runs in the background with polls.
