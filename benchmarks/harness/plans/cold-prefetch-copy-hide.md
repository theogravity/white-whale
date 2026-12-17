# Plan: cold-prefetch-copy-hide (2026-12-17)

Experiment `WW_COLD_PREFETCH_LAYERS` (design: [cold prefetch note](../../../docs/notes/cold-prefetch-copy-hide-2026-12-17.md)):
upload a layer's cold experts during the attention phase so the inbound PCIe link is free at expert time, then
re-enable the r80 copy hiding (`WW_PREFILL_COPY_HIDE`). Branch `experiment/cold-prefetch-copy-hide`.

## Step 1: measurement-only profile (production image)

| Item | Value |
|---|---|
| Image | `white-whale:latest` (= `white-whale:c39f589`, production) |
| Boot | harness `server_up` with production settings + pins, `WW_NVTX=1`, `WW_PREFILL_TIMING=1`, engine under `nsys launch -t cuda,nvtx --cuda-graph-trace=node` (light override, output in `/tmp/ww-cpf/nsys`) |
| Workload | 5k warm-up (seed 602047), then one cold ~196k prompt (`cold_prefill.py --timing-only 62000,602042`, session cmp-1214 seed) with an 8 s capture starting 5 s after the request; then one untraced cold ~196k (`62000,5818`) for the host split |
| Analysis | `analysis/nsys_prefill.py` (per chunk: both / one / neither busy, families, copies with exposed ms, NVTX), `analysis/prefill_timing.py` (host split, `cold_from_host` per chunk) |
| Records | design note §2; raw text outputs in `benchmarks/results/agents/cold-prefetch-copy-hide-20261217/prof/`; captures stay in `/tmp` (they embed the key) |
| Budget | ~15 min, one boot |

## Step 2: bracket (written before the bracket runs)

See [the bracket section](#bracket).

## Bracket

Written 2026-12-17 after step 1 (design note §1–§6). Image `white-whale:f02174e` (branch commit `f02174e3`) for every
arm, controls included; production settings + harness pins; cold boot per arm (copy hiding is boot-only), fresh
prefix tier each.

### Order

| # | Label | Settings | Measures |
|---|---|---|---|
| 0 | G | `tools/test_gpu.sh cuda_cold_prefetch_matches` (production.env exported, host plan path) | identity at lead 0 / 1 / 2 / 0, hits > 0 |
| 1 | C1 | flags off | TTFT |
| 2 | X1 | `WW_COLD_PREFETCH_LAYERS=1` | TTFT, planning greedy, counters |
| 3 | X2 | `WW_COLD_PREFETCH_LAYERS=1 WW_PREFILL_COPY_HIDE=1` | TTFT, planning greedy, counters |
| 4 | X3 | `WW_PREFILL_COPY_HIDE=1` (the r80 contention control) | TTFT, planning greedy |
| 5 | C2 | flags off | TTFT |
| 6 | B | best arm, if it passes the gate: + cold ~505k (`160000,602043`) | TTFT |
| 7 | N1, N2, N3 | X1, X2, X3 under `nsys launch` (light): one cold 196k (`62000,700001`), 8 s capture from +5 s | exposed H2D / P2P per chunk (`h2d_phase.py`, `nsys_prefill.py`) |

Per timed arm (driver `arm.sh` in the session results directory):

- 5k warm-up `5000,602047`, then the timed window: cold `19000,602041` (~60k), `62000,602042` (~196k),
  `19000,5817`, `62000,5818` (the session cmp-1214 seeds: two seeds per size, references from cmp-1214 and step 1);
- `/metrics` before and after (`cold_prefetch` counters, `prefill_copy_hide_*`);
- free VRAM sampled every 250 ms (`nvidia-smi -lms 250`) from boot to teardown: the VRAM floor per arm;
- `PLAN=1` arms: planning greedy (`app_build.py --tasks planning`) after the timed window: digest `61da3309f2d4`;
- power cap, clocks, Xid before and after the boot.

### Gates

| Gate | Rule |
|---|---|
| Identity | Each arm's four cold-prompt content and reasoning hashes equal C1's (and cmp-1214's); planning `61da3309f2d4`; GPU test passes |
| Win | ≥ 4 % lower TTFT at 60k and at 196k than both controls (mean of the two seeds) |
| Decode | No regression: one `c1` warm phase (`warm_bracket.sh`, runtime flip of `WW_COLD_PREFETCH_LAYERS`) on the best arm vs control, only if the arm wins; else stated as not run (the flag only acts on chunks of ≥ 4,096 rows) |
| Faults | Xid count unchanged after every boot; a new Xid stops the session |

### Budget

~4 min per timed boot, +6 min per planning run, ~4 min per nsys boot, ~5 min GPU test: ~60 min in total. One session
script holds the GPU job lock for all of it; production is restored by the restore trap at its end.

## Rules

- One session script holds the GPU job lock (fd 9) for the whole run; exit 75 = another agent holds it: retry later.
- `STOP_PRODUCTION=1`; the harness restore trap brings production back; check `tools/ww status` + one chat request.
- Record `/sys/class/hwmon/hwmon5/power1_cap` (expect 225000000), `nvidia-smi` clocks, Xid count before and after
  every boot; a new Xid stops the session.
- Every foreground command under 10 minutes; long runs in the background with polls.
