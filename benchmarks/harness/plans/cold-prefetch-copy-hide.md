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

Placeholder: filled in before any bracket GPU time (arms, gates, commands, budget).

## Rules

- One session script holds the GPU job lock (fd 9) for the whole run; exit 75 = another agent holds it: retry later.
- `STOP_PRODUCTION=1`; the harness restore trap brings production back; check `tools/ww status` + one chat request.
- Record `/sys/class/hwmon/hwmon5/power1_cap` (expect 225000000), `nvidia-smi` clocks, Xid count before and after
  every boot; a new Xid stops the session.
- Every foreground command under 10 minutes; long runs in the background with polls.
