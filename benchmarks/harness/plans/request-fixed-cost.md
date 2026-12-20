# Request fixed cost: the per-request part of cold-prompt TTFT (plan, 2026-12-20)

> **Status (2026-12-20):** step M written before its GPU time; the lever steps (section 3) are added before theirs.

Plan for branch `experiment/request-fixed-cost` (worktree `/home/theo/src/ww-fixed`, from `main` `da755d8b`), for
whoever works on the 60k cold-prefill gap against vLLM. Design and results:
[request-fixed-cost note](../../../docs/notes/request-fixed-cost-2026-12-20.md).

- Drivers: `benchmarks/results/agents/request-fixed-cost-20261220/session.sh` and `arm.sh` (from session
  prompt-route-host-path's; `EXTRA_LEVERS` names this branch's flags for the `/admin/flags` check, `WARM=0` skips the
  warm re-sends).
- Every arm: production settings (`production.env`) + the harness pins + `ALL5` (the five prompt-path flags), one cold
  boot, empty private prefix tier, one process per arm.
- Timed prompts: warm-up `5000,602047`, then `19000,602041` `62000,602042` `19000,5817` `62000,5818` (session
  cmp-1214's ~60k / ~196k, two seeds each); `BIG=1` adds `160000,602043` (~505k). `tools/cold_prefill.py
  --timing-only` inside `measure_begin` / `measure_end`.
- Warm restore check (every arm, after the timed window): re-send `19000,602041` and `62000,602042` with
  `--expect-cache-hit`; the hash must equal the cold run's.

## 1. Step M: measure production (one boot)

| Step | Image | Flags on top of production + pins + `ALL5` | Output |
|---|---|---|---|
| M | the production image (`white-whale:latest` = `white-whale:2b0892a` at writing) | `WW_PREFILL_TIMING=1 WW_STEP_TIMING=1` | `bracket/M.*`; per-step table by `analysis/request_breakdown.py` |

- Not a timed comparison arm: the timing flags add host work per chunk. It gives the step structure (rows, decoder
  or not, `total_ms`, `gap_ms` before each step) and the engine's own `prefill ... seconds=` per request.
- Command: `WW_IMAGE=white-whale:2b0892a session.sh M:WW_PREFILL_TIMING=1,WW_STEP_TIMING=1`.
- Budget: ~12 min (boot ~6 min, prompts ~2 min, restore). Stop rules: a new Xid, a fatal log line, a flag mismatch.
