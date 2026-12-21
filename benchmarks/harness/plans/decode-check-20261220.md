# Plan: decode check of white-whale:522d84e (2026-12-20)

Quick check that the production-to-be image (all 2026-12-19/20 prompt-path flags plus F5 `WW_Q_EPILOGUE_BF16=1`)
did not regress decode. Reuses session decode-matrix (2026-12-16,
[report](../../reports/decode-matrix-20261216.md)).

| Item | Value |
|---|---|
| Image | `white-whale:522d84e` (`sha256:cb4c9d5a01b2`), production's image since the F5 promotion |
| Settings | `production.env` of `origin/main` `102294d7` (the six prompt-path flags and F5 on) plus the matrix's pins: `WW_PREFIX_TURN_STEPS=1`, `WW_IDLE_OWN_OUTPUT=1`, `WW_DEFAULT_MAX_TOKENS=65536`, `WW_MOE_STATS=0`, `WW_STEP_TIMING=1` |
| Runs | N1, N2: two fresh boots, one after the other (the matrix's two White Whale samples) |
| Fixture | the matrix's: `decode.sh SERVER=external CLIENTS="1 2 3 4 5 6" WAVES=3 VARY=7 MAX_TOKENS=1500 DISTINCT=1 PRIME=1`, contexts ~25k (`FUNCTIONS=700`) then ~400k (`FUNCTIONS=10080`) in one boot |
| Baseline | the matrix's White Whale N1 / N2 on `413f851` (same pack, fixture and pins); its run-to-run spread (≤ 2.3 % per cell) is the noise band |
| Recorded | per cell aggregate and per-client tok/s, hashes, 250 ms free-VRAM sampler per GPU (floor per context and per client count), expert-cache misses per context (`/metrics`), Xid before / after each boot, host settings (CPU cap, LACT, GPU limits) before each run |
| Gates | Xid change, fatal log line, hang or failed client: stop. Hashes per cell identical N1 vs N2, and compared with the matrix's records |
| Verdict | a cell regresses when the N mean is below the matrix mean by more than the band (2.3 %) |
| Budget | ~12 min per boot, ~30 min total plus waiting for the GPU job lock (exit 75: retry every 5 min) |
| Production | `STOP_PRODUCTION=1`, the harness restore trap (`tools/ww up`) at the end |

Driver: [`session.sh`](../../results/agents/decode-check-20261220/session.sh) (lock, idle check, stop, runs, restore) and
[`matrix.sh`](../../results/agents/decode-check-20261220/matrix.sh) (one boot).

## Amendment (2026-12-20, before GPU time and after N1 / N2)

- Before GPU time the coordinator dropped the planned `white-whale:c39f589` baseline boots (B / N / B): the baseline is
  the 12-16 matrix data; N runs twice (N1, N2). This plan's table already describes that form.
- After N1 / N2 (~400k −3 to −6 % against 12-16): one attribution boot O1 on the same image with the six prompt-path
  flags and F5 at 0 (`ARM_O1` in `session.sh`), same fixture, ~10 min.
