# Plan: prompt-small-levers (2026-12-20)

Two exact prompt-path levers, both runtime flags, default off (design:
[prompt small levers note](../../../docs/notes/prompt-small-levers-2026-12-20.md)). Branch
`experiment/prompt-small-levers` (from `main` `5f06f3ba`). Written before GPU time.

| Lever | Flag | Target |
|---|---|---|
| F5: `wq_b` BF16 output from the cuBLASLt epilogue | `WW_Q_EPILOGUE_BF16=1` | cold TTFT (est. ~15 ms per 12,288-row chunk) |
| Engram `wkv` projection issued a layer early | `WW_ENGRAM_EARLY=1` | the six-client 404k cold prime (est. ~1 s), cold TTFT |

## Image and settings

| Item | Value |
|---|---|
| Image | `white-whale:<sha>` built from the branch commit with `deploy/build-image.sh host` (`LATEST` not set); every arm, controls included |
| Settings | `production.env` + harness pins (`WW_PREFIX_TURN_STEPS=0`, `WW_THINK_STYLE=none`) + production's six prompt-path flags (`ALL6`: `WW_PROMPT_SYNC_DIET`, `WW_PROMPT_FUSE_CHAIN`, `WW_ROUTE_READ_SM`, `WW_HOT_BEFORE_COLD`, `WW_X_PUSH_EARLY=2`, `WW_DEFER_CHECKPOINT_DECODER`) + the arm's values of the two levers, always passed explicitly (`0` on controls) and checked against `/admin/flags` after the boot |
| Controls | production's configuration (both levers 0) |
| Boots | one cold boot per cold arm, fresh prefix tier |
| Host | `/sys/class/hwmon/hwmon5/power1_cap` (expect 225000000) and `nvidia-smi` clocks per arm; Xid count before and after every boot |

## Order

One session script (`benchmarks/results/agents/prompt-small-levers-20261220/session.sh`) holds the GPU job lock
(exit 75 = another agent holds it: retry every 5–10 min) and runs, with `STOP_PRODUCTION=1`:

| # | Label | What | Measures |
|---|---|---|---|
| 0 | P | `qb16-epilogue-probe-20261220.cu` on GPU 1 (model-free, ~1 min) | algorithm configurations FP32 D vs BF16 D, bits of the epilogue BF16 vs FP32 + `__float2bfloat16_rn` at M = 12,288 / 4,096 / 1,024 / 160; ties, overflow, subnormal, NaN rows. **Not bit-identical: F5 stops** (no lossy variant; X1 and X12 dropped) |
| 1 | G | `tools/test_gpu.sh cuda_prompt_small_levers_match` (production.env, the 336-expert test plan, no hot pin) | arms C / Q / E / QE / C on one model: digests of both `wq_b` halves of every head-parallel layer, of h after each Engram update and at every fused boundary; tokens; KV + DSpark snapshots; counters |
| 2 | C1 | levers 0 | cold TTFT |
| 3 | X1 | `WW_Q_EPILOGUE_BF16=1` | cold TTFT |
| 4 | X2 | `WW_ENGRAM_EARLY=1` | cold TTFT |
| 5 | X12 | both 1 | cold TTFT |
| 6 | C2 | levers 0 | cold TTFT |
| 7 | CP | `PR=CP`: warm_bracket.sh, `PRIME=cold`, boot with levers 0; arms `C X12:<both 1> C`, `PHASES=c1,plan1` | six-client 404k cold prime (one sample), warm C1 decode guard (runtime flips on one engine), plan1 identity |
| 8 | XP | `PR=XP`: boot with the best arm's levers; arm `C` (= the boot values), `PHASES=plan1` | the prime on the best arm (one sample), plan1 identity |

Per cold arm (`arm.sh`): 5k warm-up `5000,602047`, then the timed window (`measure_begin` / `measure_end`): cold
`19000,602041` (~60k), `62000,602042` (~196k), `19000,5817`, `62000,5818` (two seeds per size, session cmp-1214's);
warm re-sends of the first 60k and 196k (cache hit, same hash); `/metrics` before and after; free VRAM every 250 ms.

## Gates

| Gate | Rule |
|---|---|
| Identity | P bit-identical (else F5 stops); G passes; every cold content hash equals C1's (and session cmp-1214's: 60k `3fc17bbcefdd` / `c9381c90daa7`, 196k `0875c8c13364` / `9cd7e4e2545f`); plan1 `621a01bf3ed2` (the single `plan1` task's reference) on every warm-bracket arm |
| Keep | bit-identical, faster than **both** neighbouring controls outside ~1 % noise on its target (X1: 60k / 196k TTFT; X2: the prime and 196k), no regression elsewhere (60k / 196k, warm C1 decode, VRAM floor, scratch recoveries) |
| Faults | Xid count unchanged after every boot; a new Xid stops the session |
| Engagement | X arms: `/metrics` `prompt_small_levers` shows `q_epilogue_direct` > 0 (X1) / `engram_early_finished` > 0 (X2); controls show neither |

## Budget

~1 min P, ~12 min G (model load + six arms), ~4 min per cold arm (5 arms, ~20 min), ~15 min CP (boot, cold prime
~160 s, three c1 arms), ~8 min XP: ~60 min. Production is restored by the restore trap at the end; then
`tools/ww status` and one chat request. Every foreground command under 10 minutes; the session runs in the background
with polls. Scratch tiers (`~/.cache/white-whale-bracket/<image id>`, the harness's private tiers) and
`/run/user/1000/ww-auth.*` directories left by the session are deleted at the end.

## Amendment (2026-12-20 15:45, after run 1)

Run 1 (`white-whale:4d2dfc3`, 15:34–15:38) stopped at G: the engine's F5 used the FP32 plan's algorithm struct on a
BF16 D, which cuBLASLt refuses (AlgoCheck invalid value), so every `wq_b` call declined (outputs identical, the
engagement check failed). Fix: the BF16 heuristic's entry with the FP32 configuration; the probe now judges that
entry too, and the GPU test reports every arm before failing. Run 2 repeats the whole order on `white-whale:522d84e`.
