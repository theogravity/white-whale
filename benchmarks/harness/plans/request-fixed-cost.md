# Request fixed cost: the per-request part of cold-prompt TTFT (plan, 2026-12-20)

> **Status (2026-12-20):** run (10:29–13:10 PST): the lever is shown, checked for moved work (§6–§7), re-qualified on
> the merged image (§8) and promoted ([report](../../reports/request-fixed-cost-20261220.md)). Sections 2–8 were
> written before their GPU time.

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

## 2. Lever: `WW_DEFER_CHECKPOINT_DECODER` (runtime, default off)

Step M showed the decoder passes of the store-point steps cost ~60–110 ms each, ~210–290 ms of a 60k request
([note §2](../../../docs/notes/request-fixed-cost-2026-12-20.md)). The lever runs a full-chunk store point's pass
after the first token and patches the held store image ([note §3](../../../docs/notes/request-fixed-cost-2026-12-20.md)).

| Step | What | Flags (on top of production + pins + `ALL5`) | Extra |
|---|---|---|---|
| G | GPU identity test `cuda_defer_checkpoint_decoder_matches` | production.env, subset plan, no hot pin | A/B/A: tokens and every RAM-tier target and DSpark entry byte-identical; on arm 3 deferred, held, run, published, 0 inline |
| C1 | cold timed arm | none | — |
| X | cold timed arm | `WW_DEFER_CHECKPOINT_DECODER=1` | `BIG=1` (505k) |
| C2 | cold timed arm | none | `BIG=1` |
| PV | planning identity (untimed) | `WW_DEFER_CHECKPOINT_DECODER=1` | `PLAN_ONLY=1` |
| W | warm C1 decode guard | `warm_bracket.sh C X:WW_DEFER_CHECKPOINT_DECODER=1 C`, `PHASES=c1` | one primed engine |

- Every cold arm ends with the warm restore check (re-send `19000,602041` and `62000,602042`, `--expect-cache-hit`):
  the restore must hit, the hash equal the cold run's, TTFT not worse than the controls'.
- `EXTRA_LEVERS=WW_DEFER_CHECKPOINT_DECODER` so `arm.sh` checks the flag through `/admin/flags`.
- Command: `GTEST=cuda_defer_checkpoint_decoder_matches WX=WW_DEFER_CHECKPOINT_DECODER=1
  EXTRA_LEVERS=WW_DEFER_CHECKPOINT_DECODER WW_IMAGE=white-whale:<sha> session.sh G C1
  X:WW_DEFER_CHECKPOINT_DECODER=1,BIG=1 C2:BIG=1 PV:WW_DEFER_CHECKPOINT_DECODER=1,PLAN_ONLY=1 W`.

## 3. Gates and verdict

As session prompt-route-host-path's plan (§2–§3), with these:

- identity: G passes; every cold hash of X equals C1's, C2's and session cmp-1214's references; the warm re-sends
  hit and give the cold hashes; planning `61da3309f2d4` (the whole planning set, `WW_PREFIX_TURN_STEPS=0`);
- lever counters: X `defer_decoder_passes` = `defer_decoder_published` > 0, `defer_decoder_dropped` 0; the controls
  have none;
- keep rule: X faster than both neighbouring controls at 60k and 196k outside ~1 % (quote the control spread), no
  regression at 505k (one sample), in the warm re-sends, the warm C1 guard, the VRAM floor or the Xid count.

## 4. Budget

| Step | Estimate |
|---|---|
| G | ~10 min |
| C1, X, C2 (505k on two) | ~12 min |
| PV | ~8 min |
| W | ~20 min |
| **Total** | **~50 min**; stop at 1 h 30 min |

## 5. Amendment (2026-12-20 11:38, before its GPU time): planning control

PV (lever on) showed a VRAM floor of 42 MiB on GPU 1 and 76 scratch recoveries; this session has no flag-off planning
arm on the same image to compare. PC: one planning boot, flag off, same image
(`session.sh PC:PLAN_ONLY=1,WARM=0`, ~8 min). Also G was re-run with a fourth arm that forces the inline completion
(`bracket-g2/`).

## 6. Amendment (2026-12-20, before its GPU time): is it only moving work past the first token?

Asked before a promotion: whole-request time, agent turns and a concurrency check. Image `white-whale:9cf33cb`.

| Part | What | Driver |
|---|---|---|
| A | One held boot (production settings, pins, `ALL5`), runtime arms C1 X1 C2 X2 C3 through `/admin/flags`: per arm a ~60k prompt with `max_tokens` 512 and a ~196k prompt with 2,048, greedy, streamed; the first prompt line names the arm (a new prefix, no restore; the same words and task as cmp-1214's `19000,602041` / `62000,602042`). TTFT, time to tokens 2 and 32, total request time | `hold.sh` → `probe.py` |
| A2 | Same boot: PC1 / PX / PC2, two concurrent cold ~60k prompts (`max_tokens` 64): the lever must stay inert (`defer_decoder_steps` unchanged) | `probe.py --pair` |
| B | Cold boots AC1 / AX / AC2 with production's turn settings (`WW_PREFIX_TURN_STEPS=1 WW_IDLE_OWN_OUTPUT=1`) and the comparison's closed-loop agent turns (`ud1`, `ud2`: planning halves, greedy, 2 s think time, exact re-send, 40k history) on a fresh tier | `session.sh AC1:...,AGENT=1 AX:... AC2:...` |

- Part B uses one boot per arm instead of a held engine: a greedy re-run on a held engine restores every prompt, and
  T = 1 seeds would change the text between arms.
- Promotion rule (coordinator): total request time not worse than both controls outside noise and TTFT better;
  agent-turn session wall not worse. Flat total time is a streaming win; worse total time blocks the promotion.
- Budget: A ~10 min, B ~35 min.

## 7. Amendment (2026-12-20 12:25, before its GPU time): total time on identical text

Part A's arms used a different first prompt line per arm, so their outputs (and the drafter's acceptance) differed:
total request time spread 6.28–7.21 s across the three 60k controls, too wide to judge. Part A': cold boots LC1 /
LX / LC2 (one per arm, `LONG=1`), each running the same two prompt sets (`cold1`, `cold2`: 60k with 512 tokens and
196k with 2,048) on a fresh tier, so every arm generates the same text. ~10 min.

## 8. Amendment (2026-12-20 12:47, before its GPU time): re-qualification of the merged image

Promotion rule: the measured image `9cf33cb` differs from `main` `5f06f3ba` (an always-zero `/metrics` field removed,
test code), so `white-whale:5f06f3b` is built from the merge and re-qualified: G (`cuda_defer_checkpoint_decoder_matches`,
four arms) and one cold C / X / C at 60k and 196k (`RC1:WW_DEFER_CHECKPOINT_DECODER=0`, `RX:…=1`,
`RC2:…=0`; production.env now carries `=1`, so the controls set 0). Gates as §3. Output `requal/`. ~15 min.
