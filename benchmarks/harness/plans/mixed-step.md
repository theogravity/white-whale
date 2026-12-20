# Plan: mixed-step (2026-12-20)

> Record copied to main 2026-12-20; code and raw data stay on branch `experiment/mixed-step` (not merged).

Stage 1 of "decode rows inside the prompt forward" (the multi-client planning gap). Design study first; GPU time only
for a baseline bracket the coordinator added. Design and model:
[mixed-step note](../../../docs/notes/mixed-step-2026-12-20.md). Raw data:
[results/agents/mixed-step-20261220/](https://github.com/theogravity/white-whale/tree/experiment/mixed-step/benchmarks/results/agents/mixed-step-20261220/).

- **Mixed-step prototype:** not built. The design study ends NO-GO ([note §4](../../../docs/notes/mixed-step-2026-12-20.md#4-go--no-go)),
  so there is no flag to bracket, no GPU identity test and no cold 60k guard.
- **Question of the GPU step (coordinator, 2026-12-20):** planning C3 aggregate fell 254.6 → 244.7 tok/s between
  cmp-1214 and cmp-20261220. Do production's prompt-path flags cost multi-client planning decode?
- **Image:** production's `white-whale:latest` at session start (recorded in `session.log`); one image, one held boot.
- **All flags are runtime-switchable** (`/admin/flags`, not idle-only): one boot, arms flip through
  `warm_bracket.py flip`.

## 1. Arms

| Set | Flags |
|---|---|
| C (production) | `WW_PROMPT_SYNC_DIET=1 WW_PROMPT_FUSE_CHAIN=1 WW_ROUTE_READ_SM=1 WW_HOT_BEFORE_COLD=1 WW_X_PUSH_EARLY=2`, plus `WW_DEFER_CHECKPOINT_DECODER=1` when the image has it |
| F (prompt flags off) | The same names `0` |

Every arm also sets `WW_PREFIX_TURN_STEPS=1` (production's schedule; the harness pins 0 at boot).

## 2. Steps (driver `session.sh` in the results directory)

| Step | What | Timed |
|---|---|---|
| H | One held cold boot (`warm_bracket.sh PRIME=none HOLD=1`, fresh private tier), set C at boot, `WW_STEP_TIMING=1` | no |
| P0 | Untimed prime: full planning set, `--clients 3`, T = 1, seed base 9001 (fills the tier so every arm restores the same first prompts) | no |
| P | C1a C1b Fa Fb C2a C2b: full planning set (as cmp-20261220's `plan-c3-t1-s1000`), `--clients 3`, T = 1; a = seed base 1000, b = 20261210 | yes |

- **Per run:** aggregate tok/s (app_build summary), per-client decode tok/s and the others-prefilling share
  (`analysis/c3_split.py`), TTFT of prefilling requests (≥ 1,024 computed rows), user and tool TTFT (`summ.py`).
- **Identity:** the flags are bit-identical by construction and by their brackets
  ([prefill-round2-combo](../../reports/prefill-round2-combo-20261219.md),
  [router-early-fp8-push](../../reports/router-early-fp8-push-20261219.md)). Seeded T = 1 at C3 is not reproducible
  across timing ([interleave-revival report](../../reports/interleave-revival-20261219.md)),
  so the T = 1 hashes are recorded, not gated.
- **Reading:** F against the mean of C1 and C2 per seed base. Noise band: the C1 / C2 spread, and two samples per set.
  A cost of the flags shows as F above both C neighbours at both seed bases.

## 3. Budget and gates

- ~10 min boot, ~9 min per run (cmp-20261220: 542–562 s), 7 runs: ~75 min.
- Stop on a new Xid, a fatal engine line or a dead engine (`fault`). The exit trap releases the hold and restores
  production; the last line of the harness output says `production: up`.
- GPU job lock; exit 75 = another job holds the GPUs, wait 5–10 min and retry.

## 4. Amendment (2026-12-20 13:50 PST, after run Fa): the fresh regime

- **The trap.** A seeded T = 1 run repeats most of an earlier run's text with the same seed base (Fa: 163,051 output
  tokens against C1a's 163,217). On one held boot the second and third runs of a seed base therefore restore the first
  run's stored prefixes: Fa computed far fewer prompt rows (7 prefilling requests against C1a's 26; others prefilling
  2.0 % against 4.4 %). Step P's F and C2 arms are replays; C1 is fresh. cmp-20261220's C3 rows were fresh.
- **Step P is kept as the replay-regime record:** F against C2 (both replays; not bracketed).
- **Part 2 (`session2.sh`), the fresh regime:** one held cold boot per arm (fresh private tier), flags at boot and in a
  flip with `WW_PREFIX_TURN_STEPS=1`, no prime, then seed base 1000 and 20261210 (both fresh on that boot). Order
  C1, F, C2. ~25 min per arm (boot ~2 min, ~11 min per run), ~75 min.
- Reading as before: F against both C neighbours per seed base, noise band = the C1 / C2 spread.
