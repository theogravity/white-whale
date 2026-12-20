# Six-client cold prime regression: attribution and fix (plan, 2026-12-20)

Bracket for branch `experiment/prime-regression`. Written before GPU time. Design, evidence and hypotheses:
[prime-regression note](../../../docs/notes/prime-regression-2026-12-20.md).

- **Question 1:** which of the five prompt levers puts the first six-client 404k cold prime after boot into the
  scratch-recovery storm (4,396 retries; 227 s against 182 s on 2026-12-15)?
- **Question 2:** does the fix restore the prime and keep the single-prompt gains, with identical hashes?
- **Fix under test:** `Pool::reuse_fitting_after_oom` (`src/runtime.rs`). Inside sync-diet prompt chunks, a refused
  plain allocation first reuses an idle buffer of a fitting size. It waits on the outstanding layer fence, else on a
  reader snapshot. Only then does it fall back to the scratch recovery. Counter: `prompt_sync_diet_oom_reuses`. It
  changes allocation only (no kernel, no arithmetic), so there is no prefix epoch bump. With `WW_PROMPT_SYNC_DIET=0`
  the path is unchanged.

## 1. Method

- **One cold boot per arm.** The trap needs the post-boot pool and cache state: the second cold six-session wave of
  the same comparison boots had 0 retries and ran 10 % faster than on 12-15
  ([note, section 1](../../../docs/notes/prime-regression-2026-12-20.md#1-the-numbers)). So runtime flips on a held
  engine after a prime cannot show the regression.
- **Boot settings:** as the comparison session's native boots. Production's own flags
  (`native-flags.env`, copied from session cmp-20261220) and its pins
  (`WW_PREFIX_TURN_STEPS=1 WW_IDLE_OWN_OUTPUT=1 WW_DEFAULT_MAX_TOKENS=65536 WW_MOE_STATS=0 WW_STEP_TIMING=1`), then
  the arm's flags.
- **Per boot:** fresh, emptied prefix tier; Engram shards read once; one 64-token warm-up request.
- **Prime arms:** the timed prime `six_streams.py --seed 26611502719397 --input 404000 --output 128 --rounds 1`.
- **Prompt arms:** `cold_prefill.py --timing-only`: warm-up `5000,602047`, then 60k and 196k with seeds a
  (`602041` / `602042`) and b (`5817` / `5818`), as the combo session.
- **Driver:** `benchmarks/results/agents/prime-regression-20261220/session.sh`. It holds the GPU job lock, sets
  `STOP_PRODUCTION=1`, and restores production through the exit trap. Table: `table.py`.

## 2. Arms

| Step | Arm | Image | Flags on top of production | Samples |
|---|---|---|---|---|
| A | C1, C2, C3 | `white-whale:3688164` | none (all five on) | 3, interleaved |
| A | OFF | `3688164` | all five `=0` | 1 |
| A | nSD / nFC / nRS / nHB / nXP | `3688164` | one lever `=0` each (`WW_PROMPT_SYNC_DIET`, `WW_PROMPT_FUSE_CHAIN`, `WW_ROUTE_READ_SM`, `WW_HOT_BEFORE_COLD`, `WW_X_PUSH_EARLY`) | 1 each; a second for any arm that decides the verdict |
| B | F1, F2 | the fix image `white-whale:<sha>` | none | 2 |
| C | PC1, PC2 / PF1, PF2 | `3688164` / fix image | none; prompt mode | 2 each, interleaved |

Order: C1 OFF nSD nFC C2 nRS nHB nXP C3, then F1 C4 F2, then PC1 PF1 PF2 PC2.

## 3. Gates and records

| Gate | Check |
|---|---|
| Identity | Prime hashes = `warm_bracket.py` `PRIME_REF` on every arm; single-prompt content and reasoning hashes equal across PC and PF |
| Xid | Count unchanged after every boot; a new Xid stops the session |
| Fatal lines | `lib.sh` `FATAL_RE` count 0 |
| Fix verdict | F1 / F2 prime within the noise band (±8 %) of the OFF arm or better, `scratch_recoveries` back to tens, single-prompt 60k / 196k means not above PC (±8 % band) |

Per arm: prime wall, first-token mean / min / max, `scratch_recoveries`, `prompt_sync_diet_pool_allocations`,
`prompt_sync_diet_oom_reuses`, expert evictions, meminfo invalidations, VRAM floor per GPU.

## 4. Time budget

About 6 min per prime arm (boot 90 s, warm-up, prime 180–230 s, teardown) and 3 min per prompt arm.

| Step | Arms | Time |
|---|---:|---:|
| A | 9 | ~55 min |
| B | 3 | ~18 min |
| C | 4 | ~12 min |
| Total | 16 | ~85 min plus the restore |
