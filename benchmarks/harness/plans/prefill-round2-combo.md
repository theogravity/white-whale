# Prefill round 2: the combined candidate (plan, 2026-12-19)

Bracket for branch `candidate/prefill-round2`, which merges three experiment branches, each with a default-off,
runtime-switchable lever. Written before GPU time. **Run 2026-12-19 18:59 – 20:04 PST: all four promoted
([session report](../../reports/prefill-round2-combo-20261219.md)).** The
[combination review](../../../docs/notes/prefill-round2-combo-review-2026-12-19.md) is folded in (fusion
recovery fix, `verify` only in identity runs, slice counts fixed, `WW_HOT_BEFORE_COLD` hash-gated).

| Lever | Branch | Measured alone (2026-12-17) |
|---|---|---|
| `WW_PROMPT_SYNC_DIET=1` | `experiment/prompt-sync-diet` | −3 to −8 % cold TTFT, bit-identical ([report](../../reports/prompt-sync-diet-20261217.md)) |
| `WW_PROMPT_FUSE_CHAIN=1` | `experiment/owner-chain-fusion` | −2.7 / −1.9 % at 60k / 196k; one 505k sample +5.0 % ([report](../../reports/owner-chain-fusion-20261217.md)) |
| `WW_ROUTE_READ_SM=1` | `experiment/owner-window-critical-path` | with `WW_HOT_BEFORE_COLD`: −3.3 % on one 196k capture; no per-lever bracket yet ([report](../../reports/owner-window-critical-path-20261217.md)) |
| `WW_HOT_BEFORE_COLD=1` | `experiment/owner-window-critical-path` | as above |

- **Image:** `white-whale:d457236` (`LATEST` not set), built from `d457236a`, which carries the review's fusion fix:
  `retired_shared` is released right after the attention-boundary expand
  ([review A](../../../docs/notes/prefill-round2-combo-review-2026-12-19.md#a-the-fusion-branchs-scratch-recovery-jump)).
  Later commits change only the harness, tests and records. `white-whale:e03fc74` (the merge without the fix) is
  not for this bracket.
- **Questions:**
  - Do the levers add up (XA, all four)?
  - Does the measured pair hold together (XB, sync diet + fusion)?
  - Does each owner-window lever earn its place alone (XR, XH: the per-lever verdicts the owner-window session
    planned but did not run)?

## 1. Arms

One cold boot per arm, empty private prefix tier, in this order. Each arm is its own process (`session.sh` →
`arm.sh`).

Timed arms:

| Arm | Flags (on top of production settings and the harness pins) | Extra |
|---|---|---|
| C1 | none | — |
| XA | all four: `WW_PROMPT_SYNC_DIET=1 WW_PROMPT_FUSE_CHAIN=1 WW_ROUTE_READ_SM=1 WW_HOT_BEFORE_COLD=1` | 505k |
| XB | `WW_PROMPT_SYNC_DIET=1 WW_PROMPT_FUSE_CHAIN=1` | — |
| C2 | none | 505k |
| XR | `WW_ROUTE_READ_SM=1` | — |
| XH | `WW_HOT_BEFORE_COLD=1` | — |
| C3 | none | — |

Traced identity boots (untimed, planning only, `WW_SCRATCH_RECOVERY_TRACE=1 WW_ALLOC_TRACE=1`; both boot-only, and
`WW_ALLOC_TRACE` is slow, so they stay out of the timed arms):

| Arm | Flags | Extra |
|---|---|---|
| PC | none | control recoveries and hash |
| PA | all four | the combination's hash and recoveries |
| PB | sync diet + fusion | the fix's check: pooled-scratch recoveries per chunk |
| PR | `WW_ROUTE_READ_SM=1`, flipped to `verify` through `/admin/flags` before planning | the only `verify` run |
| PH | `WW_HOT_BEFORE_COLD=1` | the lever's first planning hash |

Warm decode: W = `warm_bracket.sh C XA C` on one boot, `PHASES=c1`.

- Neighbouring controls: C1 and C2 for XA and XB; C2 and C3 for XR and XH.
- `WW_ROUTE_READ_SM=verify` adds a synchronous copy and a stream drain per layer: only PR uses it, never a timed
  arm ([review B-iii](../../../docs/notes/prefill-round2-combo-review-2026-12-19.md#b-iii-ww_route_read_sm-vs-staged-h2d-and-the-router-wait)).
- `WW_WOB_SLICES`, `WW_COLLECT_SLICES` and `WW_ENGRAM_RETURN_SLICES` stay at production's 4 / 4 / 4 in every arm.
  The fusion's deferral depends on them, and nothing flips them at runtime. `arm.sh` checks the three values against
  `production.env` after each boot (exit 6 on a difference).
- Every timed arm: warm-up 5k (`5000,602047`), then the timed prompts of session cmp-1214, in `prompts.sh` item form
  (`<words>,<seed>`): ~60k `19000,602041` and `19000,5817`, ~196k `62000,602042` and `62000,5818`. With `BIG=1`,
  ~505k `160000,602043` too. `tools/cold_prefill.py --timing-only`, inside `measure_begin` / `measure_end`.
- **Planning:** `app_build.py --tasks planning` on the P boots only. It is not timed: it is the identity check and
  the scratch-recovery comparison.
- **Warm decode (W):** `warm_bracket.sh C XA:<all four> C` with `PHASES=c1` (one client, `--rounds 2`, 404k prime). All
  four flags are runtime-switchable, so the arms flip through `/admin/flags` on one primed engine. The prime is cold
  on the first run per image (`PREFIX_SCOPE=image`).

## 2. Gates

| Gate | Check | Where |
|---|---|---|
| Flags reached the boot | `GET /admin/flags` value of each of the four names equals the arm's (empty for unset); a mismatch ends the arm (exit 6) and the session | `arm.sh`, `<label>.meta` |
| Cold identity | every prompt's content hash equals the controls' and session cmp-1214's (`3fc17bbcefdd`, `c9381c90daa7`, `0875c8c13364`, `9cd7e4e2545f`; 505k `46cdedc48ca4`) | `table.py` |
| Planning identity | `plan1` greedy `61da3309f2d4` with `WW_PREFIX_TURN_STEPS=0` (the harness pins it) on every P boot | `table.py` |
| `WW_HOT_BEFORE_COLD` identity (**required**) | XH's four cold hashes and PH's planning hash equal the references. The recipe's down kernel accumulates with atomic adds, and hot-first changes block scheduling; this lever has never been hash-checked ([review C](../../../docs/notes/prefill-round2-combo-review-2026-12-19.md#c-identity-of-the-combination)) | `table.py` |
| Verify mode | PR's planning with `WW_ROUTE_READ_SM=verify`: `route_read_sm_mismatches` 0, `route_read_sm_verified` > 0 | `<label>.metrics-after.json` |
| Slice counts | `WW_WOB_SLICES` / `WW_COLLECT_SLICES` / `WW_ENGRAM_RETURN_SLICES` = production's (4) in every arm | `arm.sh`, `<label>.meta` |
| Lever took effect | XA: `prompt_sync_diet_*`, `prompt_fuse_chain` and `owner_window` counters grow; XB: the first two only; XR / XH: their `owner_window` counter only; controls: none | `table.py` "Lever counters" |
| Scratch recoveries | `scratch_recoveries` and `errors.oom_retries` per arm (timed prompts and whole arm), and the server log's `pooled-scratch` lines per burst (about one prompt chunk). Before the fix, fusion gave 36–40 per planning chunk (469 recoveries against 58 off). With the fix, PA and PB must show 0–6 per chunk, as PC. More points to a second retained buffer: stop and read the `WW_ALLOC_TRACE` histogram | `table.py` |
| VRAM floor | minimum free VRAM per GPU in the timed prompts (`<label>.vram`, 250 ms); no failed allocation | `table.py`, server log |
| Xid | count before and after every boot; a new Xid stops the session | `arm.sh` (exit 5), `session.log` |
| Fatal lines | `FATAL_RE` (`lib.sh`) in each server log stops the session | `arm.sh` |
| Host | `power1_cap` (expect 225000000) and GPU clocks (SM, max SM, memory, power limit) per arm and at the session start | `<label>.meta`, `session.log` |

## 3. Verdict rule

A lever (or lever set: XA, XB) is **kept** when all of these hold:

- identity holds: cold hashes, planning hash, verify mismatches 0;
- it is faster than **both** neighbouring controls at 60k and at 196k, each by more than the ~1 % cold-prefill noise
  (run-to-run spread of the controls; quote it);
- nothing else regresses:
  - warm c1 decode (XA against both W controls, outside the warm bracket's band);
  - the VRAM floor of the timed prompts;
  - scratch recoveries and OOM retries: PA / PB above PC's 0–6 per chunk is a finding to explain before promotion.
    It is a regression if wall time, outputs or failures move.

There is no percentage bar. A gain inside the noise is "not shown", not "kept". The 505k pair (XA against C2) is one
sample each: it reports, it does not decide alone. It decides only on a clear regression (fusion's open item).

## 4. Commands

From the worktree (`/home/theo/src/ww-combo`, branch `candidate/prefill-round2`). The session script takes the
production checkout's env file (its `WW_ENV_FILE` line) and stops and restores production itself.

```bash
cd /home/theo/src/ww-combo
R=benchmarks/results/agents/prefill-round2-combo-20261219
WW_IMAGE=white-whale:d457236 nohup env -u SHELLOPTS bash $R/session.sh > $R/session.out 2>&1 &
```

- No arguments run the full order of section 1; single steps run as `session.sh C1 'XA:WW_PROMPT_SYNC_DIET=1,...,BIG=1'`.
- Exit 75: another job holds the GPU lock (retry later; `LOCK_WAIT=<s>` waits). Exit 3 from `stop_production`: the
  env file is missing or the sandbox flag leaked; nothing was stopped.
- Poll every ≤ 60 s with one check (`tail -3 $R/bracket/session.log`).
- Results: `$R/bracket/table.md` (written at the end), `session.log`, per arm `<label>.meta`, `.jsonl`,
  `-plan.jsonl`, `metrics-*.json`, `.vram`, `.server.log`; warm decode in `$R/bracket/W/`.
- **Restore** ([restore rule](../README.md#configuration)): `STOP_PRODUCTION=1` is set by the script. The restore
  trap brings production back once at the end (normal exit, error or signal); the last line of `session.out` is
  `production: up` or `production: DOWN`. Check `tools/ww status` from the production checkout afterwards.
- After the session, delete the warm bracket's tier for this image (`~/.cache/white-whale-bracket/<image id>`) and
  `bracket/prefix-scratch/`.

## 5. Time budget

| Step | Estimate |
|---|---|
| Seven cold arms (boot ~6–8 min, warm-up, ~1 min of prompts) | ~70 min |
| 505k on XA and C2 | ~2 min |
| Five traced planning boots (boot, slow-traced planning ~6 min) | ~65 min |
| W: boot, cold 404k prime, three c1 arms | ~30 min |
| Restore and checks | ~5 min |
| **Total** | **~3 h**; stop at 3 h 45 min |

## 6. Stop rules

- A new Xid, a fatal server-log line, a flag mismatch, a hash mismatch or `route_read_sm_mismatches` > 0 stops the
  session (`session.sh` exits on the first failed arm; the restore trap runs).
- Do not re-run an arm to chase a better number. A second sample of a lever is a new plan entry.

## 7. Harness fixes this plan relies on (2026-12-19, same branch)

- `gen_override.py` forwards every runtime flag and every engine flag of `tools/configuration.toml`. All four names
  reach a cold boot; two sessions' candidates booted flag-off before.
- `lib.sh` `apply_env` undoes the previous call's `ENV=VAL` exports, and `arm.sh` unsets the four names before
  sourcing `lib.sh`. Session prompt-mirror-h's control inherited the candidate flag.
- A leading `~/` in `WW_ENV_FILE` is expanded, and `stop_production` refuses (exit 3, nothing stopped) when the env
  file is missing. Session prompt-sync-diet's restore refused a literal `~` and production stayed down 3 min.
- Tests: `tests/test_harness_arms.py`.
- `arm.sh` checks the four lever values and the three slice counts through `GET /admin/flags` after every boot.
