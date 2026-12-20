# Router early, narrow x push: the x push per fused-expand slice (plan, 2026-12-19)

Bracket for branch `experiment/router-early-fp8-push` (from `candidate/prefill-round2`). Written before GPU time; not
run yet. Design and the identity argument:
[router-early-fp8-push note](../../../docs/notes/router-early-fp8-push-2026-12-19.md).

The brief asked for four arms: C / XR (early router) / XP (narrow push) / XRP (both). The note changes that:

| Briefed arm | Status | Why |
|---|---|---|
| XR, `WW_ROUTER_EARLY` | dropped, not built | the router already follows the expand directly on the candidate; nothing to move ([note §2](../../../docs/notes/router-early-fp8-push-2026-12-19.md#2-the-early-router-on-the-candidate)) |
| XP, `WW_X_PUSH_FORMAT` | dropped, not built | no narrower form of x is bit-identical: the int8 step follows a per-expert sign/scale vector ([note §1](../../../docs/notes/router-early-fp8-push-2026-12-19.md#1-what-the-expert-kernels-do-with-x)) |
| XRP | dropped | both of the above |
| XS1, XS2: `WW_X_PUSH_EARLY=1` / `2` | **built**, measured here | the push per fused-expand slice ([note §4](../../../docs/notes/router-early-fp8-push-2026-12-19.md#4-built-instead-ww_x_push_early-the-push-per-fused-expand-slice)) |

- **Image:** `white-whale:3688164` (`LATEST` not set), built 2026-12-19 from `3688164e` with
  `deploy/build-image.sh host`. Later commits change only the plan and records.
- **Base settings:** every arm runs production settings, the harness pins and the four round-2 levers (`ALL4` below).
  The control is the candidate, not production. `WW_X_PUSH_EARLY` needs `WW_PROMPT_FUSE_CHAIN=1`. The candidate's
  own bracket ([prefill-round2-combo](prefill-round2-combo.md)) decides the four levers; this one decides only the
  push.
- `ALL4` = `WW_PROMPT_SYNC_DIET=1 WW_PROMPT_FUSE_CHAIN=1 WW_ROUTE_READ_SM=1 WW_HOT_BEFORE_COLD=1`.
- **Questions:**
  - Is the push per slice faster than the candidate at 60k and 196k (XS2, XS1)?
  - Does the mechanism of the note hold? Captures NC / NX2: push end against the top-k, the last `wo_b` slice
    landing, the peer's first hot kernel.

## 1. Steps

| Step | What | Flags (on top of production settings, the harness pins and `ALL4`) | Extra |
|---|---|---|---|
| M | mock ordering test (CPU) | — | done in the CPU phase (2026-12-19, archive of `3688164e`): `x-push-early` passes, and so do the other cases except `hop-staging`, `hop-staging-direct` and `hop-collect` (decode hop fusion, code this branch does not touch; not checked on the base archive) |
| G | GPU identity test `cuda_x_push_early_matches` | production.env, subset plan, no hot pin | `tools/test_gpu.sh`, modes 0 / 1 / 2 / 0 |
| C1 | cold timed arm | none | — |
| XS2 | cold timed arm | `WW_X_PUSH_EARLY=2` | 505k |
| XS1 | cold timed arm | `WW_X_PUSH_EARLY=1` | — |
| C2 | cold timed arm | none | 505k |
| P2 | planning identity boot (untimed) | `WW_X_PUSH_EARLY=2` | planning only |
| NC | nsys capture, one cold ~196k prompt (untimed) | none | `WW_NVTX=1` |
| NX2 | nsys capture, one cold ~196k prompt (untimed) | `WW_X_PUSH_EARLY=2` | `WW_NVTX=1` |

- One cold boot per arm, empty private prefix tier, each arm its own process (`session.sh` → `arm.sh`).
- Neighbouring controls: C1 and C2 for XS2 and XS1.
- Timed prompts (every timed arm): warm-up 5k (`5000,602047`), then session cmp-1214's prompts in `prompts.sh`
  item form (`<words>,<seed>`): ~60k `19000,602041` and `19000,5817`, ~196k `62000,602042` and `62000,5818`.
  With `BIG=1` also ~505k `160000,602043`. `tools/cold_prefill.py --timing-only`, inside `measure_begin` /
  `measure_end`.
- **Planning (P2):** `app_build.py --tasks planning`, not timed: the identity check of the mode-2 path on a long
  agent run (`plan1`).
- **Captures:** 8 s nsys window from +5 s into one cold ~196k prompt (`62000,700001`, as the owner-window session),
  CUDA + NVTX only (`nsys-light.yml`). The captures embed the API key: they stay in `/tmp/ww-rx/nsys` and never enter
  git. Analysis: `analysis/push_window.py` (per layer: push slices, last `wo_b` slice landing, top-k, the peer's
  first hot `recipe_rows`).
- No warm decode bracket: the lever acts only in the fused prompt chain (`prompt_fuse::plan` requires a prompt chunk).
  Decode cannot reach it. That is the proportionate-testing rule.
- `WW_WOB_SLICES` / `WW_COLLECT_SLICES` / `WW_ENGRAM_RETURN_SLICES` stay at production's 4 in every arm; `arm.sh`
  checks them.

## 2. Gates

| Gate | Check | Where |
|---|---|---|
| GPU identity (step G) | modes 0 / 1 / 2 / 0: equal peer-landing digests after every layer's staging, equal h / x digests at every fused boundary, equal tokens, equal KV + DSpark snapshots; mode 1 and 2 counters > 0, mode 2 early free > 0, mode 0 counters unchanged | `G.log` |
| Flags reached the boot | `GET /admin/flags` of the five names (`ALL4` + `WW_X_PUSH_EARLY`) equals the arm's; a mismatch ends the arm (exit 6) and the session | `arm.sh`, `<label>.meta` |
| Cold identity | every prompt's content hash in XS2 / XS1 equals C1's and C2's. Also compare with session cmp-1214's references (`3fc17bbcefdd`, `c9381c90daa7`, `0875c8c13364`, `9cd7e4e2545f`; 505k `46cdedc48ca4`). The candidate's XA arm (all four levers) matched all five on 2026-12-19, so a control off them points to the image, not this lever | `table.py` |
| Planning identity | P2's `plan1` greedy `61da3309f2d4` with `WW_PREFIX_TURN_STEPS=0` (the harness pins it) | `table.py` |
| Lever took effect | XS1 / XS2: `x_push_early` and `x_push_early_slices` grow; XS2: `x_push_early_free` grows; `x_push_early_declined` 0 on the timed prompts; controls: the four counters absent or unchanged | `table.py` "Lever counters" |
| VRAM floor | minimum free VRAM per GPU in the timed prompts (`<label>.vram`, 250 ms); no failed allocation | `table.py`, server log |
| Xid | count before and after every boot; a new Xid stops the session | `arm.sh` (exit 5) |
| Fatal lines | `FATAL_RE` in each server log stops the session | `arm.sh` |
| Host | `power1_cap` (expect 225000000) and GPU clocks per arm and at the session start | `<label>.meta`, `session.log` |

## 3. Verdict rule

`WW_X_PUSH_EARLY=n` is **kept** when all of these hold:

- identity holds: step G, every cold hash equal to the controls', planning `61da3309f2d4`;
- it is faster than **both** neighbouring controls at 60k and at 196k, each by more than the ~1 % cold-prefill noise
  (the controls' run-to-run spread; quote it);
- no regression elsewhere: the VRAM floor of the timed prompts, scratch recoveries / OOM retries, the 505k sample
  (one sample each; it decides only on a clear regression).

A gain inside the noise is "not shown", not "kept". If both modes pass, keep the faster. Mode 1 is the fallback:
it has no state that crosses a layer. The captures do not decide; they confirm or refute the mechanism (note §4.2).

## 4. Commands

From the worktree (`/home/theo/src/ww-router`). The session script takes the production checkout's env file and stops
and restores production itself.

```bash
cd /home/theo/src/ww-router
R=benchmarks/results/agents/router-early-fp8-push-20261219
WW_IMAGE=white-whale:3688164 nohup env -u SHELLOPTS bash $R/session.sh > $R/session.out 2>&1 &
```

- No arguments run the full order of section 1 (G and the cold arms, P2, NC, NX2).
- Single steps run as `session.sh C1 'XS2:WW_X_PUSH_EARLY=2,BIG=1'`.
- Exit 75: another job holds the GPU lock (retry later; `LOCK_WAIT=<s>` waits).
- Poll every ≤ 60 s with one check (`tail -3 $R/bracket/session.log`).
- Results:
  - `$R/bracket/table.md` (written at the end) and `session.log`;
  - per arm `<label>.meta`, `.jsonl`, `-plan.jsonl`, `metrics-*.json`, `.vram`, `.server.log`;
  - `G.log`.
- Capture analysis, after the session: `python3 $R/analysis/push_window.py /tmp/ww-rx/nsys/NX2.sqlite` (export with
  `nsys export --type sqlite`), the same for NC.
- **Restore:** `STOP_PRODUCTION=1` is set by the script. The restore trap brings production back once at the end. The
  last line of `session.out` is `production: up` or `production: DOWN`. Check `tools/ww status` afterwards.
- After the session, delete `bracket/prefix-scratch/` and `/tmp/ww-rx/nsys`.

## 5. Time budget

Arm times from the candidate's own bracket (2026-12-19 19:00–19:40, `prefill-round2-combo` session log): a cold timed
arm took 2–3 min, a traced planning boot ~8 min.

| Step | Estimate |
|---|---|
| G (model load, 5 prompt passes of 3 × 12,288 + 77 tokens) | ~20 min |
| Four cold timed arms, 505k on two | ~12 min |
| P2 (boot, planning; no allocation trace) | ~6 min |
| NC, NX2 (boot, one prompt, capture) | ~10 min |
| Restore and checks | ~5 min |
| **Total** | **~55 min**; stop at 1 h 30 min |

## 6. Stop rules

- A failed G, a new Xid, a fatal server-log line, a flag mismatch or a hash mismatch stops the session (`session.sh`
  exits on the first failed step; the restore trap runs).
- Do not re-run an arm to chase a better number. A second sample is a new plan entry.
