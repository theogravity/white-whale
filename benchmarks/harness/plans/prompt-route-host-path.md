# Prompt route host path: `WW_ROUTE_SPLIT` (plan, 2026-12-20)

> **Status (2026-12-20):** run in two sessions (mode 1, then mode 2 per §7); not shown, not kept
> ([report](../../reports/prompt-route-host-path-20261220.md)). The text below is unchanged.

Bracket for branch `experiment/prompt-route-host-path` (from `main` `aea8abf9`). Written before GPU time; not run
yet. Design, the host timeline and the identity argument:
[prompt-route-host-path note](../../../docs/notes/prompt-route-host-path-2026-12-20.md).

- **Image:** `white-whale:<sha>` of the branch head that passed the CPU and Python suites (`LATEST` not set). The
  report names it.
- **Base settings:** every arm runs production settings (`production.env`, the five prompt-path flags since
  2026-12-19) and the harness pins. `ALL5` below passes the five explicitly so `arm.sh` can check them.
- `ALL5` = `WW_PROMPT_SYNC_DIET=1 WW_PROMPT_FUSE_CHAIN=1 WW_ROUTE_READ_SM=1 WW_HOT_BEFORE_COLD=1 WW_X_PUSH_EARLY=2`.
- **Questions:**
  - Is `WW_ROUTE_SPLIT=1` faster than both neighbouring controls at 60k and 196k (X against C1, C2)?
  - Does the peer's hot launch move ~0.5 ms earlier per layer (captures NC / NX)?

## 1. Steps

| Step | What | Flags (on top of production settings, the harness pins and `ALL5`) | Extra |
|---|---|---|---|
| M | CPU tests | — | done in the CPU phase: `route_split_tests`, the flag tests, the full CPU and Python suites |
| G | GPU identity test `cuda_route_split_matches` | production.env, subset plan, no hot pin | `tools/test_gpu.sh`, modes 0 / 1 / verify / 0 |
| C1 | cold timed arm | none | — |
| X | cold timed arm | `WW_ROUTE_SPLIT=1` | 505k |
| C2 | cold timed arm | none | 505k |
| PV | planning identity boot (untimed) | `WW_ROUTE_SPLIT=verify` | planning only |
| W | warm c1 decode guard | `warm_bracket.sh C X:WW_ROUTE_SPLIT=1 C`, `PHASES=c1` | one primed engine, runtime flips |
| NC | nsys capture, one cold ~196k prompt (untimed) | none | `WW_NVTX=1` |
| NX | nsys capture, one cold ~196k prompt (untimed) | `WW_ROUTE_SPLIT=1` | `WW_NVTX=1` |

- One cold boot per cold arm, empty private prefix tier, each arm its own process (`session.sh` → `arm.sh`).
- Neighbouring controls: C1 and C2 for X.
- Timed prompts (every timed arm): warm-up 5k (`5000,602047`), then session cmp-1214's prompts in `prompts.sh` item
  form (`<words>,<seed>`): ~60k `19000,602041` and `19000,5817`, ~196k `62000,602042` and `62000,5818`. With
  `BIG=1` also ~505k `160000,602043`. `tools/cold_prefill.py --timing-only`, inside `measure_begin` / `measure_end`.
- **Planning (PV):** `app_build.py --tasks planning`, not timed. The verify mode builds every split layer's lists a
  second time and compares them; it is never used in a timed arm.
- **Warm decode (W):** the lever applies only to prompt layers of at least 128 rows, so decode cannot reach it. W is
  the guard the brief asks for: one client, `--rounds 2`, 404k prime.
- **Captures:** 8 s nsys window from +5 s into one cold ~196k prompt (`62000,700001`), CUDA + NVTX only
  (`nsys-light.yml`). They embed the API key: they stay in `/tmp/ww-rs/nsys` and never enter git. Analysis:
  `analysis/host_route_segments.py` (export with `nsys export --type sqlite`).

## 2. Gates

| Gate | Check | Where |
|---|---|---|
| GPU identity (step G) | modes 0 / 1 / verify / 0: equal peer-landing, h and x digests at every fused boundary, equal tokens, equal KV + DSpark snapshots; split counter > 0 in 1 and verify, verified = split in verify, 0 mismatches, mode 0 counters unchanged | `G.log` |
| Flags reached the boot | `GET /admin/flags` of the six names (`ALL5` + `WW_ROUTE_SPLIT`) equals the arm's; a mismatch ends the arm (exit 6) and the session | `arm.sh`, `<label>.meta` |
| Cold identity | every prompt's content hash in X equals C1's and C2's, and session cmp-1214's references (`3fc17bbcefdd`, `c9381c90daa7`, `0875c8c13364`, `9cd7e4e2545f`; 505k `46cdedc48ca4`) | `table.py` |
| Planning identity | PV's `plan1` greedy `61da3309f2d4` with `WW_PREFIX_TURN_STEPS=0` (the harness pins it); `route_split_mismatches` 0, `route_split_verified` > 0 | `table.py` (DIFFER stops the session) |
| Lever took effect | X: `route_split` grows; controls: absent or unchanged | `table.py` "Lever counters" |
| VRAM floor | minimum free VRAM per GPU in the timed prompts (`<label>.vram`, 250 ms); no failed allocation | `table.py`, server log |
| Xid | count before and after every boot; a new Xid stops the session | `arm.sh` (exit 5) |
| Fatal lines | `FATAL_RE` in each server log stops the session | `arm.sh` |
| Host | `power1_cap` (expect 225000000) and GPU clocks per arm and at the session start | `<label>.meta`, `session.log` |

## 3. Verdict rule

`WW_ROUTE_SPLIT=1` is **kept** when all of these hold:

- identity holds: step G, every cold hash equal to the controls', planning `61da3309f2d4`, 0 verify mismatches;
- it is faster than **both** neighbouring controls, outside the ~1 % cold-prefill noise (quote the controls' spread);
- no regression elsewhere: the VRAM floor, scratch recoveries / OOM retries, the 505k sample (one sample; it decides
  only on a clear regression), warm c1 decode outside the warm bracket's band.

A gain inside the noise is "not shown". The captures do not decide; they confirm or refute the mechanism (note §4.2).

## 4. Commands

From the worktree (`/home/theo/src/ww-route`). The session script takes the production checkout's env file and stops
and restores production itself.

```bash
cd /home/theo/src/ww-route
R=benchmarks/results/agents/prompt-route-host-path-20261220
WW_IMAGE=white-whale:<sha> nohup env -u SHELLOPTS bash $R/session.sh > $R/session.out 2>&1 &
```

- No arguments run the full order of section 1.
- Single steps run as `session.sh C1 'X:WW_ROUTE_SPLIT=1,BIG=1'`.
- Exit 75: another job holds the GPU lock (retry later; `LOCK_WAIT=<s>` waits).
- Poll every ≤ 60 s with one check (`tail -3 $R/bracket/session.log`).
- Results: `$R/bracket/table.md` and `session.log`; per arm `<label>.meta`, `.jsonl`, `-plan.jsonl`,
  `metrics-*.json`, `.vram`, `.server.log`; `G.log`; warm decode in `$R/bracket/W/`.
- **Restore:** `STOP_PRODUCTION=1` is set by the script. The restore trap brings production back once at the end. The
  last line of `session.out` is `production: up` or `production: DOWN`. Check `tools/ww status` afterwards.
- After the session, delete `bracket/prefix-scratch/`, the warm bracket's tier for this image
  (`~/.cache/white-whale-bracket/<image id>`), `/tmp/ww-rs/nsys` and any `/run/user/1000/ww-auth.*` the session left.

## 5. Time budget

Arm times from session router-early-fp8-push (2026-12-19): a cold timed arm 2–3 min after a ~6 min boot, a planning
boot ~8 min.

| Step | Estimate |
|---|---|
| G | ~20 min |
| Three cold timed arms, 505k on two | ~30 min |
| PV | ~8 min |
| W (one boot, 404k prime, three c1 arms) | ~20 min |
| NC, NX | ~15 min |
| Restore and checks | ~5 min |
| **Total** | **~1 h 40 min**; stop at 2 h 30 min |

## 6. Stop rules

- A failed G, a new Xid, a fatal server-log line, a flag mismatch, a hash mismatch or a verify mismatch stops the
  session (`session.sh` exits on the first failed step; the restore trap runs).
- Do not re-run an arm to chase a better number. A second sample is a new plan entry.

## 7. Second session: `WW_ROUTE_SPLIT=2` (amendment 2026-12-20, before its GPU time)

Session 1 (image `white-whale:4e73b4d`, 08:28–08:58) found mode 1 flat. Its captures showed why: the per-layer worker
thread took 0.87 ms from its spawn to its hot group against 0.22 ms for the same decode and `group_lists` on the
engine thread, so the peer's hot launch moved only 0.09 ms ([note §7](../../../docs/notes/prompt-route-host-path-2026-12-20.md#7-results-2026-12-20)).
Mode 2 decodes both lists on the engine thread, the peer's before the worker starts.

- **Image:** `white-whale:b96a8a1` (`LATEST` not set), branch head after the mode-2 commit; full suites first.
- **Steps:** `G C1 X2:WW_ROUTE_SPLIT=2,BIG=1 C2:BIG=1 PV2:WW_ROUTE_SPLIT=verify,PLAN_ONLY=1 NC2:NSYS=1
  NX2:WW_ROUTE_SPLIT=2,NSYS=1`, output in `bracket2/`. G now runs 0 / 1 / 2 / verify / 0. `verify` is mode 2 plus the
  comparison since this commit (PV in session 1 compared mode 1's lists).
- **No warm decode arm:** session 1's W (mode 1) was flat and decode cannot reach either mode (prompt layers of at
  least 128 rows only). That is the proportionate-testing rule.
- Gates and verdict rule as in sections 2 and 3, for X2 against its neighbours C1 and C2 of this session.
- **Command:** `WW_BENCH_OUT=$R/bracket2 TABLE_LABELS="C1 X2 C2 PV2" WW_IMAGE=white-whale:b96a8a1 session.sh <steps>`.
- **Budget:** ~35 min (G ~3, three cold arms ~8, PV2 ~8, two captures ~4, restore).
