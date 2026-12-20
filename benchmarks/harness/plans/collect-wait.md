# Collect wait: cold-upload ordering and the prompt owner share (plan, 2026-12-19)

Bracket for branch `experiment/collect-wait` (from `candidate/prefill-round2`). Written before GPU time; not run yet.
Design, mechanisms and estimates: [collect-wait note](../../../docs/notes/collect-wait-2026-12-19.md).

| Lever | Kind | Expected (estimate, measured layers only) | Identity |
|---|---|---|---|
| `WW_COLD_AFTER_X=1`: cold uploads wait for the x push to land (both GPUs) | runtime | −14 to −22 ms per 900 ms chunk (1.5–2.4 %) | exact: hash-gated |
| `WW_PROMPT_OWNER_SHARE=0.53` / `0.56` with `WW_BALANCE_PLAN=/plans/owner-share-1214.json` | boot-only | −11 to −20 ms per chunk (1.2–2.2 %) at the better share | not bit-identical: quality-gated |

- **Image:** `white-whale:60f07d5` (`sha256:439439d42eef`), built from `60f07d5` of this branch, `LATEST` not set. It bundles
  `plans/owner-share-1214.json` at `/plans`.
- **Base of every arm:** the round-2 candidate's four levers, `WW_PROMPT_SYNC_DIET=1 WW_PROMPT_FUSE_CHAIN=1
  WW_ROUTE_READ_SM=1 WW_HOT_BEFORE_COLD=1` (`BASE_LEVERS` in `session.sh`). `WW_COLD_AFTER_X` pays off only with
  `WW_HOT_BEFORE_COLD=1`. If the round-2 bracket rejects a lever, drop it from `BASE_LEVERS` (keep
  `WW_HOT_BEFORE_COLD` or the XD arm measures nothing).
- **Questions:** does starting the peer's experts at the push end shorten the layer (XD)? Does moving rows to the owner
  close the collect wait without changing quality (XS53, XS56)?

## 1. Arms

One cold boot per arm, empty private prefix tier, in this order (`session.sh` → `arm.sh`, one process per arm):

| Arm | Flags on top of production, the harness pins and the base | Untimed extras |
|---|---|---|
| C1 | none | — |
| XD | `WW_COLD_AFTER_X=1` | planning identity run |
| XS53 | `WW_PROMPT_OWNER_SHARE=0.53 WW_BALANCE_PLAN=/plans/owner-share-1214.json` | quality suite |
| XS56 | `WW_PROMPT_OWNER_SHARE=0.56 WW_BALANCE_PLAN=/plans/owner-share-1214.json` | quality suite |
| C2 | none | quality suite (the in-session reference) |

- Neighbouring controls: C1 and C2 for every X arm.
- Every arm: warm-up 5k (`5000,602047`), then the timed prompts of session cmp-1214 in `prompts.sh` item form
  (`<words>,<seed>`): ~60k `19000,602041` and `19000,5817`, ~196k `62000,602042` and `62000,5818`.
  `tools/cold_prefill.py --timing-only` inside `measure_begin` / `measure_end`. No 505k (one sample decides nothing).
- **Planning (XD only):** `app_build.py --tasks planning`, untimed, after the timed prompts: the identity check.
- **Quality (XS53, XS56, C2):** untimed, after the timed prompts, as session cmp-1214 ([BENCHMARKS.md,
  Quality](../../../BENCHMARKS.md#quality)): the vLLM serving repo's `bench/run_quality.sh` (GSM8K-200 and
  HumanEval-164, greedy, thinking off, sandboxed; `VR` = `~/src/deepseek-flash-v4.1-dual-rtx-6000`), then
  `tools/needles.py` at 100k (`--seed 3901 --words 32000`), 400k (`--seed 4102 --words 127000`) and 100k with
  `--max-tokens 2000`.
- `WW_WOB_SLICES`, `WW_COLLECT_SLICES` and `WW_ENGRAM_RETURN_SLICES` stay at production's 4 / 4 / 4 (`arm.sh`
  checks them; the note's §4.4 explains why no slice arm).
- Follow-ups, not in this session: `WW_COLD_AFTER_X=peer` (a runtime flip, if XD shows a GPU 0 cost); XD combined with
  the better share; a warm c1 decode guard with the replicas loaded (decode does not use them unless
  `WW_EXPERT_BALANCE=1`).

## 2. Gates

| Gate | Check | Where |
|---|---|---|
| Flags reached the boot | runtime levers (the base four and `WW_COLD_AFTER_X`) through `GET /admin/flags`; the boot-only pair through the boot lines `prompt owner share <s>:` and `balance plan: N hot experts replicated` (present exactly when the arm sets them). A mismatch ends the arm (exit 6) and the session | `arm.sh`, `<label>.meta` |
| Cold identity, exact arms (C1, XD, C2) | every content hash equals session cmp-1214's (`3fc17bbcefdd`, `c9381c90daa7`, `0875c8c13364`, `9cd7e4e2545f`); a difference stops the session | `table.py`, `session.sh` |
| Planning identity (XD) | greedy `61da3309f2d4` (`WW_PREFIX_TURN_STEPS=0`, pinned by the harness) | `table.py` |
| Owner-share arms | hashes recorded, not gated (`:differs(quality-gated)` in `session.log`) | `table.py` |
| Quality (XS53, XS56) | GSM8K and HumanEval per item equal to N2 (`session-cmp-1214-20261215/cmp/N2-quality-probe.jsonl`) and to C2, except GSM8K item 100 and HumanEval/32 (0-based probe order; the two items that flip between engines of equal quality); needles 400k 5 / 5, 100k 4 / 5 at both budgets (the known depth-0.05 miss) | `table.py` "Quality" |
| Lever took effect | XD: `cold_after_x_groups` > 0 and `cold_after_x_inert` = 0. XS: `owner_share_layers` > 0, `owner_share_moved_rows` > 0; the realised owner row share (parity → placed) is reported. Controls: none of these counters | `table.py` |
| VRAM floor | minimum free VRAM per GPU in the timed prompts (`<label>.vram`, 250 ms); XS arms carry ~1.2 GiB of replicas per GPU: no failed allocation, `errors.oom_retries` and scratch recoveries as the controls | `table.py`, server log |
| Xid, fatal lines | count before and after every boot; a new Xid or a `FATAL_RE` line stops the session | `arm.sh` (exit 5) |
| Host | `power1_cap` (expect 225000000) and GPU clocks per arm and at the session start | `<label>.meta`, `session.log` |

## 3. Verdict rule

A lever is **kept** when all of these hold:

- identity: XD's cold and planning hashes equal the references; XS's quality gate holds;
- it is faster than **both** C1 and C2 at 60k and at 196k, each by more than the ~1 % cold-prefill noise (the
  controls' spread; quote it);
- nothing else regresses: VRAM floor, OOM retries, scratch recoveries, failures.

A gain inside the noise is "not shown", not "kept". Do not re-run an arm to chase a number; a second sample is a new
plan entry.

## 4. Commands

From the worktree (`/home/theo/src/ww-collect`, branch `experiment/collect-wait`). The session script takes the
production checkout's env file (its `WW_ENV_FILE` line), stops production and restores it itself.

```bash
cd /home/theo/src/ww-collect
R=benchmarks/results/agents/collect-wait-20261219
WW_IMAGE=white-whale:60f07d5 nohup env -u SHELLOPTS bash $R/session.sh > $R/session.out 2>&1 &
```

- No arguments run section 1's order; single steps run as `session.sh C1 'XD:WW_COLD_AFTER_X=1,PLAN=1'`.
  `BASE_LEVERS=` (empty) runs on bare production settings.
- Exit 75: another job holds the GPU lock (`LOCK_WAIT=<s>` waits). Exit 3 from `stop_production`: the env file is
  missing or the sandbox flag leaked; nothing was stopped.
- Poll every ≤ 60 s with one check (`tail -3 $R/bracket/session.log`).
- Results: `$R/bracket/table.md` (at the end), `session.log`, per arm `<label>.meta`, `.jsonl`, `-plan.jsonl`,
  `-quality-probe.jsonl`, `-quality.txt`, `-qneedles-*.jsonl`, `metrics-*.json`, `.vram`, `.server.log`.
- **Restore:** `STOP_PRODUCTION=1` is set by the script; the restore trap brings production back once at the end. The
  last line of `session.out` is `production: up` or `production: DOWN`; check `tools/ww status` from the production
  checkout afterwards. Delete `bracket/prefix-scratch/` after the session.

## 5. Time budget

| Step | Estimate |
|---|---|
| Five cold arms (boot ~6–8 min, warm-up, ~1 min of prompts) | ~50 min |
| XD planning run | ~6 min |
| Three quality runs (probe ~4.5 min in cmp-1214, three needle runs) | ~45 min |
| Restore and checks | ~5 min |
| **Total** | **~1 h 50 min**; stop at 2 h 30 min |

## 6. Stop rules

- A new Xid, a fatal server-log line, a flag mismatch, or a hash mismatch on C1, XD or C2 stops the session
  (`session.sh` exits on the first failed arm; the restore trap runs).
- An XS arm whose quality gate fails is recorded and the session continues (the lever is rejected, not the session).
