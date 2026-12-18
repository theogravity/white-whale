# Owner window: route read-back, hot-before-cold, slice counts (plan, 2026-12-17)

For the levers of the [owner-window note](../../../docs/notes/owner-window-critical-path-2026-12-17.md) on branch
`experiment/owner-window-critical-path`, image `white-whale:88a04fd` (`LATEST` not set). Written before GPU time.

- **Levers (runtime, default off):** `WW_ROUTE_READ_SM=1|verify`, `WW_HOT_BEFORE_COLD=1`; the slice counts
  `WW_WOB_SLICES`, `WW_COLLECT_SLICES`, `WW_ENGRAM_RETURN_SLICES` (production 4 / 4 / 4) are now runtime too.
- **Win gate:** ≥ 4 % lower TTFT at 60k and at 196k (cold single prompts) against the neighbouring controls, with
  identity. Corrected by the coordinator during the session (2026-12-17 ~20:08, the user's standing rule): 4 % is a
  target; a lever is **kept** when it is bit-identical and faster than both neighbouring controls at every size
  measured with no clear regression elsewhere, **rejected** on a clear regression or a gain inside the noise
  (~1 % run-to-run). Each lever gets its own verdict.
- **Identity gate:** every cold prompt's content and reasoning hashes equal the controls' (and session cmp-1214's);
  planning `plan1` greedy `61da3309f2d4` with `WW_PREFIX_TURN_STEPS=0` (the harness pins it) on the candidate arm, run
  with `WW_ROUTE_READ_SM=verify`: `route_read_sm_mismatches` 0.
- **Host:** record `power1_cap` (expect 225000000) and the GPU clocks per arm; Xid count before / after every boot, a
  new Xid stops the session.

## 1. Run 1: held-engine sweep (one boot, ~15 min)

`session.sh 'H=H1:C1;WOB1:WW_WOB_SLICES=1;...'`: one boot with production settings, a 5k warm-up, then per arm a
flag reset, the arm's flags, two cold ~60k prompts with fresh seeds (711001 upward; `measure_begin` around them).

| Arms (in order) | Purpose |
|---|---|
| C1, WOB1, WOB2, WOB8, C2 | `wo_b` / attention-output halves slices (production 4) |
| COL1, COL2, COL8, C3 | peer collect slices (production 4) |
| ENG1, ENG8 | Engram return slices (production 4; layers 1 and 14 only) |
| A, B, AB, C4, AB2 | `WW_ROUTE_READ_SM=1`, `WW_HOT_BEFORE_COLD=1`, both; repeated |
| AV | both with `verify`: counters only, timing not used |

- Two prompts per arm with different seeds; the C arms bracket each block (A/B/A). A held engine's expert cache is
  warm, so the held numbers rank arms; they are not comparable with cold boots.
- Pick for run 2: the levers that beat the bracketing controls by more than the control spread; a slice count only if
  it beats production by ≥ 1.5 % in both of its prompts.

## 2. Run 2: cold bracket C / X / C (~35 min)

`session.sh C1:t X:t:<flags>,BIG=1,PLAN=1,VERIFY=1 C2:t` with `arm.sh` (from session cold-prefetch-copy-hide):
fresh boot and empty prefix tier per arm, warm-up 5k (`5000,602047`), then cmp-1214's prompts:

| Prompt | Seeds | Note |
|---|---|---|
| ~60k (`19000`) | 602041, 5817 | timed |
| ~196k (`62000`) | 602042, 5818 | timed |
| ~505k (`160000`) | 602043 | X only (`BIG=1`), if run 1 passes |
| planning greedy | `app_build.py --tasks planning` | X only, after `WW_ROUTE_READ_SM=verify` through `/admin/flags` |

- Each arm is its own process (`session.sh` → `arm.sh`), so no arm's flags reach the next boot (the mirror-h
  "exported flags" trap); the C arms pass no candidate flag.
- Optional (time left, or to explain a result): one nsys capture of X (`N:n:<flags>`, 8 s at +5 s into a cold 196k
  prompt, `nsys-light.yml`, captures in `/tmp/ww-ow/nsys`, never committed), analysed with `nsys_owner_window.py`
  against P1.

## 3. Commands

```bash
cd /home/theo/src/ww-owner-window
R=benchmarks/results/agents/owner-window-critical-path-20261217
export WW_IMAGE=white-whale:88a04fd WW_ENV_FILE=<production deploy/.env's WW_ENV_FILE> WW_PROD_REPO=/home/theo/llm/white-whale
WW_BENCH_OUT=$R/run1 nohup env -u SHELLOPTS bash $R/session.sh 'H=H1:C1;WOB1:WW_WOB_SLICES=1;...' &
WW_BENCH_OUT=$R/run2 nohup env -u SHELLOPTS bash $R/session.sh C1:t X:t:<flags>,BIG=1,PLAN=1,VERIFY=1 C2:t &
```

- Poll every ≤ 60 s with one check; exit 75 = another agent holds the GPU lock (retry every few minutes).
- The restore trap brings production back at the end of each run; check `tools/ww status` afterwards.

## 4. Budget and stop rules

- Run 1 ~15 min, run 2 ~35 min (+ 505k and planning ~10 min), optional capture ~8 min.
- Stop on: a new Xid, a fatal server-log line, a hash mismatch, `route_read_sm_mismatches` > 0.

## 5. Changes during the session

- Run 2's cold boots did not get the candidate flags: `benchmarks/harness/override.yml` passes only listed names, and
  the two new ones were missing. Its X arm ran as a control (plus `WW_ROUTE_READ_SM=verify` through `/admin/flags`
  for planning). Fixed in `gen_override.py` / `override.yml`; run 3 repeats the bracket.
- Run 3 (per-lever verdicts): `NAB2:n:<A+B>`, `C3:t`, `XA:t:WW_ROUTE_READ_SM=1`, `C4:t`, `XB:t:WW_HOT_BEFORE_COLD=1`,
  `C5:t`, `XAB:t:<A+B>,BIG=1,PLAN=1,VERIFY=1`, `C6:t:BIG=1`.
