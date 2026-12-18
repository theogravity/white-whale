# Plan: session prompt-lanes-threaded (2026-12-17)

Does a second prompt lane issued from its own host thread, and pairing two consecutive chunks of one session, cut
cold single-prompt TTFT without changing outputs? Design: [prompt lanes stage 2 note](../../../docs/notes/prompt-lanes-threaded-2026-12-17.md).
Branch `experiment/prompt-lanes-threaded`, image `white-whale:<sha>` of the branch (never `LATEST=1`).

## Flags under test

| Flag | Values | Kind |
|---|---|---|
| `WW_PROMPT_LANES` | `2` | boot (lane B streams and objects) |
| `WW_PROMPT_LANES_SAME_SESSION` | `0` / `1` | runtime (`/admin/flags`), needs lanes 2 at boot |
| `WW_PROMPT_LANES_THREADED` | `0` / `1` | runtime, needs lanes 2 at boot |
| `WW_PREFILL_TIMING` | `1` on the held boots | boot (per-step host split; pair lines) |

## Steps, arms and gates

Every step runs under one session driver that holds the GPU job lock (fd 9), `STOP_PRODUCTION=1`, GPUs 1 and 2.
Before the first boot: `/sys/class/hwmon/hwmon5/power1_cap` (expect 225000000), `nvidia-smi -q -d CLOCK` for both
cards, `journalctl -k | grep -c Xid`. Xid count again after every boot; a new Xid stops the session.

### Step 1: divergence and identity (GPU tests, ~30 min)

Production env exported (`set -a; . benchmarks/harness/production.env; set +a; unset WW_PREFIX_DIR WW_SWAP_DIR`,
`WW_COLD_PLAN=$PWD/plans/cold-planning-1214.json`, `WW_PREFIX_TURN_STEPS=0`), through `tools/test_gpu.sh`:

| Test | Extra env | Gate |
|---|---|---|
| `cuda_pipeline_prefill_selection` | — | shared picks: outputs differ from serial; per-lane picks: KV snapshots and first token identical |
| same test with `WW_ACT_TRACE=1` (stderr kept) | — | first differing trace label with shared picks is `A attention layer 3`; none with per-lane picks |
| `cuda_same_session_lanes_matches_serial` | `WW_PROMPT_LANES=2` | serial / same-session / same-session threaded / serial: KV snapshots at every checkpoint and first token identical; pairs counted; lane-tag violations 0 |
| `cuda_prompt_lanes_matches_serial` (stage 1) | `WW_PROMPT_LANES=2`, `WW_PROMPT_LANES_THREADED=1` | cross-session threaded pairs identical to serial |

A failing identity gate stops the GPU work on that path (fallback: report the located facts).

### Step 2: pair / serial on one held boot (~30 min)

`warm_bracket.sh HOLD=1 PRIME=none`, `BOOT_ENV="WW_PROMPT_LANES=2 WW_PREFILL_TIMING=1"`. Runtime arms flipped with
`warm_bracket.py flip`; each arm sends `cold_prefill.py --timing-only` 19000 and 62000 words (~60k, ~196k tokens) with a
seed set of its own (cold), after a 5k warm-up on the first arm only.

| Arm | Flags | Order |
|---|---|---|
| S | reset (same-session 0, threaded 0) | 1, 4 |
| P | `WW_PROMPT_LANES_SAME_SESSION=1` | 2 |
| T | `WW_PROMPT_LANES_SAME_SESSION=1,WW_PROMPT_LANES_THREADED=1` | 3, 5 |

- Gate: pair step ≤ 0.85 × the two single chunks at the same positions (S's `prefill-timing` lines, same boot), for
  T; P is the unthreaded reference.
- Also read: `/metrics prompt_lanes` (pairs, admission refusals, baton waits / holds, lane B bytes), VRAM floor.
- If admission refuses most pairs: repeat with `WW_MOE_CACHE_GIB=76` at boot and record the decode cost of that cache
  size (warm bracket `C` with `PHASES=c1`, cold prime) before step 3.
- Fallback measurement (cross-session, the six-client prime path), if same-session fails identity: two concurrent
  cold 196k prompts, arms `S2` (lanes, unthreaded) and `T2` (`WW_PROMPT_LANES_THREADED=1`) on the same boot.

### Step 3: cold single prompts, control / candidate / control (~25 min)

`prompts.sh`, fresh boot per arm (empty prefix tier), fixed seeds so every arm computes the same prompts:
`SEED=20261217`, `PROMPTS="19000,20261217 62000,20261218 19000,20261219 62000,20261220"` (two seed sets per size =
the two samples), plus `160000,20261221` (~505k) in X and C2 if time allows.

| Arm | Image | Settings |
|---|---|---|
| C1 | `white-whale:latest` (production, `c39f589`) | production + harness pins |
| X | branch image | + `WW_PROMPT_LANES=2 WW_PROMPT_LANES_SAME_SESSION=1 WW_PROMPT_LANES_THREADED=1` |
| C2 | branch image | flags unset (proves the off path) |

- Gates: X's output hashes (`cold_prefill.py` reasoning / answer) identical to C1 and C2 for every prompt; X TTFT at
  196k ≥ 10 % below both controls (win); 60k reported (the design expects −5 to −8 %, below the bar).
- Identity on the planning fixture on the X boot (`KEEP=1`, then `plan1`: one planning task, greedy, C1):
  digest `61da3309f2d4` with `WW_PREFIX_TURN_STEPS=0`.
- Every timed client run inside a `measure_begin` / `ww_measure.py run` window.

## Rules and budget

- Image built before production stops; no build inside a timed window.
- Every command under 10 min; long steps run under `nohup` with ≤ 60 s polls; no `pkill -f`; never kill the engine
  mid-batch.
- Raw data: `benchmarks/results/agents/prompt-lanes-threaded-20261217/` (no keys: `scrub_key`).
- Production restored by the drivers' exit trap at the end of every run; checked with `tools/ww status` and one chat
  request at the end.
- Budget: GPU ~1.5 h (step 1 30 min, step 2 30 min, step 3 25 min), plus waiting for the GPU lock (two other agents).

## Outcome (2026-12-17)

Ran as planned plus three extra boots (Q8, Q72, a second capture); verdict rejected. Numbers:
[report](../../reports/prompt-lanes-threaded-20261217.md).
