# Plan: owner-chain-fusion (2026-12-17)

Experiment `WW_PROMPT_FUSE_CHAIN` (design: [owner chain fusion note](../../../docs/notes/owner-chain-fusion-2026-12-17.md)):
fewer passes over memory on the owner GPU's prompt-path chain, same arithmetic. Branch `experiment/owner-chain-fusion`.
Written before GPU time.

## Image and settings

| Item | Value |
|---|---|
| Image | `white-whale:<sha>` built from the branch commit with `deploy/build-image.sh host` (`LATEST` not set); every arm, controls included |
| Settings | `production.env` + harness pins (`WW_PREFIX_TURN_STEPS=0`, `WW_THINK_STYLE=none`) + the arm's value of `WW_PROMPT_FUSE_CHAIN` |
| Control arms | pass `WW_PROMPT_FUSE_CHAIN=0` explicitly; `arm.sh` unsets the name before `server_up`, so no arm inherits another's value (the mirror-h session's C2 did) |
| Boots | one cold boot per arm, fresh prefix tier (the cold prompts must be cold, and a held engine would need new seeds per arm) |
| Host | record `/sys/class/hwmon/hwmon5/power1_cap` (expect 225000000) and `nvidia-smi` clocks per arm; Xid count before and after every boot |

## Order

One session script (`session.sh` in the results directory) holds the GPU job lock (exit 75 = another agent holds it:
retry every few minutes) and runs, with `STOP_PRODUCTION=1`:

| # | Label | Settings | Measures |
|---|---|---|---|
| 0 | G | `tools/test_gpu.sh cuda_prompt_fuse_chain_matches` (production.env exported, the cold-prefetch session's 336-expert subset plan, no hot pin: the production plan exceeds the wrapper's 32 GiB test cap) | h / x digests at every boundary, tokens, KV + DSpark snapshots: off / on / off identical; counters |
| 1 | C1 | `WW_PROMPT_FUSE_CHAIN=0` | TTFT |
| 2 | X1 | `WW_PROMPT_FUSE_CHAIN=1`, `PLAN=1`, `BIG=1` | TTFT, 505k, planning greedy, `/metrics` `prompt_fuse_chain` |
| 3 | C2 | `WW_PROMPT_FUSE_CHAIN=0`, `BIG=1` | TTFT, 505k control |
| 4 | N1 | `WW_PROMPT_FUSE_CHAIN=1` under `nsys launch` (light): one cold 196k (`62000,700001`), 8 s capture from +5 s | kernels per chunk on GPU 0, owner-only / tail windows (`layer_table.py`, `nsys_prefill.py`); control = the production capture P1 of the cold-prefetch session |

Per timed arm (`arm.sh`, after the cold-prefetch session's driver):

- 5k warm-up `5000,602047`, then the timed window (`measure_begin` / `measure_end`): cold `19000,602041` (~60k),
  `62000,602042` (~196k), `19000,5817`, `62000,5818` (session cmp-1214's seeds: two seeds per size);
  `BIG=1`: `160000,602043` (~505k);
- `/metrics` before and after; free VRAM every 250 ms (`nvidia-smi -lms 250`) from boot to teardown;
- `PLAN=1`: planning greedy (`app_build.py --tasks planning`) after the timed window.

## Gates

| Gate | Rule |
|---|---|
| Identity | X1's cold content and reasoning hashes equal C1's and session cmp-1214's (60k `3fc17bbcefdd` / `c9381c90daa7`, 196k `0875c8c13364` / `9cd7e4e2545f`); planning `61da3309f2d4`; G passes |
| Win | ≥ 4 % lower TTFT at 60k and at 196k than the mean of C1 and C2 (mean of the two seeds each) |
| Faults | Xid count unchanged after every boot; a new Xid stops the session |
| Decode | the flag acts only on prompt chunks with BF16 streams; no decode arm unless the gate passes |

## Budget

~10 min G (model load + four arms), ~2.5 min per timed control, ~10 min X1 (505k + planning), ~4 min N1: ~35 min
with one boot per arm. Production is restored by the restore trap at the end; then `tools/ww status` and one chat
request. Every foreground command under 10 minutes; the session runs in the background with polls.

## Addendum (2026-12-17 19:45, after run 3)

Run 3 (C3 / X2 / C4, flag reaching the engine) put X2's one 505k prompt at 40.80 s against C4's 38.85 s (+5.0 %),
outside the flag-off 505k range of the day (38.70–39.16 s here). The allowed second sample:

| # | Label | Settings | Measures |
|---|---|---|---|
| 5 | X3 | `WW_PROMPT_FUSE_CHAIN=1`, `BIG=1`, `ONLY505=1` (the 505k prompt alone after the 5k warm-up) | 505k TTFT, hash |
| 6 | C5 | `WW_PROMPT_FUSE_CHAIN=0`, `BIG=1`, `ONLY505=1` | 505k TTFT, hash |

Same image `white-whale:b3cad39`, one cold boot each, ~3 min per arm.
