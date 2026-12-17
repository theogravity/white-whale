# Plan: session prompt-mirror-h (2026-12-17)

Cold-prefill bracket of `WW_PROMPT_MIRROR_H=1` (design: [prompt-mirror-h note](../../../docs/notes/prompt-mirror-h-2026-12-17.md)):
does a replica of the residual streams on the peer for layers 0–19 lower cold single-prompt TTFT, with identical
output. Branch `experiment/prompt-mirror-h` (worktree `/home/theo/src/ww-mirror-h`). Driver:
`results/agents/prompt-mirror-h-20261217/session.sh` (sources `lib.sh`; one GPU job lock for the whole session).

## Stages

| Stage | What | Gate |
|---|---|---|
| Build (CPU, before production stops) | `$B cargo test --release --locked --features recipe-prefill,flashinfer-prefill`, the Python suite, the docs checks; image `white-whale:<sha>` (`$B deploy/build-image.sh host white-whale:<sha>`, no `LATEST`) | all pass |
| T | `tools/test_gpu.sh cuda_prompt_mirror_matches` with `benchmarks/harness/production.env` exported: one model, a 3 × 12,288 + 77-token prompt through arms control / mirror / mirror + verify / control; greedy tokens and the KV / DSpark snapshots at every checkpoint equal; `prompt_mirror_chunks` > 0 on the mirror arms, 0 on the controls; verify mismatches 0 | all equal |
| C1 | Boot, image `white-whale:<sha>`, production settings + harness pins (control: flag unset) | Xid unchanged |
| M1 | Same image, `WW_PROMPT_MIRROR_H=1` | Xid unchanged; `/metrics` `prompt_mirror_chunks` > 0, `prompt_mirror_aborts` = 0 |
| C2 | As C1 | Xid unchanged |
| V | Same image, `WW_PROMPT_MIRROR_H=1 WW_PROMPT_MIRROR_VERIFY=1 WW_PREFIX_TURN_STEPS=0`: one 60k cold prompt, then planning greedy (four tasks, `tools/app_build.py --tasks planning`) | planning digest `61da3309f2d4`; verify checks > 0 and mismatches 0 |

Each of C1, M1, C2 (`prompts.sh`'s client and order, run from the driver):

- warm-up 5k (untimed), then the timed list `19000,S1 62000,S1+1 19000,S2 62000,S2+1 160000,S3`
  (60k and 196k with two seeds each, 505k once), the same seeds in every arm;
- `S1 = 20261217`, `S2 = 20261317`, `S3 = 20261417`;
- `/metrics` after the prompts; `nvidia-smi` memory sampler (1 s, GPUs 1, 2) from boot to the end; server log grep for
  `recovery=retry`, `scratch recovery`, `out of memory`, `CUDA error`.

## Measurements and gates

| Item | Source |
|---|---|
| TTFT and prefill tok/s per size and seed | `cold_prefill.py` rows (`ttft_s`, `prompt_tokens`) |
| Identity | `content_sha256` and `reasoning_sha256` per seed equal across C1, M1, C2; planning digest `61da3309f2d4` on V; verify mismatches 0 on V and in T |
| Path taken | M1 / V `/metrics` `prompt_mirror_*` |
| VRAM floor | min `memory.free` per GPU per arm (sampler) |
| Allocator recoveries | server log counts per arm |
| Xid | `journalctl -k \| grep -c Xid` before / after every boot; a change stops the session |

- **Win:** M1 TTFT ≥ 8 % lower than both controls at 60k and at 196k (mean of the two seeds), with identity.
- **Reject:** identity fails, or the gain is under 8 %; report the measured deltas with the ±8 % noise band and the
  C1 / C2 spread either way.
- Expected (note §3): −2 to −5 %, so a reject is the likely outcome.

## Rules and budget

- The driver takes the GPU job lock once (fd 9); exit 75 (another job holds it) → wait and retry every few minutes.
- `STOP_PRODUCTION=1`; production restored by the harness restore trap at the end; checked with `tools/ww status`
  and one chat request.
- CPU cap recorded (`/sys/class/hwmon/hwmon5/power1_cap`, expected 225000000) and `nvidia-smi` clocks, at the start.
- GPUs 1, 2 only; scratch prefix tiers deleted after each boot; every timed client inside `measure_begin` /
  `measure_end`.
- Time: build ~15 min (CPU), T ~15 min, C1 / M1 / C2 ~10 min each, V ~20 min: **~65 min of GPU time**.
