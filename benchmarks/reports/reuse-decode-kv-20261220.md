# Session reuse-decode-kv: reusing the KV decode wrote for the engine's previous answer (2026-12-20 22:27 – 2026-12-21 01:19 PST host clock)

GPU record of the [reuse-decode-kv note](../../docs/notes/reuse-decode-kv-2026-12-20.md). For whoever decides the
promotion. Plan: [reuse-decode-kv](../harness/plans/reuse-decode-kv.md); raw data:
[results/agents/reuse-decode-kv-20261220/](../results/agents/reuse-decode-kv-20261220/) (`run/` speed bracket and
quality part 1, `run2/` quality part 2 and the GPU test, `run3/` the second chained-GSM8K sample).

**Verdict: promotion candidate, not merged, not rolled.** `WW_PREFIX_OWN_OUTPUT_KV=1` (with this branch's review-H1
fix) on top of production's schedule raised the planning C3 T = 1 aggregate +15.8 % / +10.3 % over the mean of two
controls, above both controls at both seeds and above every control of session turn-rows. Later requests computed 211
/ 217 rows instead of 1,665–2,902, and others prefilling fell from 4.8–5.7 % to 1.9–2.1 %. Quality equal within the item
spread; every non-extending check bit-identical. It is a new output class (decode-written KV), so the user decides.

## Setup

| Item | Value |
|---|---|
| Image | `white-whale:c346924` (branch `experiment/reuse-decode-kv` at `c346924d`; later commits touch the driver and records only) |
| Host | CPU cap 225 W, stock GPU clocks; Xid 0 → 0 in all three runs |
| Boots | One held cold boot per arm, fresh private tier, harness pins at boot (`WW_PREFIX_OWN_OUTPUT_KV=0` among them) |
| C (C1, C2) | Runtime flip `WW_PREFIX_TURN_STEPS=1 WW_IDLE_OWN_OUTPUT=1` (production's schedule) |
| X | C + `WW_PREFIX_OWN_OUTPUT_KV=1` |
| Quality boots | Q, Q2, Q3: harness pins (turn steps and idle replay off), the flag flipped 1, then 0 |

Changes to the plan:

- The GPU test ran last, not first: its first two attempts stalled in `Model::open` for 20 min. The production cold plan
  pins ~61 GiB, over the build wrapper's 32 GiB test cap. The third attempt used session router-early-fp8-push's
  336-expert test plan and passed (`run2/T.log`).
- Run 1 lost the needles (`needles.py` under `python3 -I` cannot import `six_streams`) and the GSM8K / HumanEval probe
  (no `EVALDATA`); Q2 re-ran them.
- Q3 added a second chained-GSM8K sample (exemplars from item 1,200) after run 1's flips came out 3:1 against ON.

## Planning C3, T = 1

| Arm | Seed base | Aggregate tok/s | Per-client tok/s | Others prefilling % | Rows / later request (mean, p50) | TTFT later mean s | TTFT tool / user p50 s | Decode-KV restores | Output tokens |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|
| C1 | 1000 | 251.0 | 110.0 | 5.7 | 1,665, 685 | 0.39 | 0.28 / 0.31 | 0 | 143,498 |
| X | 1000 | **283.6** | 108.6 | 2.1 | 211, 29 | 0.17 | 0.12 / 0.23 | 94 | 185,228 |
| C2 | 1000 | 239.0 | 114.8 | 5.7 | 1,804, 690 | 0.39 | 0.26 / 0.30 | 0 | 144,034 |
| C1 | 20261210 | 263.0 | 99.0 | 4.8 | 2,872, 697 | 0.50 | 0.28 / 1.00 | 0 | 164,704 |
| X | 20261210 | **298.4** | 115.2 | 1.9 | 217, 18 | 0.18 | 0.12 / 0.22 | 87 (+1 derived) | 171,898 |
| C2 | 20261210 | 278.0 | 110.7 | 4.8 | 2,902, 693 | 0.50 | 0.29 / 0.97 | 0 | 165,385 |

X against the mean of C1 and C2:

| Metric | Seed 1000 | Seed 20261210 | Note |
|---|---:|---:|---|
| Aggregate tok/s | +15.8 % | +10.3 % | Controls 5.0 % / 5.7 % apart; X above the higher control by 13.0 % / 7.3 % |
| Per-client tok/s | −3.4 % | +9.9 % | Inside the control spread (4.4 % / 11.2 %) |
| Others prefilling | −63 % | −60 % | |
| Rows / later request, p50 | −96 % | −97 % | |
| TTFT of later requests (mean) | −56 % | −64 % | |

- Against session turn-rows' controls on the same fixture (seed 1000: 237.7–239.3, seed 20261210: 265.2–285.8; seed
  1000 alone 239.8–263.4 across boots in session mixed-step), X is above every control at both seeds.
- Seed 1000's X text was 29 % longer (185k against 144k tokens); more decode per prompt flatters an aggregate. Seed
  20261210 differs by 4 % in tokens and still gains 10.3 %, with the lowest wall of the three (576 s against 595 / 626).
- Hit rate: 94 / 87 decode-KV restores per run; `kv_parent_missing` 0; one derived restore (the H1 path) in run b.

## Guards

| Guard | C1 | X | C2 | Note |
|---|---|---|---|---|
| `ud1` closed loop: wall s (sum of tasks) | 212.6 | 208.6 | 207.1 | Flat |
| `ud1` TTFT later mean / tool / user p50 s | 0.20 / 0.09 / 0.19 | 0.16 / 0.08 / 0.19 | 0.20 / 0.08 / 0.19 | Idle replays already cover these turns with a 2 s user delay |
| `ud1` decode tok/s | 192.8 | 194.8 | 198.3 | |
| Planning C1 T = 1, seed 777: decode tok/s | 181.3 | 180.8 | 185.4 | Flat |
| Planning C1: TTFT later mean / user p50 s | 0.29 / 0.93 | 0.17 / 0.15 | 0.28 / 0.93 | |
| 25.6k edits C6, one measured wave: whole-wave tok/s | 812.8 | 798.5 | 829.9 | X 1.8 % below the lower control, controls 2.1 % apart; one wave each; hashes X = C1 = C2 |
| VRAM, least free on GPU 1 / 2 (MiB) | 575 / 609 | 723 / 665 | 675 / 779 | |
| Private tier after the arm | 25.9 GB | 14.0 GB | 25.9 GB | Derived sessions store only their last block |
| Decode-KV store at a finish | – | 3.9 ms, 9.6 MB mean (261 stores) | – | Synchronous, on the scheduler thread |

## Identity

| Check | Result |
|---|---|
| plan1 (pins, flag off) | `621a01bf3ed2` on the C1, X and C2 boots |
| GPU test `cuda_e2e_reuse_decode_kv` | Pass: a non-extending request off / on / off gives the same tokens and attention snapshot; the restored state at N equals the finished session's decode-written state byte for byte (attention, DSpark window); a fork of the derived conversation restores the derived point (`own-output-derived` at 3,392) |
| GSM8K-200 + HumanEval-164, ON against OFF | 364 / 364 items equal (ok, answer, output tokens) |
| 25.6k edits (single-turn, C6) | Hashes X = C1 = C2 |
| Harness needles 400k, ON | 5 / 5, every answer equal to session cmp-20261220 N2 |

## Quality (new output class)

| Probe | OFF | ON | Note |
|---|---|---|---|
| GSM8K-200 / HumanEval-164 (single-turn) | 198 / 161 | 198 / 161 | Item for item equal |
| Chained GSM8K, sample 1 (exemplars from 1,000) | 196 / 200 | 194 / 200 | Flips 3 OFF-only, 1 ON-only; restored share of later prompts 0.033 → 0.935 |
| Chained GSM8K, sample 2 (exemplars from 1,200) | 198 / 200 | 198 / 200 | No flips; 148 of 150 chained steps restored decode KV |
| Chained GSM8K, both samples | 394 / 400 | 392 / 400 | −0.5 points; flips 3:1 on 4 flips |
| own_recall: 8 conversations × 20 turns, recall of codes the model invented 10 turns earlier | 80 / 80 | 80 / 80 | Texts equal on 34 of 160 turns (first difference at turn 1–4) |
| Needles `--own-turn` (~100k; needle and a fact of the model's own answer) | 3 / 5 (needle 5, own fact 3) | 3 / 5 (needle 5, own fact 3) | |
| Harness needles 100k (seed 4102), ON | – | 5 / 5 | Another seed than the cmp reference: not compared |
| App default set, greedy C1: tool calls, bad arguments, `.py` files that parse, length stops | 311, 0, 15 / 20, 8 / 43 | 306, 0, 15 / 20, 9 / 42 | Wall 230 → 217 s for 80.5k → 81.3k tokens |

- Gate: chained accuracy within ±2 points (−0.5) passes; the one-sided flip rule (≤ 2:1) is 3:1 on four flips
  across two samples, inside what four flips can show. Every other probe is equal.
- The app set's reported decode rate fell 502 → 438 tok/s with a different text (output lookup depends on the text),
  while its wall fell 5.7 %: one sample, not a speed measurement.

## Records and follow-ups

- Own-output versus derived point in the same 64-token block: the derived point wins (`kv_prefer_exact` 115 on the Q
  boot's short answers), losing up to 63 reusable rows. Small; a fix compares positions instead of blocks.
- Review M5 (own images in the shared RAM LRU) did not show: `kv_parent_missing` 0, and decode-KV restores on 94 / 87
  of the C3 runs' later requests.
- Not run: real clients (Claude Code, omp through LiteLLM; review G-b1), six-client 400k cold prime, 400k multi-turn
  sessions. The prime and the edits are single-turn (no reuse possible); the store cost per finish is 3.9 ms.

Production restored and healthy after each run (`production: up`; Xid 0); scratch tiers deleted.

## Addendum 2026-12-21 01:29 – 01:46 PST: real clients and two more chained-GSM8K pairs

The user approved a promotion if two checks held (raw data: `run4/`, `run5/`; driver steps `R`, `Q4`, `clients.sh`).
Same image `white-whale:c346924`, Xid 0 → 0, production restored after each run.

### Real clients through LiteLLM

One held boot on the production port with production's settings and the flag on (`run5`). Each client ran one
multi-turn tool task in a scratch copy of a small Python repo (list, read three files, edit two, compile): Claude Code
`claude -p` (12 turns) and omp `-p`, both on LiteLLM's anthropic route.

| Client | Later requests | Decode-KV restores | Derived restores | Decode rows reused (total, per later request) | Rows saved beyond the exact restore |
|---|---:|---:|---:|---|---:|
| Claude Code | 3 | 1 | 2 | 300, 100 | 23,992 |
| omp | 4 | 4 | 0 | 1,891, 473 | 14,197 |

- omp re-sends its turns exactly: every later request restored the previous request's decode-written state.
- Claude Code matched the decode snapshot once; the other two later requests diverged from the generated tokens after
  the previous prompt (its re-rendered assistant turn), and the derived fallback (this branch's H1 fix) restored the
  previous request's whole prompt instead.
- The first attempt (`run4`) did not reach the engine: the child `claude` inherited the calling Claude Code session's
  variables and ran on that session's model, and omp could not load its provider because the rotation tool printed no
  launch environment while production was stopped. `clients.sh` now scrubs `CLAUDE*` / `ANTHROPIC*` variables and names
  the rotation entry explicitly.

### Chained GSM8K, all pairs

| Exemplars from item | OFF | ON | Flips OFF-only / ON-only | Run |
|---|---:|---:|---|---|
| 1,000 | 196 | 194 | 3 / 1 | run |
| 1,200 | 198 | 198 | 0 / 0 | run3 |
| 1,400 (no exemplars: GSM8K has 1,319 items) | 196 | 196 | 0 / 0 | run4 |
| 1,100 | 198 | 198 | 0 / 0 | run5 |
| All | 788 / 800 | 786 / 800 | 3 / 1 | |

- Keep rule held: net flips against ON (2) inside the OFF samples' spread (196–198).
- run4's second window (1,600) also had no exemplars, repeated 1,400's prompts and restored its exact snapshots: not
  counted.

Both checks held: promoted (section below).

## Promotion (2026-12-21 01:55 – 02:05 PST)

- Merged `experiment/reuse-decode-kv` to `main` (`6745b4f3`; engine code identical to the measured image `c346924`:
  no difference under `src/`, `native/`, the build files and `ww-top/`). Full suites passed (`tools/test_all.sh`:
  Python 605, cargo 1,049 + 29 with the features, debug and release); CI green.
- Default on in the profile, the published compose, the README block, `production.env` / `override.yml` (the harness
  identity pins keep it 0) and the rotation template (synced).
- `LATEST=1 deploy/build-image.sh promote white-whale:c346924` (`white-whale:previous` = `522d84e`), then the rotation
  tool's stop and switch.
- Roll checks: container `white-whale` on `c346924`, healthy; `WW_PREFIX_OWN_OUTPUT_KV=1` in its environment and listed
  by `/admin/flags`; `/metrics` `own_output.kv` true; a two-turn chat through LiteLLM answered correctly; Xid 0.
- Rollback: `WW_PREFIX_OWN_OUTPUT_KV=0` (runtime, `/admin/flags`, or `models/.env`), or `white-whale:522d84e`.
