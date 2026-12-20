# Session request-fixed-cost: the fixed per-request cost of cold prompts (2026-12-20)

GPU session for the experiment "cut the fixed per-request cost of cold prompts (the 60k gap)", for whoever works on
cold-prompt TTFT against vLLM.

- Design, the per-request breakdown and the identity argument: [request-fixed-cost note](../../docs/notes/request-fixed-cost-2026-12-20.md).
- Plan: [request-fixed-cost](../harness/plans/request-fixed-cost.md).
- Raw data: [results/agents/request-fixed-cost-20261220/](../results/agents/request-fixed-cost-20261220/) (`bracket/`
  steps M, G, C1 / X / C2, PV, PC, MX, W; `bracket-g2/` the G re-run; `analysis/`).

> **Promoted (2026-12-20, [§9](#9-promotion-2026-12-20-1238--1310-pst)):** after the whole-request, agent-turn and
> concurrency checks of [§8](#8-addendum-2026-12-20-1155--1235-pst-is-it-only-moving-work-past-the-first-token),
> `white-whale:5f06f3b` with `WW_DEFER_CHECKPOINT_DECODER=1` is production. The verdict below is the original one.

**Verdict: `WW_DEFER_CHECKPOINT_DECODER=1` shown and kept as a candidate; not merged, production unchanged.**

- Cold TTFT against both neighbouring controls: 60k −4.5 / −4.5 %, 196k −2.2 / −2.0 % (control spread 0.05 / 0.29 %);
  505k −0.4 % (one sample, flat).
- 60k now runs at 15,645 tok/s against vLLM V1's 15,446 in session cmp-20261220 (+1.3 %; vLLM not re-run).
- Identity holds: the GPU test (four arms incl. a forced inline completion), every cold hash, the warm re-sends,
  planning `61da3309f2d4`.
- No regression: warm C1 decode flat, warm re-sends within 3 ms, VRAM floor and scratch recoveries comparable, Xid
  0 → 0.

## 1. Setup

| Item | Value |
|---|---|
| Branch | `experiment/request-fixed-cost` from `main` `45d97d28` (worktree `/home/theo/src/ww-fixed`) |
| Images | step M: production `white-whale:2b0892a`; bracket: `white-whale:9cf33cb` (branch commit `9cf33cbc`, `LATEST` not set) |
| Branch head vs the image | later commits change only test code (the GPU test's inline arm), drop an always-zero `/metrics` field and add records |
| Settings | production settings + the harness pins + the five prompt-path flags (`ALL5`), checked through `/admin/flags` per arm; X adds `WW_DEFER_CHECKPOINT_DECODER=1` |
| Host | `power1_cap` 225000000; GPUs at stock clocks (`*.meta`) |
| Xid | 0 at the start, after every boot and at the end |
| GPU lock, production | taken five times without refusal (10:29, 10:53, 11:08, 11:35, 11:39 PST); production down 10:29–10:32, 10:53–10:55, 11:08–11:34, 11:35–11:38 and for the planning control; each run restored it (`production: up`) |
| Suites before the image | `tools/test_all.sh`: every cargo step passed (production features 1,045 passed); the Python suite's one failure was a link to the note before it existed, then the docs tests OK |

## 2. Step M: where a cold request's time goes (production image)

One boot with `WW_PREFILL_TIMING=1 WW_STEP_TIMING=1` (10:29–10:31). Full table and method:
[note §1](../../docs/notes/request-fixed-cost-2026-12-20.md#1-measurement-step-m).

| Prompt | TTFT ms | Fixed part ms (%) | Of it: full-chunk store-point decoder passes | Last-step decoder + tail | Store gaps | Slope ms per 1k |
|---|---:|---:|---:|---:|---:|---:|
| 60k, 602041 | 4,054 | 440 (10.8) | ~200 (first step's + 2 × 66) | 77 + 63 | 50 | 60.2 |
| 60k, 5817 | 4,011 | 355 (8.9) | ~215 | 71 + 36 | 4 | 60.8 |
| 196k, 602042 | 12,788 | 694 (5.4) | ~315 (first + 4) | 111 + 76 | 155 | 61.8 |
| 196k, 5818 | 12,694 | 523 (4.1) | ~315 | 94 + 72 | 7 | 62.2 |

- The store-point decoder passes that only the stored snapshot reads are the largest fixed part; they are what the
  lever moves.
- The large store gaps occur only on the first prompt of a size after a boot (the pinned store slot grows).
- The engine reaches the first chunk ~1 ms after the session starts. 5–15 ms are spent outside the engine.

## 3. Identity (step G)

`cuda_defer_checkpoint_decoder_matches` (`tools/test_gpu.sh`, production settings, the subset cold plan, no hot pin).
A 3 × 12,288 + 5,000-token prompt has the 60k step structure. Arms: off, on, off, then on with every store point
completed inline (the fallback); 16 greedy tokens each, a fresh RAM prefix tier each.

| Run | Result |
|---|---|
| G (10:53, image code at `9cf33cbc`, three arms) | passed: tokens and all 8 tier entries (4 targets, 4 DSpark sidecars) byte-identical; on arm 3 steps deferred, 3 held, 3 passes, 3 published, 0 inline, 0 dropped; passes 123 ms in total |
| G2 (11:35, with the inline arm) | passed: as G, and the inline arm 3 steps deferred, 3 inline, 0 held, same tokens and entries |

## 4. Cold bracket (C1 / X / C2, 11:08–11:16)

One cold boot per arm, empty private tier; `tools/cold_prefill.py --timing-only` inside the timed window. tok/s =
prompt tokens / TTFT, mean of the two seeds.

| Arm | 60k TTFT s (602041 / 5817) | 60k tok/s | 196k TTFT s (602042 / 5818) | 196k tok/s | 505k TTFT s | 505k tok/s |
|---|---|---:|---|---:|---:|---:|
| C1 | 4.051 / 3.995 | 14,941 | 12.758 / 12.616 | 15,426 | — | — |
| X | **3.857 / 3.828** | **15,645** | **12.453 / 12.350** | **15,780** | 33.77 | 14,953 |
| C2 | 4.054 / 3.989 | 14,949 | 12.731 / 12.570 | 15,470 | 33.89 | 14,900 |

- X against C1 / C2 (TTFT): 60k −4.5 / −4.5 %, 196k −2.2 / −2.0 %, 505k −0.4 % (C2 only).
- The gain matches step M's estimate of the moved passes: ~180 ms at 60k (est. 200–215), ~270 ms at 196k (est. ~315).
- Identity: every content hash of X equals C1's, C2's and session cmp-1214's references (`3fc17bbcefdd`,
  `c9381c90daa7`, `0875c8c13364`, `9cd7e4e2545f`; 505k `46cdedc48ca4`).
- Lever counters (X, `/metrics`): 23 steps deferred (3 per 60k, 5 per 196k, 7 at 505k), 23 held, 23 passes, 23
  published, 0 inline, 0 dropped; held images peaked at 1.42 GB; the 23 passes took 1.31 s after their first tokens.
- VRAM floor in the timed prompts (min free MiB, GPU 1 / GPU 2): C1 780 / 820, X 1,010 / 592, C2 896 / 726.
- Allocation events: one kernel-scratch OOM retry in X's timed window (device 1, 814 MiB requested with 3.2 GiB
  physically free, the first chunk of the first 196k prompt, recovered by retry, 0 slots evicted). The controls had
  the same kind at their warm-up prompts (C1 one, C2 three). Not specific to the lever: the route session saw the same.

### 4.1 Warm restore check

Each arm re-sent `19000,602041` and `62000,602042` after its timed window (`--expect-cache-hit`).

| Arm | 60k: TTFT ms, restored tokens | 196k: TTFT ms, restored tokens | Hashes |
|---|---|---|---|
| C1 | 53.4, 60,032 | 74.7, 195,712 | equal to the cold runs |
| X | 58.8, 60,032 | 75.1, 195,712 | equal |
| C2 | 56.3, 60,032 | 77.9, 195,712 | equal |

The restores hit the same points with identical outputs; one sample each, within 3 ms of the nearer control.

### 4.2 With the timing flags (MX)

An untimed lever boot with `WW_PREFILL_TIMING=1` (`analysis/MX-fixed-vs-slope.md`): the fixed part fell to 119–234 ms
at 60k (3.1–6.0 %) and 216–358 ms at 196k (1.7–2.9 %). What is left: the last step's decoder pass (58–99 ms), the tail
(41–75 ms), the first-of-size store gaps, ~10–40 ms first-chunk work.

## 5. Planning identity and decode guard

| Step | Result |
|---|---|
| PV (planning, lever on, 11:16–11:23) | `61da3309f2d4` (the whole planning set, `WW_PREFIX_TURN_STEPS=0`); 8 steps deferred, 8 published, 0 inline, 0 dropped; 76 scratch recoveries; VRAM floor 42 / 386 MiB |
| PC (planning, lever off, same image, 11:39–11:47) | `61da3309f2d4`; 75 scratch recoveries; VRAM floor 34 / 306 MiB |
| W (warm C1 404k decode, C / X / C runtime flips on one primed engine, 11:26–11:33) | C1 17.28, X 17.25, C2 17.10 ms per step, 5.49 tokens per step each; hashes ok; flat (control spread 1.05 %) |

- PC was added after PV (plan §5) because PV's 42 MiB floor had no same-image control. PV and PC are equal on the
  hash, the recoveries (76 against 75) and the floor (42 against 34 MiB on GPU 1). The low floor is the planning
  workload's, not the lever's (the route session's planning arms: 66–72 MiB).

## 6. What is not covered

- The rotation (suspend) path with a stash, a request cancelled before its passes and a second request admitted
  between a first token and the passes: built (note §3.2), no GPU run.
- The held-image bound (2 GiB): 505k peaked at 1.42 GB, so no step kept its pass for the bound.
- Concurrent prompts: the lever applies only to a request alone in its step; six-client primes and the C6 waves never
  defer (not measured).
- The second token waits for the passes (~120 ms at 60k, ~300 ms at 196k); time per output token over a whole
  response is not measured beyond the warm C1 guard (which restores, so it never defers).

## 7. Records and clean-up

- Ledger entry and open item; note status measured; plan status line.
- Scratch prefix tiers (`bracket/prefix-scratch`, `bracket-g2/prefix-scratch`, the warm bracket's tier for this
  image) and `/run/user/1000/ww-auth.*` deleted after the session; production up on `white-whale:2b0892a` (healthy).

## 8. Addendum (2026-12-20 11:55 – 12:35 PST): is it only moving work past the first token?

Asked before a promotion ([plan §6–§7](../harness/plans/request-fixed-cost.md#6-amendment-2026-12-20-before-its-gpu-time-is-it-only-moving-work-past-the-first-token)).
Image `white-whale:9cf33cb`; raw data in `part-a/`, `part-a2/`, `part-b/`; tables in `analysis/part-a.md`,
`analysis/part-a2.md`, `analysis/agent-turns.md`. Xid 0 → 0 throughout; production restored after each run.

### 8.1 Whole requests on identical text (part A', cold boots LC1 / LX / LC2)

Each arm ran the same two prompt sets on a fresh tier (60k with 512 generated tokens, 196k with 2,048, greedy,
streamed; every request ran to its token limit). Seconds:

| Prompt | Arm | TTFT | Token 2 | Token 32 | Total |
|---|---|---:|---:|---:|---:|
| 60k set 1 | LC1 / **LX** / LC2 | 4.073 / **3.867** / 4.078 | 4.117 / **4.076** / 4.124 | 4.298 / **4.255** / 4.305 | 7.339 / **7.260** / 7.333 |
| 60k set 2 | LC1 / **LX** / LC2 | 4.119 / **3.927** / 4.123 | 4.155 / **4.122** / 4.161 | 4.330 / **4.296** / 4.336 | 6.322 / **6.292** / 6.335 |
| 196k set 1 | LC1 / **LX** / LC2 | 12.855 / **12.555** / 12.880 | 12.893 / **12.888** / 12.917 | 13.094 / **13.095** / 13.123 | 16.954 / **16.939** / 16.960 |
| 196k set 2 | LC1 / **LX** / LC2 | 12.669 / **12.327** / 12.659 | 12.705 / **12.632** / 12.695 | 12.912 / **12.839** / 12.902 | 17.157 / **17.075** / 17.156 |

- Part of the gain is moved work: token 2 waits for the passes (~200 ms at 60k, ~320 ms at 196k), so the gap at
  token 2 is −0.9 to −1.1 % at 60k and −0.1 to −0.5 % at 196k, against −4.7 to −5.1 % and −2.4 to −2.7 % at the first
  token.
- Not all of it: the total request time is lower in every set (−0.5 to −1.1 % at 60k, −0.1 to −0.5 % at 196k), outside
  the controls' spread (≤ 0.2 %). A pass after the prompt costs ~60 ms against 60–110 ms inside a step.

### 8.2 Held engine, runtime arms (part A, C1 X1 C2 X2 C3)

The arms' first prompt line differed (no restores), so their generated text differed:

- TTFT −3.5 to −6.1 % at 60k and −2.7 to −4.1 % at 196k against every control.
- Token 32: 60k 4.352 / 4.265 against 4.315–4.398 s; 196k 12.83 / 12.85 against 12.94–13.13 s.
- Total time spread 6.28–7.21 s across the three 60k controls (different text, different drafter acceptance): not
  used for the verdict.

### 8.3 Two concurrent cold 60k prompts (part A, PC1 / PX / PC2)

- The first prompt's first chunk ran alone and deferred; its store point completed inline once the second prompt
  joined. Counters per prompt: 1 deferred, 1 inline, 0 held.
- TTFT 7.95 / 8.03 s against 7.99–8.12 s; total 8.50 / 8.60 against 8.52–8.69 s: inert and harmless.
- This is the inline path's first run on a serving engine (the GPU test forces it on the model).

### 8.4 Closed-loop agent turns (part B, cold boots AC1 / AX / AC2)

The comparison's fixture: two planning halves, greedy, 2 s think time, exact re-send, 40k history. Production's
turn settings (`WW_PREFIX_TURN_STEPS=1 WW_IDLE_OWN_OUTPUT=1`), fresh tier: every request in the real-session regime.

| Arm | Tool turns, median TTFT s (n) | User turns, median TTFT s (n) | First requests, TTFT s | Session wall s | Hashes |
|---|---:|---:|---|---:|---|
| AC1 | 0.079 (21) | 0.186 (8) | 2.96 / 0.39 / 0.26 / 0.31 | 342.3 | 4 / 4 = cmp-20261220 |
| AX | 0.074 (21) | 0.183 (8) | **2.69** / 0.39 / 0.26 / 0.31 | 341.9 | equal |
| AC2 | 0.075 (21) | 0.186 (8) | 2.96 / 0.39 / 0.27 / 0.31 | 342.2 | equal |

- The lever deferred the 4 full-chunk store points of the first ~38k prompt (4 passes, 297 ms after its first token).
- Session wall flat (−0.1 %); tool and user medians equal or lower; outputs identical.

### 8.5 Verdict against the promotion rule

- TTFT better ✓. Total request time not worse than both controls: lower in all four sets ✓.
- Agent-turn session wall not worse ✓.
- **Promote** ([§9](#9-promotion-2026-12-20-1238--1310-pst)).

## 9. Promotion (2026-12-20 12:38 – 13:10 PST)

As the prime-regression fix was promoted ([plan §8](../harness/plans/request-fixed-cost.md#8-amendment-2026-12-20-1247-before-its-gpu-time-re-qualification-of-the-merged-image)):

| Step | Result |
|---|---|
| Suites | `tools/test_all.sh` on the branch with the production default: every step passed (cargo production features 1,045 passed, Python 600 OK) |
| Merge | `experiment/request-fixed-cost` into `main` (`5f06f3ba`); CI green |
| Image | the measured `9cf33cb` differs from `main` (an always-zero `/metrics` field removed, test code), so `white-whale:5f06f3b` was built from the merge |
| Re-qualification (`requal/`, 12:47–12:56) | GPU test passes, four arms (on: 3 deferred, held, run, published; inline arm: 3 inline); cold arms below |
| Promote | `LATEST=1 deploy/build-image.sh promote white-whale:5f06f3b`; `white-whale:previous` = `2b0892a` |
| Settings | `WW_DEFER_CHECKPOINT_DECODER=1` in the profile, published compose, README block, production.env (+ override.yml), configuration.toml (+ CONFIGURATION.md), the rotation template (synced, committed) |
| Roll (13:05) | rotation tool stop + switch; container env and `/admin/flags` `WW_DEFER_CHECKPOINT_DECODER=1` (boot 1), `WW_X_PUSH_EARLY=2`; revision `5f06f3ba`; `/health` 200; chat through LiteLLM answers; Xid 0 → 0 |

Re-qualification cold arms (one boot each; controls with the flag set to 0):

| Arm | 60k TTFT s (602041 / 5817) | 60k tok/s | 196k TTFT s (602042 / 5818) | 196k tok/s |
|---|---|---:|---|---:|
| RC1 | 4.049 / 4.014 | 14,911 | 12.798 / 12.643 | 15,386 |
| RX | **3.859 / 3.806** | **15,683** | **12.431 / 12.304** | **15,824** |
| RC2 | 4.050 / 4.009 | 14,918 | 12.770 / 12.624 | 15,414 |

- RX against RC1 / RC2: 60k −4.9 / −4.9 %, 196k −2.8 / −2.6 %; every hash equal to the references.
- Scratch tiers and `/run/user/1000/ww-auth.*` deleted after the runs.
