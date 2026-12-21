# Session prompt-small-levers: `wq_b` BF16 epilogue and Engram issued a layer early (2026-12-20)

Session record for two exact cold-prompt levers ([design note](../../docs/notes/prompt-small-levers-2026-12-20.md),
[plan](../harness/plans/prompt-small-levers.md)). For whoever decides on their promotion.

| Item | Value |
|---|---|
| Branch | `experiment/prompt-small-levers` from `main` `5f06f3ba` |
| Image | `white-whale:522d84e` (`LATEST` not set); run 1 `white-whale:4d2dfc3` (P and G only) |
| Settings | `production.env` + harness pins + production's six prompt-path flags on every arm; the two levers passed explicitly and checked against `/admin/flags` |
| Host | CPU cap 225 W, stock GPU clocks (2,887 / 2,895 MHz SM at start, 3,090 max) |
| Windows | run 1 15:34–15:38 PST, run 2 15:50–16:24 PST; production down for each, restored by the exit trap |
| Faults | Xid 0 → 0 over both runs; no fatal lines |
| Raw data | [results/agents/prompt-small-levers-20261220/](../results/agents/prompt-small-levers-20261220/) (`bracket-run1/`, `bracket/`) |

## 1. Summary

| Lever | Identity | Result | Verdict |
|---|---|---|---|
| `WW_Q_EPILOGUE_BF16=1` (F5) | bit-identical: probe, GPU test, every cold hash, plan1 | cold TTFT −1.2 to −2.0 % per prompt against the faster control (C2), −1.2 to −8.8 % against C1 | **Kept as a candidate**: faster than both neighbouring controls outside ~1 % at 60k and 196k |
| `WW_ENGRAM_EARLY=1` | bit-identical: GPU test, every cold hash, plan1 | cold TTFT −0.3 / −0.4 % against C2 (inside noise); prime with both levers −0.7 % wall (one sample each) | **Not shown**: flat on its own; layer 1's rows are not gathered at layer 0 in about half the chunks |

## 2. F5 identity: the probe (step P)

[`qb16-epilogue-probe-20261220.cu`](../micro/qb16-epilogue-probe-20261220.cu), model-free, GPU 1, cuBLASLt 13.10
(131000). Full output: [run 1](../results/agents/prompt-small-levers-20261220/bracket-run1/P.log),
[run 2](../results/agents/prompt-small-levers-20261220/bracket/P.log).

| M (tokens) | FP32 plan's algorithm | BF16 heuristic #0 | BF16 entry with the FP32 configuration | Values compared | Differing BF16 values (heuristic / matched) |
|---:|---|---|---|---:|---|
| 12,288 | id 70, tile 20, stages 36, split-K 1 | the same | #0 | 201,326,592 | 0 / 0 |
| 4,096 | id 70, tile 20, stages 36, split-K 1 | id 67, tile 23 | #1 | 67,108,864 | 0 / 0 |
| 1,024 | id 70, tile 20, stages 36, split-K 1 | the same | #0 | 16,777,216 | 0 / 0 |
| 160 | id 67, tile 23, custom 137 | id 67, tile 24, custom 31 | none (engine declines) | 2,621,440 | 0 / — |

- The FP32 plan's algorithm *struct* is refused on a BF16 D at every size (`cublasLtMatmulAlgoCheck` status 7,
  invalid value). Run 1's engine used it and declined every call (G: `q_epilogue_declined` 120, test failed on its
  engagement check). The fix takes the BF16 heuristic's entry with exactly the FP32 configuration (id, tile, stages,
  split-K, reduction, swizzle, custom option, inner and cluster shapes).
- Rounding: 21,461 exact ties at M = 12,288 (8,725 / 4,013 / 2,668 at the other sizes) all rounded as
  `__float2bfloat16_rn` (round-to-nearest-even). Special rows, the same on both paths:

| Input (FP32 accumulator) | `__float2bfloat16_rn` | Epilogue |
|---|---|---|
| tie `0x3f808000` (1.00391) | `0x3f80` | `0x3f80` |
| above the BF16 max `0x7f7fc000` (3.3995e38) | `0x7f80` (inf) | `0x7f80`: rounds, does not saturate |
| FP32 subnormal `0x00080000` | `0x0008` | `0x0008`: no flush to zero |
| NaN | `0x7fff` | `0x7fff` |

## 3. GPU identity test (step G)

`batch::tests::cuda_prompt_small_levers_match` (3 × 12,288 + 77 tokens, production settings, the 336-expert test
plan), arms C / Q / E / QE / C after a discarded pass: **passed** ([log](../results/agents/prompt-small-levers-20261220/bracket/G.log)).

| Arm | Digests per arm (of them `wq_b` halves / post-Engram h) | Identical to C | Counters |
|---|---:|---|---|
| C | 1,472 (120 / 16) | — | none |
| Q | 1,472 | digests, tokens, KV + DSpark snapshots | `q_epilogue_direct` 120, declined 0 |
| E | 1,472 | same | early staged / peer / finished 3, not ready 4, declined 1 (the 77-token chunk) |
| QE | 1,472 | same | both of the above |
| C | 1,472 | equal to the first C (harness deterministic) | none |

## 4. Cold TTFT (steps C1 … C2)

One cold boot per arm; the timed window holds two ~60k and two ~196k prompts (two seeds each). Hashes: every
prompt equals C1 and session cmp-1214; warm re-sends restored with the same hashes.

| Arm | 60k TTFT s | 196k TTFT s | 60k / 196k prefill tok/s | Min free VRAM MiB, timed (GPU 1 / 2) | Scratch recoveries / OOM retries (arm) |
|---|---:|---:|---:|---|---:|
| C1 | 3.996 | 12.517 | 15,066 / 15,636 | 970 / 1,154 | 0 / 0 |
| X1 (F5) | **3.762** | **12.201** | 15,978 / 16,040 | 850 / 740 | 1 / 1 |
| X2 (Engram) | 3.825 | 12.305 | 15,712 / 15,905 | 1,326 / 820 | 0 / 0 |
| X12 (both) | **3.750** | **12.136** | 16,029 / 16,126 | 898 / 758 | 0 / 0 |
| C2 | 3.836 | 12.356 | 15,666 / 15,839 | 1,016 / 1,090 | 0 / 0 |

Per prompt ([table](../results/agents/prompt-small-levers-20261220/bracket/table.md)):

| Seed (size) | C1 | X1 | X2 | X12 | C2 |
|---|---:|---:|---:|---:|---:|
| 602041 (60k) | 4.158 | 3.790 | 3.842 | 3.761 | 3.863 |
| 5817 (60k) | 3.834 | 3.734 | 3.809 | 3.739 | 3.810 |
| 602042 (196k) | 12.618 | 12.282 | 12.367 | 12.208 | 12.430 |
| 5818 (196k) | 12.416 | 12.121 | 12.242 | 12.065 | 12.282 |

| Arm | vs C1 (60k / 196k) | vs C2 (60k / 196k) |
|---|---|---|
| X1 | −5.9 / −2.5 % | −1.9 / −1.3 % |
| X2 | −4.3 / −1.7 % | −0.3 / −0.4 % |
| X12 | −6.2 / −3.0 % | −2.3 / −1.8 % |

- The two controls differ by 4.2 % at 60k and 1.3 % at 196k, mostly C1's first 60k prompt (4.158 s against 3.834 s
  for its second seed). Against the faster control (C2), X1 is faster on each of the four prompts, by 1.2–2.0 %.
- X12 against X1: −0.3 / −0.5 %, inside the noise: the Engram lever adds no measurable gain at these sizes.
- Engagement: X1 and X12 1,680 `wq_b` GEMMs from the epilogue, 0 declined; X2 45 early Engram issues (39 layer-1
  rows not gathered at layer 0), X12 57 (27).
- VRAM: all three X arms have a lower timed floor on GPU 2 (740–820 MiB against 1,090–1,154). X2's has a cause (the
  peer's 315 MB wire); X1's has none known (F5 allocates nothing). One boot each; X1 also had the session's only
  scratch recovery and OOM retry (recovered).

## 5. Six-client 404k cold prime and decode guard (steps CP, XP)

`warm_bracket.sh`, `PRIME=cold`, one sample each:

| Boot | Prime wall s | Prime TTFT mean (min–max) s | Prime hashes | plan1 |
|---|---:|---|---|---|
| CP (levers 0) | 160.6 | 158.70 (158.05–158.83) | ok | `621a01bf3ed2`, 81.8 s prime pass |
| XP (both levers 1) | 159.5 | 157.17 (157.14–157.31) | ok | `621a01bf3ed2`, 77.6 s prime pass |

- XP against CP: −0.7 % wall, −1.0 % TTFT mean; one sample each, so not separable from the prime's run-to-run noise.
- XP's prime counters: 8,200 `wq_b` GEMMs from the epilogue (40 declined: the prompts' last, padded chunks);
  206 early Engram issues, 212 layer-1 rows not gathered at layer 0, 8 declined.
- Warm C1 404k decode on CP's boot (runtime flips): C 17.42 ms per step (314.5 tok/s), X12 17.51 (312.9), C 17.51
  (312.8): flat. Every C1 and plan1 hash identical (`2aaec29c…`, `621a01bf3ed2`).

## 6. Verdicts

| Lever | Keep rule (bit-identical, faster than both neighbouring controls outside ~1 % on its target, no regression) | Verdict |
|---|---|---|
| F5 `WW_Q_EPILOGUE_BF16` | identical; 60k −1.9 / −5.9 %, 196k −1.3 / −2.5 % against C2 / C1; decode flat | **Kept as a candidate** (not merged, not rolled). Before a promotion: a second bracket for the GPU 2 VRAM floor and the X1 OOM retry, and planning (whole set) |
| Engram early `WW_ENGRAM_EARLY` | identical; −0.3 / −0.4 % against C2 (inside noise); prime not separable | **Not shown**, stays off. Reopen: gather layer 1's rows a chunk ahead (so every layer-1 issue is early), then a two-sample prime bracket |

## 7. Not verified

- The prime with each lever alone, and a second prime sample per configuration.
- The whole planning set (`61da3309f2d4`) with either lever: only plan1.
- The cause of the lower GPU 2 floor in X1.
- 505k cold prompts.

## 8. Addendum (2026-12-20 16:32 – 17:05 PST): VRAM floor and the F5 confirmation bracket

Asked before any promotion: explain the lower GPU 2 floor of section 4, then confirm F5 alone on one cold boot per arm.
Same image `white-whale:522d84e` (engine code unchanged since), `WW_ENGRAM_EARLY=0` on every arm; Xid 0 → 0;
raw data [bracket-confirm/](../results/agents/prompt-small-levers-20261220/bracket-confirm/).

### 8.1 The floor of section 4, from code and the saved samplers

- **Code:** F5 allocates nothing. The executor scratch, including the FP32 D region F5 no longer writes, keeps its
  layout and size. The BF16 heuristic list is queried once per shape, on the host. Kernel modules for the BF16
  epilogue are the only new device state (lazy module loading, not measured).
- **Samplers:** every arm's minimum is one 250 ms sample. The second-lowest GPU 2 sample is 1,084–1,442 MiB in every
  arm. X1's and X12's minima are at +0 s (the first cold prompt's start).
- **OOM retries:** kernel-scratch reservation retries on the peer device (~800 MiB requested, 2.4–3.4 GB physically
  free, 0 slots evicted, recovered). The server logs show them in every arm, controls included (C1 1, C2 2, X1 2, X2 1,
  X12 3 lines), and in session request-fixed-cost. The `/metrics` delta of section 4 counted X1's second one only.
- **This bracket:** timed floors on GPU 2 are 826 / 866 / 1,132 MiB for the controls and 824 / 740 for X. The pattern
  of section 4 does not repeat. Conclusion: sampler timing and boot variance; no extra allocation, nothing to fix.

### 8.2 Cold TTFT, C / X / C / X / C (F5 only)

| Seed (size) | C1 | X1 | C2 | X2 | C3 |
|---|---:|---:|---:|---:|---:|
| 602041 (60k) | 4.07 | 4.13 | 4.21 | 3.79 | 4.21 |
| 5817 (60k) | 3.83 | 3.75 | 3.84 | 3.76 | 3.83 |
| 602042 (196k) | 12.57 | 12.40 | 12.60 | 12.21 | 12.49 |
| 5818 (196k) | 12.41 | 12.13 | 12.40 | 12.15 | 12.34 |
| **Mean 60k** | 3.95 | **3.94** | 4.02 | **3.78** | 4.02 |
| **Mean 196k** | 12.49 | **12.26** | 12.50 | **12.18** | 12.41 |

| Item | C1 | X1 | C2 | X2 | C3 |
|---|---|---|---|---|---|
| Hashes | equal to C1 and cmp-1214 on every arm | | | | |
| Min free VRAM, timed, GPU 1 / 2 (MiB) | 610 / 826 | 722 / 824 | 800 / 866 | 572 / 740 | 996 / 1,132 |
| OOM-retry lines (whole arm / timed window) | 3 / 0 | 1 / 0 | 1 / 0 | 2 / **1** | 1 / 0 |

- Control spread: 1.9 % at 60k (3.95–4.02 s), 0.7 % at 196k (12.41–12.50 s).
- 196k: X1 −1.8 / −1.9 %, X2 −2.6 / −1.9 % against their neighbouring controls: outside the spread.
- 60k: X1 −0.3 % against C1, inside the spread. Seed 602041, the first timed prompt of each boot, is bimodal
  (3.79 or 4.07–4.21 s) and X1 drew the slow mode; on seed 5817 both X arms are 1.8–2.3 % faster than every control
  (control spread 0.3 %).

### 8.3 Prime and decode (one boot each)

| Boot | Prime wall s | Prime TTFT mean s | C1 404k ms / step (tok/s) | C1 phase min free VRAM GPU 1 / 2 (MiB) | plan1 |
|---|---:|---:|---|---|---|
| CPF (F5 off) | 162.1 | 159.51 | 17.38 (315.2) | 1,550 / 1,550 | `621a01bf3ed2` |
| XPF (F5 on) | 158.8 | 156.89 | 17.46 (313.8) | 1,548 / **1,242** | `621a01bf3ed2` |

- Prime −2.0 % wall, −1.6 % TTFT (one sample each; the first pair, both levers, gave −0.7 %).
- XPF's C1 phase reached 1,242 MiB free on GPU 2, below the 1.4 GiB decode target; CPF's stayed at 1,550. Not
  explained; one boot each.

### 8.4 Verdict

| Keep condition | Result |
|---|---|
| Identical outputs | pass (every cold, prime, C1 and plan1 hash) |
| X faster than every neighbouring control at both sizes, outside the control spread | **fail at 60k** (X1 −0.3 % against C1); pass at 196k |
| Decode VRAM floor ≥ 1.4 GiB | **fail** on the X boot (1,242 MiB on GPU 2, one sample) |
| No new OOM retries in the timed prompts | **fail** (X2: one, recovered; controls none) |

**F5 is not promoted.** It stays a default-off candidate on the branch. Reopen with a first-prompt-free 60k fixture
(the bimodal seed 602041 moved first or replaced) and two decode-floor samples per configuration.

## 9. Addendum (2026-12-20 17:19 – 17:53 PST): decode VRAM floor, and the verdict under the project's keep rule

- **Correction to section 8.4:** its conditions were a stricter brief than the project's keep rule (keep a gain that
  is flat elsewhere; reject only on a clear regression; [ledger header](../experiment-ledger.md)). Under that rule
  F5's speed result holds: 196k −1.8 to −2.6 % against every neighbouring control outside the spread, 60k flat to
  better (X1 drew seed 602041's slow first prompt), prime −2.0 %. The timed OOM retry is the kernel-scratch retry every
  arm has (section 8.1). The one open question was the decode floor (1,242 against 1,550 MiB, one boot each, measured
  by `warm_bracket.py`'s 2 s sampler).
- **Bracket:** four warm-decode boots, alternating C / X / C / X (image `white-whale:522d84e`, F5 only,
  `WW_ENGRAM_EARLY=0`), each a cold six-client 404k prime, then C6 (404k, six clients, two rounds) and C1. A 250 ms
  `nvidia-smi` sampler ran beside each boot; [`vram_phases.py`](../results/agents/prompt-small-levers-20261220/vram_phases.py)
  cuts it per phase. Raw data [bracket-decode/](../results/agents/prompt-small-levers-20261220/bracket-decode/).

| Boot | C6 floor MiB, GPU 1 / GPU 2 (min, second-lowest) | C1 floor MiB, GPU 1 / GPU 2 (min, second-lowest) | C6 tok/s (ms / step) | C1 tok/s (ms / step) | Hashes |
|---|---|---|---:|---:|---|
| DC1 (C) | 2,612 (2,616) / 1,454 (1,502) | 4,700 (4,702) / 2,926 (2,926) | 581.8 (38.71) | 305.9 (17.91) | C6 18/18, C1 3/3, prime ok |
| DX1 (F5) | 2,412 (2,416) / 1,490 (1,550) | 4,506 (4,506) / 2,946 (2,946) | 583.0 (38.63) | 316.1 (17.33) | same |
| DC2 (C) | 2,272 (2,282) / 1,450 (1,552) | 4,364 (4,364) / 2,946 (2,946) | 586.3 (38.47) | 316.0 (17.34) | same |
| DX2 (F5) | 1,440 (1,440) / 1,606 (1,606) | 2,794 (3,612) / 2,428 (2,992) | 585.7 (38.52) | 317.3 (17.27) | same |

- GPU 2, the device of section 8's reading: F5's C6 floors (1,490, 1,606) are at or above the controls' (1,450,
  1,454); its C1 floors (2,946, 2,428) straddle the controls' 2,926–2,946.
- GPU 1: DX1 is inside the controls' range in both phases; DX2 is below it in both (C6 1,440 against 2,272–2,612; C1
  2,794 against 4,364–4,700). One of two F5 boots, so not a consistent drop. Every decode floor is ≥ 1,434 MiB
  (1.4 GiB); DX2's C6 floor on GPU 1 clears it by 6 MiB.
- The prime's coding pass (decode with six fresh prompts) dips below 1.4 GiB on GPU 2 in the controls too (DC1 1,340,
  DC2 862) and in F5 (DX1 1,472, DX2 1,098): a property of the fixture, not of F5.
- Decode: C6 583.0 / 585.7 tok/s against 581.8 / 586.3, C1 316.1 / 317.3 against 305.9 / 316.0: flat. Xid 0 → 0, no
  fatal lines, no scratch recoveries in the arms.
- **Decision:** promoted on the user's decision (2026-12-20, ~18:35 PST). The decode floor record: one F5 boot at
  1,242 MiB against the control's 1,550 (section 8.3, 2 s sampler); this bracket's four boots ran to completion before
  the decision (complete, not partial).
- **Verdict:** no consistent drop of the decode floor, decode flat, outputs identical: **F5 is promoted** with the
  measured image `white-whale:522d84e` (the merged engine code is identical to it). `WW_ENGRAM_EARLY` stays off.

## 10. Promotion

Promoted on the user's decision, 2026-12-20; `WW_ENGRAM_EARLY` stays off (merged, default off).

| Step | Result |
|---|---|
| Suites | Python 600 tests OK (22 skipped) and Rust 1,048 passed on the merge; docs checks clean |
| Merge | `main` `324c6e6b` (merge), `d5af19cd` (defaults and records), `102294d7`; CI green |
| Image | the measured image: engine code of the merge identical to `522d84e`; `LATEST=1 deploy/build-image.sh promote white-whale:522d84e` (19:22 PST, under the GPU job lock after the turn-rows session); `white-whale:previous` = `5f06f3b` |
| Settings | `WW_Q_EPILOGUE_BF16=1` in the profile, the published compose, the README block, `production.env` / `override.yml` and the workstation's rotation template (synced, committed) |
| Roll | rotation tool stop / switch; healthy at 19:24 PST on `white-whale:latest` = `522d84e` |
| Checks | container env `WW_Q_EPILOGUE_BF16=1`, `/admin/flags` `WW_Q_EPILOGUE_BF16=1`, `WW_ENGRAM_EARLY` unset, `WW_DEFER_CHECKPOINT_DECODER=1`, `WW_X_PUSH_EARLY=2`; `/health` 200; chat through LiteLLM answers; Xid 0 → 0 |
| Not checked at the roll | F5's engagement counters in production (the check prompt was 36 tokens, below the head-parallel threshold) |
| Rollback | `WW_Q_EPILOGUE_BF16=0` at runtime, or `white-whale:5f06f3b` (`tools/ww rollback`) |
