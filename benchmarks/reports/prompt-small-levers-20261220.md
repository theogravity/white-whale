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
