<!-- status: promoted
conclusion: Promoted 2026-12-20 as white-whale:522d84e (WW_Q_EPILOGUE_BF16=1; decode-floor bracket: no consistent drop, decode flat; the project's keep rule, report section 9). Earlier: Measured 2026-12-20 (session prompt-small-levers, image white-whale:522d84e). WW_Q_EPILOGUE_BF16 is bit-identical (probe 0 differing BF16 values incl. 21,461 ties, GPU test, every cold hash) and cuts 196k cold TTFT ~1.8-2.6 %, but the confirmation bracket (addendum, 16:32-17:05) failed the promotion rule at 60k (inside the control spread), on the decode VRAM floor (1,242 MiB on GPU 2, one boot) and with one timed OOM retry: not promoted, default-off candidate. WW_ENGRAM_EARLY is bit-identical but flat (-0.3 / -0.4 % against C2; prime with both levers -0.7 %, one sample): not shown, layer 1's rows are not gathered at layer 0 in about half the chunks.
link: ../../benchmarks/reports/prompt-small-levers-20261220.md
-->

> **GPU result (2026-12-20, [session report](../../benchmarks/reports/prompt-small-levers-20261220.md)):** F5 kept as
> a candidate (identical, cold TTFT −1.2 to −2.0 % per prompt against the faster control); the Engram early issue is
> identical but flat. Section 6.

# Prompt small levers: `wq_b` BF16 epilogue and Engram issued a layer early (2026-12-20)

Design study for two small exact levers on the cold prompt path, for whoever works on cold TTFT and the six-client
404k prime. Branch `experiment/prompt-small-levers` (from `main` `5f06f3ba`). Sections 1–5 were written before the GPU
bracket; results go in section 6. Plan: [prompt-small-levers](../../benchmarks/harness/plans/prompt-small-levers.md).

Origins:

| Lever | Source | Estimate there |
|---|---|---|
| F5: `wq_b` BF16 output straight from the cuBLASLt epilogue | [owner chain fusion §2](owner-chain-fusion-2026-12-17.md#2-candidate-fusions-exact-arithmetic-only), "not built" | ~15 ms per 12,288-row chunk (`scatter_result_b16`, 0.77 ms per layer on both GPUs, 20 layers) |
| Engram `wkv` return issued a layer early | [prompt owner rebalance §4.4](prompt-owner-rebalance-2026-12-08.md#44-expected-and-the-bigger-lever-not-built) | ~1 s on the prime |

## 1. Rules

- Exact only: same operations, same precisions, same reduction order for every value.
- Both flags are runtime-switchable (`/admin/flags`), default off; flag off = today's calls.
- The lesson of 2026-12-17 ([owner chain fusion, background](owner-chain-fusion-2026-12-17.md)): without NVLink every
  P2P byte shares the host PCIe fabric with the cold-expert uploads. The bracket judges exposed time (TTFT, prime),
  not GPU idle.

## 2. F5: `wq_b` BF16 output from the epilogue (`WW_Q_EPILOGUE_BF16`)

### 2.1 Today

- Head-parallel prompt attention splits `wq_b` (32,768 × 1,280 MXFP8) by output rows: each GPU computes 16,384 rows
  for 12,288 tokens (`Runtime::linear_dev_split`, `ds_tp_project_split`).
- With `WW_Q_BF16=1` the prompt executor (`native/prefill_dense.cuh` `Executor::multiply_groups`) runs the cuBLASLt
  MXFP8 GEMM into an FP32 D (805 MB), then `scatter_result_b16` converts it (`__float2bfloat16_rn`, 403 MB written).

### 2.2 What could change the bits

| Risk | Why it matters | How the lever avoids it |
|---|---|---|
| Algorithm choice | The heuristic is keyed on the D type; another kernel can tile or split K differently, so the FP32 accumulation differs | The BF16 D runs the FP32 plan's configuration (id, tile, stages, split-K, reduction, swizzle, custom option, inner and cluster shapes), found in the BF16 heuristic's list once per shape; none = today's path. (Written first as "the FP32 plan's algorithm struct after `cublasLtMatmulAlgoCheck`": the check refuses it, corrected 2026-12-20, section 6) |
| Rounding mode | The epilogue's FP32 → BF16 conversion must be round-to-nearest-even, as `__float2bfloat16_rn` | Probe: exact ties and ordinary values |
| Saturation | A saturating epilogue gives the BF16 max where RN gives inf | Probe: an overflow row |
| Subnormals, NaN | A flush-to-zero or NaN canonicalisation in the epilogue | Probe: an FP32 subnormal row and a NaN input |
| Padded tokens | D has `padded` (multiple of 16) columns; the output only `tokens` rows | Only `tokens == padded` calls take the lever (every full 12,288-row chunk) |
| C read with beta = 0 | A garbage C could leak | Probe: BF16 outputs pre-filled with NaN |

### 2.3 The probe (identity gate before anything else)

- `benchmarks/micro/qb16-epilogue-probe-20261220.cu`: model-free, the executor's exact plan (compute 32F, scale 32F,
  A transposed, VEC32_UE8M0 block scales, 16 MiB workspace), N = 16,384, K = 1,280, M = 12,288 / 4,096 / 1,024 / 160,
  inputs quantized the way `quantize_input` does (activations with outliers, weights with a few larger rows).
- It prints both algorithms' configurations (id, tile, stages, split-K, reduction scheme, swizzle, custom option,
  inner and cluster shapes) and compares the BF16 values bit by bit for the heuristic's BF16 choice and for the FP32
  plan's algorithm forced onto the BF16 D.
- Verdict rule: any differing value on the forced algorithm stops F5 (no lossy variant).
- On real layer inputs: the GPU identity test (§4) digests both `wq_b` halves of every head-parallel layer.

### 2.4 What was built

- `Executor::y_direct_next` (one-shot, `ds_dense_y_direct_once`), set by `linear_dev_split` next to the BF16-output
  one-shot when the flag is on.
- `Plan::c16` (BF16 D layout), `Plan::algorithm16` and `Plan::direct_b16` (the matched-configuration search,
  cached per shape; first built as an AlgoCheck of the FP32 struct, section 6).
- Counters `q_epilogue_direct` / `q_epilogue_declined` (`/metrics` `prompt_small_levers`).
- Expected: 0.77 ms per layer per GPU less GPU time on both GPUs (both run it in their attention phase: the peer's
  attention starts on its half), plus 805 → 403 MB of D traffic; ~15 ms per chunk if it is on the critical path.

## 3. Engram `wkv` projection issued a layer early (`WW_ENGRAM_EARLY`)

### 3.1 Today (`WW_ENGRAM_RETURN_SLICED=1`)

At the start of layer 1 / 14, before its attention, on the owner (GPU 0 of the pair):

1. records → `unpack` → embeddings FP32 (302 MB) → `pack_bf16` → 151 MB wire, copied to the peer (2.7 ms);
2. the peer: `unpack_bf16` → its half of the GEMM (12,800 × 6,144 × 12,288 tokens) → `pack_bf16` per slice;
3. the return, 314.6 MB in four slices (5.7 ms), while the owner computes its half;
4. per slice: `interleave_range`, then the Engram update of those rows.

`kv` depends only on the token ids, but steps 1–3 sit on the critical path of every Engram layer: both GPUs mostly
wait on copies (~9–11 ms per Engram layer, 2 per chunk).

### 3.2 Design

| When | Where | What |
|---|---|---|
| Layer 0 / 13, before its attention (`stage`) | owner, the link's **own** stream (registered with the allocator's fences); it first waits for both legacy streams' current position | records upload (pinned staging slot) → `unpack_b16` (BF16 output: `pack_bf16` of `unpack`) → owner wire (151 MB) → copy to the peer's wire. Overlaps layer 0 / 13's attention, the quiet part of the link |
| Layer 0 / 13, right after its attention is issued (`issue_peer`) | the peer's legacy stream (idle from its attention's end until this layer's experts), then the early stream | the peer's half from its wire (BF16 input), BF16 output written in place into its wire (`scatter_result_b16`); returned in `WW_ENGRAM_RETURN_SLICES` token slices into the owner's landing buffer (315 MB) |
| Layer 1 / 14 (`finish`) | owner legacy stream | waits for the wire, the owner's half from its wire (BF16 input) into the link's `home_parts`; per slice: wait for the landing, `interleave_split_range`, the Engram update of those rows |

- Own events (`Link::early`), so the layer's other TP calls (`wq_b`, `wo_b` halves) neither wait for the early work nor
  re-record its events; own buffers (pooled), so nothing touches the link's staging between the layers.
- The 0 → 1 wire copy runs beside layer 0 / 13's attention, not beside the FFN-window x push (the r80 lesson); the
  1 → 0 return uses the other direction of each link (GPU 1 up, GPU 0 down), beside the x push (0 → 1).
- Layer-1 rows not yet gathered at layer 0 (the gather worker starts with the chunk): today's path at layer 1, the
  host does not wait (`engram_early_not_ready`).
- Memory held from layer 0 / 13 to 1 / 14 at 12,288 rows: owner ~480 MB (wire 151, landing 315, records 14), peer
  ~315 MB; the embeddings' 302 MB FP32 copy is gone (`unpack_b16`).

### 3.3 Exactness

| Step | Today | Early | Same value because |
|---|---|---|---|
| Wire | `pack_bf16(unpack(r))` | `unpack_b16(r)` | `unpack` stores `bf16→f32(RN(v))`; RN of that is RN(v) |
| GEMM input (both halves) | FP32 (owner: embeddings; peer: `unpack_bf16` of the wire), quantizer `qin` = BF16 round | the BF16 wire, quantizer widens it | the same BF16 value enters the MXFP8 quantizer |
| GEMM | `ds_project` wide path, plan (rows / 2, cols, padded) | `ds_project_wide` = the same `multiply_groups` call, same plan and algorithm | same arguments |
| Peer output | `scatter_result(round)` → `pack_bf16` | `scatter_result_b16` | both RN(acc) |
| Return, interleave, update | `interleave_range` (packed tail), `ds_engram_apply*` per slice | `interleave_split_range` (the peer half in its own buffer), the same update | element-wise, row-local |

Not a prompt-numerics flag; no prefix-tier epoch bump (CONTRIBUTING.md, "Prefix-tier epoch": bit-identical by
construction, shown by the identity gate).

### 3.4 Expected

- Removed from each Engram layer's critical path: the owner's unpack + pack (~0.4 ms), the input copy (2.7 ms), the
  peer's unpack and GEMM (~1.5 ms) and most of the return (5.7 ms); kept: the owner's half (~2 ms with its scatter)
  and the landing + update (~2.8 ms, sliced).
- Estimate: −4 to −6 ms per Engram layer, −8 to −12 ms per 12,288-row chunk (~1 %); ~−1.5 to −2.5 s on the 404k
  prime (~197 chunks). An estimate; the PCIe contention of the early copies is the unknown.

## 4. Tests

| Test | What |
|---|---|
| `prompt_levers::tests::early_rules`, `parse_is_exact` | Eligibility and strict parse (CPU) |
| `runtime_flags::tests::prompt_small_levers_switch_at_runtime_and_reset` | Runtime flip, reset, refusal (CPU) |
| `batch::tests::cuda_prompt_small_levers_match` (ignored, GPU) | 3 × 12,288 + 77 tokens, arms C / Q / E / QE / C after a discarded pass: digests of both `wq_b` halves of every head-parallel layer, of h after each Engram update, at every fused boundary; greedy tokens; KV + DSpark snapshots at every checkpoint; on-arm counters > 0, off-arm counters zero |
| `benchmarks/micro/qb16-epilogue-probe-20261220.cu` (GPU, model-free) | §2.3 |

## 5. Risks

- F5: the forced algorithm may be refused for a BF16 D (then the lever is inert: `q_epilogue_declined`), or the
  epilogue may round differently (then F5 stops).
- Engram: the extra ~480 MB on the owner during layers 0 / 13 lands in a prompt-phase VRAM floor of 0.6–1.0 GiB
  ([request-fixed-cost report](../../benchmarks/reports/request-fixed-cost-20261220.md)): watch scratch recoveries
  and the floor per arm.
- Engram: the early copies compete with the cold-expert uploads (H2D) on each GPU's downstream link; a TTFT or prime
  regression is the answer to that question, not the GPU idle time.
- Engram: the peer's GEMM (~2 ms) now sits on the peer's legacy stream before its experts of layer 0 / 13; the owner
  window before the experts is ~9 ms, so it should finish first.

## 6. Results (2026-12-20, [session report](../../benchmarks/reports/prompt-small-levers-20261220.md))

| Item | Result |
|---|---|
| F5 probe | The FP32 plan's algorithm struct is refused on a BF16 D (AlgoCheck invalid value) at every size; the BF16 heuristic lists the same configuration (#0 at 12,288 and 1,024 rows, #1 at 4,096, none at 160). That entry and the heuristic's own choice give 0 differing BF16 values against FP32 + `__float2bfloat16_rn` (201 M values at 12,288 rows, 21,461 exact ties); overflow → inf, subnormals kept, NaN `0x7fff`, as the cast |
| Run 1 | The engine used the refused struct: every call declined (G failed on its engagement check, outputs identical). Fixed by the matched-configuration search (§2.2) |
| GPU test | C / Q / E / QE / C identical: 1,472 digests per arm (120 `wq_b` halves, 16 post-Engram h), tokens, KV + DSpark snapshots |
| Cold TTFT (two seeds per size) | F5: 60k 3.762 s, 196k 12.201 s against C1 3.996 / 12.517 and C2 3.836 / 12.356 (each prompt 1.2–2.0 % faster than C2); Engram: 3.825 / 12.305 (−0.3 / −0.4 % against C2); both: 3.750 / 12.136 |
| Prime (one sample each) | 160.6 s levers off, 159.5 s both on (−0.7 %); 206 early Engram issues, 212 layer-1 rows not ready at layer 0 |
| Decode | warm C1 404k 17.42 / 17.51 / 17.51 ms per step (C / both / C): flat |
| Risk seen | timed VRAM floor on GPU 2 lower in all X arms (740–820 against 1,090–1,154 MiB), one boot each; X1 had one scratch recovery and one OOM retry |

- F5's measured gain (~0.15 s at 196k, ~10 ms per chunk) matches the estimate of §2.4.
- The Engram issue engages for layer 14 always, for layer 1 only when the gather worker has finished at layer 0
  (about half the chunks); the measured TTFT change is inside the noise. Reopen with the layer-1 gather a chunk ahead.

## Correction 2026-12-20 17:10: confirmation bracket, not promoted

- [Report section 8](../../benchmarks/reports/prompt-small-levers-20261220.md#8-addendum-2026-12-20-1632--1705-pst-vram-floor-and-the-f5-confirmation-bracket):
  the lower GPU 2 floor of section 6 is sampler timing and boot variance (F5 allocates nothing; single 250 ms minima;
  the controls of the second bracket reach the same floor). The "OOM retry" is a kernel-scratch reservation retry
  that every arm has.
- F5 alone, C / X / C / X / C: 196k −1.8 to −2.6 % against every neighbouring control (spread 0.7 %); 60k X1 −0.3 %
  (inside the 1.9 % spread; the first 60k prompt is bimodal); prime −2.0 % (one pair); the X boot's decode floor
  1,242 MiB on GPU 2 (control 1,550); one OOM retry in X2's timed prompts.
- Status stays measured; F5 is not promoted.

## Correction 2026-12-20 18:00: promoted

- Status measured → promoted. The confirmation's conditions were stricter than the project's keep rule; the one open
  question, the decode floor, was settled by four warm-decode boots (C / X / C / X, 250 ms sampler): no consistent
  drop, decode flat ([report section 9](../../benchmarks/reports/prompt-small-levers-20261220.md#9-addendum-2026-12-20-1719--1753-pst-decode-vram-floor-and-the-verdict-under-the-projects-keep-rule)).
- `WW_Q_EPILOGUE_BF16=1` is a production setting since 2026-12-20 (`white-whale:522d84e`); `WW_ENGRAM_EARLY` stays off.
