<!-- status: promoted
conclusion: Promoted 2026-12-19 (session prefill-round2-combo, image white-whale:d457236): WW_PROMPT_SYNC_DIET, WW_PROMPT_FUSE_CHAIN, WW_ROUTE_READ_SM and WW_HOT_BEFORE_COLD on together in production; cold TTFT 60k / 196k / 505k -10 / -10 / -14.3 % against the neighbouring control, every hash identical, decode flat. Earlier: Measured 2026-12-17 (session owner-chain-fusion), kept as a candidate for promotion. WW_PROMPT_FUSE_CHAIN (built, runtime, default off) is bit-identical (GPU test, cold hashes, planning) and shortens the owner's two boundary chains by ~1.25 and ~0.9 ms per layer (median layer cycle 40.10 -> 38.38 ms): cold TTFT -2.7 / -1.9 % at 60k / 196k, faster than both neighbouring controls. One 505k sample +5.0 % (40.80 vs 38.85 s), second sample not run (session paused): unresolved.
link: ../../benchmarks/reports/owner-chain-fusion-20261217.md
-->

> **GPU result (2026-12-17, [session report](../../benchmarks/reports/owner-chain-fusion-20261217.md)):** kept as a
> candidate for promotion. Identity holds; −2.7 / −1.9 % TTFT at 60k / 196k; the one 505k sample (+5.0 %) is
> unresolved. Section 6.

# Owner chain fusion: fewer passes on the owner GPU's prompt-path chain (2026-12-17)

Design study for the prompt-path lever "shrink the owner GPU's serial elementwise chain", for whoever works on cold
prefill (TTFT against vLLM). Branch `experiment/owner-chain-fusion` (from `main` `11c29c75`). Sections 1–5 were
written before the GPU bracket; results go in section 6. Plan:
[owner-chain-fusion](../../benchmarks/harness/plans/owner-chain-fusion.md).

Background:

- Cold single-prompt TTFT trails vLLM on the 1214 pack at the 225 W CPU cap (60k / 196k / 505k: 4.57 / 14.71 /
  39.59 s against 3.88 / 12.89 / 36.06 s; [BENCHMARKS.md](../../BENCHMARKS.md), session cmp-1214).
- Three levers that moved work or copies between the GPUs were rejected the same day (prompt-mirror-h,
  prompt-lanes-threaded, cold-prefetch-copy-hide): without NVLink every P2P byte shares the host PCIe fabric with
  the ~4.6 GB per chunk of cold-expert uploads, and extra streams multiply device-wide syncs.
- What remains is the owner GPU's own serial work. This lever adds no P2P byte, no stream and no allocation size
  class; it removes passes over memory and slices row-local kernels so they run inside waits that exist today.

## 1. The owner's layer cycle (production profile)

Input: the cold-prefetch session's production capture (`c39f589`, 225 W, one cold 196k prompt, 8 s window, 8 full
12,288-row chunks; the cold-prefetch note §1, `docs/notes/cold-prefetch-copy-hide-2026-12-17.md` on branch
`experiment/cold-prefetch-copy-hide`, not on this branch). The capture embeds the API key and stays in `/tmp`.
Per chunk: wall 900 ms, both busy 369, GPU 0 (owner of layers 0–19) alone 243, GPU 1 alone 125, neither 163.
Only layers 0–19 run the full chunk rows (`skip_decoder`); the owner of the whole chunk is GPU 0.

Raw tables: [owner cycle](../../benchmarks/results/agents/owner-chain-fusion-20261217/prof/P1-owner-cycle.txt)
(`layer_table.py`: median per step over the 27 fused layer cycles of layers 3–13 with the most common kernel
sequence), [GPU 0 kernels](../../benchmarks/results/agents/owner-chain-fusion-20261217/prof/P1-gpu0-kernels.txt)
(`alone.py`: ms per chunk per kernel and the part while GPU 1 is idle).

### 1.1 Per-layer sequence on GPU 0 (fused layer, median of 27 cycles)

Bytes are estimates from the shapes (12,288 rows; `h` = four BF16 streams, 503 MB; x fp32 252 MB). GB/s =
bytes / span. "Peer" = share of the span in which GPU 1 runs no kernel. Side-stream kernels (`*`) overlap the
next legacy kernels.

**Attention phase** (both GPUs run their 32 heads; per GPU):

| Step | Kernel | ms | Bytes (MB) | GB/s | Gap after (ms) | Peer idle |
|---|---|---:|---:|---:|---:|---:|
| A1 | `quantize_input` (`wq_b` input, 1,280 cols) | 0.047 | ~19 | ~400 | 0 | 100 % |
| A2 | `wq_b` GEMM (MXFP8) | 0.783 | — | — | 0 | 64 % |
| A3 | `scatter_result_b16` (q, 16,384 cols) | 0.771 | 1,208 | 1,570 | 0.68 | 0 % |
| A4 | attention core (rot/cast, sparse MLA, indexer) | 7.03 span / 6.38 busy | — | — | 0 | 11 % |
| A5 | `wo_a` 4 × (`quantize_input` 0.175 + GEMM 0.14 + `scatter_result` 0.026) | 1.37 | 4 × 160 | ~1,000 (quant) | 0.26 | 0 % |
| A6 | `pack_bf16` (`wo_b` input half for the peer) | 0.198 | 302 | 1,530 | 0.56 | 25 % |
| A7 | `wo_b` 4 slices × (`unpack_cols` 0.043 + `quantize_input` 0.095 + GEMM 0.187 + `scatter_result` 0.016) | 1.36 + 0.4 gaps | — | — | **0.80** (last peer result slice) | 24–100 % |

**Owner-only window** (FFN boundary to the experts; GPU 1 idle ~9.1 ms per layer):

| Step | Kernel | ms | Bytes (MB) | GB/s | Gap after | Producer → consumer |
|---|---|---:|---:|---:|---:|---|
| W1 | `interleave` | 0.286 | 441 | 1,540 | 0 | `wo_b` halves (own fp32 + peer BF16 landing) → y fp32 |
| W2 | `expand_prepare_v2` (FFN) | 1.040 | 1,510 | 1,450 | 0 | y, h → h, x fp32, `h_inv` |
| W3 | `f32_to_half_kernel` | 0.252 | 378 | 1,500 | 0 | x → x FP16 → the 126 MB push to the peer |
| W4* | `hc_proj_parts` + `hc_proj_sum` + `mix_update` | 0.73 | 508 | 700 | — | h → mix (next boundary) |
| W5 | `prepare` (x → BF16 router input) | 0.303 | 378 | 1,250 | 0 | x → router GEMM |
| W6 | router GEMM + `route_topk` | 0.14 | — | — | 1.66–1.73 | → read-back (queued behind the push) |
| W7 | shared expert: 2 × (GEMM 0.41 + `scatter_result` 0.13), `shared_swiglu` 0.56, `quantize_input` 0.24 + 0.12, GEMM 0.41, `scatter_result` 0.32 | 2.95 | — | — | 2.2 | x → `shared_out`; runs while the host builds descriptors |

**Expert phase**: six cold / hot EXL3 groups per GPU, ~9.8 ms; GPU 1 busy throughout.

**Owner tail** (GPU 1 idle ~4.65 ms per layer, from its last `reduce_rows_h` to its next `unpack_bf16`):

| Step | Kernel | ms | Bytes (MB) | GB/s | Gap after | Producer → consumer |
|---|---|---:|---:|---:|---:|---|
| T1 | `finish_peer` × 4 slices | 1.86 span / 0.89 busy | 1,259 | 1,410 | 3 × 0.32 waits for the collect slices | routed sums, peer FP16 sums, `shared_out` → y BF16 |
| T2 | `expand_prepare_v2` (attention) | 0.915 | 1,384 | 1,510 | 0 | y BF16, h → h, x fp32 |
| T3* | `hc_proj_parts` + `hc_proj_sum` + `mix_update` | 0.53 | 508 | — | — | h → mix |
| T4 | `quantize_input` (`wq_a` input) | 0.318 | 317 | 1,000 (shares the GPU with T3) | 0 | x → MXFP8 |
| T5 | `wq_a` / `wkv` GEMMs + 2 `scatter_result` | 0.37 | — | — | 0 | → q low rank, kv |
| T6 | `normalize_rows`, `normalize_rows_v2`, `pack_bf16` | 0.11 | ~110 | ~1,000 | 0.03 | → the q input pushed to the peer (head-parallel attention) |

### 1.2 Totals and the critical path

GPU 0 per chunk ([raw](../../benchmarks/results/agents/owner-chain-fusion-20261217/prof/P1-gpu0-kernels.txt)):

| Kernel | ms per chunk | While GPU 1 idle |
|---|---:|---:|
| `expand_prepare_v2` (37 calls) | 36.4 | 36.4 |
| `hc_proj_parts` (side stream) | 21.5 | 21.5 |
| `finish_peer` (80 slices) | 17.1 | 17.1 |
| `quantize_input` (245) | 36.7 | 15.2 |
| `scatter_result` (265) | 18.6 | 12.1 |
| `shared_swiglu` | 11.3 | 10.0 |
| `prepare` (router input) | 8.0 | 8.0 |
| `interleave` | 5.7 | 5.7 |
| `f32_to_half_kernel` | 5.0 | 5.0 |
| `scatter_result_b16` (`wq_b`) | 15.4 | 0.0 (both GPUs run it) |

- The host leads the GPU by 5–25 ms until each layer's router, so W1–W3 and T1–T6 are GPU-bound.
- **Owner-only window:** the push of x (W3's output, 2.3 ms on the link) gates the router read-back, which gates the
  host's route wait (`cudaEventSynchronize`, 26 ms long because the host is ahead), its descriptor build (~2 ms of
  CPU) and the expert launches on both GPUs. Every ms removed from W1–W3 moves the experts of both GPUs.
- **Not on the critical path:** W5–W6 run beside the push; W7 runs while the host builds descriptors (the experts
  start 2.2 ms after W7 ends).
- **Owner tail:** T1–T6 end in the q-input push the peer's attention waits for; every ms is peer idle.

### 1.3 Memory-traffic floor of the two boundary chains

| Chain | Today (MB) | Each tensor read once, written once (MB) |
|---|---:|---:|
| FFN boundary W1 + W2 + W3 + W5 | 2,707 (441 + 1,510 + 378 + 378) | 1,699: halves 189 r, h 503 r + 503 w, x fp32 252 w, x FP16 126 w, x BF16 126 w |
| Attention boundary T1 + T2 + T4 | 2,960 (1,259 + 1,384 + 317) | 2,204–2,456: finish inputs 1,133 r, h 1,006, x MXFP8 65 w (+ x fp32 252 w while other readers need it) |

At ~1.5 TB/s the FFN chain floor is ~1.1 ms against 1.87 ms today; the attention chain's ~1.5 ms against ~2.1 ms.
Hiding inside existing waits is worth more than the floor: W2 waits 0.80 ms for the last `wo_b` result slice
(A7) and T1 holds three 0.32 ms waits for collect slices.

## 2. Candidate fusions (exact arithmetic only)

Rule: same operations, same precisions, same reduction order for every value. Only the number of passes, the row
slicing of row-local kernels and the launch order may change. Anything that moves an FP32 accumulation (a GEMM
epilogue choice, a split-K, a cuBLAS algorithm, a different `hc_proj_sum` split) is out.

| # | Fusion | Pass removed | Est. ms per layer on the critical path | Layers per chunk | Est. ms per chunk | Confidence | Effort | Built |
|---|---|---|---:|---:|---:|---|---|---|
| F1 | FFN boundary: expand reads the `wo_b` halves (W1 into W2), one launch per landed result slice | `interleave` (441 MB) | 0.29 + ~0.6 (slices 0–2 inside the 0.80 ms wait) | 20 | 15–19 | medium | medium | yes |
| F2 | FFN input FP16 copy from the expand's store loop (W3 into W2) | `f32_to_half` (378 MB, +126 MB of stores) | ~0.20 | 20 | ~4 | high | low | yes |
| F3 | Attention boundary: finish k + expand k per landed collect slice (T1 with T2) | none (overlap) | ~0.69 (3 of 4 expand slices in the collect waits) | 17 | ~12 | medium-high | low (extends `WW_DEFER_FINISH`) | yes |
| F4 | MXFP8 quantization of the `wq_a` input in T2's store loop (T4 into T2) | `quantize_input` read (252 MB) | ~0.2 | 17 | ~3–4 | medium | high: the dense executor's quantized-input scratch is private and reused (`WW_REUSE_QUANT`) | no |
| F5 | `wq_b` BF16 output straight from cuBLASLt (no A3) | 1,208 MB on both GPUs | 0.77 | 20 | ~15 | low: another D type can select another algorithm; `WW_Q_DIRECT` (round 26) changed the output | medium | no |
| F6 | Router BF16 input from the expand (W5 into W2) | 378 MB | 0 (beside the push) | 20 | ~0 | — | medium | no |
| F7 | Shared-expert elementwise (scatter, swiglu, quantize) | ~1.1 ms of GPU | 0 (behind the host's descriptor build) | 20 | ~0 | — | medium | no |

Ranking by ms × confidence / effort: F3, F2, F1 (built, together `WW_PROMPT_FUSE_CHAIN`), then F4. F5 needs a
model-free bit-identity probe of cuBLASLt's BF16 epilogue first. Expected for the built three: **−31 to −35 ms per
900 ms chunk (~3.5 %)**, an estimate; the 4 % win bar is at the edge of it.

Why the earlier `WW_DEFER_FINISH` (fp32 output, round 30) measured flat: its expand slices took ~0.5 ms against
~0.4 ms collect waits then, and since `WW_Y_BF16` (round 32) the production output is BF16, which the deferral
skipped (`!y16`). Today a slice's expand is 0.23 ms against 0.32 ms waits.

## 3. What was built (`WW_PROMPT_FUSE_CHAIN=1`)

One runtime flag ([CONFIGURATION.md](../../CONFIGURATION.md)), read once at each prompt layer's start
(`src/prompt_fuse.rs` `plan`). Inert on decode, FP32 streams, prompt lanes, decode graphs and with `WW_ACT_TRACE` /
`WW_DEBUG_SYNC`. Unset or 0: today's calls (one extra host-side lookup in the BF16 expand entry, no kernel).

### 3.1 FFN boundary (F1 + F2)

- `src/batch.rs` arms `prompt_fuse::InterleaveGuard` before the attention and disarms it after; the sliced
  concurrent `wo_b` halves call (`ds_tp_project_halves`, `WW_WOB_SLICES` = 4) then records its halves, events and
  slice plan instead of its final waits and `interleave` (`native/parallel_dense.cu` `TpDeferred`).
- `residual::expand_prepare_chain` → `ds_hc_expand_prepare_chain` (`native/residual.cu`): per slice k, the legacy
  stream waits for the owner's input push (k = 0, today's `hs[ns-1]` wait) and for result slice k (`od[k]`), then
  `expand_prepare_halves` runs on the slice's rows.
- `expand_prepare_halves` is a copy of `expand_prepare_body<.., V2>` (BF16 streams) whose loads read
  y[d] = d < 2,560 ? home[t][d] : bf16→fp32(peer[t][d − 2,560]), the floats `interleave` writes, and whose store loop
  also writes `__float2half_rn(v)` (the operation of `f32_to_half_kernel`). The production kernels are untouched.
- The FP16 copy goes to `Runtime::fuse_x_half` keyed by the FFN input's address; `moe::forward` takes it on an
  exact match instead of converting (else converts as today; a stale copy is dropped at the next forward).
- Never read: the attention output buffer `y` (nothing else reads it on this path). A consumer that declines flushes
  the deferral (today's waits + `interleave`); an error unwind host-waits the events without writing `y`.

### 3.2 Attention boundary (F3)

- `moe::DeferredFinishGuard::arm_y16` arms `native/moe.cu`'s deferred finish for the BF16 output: the sliced FP16
  collect leaves its four `finish_peer` slices pending with `y16` as their output and key.
- `ds_hc_expand_prepare_b_to`'s BF16-output branch runs finish slice k then `expand_prepare_v2` on slice k's rows
  (the existing kernels, pointer offsets only).
- `shared_out` (read by the deferred slices after the MoE returns) is kept in `retired_shared` until the next
  router read-back, as `retired_weighted` is.

### 3.3 Exactness and lifetime

| Item | Why it is the same |
|---|---|
| Row slicing | `expand_prepare` and `finish_peer` are row-local: one block per row (expand), one thread per element (finish); a row's arithmetic does not depend on the launch's other rows |
| Halves loads | `interleave` is a copy (fp32) and a widening (BF16 → fp32); the fused kernel reads the same values |
| FP16 copy | `__float2half_rn` of the stored float, as `f32_to_half_kernel` |
| Order | Legacy-stream order: every reader of a slice follows its landing event; the HC side tail begins after the last slice (`ds_hc_side_begin` records after it) |
| Buffers | Halves and landing are the link's persistent `home_parts` (rewritten only by the next layer's call, issued after); `weighted`, `compact`, `shared_out` retained until the next router read-back |

No prefix-tier epoch bump and not a prompt-numerics flag: same KV bytes by construction (CONTRIBUTING.md,
"Prefix-tier epoch"); the GPU test checks the KV snapshots.

## 4. Tests

| Test | What |
|---|---|
| `prompt_fuse::tests::plan_rules`, `parse_is_exact` | The per-layer dispatch rule and the strict parse (CPU) |
| `runtime_flags::tests::prompt_fuse_chain_switches_at_runtime` | Runtime flip, reset, refusals (CPU) |
| `batch::tests::cuda_prompt_fuse_chain_matches` (ignored, GPU) | 3 × 12,288 + 77 tokens, arms off / on / off after a discarded pass: a 64-bit digest of h and of x at every FFN and attention boundary of every chunk, greedy tokens, KV + DSpark snapshots at every checkpoint; on-arm counters > 0, off-arm counters unchanged |

The digest (`ds_debug_digest64`, test-only) is a wrapping sum of splitmix64(index, 8-byte word): order-independent,
so deterministic; equal digests at ~220 points per arm stand for bit equality.

## 5. Risks

- The FFN slices 0–2 need ~0.9 ms of GPU inside a 0.80 ms wait: part of F1 spills behind the last slice.
- Four launches instead of one per boundary: ~5 µs each.
- `retired_shared` holds 252 MB on GPU 0 for one more layer at most (17 layers per chunk); the VRAM floor is sampled
  per arm.
- The deferred interleave relies on no other `wo_b` halves call on the link between the attention and the FFN
  expand (true in `src/batch.rs`; the guard is disarmed right after the attention).

## 6. Results (2026-12-17, [session report](../../benchmarks/reports/owner-chain-fusion-20261217.md))

| Item | Result |
|---|---|
| Identity | GPU test: 1,216 h / x digests per arm, tokens, KV + DSpark snapshots identical (off / on / off); cold prompts hash-identical to the controls and session cmp-1214; planning `61da3309f2d4` with the flag on |
| TTFT, X2 against C3 / C4 | 60k −2.7 %, 196k −1.9 %: faster than both controls (and all five flag-off boots) at both sizes |
| 505k | One sample: 40.80 s against C4's 38.85 s (+5.0 %); the second sample was not run (session paused); unresolved |
| Owner chain on GPU 0 (N2 capture) | FFN boundary 2.37 → 1.12 ms after the last `wo_b` GEMM; attention boundary 2.77 → 1.83 ms; median layer cycle 40.10 → 38.38 ms, mean 43.66 → 42.59 ms |
| Kernels per chunk | `interleave` and `f32_to_half` gone (40 launches, 10.7 ms); total launches 8,506 → 8,823 (sliced expands) |

- The design's per-layer estimate holds for the median layer (−1.72 ms against −1.55 to −1.75 ms estimated), but the
  long cycles do not move: the router read-back behind the x push and the host's descriptor build (4.1–5.0 ms per
  layer), prefix stores and the Engram layers bound them. The chunk gains ~16–21 ms, not the estimated 31–35.
- Planning ran 469 scratch recoveries against 58 with the flag off (equal wall time and outputs); cause not isolated.
- Not built: F4, F5 (section 2). F5 (the `wq_b` BF16 scatter, 15 ms per chunk on both GPUs) is the largest exact
  candidate left on this chain, gated on a model-free cuBLASLt identity probe.

## Correction 2026-12-19: the planning recoveries

- Cause found by the [combination review](prefill-round2-combo-review-2026-12-19.md#a-the-fusion-branchs-scratch-recovery-jump):
  `retired_shared` (240 MiB at 12,288 rows) was still held when the next layer's `shared()` allocated the same size,
  one buffer more than flag off, so the pooled-scratch reservation retried once per fused layer (457 of the 469).
- Fix on branch `candidate/prefill-round2`: `moe::release_retired_shared` drops it right after the attention-boundary
  expand and `flush_deferred_finish` (`src/batch.rs`). Kernels and their order are unchanged; only the buffer's
  lifetime moves. Not measured yet: the [round-2 plan](../../benchmarks/harness/plans/prefill-round2-combo.md) counts
  recoveries per planning chunk on every arm.

## Correction 2026-12-19: promoted

- Status measured → promoted: the four prefill round-2 flags are production settings since 2026-12-19
  ([session prefill-round2-combo](../../benchmarks/reports/prefill-round2-combo-20261219.md); image `white-whale:d457236`).
- The 505k question is settled for the combination: XA 34.57 s against the control's 40.34 s (one sample each). The planning recovery jump remains after the `release_retired_shared` fix (264 against 45 flag off, no time cost); open item in the ledger.
