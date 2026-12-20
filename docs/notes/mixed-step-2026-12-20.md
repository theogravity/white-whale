<!-- status: measured
conclusion: Design study 2026-12-20 (stage 1, branch experiment/mixed-step): NO-GO, not built. No prompt-path family except the vocabulary head reproduces the decode kernels' bits, so decode rows could only ride in a chunk's layer loop on their own decode kernels. In the engine's step a decoder already advances one round per chunk step (step_batch runs the chunk, then the decode group), so a layer-lockstep fused step can only hide the decode round (24.7 ms) behind the chunk step (mean 0.39-0.41 s at C3): ceiling +0.3 % per client on the interleave-revival controls (others prefilling 3.5-4.8 %, overlap cost 5.2 % of step time). Removing the whole overlap cost (+5.4 % per client ceiling) needs an asynchronous decode lane running several rounds per chunk: hop pollers, residency, PCIe and transient-memory work (multi-day), with an expected +1-2.5 % per client at a TTFT cost, like the measured interleave. vLLM's lower overlap (2.6 %) comes from fewer computed rows per request (~1.0k against 1.9-5.6k), not from mixing. Reopen trigger: an asynchronous-lane concurrency probe showing a decode round beside a 12k chunk at <= 1.5x its solo time with <= 10 % chunk slowdown. GPU step (session mixed-step, white-whale:5f06f3b, fresh regime, one cold boot per arm, two seed bases): production's six prompt-path flags off left the C3 decode step (+0.3 / +0.1 %) and per-client tok/s (-1.7 / -0.1 %) flat, moved the aggregate inside the text noise (+3.2 / -1.9 %) and slowed prefilling TTFT +13.7 / +7.2 %; the cmp 254.6 -> 244.7 change is inside the seeded-C3 spread (seed 1000 alone 239.8-263.4 on this image).
link: ../../benchmarks/reports/mixed-step-20261220.md
-->
# Mixed step: decode rows inside the prompt forward (2026-12-20)

> Record copied to main 2026-12-20; code and raw data stay on branch `experiment/mixed-step` (not merged).

> **GPU step (2026-12-20, [session report](../../benchmarks/reports/mixed-step-20261220.md)):** no mixed-step
> prototype (NO-GO, [§4](#4-go--no-go)). The baseline bracket found that production's prompt-path flags do not cost
> multi-client planning decode; [§6](#6-results-2026-12-20).

Design study for whoever works on the multi-client planning gap to vLLM (planning C3 aggregate at T = 1: 244.7 against
302.4 tok/s, −19.1 %, [BENCHMARKS.md](../../BENCHMARKS.md)). It asks whether the decoding sessions' rows can run inside
a prompt chunk's forward, as vLLM's mixed batches do, without changing any row's bits.

- Branch `experiment/mixed-step` from `main` `5f06f3ba`. CPU-only study: code reading and existing raw data.
- Plan (the GPU step is a separate baseline question): [mixed-step.md](../../benchmarks/harness/plans/mixed-step.md).
- Background:
  - the [C3 gap note](multi-session-c3-2026-12-11.md): prefill overlap ~25 % of the per-client gap, tokens per step
    ~69 %;
  - the interleave revival ([note](interleave-revival-2026-12-19.md),
    [report](../../benchmarks/reports/interleave-revival-20261219.md)): per-client +1.6 % inside noise, aggregate
    −4.9 %, prefilling TTFT +20 %.

## 0. Summary

| Question | Answer |
|---|---|
| Are the prompt kernels row-invariant? | Mostly, or can be made so; but none except the vocabulary head reproduces the decode kernels' bits (§1) |
| So which architecture is exact? | Decode rows keep their decode kernels inside the chunk's layer loop (a fused step, §2) |
| What can a layer-lockstep fused step gain? | ≤ +0.3 % per client at C3: a decoder already gets one round per chunk step; only the round's own 24.7 ms can hide (§3) |
| What would remove the stall? | An asynchronous decode lane with several rounds per chunk: ceiling +5.4 % per client, expected +1–2.5 % at a TTFT cost, multi-day (§2, §3) |
| Why does vLLM lose less to overlap? | It computes ~1.0k prompt rows per request against our 1.9–5.6k (§3) |
| Verdict | **NO-GO**; no prototype (§4) |

## 1. Row-invariance inventory

Structure that frames the table:

- 40 layers; layers 0–19 on the first device, 20–39 on the second (`src/runtime.rs:2365`).
- Prompt and decode share `forward_layers_body` (`src/batch.rs:770`). Branches follow `rt.target_prefill`,
  `rt.verification` (set for the target forward, `src/model.rs:4419`) and row thresholds, mostly `batch > 128`.
- Bounded replay (`src/batch.rs:951-1010`): only layers 0–19 see the 12,288-row shapes; layers 21–39 see the last ≤ 128
  rows of a final chunk.
- Production decode is already batch-invariant (C6 = C1,
  [pack-1214-inv](../../benchmarks/reports/session-pack-1214-inv-20261215.md)).

"Row-invariant" = a row's output does not depend on the other rows or on M. "Decode bits" = a decode row pushed through
the prompt kernel reproduces what the decode kernel gives it. Code reading; "inferred" where a library's internals
decide.

| Family | Prompt kernel | Decode kernel | Prompt row-invariant? | Decode bits? |
|---|---|---|---|---|
| MXFP8 dense (wq_a, wq_b, wkv, wo_a, wo_b, shared expert, Engram wkv) | Per-row MXFP8 quantise (`native/prefill_dense.cuh:192`), cuBLASLt block-scaled GEMM (`native/dense.cu:1319`); algorithm by heuristic per (N, K, padded M) (`native/prefill_dense.cuh:169`) | `mx_project` on BF16 input, split-K `mx_splits(full_rows, cols)` (`src/runtime.rs:4991`) + `mx_sum` (`native/dense.cu:1426-1497`) | **No**: algorithm, tile and split-K follow M (inferred) | **No**: MXFP8 against BF16 activations |
| BF16 / FP32 dense (router gate, compressor, indexer projections) | `cublasGemmEx`, `CUBLAS_GEMM_DEFAULT` (`native/dense.cu:1548`) above 128 rows | `stable_dot`, ⌈cols/1024⌉ splits + `mx_sum` (`native/dense.cu:1337-1400`) | **No**: algorithm per M | **No** |
| Vocabulary head | Last row, `mx_project` (`src/batch.rs:1289`) | Same kernel (`src/runtime.rs:5146`) | Yes | Likely yes (same kernel; inferred) |
| Routed experts | ≥ 128 rows: S8B recipe, int8 per row per 128-column slab, persistent `dof_gemm`, full K per item (`native/recipe_prefill.cu:206-277`); rank shards (`src/moe.rs:9875`) or full-slot hot groups + cold ring (`src/moe.rs:9772`). < 128 rows: EXL3 `project`, splits 8 if jobs < 32 else 2 (`src/moe.rs:8704`) | EXL3 `project`, FP16 Hadamard-rotated input, split-K fixed at 8 under verification (`src/moe.rs:8704`, `native/moe.cu:134-215`) | ≥ 128 rows: yes (inferred: row-local quantisation, exact int8 MMA, no split-K). < 128 rows: **no** (splits follow the job count) | **No**: int8 full-K against FP16 eight-way split |
| Attention | Head-parallel FlashInfer SM120 sparse-MLA BF16 prefill (`src/attention.rs:3787`, `native/flash_mla.cu:28-63`) | Grouped tensor-core `ds4_attn_sparse_fast_group`, FP32 q / out, 64 heads on the owner (`src/attention.rs:4063`) | Likely yes (per-row index lists and softmax; FlashInfer not verified); head-parallel ≠ gathered, hence `WW_HEAD_PARALLEL_MIXED=1` | **No** |
| Indexer | FP8 score mode 3 (`native/attention_score.cuh:128`), prompt v2 mode 8, radix top-512 (`src/attention_prompt_index.rs`) | `index_batch` modes 2 / multirow, BF16 m16n8k16 (`src/attention.rs:2855`) | Yes (per-(row, key, head) MMA, `native/attention_score.cuh:257-270`) | **Not proven** (FP8 against BF16) |
| Residual / HC / RMSNorm | BF16 residual h for prompts (`src/residual.rs:219`); HC projection with 4 fixed K-splits (`native/residual.cu:1058-1124`) | FP32 h; HC projection through `linear_dev` / `stable_dot`, 20 splits | Yes (fixed splits, per-row norm; no cross-row scale anywhere) | **No**: precision and split count differ |
| Engram | Prefetch-thread gather (`src/engram.rs:87`), `ds_engram_apply_b` on BF16 h | Synchronous gather (`src/batch.rs:1116`), `ds_engram_apply` on FP32 h | Gather and apply row-local; projection as MXFP8 dense | **No** |
| Drafter (DSpark) | A chunk captures features on its last ≤ 128 rows only (`src/batch.rs:943`), for its own session | `learned_proposals` before the verify forward (`src/model.rs:4298`, `src/draft.rs:457`) | n/a (no cross-session coupling) | n/a: drafting stays outside the layer loop |
| Cross-row scheduling (router, expert grouping, hot / cold split, lookahead, `WW_TP2_GROUP_ROWS`) | Per chunk | GPU dispatch, resident or fetch-late | Scheduling only (inferred), except the < 128-row expert splits | n/a |

What it would take to make the prompt kernels row-invariant: pin one cuBLASLt / cuBLAS algorithm per (N, K) with
split-K 1 for every M (or use `stable_dot` for the BF16 weights), and fix the < 128-row expert splits. That still
gives the prompt kernels' bits, not the decode kernels'. Running decode rows through prompt kernels therefore changes
decode text against today's references, and running every decode step on prompt kernels would cost C1 decode
(GEMM tiles at 3–18 rows). **Exact mixing must keep decode rows on decode kernels.**

## 2. Architectures

### 2.1 What the engine does today

`step_batch` (`src/model.rs:3003`) runs, per scheduler step, one chunk per prefilling session (`prefill_step`,
`src/model.rs:3175`), then one decode group for every decoder (`decode_group`, `src/model.rs:3359` / `:3374`).

- A decoder already advances one round per chunk step. It is not starved; its round is ~0.4 s long instead of 25 ms.
- The cost to the decoder per chunk step is the chunk time P; the cost to the prompt is the decode round D.

### 2.2 Candidates

| Design | Mechanism | Decoder rounds per chunk | Work saved | Exact? |
|---|---|---:|---|---|
| A. Layer-lockstep fused step | Per layer: the chunk's prompt kernels, then the decode rows' decode kernels (templates: `forward_layers_lanes`, `src/batch.rs:256`; `forward_prompt_pair`, `src/prompt_lanes_forward.rs:222`) | 1 | None: same kernels, same weight reads. At best D overlaps the chunk on a side stream | Yes, by construction |
| A'. Weight-shared mixing (vLLM) | Decode rows inside the prompt GEMMs | 1 | The decode round's weight reads | **No** (§1) |
| B. Asynchronous decode lane | Decode rounds on their own streams, several per chunk, sharing SMs and PCIe with the chunk | P / D_concurrent | None; overlap only | Yes, if every kernel keeps its stream-local order |
| C. Layer-range slices (the interleave) | Chunk cut at layer tops, a decode round between slices | Up to ~6 | None; a time-share | Yes (measured 12 / 12) |

Why C lost (interleave revival): it moves time, it does not save any. Each paused millisecond advances the decoders
and delays the prompt by the same amount. The report measured "others prefilling" unchanged (4.1 / 4.9 % against
3.5–4.8 %): slicing stretched each prefill window as much as it interleaved decode into it.

A differs from C in the opposite way: it keeps the chunk whole and adds the decode round inside it, so the decoder
still gets one round per chunk. It can only save D's serial position, and only if D runs concurrently with the
chunk.

### 2.3 What A and B have to reconcile

| Point | Detail |
|---|---|
| Hop protocol | Decode hops are P2P stores plus one-CTA flag pollers (`src/hop.rs`, `src/batch.rs:785`). Prompts use event / copy broadcasts. A poller queued behind 12k-row kernels, or resident on SMs beside them, spins while the peer works on the chunk |
| Layer staging | The chunk is 12k rows only on layers 0–19 (device 0); decode needs all 40 layers on both devices; head-parallel prompt attention uses both GPUs |
| Expert residency | Full-format decode slots and prompt rank shards / cold ring must be resident for the same layer at the same time; `WW_PREFILL_SHARD_SHARE` and the decoders-active policy (`src/model.rs:3040`) assume the chunk ends first |
| Scratch | One `partial` / `short_input` / cuBLASLt scratch per device context, safe only on one stream; decode arena vs the 12 GiB prompt pool switch per call |
| Runtime state | `rt.target_prefill`, `rt.verification`, `sync_diet`, the fuse-chain deferrals and `moe_y_b16` toggled per call |
| Launch attributes | PDL and `WW_DECODE_FUSE=hop` are armed only around the decode target forward (`src/model.rs:4422`); no test covers PDL launches mixed with prompt launches |
| PCIe and memory | Phase L lessons: extra streams multiplied device syncs (lanes threaded: 1–2 % kernel overlap); cold uploads share the links; a lever that changes how far the host runs ahead changes transient memory in flight (prime regression) |

## 3. Model

Inputs: the three controls of the interleave revival (`white-whale:3b7f12b`, round-2 levers on, planning half H1, C3,
T = 1, turn steps on; raw data `run/P-C{1,2,3}` under `benchmarks/results/agents/interleave-revival-20261219/` on
branch `experiment/interleave-revival`), through `analysis/c3_split.py` and the engine's `prefill` and `step-timing` lines.

| Input | C1 | C2 | C3 |
|---|---:|---:|---:|
| Others prefilling (share of a client's decode time) | 4.4 % | 3.5 % | 4.8 % |
| Client step with / without the overlap (ms, mean of clients) | 25.28 / 23.94 | 24.79 / 23.74 | 25.02 / 23.58 |
| Computed prompt rows per request (clients) | 2,697 / 4,396 / 2,306 | 2,896 / 5,607 / 2,227 | 1,870 / 4,822 / 3,033 |
| Chunk steps / prefill seconds | 54 / 20.9 | 45 / 18.4 | 56 / 21.7 |
| Mean chunk step P (s) | 0.387 | 0.409 | 0.387 |
| Decode round D at ≥ 2.5 sessions (draft + forward + finish, ms) | 24.73 | 24.75 | 24.43 |

Derived (estimates, not measurements):

| Design | Ceiling per client | Expected | Prefilling TTFT |
|---|---:|---:|---|
| Overlap removed entirely (step without overlap) | +5.4 % (25.03 → 23.75 ms, mean of the three) | — | — |
| A, layer-lockstep, D fully hidden | +0.3 % (D / (P + D) = 5.7–6.0 % of the overlap cost) | ~0 to +0.2 % (D hides only where SMs are free) | −0 to −6 % (D leaves the chunk step) |
| A', weight-shared (not exact) | +0.3 % | — | — |
| B, asynchronous lane | +5.4 % | +1 to +2.5 % if a concurrent round costs ~1.5–2× its solo time | +10 to +30 % (the chunk shares SMs and links with ~16 rounds per chunk) |
| C, interleave (measured) | — | +1.6 % (inside the 4.9 % spread), aggregate −4.9 % | +20 % |

- The overlap part of the C3 gap is small now: turn steps cut it to 3.5–4.8 % of decode time (7.2 % in the C3 note),
  against vLLM's 2.6 %. The whole overlap cost bounds every scheduling lever at ~+5.4 % per client, about a quarter
  of the 19 % aggregate gap.
- vLLM's mixed steps also make its decoders wait for each chunk (its overlap share is not zero). Its advantage on
  overlap is the row count: ~1.0k computed rows per request (prefix cache to the 64-token block) against 1.9–5.6k
  here ([C3 note §1](multi-session-c3-2026-12-11.md#1-the-gap-decomposed-t--1-seed-base-1000-planning-set-c3)).
- The aggregate also counts the prefilling client's wall time, so B's TTFT cost eats into its per-client gain, as it
  did for C.

## 4. GO / NO-GO

**NO-GO; no prototype.**

- A (the exact, buildable fused step) has a +0.3 % ceiling, under the ±5 % control spread; a bracket could not see it.
- A' is not exact (§1).
- B is the only design with a measurable ceiling, and it is a multi-day rework (hop pollers, residency per layer,
  scratch per stream, PDL mixing) with an expected +1–2.5 % per client and a TTFT cost of the size that sank C.

Multi-day plan, if the overlap ever becomes the largest remaining part:

| Stage | Work | Gate |
|---|---|---|
| B0 (½ day) | Concurrency probe: a decode round on a side stream beside a 12,288-row chunk on one held engine (layers 0–19 only, no hop), timed solo and together | Decode round ≤ 1.5× solo and chunk slowdown ≤ 10 %; else stop |
| B1 (2–3 days) | Decode lane with its own scratch contexts, arena and hop buffers; pollers that never wait behind prompt kernels; residency rule for decode slots during a chunk | CPU tests; GPU identity: decoders' tokens and KV, prompt KV and DSpark snapshots identical with and without a concurrent chunk |
| B2 (1 day) | Planning C3 T = 1 bracket C / X / C, two seed bases; six-client cold prime guard (memory in flight); cold 60k guard | Per-client and aggregate gain outside the spread, prefilling TTFT ≤ +10 %, prime flat |

Better-placed levers for the same gap, from the existing record:

- **Computed rows per request at turn boundaries** (1.9–5.6k against vLLM's ~1.0k): cuts the overlap itself, and the
  prompt work with it ([turn-TTFT note](turn-ttft-sub-grid-2026-12-11.md)).
- **Tokens per step** (~69 % of the C3 gap): the verify-row cost and acceptance items in the
  [ledger's open items](../../benchmarks/experiment-ledger.md#open-items-2026-12-09).

## 5. The GPU step of this session

The coordinator added a baseline question for the same fixture: do production's prompt-path flags cost
multi-client planning decode (C3 aggregate 254.6 → 244.7 tok/s between cmp-1214 and cmp-20261220)? Plan:
[mixed-step.md](../../benchmarks/harness/plans/mixed-step.md). Results: [§6](#6-results-2026-12-20).

## 6. Results (2026-12-20)

[Session mixed-step](../../benchmarks/reports/mixed-step-20261220.md), `white-whale:5f06f3b`, planning C3 T = 1, one
cold boot per arm (fresh regime), six prompt-path flags off (F) against production (C1, C2):

| F against the mean of C1 and C2 | Seed 1000 | Seed 20261210 |
|---|---:|---:|
| Aggregate tok/s | +3.2 % | −1.9 % |
| Per-client tok/s | −1.7 % | −0.1 % |
| TTFT of prefilling requests | +13.7 % | +7.2 % |
| Decode step at ≥ 2.5 sessions | +0.3 % | +0.1 % |

- The flags do not cost decode. The aggregate follows the text; seed 1000 alone spans 239.8–263.4 tok/s on this
  image across boots, which covers the 254.6 → 244.7 change.
- Trap found on the way: a seed base repeated on one prefix tier replays the first run's prefixes (others prefilling
  ~2 % against ~4.6 %, aggregate +14–18 %); the report's part 1 keeps that record.
- Unchanged by the results: the mixed-step verdict (§4) rests on the model, not on this bracket.
