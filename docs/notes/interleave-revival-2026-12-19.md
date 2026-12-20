<!-- status: rejected
conclusion: Status 2026-12-20: rejected (parked), not merged; reopen only as decode rows in the prompt forward. The index link now points at the report (the plan stays on the branch). Measured 2026-12-19/20 (session interleave-revival, image 3b7f12b, round-2 levers on): not kept, parked. Identity holds (GPU test incl. the round-2 levers and two prompts sliced together; C3 planning H1 greedy 12/12 with WW_HEAD_PARALLEL_MIXED=1, so session F's difference was the head-parallel gate). Fallback rate 0 on the T = 1 bracket (0.11 greedy without turn steps; session F ~0.5). Planning C3 T = 1, two samples against three controls: per-client decode +1.6 % (inside the 4.9 % control spread), aggregate -4.9 % (one sample -10.6 %), TTFT of prefilling requests +20 %. The time-share is too small to measure, as modelled; reopen only as decode rows in the prompt forward.
link: ../../benchmarks/reports/interleave-revival-20261219.md
-->
# Interleave revival: decode-priority prefill interleave on the prefill round-2 candidate (2026-12-19)

> Record copied to main 2026-12-20; code and raw data stay on branch `experiment/interleave-revival` (not merged).

> **GPU result (2026-12-20, [session report](../../benchmarks/reports/interleave-revival-20261219.md)):** not kept,
> parked. Identity holds (GPU test, C3 greedy 12 / 12 with `WW_HEAD_PARALLEL_MIXED=1`). Fallback rate 0 at T = 1.
> Per-client decode +1.6 % (inside the 4.9 % control spread), aggregate −4.9 %, TTFT of prefilling requests +20 %.

Design note for whoever measures or promotes `WW_PREFILL_INTERLEAVE`. Branch `experiment/interleave-revival` from
`candidate/prefill-round2` (`20ff0775`). CPU work only: built and unit-tested on the CPU; nothing here ran on a GPU.
Plan: [interleave-revival.md](https://github.com/theogravity/white-whale/blob/experiment/interleave-revival/benchmarks/harness/plans/interleave-revival.md).

Background:

- The lever is 2026-12-10's [decode-priority interleave](prefill-interleave-decode-priority-2026-12-10.md) (branch
  `perf/prefill-interleave` 916c417c, never merged), not the [two-lane interleave](prefill-interleave-2026-12-08.md).
- [Session F, C](../../benchmarks/reports/session-f-20261210.md#c-decode-priority-prefill-interleave-measurement-only)
  parked it: per-client decode −0.5 %, TTFT of prefilling requests +12 %, 1 of 12 task hashes differed, 45–58 % of
  chunks fell back to whole chunks.
- Target: the prefill-overlap part (~25 %) of the C3 planning gap to vLLM
  ([C3 gap note](multi-session-c3-2026-12-11.md), [BENCHMARKS.md](../../BENCHMARKS.md)).

## 0. Summary

| Item | Result |
|---|---|
| Port | The lever re-applied to the candidate by hand (678 commits apart); same mechanism, three rule changes (§5) |
| (a) Mechanism | Layer slices of one chunk, one per scheduler step, a decode round between two (§1) |
| (b) Hash difference | Not an interleave defect: the head-parallel gate, then concurrency-dependent (§2) |
| (c) Test runner | Three failures, all fixed in the test and its documented invocation (§3) |
| Candidate levers | No conflict found; the sync diet is frozen per chunk; image chunks never pause (§4) |
| Fallback rate | Per-chunk delay cap and a paused-rows budget instead of one prompt per step; well-defined rate (§5) |
| Expected effect | +0.5–1.5 % per client at C3 with turn steps, +10–25 % TTFT of prefilling requests (model, §6) |

## 1. (a) What the interleave does per step

Code on this branch (`src/prefill_interleave.rs`, `src/batch.rs`, `src/model.rs`):

| Step | What happens | Where |
|---|---|---|
| Step context | Read once per step: flag values, decoders, the chunk size (budget), whether the path can pause | `src/model.rs:3150` |
| New chunk | Prepared exactly as `prefill_step` (same rows, checkpoints, replay decisions), then `start()` decides: pause points or whole | `src/model.rs:4072`, `src/prefill_interleave.rs:275` |
| Pause points | `ceil(n / ROWS)` slices over the layers that run on all rows (0–20 under bounded replay or a decoder skip, else 0–39), cut at `i · work / slices` | `src/prefill_interleave.rs:259` |
| A slice | Re-applies the chunk's expert-cache view and head-parallel gate, runs layers `[from, stop)`, restores the step's gate | `src/model.rs:4143`, `:4146`, `:4153` |
| Pausing | At the top of layer `stop`: join the side-stream tail, drain the Engram worker, move h, mix, the prepared attention input, inline Engram rows and DSpark features into a `LayerCursor` | `src/batch.rs:998`, `:1009`, `:79` |
| Resuming | Bind the device of layer `next − 1` (as the uninterrupted loop had it), restore the cursor, keep the first slice's sync-diet value, continue the same loop | `src/batch.rs:868`, `:881`, `:897`, `:991` |
| Decode round | The step's decode group runs after the slices, as in every mixed step | `src/model.rs` `step_batch` |
| Housekeeping | While a chunk is paused, the rank-shard drop, pool trim and prompt-buffer release wait | `src/model.rs:3043`, `:3059`, `:3088` |
| Suspension | Refused while paused (the scheduler retries with its backoff) | `src/model.rs:2923` |

**Whole-chunk fallback** = a chunk that could have yielded to a waiting decoder but ran whole. Session F's code
(916c417c) had three causes:

- **Delay cap per prompt** (22–29 of 30–38): `WW_PREFILL_INTERLEAVE_MAX_DELAY_MS` (250 ms) summed over the prompt. At
  ROWS 1024 a full chunk has 11 pauses of ~23 ms, so the budget ran out inside the first chunk. Every later chunk of
  the prompt ran whole.
- **Another prompt in the step** (the rest): with the round-robin order every prefilling client runs a chunk per step.
  Any step with two prompts sent both whole, also a paused one.
- **The counter's denominator:** `fallback_whole_chunks / chunks` mixed chunks that never paused with chunks that
  paused (`chunks` counted only the latter), so "45–58 %" (38 / 66, 30 / 62) was not a rate.

## 2. (b) The hash difference: located, not an interleave defect

Session F, `X1024-id` (flag on) against `C-id` (flag off, fresh boot): client 1, `plan-configurator-state`, turn 1
request 0 (prompt 46,578, restored 36,864, one 9,714-row chunk).

| Arm | That chunk | Another session decoding during it | Prefill time |
|---|---|---|---:|
| `C-id` (off) | 13:24:29.00–30.75, whole | Yes: the 55,936-token request decoded from 28.75 (14 rounds, ended 30.94) | 1.746 s |
| `X1024-id` (on) | 13:03:50.24–51.53, whole (no `interleave_slices`) | No: the other clients were in tool delay; the 55,936 request arrived at 51.42 | 1.290 s |

Source: `benchmarks/results/agents/session-f-20261210/ilv/X1024-id.engine.log.gz`, `ilv2/C-id.engine.log.gz`.

- Session F booted without `WW_HEAD_PARALLEL_MIXED` (the flag did not exist yet). Head-parallel prompt attention then
  ran only in steps without a decoder (`src/attention.rs:3666`), and the gathered path is not bit-identical to it
  ([identity report](../../benchmarks/reports/identity-concurrency-20261211.md)).
- The interleave delayed the third client's earlier prompt by 179 ms (6 yields), so the timeline shifted. The chunk ran
  with the head-parallel path in one arm and the gathered path in the other. It is the "Replay vs fresh at C3" trap,
  triggered by a timing change.
- Production runs `WW_HEAD_PARALLEL_MIXED=1` since 2026-12-11 (`deploy/profiles/tp2-prefill.yml`), where the gate no
  longer depends on concurrency. The plan's identity step tests exactly this, with a regime control (§ plan).

Other paths that could change the arithmetic, checked:

| Path | Finding |
|---|---|
| Sub-chunk boundaries vs indexer tiles, compressor state | No sub-chunk: rows are never split, so every row-count-dependent choice sees the chunk's rows. Cuts are only at layer tops |
| Attention over partially written KV | A decode round reads only the decoding sessions' KV. The paused session cannot decode, restore or suspend until its chunk ends |
| Expert path (full vs rank-shard) | Re-applied from the session before each slice (`prefill_apply`); it depends on the prompt, not on concurrency |
| Head-parallel gate | Frozen to the chunk's first slice and re-applied per slice; with `MIXED=1` constant anyway |
| Prefix share (`WW_PREFIX_SHARE=1` in production) | **New since 916c417c, fixed here.** A paused session could have been told to restore a leader's snapshot (it would replace its cache mid-chunk) or get share points inserted inside its running chunk. Both are skipped while paused (`src/model.rs:3530`, `:3568`) |
| Fused chain (F3) | Per layer; see §4 |

**The split rule** (enforced in code, documented in `src/prefill_interleave.rs`):

- a chunk is cut only at the top of a layer, never inside one and never across rows;
- only before layer 21 under bounded replay or a decoder skip (the layers that run on all rows);
- never a chunk with image rows (`src/model.rs:4105`);
- never with prompt lanes, the two-chunk pipeline, in the boot warm-up, or in a decode-graph step.

## 3. (c) The broken GPU test runner

Session F's `cuda_prefill_interleave_matches` passed on the third attempt
([session F, GPU identity test](../../benchmarks/reports/session-f-20261210.md#gpu-identity-test)):

| Failure | Fix |
|---|---|
| `tools/test_gpu.sh` exports `WW_PREFIX_DIR=` (empty); the test required it unset | The test accepts empty, as the sync-diet and fusion tests do |
| Without the production settings the model opens with the 512-row chunk limit | The test checks `WW_TP2_PREFILL=1` first and names the invocation |
| `production.env`'s `WW_COLD_PLAN` is a container path | The invocation in `tools/test_gpu.sh` drops it and the hot pin and uses the 336-expert test plan (as session prompt-sync-diet) |

The test now has five arms on one model after a discarded pass:

- off, on (ROWS 1024), on with the four round-2 levers, off;
- a second scenario with two turn-tail prompts beside the decoder, sliced in the same steps.

It requires the decoder to outlast every prompt, so the head-parallel gate is constant in every arm.

## 4. Compatibility with the candidate's levers

| Lever | Assumption | With a pause between layers |
|---|---|---|
| Sync diet (`WW_PROMPT_SYNC_DIET`) | `rt.sync_diet` is read once per chunk and cleared after it | Cleared after every slice, so the decode round never sees it. A resumed slice takes the first slice's value from the cursor (a runtime flip applies from the next chunk). Counted once per chunk |
| Sync diet: per-layer pool fences | Returns are reused after the GPU passed the fence | The cursor's buffers are owned, never returned while paused. The decode round's own returns are fenced as before |
| Sync diet: staged uploads | Readers are ordered on the legacy stream | The decode round and the next slice use the same legacy stream |
| Sync diet: peer-index mirror | Keyed by session; a different session re-copies | Identical keys are copied again; no arithmetic change |
| Fused chain F3 (`WW_PROMPT_FUSE_CHAIN`) | The `wo_b` deferral guard and the deferred BF16 finish live within one layer | The finish is flushed and `retired_shared` released at the layer's end, before the pause. The prepared next-layer input is carried by the cursor |
| Route read-back by SM stores (`WW_ROUTE_READ_SM`) | The read-back completes inside the MoE call | Nothing crosses a layer. The decode round uses the copy-engine path (`target_prefill` off) |
| Hot before cold (`WW_HOT_BEFORE_COLD`) | Slots taken for a group stay unevictable until its kernels are issued | Per group, inside one layer; already true for whole chunks followed by a decode round |
| Vision routing mask (`Runtime::image_rows`) | Set for the chunk, cleared after it | Image chunks never pause |
| Transient floor | Kept once per chunk | Once at the first slice |
| Async prefix stores (`WW_PREFIX_STORE_ASYNC=1`, production) | No store copy crosses a step boundary | The copies issued at the chunk's start are finished at its first pause (a request cancelled between steps drops its cache) |

The GPU test's third arm runs the interleave with all four levers on against the plain off arm.

## 5. Fallback rate: the rule changes

| Rule | Session F (916c417c) | This branch |
|---|---|---|
| Delay cap | Per prompt (250 ms summed over its chunks) | **Per chunk**: each chunk gets the full budget, so the cap bounds the relative TTFT cost of a chunk |
| Other prompts | Any second prompt in the step: both whole | **Paused-rows budget**: several prompts may slice in one step while the paused chunks together hold at most one full chunk's rows (one chunk's activations, as a whole-chunk step holds). A paused chunk keeps its slices |
| Counters | `chunks`, `fallback_whole_chunks`, `fallback_delay_cap` | `eligible_chunks` (the denominator), `fallback_whole_chunks` (from the start), `fallback_finished_early`, by reason (`_delay_cap`, `_other_prompt`, `_path`) |

The fallback rate is now `fallback_whole_chunks / eligible_chunks`
([API.md](../../API.md), `prefill_interleave`). On session F's settings the fake engine pauses every eligible chunk
(test `a_full_chunk_pauses_until_its_own_cap_at_rows_1024`). Two turn tails slice in the same steps
(`two_short_prompts_slice_in_the_same_step`).

## 6. Expected effect (model, not measured)

The interleave is a time-share: each paused millisecond advances every decoder and delays one prompt. Model of
[the 2026-12-10 note §4](prefill-interleave-decode-priority-2026-12-10.md#4-expected-effect-from-the-measured-numbers):
gain per client ≈ 1.2 × s × (rise of the decode share of the overlap time).

Inputs for production's schedule (turn steps on):

| Input | Value | Source |
|---|---|---|
| Turn tail per request | ~2.6k rows, ~0.57 s | [turn-TTFT note](turn-ttft-sub-grid-2026-12-11.md), C3 gap note §6 |
| Others prefilling during a client's decode (s) | ~4 % with turn steps (7.2 % without) | C3 gap note |
| Decode round at C3 (t) | ~25 ms | session D, session F |

| ROWS (slices of a 2.6k tail) | Extra TTFT per tail | Decode share of overlap | Gain per client (s = 4 %) |
|---|---:|---:|---:|
| off (1) | 0 | 4 % | — |
| 4096 (1: never sliced) | 0 | 4 % | 0 |
| 1024 (3) | +50 ms (+9 %) | 12 % | ~+0.4 % |
| 512 (6) | +125 ms (+22 %) | 18 % | ~+0.7 % |
| cold first turns (12,288-row chunks, ROWS 1024, cap 250 ms) | +250 ms (+28 %) | 24 % | larger share on cold turns only |

Reading:

- **The +3–6 % (session D estimate) is not reachable by a time-share within a 30 % TTFT bound.** It would need decode
  at near full speed during a prefill. The modelled gain is +0.5–1.5 % per client, inside the ±8 % noise band of two
  samples. The bracket therefore reads the mechanism (counters, the overlap share, per-class TTFT) next to the means.
- **What closes the 25 % instead:** decode rows riding in the prompt chunk's forward, as vLLM's chunked prefill does
  (the expert weights are read once for both). That changes the row count of every row-count-dependent kernel, so the
  prompt's arithmetic would depend on concurrency. It needs row-invariant prompt kernels first. Recorded as the
  reopen direction, not built.
- **At C3 the trade is positive in client time** (two decoders advance per paused millisecond, one prompt waits). In
  a closed loop the prompt's delay adds to that client's wall time; the plan measures user-turn TTFT for that reason.

## 7. Tests (CPU)

- `src/prefill_interleave_tests.rs`: parsers, pause points, a fake engine of `step_batch` (chunk ends equal the cold
  split, the same tokens on and off, runtime flips never repeat or skip a layer), the per-chunk cap, the paused-rows
  budget, two prompts in one step, path fallbacks.
- `src/runtime_flags/tests.rs`: the three flags switch at runtime, reset to the boot values and refuse bad values.
- GPU (pending): `batch::tests::cuda_prefill_interleave_matches` (§3).
- Not a prompt-numerics flag: it moves when layers run, never which kernels or rows (`PROMPT_PATH_EPOCH` unchanged).

## 8. Files

| File | Change |
|---|---|
| `src/prefill_interleave.rs`, `src/prefill_interleave_tests.rs` | Policy, counters, CPU tests (ported; per-chunk cap, budget, new counters) |
| `src/batch.rs` | `LayerCursor`, `Slice`, `forward_prefill_slice`, the resumable loop in `forward_layers_body`, the GPU test |
| `src/model.rs` | `InterleaveRun`, `prefill_step_interleaved`, `prefill_slice`, the step context and budget tally, housekeeping, suspension, prefix-share guards |
| `src/runtime_flags.rs` (+ tests), `src/env_registry.rs`, `src/api.rs`, `API.md` | Three runtime flags, `/metrics prefill_interleave` |
| `tools/configuration.toml`, `CONFIGURATION.md`, `benchmarks/harness/gen_override.py`, `override.yml` | Flag metadata, harness pass-through |
| `tools/test_gpu.sh` | The GPU test's invocation |
