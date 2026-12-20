<!-- status: superseded
conclusion: Lever 1 of the multi-session note, built default-off (WW_PREFILL_INTERLEAVE, runtime-switchable): a prompt chunk that runs beside a decoding session is cut into layer slices, one per scheduler step, with a decode round between two slices. Rows are never split (a row split changes matrix shapes, round 55, and would depend on concurrency), so chunk-end row splits, snapshots and greedy outputs are unchanged by construction. The measured cost model gives far less than the note's +3-6 %: about +0.3 % per overlapped C3 client at ROWS 4096 and +1.5 % at ROWS 1024 (prompt TTFT +5 % / +28 % per full chunk); only high-overlap mixes reach +4 %. CPU-built and tested; GPU identity test and bracket pending.
link: interleave-revival-2026-12-19.md
-->
# Decode-priority prefill interleave (`WW_PREFILL_INTERLEAVE`, 2026-12-10)

> Record copied to main 2026-12-20; code and raw data stay on branch `experiment/interleave-revival` (not merged).

> **Record (2026-12-19).** Copied unchanged from branch `perf/prefill-interleave` (916c417c), where it was written; it
> was never merged. Session F measured the lever and parked it
> ([session F, C](../../benchmarks/reports/session-f-20261210.md#c-decode-priority-prefill-interleave-measurement-only)).
> Superseded by the [interleave revival](interleave-revival-2026-12-19.md): the port onto `candidate/prefill-round2`,
> the located hash difference, the fixed GPU test runner and the per-chunk delay cap. The branch's plan
> (`benchmarks/harness/plans/prefill-interleave-bracket.md`) stays on that branch.

Branch `perf/prefill-interleave` from `main` `aa5341da`. Lever 1 of the
[multi-session note](multi-session-50k-2026-12-10.md) (rank 1 in
[session D §3.7](../../benchmarks/reports/session-d-20261210.md#37-ranked-verdict-on-the-notes-levers)).
**CPU work only: built and unit-tested on the CPU; nothing here has run on a GPU.** Rank 2 (cross-home batched drafting)
is not in scope.

## 0. Summary

- **Mechanism:** a prompt chunk is cut into slices **along its layers**, never its rows.
  - The slicing applies when at least one session decodes and this chunk is the step's only prompt chunk.
  - Each scheduler step runs layers `[a, b)` of the chunk, parks the loop state on the session, and runs the decode
    round.
  - The next step resumes at layer `b`.
- **Identity:** the rows of every step, the kernels and their order per layer are what cold prefill runs. Only the
  wall-clock gap between two layers of a chunk changes.
  - Chunk-end row splits, stored snapshots and greedy outputs are unchanged by construction (§3).
  - A row split (12,288 → 3 × 4,096) is **dead**: it changes the shapes every row-count-dependent choice is made from
    (round 55), and it would do so only when another session happens to decode.
- **Flags:** all three are runtime-switchable through `/admin/flags` (§2.4).

  | Flag | Default | Meaning |
  |---|---|---|
  | `WW_PREFILL_INTERLEAVE` | `0` | On/off |
  | `WW_PREFILL_INTERLEAVE_ROWS` | `4096` | Row-equivalent work per slice: `ceil(n / ROWS)` slices per chunk; must divide the chunk |
  | `WW_PREFILL_INTERLEAVE_MAX_DELAY_MS` | `250` | Cap on one prompt's time spent paused; whole chunks after it |

- **Expected effect: smaller than the note's +3–6 %.** The lever is a time-share (§4).
  - Each paused millisecond advances every decoder by one millisecond and delays the prompt by one.
  - On session D's planning set (6 % prefill overlap on clients 0/1 at C3) the cost model gives about **+0.3 % per
    overlapped client** at ROWS 4096 and **+1.5 %** at ROWS 1024.
  - The prompt pays about **+5 %** (ROWS 4096) and **+28 %** (ROWS 1024) per full chunk in TTFT.
  - Only mixes with ~18 % overlap (session B's prefill-overlapped C3 bin) reach about +4 %.
  - The C3 ≥ 60 % bar is not reachable by this lever alone.
- **Tests:** 12 new CPU tests, plus a GPU A/B/A identity test (`cuda_prefill_interleave_matches`, ignored).
  - The CPU tests cover a fake engine that mirrors `step_batch`, the parsers, the pause points, the runtime switch and
    the rejected row split.
  - The GPU test compares prompt tokens, decoder tokens, and the KV and DSpark snapshots at every checkpoint, with the
    flag off, on and off.

## 1. What a step does today (code facts)

| Question | Answer | Where |
|---|---|---|
| Is prefill merged into the decode forward? | No. `step_batch` runs each prefilling session's chunk as its own forward (`prefill_step` → `forward_prefill` → one `forward_layers` pass), in slot order, **then** the decode group (draft, one `forward_batch` over all decoding sessions, commit). A mixed step is "whole chunk, then one decode round". | `src/model.rs` `step_batch`, `prefill_run`; `src/batch.rs` |
| Chunk size | `--chunk-size` (`WW_PREFILL_CHUNK`, production 12,288) through `prefill_rows(pos, len, chunk, next_checkpoint)` in `prefill_prepare`: a step ends at the next chunk multiple or checkpoint | `src/model.rs` |
| Layers a chunk runs on all rows | Bounded replay (production): layers 0–20 on all rows, then 128 rows (or none) for 21–39 | `forward_layers`, `FIRST_LOCAL_DECODER = 21` |
| Head-parallel prompt attention | Off in any step with a decoder (`decoders_active`), unless `WW_HEAD_PARALLEL_MIXED` | `src/attention.rs` |
| `WW_IDLE_TOOL_PREFILL*` | A separate path (`idle_tool_step`, interruptible) that runs only when the scheduler has no work: never beside a decoder; not touched | `src/api/scheduler.rs` |
| `WW_PROMPT_LANES=2` | Pairs two prompts' layers 0–19 on per-lane streams; rejected in r80 | [prompt lanes](prompt-lanes-2026-12-08.md) |
| `WW_PROMPT_ORDER=arrival` | One prompt chunk per step, earliest arrival; opt-in, not default (r80/r81/r82) | [prompt order v2](prompt-order-v2-2026-12-08.md) |
| `WW_PREFIX_PENDING_PIN` | Pins a finished prompt's checkpoints; only with `short=` orders | same |
| `WW_STEP_TIMING` | Splits **decode** steps with ≥ 2 sessions into draft / forward / finish; prompt chunks are not in it | `src/model.rs` `step_timing` |

The measured cost (session D §3.1): clients whose decode overlaps another client's prefill for ~5–6 % of their decode
time lose 6–7 % (≈ 1.2× the share). Decode is nearly stopped while a chunk runs: one round per ~0.9 s chunk instead of
~37–43 rounds per second.

## 2. Mechanism

### 2.1 When a chunk is sliced

Per step, `step_batch` builds a `StepContext` once:

- the flag values;
- `decoders`: sessions that verify in this step;
- `prompts`: prompt chunks this step runs;
- `path_ok`: not the boot warm-up, not `WW_PROMPT_LANES=2`, not `WW_PIPELINE_PREFILL=1`.

A new chunk (`prefill_step_interleaved`) is prepared exactly as `prefill_step` does (same `prefill_prepare`: prefix
store at a checkpoint, rows, replay and observe decisions). It is then sliced only if all of these hold:

- the flag is on;
- `decoders ≥ 1`;
- `path_ok`;
- it is the step's only prompt chunk;
- the prompt has spent less than `MAX_DELAY_MS` paused;
- it has more than `ROWS` rows.

Otherwise it runs whole through today's `prefill_run`. With the flag off and no chunk paused, `step_batch` takes
today's path exactly: the context is `None` and nothing else reads it.

### 2.2 Pause points

`pause_points(n, ROWS, work_layers)` gives `ceil(n / ROWS)` slices (at most `work_layers`). The cuts are at
`i · work_layers / slices`, over the layers that run on all rows: 0–20 under bounded replay or a decoder skip,
otherwise 0–39.

| Chunk rows | ROWS 4096 | ROWS 6144 | ROWS 1024 |
|---:|---|---|---|
| 12,288 (full chunk) | 3 slices, pauses before layers 7, 14 | 2 slices, pause before 10 | 12 slices |
| 5,376 | 2 slices, pause before 10 | whole | 6 slices |
| ≤ ROWS | whole (`Small`, not a fallback) | | |

The points are fixed at the chunk's first slice. A runtime change of `ROWS` applies from the next chunk.

### 2.3 A paused chunk

`forward_layers` became `forward_layers_sliced(..., slice)`. `None` is today's single pass.

- **Pausing.** With a slice, the loop stops at the top of layer `stop`. It joins the hyper-connection side-stream tail
  (`hc_join`) and drains the Engram prefetch worker's remaining results. It then moves every value the loop carries
  across a layer boundary into a `LayerCursor`:
  - `h`, `mix`;
  - the fused residual's prepared attention input;
  - inline Engram rows;
  - DSpark feature rows;
  - the drained Engram results.

  The deferred MoE finish is already flushed at the end of each layer, so nothing of the chunk is in flight on the
  host.
- **Resuming.** Resuming rebinds the layer's device (`rt.layer(next)`), restores the cursor and continues the same
  loop. A resumed slice replays the drained Engram rows through a fresh channel in the original order, so layers 1
  and 14 receive the same rows.
- **Per-chunk decisions are frozen and re-applied for each slice** (`prefill_slice`). A decode round or another
  prompt between two slices cannot change how the chunk's remaining layers run:
  - `prefill_apply`: the expert-cache view, i.e. `prompt_full_path` (the full vs rank-shard expert path, which changes
    outputs: prefix grid §4.3) and `prompt_remaining`;
  - the `decoders_active` gate of head-parallel prompt attention: pinned to the chunk's first slice, and restored
    after the slice;
  - `target_prefill`;
  - the Engram source (prefetch vs inline): fixed by the first slice.
- **Session state.** The cursor lives on the session (`Session::interleave`), so a cancelled request frees it with the
  session.
- **Housekeeping.** While any chunk is paused (a global count, `prefill_interleave::live()`), a prompt counts as in
  progress for the step-start housekeeping, even when its session sits out a step:
  - rank-shard drop;
  - pool trim;
  - prompt-buffer release.
- **Suspension.** `Model::suspend` refuses a session with a paused chunk: its KV is written only for the layers before
  the pause. The scheduler's rotation retries with its usual backoff.
- **Paused chunks always continue.** `WW_PROMPT_ORDER` masks never defer a paused chunk, and `WW_PROMPT_LANES` never
  picks one up.
- **When the rest of a chunk runs whole.** If a paused chunk's next slice finds no decoder, another prompt chunk in the
  step, the cap reached, or the flag off, it runs its remaining layers in that step (`next_stop`).

### 2.4 Switchability: runtime

All decisions are per step at chunk or slice starts. No state's layout depends on the values. A chunk keeps the points
it started with. A chunk paused when the flag turns off finishes its remaining layers in the next step: no layer runs
twice or is skipped (tested). The overrides are read once per step (`prefill_interleave::current`), and
`/admin/flags` changes only land between steps (`runtime_flags::Store::service`).

`ROWS` is validated at runtime against the boot chunk. An explicit boot value that does not divide the chunk fails the
boot. The unset default that does not divide it only disables slicing (boot line).

### 2.5 Observability

- **`/metrics prefill_interleave`** (C):

  | Counter | Meaning |
  |---|---|
  | `rounds` | Steps that issued a slice beside a decoder |
  | `chunks` | Chunks that paused at least once |
  | `subchunks` | Slices of those chunks |
  | `yielded_decode_steps` | Decode rounds run while a chunk was paused |
  | `fallback_whole_chunks` | Chunks that ran or finished whole although a decoder was waiting |
  | `fallback_delay_cap` | The delay-cap subset of `fallback_whole_chunks` |
  | `delay_ms` | Wall time prompts spent paused |

- **Request log line.** The request's `prefill tokens=` line gains
  ` interleave_slices= yields= delay_ms= fallback_chunks=` when the prompt took part. It is unchanged otherwise.
- **`WW_PREFILL_TIMING=1`.** It prints one `prefill-timing` line per slice (`slice=i/N layers=a..b`). Phase counters
  are reset before each slice, so decode rounds do not leak into them.

## 3. Identity argument

**Claim:** with the flag on, every session commits the same greedy tokens, and every prefix snapshot has the same
content, as with the flag off.

1. **Row splits are unchanged.** A chunk's rows come from `prefill_prepare` (`prefill_rows` with the session's
   checkpoints), which the flag does not touch.
   - Every step still covers exactly `[pos, pos + n)` with today's `n`.
   - Cold prefill therefore still ends a step at every chunk multiple up to `last_compute`.
   - The [prefix grid identity argument](prefix-grid-2026-12-09.md#4-the-identity-argument) (§4.1–4.4) holds verbatim:
     restore points are cold step ends, and resuming there replays the cold split.
   - Tests: `chunk_ends_match_the_whole_chunk_split` (prompts 10,000 / 30,000 / 61,441 / 98,304, chunk 12,288,
     ROWS 4,096 / 6,144, one or two decoders, on vs off vs the cold split); `flag_on_commits_the_same_tokens`.
2. **A sliced chunk runs the same arithmetic as a whole one.** Per layer it runs the same kernels on the same rows with
   the same inputs:
   - The cursor carries exactly the loop's cross-layer values (§2.3).
   - Every row-count-dependent choice (compressor projections, MXFP8 tile and cuBLASLt plan, MoE split-K, prompt
     indexer tiles) is made from the step's row count, which is unchanged.
   - The per-chunk decisions that read global state (expert path, head-parallel gate, Engram source) are frozen at the
     first slice and re-applied for each slice.
   - Tests: `a_runtime_flip_never_repeats_or_skips_a_layer` and the per-chunk layer traces in the fake engine (every
     chunk runs layers 0..40 once, in order).
3. **What a decode round between two slices can touch.**
   - Decode reads and writes only the decoding sessions' KV.
   - The shared per-device objects (MoE kernel scratch, TP-dense staging, dense contexts, peer link, prompt
     descriptors, persistent peer picks) are per-layer working sets: the prompt carries nothing in them across a layer
     boundary.
   - The index picks a selection layer leaves for the following layers live in the session's own `AttentionState`
     (`picks`).
   - Today every mixed step already runs a decode round right after a prompt forward on the same objects. The new case
     differs only in that the prompt continues afterwards.
   - The expert cache's eviction policy reads `decoders_active` and `prompt_remaining`, but a slot is an address: it
     does not change arithmetic.
4. **Decoders are unaffected.** Greedy decode is batch-invariant: client 0 reproduces its C1 hashes at C2 and C3 in
   sessions B and D, with and without prefill overlap. The flag changes only which steps the decoders share.
5. **Why not split rows.** Cutting 12,288 rows into 3 × 4,096 keeps chunk *ends* on the multiples of 12,288, but:
   - the rows inside run in matrix shapes cold prefill never uses;
   - round 55 measured different values for different row counts (BF16 compressor projections in layer 2);
   - the snapshot at 12,288 would come from a different split;
   - the split would depend on whether a decoder happened to be active, so the prefilling client's greedy output would
     depend on concurrency.

   No divisor pattern avoids this: the shapes inside the chunk are what changes. Test:
   `a_row_split_would_end_steps_off_the_cold_split`.

**Residual risk** (the argument does not model it, so the GPU gate is required):

- **Hidden cross-layer state.** A GPU-side singleton that carries prompt state across a layer boundary and that a
  decode round overwrites. None was found by reading `forward_layers`, `moe::lookahead_route` / `prefetch_*` (no-ops
  under `target_prefill`), `copy_hide` (`PeerPicks` is keyed by a selection epoch: a decode selection only forces a
  re-copy) or the expert cache.
- **Check.** The GPU test `cuda_prefill_interleave_matches` compares tokens, KV snapshots and DSpark snapshots at every
  checkpoint (off / on / off), and the bracket compares every request hash.

## 4. Expected effect (from the measured numbers)

**Inputs:**

| Input | Value | Source |
|---|---|---|
| Full chunk at ~50k (layers 0–20 + tail) | T ≈ 0.9 s | r78 profile: 885 ms at 37–73k |
| Decode round beside the prompt, C2 | t ≈ 17 ms (one decoder) | session D §3.2 |
| Decode round beside the prompt, C3 | t ≈ 22–23 ms (two decoders) | session D §3.2 |
| Prefill-overlap share, C3 clients 0/1 (M1) | s ≈ 6 % | session D §3.1 |
| Prefill-overlap share, session B's overlapped C3 bin | s ≈ 18 % | multi-session note §1.2 |
| Cost of the overlap | ≈ 1.2× its share | session D §3.1 |

**Model.** With N slices per full chunk, decoders get N rounds per chunk instead of 1. The prompt waits (N − 1)·t
longer per chunk. The share of the overlap time that becomes decode time rises from t / (T + t) to
N·t / (T + (N − 1)·t). The per-client gain ≈ 1.2 · s · (that rise).

| ROWS (N per full chunk) | Extra TTFT per full chunk (C3) | Decode share of overlap | Gain per overlapped client, s = 6 % | s = 18 % |
|---|---:|---:|---:|---:|
| off (1) | 0 | 2.5 % | — | — |
| 6144 (2) | +23 ms (+2.6 %) | 5.0 % | +0.2 % | +0.5 % |
| **4096 (3), default** | +46 ms (+5.1 %) | 7.3 % | **+0.3 %** | +1.0 % |
| 1024 (12) | +253 ms (+28 %) | 23.9 % | **+1.5 %** | +4.6 % |
| ≤ 585 rows (21, one layer per slice) | +460 ms (+51 %) | 35.5 % | +2.4 % | +7.1 % |

**Reading:**

- **The note's +3–6 % assumed decode could run near full speed during a prefill.** That needs the prompt to give up
  most of its GPU time. Within kill criterion 3 (median TTFT of the prefilling session up ≤ 30 %), the cost model
  allows at most ROWS ≈ 1024: +1.5 % per overlapped client on the planning set (s = 6 %), about +1 % averaged over the
  three C3 clients, and +4–5 % only on high-overlap mixes.
- **The default (4096) is unmeasurable.** Its +0.3 % is far inside the ±8 % noise band; the overlap share alone moved
  clients by ±6 % between session D's two C3 runs. The bracket therefore reads the mechanism from the counters and the
  per-request overlap bins (§ plan), not from whole-run means.
- **The trade in client time is positive only with two or more decoders.** Each paused millisecond advances D decoders
  and delays one prompt: net (D − 1) client-ms. At C2 it is zero-sum: the per-client decode rate rises, and task wall
  time is flat in the model. At C3 it gains.
  - In an agent loop a decoder that finishes earlier starts its tool call earlier, which the model does not credit.
- **Cap.** At C3 rounds, `MAX_DELAY_MS` = 250 allows about 11 pauses per prompt:
  - all of a 40k cold first turn at ROWS 4096 (3 full chunks × 2 pauses; the 3,072-row tail is not sliced);
  - about one chunk at ROWS 1024.

  Agent turns that restore at a chunk multiple usually prefill fewer than 4,096 rows per step and are not sliced at
  ROWS ≥ 4096.
- **The C3 ≥ 60 % bar.** Session D's M1 clients were at 60.2 / 57.6 / 57.8 %. Lever 1 alone does not lift clients 1
  and 2 past 60 % at any setting within the TTFT limit on this fixture; it needs lever 2 as well.

## 5. Risks

| Risk | Size | Bound / check |
|---|---|---|
| TTFT of the prefilling request | (N − 1) × decode round per sliced chunk: +46 ms (ROWS 4096) to +253 ms (ROWS 1024) per full chunk at C3 | `WW_PREFILL_INTERLEAVE_MAX_DELAY_MS` (default 250, summed per prompt, overshoot ≤ one round); per-turn TTFT in the bracket |
| Hidden cross-layer GPU state (§3) | Silent output change | GPU A/B/A test, all hashes in the bracket |
| Activations held through a decode round | `h` (BF16, 4 streams × 4,096 × 12,288 ≈ 0.38 GiB), `mix`, the prepared input (~0.1–0.2 GiB) on the layer's GPU | The decode round's own buffers are small (arena); VRAM floor in the bracket (`warm_bracket` samples it) |
| Expert-cache churn | A decode round between prompt layers can evict experts the next prompt layers use (production prompts run on the full slots, `WW_FULL_TAIL_ROWS=524288`) | `expert_cache.misses` delta per arm |
| Suspension | A request with a paused chunk cannot be swapped out until the chunk completes (scheduler backoff from 1 s). A prefilling session is normally ready, so the pause lasts one decode round | `suspend_failures` in `/metrics` |
| More scheduler steps | N − 1 extra steps per sliced chunk (record, admission, flag service: µs each) | `step_time_ms` |
| C1 | Never sliced (no decoder beside the prompt): the same path as today plus one flag read per step | Guard C1 planning, c1 404k |

## 6. How this differs from the rejected prompt work

| | `WW_PROMPT_LANES=2` (r80, rejected) | `WW_PROMPT_ORDER=arrival[...]` (r80–r82, opt-in) | This lever |
|---|---|---|---|
| What it changes | **Overlaps** two prompts' layers 0–19 on per-lane CUDA streams | Which **prompt** runs a chunk (prompt vs prompt) | **When** a prompt's layers run relative to decode rounds (prompt vs decode) |
| Concurrency on the GPU | Yes: two lanes, needed an implicit-ordering audit and per-lane state (TP staging, peer link, scratch: +3–5 GiB) | No | No: same legacy stream, same order within the chunk; nothing new runs concurrently |
| Why it failed / what it cost | Pair / serial 0.89–0.98, gate 0.85: one host thread issues both lanes, so they barely overlap; checkpoint chunks do not pair | Short requests starved behind a cold 196k prompt (TTFT 2.5 → 12.6 s); early finishers' checkpoints aged out of the RAM tier | Gains nothing from overlap. Its value is pure scheduling, so the host-issue limit that sank the lanes does not apply. The cost is the prompt's TTFT, bounded per prompt by the cap |
| Identity | Per-lane traces equal (passed) | Hashes equal | Same rows and same kernels per layer by construction; GPU gate pending |

Lessons carried over:

- No new streams or per-lane state. Every Xid 31 in that history was a lifetime or cross-GPU-write bug in exactly that
  state.
- A hard per-prompt delay bound instead of an ordering policy that can starve.
- Checkpoint chunks are handled like any other chunk: the prefix store runs in `prefill_prepare` before the first
  slice.

## 7. Files

| File | Change |
|---|---|
| `src/prefill_interleave.rs` | Flags (parse, boot, runtime cells), `pause_points`, `start` / `next_stop`, per-prompt stats and log suffix, `/metrics` counters, live guard |
| `src/prefill_interleave_tests.rs` | 12 CPU tests, including the fake engine |
| `src/batch.rs` | `LayerCursor`, `Slice`, `forward_layers_sliced` (pause and resume), `forward_prefill_slice` (Engram source per slice), GPU test `cuda_prefill_interleave_matches` |
| `src/model.rs` | `Session::interleave` / `interleave_prompt`, `InterleaveRun`, `prefill_step_interleaved`, `prefill_slice`, the `step_batch` context, the mask / lanes / housekeeping hooks, the suspend refusal, the log suffix, the boot validation |
| `src/runtime_flags.rs` (+ tests), `src/env_registry.rs` | Three switchable flags |
| `src/api.rs`, `API.md` | `/metrics prefill_interleave` |
| `tools/configuration.toml`, `CONFIGURATION.md` | Metadata, regenerated |
| `benchmarks/harness/gen_override.py`, `override.yml`, `deploy/profiles/tp2-prefill.yml` | Pass-through (unset = engine defaults) |
| `tools/test_gpu.sh` | How to run the GPU test |
| `benchmarks/harness/plans/prefill-interleave-bracket.md` | The GPU plan |
