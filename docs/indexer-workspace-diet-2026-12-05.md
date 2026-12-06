# Indexer selection workspace diet (`DS4_INDEX_CHUNK`, 2026-12-05)

Experiment E5 of [the vLLM-gap plan](vllm-gap-experiments-2026-12-05.md). Branch
`experiment/indexer-workspace-diet`, cut from `experiment/decode-arena-v2` (`e788ef0`) so the arena's per-class
accounting (`classes[indexer]`) can measure the change. **Status: built and unit-tested on the CPU only.
Nothing here has run on a GPU, and nothing here is a performance claim.** Default off: with `DS4_INDEX_CHUNK`
unset or `0`, every code path is unchanged.

Line numbers are this branch's.

## Correction to the plan's shapes

The plan wrote W = context/4. The decode indexer scans three widths (`source`, `attention.rs:1791`):

| Layers | Ratio | Width W at a 404k context | Rows per native call (full scan) |
|---|---:|---:|---|
| 2, 8, 14 (owners of their compressed groups) | 2 | **≈ 202k** | `min(r, 2,097,152 / W)` = up to **10** |
| 20 (owner, plus candidate blocks for 21–39) | 1 | **≈ 404k** | up to **5** (a 7-row session takes two calls) |
| 24, 28, 32, 36 | 1 | 16,384 (filtered to the 2,048 blocks layer 20 chose) | up to 128 |

r is one session's rows in the step (about 7 at six streams, up to ~14 with deep drafts). The 46.4 MiB figure in
the arena-v2 accounting is the 2,097,152-position cap × 24 bytes: a full call at layers 2/8/14 with ≥ 10 rows, or
any layer-20 call.

## The decode sequence per indexed layer

Production decode flags: `DS4_GPU_INDEX=1`, `DS4_DECODE_INDEX_MMA=1` (score mode 2), `DS4_PACKED_INDEX=1`,
`DS4_BATCH_TOPK=1`, `DS4_PREFILL_SAMPLED_TOPK=1`. Note that `prompt_sampled_topk`
(`attention_index.cuh:273`) does not check for prefill: with score mode 2, any call with more than one row and
W ≥ 8,192 takes the sampled path, decode included.

| # | Step (file:line) | Inputs → output | Sizes |
|---|---|---|---|
| 0 | Gate: `index` (`attention.rs:3307`), `select` under `Class::Indexer` (`attention.rs:3437`) | layers 2/8/14/20 and 24/28/32/36 when (pos+batch)/ratio > 512 | |
| 1 | `select` (`attention.rs:1816`): `max_len = (pos+n)/ratio` (`:1829`). At most 512 visible: `ds4_attn_index_ids` only, no scoring (`:1858`, the `<= TOP` branch) | | |
| 2 | Index query `wq_b` (`:1889`), weights `weights_proj` (`:1895`), rotation and quantisation `ds4_attn_transform` (`:1898–1910`) | x, qr → q (r × 32 × 128 fp32), w (r × 32) | r·16 KiB, r·128 B |
| 3 | Key source on this device (`:1928`), then `device_select` (`:1938`, `:2117`) | packed index keys, 132 B per compressed position | persistent, not a transient |
| 4 | Tiling (`:2134–2201`): rows per call `2,097,152 / W`; layers > 20 use the 16,384 filtered width; size the workspace per call (`ds4_attn_scan_bytes`, `:2187`) | | |
| 5 | Workspace `rt.buffer(...)` (`:2209`), one per `device_select` call, dropped at return | `IndexWorkspace::plan` (`attention_index.cuh:309`) | ids 4 + scores 4 + ranks 8 + sorted 8 = **24 B × r × W**, plus offsets and CUB temp |
| 6 | `ds4_attn_index_select` (`attention.cu:1026`) → `select_index_data` (`:877`) | | |
| 6a | `index_ids` (`attention.cu:889`, kernel `attention_index.cuh:10`) | global id, or -1 at or beyond the row's causal limit `(pos+t+1)/ratio` | r × W int32 |
| 6b | Score: `launch_index_scores` (`attention.cu:895`, `attention_score.cuh:252`): mode 2 = `score_mma_keys` (BF16 MMA), mode 1 = `score_packed_keys`, mode 0 = `score_keys` | keys, q, w, ids → **r × W fp32 scores**; masked = -inf | r × W × 4 |
| 6c | Top-512, sampled path (`attention.cu:909`, `sampled_selection` `attention_index.cuh:233`): `sample_threshold<8>` (W ≥ 131,072) + `merge_thresholds`, `collect_above_threshold` (keys ≥ threshold, ≤ 2,048 per row), `finish_compact_top` (sorts 2,048, keeps 512), `materialize_rescue_ranks` and the `select_tile<Rescue>` cascade (exact 4,096-key tiles; no-ops unless a row's count missed [512, 2,048]) | scores, ids → `sorted[0..512)` per row | ranks/sorted r × W × 8 each |
| 6c′ | Top-512, one row (or score mode < 2): `rank_positions` (`attention.cu:916`) then `wide_index_sort` → `cub::DeviceTopK::MaxKeys` per row on `ds_stream()` (`attention_index.cuh:295`); narrower: segmented radix sort, or `tiled_selection` with `DS4_BATCH_TOPK=1` | | CUB temp |
| 6d | `chronological_ids<512>` (`attention.cu:920`) | best 512 keys → ascending positions, -1 for masked | r × 512 int32 picks (persistent `state.picks`) |
| 6e | Layer 20 only: `rank_blocks` (`attention.cu:924`, kernel `:29`): per 8-position block the score peak, +inf for the block holding the causal limit; select the best 2,048 blocks (`select(count, 2048)`, DeviceTopK at W/8 ≈ 50k) and `chronological_ids<2048>` (`:927`) | | rank/sorted reused, r × W/8 × 8 |

Scoring of filtered layers (24–36) gathers keys through the 2,048 chosen blocks (`index_ids` with `blocks`).

**Which buffers are transient, and how long.** All of 6a–6e live in the step-5 workspace, from the start to the
end of one `device_select` call (one session, one layer). The arena-v2 accounting showed that the **sum** per
404k step is 1.2–2.0 GiB; under arena v2 only the **live** call matters, so the per-device live peak is the
largest single call: ≈ **46.2 MiB** (layer 20, 5 rows; or layers 2/8/14 with ≥ 10 rows). Picks, candidate
blocks, index keys and q/w are outside the workspace.

**The tie rule.** `index_order` (`attention_index.cuh:3`) packs a 64-bit key: the high half is the score's bits
mapped to Rust's `f32::total_cmp` order (sign flips all bits of negatives, sets the sign of positives, so
-0 < +0 and NaNs sort by bits), the low half is `~id`. Larger keys win; equal scores therefore prefer the
**earlier position**. Masked positions are key 0, which no real key equals (the low half is never 0). The CPU
reference `best` (`attention.rs:1745`) uses the same order. Because every real key in a row is unique, "the best
512 keys" is a set; the order the selector returns them in is irrelevant, since `chronological_ids` sorts the
set by position.

## Options

| Option | Workspace per call | Exact? | Kernel time |
|---|---|---|---|
| (a) Chunk the W axis: score a chunk, keep its best 512 with global ids, merge-select | r × (C × 4 + per-chunk selection) instead of r × W × 24 | Yes (argument below) | More launches per call; see estimates |
| (b) Fuse score + threshold filter, materialise only keys above a running k-th value | r × (threshold list) | Only with a fallback that can rescan: a threshold chosen before the scan can over- or undershoot, and an undershoot needs keys that were not kept. Not proven exact without rescoring; rejected as specified. The chosen design uses the exact half of this idea (below) | |
| (c) One workspace reused across the layer's sessions | unchanged per call | Yes | none |

(c) gives nothing under arena v2: v2 already reuses the bytes of the previous session's workspace inside the
step, so the live peak is one call either way.

**Chosen: (a), with an exact running threshold inside the merge.** A literal (a) that sorts every chunk into a
top-512 costs one 4,096-key block sort per tile per chunk (~15–20 µs each, serialised chunk after chunk; the
attention-topk report measured 29.7 µs for 8 × 16,384 keys). At 202k and 32k chunks that is 7 sequential
sorts, about 3× the current sampled path. The implemented version sorts only the **first** chunk; every later
chunk is a streaming filter against an exact threshold:

1. Chunks are equal, multiples of 8 positions (whole candidate blocks): `span = roundup8(ceil(W / ceil(W/C)))`
   (`chunk_span`, `attention_index.cuh:352`). They run **newest first**: decode attention favours recent
   positions, so the first chunk usually sets a high threshold. Order does not affect the result.
2. Per chunk: score it with the unchanged scorers into an r × span buffer (`launch_index_scores` with the key
   pointer advanced by `offset × 132` and no ID array; `policy_width = W` keeps the same packed-scorer variant
   as the full scan).
3. First chunk: `chunk_seed` keeps the best 512 of every 4,096-key tile in the row's list (zero-padded), then
   `chunk_compact<false>` keeps the best 512 of the list and records the 512th key as the row's threshold θ
   (0 while fewer than 512 positions are visible).
4. Every later chunk: `chunk_compact<true>` (only rows whose list exceeds 4,096 keys, so a whole chunk still
   fits), then `chunk_collect` appends every key **> θ**.
5. End: `chunk_compact<false>` (best 512 at the head of the list), `chronological_ids<512>` on the list.
6. Layer 20: `chunk_rank_blocks` writes each chunk's block ranks into a full r × W/8 rank array (the ranks are
   only 8 bytes per 8 positions), and the unchanged candidate-block selection and `chronological_ids<2048>`
   run on it after the last chunk.

### Exactness argument

Let K be the multiset of a row's keys over all W positions (masked = 0) and G its best 512 (the full scan's
output before `chronological_ids`).

- **Scores.** For every visible position the chunked call computes the same bits: the scorers compute each
  position independently (one MMA row per key, the packed scorer's halves round independently; the existing
  `cuda_index_packed_scores_match_scalar_bits` checks layout independence), read the same key bytes at
  `offset + slot`, and use the same query and weights. Positions at or past a row's causal limit are scored
  (their key rows exist: the step's compressed rows are appended before `select`, `attention.rs:3423`, and the
  full scan reads keys up to the last row's limit = W) but get key 0 in `chunk_rank`, as the full scan's -1 IDs
  do in `rank_positions`. So the chunked call sees exactly the keys K.
- **Invariant.** After every compaction the list holds the best 512 keys of the chunks processed so far, and θ
  is the 512th of them. Every processed key not in the list is beaten by ≥ 512 processed keys, so it is not in
  G. `chunk_collect` drops only keys ≤ θ; keys are unique, so such a key is beaten by the 512 list keys ≥ θ and
  is not in G. Hence the list always contains every key of G seen so far, and the final compaction returns G
  (keys unique, zeros pad when fewer than 512 positions are visible, as in the full scan).
- **Capacity.** The list holds `span + 4,096` keys: after the seed it holds `ceil(count/4,096) × 512 ≤ span/8 +
  512`; before a collect the gated compaction leaves ≤ 4,096; a collect appends ≤ span. Nothing is ever
  dropped (the write guard in `chunk_collect` cannot trigger).
- **Compaction.** `chunk_compact` keeps the best 512 of each 4,096-key slice in place (slice s writes
  [512 s, 512 s + 512), which only slices ≤ s have read; CUB's internal barriers order slice 0's reads before
  its writes), repeats until ≤ 4,096 keys remain, then takes the best 512. The best 512 of a union is the best
  512 of the per-slice best 512s.
- **Ties.** Encoded in the key (score bits then earlier position), so every stage applies the same rule, and
  `chronological_ids` is shared with the full scan.
- **Grouping.** With chunking, one call covers all of a session's dense rows (`whole`, `attention.rs:2153`)
  instead of splitting layer 20 at 5 rows. A row's winners do not depend on its call: a wider call only adds
  masked positions (key 0) after its causal limit.
- **Candidate blocks.** Chunk boundaries are multiples of 8, so every 8-position block is in one chunk;
  `chunk_rank_blocks` computes the same peak over the same scores in the same order, the same +inf boundary
  rule, at the same global block index, and the block selection is the full scan's.

Scope: decode only (`!target_prefill`), dense rows (no candidate input), no peer split, score modes 0–2, and
W > C (`chunked_index_scan`, `attention.rs:2100`). Filtered layers (16,384 wide) and prompts are unchanged.

### Workspace (per call; bytes include the 256-byte slice alignment)

Per row: `span × 4` (scores) + `(span + 4,096) × 8` (list) + 12; at layer 20 plus `2 × W` (block ranks and
their sorted copy) and CUB temp for the block selection.

| Call (404k) | Full scan | C = 16,384 | C = 32,768 | C = 65,536 |
|---|---:|---:|---:|---:|
| Layers 2/8/14, r = 7 (W 202k) | 32.4 MiB | 1.46 MiB (13 chunks) | 2.53 MiB (7) | 4.27 MiB (4) |
| Layers 2/8/14, r = 10 | 46.2 MiB | 2.09 MiB | 3.62 MiB | 6.09 MiB |
| Layer 20, r = 7 (W 404k) | 46.2 MiB (two calls, 5 + 2 rows) | 6.91 MiB (one call, 25 chunks) | 8.10 MiB (13) | 10.24 MiB (7) |
| Layers 24–36, r = 7 (unchanged) | 2.6 MiB | 2.6 MiB | 2.6 MiB | 2.6 MiB |

**Estimated live peak per step** (owner GPU, the one doing attention; the peer is unaffected): the largest
call falls from ≈ 46.2 MiB to ≈ 7–8 MiB at C = 16–32k (≈ −38 MiB; layer 20's block ranks are now the largest
item). Under arena v2 that is what `classes[indexer].max_step_live_bytes` should show; whether
`arena_v2_high_water` falls by a whole 64 MiB growth step depends on what else is live at that moment (the
arena-v2 estimate was 64–128 MiB on the attention GPU, of which this workspace was 46 MiB).
**Allocation volume per step** (six sessions, r ≈ 7): ≈ 0.92 GiB → ≈ 0.13–0.16 GiB.

### Kernel-time estimate (not measured)

Per call, production path, r ≈ 7. Assumptions: a small dependent kernel costs 2–4 µs on the stream; a
one-block-per-row sort of 4,096 64-bit keys ~12–15 µs; a tile pass over ≤ 8 tiles × r rows ~15–20 µs.

| | Full scan today | Chunked, C = 32k | Chunked, C = 16k |
|---|---|---|---|
| Layers 2/8/14 (W 202k): launches | 11 (ids, score, sample×2, collect, finish, materialise, rescue×3, chronological) | 23 (seed: score, seed, compact; 6 × (gated compact, score, collect); compact, chronological) | 41 |
| Selection + launch overhead | ~50 µs | ~85 µs (**+35**) | ~125 µs (**+75**) |
| Layer 20 (W 404k), per session | 2 calls, ~125 µs | 1 call, 13 chunks (+ `chunk_rank_blocks` each), ~160 µs (**+35**) | 25 chunks, ~280 µs (**+155**) |
| Per step (6 sessions) | | **≈ +0.8 ms** | **≈ +2.3 ms** |

Effects in the other direction, all small: no ID array (8 bytes per position and row written and read twice),
no rank materialisation, chunk scores re-read from L2 rather than DRAM (the RTX PRO 6000's L2 is large enough
that today's 32 MiB working set already mostly hits), and one layer-20 call instead of two. Scoring itself does
the same work, plus up to one partial wave per chunk (~1–2 µs per extra chunk on ~800-block launches).

So the estimate says **C = 16k should fail the +0.5 ms gate, and C = 32k is borderline-to-failing**; the memory
gain is real either way. Larger chunks trade launches for memory but make the seed's compaction loop slower
above 32k (8,192 seed keys → three in-block sorts). The A/B decides; the plan below includes a 65,536 arm.

If the time gate fails, two cheaper follow-ups remain (not implemented):

- **Fuse per-chunk launches**: fold `chunk_rank_blocks` into `chunk_collect` (layer 20) and the gated
  compaction into the next chunk's collect prologue would remove ~2 launches per chunk.
- **Slim full-width scan (no chunks)**: keep one r × W fp32 score buffer, compute IDs from the position in the
  sampled path's `PositionRanks` (dense rows need no ID array) and let the rescue cascade read scores directly
  instead of materialising ranks. About 5–6 bytes per position instead of 24 (≈ 46 → ≈ 11 MiB per call) with
  the same or fewer launches.

## Implementation

- `native/attention_index.cuh`: `chunk_span`, `chunk_rank`, `chunk_seed`, `chunk_compact<Gated>`,
  `chunk_collect`, `chunk_rank_blocks`, `ChunkWorkspace` (from `:339`). Existing kernels untouched.
- `native/attention_score.cuh:252`: `launch_index_scores` takes an optional `policy_width` (default: the
  launch width, so every existing call is unchanged) that picks the packed scorer's lane variant.
- `native/attention.cu`: `ds4_attn_chunk_bytes` (`:933`) and `ds4_attn_index_select_chunked` (`:944`); score
  modes ≥ 3 and chunks < 4,096 are rejected.
- `src/attention.rs`: `index_chunk` (`DS4_INDEX_CHUNK`, clamped to [4,096, 2^24] and rounded up to 8;
  `:2076`), `chunked_index_scan` (scope, `:2100`); `device_select` sizes and calls the chunked scan and puts all
  dense rows in one call when it applies (`:2153`, `:2179`, `:2260`).
- `src/attention_chunk_tests.rs` (included in `attention::tests`):
  - `index_chunk_model_matches_exact_selection`: a CPU model of the native steps (newest-first chunks, seed
    tiles, gated in-place compaction, `> θ` collection, list capacity assertion, final compaction,
    `chronological_ids`) against a direct exact top-512 and against `best`. 22 widths from 1 to 600,000,
    chunks 4k–64k, 2–6 seeds, 7 score styles (few-level ties, ±0, NaN/±inf, rising and falling with position,
    and two styles that put the 512th winner among equal scores so that only the position decides it),
    four causal limits per row (full, -5, half, 300 → -1 padding): 19,488 cases. Mutation checks during
    development: using the 511th key as θ, or ignoring the position in the key, fails it.
  - `index_chunk_block_ranks_match_full_row`, `index_chunk_spans_cover_rows_in_whole_blocks`,
    `index_chunk_option_and_scope`, `index_chunk_workspace_is_bounded_by_the_chunk`.
  - `cuda_index_chunked_matches_full_scan` (`#[ignore]`, model-free): 404k random index keys (a third are
    copies of five shared keys, so many scores tie exactly; every eleventh is zero), score modes 0/1/2,
    (W, r, ratio) from (4,097, 3, 1) to (404,010, 7, 1) with candidate blocks above 16,384, chunks
    4,096/16,384/32,768; picks and blocks must equal the full scan's bit for bit. Workspaces start as `0xa5`
    garbage.

Build and test evidence (CPU only, this branch):

```bash
cd /tmp/ds4-indexer-diet
nice -n 19 env CARGO_BUILD_JOBS=6 CUDA_HOME=/usr/local/cuda DS4_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff \
  cargo build --release --locked --features recipe-prefill,flashinfer-prefill          # ok, no new warnings
... cargo test --release --locked --features recipe-prefill,flashinfer-prefill --no-run   # ok
CUDA_VISIBLE_DEVICES= ... cargo test --release --locked --features recipe-prefill,flashinfer-prefill -- --skip cuda
# test result: ok. 173 passed; 0 failed; 22 ignored
git diff --check                                                                       # clean
```

`nvcc` on `native/attention.cu` reports only the pre-existing unused-function warnings (`rope_row`, `qload`,
`ostore`).

## GPU validation plan

For the agent that owns GPUs 1 and 2. Nothing was run on a GPU for this change.

**0. Identity test first (model-free, one GPU, minutes).** Run it with the production selector flags and
without, since the full scan's dispatch (sampled, tiled, DeviceTopK) depends on them:

```bash
cd /tmp/ds4-indexer-diet
for env in "DS4_PREFILL_SAMPLED_TOPK=1 DS4_BATCH_TOPK=1" "DS4_PREFILL_SAMPLED_TOPK=0 DS4_BATCH_TOPK=0"; do
  env $env DS4_TEST_DEVICE=0 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
    nice -n 19 env CUDA_HOME=/usr/local/cuda DS4_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff \
    cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
    cuda_index_chunked_matches_full_scan -- --ignored --nocapture
done
```

Also rerun the existing `cuda_index` tests once (they cover the unchanged full scan and the
`policy_width` default). Stop on any difference.

**1. A/B/A on the 404k coding fixture** (`arm.sh native-coding`, setup as in
[decode-arena-v2](decode-arena-v2-2026-12-05.md#gpu-validation-plan): `production.env`, `NO_RESTORE=1`, the same
image and session for all arms, `gen_override.py` passing `DS4_INDEX_CHUNK` through).

- Arms, all with `DS4_DECODE_ARENA=2 DS4_STEP_TIMING=1`:
  - A1: `DS4_INDEX_CHUNK=0`;
  - B16: `DS4_INDEX_CHUNK=16384`;
  - B32: `DS4_INDEX_CHUNK=32768`;
  - A2: `DS4_INDEX_CHUNK=0`;
  - optional B64: `DS4_INDEX_CHUNK=65536` if B32 passes identity but misses the time gate.
- Workload: cold prime (`six_streams.py --seed 26611502719397 --input 404000 --output 128`), `long_decode.py
  --clients 6 --output 768 --rounds 6` on the gap report's histories, then 25k C6 (`decode.sh`, `CLIENTS=6`) on
  the same boot.
- Snapshot `/metrics` (`decode_arena_v2`, per device and per class) after the prime, after the coding waves and
  at the end.

**Gates.**

| Gate | Pass |
|---|---|
| Bit identity | Every `rows[*].sha256` of B16 and B32 equals A1 and A2 (coding and 25k). A difference is a bug, not noise: stop and rerun step 0 at the failing shape |
| Indexer memory | `classes[indexer].max_step_live_bytes` on the attention GPU lower than A by ≈ 35–40 MiB (expected ≈ 8–15 MiB including q/w); `arena_v2_high_water` on that GPU lower or equal |
| Indexer kernel time | One light nsys (`nsys-light.yml`) per arm on two coding waves: sum of `index`/`chunk_*`/`select_tile`/`sample_threshold`/`collect_*`/`finish_compact_top`/`chronological_ids`/scorer kernel time per step not worse than A by more than **+0.5 ms** |
| Coding speed | Median upstream tok/s and `step-timing` forward ms reported against the mean of A1/A2; reject on a regression beyond the control spread |
| 25k C6 | Within **3 %** of the controls' mean. At 25k only layer 20 (W ≈ 25k) is chunked, and only by B16 (two chunks); B32 leaves 25k unchanged, so this mostly checks for collateral effects |
| 400k needles | 5/5 on the winning arm |
| Faults | Xid count unchanged, no CUDA error |

**Decision.** Adopt the smallest chunk that passes every gate. If identity passes but every arm misses the
time gate, keep the flag off and take one of the follow-ups above (launch fusion or the slim full-width scan),
re-measuring the same gates.
