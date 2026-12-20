<!-- status: promoted
conclusion: Promoted 2026-12-20 (white-whale:5f06f3b, WW_DEFER_CHECKPOINT_DECODER=1, merged into main; whole request on identical text -0.1 to -1.1 %, token 2 -0.1 to -1.1 %, agent-turn wall flat, re-qualified on the merged image). Measured 2026-12-20 (session request-fixed-cost, branch experiment/request-fixed-cost, not merged). On production (white-whale:2b0892a) the fixed per-request part of a cold prompt is 355-440 ms at 60k (8.9-10.8 % of TTFT) and 523-694 ms at 196k (4.1-5.4 %), against a slope of 60-62 ms per 1k tokens; its largest part is the decoder passes (layers 20-39 on 128 rows) of the full-chunk store-point steps, which only the stored snapshot reads (3 at 60k, 5 at 196k, 60-110 ms each). WW_DEFER_CHECKPOINT_DECODER=1 (runtime, default off) runs them after the first token on a scratch state and patches the held store image: cold TTFT 60k -4.5 / -4.5 %, 196k -2.2 / -2.0 % against both neighbouring controls, 505k -0.4 % (one sample); 60k 15,645 tok/s (vLLM V1 15,446 in cmp-20261220). Identity holds (GPU test with an inline arm, every cold hash, warm re-sends, planning 61da3309f2d4); warm C1 decode flat. Kept as a candidate; not merged.
link: ../../benchmarks/reports/request-fixed-cost-20261220.md
-->
# Request fixed cost of cold prompts (2026-12-20)

> **Correction (2026-12-20, later the same day):** promoted as `white-whale:5f06f3b` after whole-request, agent-turn
> and concurrency checks: part of the first-token gain moves work past it (token 2 −0.1 to −1.1 %), the whole request
> is still 0.1–1.1 % shorter and the agent-turn wall is flat
> ([report §8–§9](../../benchmarks/reports/request-fixed-cost-20261220.md#8-addendum-2026-12-20-1155--1235-pst-is-it-only-moving-work-past-the-first-token)).
> The text below is unchanged.

> **GPU result (2026-12-20, [session report](../../benchmarks/reports/request-fixed-cost-20261220.md)):** the lever is
> shown: 60k −4.5 %, 196k −2.0 to −2.2 % against both controls, identical outputs and snapshots. Kept as a
> candidate, not merged. [Section 4](#4-results-2026-12-20).

Design study for whoever works on cold-prompt TTFT against vLLM. It splits one cold request's TTFT into its per-token
slope and its fixed per-request part, and builds a lever for the largest fixed part.

- Branch: `experiment/request-fixed-cost` (worktree `/home/theo/src/ww-fixed`), from `main` `45d97d28`.
- Plan: [request-fixed-cost](../../benchmarks/harness/plans/request-fixed-cost.md).
- Raw data: [results/agents/request-fixed-cost-20261220/](../../benchmarks/results/agents/request-fixed-cost-20261220/).
- Starting point ([BENCHMARKS.md](../../BENCHMARKS.md), session cmp-20261220): cold TTFT 60k 4.12 s against vLLM V1's
  3.89 s (+5.8 %), 196k 12.85 against 12.87 s, 505k 33.82 against 35.75 s.
- The previous study traced the 60k-only gap to the per-request step structure, from a 2026-12-17 log
  ([prompt-route-host-path note §2](prompt-route-host-path-2026-12-20.md#2-what-makes-60k-different-per-request-steps)).
  Step M measures it on today's production image.

## 1. Measurement (step M)

- Image `white-whale:2b0892a` (production since 10:23), one boot, production settings, the harness pins,
  `WW_PREFILL_TIMING=1 WW_STEP_TIMING=1`, empty private prefix tier, 10:29–10:31 PST, 225 W CPU cap, stock GPU clocks.
- Prompts: warm-up `5000,602047`, then `19000,602041` `62000,602042` `19000,5817` `62000,5818` (session cmp-1214's).
- Not a timed comparison arm: the timing flags add host work per chunk. TTFT 4.05 / 4.01 s at 60k and 12.79 / 12.69 s
  at 196k, within 2 % of the comparison's.
- Parsers: [`request_breakdown.py`](../../benchmarks/results/agents/request-fixed-cost-20261220/analysis/request_breakdown.py)
  (every step), [`fixed_vs_slope.py`](../../benchmarks/results/agents/request-fixed-cost-20261220/analysis/fixed_vs_slope.py)
  (the table below); outputs `analysis/M-breakdown.md`, `analysis/M-fixed-vs-slope.md`.

### 1.1 The steps of one cold prompt

With `WW_PREFILL_BOUNDED_REPLAY=1` a step of more than 128 rows runs layers 0–19 on all its rows. It runs the decoder
layers (20–39) only on its last 128 rows, and only when it ends at a prefix store point or near the prompt's end
(`plan_step`, `skip_replay_chunk` in `src/model.rs`).

| Step (60,050 tokens, seed 602041) | Rows | Decoder | Total ms | Host gap before (ms) |
|---|---:|---|---:|---:|
| `[0, 12288)`, store point 12,288 | 12,288 | yes | 851.6 | — |
| `[12288, 24576)`, store point 24,576 | 12,288 | yes | 803.4 | 1.0 |
| `[24576, 36864)` | 12,288 | no | 739.9 | 10.4 |
| `[36864, 49152)`, store point 49,152 (last full chunk) | 12,288 | yes | 808.9 | 0.0 |
| `[49152, 60032)`, store point 60,032 (last 64-token block) | 10,880 | yes | 731.7 | 16.8 |
| `[60032, 60050)`, the tail | 18 | all 40 layers | 63.0 | 21.5 |

- The engine's own time (`prefill tokens=… seconds=`, from the session's start) is within 1 ms of the steps plus the
  gaps: the session reaches its first chunk in ~1 ms.
- The first token is sampled at the end of the last prompt step; no separate decode step precedes it.

### 1.2 Fixed part and slope (ms)

| Prompt | Seed | TTFT | Outside the engine | First-step extra | Other full decoder steps | Last step extra (rows) | Tail (rows) | Gaps | Fixed | Fixed % | Slope ms per 1k |
|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|
| 60,050 | 602041 | 4,054 | 5 | 112 | 2: 132 | 77 (10,880) | 63 (18) | 50 | 440 | 10.8 | 60.2 |
| 60,165 | 5817 | 4,011 | 6 | 88 | 2: 150 | 71 (11,008) | 36 (5) | 4 | 355 | 8.9 | 60.8 |
| 195,738 | 602042 | 12,788 | 15 | 86 | 4: 250 | 111 (11,392) | 76 (26) | 155 | 694 | 5.4 | 61.8 |
| 195,668 | 5818 | 12,694 | 14 | 83 | 4: 250 | 94 (11,328) | 72 (20) | 7 | 523 | 4.1 | 62.2 |

- Columns:
  - outside the engine: client TTFT minus the engine's time (HTTP, template, tokenizer, prefix lookup, emission);
  - extras: a step's total minus a full skip step of the same request (the mean of its 12,288-row skip steps),
    scaled by rows for the partial last step;
  - slope: that full skip step per 1,000 tokens.
- The fixed part is 9–11 % of TTFT at 60k and 4–5 % at 196k. White Whale's slope is below vLLM's (60.5 against 61.6
  µs per token from the three-size fit), so the fixed part is what puts 60k behind:
  - White Whale's fixed part is 355–440 ms; the fit gave vLLM an intercept of ~110 ms;
  - the 60k gap to vLLM V1 is ~140–160 ms (4.03 against 3.89 s), less than the 245–330 ms difference of the fixed
    parts.

### 1.3 What the fixed part is made of

| Part | 60k | 196k | Cause |
|---|---:|---:|---|
| Decoder passes of the full-chunk store-point steps (incl. the first step's) | 3 × 60–80 ms | 5 × 45–110 ms | 128 rows through 20 layers: their cold experts are read from pinned host memory (+150–250 `cold_from_host` per step against a skip step) |
| First chunk's own extra (beyond its decoder pass) | ~20–40 ms | ~20 ms | attention, expand and Engram apply slower on the first chunk (allocations) |
| Decoder pass of the last partial step (store point = last 64-token block) | 71–77 ms | 94–111 ms | the tail reads its decoder windows |
| Tail step (5–26 rows, all 40 layers) | 36–63 ms | 72–76 ms | latency-bound narrow step |
| Host gaps at store points | 4–50 ms | 7–155 ms | the larger values only on the first prompt of a size since the boot: the pinned store slot grows (`prefix_store::Stager::acquire`: `cudaFreeHost` + `cudaHostAlloc`) |
| Outside the engine, admission | 6 ms | 15 ms | tokenizer and lookup |

- The full-chunk store points are 12,288 and its powers of two, and the last full chunk (`checkpoints()`). The steps
  that end there feed the decoder windows only to the stored snapshot: the next step has more than 128 rows, and its
  layer-20 write drops the decoder windows (`advance_deferred_windows`). That is 3 passes at 60k, 5 at 196k, 7 at
  505k, ~200–330 ms of the fixed part.
- The pass of the last partial step is read by the tail, and the tail produces the first token: both stay.

## 2. Levers considered

| Lever | Exact? | Verdict |
|---|---|---|
| (a) Run the store-point decoder passes after the first token | Yes: the same kernels on the same rows and inputs (§3) | **Built:** `WW_DEFER_CHECKPOINT_DECODER` |
| (b) Merge the tail into the previous step | No: the previous step's 128 decoder rows would start 18–26 rows later. They start their own window (`replay_fresh_window`), so the last row's layers 21–39 attend to other rows, and the store point (the last 64-token block) would fall inside a step | Not built |
| (c) Pre-size the pinned store slots | Yes (staging only) | Not built: only the first prompt of a size after a boot pays it (≤ 1.2 %); a boot-time or background growth would hide it. Reopen if first-request-after-boot TTFT matters |
| (d) Skip a separate first decode step | — | No such step: the last prompt step samples the first token |
| (e) Admission and the boot warm-up | — | ~1 ms to the first chunk, 5–15 ms outside the engine; nothing to take |

## 3. Built: `WW_DEFER_CHECKPOINT_DECODER`

Runtime flag, default off, read once per prompt step (`src/defer_decoder.rs`; flag, counters, identity test).

| Moment | Off (today) | On |
|---|---|---|
| Step `[p, c)` ending at a full-chunk store point `c` | layers 0–19 on all rows, layer-20 source write, layers 20–39 on the last 128 rows, DSpark observes them | layers 0–19 and the layer-20 source write as before; the step then stops as a skip step and keeps the 128 rows' layer-20 inputs h, mix, x and the packed layer-20 window rows (`DecoderStash`, ~7 MiB) |
| Start of the next step (store at `c`) | asynchronous store copies; published when the copies land | the same copies; the image is held by the model, not published |
| After the prompt (next `step_batch`, or the request's finish) | — | per stash: a scratch attention state (the session's compressed sources moved in, the layer-20 ring rebuilt from the packed rows, decoder windows as the source write leaves them) runs layers 20–39 on the 128 rows; its decoder windows replace the image's (`patch_windows`), a fresh DSpark state observes the rows for the sidecar, the image is published |

### 3.1 Identity argument

- **Layers 0–19 and the source write** are the same code on the same rows: a deferred step differs from today's only
  after `write_last_source`, where it stops (the `skip_decoder` branch) instead of slicing to 128 rows.
- **The pass's inputs are the same.**
  - h, mix and x are slices of the same buffers at the same point (after the layer-20 hand-off and attention prepare).
  - The layer-20 ring: the source write fills all 256 ring rows from `packed` (`kept = min(rows, 256)`), so a ring
    rebuilt from `packed` holds the same bytes.
  - The replay window is the same slice of `packed`.
  - The decoder windows stand at the same position with the same zero placeholders (`advance_deferred_windows`).
  - The compressed sources are append-only below `c`, and the pass reads only the rows its positions see.
  - The index picks and candidate blocks are recomputed at layer 20 (the owner and `CANDIDATE_LAYER`) before any
    decoder layer reads them.
- **The pass's settings are the step's:** `prompt_remaining` and the full-path flag as `prefill_apply` set them for
  the step, no decoding session beside it (`decoders_active` false), the prompt path (`target_prefill`).
- **What the pass produces is used as before:**
  - the decoder windows (layers 20–39) and the DSpark sidecar go into the stored image;
  - the live session does not need them: the next step's layer-20 write drops the decoder windows, and the
    DSpark window of the last 128 observed rows does not depend on earlier observations (`observe_window`).
- **Not a prompt-numerics change:** no kernel, precision or row split changes, so the prefix-tier key is unchanged
  (CONTRIBUTING, "Prefix-tier epoch").
- **Checked:** GPU test `cuda_defer_checkpoint_decoder_matches` (A/B/A after a discarded pass, 3 × 12,288 + 5,000
  tokens, the 60k step structure). Tokens and all 8 RAM-tier entries (4 targets, 4 DSpark sidecars) are
  byte-identical. The on arm deferred, held, ran and published 3 passes, inlined none and dropped none (2026-12-20).

### 3.2 Where it does not apply, and what changes

- Only a request alone in its step: no prefix share relation, no prompt lanes, no images, no idle replays, not in an
  own-output domain. `WW_PREFILL_BOUNDED_REPLAY=1` and `WW_PREFIX_STORE_ASYNC=1` (production) are required.
- Held images are bounded at 2 GiB (`HOLD_BYTES`); a step that would exceed it keeps its pass. 196k holds ~1.4 GB.
- **Inline completion.** When a store cannot be held, the pass runs at the store point on the live state, which
  then equals today's, and the store runs unchanged (`defer_decoder_inline`). Cases: the key is already stored or in
  flight, the snapshot needs a synchronous read, another request joined the step.
- **Timing changes:**
  - the passes delay the second token by their sum (~120 ms for three in the GPU test);
  - the snapshots at those points are published that much later;
  - a request admitted between a first token and the passes does not see them yet (it restores an earlier point or
    prefills cold, with the same outputs);
  - the RAM tier's LRU order puts them after the prompt's last store point.
- A request cancelled or rotated before its passes drops those stores (`defer_decoder_dropped`).

## 4. Results (2026-12-20)

[Session report](../../benchmarks/reports/request-fixed-cost-20261220.md); image `white-whale:9cf33cb`.

| Arm | 60k TTFT s (mean) | 60k tok/s | 196k TTFT s (mean) | 196k tok/s | 505k TTFT s |
|---|---:|---:|---:|---:|---:|
| C1 | 4.023 | 14,941 | 12.687 | 15,426 | — |
| X (`=1`) | **3.842** | **15,645** | **12.402** | **15,780** | 33.77 |
| C2 | 4.021 | 14,949 | 12.651 | 15,470 | 33.89 |

- X against C1 / C2: 60k −4.5 / −4.5 %, 196k −2.2 / −2.0 %, 505k −0.4 % (one sample). Control spread 0.05 / 0.29 %.
- The gains match the moved passes (§1.3): ~180 ms at 60k, ~270 ms at 196k.
- With the timing flags the fixed part fell to 119–234 ms at 60k and 216–358 ms at 196k. What is left: the last
  step's decoder pass and the tail, which produce the first token; the first-of-size store gaps; first-chunk work.
- Identity:
  - the GPU test, incl. an arm that completes every store point inline;
  - every cold hash;
  - the warm re-sends (same restore points, same hashes, within 3 ms);
  - planning `61da3309f2d4`.
- No regression in the warm C1 decode guard (17.25 against 17.28 / 17.10 ms per step), the VRAM floor or the
  allocation events.
- Not covered by a GPU run: the rotation (suspend) path with a stash; a request cancelled before its passes; the
  2 GiB hold bound (505k peaked at 1.42 GB).
