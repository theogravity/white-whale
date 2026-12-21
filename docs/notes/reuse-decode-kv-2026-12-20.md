<!-- status: open
conclusion: Design 2026-12-20 (branch experiment/reuse-decode-kv): decode-KV reuse already exists as WW_PREFIX_OWN_OUTPUT_KV (own-output option (a), built 2026-12-11, never run on a GPU: review H1 blocked it). This branch fixes H1 (a prompt that misses every own-output snapshot restores the furthest derived-domain point above its exact restore, so a broken chain costs one turn), stores derived points only above the state's first decode-written row (a prompt without generated tokens never restores one), fixes L2, adds kv_reused_decode_rows / kv_derived_restores counters and the harness identity pin WW_PREFIX_OWN_OUTPUT_KV=0. No new flag: a second name would duplicate the same lever. GPU bracket and quality gate: pending.
link: ../../benchmarks/harness/plans/reuse-decode-kv.md
-->
# Decode-KV reuse for the engine's own previous answer (2026-12-20)

Design record for whoever decides whether White Whale reuses the KV its decode wrote, as vLLM's prefix cache does.
Branch `experiment/reuse-decode-kv` from `main` `ef085b4e`; plan: [reuse-decode-kv](../../benchmarks/harness/plans/reuse-decode-kv.md).

## 0. Summary

| Question | Answer |
|---|---|
| Why | Planning C3 at T = 1 trails vLLM by 19 % aggregate. The re-sent previous response is 37–60 % of the rows a later request computes ([turn-rows note §1.2](turn-rows-2026-12-20.md#12-causes-ranked-by-rows)) |
| Already built? | Yes: `WW_PREFIX_OWN_OUTPUT_KV` (own-output option (a), [turn-TTFT note §2.5](turn-ttft-floor-and-own-output-2026-12-11.md#25-built-branch-featureown-output-prefix-2026-12-11-cpu-only-not-yet-on-a-gpu)), default off, never run on a GPU |
| Why it never ran | Review H1: after one decode-KV restore the conversation never stores an exact point again, so any later miss recomputes every turn since ([review H1](own-output-2026-12-12-review.md#h1-a-derived-chains-never-re-enter-the-exact-domain)) |
| This branch | H1 fix (§3), store gate on the first decode row (§2.4), review L2, counters, identity pins (§4), GPU test, session driver |
| A new flag `WW_REUSE_DECODE_KV`? | No: it would be a second name for the same lever. The lever keeps its name and its runtime switch |

## 1. What the client re-sends, and what is reused

A finished request leaves the KV of its prompt and of the tokens it fed while decoding, up to its last fed position N.
The client's next prompt re-sends the conversation; the engine reuses only a token-identical span.

| Part of the next prompt | Where its KV comes from with the flag on |
|---|---|
| `[0, N)`: the previous prompt and every generated token fed back | The own-output snapshot, when the next prompt's first N tokens equal the finished request's (key over all N tokens) |
| The last sampled token (never fed), `</think>` after a stop inside the reasoning, `<｜end▁of▁sentence｜>`, the next role and the new message | Prompt kernels, as today |
| A re-send that differs anywhere below N (a client that drops or re-renders the reasoning, a re-tokenised boundary) | No match: the exact path, unchanged |

- Matching is by key over the token ids, so no template rule is assumed: a client that re-sends exactly hits, any
  other misses.
- Thinking requests without tools store nothing: the template drops their reasoning from the history, so they can
  never match (review M4, `own_output::history_keeps_output`).
- The planning fixture returns the reasoning, and production's own-output proof counters show its re-sends match
  (session S). Claude Code and omp behind LiteLLM: not checked on this branch (review G-b1).

### 1.1 What the snapshot holds

| State | Reused as decode wrote it? |
|---|---|
| Compressed KV and indexer rows above the parent snapshot (all four sources) | Yes (`AttentionState::encode_snapshot_from`) |
| Sliding windows of all 40 layers at N, the pending compressor pair | Yes |
| DSpark drafter window at N | Yes (§2.2) |
| Residual stream, expert placement | No state across positions |
| Engram, prompt lookup | Derived from the token ids |

## 2. Design decisions

### 2.1 In memory, keyed apart

- Requests are not resident between turns here: every admission restores from the prefix tier. The RAM tier is the
  "held" state: the image is a delta over the request's newest stored snapshot (~1.8 KB per token plus 5.2 MB of
  windows), at most 64 indexed, RAM only.
- Keys: `own_output::OWN_NAMESPACE` for the images, `DERIVED_NAMESPACE` for what a session restored from one stores.
  No exact lookup reads either; a request that uses no reuse stores and restores exactly the keys and files it does
  with the flag off.

### 2.2 The drafter: reused

- The DSpark window at N (decode-time features) is stored with the image and restored as is.
- It only steers proposals: greedy text is decided by the target's verification, and at T = 1 the speculative
  sampler keeps the target distribution. Recomputing it would need a prompt pass over the output: the cost the lever
  removes.

### 2.3 Compressed state: the same layout

- Prompt and decode paths write one `AttentionState` layout (compressed rows, index rows, windows); the snapshot
  encoder checks every window's position against N. The next prompt's kernels read restored decode rows like any
  restored rows.
- The bits differ from a cold prefill of the same tokens (decode and prompt kernels differ), so the next turn is a new
  output class: quality-gated, not identity-gated.

### 2.4 Store gate: only states that hold a decode row (new)

- A derived session stores its `last_prefix` only when that block lies above the first decode-written row of its
  state (`Entry::first_decode`: the storing request's prompt length, inherited along a chain).
- So every derived snapshot holds generated tokens, and a prompt that extends no earlier answer can match none.
  Without the gate, a short answer could leave a derived point below its prompt's end, made of prompt rows on another
  schedule.

## 3. Review H1 fix: chains re-enter through the derived domain

- Before: a turn that missed its own-output snapshot restored the exact domain's last point, which stops advancing at
  the first decode-KV restore. Ten derived turns, then one miss, recomputed ten outputs and messages.
- Now, at admission with the flag on (`Model::start_request`):

  1. probe the derived domain for the furthest 64-token block in `(exact restore, last_prefix]`
     (`PrefixCache::derived_present`: a key probe, no counters, no LRU move);
  2. restore an own-output snapshot past both (`restore_own`), if any;
  3. else restore the derived point (`restore_derived`; log `prefix grid restore=own-output-derived`).

- A miss now costs one turn: the previous request's derived `last_prefix` holds everything below. Derived points are
  RAM and disk entries like any snapshot, so they also survive a restart (own images do not).
- Review L2 fixed: a derived donor publishes nothing an exact entrant can wait for (`pending_shared_rows` returns 0).

## 4. Identity regime

- The harness pins `WW_PREFIX_OWN_OUTPUT_KV=0` (`lib.sh` `HARNESS_PINS`, `warm_bracket.py` `IDENTITY_PINS`; an arm
  that sets it warns). AGENTS.md's benchmarking table says so.
- Non-extending requests with the flag on: GPU test `cuda_e2e_reuse_decode_kv` part 1 (off / on / off, tokens and
  attention snapshot), and in the session the 364 probe items ON = OFF item for item, the harness needles and the
  25.6k edit hashes.
- Reuse is byte-exact to what decode wrote: the same test, part 2 (the restored state at N equals the finished
  session's live state at N, attention and DSpark window).

## 5. Counters

`/metrics` `own_output` (API.md): `kv_restores`, `kv_restore_rows_saved` (rows beyond the exact restore),
**`kv_reused_decode_rows`** (of those, the generated tokens' rows), `kv_derived_restores`, `kv_derived_rows_saved`,
`kv_prefer_exact` (an exact or derived restore reached the image's block), `kv_parent_missing`. Per request:
`requests[].restore_kind` `own-output-kv` / `own-output-derived`.

## 6. Open before the GPU step

- Review M5 (images share the RAM LRU with ~90 MB planning snapshots) is not fixed: the H1 fix bounds a miss to one
  turn, and the session measures the hit rate (`kv_restores` per later request) before any pinning work.
