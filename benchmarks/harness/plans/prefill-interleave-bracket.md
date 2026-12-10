# Decode-priority prefill interleave: held-engine bracket (plan, 2026-12-10)

For `WW_PREFILL_INTERLEAVE` on branch `perf/prefill-interleave`
([note](../../../docs/notes/prefill-interleave-decode-priority-2026-12-10.md)). Nothing here has run on a GPU.

- **Runtime flags.** All three flags are runtime-switchable, so every arm is a warm flip on one held boot.
- **Expected size.** The note's cost model predicts small effects: about +0.3 % per overlapped C3 client at
  `ROWS=4096`, +1.5 % at `ROWS=1024`, against a ±8 % run-to-run band. So the decision reads the mechanism (counters,
  per-request overlap bins, same-text pairs), not just whole-run means.
- **Two samples per arm at most.**

## 0. Gates before the bracket (GPU, ~15 min, production stopped)

A failure stops here.

```bash
# A/B/A identity: a decoder beside a 3-chunk prompt, flag off / on / off; prompt and decoder tokens, KV and
# DSpark snapshots at every checkpoint, and the on arm must have paused
WW_FLASHINFER_DIR=/tmp/flashinfer-946200de env -u SHELLOPTS bash tools/test_gpu.sh cuda_prefill_interleave_matches -- --nocapture
```

Expected: `prefill interleave on arm: N pauses; checkpoints M` with N ≥ 6 and M ≥ 3.

- **Any difference** is a defect: hidden cross-layer state (note §3). Stop and go back to the code, never treat it as
  noise.
- **Optional:** rerun with `WW_ACT_TRACE=1` and diff the per-layer traces of the on arm against an off arm to locate the
  layer.

## 1. Session layout

- **One held boot per session:** production.env (`WW_STEP_TIMING=1` comes with the harness) and the image built from
  the branch.
- **A fresh, empty prefix tier per session** (`PRIME=cold`, a new `PREFIX_DIR`). Every history seed is then first-pass
  in the session that runs it.
  - First pass matters: session D's repeat pass (M3) had 1 % prefill overlap instead of 6 %, and this lever acts only
    on overlap.

```bash
OUT=benchmarks/results/agents/prefill-interleave-$(date +%Y%m%d-%H%M%S)
WW_IMAGE=<image built from perf/prefill-interleave> STOP_PRODUCTION=1 PRIME=cold \
  PREFIX_DIR=$HOME/.cache/white-whale-bracket/interleave-s1 HOLD=1 PHASES=c1,25k \
  WW_BENCH_OUT=$OUT/s1 env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh C X:WW_PREFILL_INTERLEAVE=1 C
```

- **The guards.** The `c1` (404k coding, one client) and `25k` (edit_scaling, six clients) phases run warm in arms
  C / X / C.
  - c1 never slices (no decoder beside its prompt): it must be flat and hash-identical.
  - 25k six clients does overlap prompts with decoders. It must not regress, and its hashes must match.
- **Manual arms.** During `HOLD` the planning-set arms run by hand on the same warm server (§2).
- **Session 2** repeats with `interleave-s2` (a new empty tier) and the arm order of §2.

## 2. Planning-set arms (manual, on the held server)

```bash
KEY=...   # the engine key from ~/llm/models/.env; never paste it into the plan, a log or a commit
flip() { curl -s -X POST localhost:8001/admin/flags -H "Authorization: Bearer $KEY" \
           -H 'content-type: application/json' -d "{\"set\": $1}"; echo; }
metrics() { curl -s localhost:8001/metrics -H "Authorization: Bearer $KEY" \
            | jq -c '{prefill_interleave, expert_cache, generated_tokens, suspend_failures, step_timing}'; }
run() {  # $1 label, $2 clients, $3 history seed
  metrics > "$OUT/$1.m0.json"
  since=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  python3 tools/app_build.py --tasks planning --clients "$2" --history-seed "$3" \
      --transcripts "$OUT/$1.tr" --log-cmd 'docker logs -t white-whale-bench --since {since}' > "$OUT/$1.jsonl" 2> "$OUT/$1.err"
  metrics > "$OUT/$1.m1.json"
  docker logs -t white-whale-bench --since "$since" 2>&1 | gzip > "$OUT/$1.server.log.gz"
}
```

The arms use history seeds s1–s4: four seeds not used before, e.g. 101–104. Each seed runs once per session, so it is
always first-pass. Across the two sessions every seed runs under a control and under an interleave arm, which gives a
same-text pair per seed.

| Session 1 | Arm | Flags (after `POST /admin/flags/reset`) | C3 seed | C2 seed |
|---|---|---|---|---|
| 1 | **C** | none | s1 | s1 |
| 2 | **X** (= X4096) | `{"WW_PREFILL_INTERLEAVE":"1"}` | s2 | s2 |
| 3 | **X6144** | `{"WW_PREFILL_INTERLEAVE":"1","WW_PREFILL_INTERLEAVE_ROWS":"6144"}` | s3 | s3 |
| 4 | **C** | none | s4 | s4 |

| Session 2 (order reversed) | Arm | C3 seed | C2 seed |
|---|---|---|---|
| 1 | **C** | s3 | s3 |
| 2 | **X6144** | s4 | s4 |
| 3 | **X** | s1 | s1 |
| 4 | **C** | s2 | s2 |

- **Per arm:** `run <arm>-c3 3 <seed>`, then `run <arm>-c2 2 <seed>`. The C2 run on the same seed restores the C3
  run's prompts, so C2 is a repeat-regime arm: read its per-client rate, and expect little overlap.
- **Identity per arm:** `run <arm>-id 3 <default seed>` (the session D seed; repeat regime is fine). The C3 session
  hash must be `6a67ed038993` and client 0's four task hashes `2bb91304ddcd` (C1 reference), in every arm.
- **Optional X1024 arm** (`"WW_PREFILL_INTERLEAVE_ROWS":"1024"`, `"WW_PREFILL_INTERLEAVE_MAX_DELAY_MS":"1000"`): only
  if X4096 is flat. It is the setting where the model predicts a measurable +1.5 % per overlapped client, at about
  +28 % TTFT per full chunk. Run it on a fifth seed in both sessions, as its own C / X1024 / C pair.

**C1 guard on the planning set:** `run C-c1 1 <default seed>` and `run X-c1 1 <default seed>` once per session. These
must give identical hashes and flat tok/s (nothing is sliced at C1).

## 3. Metrics

Per arm, from `app_build`'s rows (`began`, `ttft_s`, `end` per request) and the `/metrics` deltas:

1. **Per-client decode tok/s** and the aggregate (Σ clients), C3 and C2. This is the decision metric, against the bar
   **C3 ≥ 60 % of C1** (190.8 tok/s) per client.
2. **Per-request overlap split** with session D's script, per label:
   ```bash
   python3 benchmarks/results/agents/session-d-20261210/scripts/multi_split.py "$OUT" C-c3 X-c3 X6144-c3 ...
   ```
   It gives tok/s of the *prefill-overlapped* bin against the fully-decode-overlapped bin. **This is where the lever
   acts.** In C the overlapped bin runs ~8 % below the decode bin (session D: 98.4 vs 107.0 tok/s); X should close part
   of that gap.
3. **Same-text pairs:** per seed, X vs C per-client tok/s across the two sessions (same prompts, same outputs).
4. **TTFT of prefilling turns:**
   - per request, `ttft_s`, paired by seed and request;
   - from the engine, the request line ` interleave_slices= yields= delay_ms=`;
   - limit: the median increase must be ≤ the cap (250 ms) and ≤ 30 % (kill criterion 3 of the multi-session note);
   - the first turn of each task (cold 40k) is the large one.
5. **Counters (`prefill_interleave`):**
   - `chunks`, `subchunks`, `yielded_decode_steps` > 0 in X arms and 0 in C arms;
   - `fallback_whole_chunks` (and `fallback_delay_cap`) small;
   - `delay_ms` / chunks ≈ (N − 1) × decode round (~23 ms at C3).
6. **Side effects:**
   - `expert_cache.misses` per generated token (churn from decode rounds between prompt layers);
   - `suspend_failures` (must stay 0 on this fixture);
   - VRAM floor (`warm_bracket`'s sampler);
   - Xid count and fatal lines.
7. **Hashes:** greedy. Every request hash in X equals its C pair on the same seed, and the identity runs match the
   references.

## 4. Decision (net-benefit rule, two samples)

**Promote** the best X variant (`WW_PREFILL_INTERLEAVE=1` with its `ROWS`, cap 250 or as tested) to the production
profile only if all of these hold in both sessions:

- §0 passes, and every hash is identical (any T = 0 hash change on any client is a reject, never noise);
- **C3 per-client** decode tok/s above both neighbouring controls on the mean, and the prefill-overlapped bin up by
  ≥ +5 %;
- **C2** per-client up or flat;
- **guards flat** within the controls' spread: planning C1, c1 404k, 25k C6. 25k C6 is the guard most likely to move:
  six clients with overlap;
- the **TTFT** limit of §3.4 holds;
- no new Xid, no fatal line, no `suspend_failures`.

**Keep it off but in the tree** (record as measured) if the overlapped bin gains, but the per-client mean is inside the
noise at every TTFT-admissible setting. This is what the note predicts for the planning set. Re-measure on a workload
with more fresh-prompt overlap (session B's 17.6 % bin) before closing.

**Reject** if:

- any hash differs; or
- the overlapped bin does not gain at X1024 (the mechanism does not work as modelled); or
- 25k C6 regresses beyond the controls' spread.

## 5. Time

| Step | Time |
|---|---:|
| §0 | ~15 min |
| Per session: boot + cold prime (fresh tier) | ~10 min |
| Per session: guards (c1, 25k × 3 arms) | ~25 min |
| Per session: planning arms (4 × (C3 ~8 min + C2 ~6 min + identity ~5 min)) | ~75 min |
| X1024 pair (optional) | +30 min per session |

Two sessions take about 4.5–5.5 h.
