# Session interleave-revival: decode-priority prefill interleave on planning C3 (2026-12-19 23:15 – 2026-12-20 00:44 PST host clock)

> Record copied to main 2026-12-20; code and raw data stay on branch `experiment/interleave-revival` (not merged).

GPU session for `WW_PREFILL_INTERLEAVE` on the prefill round-2 candidate. For whoever works on the multi-client
planning gap to vLLM. Design: [interleave revival note](../../docs/notes/interleave-revival-2026-12-19.md); plan:
[interleave-revival](https://github.com/theogravity/white-whale/blob/experiment/interleave-revival/benchmarks/harness/plans/interleave-revival.md) (§8, the trimmed order); raw data:
[results/agents/interleave-revival-20261219/](https://github.com/theogravity/white-whale/tree/experiment/interleave-revival/benchmarks/results/agents/interleave-revival-20261219/).

**Verdict: not kept; parked.** Identity holds everywhere, and the fallback rate fell from ~0.5 to 0. Neither aggregate
nor per-client decode gains outside the control spread. TTFT of prefilling requests rises about 20 %. Not merged,
production unchanged.

## Setup

| Item | Value |
|---|---|
| Image | `white-whale:3b7f12b` (branch `experiment/interleave-revival` at `3b7f12b`, `LATEST` not set) |
| Round-2 levers | `WW_PROMPT_SYNC_DIET=1 WW_PROMPT_FUSE_CHAIN=1 WW_ROUTE_READ_SM=1 WW_HOT_BEFORE_COLD=1` at boot and in every flip (production defaults since `3688164`) |
| Not on this branch | Production's `WW_X_PUSH_EARLY=2`: every arm and control ran without it |
| Host | CPU cap 225 W; stock GPU clocks (`session-1.log`); Xid 0 → 0 |
| Production | Stopped by the harness for each of three invocations and restored by the exit trap each time (23:15–23:49, 23:55–23:58, 00:05–00:43); up at the end on `white-whale:latest` |
| Interleave arm | `WW_PREFILL_INTERLEAVE=1 WW_PREFILL_INTERLEAVE_ROWS=1024`, cap 250 ms per chunk (default) |

Three invocations of `session.sh`:

1. G, H, I, P: P stopped at its first flip (the harness reserves arm names `C<n>`; fixed: flips are named
   `P-<arm>`).
2. H, P: the hold ended at once (the first run's `RELEASE` file was still there; fixed: one hold directory per run).
3. H, P: complete.

## GPU identity test

`cuda_prefill_interleave_matches` passes (`G.log`, 105 s):

- off, on (33 pauses), on with the four round-2 levers (33 pauses), off: prompt tokens, decoder tokens, KV and DSpark
  snapshots at 4 checkpoints identical;
- two short prompts sliced in the same steps (4 pauses): tokens, decoder tokens and the prompts' KV identical.

## C3 identity (planning half H1, three clients, greedy, `WW_PREFIX_TURN_STEPS=0`, `WW_HEAD_PARALLEL_MIXED=1`)

| Pair | Hashes | Session sha |
|---|---|---|
| IA off, fresh / IB on, replayed (history seed 20261219) | 6 / 6 equal | `544712702a04` both |
| IC on, fresh / ID off, replayed (history seed 20261220) | 6 / 6 equal | `19ddddd58136` both |

- IC sliced 31 of 35 eligible chunks (236 yields, 9.9 s paused). Fallbacks: 4 whole chunks by the paused-rows budget,
  12 chunks finished early at the cap. Fallback rate 4 / 35 = 0.11 (session F: ~0.5).
- Session F's hash difference does not recur with `WW_HEAD_PARALLEL_MIXED=1`, as the note's §2 predicted.

## T = 1 bracket (H1, three clients, turn steps on, one held boot, an untimed prime, own seed base per run)

| Arm | Seed base | Per-client tok/s | Aggregate tok/s | Others prefilling | TTFT prefilling s (n) | TTFT user s | Chunks / eligible | Yields | Fallback rate | Early finishes (cap) |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|
| C1 | 1001 | 105.9 | 289.9 | 4.4 % | 0.94 (17) | 0.83 | – | 0 | – | – |
| X1 | 1002 | 113.0 | 259.1 | 4.1 % | 1.20 (14) | 1.19 | 15 / 15 | 93 | 0.00 | 3 |
| C2 | 1003 | 111.2 | 289.0 | 3.5 % | 0.99 (15) | 1.05 | – | 0 | – | – |
| X2 | 1004 | 106.3 | 286.7 | 4.9 % | 1.18 (12) | 0.69 | 16 / 16 | 82 | 0.00 | 4 |
| C3 | 1005 | 106.6 | 282.4 | 4.8 % | 1.04 (16) | 1.07 | – | 0 | – | – |

Source: `run/table.md` (`summ.py`, `analysis/c3_split.py`).

| Measure | Controls (mean, spread) | X (mean) | X vs control mean |
|---|---|---|---:|
| Per-client tok/s | 107.9 (105.9–111.2, 4.9 %) | 109.7 (113.0, 106.3) | +1.6 %, inside the spread; X1 above both neighbours, X2 below both |
| Aggregate tok/s | 287.1 (282.4–289.9, 2.6 %) | 272.9 (259.1, 286.7) | −4.9 %; X1 −10.6 % against C1, X2 inside |
| TTFT of prefilling requests (≥ 1,024 computed rows) | 0.99 s (0.94–1.04) | 1.19 s | **+20 %**, both X above every control |
| TTFT of user turns | 0.98 s (0.83–1.07) | 0.94 s (1.19, 0.69) | mixed, 12 requests per run |

- **Mechanism works as built:** every eligible chunk sliced (fallback rate 0); ~6 pauses per chunk at ~24.5 ms each
  (2.3 / 2.5 s paused per run). The others-prefilling share did not fall (4.1 / 4.9 % against 3.5–4.8 %): slicing
  stretches each prefill window as much as it interleaves decode into it.
- **The trade:** about +0.2 s per prefilling request (+20 %) for a per-client decode change inside the noise
  (+1.6 % on the mean of two samples, ±5 % control spread) and no aggregate gain.
- **Text differs between arms at T = 1** (own seed bases by design), and so do output lengths: X1's low aggregate
  comes with its own text. One-sample noise of this size matches the controls' spread.
- **Observation:** the untimed prime pass (seed base 9001) gave session sha `8a54c45e8511` in invocation 1 and
  `c8acfe704a36` in invocation 3 on identical settings: seeded T = 1 output at C3 is not reproducible across boots
  (timing-dependent rounds). Greedy C3 identity is unaffected (the I pairs).

## Not run

- The closed-loop step (T): not in the 1.5–2 h budget.
- Guards (C1 / C6 phases): not run; the lever is inert at C1 (no decoder beside a prompt) and was off in production.

## Conclusion

- The time-share does what the model in the note's §6 says (+0.4 % per client at ROWS 1024 with turn steps): too
  little to measure, at a real TTFT cost.
- Reopen direction (note §6): decode rows in the prompt chunk's forward, which needs row-invariant prompt kernels
  first.
- The branch keeps the fixes that stand on their own: per-chunk cap, paused-rows budget, counters, the fixed GPU test.
