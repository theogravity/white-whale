# Session mixed-step: prompt-path flags on / off on planning C3 at T = 1 (2026-12-20 13:02 – 15:31 PST host clock)

> Record copied to main 2026-12-20; code and raw data stay on branch `experiment/mixed-step` (not merged).

GPU record of the [mixed-step design study](../../docs/notes/mixed-step-2026-12-20.md). For whoever reads the
multi-client planning gap to vLLM. The design study itself ended NO-GO without GPU time; this session answers the
coordinator's added question: **do production's prompt-path flags cost multi-client planning decode?** Plan:
[mixed-step](../harness/plans/mixed-step.md) (§4 = the fresh-regime amendment); raw data:
[results/agents/mixed-step-20261220/](https://github.com/theogravity/white-whale/tree/experiment/mixed-step/benchmarks/results/agents/mixed-step-20261220/).

**Verdict: no.** With the flags off, the decode step, tokens per step and per-client tok/s are unchanged, the
aggregate moves inside the text noise (+3.2 / −1.9 %), and prefilling requests wait 7–14 % longer for their first
token. The cmp-1214 → cmp-20261220 drop (254.6 → 244.7) is inside the spread of identical settings: seed base 1000
alone gave 239.8–263.4 tok/s on this image across boots.

## Setup

| Item | Value |
|---|---|
| Image | `white-whale:5f06f3b` (= `white-whale:latest`, production at session start) |
| Set C (production) | `WW_PROMPT_SYNC_DIET=1 WW_PROMPT_FUSE_CHAIN=1 WW_ROUTE_READ_SM=1 WW_HOT_BEFORE_COLD=1 WW_X_PUSH_EARLY=2 WW_DEFER_CHECKPOINT_DECODER=1` |
| Set F | The same six names `0` |
| Every arm | `WW_PREFIX_TURN_STEPS=1` (production's schedule) by flip; harness pins otherwise (`WW_HEAD_PARALLEL_MIXED=1`); `WW_STEP_TIMING=1` |
| Fixture | Full planning set, `--clients 3`, T = 1, as cmp-20261220's `plan-c3-t1-s1000`; seed bases a = 1000, b = 20261210 |
| Host | CPU cap 225 W; stock GPU clocks (`run/session.log`); Xid 0 → 0 |
| Production | Stopped twice by the harness, restored by the exit trap each time (14:19, 15:30), `white-whale:latest` healthy at the end |

Two parts (drivers `session.sh`, `session2.sh`):

1. **One held boot** (`session.sh`): an untimed prime (seed 9001), then C1a C1b Fa Fb C2a C2b. Fa repeated C1a's
   text closely (163,051 against 163,217 output tokens) and restored C1a's stored prefixes: 7 prefilling requests
   against 26. So F and C2 there are **replays** and C1 is fresh ([plan §4](../harness/plans/mixed-step.md#4-amendment-2026-12-20-1350-pst-after-run-fa-the-fresh-regime)).
2. **One cold boot per arm** (`session2.sh`, C1, F, C2; flags at boot): seed a then seed b, both fresh on that boot.
   This is the regime cmp-20261220 measured.

## Fresh regime (part 2): the answer

| Arm | Seed | Aggregate tok/s | Per-client tok/s | Others prefilling | TTFT prefilling s (n) | Output tokens | Step (ms, ≥ 2.5 sessions) | Tokens per step |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| C1 | 1000 | 254.1 | 114.0 | 4.7 % | 1.46 (35) | 163,620 | 24.62 | 6.01 |
| F | 1000 | 263.4 | 112.6 | 4.7 % | 1.66 (38) | 180,551 | 24.72 | 6.47 |
| C2 | 1000 | 256.6 | 115.1 | 4.5 % | 1.46 (37) | 179,622 | 24.57 | 6.02 |
| C1 | 20261210 | 286.2 | 113.4 | 4.7 % | 0.84 (32) | 171,429 | 25.60 | 7.36 |
| F | 20261210 | 281.9 | 112.0 | 5.5 % | 0.89 (32) | 157,408 | 25.69 | 7.32 |
| C2 | 20261210 | 288.8 | 110.9 | 5.2 % | 0.82 (33) | 158,831 | 25.73 | 7.70 |

Sources: `run/table2.md` (`summ.py --table2`), `analysis/c3_split.py` on the `R-*` runs (step = draft + forward +
finish from `step-timing` windows; tokens per step = `/metrics` generated tokens over batch steps).

| F against the mean of C1 and C2 | Seed 1000 | Seed 20261210 | Control spread |
|---|---:|---:|---:|
| Aggregate tok/s | +3.2 % (above both) | −1.9 % (below both) | 1.0 / 0.9 % |
| Per-client tok/s | −1.7 % (below both) | −0.1 % (between) | 1.0 / 2.2 % |
| TTFT of prefilling requests (≥ 1,024 computed rows) | +13.7 % | +7.2 % | 0 / 2.4 % |
| Decode step (ms) | +0.3 % | +0.1 % | 0.2 / 0.5 % |

- **Decode is flat:** the step at ≥ 2.5 sessions differs by ≤ 0.3 % and per-client tok/s by −1.7 / −0.1 %. The flags
  act on prompt chunks only.
- **The aggregate follows the text:** it changes sign between the seed bases, and output tokens differ by up to
  10 % between arms of one seed (seeded T = 1 at C3 is not reproducible across boots,
  [interleave-revival report](interleave-revival-20261219.md)).
- **Prefill gets slower with the flags off,** as the Phase L brackets measured for single prompts: +7 to +14 % TTFT
  on the prefilling requests here.

## Replay regime (part 1): a secondary record

| Arm | Seed | Aggregate tok/s | Per-client tok/s | Others prefilling | TTFT prefilling s (n) | Output tokens |
|---|---:|---:|---:|---:|---|---:|
| C1 (fresh) | 1000 | 239.8 | 102.8 | 4.4 % | 0.91 (26) | 163,217 |
| C1 (fresh) | 20261210 | 248.3 | 100.6 | 4.6 % | 0.88 (32) | 165,902 |
| F (replay) | 1000 | 278.8 | 112.8 | 2.0 % | 0.69 (7) | 163,051 |
| F (replay) | 20261210 | 293.8 | 117.0 | 1.9 % | 1.05 (5) | 172,005 |
| C2 (replay) | 1000 | 272.6 | 118.7 | 1.7 % | 0.99 (8) | 184,098 |
| C2 (replay) | 20261210 | 293.6 | 119.7 | 1.9 % | 0.74 (7) | 165,916 |

- F against C2 (both replays, not bracketed): aggregate +2.3 / +0.1 %, per client −5.0 / −2.3 %.
- **Replays ran 14–18 % faster in aggregate than this boot's fresh C1** because the overlap share halves (1.7–2.0 % against
  4.4–4.7 %). A seeded C3 arm must never repeat a seed base on one tier.
- C1 here (seed 1000: 239.8 tok/s) and part 2's C1 / C2 (254.1 / 256.6) ran identical settings on fresh prefixes;
  together with cmp-20261220's 241.8 / 247.5 they span 239.8–256.6 for seed 1000 alone.

## Identity

- The six flags are bit-identical by construction and by their own brackets
  ([prefill-round2-combo](prefill-round2-combo-20261219.md), [router-early-fp8-push](router-early-fp8-push-20261219.md),
  [request-fixed-cost](request-fixed-cost-20261220.md)). No greedy gate ran in this session; the T = 1 hashes are
  recorded per run (`run/table*.md`), not compared.

## Conclusion

- Production's prompt-path flags do not cost multi-client planning decode; they shorten the prefilling requests'
  TTFT by 7–14 % at C3. Keep them.
- The 254.6 → 244.7 tok/s change between the two comparisons is not explained by the flags; it is inside the
  run-to-run spread of seeded C3 at T = 1. A C3 comparison row needs more samples, or an equal-text (greedy) arm, to
  resolve a few per cent.
- Mixed step (decode rows in the prompt forward): NO-GO, see the [note](../../docs/notes/mixed-step-2026-12-20.md#4-go--no-go).
