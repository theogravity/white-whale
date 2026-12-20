# Plan: interleave-revival (2026-12-19)

Bracket for `WW_PREFILL_INTERLEAVE` on branch `experiment/interleave-revival` (from `candidate/prefill-round2`).
Design, identity argument and the model: [interleave revival note](../../../docs/notes/interleave-revival-2026-12-19.md).
Written before GPU time; not run. Raw data: `benchmarks/results/agents/interleave-revival-20261219/`.

- **Question:** does slicing prompt chunks around decode rounds raise per-client decode and aggregate tok/s on
  planning C3 at T = 1, without changing outputs, and what does it cost in TTFT?
- **Image:** `white-whale:3b7f12b` (built from `3b7f12b`, `LATEST` not set); one image for every step. Later commits change only records. The round-2
  levers stay at their defaults (off) except in the GPU test's third arm.
- **All three flags are runtime-switchable:** one boot, arms flip through `/admin/flags` (`warm_bracket.py flip`).

## 1. Steps

Driver `session.sh` in the results directory; one GPU job lock for all steps, production stopped once and restored by
the exit trap. Every client run is under 10 minutes (planning halves H1 = configurator, fastapi; H2 = rust, dashboard).

| Step | What | Timed |
|---|---|---|
| G | GPU identity test `cuda_prefill_interleave_matches`: off / on (ROWS 1024) / on + the four round-2 levers / off, then two short prompts sliced in the same steps; tokens, KV and DSpark snapshots, decoder tokens | no |
| W | `warm_bracket.sh C X1024 C`, `PRIME=cold`, `PHASES=plan1,app,c6` (C1 identity, C1 app tok/s, C6 404k), then `HOLD=1` | its phases |
| I | Identity on the held engine (below) | no |
| P | T = 1 bracket on the held engine (below) | yes |
| T | Closed loop (below) | yes |

### Step I: identity (greedy, harness pins: `WW_PREFIX_TURN_STEPS=0`, `WW_HEAD_PARALLEL_MIXED=1` from production.env)

Planning half H1 at `--clients 3` (6 task hashes per run). Fresh = a history seed this boot has not seen; replayed =
the same seed again (prompts restore from the first run). With `MIXED=1` both regimes give the same text
([head-parallel mixed](../../reports/head-parallel-mixed-20261211.md)), so every pair must match:

| Run | Flag | History seed | Regime | Compared with |
|---|---|---|---|---|
| IA | off | 20261219 | fresh | IB |
| IB | on, ROWS 1024 | 20261219 | replayed | IA |
| IC | on, ROWS 1024 | 20261220 | fresh: the slicing test (must slice > 0 chunks) | ID |
| ID | off | 20261220 | replayed | IC |
| IE | off | 20261221 | fresh | IF (regime control) |
| IF | off | 20261221 | replayed | IE |

- IE ≠ IF: the regime itself moves text; the I step is inconclusive. Stop and report.
- IE = IF and IC ≠ ID: an interleave defect. Stop; locate with the GPU test's scenarios.
- `summ.py --identity` prints the verdict; `DIFFER` stops the session.

### Step P: the T = 1 bracket (production's turn steps, `WW_PREFIX_TURN_STEPS=1` flipped on every arm)

- Prime: one pass of H1 and H2 with the flag off, seed base 9001 (untimed), so every arm's first requests restore the
  same prefixes.
- Arms in order, each both halves with its own seed base (1001–1007): C1, X1024a, X512a, C2, X512b, X1024b, C3.
  - X1024: `WW_PREFILL_INTERLEAVE=1 WW_PREFILL_INTERLEAVE_ROWS=1024` (cap 250 ms per chunk, the default).
  - X512: ROWS 512.
- Every arm runs its own seed base, so no arm replays another's text (a same-seed repeat would restore every turn
  and slice nothing). Two samples per X setting, A/B/A controls around them.

### Step T: closed loop

H1 at `--clients 3`, T = 1, `--user-delay 2 --resend exact`, turn steps on; arms TC1, TX1, TC2, TX2 (X1024 unless
`TX=` names another setting), seed bases 2001–2004. Measures user-turn TTFT with a think time before every user turn.

## 2. Records per run

`summ.py` (and `analysis/c3_split.py`) on `<label>.jsonl`, `.engine.log.gz`, `.metrics-before.json`,
`.metrics-after.json`:

| Measure | Source |
|---|---|
| Per-client decode tok/s, its mean | `c3_split.py` (app_build's per-task decode rate folded by decode seconds) |
| Aggregate tok/s | session tokens / wall over both halves |
| Others-prefilling share of decode time | `c3_split.py` (10 ms grid) |
| TTFT by class: prefilling (≥ 1,024 computed rows), user, tool | per-request rows |
| Fallback rate, chunks / eligible, yields, early finishes by reason, delay | `/metrics prefill_interleave` deltas |
| Task hashes | app_build summary |
| VRAM floor, Xid, fatal lines | warm bracket (W), `session.sh` `fault` after every run |
| Host | power cap and GPU clocks at the session start (`session.log`) |

## 3. Gates

| Gate | Check |
|---|---|
| GPU identity (G) | test passes: every arm's tokens, KV, DSpark snapshots and decoder tokens equal the off arm; the on arms paused |
| Guards (W) | plan1 hash equal across C / X1024 / C; c6 and app inside the warm bracket's band |
| C3 identity (I) | the three pairs equal; IC sliced chunks |
| Mechanism | X arms: `chunks / eligible_chunks` ≥ 0.9 (session F: ~0.5), yields > 0; controls count nothing |
| Faults | no new Xid, no fatal line, no OOM retry burst (`errors.oom_retries` per arm) |

## 4. Verdict rule

**Keep** (a candidate for promotion) when all hold:

- identity: G, W's plan1 and the I pairs;
- per-client decode **and** aggregate tok/s above both neighbouring controls in both samples of the setting, outside
  the controls' spread (quote it; ±8 % is the band for two samples);
- no clear regression: C1 / C6 guards flat, VRAM floor, faults.

**TTFT:** the TTFT of prefilling requests is expected to rise (model: +9 % at ROWS 1024 and +22 % at ROWS 512 per
2.6k tail). The report states the trade explicitly: tok/s gained per client against seconds of TTFT added per
prefilling request and per user turn (step T). A rise above 30 % of the controls' prefilling TTFT is a regression.

A gain inside the noise is "not shown". The model predicts +0.5–1.5 % per client (note §6), so "not shown" is the
likely outcome. Then record the mechanism (counters, overlap share, TTFT cost) and park with the reopen direction of
note §6 (decode rows in the prompt forward).

## 5. Commands

From the worktree, after G's prerequisites (the image built, production may keep serving until the script stops it):

```bash
cd /home/theo/src/ww-interleave
R=benchmarks/results/agents/interleave-revival-20261219
WW_IMAGE=white-whale:3b7f12b nohup env -u SHELLOPTS bash $R/session.sh > $R/session.out 2>&1 &
```

- No arguments run G W I P T; single steps: `session.sh G`, `session.sh W I` (I, P and T need W in the same run).
- Exit 75: another job holds the GPU lock (`LOCK_WAIT=<s>` waits).
- Poll every ≤ 60 s with one check: `tail -3 $R/run/session.log`.
- Results: `$R/run/table.md` (written at the end), `session.log`, per run the four files above, `W/` (warm bracket
  report), `G.log`.
- Restore: the exit trap restores production; the last line of `session.out` is `production: up` or
  `production: DOWN`. Afterwards delete the warm bracket's tier for this image (`~/.cache/white-whale-bracket/<image
  id>`).

## 6. Time budget

| Step | Estimate |
|---|---|
| G (model load, five arms of a 37k prompt beside a decoder, two short prompts) | ~12 min |
| W (boot, cold 404k prime, app and plan1 primes, three arms × plan1 + app + c6) | ~50 min |
| I (six H1 runs at C3, greedy) | ~45 min |
| P (prime + seven arms × two halves at C3, T = 1) | ~110 min |
| T (four closed-loop H1 runs) | ~35 min |
| **Total** | **~4 h 15 min**; stop at 5 h. To shorten: drop `app` from W and step T first |

## 7. Stop rules

- A new Xid, a fatal line, a dead engine, a failed client, a flag flip that does not verify, or an identity
  `DIFFER` stops the session (`session.sh` exits; the trap restores production).
- No re-runs to chase a number. A third sample is a new plan entry.

## 8. Trimmed order (2026-12-19, coordinator: 1.5–2 h)

Replaces sections 1 and 6 for this session (the model predicts +0.5–1.5 % per client, so the 4 h order is not run):

| Step | What | Estimate |
|---|---|---|
| G | GPU identity test, unchanged | ~12 min |
| H | One held cold boot (`warm_bracket.sh PRIME=none HOLD=1`, fresh tier), no guard phases | ~8 min |
| I | Identity, H1 at C3 greedy: IA off fresh / IB on replayed (seed 20261219), IC on fresh / ID off replayed (seed 20261220); the IE / IF control is dropped | ~30 min |
| P | Untimed prime (H1, T = 1, seed base 9001), then C1 X1 C2 X2 C3 on H1 at C3, T = 1, seed bases 1001–1005, turn steps on, X = ROWS 1024 | ~42 min |
| T | Closed loop TC1 / TX1, only if the budget allows | ~15 min |

- The four round-2 levers are on at boot (`BOOT_ENV`) and set in every flip: production defaults since `3688164`.
- Production's `WW_X_PUSH_EARLY=2` is not on this branch: every arm and control runs without it.
- Launch: `WW_IMAGE=white-whale:3b7f12b nohup env -u SHELLOPTS bash $R/session.sh > $R/session.out 2>&1 &` (no
  arguments = G H I P).
