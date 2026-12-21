# Plan: turn-rows (2026-12-20)

> Record copied to main 2026-12-20; code and raw data stay on branch `experiment/turn-rows` (not merged).

GPU plan of the turn-rows study: fewer prompt rows recomputed per agent turn on planning C3. For whoever works on the
multi-client planning gap to vLLM. Design and the CPU measurement: [turn-rows note](../../../docs/notes/turn-rows-2026-12-20.md).
Driver and raw data: [results/agents/turn-rows-20261220/](https://github.com/theogravity/white-whale/tree/experiment/turn-rows/benchmarks/results/agents/turn-rows-20261220/).

## 1. Question

Does a smaller turn-clip gap for assistant starts (`WW_PREFIX_TURN_MIN_GAP=256`) with end clips kept at the default
gap (`WW_PREFIX_TURN_END_GAP=1024`, new, branch `experiment/turn-rows`) cut the computed prompt rows per request and
the prefill stall on planning C3 at T = 1, with restores still equal to cold prefill?

CPU model (note §3): rows per later request −17 % (production regime), modelled prefill seconds per later request −9 %,
aggregate ceiling below the ±5 % control spread. The bracket can show rows and TTFT; the aggregate is a guard.

## 2. Arms

One image, `white-whale:<sha>` of `experiment/turn-rows` (never `LATEST=1`). One cold boot per arm (held, fresh private
tier), harness pins at boot, arm flags by runtime flip after the identity run.

| Arm | Flags (flip) |
|---|---|
| C1, C2 | `WW_PREFIX_TURN_STEPS=1 WW_IDLE_OWN_OUTPUT=1` (production's schedule; gaps at their defaults) |
| X | C + `WW_PREFIX_TURN_MIN_GAP=256 WW_PREFIX_TURN_END_GAP=1024` |
| K | X flags on a fresh boot: cold re-sends of X's picks |

## 3. Steps per arm (`session.sh Q<arm>`)

| Step | What | Timed |
|---|---|---|
| plan1 | Identity: planning task 1 greedy, C1, harness pins (turn steps off): task hash `621a01bf3ed2` | no |
| flip | Arm flags (idle engine) | – |
| c3a, c3b | Planning set, C3, T = 1, seed base 1000 then 20261210 (each fresh in the arm's namespace) | yes |
| ud1 | Agent-turn closed loop: H1 greedy C1, history 40,000, user delay 2 s, exact re-send | yes |
| cold | Cold ~60k prompt (`19000,602041`) after a 5k warm-up | yes |
| tier | Private tier bytes; VRAM sampled each second during the hold | – |

Step K: `resend.py pick` takes, per H1 task, X's first `ud1` request restored at the previous request's
`last_prefix` less than 1,024 rows above the previous restore (a clip the default gap cannot select); `resend.py send`
re-sends each verbatim on a fresh X boot; output hash and prompt length must equal the warm run.

## 4. Gates and keep rule

- **Identity:** plan1 `621a01bf3ed2` on every boot; K: every pick restored 0 (or at most a chunk multiple below the
  pick's last full chunk) with the warm run's output hash.
- **Xid:** unchanged after every step (driver stops otherwise); no fatal engine line.
- **Keep:** bit-identical (above), rows per later request down outside the C1 / C2 spread, TTFT of later requests not
  worse; no regression in the guards (aggregate and per-client within the ±5 % control spread, ud1 tool / user median,
  cold 60k within 2 %, VRAM floor, tier bytes).
- **Replay trap:** each seed base runs once per tier; C2 has its own boot.

## 5. Commands and budget

```sh
cd /home/theo/src/ww-turnrows/benchmarks/results/agents/turn-rows-20261220
WW_IMAGE=white-whale:<sha> nohup env -u SHELLOPTS bash session.sh > session.out 2>&1 &   # exit 75: GPU busy, retry
python3 summ.py --table run > run/table.md
```

~25 min per Q arm (boot ~5, plan1 ~2, two C3 runs ~6 each, ud1 ~4, cold ~1), ~8 min for K: ~85 min.

## 6. Amendment (2026-12-20 19:25 PST): part 2

`session.sh` ran Q C1 / X / C2 as planned. Two steps failed without touching the bracket:

- the cold ~60k step: `python3 -I` hides `tools/six_streams.py` from `tools/cold_prefill.py`;
- step K found no pick: at C1 with a 2 s user delay the idle own-output replays restored every X turn, so no request
  restored at a new-gap clip.

`part2.sh` (one GPU lock):

| Boot | What |
|---|---|
| A | Runtime arms C1 / X / C2 / X2 on one held boot: 5k warm-up and one cold ~60k prompt each (own seed); then on X the planning set greedy at C3 (`g3-X`, `WW_HEAD_PARALLEL_MIXED=1` as production) with transcripts; `resend.py pick --log`: up to 3 requests restored at a turn clip less than 1,024 rows above the previous restore |
| K0–K2 | One fresh X boot per pick: the pick re-sent verbatim as the first request; restored 0, same prompt length and output hash |

## 7. Amendment (2026-12-20 19:55 PST): cold guards before a promotion (part 3)

Asked by the coordinator after the bracket: is the unmeasured cold cost flat? `guard.sh`, image `white-whale:20e42c1`,
C / X / C, one cold boot per arm (fresh tier), production.env + harness pins + production's turn settings
(`WW_PREFIX_TURN_STEPS=1 WW_IDLE_OWN_OUTPUT=1`), X adds the two gaps at boot. Per arm, timed:

| Step | What |
|---|---|
| 1 | One 64-token warm-up, then the six-client 404k cold prime (`six_streams.py`, the cmp seed): wall, first and last first token, output hashes |
| 2 | The 25.6k six-client shared-prefix edits, wave 0 (`edit_scaling.py --clients 6 --waves 1 --vary 7`) |
| 3 | A cold multi-turn prompt (`multiturn.py build`: a planning task's tool loop after ~100k of frozen agent history; 97,471 tokens, ~21 assistant turns in its last chunk), greedy 128 tokens: TTFT, clip steps |

Keep rule (coordinator): identical outputs where the schedule is unchanged, and no cold row slower than both controls
outside noise. Pass: promote as previous promotions; any regression: do not promote, record.
