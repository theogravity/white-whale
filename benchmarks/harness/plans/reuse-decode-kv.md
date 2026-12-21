# Plan: reuse-decode-kv (2026-12-20)

> Record copied to main 2026-12-21; code and raw data stay on branch `experiment/reuse-decode-kv` (not merged).

GPU plan for decode-KV reuse: the next turn of an agent conversation restores the KV the decode wrote for the engine's
previous answer, as vLLM's prefix cache does, instead of recomputing it with the prompt kernels. For whoever decides
the promotion. Design: [reuse-decode-kv note](../../../docs/notes/reuse-decode-kv-2026-12-20.md). Driver and raw data:
[results/agents/reuse-decode-kv-20261220/](https://github.com/theogravity/white-whale/tree/experiment/reuse-decode-kv/benchmarks/results/agents/reuse-decode-kv-20261220/).

## 1. Question

Does `WW_PREFIX_OWN_OUTPUT_KV=1` (the existing option (a), with the review H1 fix of this branch) on top of
production's schedule raise planning C3 T = 1 throughput beyond the text noise, at equal quality, with nothing else
regressing?

- Turn-rows study ([note §2.1](../../../docs/notes/turn-rows-2026-12-20.md#21-previous-output-not-removable)): the
  re-sent previous response is 37–60 % of the rows a later planning request computes; prefill = 0.163 s + 0.102 ms per
  row per later request.
- Expected (estimate): later requests compute only the new message (~40 rows) in one step instead of two; prefill per
  later request ~0.35 → ~0.2 s; the C3 aggregate gain is bounded by the whole prefill overlap (≤ +5.4 % per client,
  mixed-step note §3): likely inside the ±10 % text noise. The closed loop and TTFT can show it.

## 2. Arms

One image, `white-whale:<sha>` of `experiment/reuse-decode-kv` (never `LATEST=1`). One held cold boot per arm (fresh
private tier), harness pins at boot (`WW_PREFIX_OWN_OUTPUT_KV=0` among them), arm flags by runtime flip after the
identity run.

| Arm | Flags (flip) |
|---|---|
| C1, C2 | `WW_PREFIX_TURN_STEPS=1 WW_IDLE_OWN_OUTPUT=1` (production's schedule) |
| X | C + `WW_PREFIX_OWN_OUTPUT_KV=1` |
| Q | quality boot, harness pins; `WW_PREFIX_OWN_OUTPUT_KV` flipped 1, then 0 |

## 3. Steps (`session.sh`)

| Step | What | Timed |
|---|---|---|
| T | `#[ignore]` GPU test `cuda_e2e_reuse_decode_kv` (production stopped): non-extending request off / on / off bit-identical; restored state at N = the decode-written state byte for byte (attention + DSpark window); derived fallback restores | no |
| plan1 | Identity per boot: planning task 1 greedy, C1, harness pins: `621a01bf3ed2` | no |
| c3a, c3b | Planning set, C3, T = 1, seed base 1000 then 20261210 | yes |
| ud1 | Agent-turn closed loop: H1 greedy C1, history 40,000, user delay 2 s, exact re-send | yes |
| c1 | Planning set, C1, T = 1, seed base 777 (a third seed: no seed repeats on a tier) | yes |
| e25 | 25.6k six-client edits, two waves (single-turn: hashes must equal C1's) | yes |
| Q: ON, then OFF | chained GSM8K (`quality_multiturn.py --chain 4 --n 200 --exemplars 8`), `own_recall.py` (8 × 20 turns, 20k document), `needles.py --seed 4102 --own-turn`, GSM8K-200 + HumanEval-164 (the vLLM stack's sandboxed probe), app default set greedy C1 (transcripts) | no |
| Q: ON only | harness needles 400k (`--seed 4102 --words 127000`) and 100k (`--seed 4102`) | no |

The multi-turn probes run ON first: an OFF run first would store exact snapshots of every turn, and ON's later turns
would restore those (exact wins) instead of the decode-written state.

## 4. Gates and keep rule

- **Identity (flag off unchanged):** plan1 `621a01bf3ed2` on every boot; T passes.
- **Identity (non-extending, flag on):** T part 1; probe ON = OFF item for item (ok, answer, output tokens) on 364
  single-turn items; harness needles ON = the comparison session's answers; e25 hashes X = C1 = C2.
- **Quality (new output class):** chained GSM8K and own_recall accuracy ON within ±2 points of OFF, one-sided flips
  ≤ 2:1; every own-turn needle as OFF; app transcripts: 0 bad tool arguments, the same `.py` parse rate ± 1 file.
- **Speed:** C3 aggregate of X above both controls at both seeds by more than the controls' spread, or the closed-loop
  session wall clearly lower; no regression outside the spread on per-client tok/s, C1 planning, ud1 TTFT, e25.
- **Xid:** unchanged after every step (driver stops otherwise); no fatal engine line.
- **Verdict:** promotion candidate only when quality and speed pass; a gain inside the noise is recorded, not promoted.
  No merge, no roll in this session.

## 5. Commands and budget

```sh
cd /home/theo/src/ww-reuse/benchmarks/results/agents/reuse-decode-kv-20261220
WW_IMAGE=white-whale:<sha> nohup env -u SHELLOPTS bash session.sh > session.out 2>&1 &   # exit 75: GPU busy, retry
python3 summ.py --table run > run/table.md
python3 qsumm.py run ../session-cmp-20261220/cmp > run/quality.md
```

| Part | Estimate |
|---|---|
| T (one model open, ~10 requests) | 10 min |
| Per speed arm: boot 6, plan1 3, c3a + c3b 18, ud1 5, c1 8, e25 4 | ~45 min × 3 |
| Q: boot 6, two halves of ~25 min, needles 6 | ~60 min |
| Total | ~3.4 h |

## 6. Amendment (2026-12-21, after the run)

- T moved to the end with a 25 min timeout: its first two attempts stalled in `Model::open` (the production cold plan
  pins ~61 GiB, over the build wrapper's 32 GiB test cap). The third used the 336-expert test plan of session
  router-early-fp8-push and passed.
- Q2 re-ran the probes run 1 lost to driver bugs (`needles.py` under `python3 -I`; no `EVALDATA`); Q3 added a second
  chained-GSM8K sample (exemplars from item 1,200).
