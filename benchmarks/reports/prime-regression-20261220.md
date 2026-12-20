# Session prime-regression: the six-client cold prime after the round-2 levers (2026-12-20)

Record of the investigation into the slower six-client 404k cold prime on `white-whale:3688164`: attribution and fix.
Design and evidence: [note](../../docs/notes/prime-regression-2026-12-20.md); plan:
[prime-regression-20261220](../harness/plans/prime-regression-20261220.md); raw data:
[results/agents/prime-regression-20261220/](../results/agents/prime-regression-20261220/) (`table-all.md`).

- **Branch:** `experiment/prime-regression` from `main` `aea8abf9`. Not merged, not promoted; production unchanged.
  - The images were built from the branch before its rebase onto `main` `b503ada4` (records only).
  - `git diff 2b0892a1 HEAD -- src native` is empty.
- **Host:** 2026-12-20 05:36 – 07:44 PST, three driver runs; CPU cap 225 W, stock GPU clocks; Xid 0 → 0; no fatal line.
- **Images:**

| Image | What |
|---|---|
| `white-whale:3688164` | production, the control |
| `white-whale:5dbb359` | fix 1: OOM reuse |
| `white-whale:2b0892a` | fix 1 + fix 2: the pool is kept in diet chunks |

Both fix images built with `LATEST` not set, after `tools/test_all.sh` passed.

## 1. The regression is real

| Run | Image | Prime wall (s) | Retries in the prime |
|---|---|---:|---:|
| cmp-1214 N1 / N2 (2026-12-15) | `6e82f9a` | 181.7 / 181.9 | 4 / 1 |
| cmp-20261220 N1 / N2 | `3688164` | 227.6 / 227.2 | 4,396 / 4,395 |
| This session C1–C5 | `3688164` | 224.2 / 226.7 / 224.5 / 226.4 / 227.0 | 4,302–4,481 |

- Only the first large prompt after boot is affected. The second cold 6 x 404k wave of the comparison runs is 10 %
  faster than on 12-15 (prefill 160.0–160.7 s against 178.7–179.3 s).
- Prime hashes equal `PRIME_REF` on every run.

## 2. Attribution (step A, one cold boot per arm, `3688164`)

| Arm | Levers off | Prime wall (s) | Retries | Pool allocations | Meminfo invalidations | Min free MiB GPU 1 |
|---|---|---:|---:|---:|---:|---:|
| C1 / C2 / C3 | none | 224.2 / 226.7 / 224.5 | 4,330–4,481 | 65,845–73,099 | 15,481–15,913 | 8–22 |
| OFF | all five | 181.3 | 7 | — | 950 | 556 |
| nSD | `WW_PROMPT_SYNC_DIET` | 169.7 | 249 | — | 1,888 | 70 |
| nFC | `WW_PROMPT_FUSE_CHAIN` | 169.4 | 4 | 1,014 | 130 | 1,466 |
| nRS | `WW_ROUTE_READ_SM` | 226.0 | 4,275 | 66,451 | 15,935 | 34 |
| nHB | `WW_HOT_BEFORE_COLD` | 230.4 | 4,507 | 73,188 | 16,274 | 56 |
| nXP | `WW_X_PUSH_EARLY` | 226.1 | 4,394 | 68,113 | 16,235 | 8 |

- **Culprit:** the pair sync diet + fusion. Either one off removes the storm. The other three levers play no part.
- **Mechanism:**
  - With the expert cache at its budget after boot, free VRAM on GPU 1 sits under the 1,536 MiB expert headroom.
  - The full-slot capacity check of every expert upload then frees idle pooled transients (`reclaim_rank_headroom`
    under `WW_FULL_RECLAIM`, on by default) instead of evicting a slot.
  - The next layers allocate those buffers again: 336 pool allocations per chunk against 5 with fusion off.
  - Each reclaim also invalidates the meminfo estimate; refused 240 MiB allocations add the retries.
  - Fusion adds the working set; sync diet's run-ahead keeps more of it in flight.
  - Details: [note, sections 3 and 8](../../docs/notes/prime-regression-2026-12-20.md#8-update-2026-12-20-the-fix).

## 3. Fixes (steps B–D)

| Arm | Image | Prime wall (s) | Retries | Pool allocations | OOM reuses | Meminfo invalidations | Min free MiB GPU 1 |
|---|---|---:|---:|---:|---:|---:|---:|
| C4, C5 | `3688164` | 226.4, 227.0 | 4,302, 4,400 | 67,069, 69,351 | — | 15,906, 16,230 | 14, 42 |
| F1, F2 | `5dbb359` (fix 1) | 216.4, 206.2 | 219, 168 | 68,763, 52,226 | 4,402, 3,344 | 16,238, 12,345 | 106, 58 |
| **G1, G2** | **`2b0892a` (fix 1 + 2)** | **160.2, 160.2** | **2, 4** | **192, 198** | 2, 2 | **45, 36** | **1,146, 1,326** |

- **Fix 1** (`Pool::reuse_fitting_after_oom`): inside diet chunks, a refused plain allocation waits for a fenced
  idle buffer of a fitting size and reuses it before the scratch recovery. Retries 4,400 → ~200, but the pool still
  churns. −4 / −9 %: not enough alone.
- **Fix 2** (`sync_diet::keeps_pool`): inside diet chunks, full-slot capacity checks keep the pooled transients, and
  a shortfall evicts a slot. Prompt rank shards already work this way; decode keeps the reclaim.
- **Result:** with both fixes, prime 160.2 s in both samples:
  - −29 % against the five controls (224.2–227.0 s);
  - −11.6 % against all five levers off (181.3 s);
  - −11.8 % against cmp-1214 (181.7 s).

  It equals the second cold wave of the comparison runs (160.0–160.7 s), so the first prime now runs as the later
  ones do.
- **Identity:** prime hashes = `PRIME_REF` on G1, G2 and every other prime arm. Both fixes change allocation and
  residency only (no kernel, no arithmetic), so the prefix epoch is unchanged.

## 4. Single cold prompts

Boot as the prime arms; `cold_prefill.py --timing-only` 60k and 196k, seeds a (`602041` / `602042`) and b (`5817` /
`5818`).

| Arm | Image | 60k a / b (s) | 196k a / b (s) | 60k mean | 196k mean | Pool allocations |
|---|---|---:|---:|---:|---:|---:|
| PC1, PC2, PC3 | `3688164` | 4.15 / 4.10, 4.17 / 4.04, 4.14 / 4.05 | 12.91 / 12.71, 12.85 / 12.70, 12.86 / 14.01 | 4.12, 4.11, 4.10 | 12.81, 12.78, 13.43 | 790–1,648 |
| PF1, PF2 | `5dbb359` | 4.15 / 4.03, 4.14 / 4.04 | 12.85 / 12.94, 12.86 / 12.70 | 4.09, 4.09 | 12.89, 12.78 | 885–919 |
| **PG1, PG2** | **`2b0892a`** | **4.04 / 3.99, 4.05 / 4.00** | **12.80 / 12.65, 12.79 / 12.70** | **4.02, 4.02** | **12.73, 12.75** | 196–227 |

- The single-prompt gains are kept. Fix 2 is −2 % at 60k and flat at 196k, inside the ±8 % band.
- PC3's 196k seed b (14.01 s) is the slowest control prompt; the 196k verdict holds against PC1 / PC2 alone.
- Content and reasoning hashes are identical on all seven prompt arms.

## 5. Not measured

| Item | Why |
|---|---|
| Decode after the prime | The prime's 128-token tail rate is bimodal on both images (C 425–766, G 451–770 tok/s); no decode fixture was run |
| Planning (multi-turn) | Where the combo session saw 264 retries; not re-run |
| The essays' cold 400k prime | Also ~25 % slower in the comparison; not re-run |
| The GPU identity test of the fix paths | Allocation-only change; the prime and prompt hashes are the identity evidence |

The fixes ship with `WW_PROMPT_SYNC_DIET=1` and have no switch of their own.

## 6. Proposal

Merge `experiment/prime-regression` and roll `white-whale:2b0892a` once:

- planning and the decode guards (C6 404k, 25k) are measured against `3688164`;
- the comparison's essay phase is re-run.

Not applied tonight.

## 7. Addendum 2026-12-20 08:00 – 08:27 PST: qualification against production

Requested by the coordinator before a promotion. Raw data:
[results/agents/prime-regression-20261220/qual/](../results/agents/prime-regression-20261220/qual/) (`qual.sh`,
`bracket-P`, `bracket-G`). One `warm_bracket.sh` boot per image:

- `PRIME=cold`, `HOLD=1`, phases `c6,c1,25k,plan1`, arms `C C`;
- harness settings (`production.env` + pins, `WW_PREFIX_TURN_STEPS=0`);
- during the hold, the comparison's 400k essays fixture (`long_ctx.sh WORDS=127000 WAVES=2`, `SERVER=external`; its
  prime is pass 1).

Xid 0 → 0, no fatal line, every hash identical.

| Measurement | `3688164` (P) | `2b0892a` (G) |
|---|---:|---:|
| Prime (six-client 404k, first after boot) | 160.7 s | 160.5 s |
| Coding prime (C6 404k, cold) | 182.7 s | 182.6 s |
| **Essays' cold prime (pass 1)** | **226.7 s** | **159.4 s** |
| Essays decode, waves 1 / 2 (tok/s) | 326.4 / 310.3 | 327.8 / 313.0 |
| C1 step (ms), two arms | 17.57 / 17.62 | 17.46 / 17.50 |
| C6 step (ms) | 38.83 / 40.28 | 38.53 / 38.63 |
| 25k (tok/s) | 883.7 / 865.1 | 881.6 / 884.5 |
| plan1 (tok/s) | 189.14 / 189.74 | 189.14 / 189.49 |
| Hashes: prime, C6 18/18, C1 3/3, 25k 2/2, plan1 | ok | ok |
| plan1 output hashes | `621a01bf3ed2`, `dd2b3c97a903` | the same |
| Scratch retries, whole boot | 4,710 | 67 |
| Lowest free MiB in decode phases, GPU 1 / GPU 2 | 1,546 / 1,576 | 1,520 / 1,448 |

- **Decode and planning:** flat, inside the controls' spread (G's spread ≤ 0.33 %).
- **plan1 identity:** the plan1 hashes equal the pack-1214 session's plan1 references
  (`session-pack-1214-20261214/*/plan1.jsonl`). `61da3309f2d4` is the digest of the whole planning set, which this
  phase does not produce.
- **VRAM:** the lowest decode-phase reading is G's single 25k sample on GPU 2 (1,448 MiB; its other sample 1,630).
  The fix acts only inside diet chunks; the difference is sampler spread, and every reading is above the 1.4 GiB
  decode target.
- **Not as expected:** under the harness settings the first prime on production did not fall into the storm
  (160.7 s). It ran with production's own flags in section 2 (224–227 s). The essays' cold prime later on the same
  boot did fall into it (226.7 s, as in the comparison: 227.1 s). So the trap depends on the boot settings or the
  memory state, not on being the first prompt. Not isolated; the fix removes it in both cases.

**GPU identity (09:40 – 09:45 PST, `gputest.sh`):** `cuda_prompt_sync_diet_matches` passed in both runs. It compares
sync diet off / on / off: tokens and KV + DSpark snapshots at 4 checkpoints.

| Run | Settings | Time | Pool allocations, on arm |
|---|---|---:|---:|
| a | `production.env` | 83.5 s | 12 |
| b | `WW_MOE_HEADROOM_MIB=24000` | 104.8 s | 22 |

- Run b puts every diet-chunk capacity check under the headroom, so it takes the keep-pool branch. The test does not
  print `prompt_sync_diet_pool_kept`.
- Both ran with the 336-expert test plan of session owner-chain-fusion and no hot pin (`cold-test-plan.json`). The
  production plan pins 61 GiB of cold experts, over `tools/ww_build.sh`'s 32 GiB test cap: a first attempt with it
  crawled under the memory cap and was stopped after 23 min.
- Xid 0 → 0.

**Verdict:** identical outputs everywhere, no regression beyond noise, the prime and single-prompt gains held.
Promoted (section 8).

## 8. Promotion

| Step | What |
|---|---|
| Merge | `experiment/prime-regression` into `main`, `da755d8b`; `tools/test_all.sh` passed on the merged tree; CI green |
| Promote | `LATEST=1 deploy/build-image.sh promote white-whale:2b0892a` (a retag of the session-tested image; `white-whale:previous` = `3688164`, id `dd0247d0`; `latest` = id `15ed3218`) |
| Settings | Unchanged: the fix lives inside `WW_PROMPT_SYNC_DIET`, so no profile, compose, `production.env` or rotation-template change |
| Rollback | `tools/ww rollback` (→ `3688164`) |
| Roll | 2026-12-20 10:23 PST: `model-cli llm stop && model-cli llm switch white-whale` under the GPU job lock. Before it, the route-host-path session's restore had already started `latest`; the rotation tool restarted it |
| Checks | Container `white-whale` on id `15ed3218` (`WW_BUILD_REVISION` `2b0892a1`), `/health` 200; environment equal to the 05:34 rotation-tool record except `WW_BUILD_REVISION`; `/admin/flags` 111 runtime flags, the five prompt-path flags 1 / 1 / 1 / 1 / 2; `/metrics` carries `prompt_sync_diet_oom_reuses` and `prompt_sync_diet_pool_kept`; one chat through LiteLLM (`DeepSeek V4.1 Flash`): answer, `finish_reason` stop; Xid 0 |
