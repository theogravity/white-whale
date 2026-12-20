<!-- status: promoted
conclusion: Promoted 2026-12-20 (white-whale:2b0892a, merged into main; qualification: essays' cold prime 226.7 -> 159.4 s, decode and plan1 flat, hashes identical, GPU test passes). Measured 2026-12-20 (session prime-regression, branch experiment/prime-regression, not merged). The six-client 404k cold prime of white-whale:3688164 (224-227 s against 181.7 s on 12-15) is a pool-churn storm caused by the pair WW_PROMPT_SYNC_DIET + WW_PROMPT_FUSE_CHAIN: either off restores it (169.5 s). Inside diet chunks the full-slot capacity checks freed the pooled transients the next layers re-allocated (68k allocations, 16k meminfo invalidations, 4.4k retries). Fix (image white-whale:2b0892a): diet chunks keep the pool (a shortfall evicts a slot) and reuse a fenced idle buffer on OOM. Prime 160.2 / 160.2 s (-29 % against production, -11.6 % against all levers off), hashes identical; single cold prompts 60k -2 %, 196k flat, hashes identical. Planning, decode guards and the essays not measured.
link: ../../benchmarks/reports/prime-regression-20261220.md
-->
# Six-client cold prime regression (2026-12-20)

> **Correction (2026-12-20, later the same day):** the fix was qualified against production and promoted
> (`white-whale:2b0892a`, merged into `main`;
> [report sections 7–8](../../benchmarks/reports/prime-regression-20261220.md#7-addendum-2026-12-20-0800--0827-pst-qualification-against-production)).
> The text below is unchanged.

Why the six-client 404k cold prime got 25 % slower after the prefill round-2 levers, with the evidence from the
comparison runs and the ranked hypotheses. For whoever brackets the prompt levers or changes the transient pool or the
scratch recovery. Code references are `main` `aea8abf9` (= image `white-whale:3688164` plus records).

## 1. The numbers

Fixture: `six_streams.py --seed 26611502719397 --input 404000 --output 128 --rounds 1`, six concurrent 404k prompts,
round-robin order, fresh prefix tier, first request after the boot warm-up. Sources: `cmp/N*.prime.jsonl`,
`cmp/N*.meta` and `run.log` of the two sessions (raw data in the worktrees `/home/theo/src/ww-cmp2` and `/tmp/ww-cmp`).

| Run | Image | Prime wall (s) | Mean first token (s) | First-token spread (s) | Hashes |
|---|---|---:|---:|---:|---|
| cmp-1214 N1 (2026-12-15) | `6e82f9a` | 181.7 | 180.1 | 0.17 | = reference |
| cmp-1214 N2 | `6e82f9a` | 181.9 | 180.1 | 0.18 | = reference |
| cmp-20261220 N1 | `3688164` | 227.6 | 225.9 | 0.18 | = reference |
| cmp-20261220 N2 | `3688164` | 227.2 | 225.5 | 0.18 | = reference |
| vLLM V1 / V2 (12-15) | — | 195.0 / 190.8 | | | |
| vLLM V1 (12-20) | — | 202.0 | | | |

- The regression repeats: N2 is within 0.2 % of N1.
- Ambient explains at most a few percent: vLLM moved +3.6 % between the dates. Both native sessions ran at the
  225 W CPU cap (`cpu_power_cap_uW=225000000` in the 12-20 meta).
- The second cold 6 x 404k prefill of the same runs (coding phase, wave 0, the same seed through `long_decode.py`)
  got faster:

| Second cold 6 x 404k prefill (server `prefill ... seconds`) | 12-15 (`6e82f9a`) | 12-20 (`3688164`) |
|---|---:|---:|
| Per-request prefill time | 178.7–179.3 s | 160.0–160.7 s |
| Wave 0 wall | 188.6 / 189.7 s | 169.0 / 168.3 s |
| Scratch recoveries in the window | 1 | 0 |

So the levers speed up a six-session prefill by ~10 %, as they did single prompts. Only the first large prompt
after boot is slower.

## 2. What differs in the prime

`/metrics` before and after the prime (`metrics_before` / `metrics_after` in `N*.prime.jsonl`):

| Counter (prime delta) | 12-15 N1 / N2 | 12-20 N1 / N2 |
|---|---:|---:|
| `scratch_recoveries` (= `errors.oom_retries`) | 4 / 1 | 4,396 / 4,395 |
| `meminfo_cache.invalidations` | 955 / 971 | 16,211 / 16,193 |
| `expert_cache.cold_from_cache` | 759 / 795 | 33,254 / 33,147 |
| `step_time_ms.mean` | 2,725 / 2,719 | 3,418 / 3,406 |
| `batch_steps`, `prompt_tokens`, prefix stores (84), `processed_tokens` | equal | equal |
| `prompt_sync_diet_pool_allocations` | (no counter) | 68,684 / 68,962 |

- The storm on 12-20 (N1 server log, prime window 08:51:24–08:55:12 UTC): 4,396 lines
  `scratch recovery: pooled-scratch device=0 needed 240 MiB, evicted 0 slots`.
  - All of them on the owner GPU (engine device 0 = host GPU 1).
  - About 20 per second for the whole prime: 706 / 1,220 / 1,201 / 1,197 per minute.
  - About 21.4 per 12,288-row chunk. The fused FFN layers are 19.3 per chunk (`prompt_fuse_chain.ffn_layers`
    3,960 / 205 chunks).
- 240 MiB is `[12,288, 5,120]` fp32: the shared-expert output `shared_out`, the largest pooled buffer of a prompt
  layer.
- The 12-15 prime had 4 recoveries at its start. They evicted 39, 104 (a 752 MiB `MoE allocation OOM`) and 150
  expert slots, then none for the rest of the prime. On 12-20 no recovery evicted a slot.
- The pool churns. The prime made 68,790 fresh pool allocations (336 per chunk); the second cold wave made 2,734
  (12 per chunk) (`N1.metrics-{boot,prime,coding}.json`).
- GPU 1 ran fuller and less busy (`N1.smi.csv`):

| Window | Used MiB on GPU 1 (median) | Util GPU 1 / GPU 2 | Power GPU 1 |
|---|---:|---:|---:|
| 12-15 prime | 95,373 | 82 / 69 % | 449 W |
| 12-20 prime | 96,542 | 72 / 54 % | 379 W |
| 12-20 second cold wave | 95,724 | 88 / 77 % | 487 W |

- Not different:
  - client start-up: all six first tokens arrive within 0.18 s, and the whole delta is engine prefill time;
  - prompt order: round-robin on both dates;
  - the prefix store: 84 stores, 12.9 GB, the same land counts;
  - VRAM after boot: GPU 1 has 10.1–10.5 GiB free on both dates.
- `WW_PREFILL_TIMING` was off in both sessions, so there is no per-chunk phase split.

## 3. How a 240 MiB retry runs

Production: `WW_ASYNC_TRANSIENTS=0`, `WW_RESERVE_ON_FAIL=1`, `WW_SCRATCH_PREFLIGHT=1` (buffers ≥ 256 MiB only),
`WW_SCRATCH_RECOVERY_MARGIN_MIB=512`, `WW_TRANSIENT_POOL_MIB=12288`.

1. `Runtime::buffer` (`src/runtime.rs`) finds no ready idle buffer (`Pool::checkout`, behind the lifetime fence) and
   allocates a new one.
2. A 240 MiB buffer is under the preflight size, so `new_plain_scratch` allocates optimistically.
   `ds_alloc_f32` (`native/dense.cu`) collects the deferred frees, retries once, and returns OOM.
3. `ScratchAttempt::Reservation` calls `reserve_plain_scratch`. The pressure pass frees idle pooled buffers first,
   up to request + 512 MiB, and evicts LFU expert slots only if that is not enough. Then `cudaMalloc` runs again.
4. Every pass invalidates the meminfo estimate, and the freed idle buffers are allocated again by later layers.

The combo session's traced planning arms (`WW_SCRATCH_RECOVERY_TRACE=1`;
`benchmarks/results/agents/prefill-round2-combo-20261219/bracket/PA.server.log`) show the cycle:

- before a retry, the pool held 1.0–3.2 GiB of idle buffers and physical free was 37–232 MiB;
- the retry freed 0.6–2.3 GiB of them (256 idle buffers down to 22 in one case) and no slot;
- the next layers allocated those sizes again.

The idle buffers are the wrong sizes, or still behind their fence when the 240 MiB request comes. The pass keeps
the pool and the expert cache where they are, so the next layer retries again.

## 4. Hypotheses, ranked

| # | Hypothesis | For | Against / open |
|---|---|---|---|
| H1 | **First-prime pool trap.** The round-2 levers add owner-GPU working set: CPU run-ahead without the per-layer syncs (sync diet), the BF16 `y` plus slice-wise finish (fusion), the per-slice x push, the SM route read-back buffer. The 240 MiB allocation then misses, and each retry frees idle pool buffers instead of evicting slots. Slack never appears, so the cycle repeats every fused layer for the whole prime. | Signature as in section 2; the 12-15 prime escaped through its first evicting retries; the combo session's planning had the same pattern (45 retries control, 264 all four, 318 `WW_ROUTE_READ_SM` alone; all 240 MiB-class, all `evicted 0`) | Why the second cold wave (same sizes, more resident experts: 12,902 vs 11,843) escapes is not shown. Its pool kept its buffers (12 allocations per chunk), so the trap depends on the pool state at the start of the first prompt |
| H2 | **No single flag is the cause.** The trap is a threshold: every lever that adds working set on GPU 1 can push the first prime over it. | Planning: fusion and `WW_ROUTE_READ_SM` each raise retries on their own; the control already retries the same 240 MiB buffer (17 of 45) | Needs the one-off arms |
| H3 | Changes between `6e82f9a` and `3688164` other than the five flags (vision, boot progress, recovery log line) | 142 commits | VRAM after boot is equal; the flags-off arm decides |
| H4 | Ambient (power cap, clocks, page cache) | vLLM +3.6 % | The second cold wave got faster on the same boot |

Rejected from the data:

- Per-session buffers. `retired_shared` is one slot per device (`DeviceCache::retired_shared`), not per session.
  The retries are on one device and one size, not six.
- Client start-up and round-robin order (section 2).

## 5. Fix candidates (all allocation-only: KV bytes and outputs unchanged)

| Candidate | Change | Risk |
|---|---|---|
| F1 | In a prompt phase, let a refused pooled-scratch allocation evict expert slots for the request + margin before reclaiming idle pool buffers. Gate: the reclaim-then-reallocate pattern repeats (more than N retries per chunk), or always while a prompt runs | Cold prompts load more experts from the host (the 12-15 prime evicted ~290 slots and was the faster one) |
| F2 | Reuse instead of free: on a refused allocation, wait for an idle buffer of sufficient size behind its fence and reuse it (`Pool::reuse_after_oom`, used today only with `WW_ASYNC_TRANSIENTS=1`) | One fence wait per retry, still a host wait |
| F3 | `WW_TRANSIENT_FLOOR_MIB` (exists, runtime): tops every GPU up to the floor at each prompt chunk | Its pressure pass also reclaims idle buffers first; +2.4 % prime at 768 on the 1017 pack |
| F4 | Disable the culprit lever for steps with several prefilling sessions | Loses the 10 % second-wave gain; proposal only |

## 6. GPU plan

[benchmarks/harness/plans/prime-regression-20261220.md](../../benchmarks/harness/plans/prime-regression-20261220.md).
Every arm needs its own cold boot: the trap needs the post-boot pool state, and a runtime flip after one prime
measures the second-wave regime.

## 7. Update 2026-12-20: N2 and GPU step A

- **N2 repeats N1** (session cmp-20261220, same image): prime 227.2 s; 4,395 pooled-scratch retries in the prime,
  all `evicted 0 slots`.
- **Step A** (session prime-regression-20261220, `white-whale:3688164`, one cold boot per arm, the comparison's boot
  settings; [raw table](../../benchmarks/results/agents/prime-regression-20261220/table-A.md)):

| Arm | Levers off | Prime wall (s) | Retries | Pool allocations | Min free MiB GPU 1 |
|---|---|---:|---:|---:|---:|
| C1 / C2 / C3 | none (production) | 224.2 / 226.7 / 224.5 | 4,330–4,481 | 65,845–73,099 | 8–22 |
| OFF | all five | 181.3 | 7 | — | 556 |
| nSD | `WW_PROMPT_SYNC_DIET` | 169.7 | 249 | — | 70 |
| nFC | `WW_PROMPT_FUSE_CHAIN` | 169.4 | 4 | 1,014 | 1,466 |
| nRS | `WW_ROUTE_READ_SM` | 226.0 | 4,275 | 66,451 | 34 |
| nHB | `WW_HOT_BEFORE_COLD` | 230.4 | 4,507 | 73,188 | 56 |
| nXP | `WW_X_PUSH_EARLY` | 226.1 | 4,394 | 68,113 | 8 |

- Every arm: prime hashes = `PRIME_REF`, no fatal line, Xid 0 → 0.
- **Verdict:**
  - The culprit is the pair sync diet + fusion. Either lever off removes the storm, and the prime then runs 6.5 %
    faster than all five off (169.5 against 181.3 s).
  - `WW_ROUTE_READ_SM`, `WW_HOT_BEFORE_COLD` and `WW_X_PUSH_EARLY` play no part.
  - H1 holds in the narrowed form: fusion adds the working set, and sync diet's run-ahead makes the retries recur. H2
    (a threshold any lever can cross) is rejected for this fixture.
- The fix (section 5, F2) is built on `experiment/prime-regression`. It acts inside sync-diet chunks; measured in
  step B.

## 8. Update 2026-12-20: the fix

[Session report](../../benchmarks/reports/prime-regression-20261220.md), sections 3–4.

- **Fix 1 (F2 of section 5)** alone, image `white-whale:5dbb359`: retries 4,400 → 168–219, but 52k–69k pool
  allocations remain. Prime 216.4 / 206.2 s.
- **The churn source** was not the retry. In a diet chunk free VRAM sits under the 1,536 MiB expert headroom.
  `reclaim_rank_headroom` (full slots, `WW_FULL_RECLAIM` on by default) then frees idle pooled transients at every
  expert upload. The next layers allocate them again, and the meminfo estimate is invalidated each time.
  - The rank-shard path never reclaims, for this reason ("one device sync per layer", the comment in
    `src/moe.rs`).
  - A global `WW_FULL_RECLAIM=0` was rejected in the past (ledger, rounds 34–35): decode then holds the prompt-sized
    buffers and the cache thrashes.
- **Fix 2** (`sync_diet::keeps_pool`): the full-slot check keeps the pool only while a diet chunk runs. A shortfall
  evicts a slot; decode keeps the reclaim. `/metrics` `prompt_sync_diet_pool_kept` counts the checks that would
  have reclaimed (492 in prime G1).
- **Both fixes**, image `white-whale:2b0892a`:
  - prime 160.2 / 160.2 s, 2–4 retries, 192–198 pool allocations, GPU 1 floor 1,146–1,326 MiB;
  - prime hashes identical;
  - single cold prompts 60k 4.02 s against 4.10–4.12 s, 196k 12.73 / 12.75 s against 12.78–12.81 s, hashes
    identical.
- **Section 4 corrected:** H1 holds with the capacity-check reclaim as the cycle, not the scratch retry. H2 is
  rejected.
