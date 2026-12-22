# Changelog

Production images, newest first, for operators who pick, upgrade or roll back an image: one entry per image with its
tag, date, change and record. Back to the [README](README.md).

- **Workstation tags:** `white-whale:<short sha>` tags are this workstation's per-commit promotions ([workstation](docs/workstation.md)).
- **Published versions:** tagged versions are published by the release workflow as `ghcr.io/theogravity/white-whale:<version>` ([pull a published image](docs/setup.md#pull-a-published-image)).
- **Release notes:** the workflow also creates the GitHub Release for the tag with the notes taken from this file's section for that version (`## vX.Y.Z`: add one above the table before tagging).

Each image is the previous engine plus the listed change. Any older tag is a rollback ([procedure](docs/operate.md#upgrade-and-rollback)).

Outputs at temperature 0 are bit-identical across all images, except for multi-turn prompts:

- from `white-whale:a4421c3` on, turn-boundary steps give a prompt with an assistant start in its last chunk a new cold schedule (deterministic, and equal whether restored or cold);
- again from `white-whale:34713c6` on: own-output end clips, with the same property;
- from `white-whale:c346924` on, decode-KV reuse: a request that extends one of the engine's previous answers restores
  the KV the decode wrote for it, so its output is no longer bit-identical to a cold prefill of the same prompt
  (deterministic for a given conversation; requests that extend no previous answer are unchanged).

Each row of the table leads with the promoted flag or the change; the lines after it give the effect, the identity checks, what else the image brings and the rollback.

## Unreleased

Images in production on the workstation since v1.5.0; the next release takes its section from here.

| Image | Since | Change | Record |
|---|---|---|---|
| `white-whale:9aa9b52` (= `latest`) | 2026-12-21 | API: three vLLM extensions the community benchmark llm-inference-bench relies on. `stream_options.continuous_usage_stats` (cumulative usage on every OpenAI chat chunk), `ignore_eos` (OpenAI chat: generate to the output limit) and `/metrics` in the Prometheus text format on request (`white_whale_*` families plus `vllm:*` compatibility aliases; `WW_METRICS_FORMAT`, default `json`, runtime-switchable); `prefill_ms_sum` / `prefill_count` added to the JSON.<br>**Effect:** the tool's aggregate within ±0.1 % of its Prometheus validation and ±1.3 % of the engine's JSON counter in all 12 cells (before: −9 to +28 %); decode and cold-prefill server validation available.<br>**Identity:** API layer only: planning `61da3309f2d4`; a continuous-usage stream and `ignore_eos: false` equal the plain request; JSON `/metrics` keeps every field for existing readers.<br>**Rollback:** `white-whale:c346924` (`tools/ww rollback`). | [session bench-compat](benchmarks/reports/bench-compat-20261221.md) |

## v1.5.0

Decode-KV reuse: `ghcr.io/theogravity/white-whale:1.5.0` (also `1.5`, `latest`), released 2026-12-21 (tag `v1.5.0`).
In production on the workstation as `white-whale:c346924` since 2026-12-21 (this release's engine code is identical to
that image; the commits after it change records, docs and deploy defaults only). Outputs at temperature 0 are bit-identical to 1.4.0 except for requests
that extend one of the engine's previous answers (below); image input and every API are unchanged.

- **Decode-KV reuse on by default** (`WW_PREFIX_OWN_OUTPUT_KV=1` in the profile and the published compose; engine
  default off; runtime-switchable, `=0` restores 1.4.0's behaviour): when the next turn of a conversation re-sends the
  engine's previous answer, the engine restores the KV its decode wrote for that answer, as vLLM's prefix cache does,
  and prefills only the new tokens. A miss after a chain of such restores costs one turn (the review-H1 fix).
- **Not bit-identical for those requests:** decode-written KV is not what a cold prefill of the same prompt writes, so
  a request that extends a previous answer gets a new output class (deterministic for a given conversation). Requests
  that extend no previous answer are unchanged: every single-shot fixture of the comparison suite and the decode
  matrix equals 1.4.0's output ([session cmp-20261221](benchmarks/reports/final-native-vs-vllm-20261221.md#output-identity)).
- **Measured:**

  | Measure | Before | 1.5.0 | Source |
  |---|---:|---:|---|
  | Planning C3, T = 1, aggregate (tok/s), two cold boots, comparison suite | 244.7 (2026-12-20, `3688164`) | 292.5 (288.8 / 296.2) | [session cmp-20261221](benchmarks/reports/final-native-vs-vllm-20261221.md#planning-c3-and-decode-kv-reuse) |
  | The same against vLLM (302.4, 2026-12-20, not re-run) | −19.1 % | −3.3 % | same |
  | Planning C3, T = 1, seed bases 1000 / 20261210, against same-session controls | 245.0 / 270.5 | 283.6 / 298.4 (+15.8 / +10.3 %) | [session reuse-decode-kv](benchmarks/reports/reuse-decode-kv-20261220.md#planning-c3-t--1) |
  | Prompt rows a later C3 request computes (mean) | 1,665–2,902 | 211 / 217 | same |
  | Agent turns, median TTFT, tool / user (s) | 0.175 / 0.199 | 0.144 / 0.193 | [session cmp-20261221](benchmarks/reports/final-native-vs-vllm-20261221.md#against-cmp-20261220) |
  | C1 / C6 404k decode, 25.6k edits, cold prefill | — | flat (within 1 %; identical outputs) | same |

  "Before" in the bracket rows is the mean of the two controls per seed base.

- **Real clients** (through LiteLLM, one multi-turn tool task each): omp restored the previous request's decode KV on 4
  of 4 later requests; Claude Code on 1 of 3, and the other two restored the previous request's whole prompt (derived
  fallback) ([addendum](benchmarks/reports/reuse-decode-kv-20261220.md#real-clients-through-litellm)).
- **Quality equal:** GSM8K-200 and HumanEval-164 item for item; chained GSM8K four pairs 788 / 800 off against 786 / 800
  on (flips 3 / 1); own-answer recall 80 / 80 both; own-turn needles 3 / 5 both
  ([quality](benchmarks/reports/reuse-decode-kv-20261220.md#quality-new-output-class)).
- **Rollback:** `WW_PREFIX_OWN_OUTPUT_KV=0` at runtime (`/admin/flags`) or in the env file, or 1.4.0
  (`white-whale:522d84e`, `tools/ww rollback`).
- **Benchmarks:** the White Whale columns of [BENCHMARKS.md](BENCHMARKS.md) were measured on this image (2026-12-21).

| Image | Since | Change | Record |
|---|---|---|---|
| `white-whale:c346924` | 2026-12-21 | `WW_PREFIX_OWN_OUTPUT_KV=1` (engine default off; runtime-switchable): decode-KV reuse. The next turn of a conversation restores the KV the decode wrote for the engine's previous answer (as vLLM's prefix cache does) and prefills only the new tokens; the review-H1 fix makes a missed snapshot cost one turn.<br>**Effect:** planning C3 T = 1 aggregate +15.8 / +10.3 % over same-session controls, later requests 211 / 217 prompt rows instead of 1.7–2.9k, their TTFT −56 / −64 %; closed loop, C1 planning decode and 25.6k edits flat. Claude Code and omp trigger it.<br>**Identity:** a new output class: requests that extend a previous answer are no longer bit-identical to a cold prefill; all others are (364 probe items, 400k needles, edit hashes). Quality equal (GSM8K, HumanEval, chained GSM8K, 20-turn self-recall, own-turn needles). Harness identity references pin it to 0.<br>**Rollback:** `WW_PREFIX_OWN_OUTPUT_KV=0` at runtime or in `models/.env`, or `white-whale:522d84e`. | [session reuse-decode-kv](benchmarks/reports/reuse-decode-kv-20261220.md) |

## v1.4.0

Cold prefill: `ghcr.io/theogravity/white-whale:1.4.0` (also `1.4`, `latest`). In production on the workstation as
`white-whale:522d84e` since 2026-12-20 (this release's engine code is identical to that image; the commits after it
change records, docs and deploy defaults only). Outputs at temperature 0 are bit-identical to 1.3.0 on every hashed
fixture; image input and every API are unchanged.

- **Seven prompt-path settings on by default** (each runtime-switchable, `=0` restores 1.3.0's path):
  `WW_PROMPT_SYNC_DIET`, `WW_PROMPT_FUSE_CHAIN`, `WW_ROUTE_READ_SM`, `WW_HOT_BEFORE_COLD`, `WW_X_PUSH_EARLY=2`,
  `WW_DEFER_CHECKPOINT_DECODER`, `WW_Q_EPILOGUE_BF16` ([CONFIGURATION.md](CONFIGURATION.md)); one table row each below.
- **Fix:** the first two together exhausted VRAM on a cold multi-prompt prime after boot (allocation retry storm,
  six-client prime 224–227 s); fixed inside `WW_PROMPT_SYNC_DIET` before this release
  ([session prime-regression](benchmarks/reports/prime-regression-20261220.md)).
- **Measured** (harness brackets against same-session controls, 2026-12-20; against vLLM:
  [BENCHMARKS.md, Since the comparison: v1.4.0](docs/notes/benchmark-history.md#since-the-comparison-v140-cmp-20261220)):

  | Measure | Before | 1.4.0 |
  |---|---:|---:|
  | Cold single-prompt prefill 60k / 196k (tok/s) | 13.1k / 13.6k | 15.3–16.0k / 16.0–16.1k |
  | Six-client 404k cold prime, last first token | 180.2 s | 157.0–158.7 s |
  | 400k essays, cold prime of six | 181.6 s | 159.4 s |
  | Decode C1 / C6 404k (tok/s) | — | flat: 316–317 / 583–586 (controls 306–316 / 582–586) |

  "Before": the cold prompts are the flags-off controls of 2026-12-19 (the 1.3.0 prompt path), the primes session
  cmp-1214 (2026-12-15). The 1.4.0 primes include `2b0892a` boots (essays: `2b0892a` only).

- **Not changed:** decode kernels, the prefix-tier key format (existing tiers stay valid), image input.
- **Merged, off by default:** `WW_ENGRAM_EARLY` (exact, inside noise). Studies that were rejected or parked are in
  [FINDINGS.md, Phase L](FINDINGS.md#phase-l-cold-prefill-against-vllm-four-rounds-2026-12-17-to-12-20).

| Image | Since | Change | Record |
|---|---|---|---|
| `white-whale:522d84e` | 2026-12-20 | `WW_Q_EPILOGUE_BF16=1` (engine default off; runtime-switchable): the head-parallel `wq_b` prompt GEMM writes its BF16 output from the cuBLASLt epilogue, with the BF16 algorithm of exactly the FP32 plan's configuration, instead of FP32 plus a conversion pass. Also brings `WW_ENGRAM_EARLY` (off).<br>**Effect:** cold TTFT 196k −1.8 to −2.6 % against every neighbouring control (two brackets), 60k flat to −2 %, six-client prime 162.1 → 158.8 s (one pair); decode C1 / C6 flat; decode VRAM floor no consistent change (two boots per configuration).<br>**Identity:** bit-identical: model-free probe (0 differing BF16 values in 287 M, ties round-to-nearest-even), GPU test `cuda_prompt_small_levers_match`, every cold, prime, C1, C6 and plan1 hash; no prefix epoch bump.<br>**Rollback:** `WW_Q_EPILOGUE_BF16=0` at runtime, or `white-whale:5f06f3b` (`tools/ww rollback`). | [session prompt-small-levers](benchmarks/reports/prompt-small-levers-20261220.md) |
| `white-whale:5f06f3b` | 2026-12-20 | `WW_DEFER_CHECKPOINT_DECODER=1` (engine default off; runtime-switchable): the decoder passes of full-chunk prefix store-point steps, which only the stored snapshot reads, run after the request's first token and patch the held store image.<br>**Effect:** cold TTFT 60k 4.03 → 3.83 s (−4.5 to −4.9 %), 196k 12.69 → 12.37–12.40 s (−2.0 to −2.8 %), 505k −0.4 % (one sample); part of it moves work past the first token: token 2 −0.1 to −1.1 %, whole request (512 / 2,048 tokens, identical text) −0.1 to −1.1 %; agent-turn session wall flat; decode flat.<br>**Identity:** GPU test `cuda_defer_checkpoint_decoder_matches` (incl. a forced inline arm), every cold, warm re-send, agent-turn and planning hash identical; no prefix epoch bump.<br>**Rollback:** `WW_DEFER_CHECKPOINT_DECODER=0` at runtime, or `white-whale:2b0892a` (`tools/ww rollback`). | [session request-fixed-cost](benchmarks/reports/request-fixed-cost-20261220.md) |
| `white-whale:2b0892a` | 2026-12-20 | Fix inside `WW_PROMPT_SYNC_DIET` (no new flag, no default changed): in a diet prompt chunk the full-slot capacity checks keep the pooled transients (a shortfall evicts an expert slot), and a refused allocation reuses a fenced idle buffer of a fitting size.<br>**Effect:** six-client 404k cold prime 224.2–227.0 → 160.2 s; 400k essays' cold prime 226.7 → 159.4 s; scratch retries ~4,400 → 2–4 per prime; cold 60k 4.10–4.12 → 4.02 s, 196k flat; decode (C1 / C6 404k, 25k) and plan1 flat.<br>**Identity:** every prime, coding, 25k, plan1 and cold-prompt hash identical; GPU test `cuda_prompt_sync_diet_matches` passes (two settings). Residency only, no prefix epoch bump.<br>**Rollback:** `white-whale:3688164` (`tools/ww rollback`). | [session prime-regression](benchmarks/reports/prime-regression-20261220.md) |
| `white-whale:3688164` | 2026-12-19 | `WW_X_PUSH_EARLY=2` on top of the four round-2 flags (engine default 0; runtime-switchable): the FP16 x push of a prompt layer to the peer is copied per fused-expand slice, and starts after the previous layer's last landing reader.<br>**Effect:** cold single-prompt prefill 196k 15,132 / 15,084 → 15,362 tok/s (TTFT 12.93 / 12.97 → 12.74 s, −1.5 / −1.8 %) against the neighbouring controls C1 / C2; 505k 14,502 → 14,810 tok/s (−2.1 %, one sample); 60k flat (14.6k tok/s). Decode not measured (prompt path only).<br>**Identity:** GPU test `cuda_x_push_early_matches` (modes 0 / 1 / 2 / 0, 1,336 digests identical); every cold prompt hash equals cmp-1214's and the controls'; planning `61da3309f2d4`; Xid 0 → 0.<br>**Rollback:** `WW_X_PUSH_EARLY=0` through `/admin/flags`, or `white-whale:d457236` (= `previous`; it logs `WW_X_PUSH_EARLY` as unknown: revert the profile line to silence that) | [session router-early-fp8-push](benchmarks/reports/router-early-fp8-push-20261219.md) |
| `white-whale:d457236` | 2026-12-19 | Four prompt-path flags on together: `WW_PROMPT_SYNC_DIET=1`, `WW_PROMPT_FUSE_CHAIN=1`, `WW_ROUTE_READ_SM=1`, `WW_HOT_BEFORE_COLD=1` (engine default off; runtime-switchable).<br>**Effect:** cold single-prompt prefill 60k / 196k / 505k 13.1k / 13.6k / 12.5k → 14.6k / 15.1k / 14.6k tok/s (TTFT 4.59 / 14.38 / 40.34 → 4.13 / 12.97 / 34.57 s, −10 / −10 / −14.3 %) against the mean of the neighbouring controls C1 / C2; planning wall −3.4 %; warm C1 404k decode flat (17.16 against 17.27 / 17.11 ms).<br>**Identity:** every cold prompt hash (60k, 196k, 505k) and planning `61da3309f2d4` identical on every arm; `WW_ROUTE_READ_SM=verify` 1,720 / 1,720 reads equal; Xid 0 → 0.<br>**Also brings:** the harness fixes (every flag forwarded to cold boots, arm settings isolated per boot, `~` in `WW_ENV_FILE`), `moe::release_retired_shared` (fusion's shared-expert buffer released after the attention-boundary expand) and new `/metrics` fields for the levers ([API.md](API.md)).<br>**Open:** more pooled-scratch retries on planning boots (264 against 45, no time cost).<br>**Rollback:** the four flags `=0` through `/admin/flags`, or `white-whale:c39f589` (= `previous`) (it predates the four names and logs them as unknown; revert the four profile lines to silence that) | [session prefill-round2-combo](benchmarks/reports/prefill-round2-combo-20261219.md) |

## v1.3.0

Image input: `ghcr.io/theogravity/white-whale:1.3.0` (also `1.3`, `latest`). In production on the workstation as
`white-whale:c39f589` since 2026-12-17 (built from this release's commit; the session image `white-whale:4aa2c23` carried the
same engine except the per-request image metrics fields). Validated 2026-12-17: GPU tests on both images, live checks against the
vLLM stack (identical answers), decode flat at ~4k ([session vision](benchmarks/reports/vision-20261217.md), "Release image").
Text-only requests are served as in 1.2.0.

- **Image input on the three wires:** OpenAI `image_url`, Responses `input_image` and Anthropic `image` blocks
  (base64 or URL, in any message and inside tool results) are model input instead of a text placeholder
  ([API.md, Images](API.md#images)). Sources: `data:` URLs, `http(s)` from any host (the vLLM stack's policy), `file://`
  under `WW_IMAGE_LOCAL_PATH`.
- **The model's own encoder:** the pack's 32-layer vision transformer and aligner run on the GPU from weights pinned in
  host RAM at boot (no resident VRAM); image rows take the routing bias and Engram mask the reference gives them
  ([design note](docs/notes/vision-design-2026-12-16.md)).
- **Caching:** the prefix cache keys each image span by the image's SHA-256 and pixel plan; a resent image is restored,
  not decoded or encoded again. Pixels decode lazily on their own pool (`WW_IMAGE_DECODE_THREADS`).
- **Errors:** an image that cannot be processed becomes a short text and the request goes on with a warning
  (`x-white-whale-image-warnings` header, `warnings` field, SSE comments); `WW_IMAGE_ON_ERROR=reject` answers 400 with
  the image's code and block path. `/metrics` adds `vision`, `request_errors.image` and `requests[].images` /
  `image_tokens`; `white-whale top` shows them ([dashboard](docs/dashboard.md#hardware-panel)).
- **New settings** (all boot-only, [CONFIGURATION.md, Image input](CONFIGURATION.md#image-input-vision)): `WW_VISION`,
  `WW_IMAGE_MAX_TOKENS`, `WW_IMAGE_MIN_PIXELS`, `WW_IMAGE_MAX_PIXELS`, `WW_IMAGE_MAX_MIB`, `WW_IMAGE_MAX_PER_REQUEST`,
  `WW_IMAGE_URL_FETCH`, `WW_IMAGE_URL_DOMAINS`, `WW_IMAGE_FETCH_TIMEOUT_S`, `WW_IMAGE_INTAKE_TIMEOUT_S`,
  `WW_IMAGE_URL_INSECURE_TLS`, `WW_IMAGE_LOCAL_PATH`, `WW_IMAGE_ON_ERROR`, `WW_IMAGE_DECODE_THREADS`.
- **Behaviour changes:**
  - image blocks are no longer `[image omitted: text-only server]` (`WW_VISION=0` restores that);
  - client text holding `<｜deepseek_image｜>` (or U+FDD0 / U+FDD1) is a 400 `invalid_image_placeholder`, as in the
    reference encoder; assistant-written text may hold the spelling;
  - `WW_IMAGE_MAX_MIB` defaults to 256 (vLLM's download cap; it was 0 = off on the feature branch);
  - image-prefix keys changed once on the feature branch (the security fix made the key pin the pixel plan); text
    prefixes keep their 1.2.0 keys, so existing prefix tiers stay valid.
- **Security review** of the image path before release: 2 High, 2 Medium and 7 Low findings, all fixed or resolved,
  each with its test ([review and resolution](docs/notes/vision-security-review-2026-12-16.md#resolution-2026-12-17)).
- **Third-party notices** list the `image` and `reqwest` (rustls) crates and the license texts they bring
  ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
- **Measured** ([session vision](benchmarks/reports/vision-20261217.md)):<br>**Encoder:** within 1.5x the reference's
  own BF16 noise on every golden; 17.7–211.9 ms per image.<br>**Live:** the recipe's `test-image.py` 4/4 and the same
  answers as the vLLM stack on the 7 shared checks.<br>**Decode ~4k:** C1 416.4 / C6 891.4 tok/s, −0.7 / −0.5 % against
  the 2026-12-16 decode matrix (`white-whale:413f851`), outputs identical.

## v1.2.0

Tool calls: `ghcr.io/theogravity/white-whale:1.2.0` (also `1.2`, `latest`). In production on the workstation as `white-whale:cca4636` since 2026-12-16; verified live on every wire (parallel calls, `parallel_tool_calls: false`, forced named / any / required, unknown forced tool). Agent harnesses such as omp no longer lose a turn to a repeated tool parameter, and their forced-tool features (structured completions, job widgets, memory extraction) now work.

- **Repeated tool-call parameters:** an invoke that repeats a parameter with the same value and `string` flag is
  parsed, the value used once (counted in `/metrics` `tool_call_duplicate_params_merged`); a repeat with another
  value or flag still returns the block as text, and the warning names the failing invoke
  ([API.md, Tools](API.md#tools)). Before, one such repeat turned a whole block of parallel calls into text.
- **Parallel tool calls:** `parallel_tool_calls: false` (OpenAI, Responses) and Anthropic
  `disable_parallel_tool_use` are honoured: the first call is returned, later calls are dropped (`/metrics`
  `tool_calls_dropped_parallel_off`), as vLLM does; before, both were ignored. Several calls in one block are
  verified on every wire, streamed and not, and re-sent calls and results against new reference goldens
  ([API.md, Parallel calls](API.md#parallel-calls)).
- **Forced tool choice:** `tool_choice` `required` / `any` and a named tool are served on every wire instead of a
  400: the prompt's assistant turn starts with the calls block (and the named invoke), as the reference encoder
  renders it, and the model continues it. With thinking on, the reasoning is closed empty first. Unknown tool
  names are a 400. A forced choice without tools is now a 400 too (before, the choice was ignored)
  ([API.md, Forced tool choice](API.md#forced-tool-choice)).

## v1.1.0

Boot progress: `ghcr.io/theogravity/white-whale:1.1.0` (also `1.1`, `latest`). Serving behaviour and defaults unchanged from 1.0.0; in production on the workstation as `white-whale:413f851` since 2026-12-16.

- **Boot progress:** the boot log shows how far the boot is, one `boot: N% (step, elapsed, about N s left)` line per
  5 % (at most one every 2 s), and `GET /health` while starting adds `progress` (0–100) and `step`
  ([API.md, Health](API.md#boot-progress)). `white-whale top` shows it while the engine starts. Boot behaviour
  unchanged.
- **Third-party notices** cover the 1214 pack: DeepSeek-V4.1-Flash-1214 and Diffbot's 1214 EXL3 pack (both MIT), and the prompt
  format from the 1214 `encoding.py` ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)); 1.0.0's image shipped without them.
- **Benchmarks:** decode by concurrency (C1–C6) and context (4k–400k) against the vLLM stack
  ([report](benchmarks/reports/decode-matrix-20261216.md)); the harness's code-edit fixture takes a context size.

## v1.0.0

First stable release, on the 1214 pack: `ghcr.io/theogravity/white-whale:1.0.0` (also `1.0`, `latest`). Same serving defaults as 0.2.1, plus two operator options and GPU-safe test runs. Measured against vLLM in [session cmp-1214](benchmarks/reports/final-native-vs-vllm-20261215.md); greedy outputs equal the 1214 references on every boot.

- **`WW_TRANSIENT_FLOOR_MIB`** (new, default 0 = off, runtime-switchable): an operator option for prompt-phase VRAM
  margin when other work (a desktop) shares the inference GPUs. It raises the reservation, recovery and preflight
  targets of every transient prompt buffer allocation to the floor
  ([note](docs/notes/transient-headroom-2026-12-15.md)).
  - Not a fix for a missed target: the 1.4 GiB free-VRAM target applies to decode phases (met by
    `WW_MOE_HEADROOM_MIB=1536`); prompt phases recover by design, with no failed allocation.
  - Cost: 768 is the cheap setting (+2.4 % cold 404k prime); 2048 keeps ≥ 1.5 GiB but one 714 MiB sample at +21.5 %
    cold prime and +13.8 % coding prime wall time. Decode and greedy outputs unchanged.
- **Harness:** `production.env` follows production's `WW_MOE_HEADROOM_MIB=1536` (was 1024).
- **Pinned drafter experts** (new, off unless a plan has a `draft` list): drafter experts listed in the cold plan get a pinned host copy, so their misses take the async full-bandwidth path. Measured on 1214: drafter misses are rare (0.04–1.5 per step), speed flat; `plans/cold-planning-1214-draft.json` is bundled but not the default ([note](docs/notes/pinned-draft-experts-2026-12-15.md)).
- **Test runs never touch the GPUs unasked:** unit tests no longer sample GPU memory through `/metrics`, and `tools/ww_build.sh` hides the GPUs from test runs unless the caller sets `CUDA_VISIBLE_DEVICES` (then it takes the GPU job lock).

## v0.2.1

Fixes on the 1214 pack: `ghcr.io/theogravity/white-whale:0.2.1` (also `latest`) ([session pack-1214-inv](benchmarks/reports/session-pack-1214-inv-20261215.md)).

- **First request after boot fixed** (`3e745e5a`): with the production profile the first forward after the model opens
  read a projection weight before its upload landed, so it could vary from run to run. The boot warm-up
  (`WW_WARMUP=1`, the default) always took that forward, so served outputs were not affected; deployments with
  `WW_WARMUP=0` were. Greedy outputs after the warm-up are unchanged (six boots).
- **`WW_MOE_HEADROOM_MIB=1536`** (was 1024): free VRAM in decode phases 1.50–1.55 GiB (was ~1.0), tok/s within
  −0.6 / +0.6 %, expert misses unchanged. Prompt phases still dip below 1.4 GiB, as on 1017, because transient prompt
  buffers evict experts down to a fixed 64 MiB margin; no allocation failures.
- **GPU tests:** the three failures listed in 0.2.0 were stale expectations (restore position, staging rule, batch
  reference), not regressions; the batch-vs-solo greedy identity holds on 1214 end to end with production settings.
- **Removed** the deprecated aliases of the 2026-12-09 rename ([names, Rename history](docs/names.md#rename-history)):
  - `DS4_*` environment variables are no longer read: the boot reports them as unknown names (fatal with
    `WW_STRICT_ENV=1`), and `POST /admin/flags`, harness arms and `apply_env` refuse them;
  - the `/usr/local/bin/ds4-flash-rs` symlink in both Dockerfiles;
  - the `x-ds4-*-max-tokens` response headers;
  - the `ds4-flash-rs:ww-env-latest` image tag (`deploy/build-image.sh` no longer moves it; `deploy/tag-alias.sh` removed);
  - `dsv41-flash-rust` as a production container in `tools/ww` and the harness;
  - the prefix-tier default `~/.cache/ds4-flash-rs/prefix`: now `~/.cache/white-whale/prefix`.

## v0.2.0

The 1214 pack: the first image for Diffbot's `DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000` (base
`deepseek-ai/DeepSeek-V4.1-Flash-1214@1589ebaa`); `ghcr.io/theogravity/white-whale:0.2.0` (also `latest`). Workstation image
`white-whale:9a40c5e` ([session pack-1214](benchmarks/reports/session-pack-1214-20261214.md)).

- **Serves the 1214 pack only.** The boot checks the pack's base checkpoint and refuses the 1017 pack, naming the
  route for it: the `1017-pack` tag with its compose file and image `ghcr.io/theogravity/white-whale:1017` (= `0.1.1`)
  ([setup, The 1017 pack](docs/setup.md#the-1017-pack)).
  - Default model directory `/mnt/models/dsv41-flash-1214-exl3`; every compose file passes `--model-dir`.
  - `/metrics` `model_pack` and `/v1/models` `metadata.model_pack` name the pack and its fingerprint.
- **Grounding markers** (`<｜ref｜>`, `<｜box｜>`, `<｜point｜>`, `<｜polygon｜>` and their closing forms) in assistant
  content, reasoning and tool-call argument names and values are prompt control tokens, as the 1214 reference encoder
  renders them. Verified on all four wires: prompt token counts equal the reference encoder's on five golden cases.
- **Drafter:** the pack's released DSpark head (`WW_DRAFTER=released`, `WW_SPEC_K` 5); the 1017 code-tuned head is not
  shipped. `WW_SPEC_K_SOLO=6` (was 9).
- **Cold-expert plan:** `WW_COLD_PLAN=/plans/cold-planning-1214.json`, ranked on 1214 expert statistics (bundled).
- **Prefix tier:** the snapshot key carries the pack fingerprint and prompt-path epoch 2, so the first boot misses
  every stored 1017 snapshot once (one cold prefill per cached conversation; nothing deleted). Give each pack its own
  `WW_HOST_PREFIX_DIR` to keep a 1017 tier.
- **Greedy outputs change** (new weights); the benchmark harness's identity references are the 1214 set.
- **Measured** on the benchmark workstation (two RTX PRO 6000; CPU socket cap 225 W, as set by the user), production
  settings with the harness's identity pins, session pack-1214:

  | Workload | Result |
  |---|---:|
  | Planning C1 T = 1, seed bases 1000 / 20261210, tok/s (`WW_SPEC_K_SOLO` 9 → 6) | 157.8 / 158.8 → 192.2 / 179.9 |
  | C1 404k coding decode, tok/s | 288.7 → 314.1 (308.8 on the final image) |
  | Six concurrent 404k coding sessions (C6), tok/s | 580 |
  | 25k six-edit wave, tok/s | ~870 |
  | Six concurrent cold ~404k prompts (prime), s | 180.6–183.5 |

  No vLLM comparison on the 1214 pack yet.
- **Upgrade:** pull the image and use this release's compose file and TP2 profile (they move `WW_SPEC_K_SOLO`,
  `WW_COLD_PLAN` and the model directory); mount the 1214 pack at `WW_MODEL_DIR`.

- **Known open items** (under investigation, fixes ship in a patch release): three GPU tests fail on the 1214 pack (batched vs solo greedy text in one mixed-request test, a deferred-decoder restore position, a parallel vs serial expert-pass comparison); minimum free VRAM during long prompts is 0.23–1.01 GiB against the 1.4 GiB target, with no allocation failures (recovered scratch retries only, as on 1017).

## v0.1.1

Plans bundled in the image: `ghcr.io/theogravity/white-whale:0.1.1`.

- **Plans:** every `plans/*.json` ships inside the image at `/plans`, so there is no manual download and the plans bind mount is optional (a mount at `/plans` replaces the bundled set). `WW_COLD_PLAN=/plans/<file>` selects another bundled plan ([bundled plans](docs/setup.md#bundled-plans)).
- **Engine:** unchanged: the same source as 0.1.0 (which already carries the dashboard session-max fix); outputs identical.
- **Image `0.1.0`** bundles no plans: pinned to it, keep the plans mount.

## v0.1.0

First published image: `ghcr.io/theogravity/white-whale:0.1.0` (also `:0.1`, `:latest`, `:sha-<short>`), built by the release workflow from `deploy/Dockerfile.source` (self-contained: bundled CUDA runtime, no host CUDA needed).

- **Engine:** the same source as the workstation's production image `white-whale:4c1fe9e` (row below), plus the dashboard fix that puts the prompt session max on the same basis as the last big prompt. Seventeen production flags; outputs bit-identical to `white-whale:4c1fe9e`.
- **Hardware:** two NVIDIA RTX PRO 6000 Blackwell GPUs and the model pack on local NVMe ([requirements](docs/requirements.md)); other hosts that meet them run it but may not reach the workstation's numbers.
- **Measured against vLLM** on the workstation, two runs per engine ([final comparison](benchmarks/reports/final-native-vs-vllm-20261214.md)): six concurrent 404k coding sessions 591 vs 396 tok/s, cached 400k contexts restored in under a second, cold first token at about half of vLLM's; vLLM still leads planning decode by 4-14 %.
- **Pull and run:** [docs/setup.md, "Pull a published image"](docs/setup.md#pull-a-published-image). Every variable and flag: [CONFIGURATION.md](CONFIGURATION.md).

| Image | Since | Change | Record |
|---|---|---|---|
| `white-whale:9a40c5e` (pinned; `latest` not moved yet) | 2026-12-15 | **The 1214 pack** (branch `feature/pack-1214` + the session pack-1214 defaults).<br>**`WW_SPEC_K_SOLO=6`** (was 9; the released drafter): planning C1 T = 1 **+21.8 / +13.3 %** at seed bases 1000 / 20261210, C1 404k **+8.8 %**, C6 flat (boot arms 5 / 6 / 7 / 9 / 12).<br>**`WW_COLD_PLAN=/plans/cold-planning-1214.json`:** planning expert misses per step −5.4 / −3.5 %, coding −7.8 %, identical texts, speed flat to +0.5 %.<br>**Outputs:** new weights, new greedy texts; harness references re-recorded (the prime is unchanged: a copy task).<br>**Prefix tier:** epoch 2 + pack fingerprint, the first boot starts cold.<br>**Validated:** pack check, `model_pack`, API conformance 9/9, grounding goldens on four wires, prefix tier cold / RAM / disk, production-flag GPU identity tests; Xid 0 → 0. VRAM floor below 1.4 GiB in prompt phases (no failed allocation; open item).<br>**Rollback:** none to the 1017 pack on this host (deleted); `white-whale:19d0c0f` is the branch head under the old defaults | [session pack-1214](benchmarks/reports/session-pack-1214-20261214.md) |
| `white-whale:4c1fe9e` (= `latest`) | 2026-12-13 | The 2026-12-13 code-review fixes; settings unchanged (seventeen flags), outputs bit-identical.<br>**Identity:** G-0 (prime, coding prime, C1, `plan1`, planning `c72046787758` / `2bb91304ddcd`, r82 digests); planning C1 T = 1 against `a6c6072`: identical texts, step −0.094 / +0.007 ms at seeds 1000 / 20261210.<br>**The snapshot key now carries the prompt-path epoch and more prompt-numerics flags: the first boot misses every stored snapshot once (one cold prefill per cached conversation; nothing deleted).**<br>**Client-visible:**<br>• the port is bound first; `GET /health` answers 503 `starting` (phase `loading` / `warming`) until the engine serves;<br>• 503 `down` after a worker panic, sticky CUDA error or step hang (`WW_STEP_HANG_S` 300 s); the process then exits after `WW_FAULT_EXIT_SECONDS` (30 s) for a restart;<br>• a client that disconnects or stops reading ends its request (phase `cancelled`, `requests_cancelled`);<br>• stop sequences end only the visible answer (reasoning complete, never inside tool calls or streamed text);<br>• malformed tool calls answer 200 with the raw text (`tool_call_parse_failures`);<br>• the Responses wire validates `seed`, `stop`, `n`, `chat_template_kwargs`, `reasoning_effort`, `thinking`, `response_format` (400 on bad values);<br>• HTTP limits 30 s header / 600 s idle / 60 s write / 1,024 connections; graceful stop drains up to `WW_SHUTDOWN_DRAIN_S` (120 s);<br>• temperatures below 1e-6 are greedy;<br>• a bad `WW_*` value fails the boot (`invalid environment`); unknown names are reported (fatal with `WW_STRICT_ENV=1`).<br>**Native fixes without output change:** hop-fusion abort word, non-finite normaliser fallback, slow-builder route-count race.<br>**Rejected:** `WW_RESIDENT_DISPATCH`, built and measured (+3.9 / +4.1 ms per planning step: host-served experts cost ~1 ms each over PCIe).<br>**Validated** end to end in session AD: API conformance 9/9, stop / tool-call / slow-reader checks, native GPU tests, 400k restore fixture pass 2 0.85 s, SIGKILL restore, Xid 519 → 519.<br>**Rollback:** `white-whale:a6c6072` (= `white-whale:previous`) | [session AD](benchmarks/reports/session-ad-20261213.md) |
| `white-whale:a6c6072` | 2026-12-13 | Two flags: a planning-weighted cold-expert plan and queue-time pins of RAM prefix hits.<br>**`WW_COLD_PLAN=/plans/cold-planning.json`:** the cold-expert plan weighted for planning contexts as well as coding (coding stats x 1 + planning seeds x 0.5 each, 4,900 cold; boot-only).<br>• planning C1 T = 1 at seed bases 1000 / 20261210 against the previous plan: expert misses per step **−44.5 / −42.0 %**, step **−0.53 / −0.52 ms** (+3.5 / +3.4 % tok/s), identical texts;<br>• prompt path unchanged (prime, coding prime, C1, `plan1` and planning greedy hashes);<br>• C6 404k after planning: 98.4 → 70.5 misses per step, +10 % tok/s.<br>**`WW_PREFIX_QUEUE_PIN=1`:** a queued request's RAM prefix hit is pinned until admission, so it is never lost to a disk read. The essays' one synchronous fallback per affected boot is gone; pass 2 0.80 s against 0.81 s, flat.<br>**Also brings:** `WW_DRAFT_BATCH_SELECT` runtime-switchable (measured: −0.009 ms per step, not promoted).<br>**Rollback:** `WW_PREFIX_QUEUE_PIN=` through `/admin/flags`; `WW_COLD_PLAN=/plans/cold-local.json` and a restart; or `white-whale:bccab1e8` with both profile lines reverted | [session AC](benchmarks/reports/session-ac-20261213.md) |
| `white-whale:bccab1e8` | 2026-12-13 | **`WW_DECODE_FUSE=hop`:** on the decode step the TP-input, TP-return and MoE-collect waits spin inside the kernels that consume them instead of in separate poller launches (and the direct TP return publishes from its split sum).<br>**Effect:** ~284 launches fewer per planning step, bit-identical.<br>• planning C1 T = 1 step **−0.24 / −0.17 ms** against the control average at seed bases 1000 / 20261210 (+1.5 / +1.1 % tok/s); identical texts and `spec_sampling` counters;<br>• C6 404k +0.25 %; 25k six-edit +1.0 %; code-edit fixture flat or better.<br>**Not promoted:** the other two groups stay off (`prep` +0.9 ms, `entry` flat).<br>**Also brings**, off (direct reads measured much slower, not promoted): `WW_PREFIX_RESTORE_DIRECT`, `WW_PREFIX_RESTORE_CHUNK_MIB`, `WW_PREFIX_RESTORE_HASH_THREADS` and `WW_PREFIX_QUEUE_PIN`.<br>**Identity:** flags-off identity on the image (prime, coding `A1`, C1, `plan1`).<br>**Rollback:** `WW_DECODE_FUSE=` through `/admin/flags`, or `white-whale:3e03ef8` with the profile line reverted | [session AB](benchmarks/reports/session-ab-20261213.md) |
| `white-whale:3e03ef8` | 2026-12-13 | **`WW_SPEC_VERIFY_PREFETCH=8`:** the split verification's softmax-normaliser fold loads 8 vocabulary entries per thread into registers before folding them in the same order (bit-identical; T > 0 only).<br>**Effect:** planning C1 T = 1 step **−0.20 / −0.15 ms** against the control average at seed bases 1000 / 20261210 (+1.3 / +0.9 % tok/s); identical texts and `spec_sampling` counters.<br>**Identity:** GPU identity tests passed (split kernel 0 / 6,720 rows differ; end-to-end every arm equals the control, `verify_hoist_declined` 0). Flags-off identity on the image (prime, coding prime `A1_TURN1`, C1, planning `c72046787758` and, with the harness pins, `2bb91304ddcd`).<br>**Also brings, default off:**<br>• `WW_SPEC_VERIFY_HOIST_Q` (measured, not promoted);<br>• the protect hand-over fix of `WW_PREFIX_PROTECT_LAST` (re-tested, not promoted);<br>• the expert-cache tools and `WW_MOE_CACHE_ADAPTIVE` (no room at planning contexts: not run);<br>• a two-seed `plans/cold-planning.json` (not in production).<br>**Rollback:** runtime-switchable: `WW_SPEC_VERIFY_PREFETCH=` through `/admin/flags`, or `white-whale:7e6a429` with the profile line reverted | [session AA](benchmarks/reports/session-aa-20261213.md) |
| `white-whale:7e6a429` | 2026-12-13 | Two flags: asynchronous disk prefix restores and the fast tokenizer.<br>**`WW_PREFIX_RESTORE_ASYNC=1`:** disk prefix restores are read and checksummed by reader threads from the moment a request is queued. A request is admitted only after its read lands; staging <= 6 images; failures fall back to the synchronous read.<br>**`WW_TOKENIZER=fast`:** the exact fast tokenizer (same ids).<br>**Effect:**<br>• the 400k essays' second pass (six cached ~401k contexts) **2.46 / 2.95 → 0.82 s** (vLLM 1.45 s);<br>• prompt preparation 0.49–0.59 s → 10–17 ms.<br>**Checksums:** new snapshot files carry an XXH3-128 checksum (`WW_PREFIX_CHECKSUM` default `xxh3`, 15.5 ms instead of 320.8 ms per 723 MB). The file magic names the algorithm; SHA-256 files keep verifying. Spilled live-KV swap images use the same algorithm.<br>**Also brings, default off:** `WW_AGENT_TEXT_CACHE_MIB` (measured, not promoted) and `WW_PREFIX_RESTORE_READERS`.<br>**Identity:** every essay output and `prompt_tokens` equal across six boots (`hf` and `fast`); C6 = the r82 digests; G-0 (prime, coding prime, C1, `plan1`) with and without the two flags.<br>**Rollback:** `WW_PREFIX_RESTORE_ASYNC=0` / `WW_TOKENIZER=hf` through `/admin/flags`, or `white-whale:c7d35c8`. An older image does not know the new magic and discards those files (one cold prefill each) | [session Y](benchmarks/reports/session-y-20261213.md) |
| `white-whale:c7d35c8` | 2026-12-13 | **`WW_PREFIX_EVICT=chain`:** the RAM prefix tier evicts superseded entries first (a checkpoint at a prefill-chunk multiple whose prefix has a deeper durable store, shallowest first), then the others oldest first.<br>**Effect** (six cold 404k prompts + the C6 coding fixture):<br>• first warm wave **511.4 → 542.9 tok/s** (+6.2 %, three samples);<br>• wave-1 restores 5/1 → 6/0 from RAM;<br>• the 400k essays' second pass no worse (3/3 RAM/disk against `oldest` 1/5 and 3/3);<br>• own-output agent turns at six ~370k sessions: user turns −1.4 s.<br>**Identity:** prime and C6 hashes = the r82 digests (eviction moves bytes between RAM and disk only). Flags-off identity on the image: planning `c72046787758`, prime, coding `A1_TURN1` and C1 hashes.<br>**Also brings, default off:** `WW_PREFIX_PROTECT_LAST` (measured, not promoted: own-output images and the essays' snapshots go to disk first) and the review fixes of the eviction branch. `prune_tags` keeps in-flight tags (under `burst` an async store's tag can no longer be pruned before it lands).<br>**Rollback:** runtime-switchable: `WW_PREFIX_EVICT=oldest` through `/admin/flags`, or `white-whale:f82531f` with the profile line reverted | [session X](benchmarks/reports/session-x-20261213.md) |
| `white-whale:f82531f` | 2026-12-13 | **`WW_PREFIX_SHARE_EXTENT=step`:** a shared-prefix follower may restore its leader at a common cold step end above the last full chunk (`last_prefix` or a turn clip both cold schedules have), not only at a chunk multiple.<br>**Effect** (six concurrent cold 25.6k edits):<br>• slowest first token **3.46 / 3.54 → 2.63 / 2.63 s** (vLLM 2.7–3.1 s);<br>• followers restore 25,600 and prefill 25 rows instead of 1,049;<br>• 404k shared fan-out flat (37.2 vs 37.0 s).<br>**Identity:** every leader and follower hash equals a cold `WW_PREFIX_SHARE=0` reference; fallbacks 0. Flags-off identity on the image (prime, coding `A1_TURN1`, C1, planning `c72046787758`).<br>**Also brings, default off and runtime-switchable:** `WW_PROMPT_ORDER` at runtime, `WW_PREFIX_EVICT=oldest\|burst` (+ `WW_PREFIX_EVICT_BURST_S`) and the masked-step share window.<br>**Measured in session W, not promoted:** arrival order + `burst` eviction cut the six-client 404k prime's first / mean TTFT 180 / 181 → 31 / 107 s with identical texts, but the first warm C6 wave stayed −4.0 % below round robin.<br>**Rollback:** `WW_PREFIX_SHARE_EXTENT=chunk` through `/admin/flags`, or `white-whale:e2b992d` with the profile line reverted | [session W](benchmarks/reports/session-w-20261213.md) |
| `white-whale:e2b992d` | 2026-12-12 | **`WW_PDL=1`:** programmatic dependent launch on the decode step's same-stream kernel chains.<br>**How:** a launch-time choice. Each converted kernel is compiled twice.<br>• Every launch picks the PDL instantiation (launched with the programmatic-serialization attribute, waits before its first global access) or the plain one.<br>• The plain one's SASS is byte-identical to the pre-PDL kernel, so the flag-off path is unchanged (session T: flag-off guards within ±0.3 %).<br>**Identity:** outputs bit-identical (same T = 1 texts, `plan1` and C1 hashes in every arm). Flags-off identity on the image (planning `c72046787758`, prime, coding `A1_TURN1`, C1 hashes).<br>**Effect:**<br>• planning C1 T = 1 step ~−0.30 ms, **+1.83 to +1.91 % tok/s** against the average of the neighbouring controls at seed bases 1000 and 20261210 (168.8 / 166.7 against 165.7 / 163.7 tok/s; vLLM 188);<br>• greedy `plan1` +1.6 to +2.0 %;<br>• C1 404k 19.69 ms against 19.72 / 20.14;<br>• ~2,450 attributed launches per decode step, none refused.<br>**Also brings:** the `mix_update` early trigger (review F2) and the harness restore-always fix | [session U](benchmarks/reports/session-u-20261213.md) |
| `white-whale:34713c6` | 2026-12-12 | **`WW_IDLE_OWN_OUTPUT=1`** (own-output reuse, round 5): when a response finishes, the engine prefills the next agent turn at idle, as the client will re-send it (prompt + its own output). It uses the cold step rule, so the next user turn restores past the previous output (restored = cold).<br>**Effect:** matched user-turn TTFT median 1.04 / 1.20 → 0.24 / 0.25 s on the planning fixture (vLLM ~0.2 s).<br>**Proof semantics:**<br>• a conversation is replayed only after an exact re-send of a turn that carried a non-empty reasoning proves its client re-sends what the engine renders, or after the first prompt already shows a re-sent reasoning in a tool-call turn;<br>• an exact re-send of an empty-reasoning turn is neutral;<br>• clients that drop the reasoning (Codex-like) get no replay and never wait; no replay step starts while a request is arriving;<br>• thinking-off conversations are never proven, so they get no reuse.<br>**Outputs:** end clips change multi-turn greedy texts (restored = cold holds) and re-key turn-step snapshots, so cached conversations start cold once.<br>**Identity:** flags-off identity on the image (planning `c72046787758`, prime, coding `A1_TURN1`, C1 18.68 ms) | [session S](benchmarks/reports/session-s-20261213.md) |
| `white-whale:32cd104` | 2026-12-12 | Same settings and outputs.<br>**Identity:** flags-off identity: planning `c72046787758`, prime, coding `A1_TURN1` and C1 hashes; C1 404k 18.69 ms.<br>**Brings:**<br>• `/metrics` v3 (`requests[].decode_ms`, `restore_kind`, the `spec` split and `health` blocks, `runtime_flags.boot`);<br>• the full paged `white-whale top`;<br>• the own-output round 4 code behind `WW_IDLE_OWN_OUTPUT`, off. Measured: exact, matched user turns 0.21–0.27 s against ~1.0 s; not promoted because a Codex-like and a mixed-client cost gate fail | [session R](benchmarks/reports/session-r-20261213.md) |
| `white-whale:cc596d8` | 2026-12-12 | **`WW_SPEC_VERIFY_SPLIT=64`:** the sampled (T > 0) verification runs over 64 GPU blocks per verify row instead of one, bit-identical (same T = 1 texts at both seeds).<br>**Effect:** planning C1 T = 1 step −0.32 to −0.40 ms, +2.0 to +2.5 % tok/s.<br>**Identity:** flags-off identity on the image (planning `c72046787758`, prime, coding and C1 hashes); greedy guards within ±0.3 % of `70dfce5` on the same day.<br>**Also brings, default off:**<br>• the device-resident draft ids `WW_SPEC_SAMPLING_DEVICE` (measured, not promoted);<br>• the decode expert balance `WW_BALANCE_PLAN` / `WW_EXPERT_BALANCE`;<br>• the decode-graph measurement kit (`WW_DECODE_GRAPH` runtime-switchable on graph boots) | [session Q](benchmarks/reports/session-q-20261212.md) |
| `white-whale:70dfce5` | 2026-12-11 | Same settings and outputs.<br>**Identity:** flags-off identity: planning `c72046787758`, prime, coding and C1 hashes; C1 / C6 within ±3 %.<br>**Brings:**<br>• the paged `white-whale top` (8 pages);<br>• the own-output round 3 code behind `WW_IDLE_OWN_OUTPUT` (off: measured, not promoted);<br>• the `WW_DEBUG_SYNC` fix: production's `WW_DEBUG_SYNC=0` no longer runs the per-layer deferred-MoE flush; only `1` does | [session P](benchmarks/reports/session-p-20261212.md) |
| `white-whale:a4421c3` | 2026-12-11 | Two flags; multi-turn greedy texts change.<br>**`WW_COLD_RESIDENT_FIRST=1`:** wide prompt steps run cold experts from their VRAM slot when cached (bit-exact; 128–1,024-row steps 266 → 123 ms).<br>**`WW_PREFIX_TURN_STEPS=1`:** a multi-turn prompt recomputes only its new turn (planning tool turns 1.07 → 0.22 s median TTFT, sessions −2.4 to −5.3 s).<br>**Outputs:** multi-turn greedy texts change (planning `2bb91304ddcd` → `c72046787758`), and cached conversations restart cold once (new snapshot key) | [session L](benchmarks/reports/session-l-20261211.md) |
| `white-whale:a56ac98` | 2026-12-11 | 59 runtime-switchable flags; `WW_PREFIX_TURN_STEPS` built, off | [session J](benchmarks/reports/session-j-20261211.md) |
| `white-whale:79e7cbe` | 2026-12-11 | `WW_PREFIX_SHARE=1`: concurrent prompts with a common prefix compute it once (six cold 25.6k edits 12.4 → 3.4 s); `WW_HEAD_PARALLEL_MIXED=1`: greedy text independent of concurrent decode, fresh prompts during decode ~18 % sooner | [session G](benchmarks/reports/session-g-20261211.md), [head-parallel mixed](benchmarks/reports/head-parallel-mixed-20261211.md) |
| `white-whale:e7f7602` | 2026-12-11 | `WW_THINK_STYLE` flag (terse on 2026-12-10 to 11, then `none`: paired runs showed no effect) | [ledger](benchmarks/experiment-ledger.md) "Think-style verification" |
| `white-whale:28ff1bc` | 2026-12-10 | `WW_SPEC_SAMPLING_ADAPTIVE_TAU`, unset | [session F](benchmarks/reports/session-f-20261210.md) |
| `white-whale:aa5341d` | 2026-12-10 | opt-in `WW_THINKING_TEMPERATURE`, `WW_SPEC_ACCEPT=typical`, both off | [session E](benchmarks/reports/session-e-20261210.md) |
| `white-whale:31c2377` | 2026-12-10 | `WW_SPEC_SAMPLING=1` (exact speculative sampling at T > 0); `WW_PREFIX_GRID=1` (restores at chunk multiples, crossing turns ~1 s sooner) | [session C](benchmarks/reports/session-c-20261210.md), [session D](benchmarks/reports/session-d-20261210.md) |
| `white-whale:da0c298` | 2026-12-09 | default-off spec probe, gate levers, prefix grid code | [app baseline](benchmarks/reports/app-baseline-20261209.md) |
| `ds4-flash-rs:ww-env-6c3a5e2`, `ds4-flash-rs:api-efaf4ca` | 2026-12-09 | r82 engine with `WW_*` names, direct harness API ([API.md](API.md)), rename stage 2/3 | [env validation](benchmarks/reports/ww-env-validation-20261209.md), [direct-API validation](benchmarks/reports/direct-api-validation-20261209.md), [rename switch](benchmarks/reports/rename-switch-20261209.md) |

`ds4-flash-rs:ww-env-latest` is a deprecated alias of `white-whale:latest`, kept for one release cycle ([names](docs/names.md)).


## Earlier images (`ds4-flash-rs:tp2-*`, 2026-12-05 – 2026-12-08)

Pre-rename production images, newest first, as recorded in the
[experiment ledger](benchmarks/experiment-ledger.md) (each round's promotion entry). These images read only the pre-rename
variable names; the table gives each flag its current `WW_*` name. Each round's identity checks are in its record.

| Image | Since | Change | Record |
|---|---|---|---|
| `ds4-flash-rs:tp2-r82-20261208` | 2026-12-08 | Prompt indexer v2 (`WW_PROMPT_INDEX_V2`, mode 8), owner rebalance (`WW_PROMPT_PEER_WORK`), `WW_ENGRAM_RETURN_SLICED`, `WW_PREFIX_STORE_ASYNC` | [r82](benchmarks/reports/r82-prefill-kernels-20261208.md) |
| `ds4-flash-rs:tp2-r81-20261208` | 2026-12-08 | Prefill scratch evict-and-retry; env unchanged | [r81](benchmarks/reports/r81-oom-fix-arrival-v2-20261208.md) |
| `ds4-flash-rs:tp2-r79-20261208` | 2026-12-08 | `WW_FAST_ATTN_V3` with `WW_FAST_ATTN_V3_MIN_ROWS`, admin switch | [r79](benchmarks/reports/r79-exactness-v3-20261208.md) |
| `ds4-flash-rs:tp2-r77-20261207` | 2026-12-07 | Three kernel flags: `WW_INDEX_SCORE_EPILOGUE`, `WW_HEAD_TOKEN_TILES`, `WW_STABLE_DOT_WS_R` | [r77](benchmarks/reports/r77-warm-kernels-20261207.md) |
| `ds4-flash-rs:tp2-r76-20261207` | 2026-12-07 | Confidence-gate policy X2 (`WW_CONFIDENCE_POLICY`), `WW_CUBLAS_WORKSPACE_MIB=8` | [r76](benchmarks/reports/r76-gate-policy-contexts-20261207.md) |
| `ds4-flash-rs:tp2-r75-20261207` | 2026-12-07 | Seven kernel levers of the r73 roofline plan plus the one-tile re-screen | [r75](benchmarks/reports/r75-kernel-levers-20261207.md) |
| `ds4-flash-rs:tp2-r73-20261207` | 2026-12-07 | `WW_MEMINFO_CACHE=2` + `WW_RES_ACQUIRE_LITE=1`, `WW_UPLOAD_STREAM=attn,route`; r74 then promoted `WW_DECODE_INDEX_MMA=3` on the same image (env only) | [r73](benchmarks/reports/r73-host-upload-argmax-20261207.md), [r74](benchmarks/reports/r74-trace-scorer-alloc-20261207.md) |
| `ds4-flash-rs:tp2-r71-20261206` | 2026-12-06 | `WW_HOP_FUSION=staging,tp,collect` | [r71](benchmarks/reports/r71-collect-rows-20261206.md) |
| `ds4-flash-rs:tp2-r70-20261206` | 2026-12-06 | `WW_HOP_FUSION=staging,tp`, `WW_HC_SIDE_STREAM=1`, `WW_PROMPT_BUFFER_RELEASE=1` | [r70](benchmarks/reports/r70-c1-levers-20261206.md) |
| `ds4-flash-rs:tp2-r69-20261206` | 2026-12-06 | `WW_EARLY_STAGING=1`, `WW_FETCH_SPLIT=1` | [r69](benchmarks/reports/r69-early-staging-fetch-split-20261206.md) |
| `ds4-flash-rs:tp2-r68d-20261206` | 2026-12-06 | `WW_SPEC_K_SOLO=9` | [spec-k solo](benchmarks/reports/r3-spec-k-solo-20261206.md) |
| `ds4-flash-rs:tp2-r68c-20261205` | 2026-12-05 | Decode arena v2 (`WW_DECODE_ARENA=2`) | [E3/E4](benchmarks/reports/e3-e4-20261205.md) |
| `ds4-flash-rs:tp2-r68b-20261205` | 2026-12-05 | `WW_FREE_BATCH=1`, `WW_WARMUP_DECODE=1` | [candidate r68](benchmarks/reports/candidate-r68-flags-20261205.md) |
| `ds4-flash-rs:tp2-r68-lse-fix-20261205` | 2026-12-05 | Prompt-path Xid 31 fix (head-parallel FlashInfer LSE row stride) | [validation](benchmarks/reports/lse-stride-fix-validation-20261205.md) |
