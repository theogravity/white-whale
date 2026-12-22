# Bench compatibility: llm-inference-bench measures White Whale correctly (2026-12-21 PST)

Session record of the API work that closes three gaps the community benchmark
[llm-inference-bench](https://github.com/local-inference-lab/llm-inference-bench) exposed on White Whale, and of its
GPU check. Read it for what changed, how it was verified, and what the tool still expects that White Whale does not
serve. Plan: [plans/bench-compat-20261221.md](../harness/plans/bench-compat-20261221.md); raw data:
[results/agents/bench-compat-20261221/](../results/agents/bench-compat-20261221/); API reference: [API.md](../../API.md).

## The three gaps

The previous run of the tool (session `llm-inference-bench-20261221`, report on branch
`session/llm-inference-bench-20261221`) found:

| Gap | Effect on that run |
|---|---|
| No `stream_options.continuous_usage_stats`: usage arrived only in the last chunk | The tool credited each 2,048-token request at its end: its aggregate was −9 to +28 % off the server-side counts per cell |
| `/metrics` is JSON, the tool reads Prometheus | Engine detected as "OpenAI-compatible proxy", no server-side validation |
| `ignore_eos` ignored | No effect there (every request ran to 2,048 tokens), but requests could end early |

## What changed (branch `feature/bench-compat`)

| Gap | Change | Code |
|---|---|---|
| Continuous usage | vLLM's semantics on OpenAI chat: with `include_usage` + `continuous_usage_stats`, every chunk (role, reasoning, text, tool call, finish) carries `prompt_tokens`, cumulative `completion_tokens`, `total_tokens`; the final usage-only chunk is unchanged. Reasoning tokens count; a held-back token counts in the next chunk sent | `src/api.rs` `Output::chunk`, `Output::finish`, `Active::consume`; parse in `finish` (`continuous_usage`) |
| Prometheus | `GET /metrics` answers the text format 0.0.4 when asked (`?format=`, or `Accept` preferring `text/plain` / OpenMetrics); else `WW_METRICS_FORMAT` (default `json`, runtime-switchable). `white_whale_*` families plus the `vllm:*` names the tool reads, as aliases, first in the body | `src/api/prometheus.rs`; handler `metrics` in `src/api.rs` |
| `ignore_eos` | OpenAI chat: the end-of-sequence token neither ends the session nor appears in the text; it counts as output and is the next input. Stop strings still apply (vLLM's semantics). An answer that passed one is not stored for own-output reuse | `src/model.rs` `Session::emit` / `set_ignore_eos`; `src/api/scheduler.rs` `admit`, clean flag; `src/api.rs` `consume` |

Also:

- `prefill_ms_sum` / `prefill_count` in the JSON `/metrics` (admission to first token): the source of
  `vllm:request_prefill_time_seconds`, which the tool needs for prefill validation.
- `ww-top` asks for JSON explicitly (`Accept: application/json`), so it works under either `WW_METRICS_FORMAT`.
- The Responses wire has no `stream_options` in its API (usage is in `response.completed`); it and the Anthropic wire
  ignore both fields. White Whale has no `/v1/completions` route.

### Prometheus design

| Request to `/metrics` | Answer |
|---|---|
| `?format=json` / `?format=prometheus` | That format (else 400) |
| `Accept` naming `text/plain` or `application/openmetrics-text` above `application/json` (Prometheus scrapers) | Prometheus |
| No `Accept`, `*/*`, a browser's header | `WW_METRICS_FORMAT` (`json` default) |

- Why a flag: the tool scrapes with httpx's default `Accept: */*`, the same as curl and the harness readers, so no
  header rule can tell them apart. Every existing consumer keeps JSON unless an operator sets the flag.
- Why aliases: the tool only knows vLLM, SGLang and Flare names. It detects vLLM from `vllm:` in the first 2,000 bytes
  of `/metrics`, so the aliases come first.
- Not exported: per-position acceptance, `vllm:cache_config_info` (no block pool; the tool then reports no KV budget),
  bucketed histograms. KV usage is slot-based (resident KV rows over `WW_MAX_SEQS` full windows).

## Tests (CPU)

| Suite | Result |
|---|---|
| New Rust tests: `api::bench_compat_tests` (7, router + scheduler on the scripted engine), `api::prometheus::tests` (5), `model::tests::ignore_eos_emits_and_feeds_the_end_of_sequence_token` | Pass |
| What they cover | Usage on every chunk, monotonic, finish = final usage, other wires unchanged; `ignore_eos` to `max_tokens` (also after a tool call), 400 on a non-boolean; JSON for no header, `*/*` and explicit JSON with one key set; the exposition parsed by a strict reader; the tool's regex finds every name it reads |
| `tools/test_all.sh` | `cargo test` release, release with the production features, debug: pass. The Python step failed once on a stale `benchmarks/harness/override.yml` (the new flag), regenerated, then passed |
| Docs checks | `check_links`, `check_names`, `gen_configuration --check`, `gen_notes_index --check`, docs and names tests: pass |

## GPU session (18:24 – 18:46 PST)

`white-whale:9aa9b52` booted by the harness (`server_up`, `STOP_PRODUCTION=1`): `production.env` plus the harness pins
(`WW_PREFIX_OWN_OUTPUT_KV=0`, `WW_IDLE_OWN_OUTPUT=0`, `WW_PREFIX_TURN_STEPS=0`, `WW_THINK_STYLE=none`), scratch
prefix tier. GPU job lock held from 18:24 (another agent's session held it 15:33 – 18:13).

| Host fact | Value |
|---|---|
| CPU socket cap | 225 W |
| RTX PRO 6000 ×2 | stock: max SM 3,090 MHz, memory 14,001 MHz, 600 W limit |
| Engram shards 47 / 48 | 100 % / 100 % resident before and after the tool run (read once at 18:34) |
| `nr_dirty`, IO pressure avg10 | 1,114 pages, 0.35 before; 3,452, 0.00 after |
| Xid | 0 → 0; fatal engine log lines 0 |

### Identity

Greedy planning C1 (`tools/app_build.py --tasks planning`): `61da3309f2d4…`, the 1214 reference. The API changes do
not touch the default path.

### Live API checks

`tools/api_conformance.py --base`: 9 / 9 pass. [`live_checks.py`](../results/agents/bench-compat-20261221/live_checks.py):
25 / 25 pass.

| Check | Result |
|---|---|
| Continuous-usage stream vs the plain request (greedy, 400 tokens) | Same text hash (`a0136f419836`), same 400 tokens; 402 chunks, every one with usage, first 0, monotonic, finish chunk = final usage |
| Tokens per chunk | 1 in all but one chunk (2): a speculative step's tokens arrive as separate text deltas |
| `ignore_eos: false` | Same hash as without the field |
| `ignore_eos: true`, "Reply with the word ok.", 256 | 256 tokens, `length`; the plain answer (`ok`, 10 tokens) is its prefix; no end-of-sequence text |
| What follows the end of sequence | A new turn: `<｜begin▁of▁sentence｜>` as text, then Chinese reasoning about the same request. Documented in API.md |
| `/metrics` | JSON for no header and `*/*`; Prometheus for `text/plain`, a scraper's `Accept`, `?format=prometheus` |
| `WW_METRICS_FORMAT` runtime flip | `prometheus`: no header gets the text format, `Accept: application/json` still JSON; reset: JSON, every flag back to its boot value |

### llm-inference-bench re-run

`WW_METRICS_FORMAT=prometheus` set at runtime, then the previous session's command, only `--output` changed
([COMMAND.txt](../results/agents/bench-compat-20261221/tool/COMMAND.txt)): C 1, 2, 4, 6 × contexts 0, 64k, 128k, 30 s
cells, `max_tokens` 2048, standalone cold prefill 32k and 128k.

- The tool now reports `Engine: vLLM (detected from metrics)`, metrics available, and every cell's aggregate source
  `openai_continuous_usage`. No cell is capacity-limited or underfilled; every request ran to 2,048 tokens.
- Server side, two ways: the tool's own Prometheus validation (`vllm:generation_tokens_total` over its window), and the
  engine's JSON `generated_tokens` polled every 2 s and interpolated over the cell window.

| Context | C | Tool aggregate tok/s | Tool server (Prometheus) | Δ | JSON poll | Δ |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 132.5 | 132.4 | +0.0 % | 132.8 | −0.3 % |
| 0 | 2 | 217.0 | 216.9 | +0.0 % | 215.8 | +0.6 % |
| 0 | 4 | 327.2 | 327.5 | −0.1 % | 324.6 | +0.8 % |
| 0 | 6 | 394.0 | 394.0 | +0.0 % | 390.3 | +1.0 % |
| 64k | 1 | 140.8 | 140.7 | +0.1 % | 139.0 | +1.3 % |
| 64k | 2 | 221.0 | 221.0 | −0.0 % | 219.3 | +0.8 % |
| 64k | 4 | 316.9 | 316.8 | +0.1 % | 316.1 | +0.3 % |
| 64k | 6 | 378.7 | 378.8 | −0.0 % | 375.3 | +0.9 % |
| 128k | 1 | 138.6 | 138.6 | +0.0 % | 137.6 | +0.7 % |
| 128k | 2 | 212.8 | 212.8 | +0.0 % | 210.3 | +1.2 % |
| 128k | 4 | 327.6 | 327.7 | −0.0 % | 327.1 | +0.2 % |
| 128k | 6 | 385.3 | 385.1 | +0.1 % | 386.5 | −0.3 % |

- Agreement: within ±0.1 % of the tool's Prometheus validation and within ±1.3 % of the 2 s JSON poll in every cell
  (the poll's interpolation over the tool's window is the coarser of the two). Before the change: −9 to +28 %.
- Cold prefill now validates server-side too (`prometheus:local_compute`): 32k 14,623 client / 14,645 server tok/s
  (2.24 s TTFT, 5 samples); 128k 16,209 / 16,226 (8.08 s, 2 samples).
- These are not production numbers: the harness pins differ from production (decode-KV reuse and own-output replay
  off), one run, temperature 1 reasoning prose. Do not compare them with the earlier run's production numbers.
- *Correction (2026-12-21, later):* the published tables used these numbers until production was measured with the
  same command ([llm-inference-bench-prod-20261221](llm-inference-bench-prod-20261221.md)): 0.2–14 % higher per cell,
  prefill −0.7 / −0.3 %.

## Other differences between the tool's expectations and White Whale

| Expectation | White Whale | Effect |
|---|---|---|
| `/v1/models` `data[0].max_model_len` (vLLM extension) | Not present | The tool's context length stays unknown; it caps its prefill list at 128k (no effect on this command) |
| vLLM `/version`, SGLang `/get_server_info` | 404 | Detection falls back to `/metrics`, as above |
| `/tokenize` (vLLM) | 404 | `--token-targeting exact` unavailable; the default estimate sizes the prompts (32,734 tokens for the 32k target) |
| `/v1/completions` | No route | The tool's scheduler-stress mode cannot run |
| `logit_bias` (the tool's fixed-token acceptance mode) | Ignored | That mode would not force a token |
| `vllm:cache_config_info` | Not exported | No KV budget; the tool relies on its queue checks (none queued here) |
| `reasoning` vs `reasoning_content` delta | `reasoning_content` | The tool reads either |
| `max_tokens` / `max_completion_tokens` | Both accepted | None |
| Default temperature | 1 (the pack has no `generation_config.json`, so vLLM's default is 1 too) | None |
| Headers | `Authorization: Bearer` accepted | None |
| Engine label | "vLLM" in the tool's output | Cosmetic, from the aliases; fixed by the upstream change below |

## Upstream change for the tool (draft, not opened)

**Title:** Detect White Whale and request the Prometheus format when scraping `/metrics`

**Body:**

- *Problem.* `scrape_metrics` and the engine probes request `/metrics` with httpx's default `Accept: */*`. Servers that
  serve several representations there cannot tell the tool from a dashboard or curl. White Whale (a native DeepSeek
  V4.1 Flash engine) answers JSON by default and the Prometheus text format to a request that asks for it; today it
  needs an operator setting (`WW_METRICS_FORMAT=prometheus`) and is reported as vLLM through compatibility aliases.
- *Change 1.* Send `Accept: text/plain;version=0.0.4;q=0.9,*/*;q=0.1` on every `/metrics` request
  (`scrape_metrics`, the detection probes, the stress-mode sampler). Servers that ignore `Accept` are unaffected.
- *Change 2.* Add `ENGINE_WHITE_WHALE`, detected by `white_whale_build_info` in `/metrics`, with a `metric_name` map:
  `running_reqs` = `white_whale_requests_running`; `queue_reqs` = `white_whale_requests_waiting` +
  `white_whale_requests_swapped`; `gen_tokens_total` = `white_whale_generation_tokens_total`;
  `prompt_tokens_total` = `white_whale_prompt_tokens_total` (sum of `source`); local compute =
  `{source="computed"}`, cached = `{source="cached"}`; `request_success_total` =
  `white_whale_requests_completed_total`; `prefill_time_sum` / `_count` = `white_whale_request_prefill_seconds_sum` /
  `_count`; `spec_drafts_total` = `white_whale_spec_rounds_total`, `spec_draft_tokens_total` =
  `white_whale_spec_draft_tokens_total`, `spec_accepted_tokens_total` = `white_whale_spec_accepted_tokens_total`
  (sum of `source`); utilization = `white_whale_kv_usage_ratio`. `METRIC_RE` needs `white_whale_` in its prefix group.
- *Testing.* Against White Whale ≥ the next release: engine shown as White Whale, server validation as with vLLM.

## Earlier White Whale numbers from the tool

The White Whale column of [BENCHMARKS.md, llm-inference-bench](../../BENCHMARKS.md#llm-inference-bench) comes from
session `llm-inference-bench-20261221` (production v1.5.0, before this change) and is the tool's own aggregate, which
credited each request at its end. That session's server-side counts (the engine's `generated_tokens`, 2 s poll, the
same cell windows; its report on branch `session/llm-inference-bench-20261221`, not on `main`):

| Context | C1 tool / server-side tok/s | C6 tool / server-side tok/s |
|---|---:|---:|
| 0 | 187.3 / 150.0 | 446.6 / 385.7 |
| 64k | 160.7 / 142.2 | 413.0 / 385.5 |
| 128k | 160.9 / 142.5 | 370.1 / 388.3 |

- Cold prefill is measured from the client's time to first token, so its White Whale numbers are unaffected.
- With this change the tool's aggregate is the server-side count within ±0.1 % ([re-run](#llm-inference-bench-re-run)).
- *Correction (2026-12-21, later):* session `llm-inference-bench-20261221` is now merged; its report is
  [llm-inference-bench-20261221.md](llm-inference-bench-20261221.md). BENCHMARKS.md's White Whale column now holds this
  session's [re-run](#llm-inference-bench-re-run) numbers.

## Production

- The session's exit trap restored production at 18:46 (`tools/ww up`, `white-whale:latest` = `c346924`), healthy.
- Roll of the tested image: [Roll](#roll).

## Roll

Merged to `main` as `611ed832` (with the Hyperflare session's merge), CI run 50958435977 green. Then, from the
production checkout:

| Step | Result |
|---|---|
| `LATEST=1 deploy/build-image.sh promote white-whale:9aa9b52` | `white-whale:latest` = `9aa9b52` (`sha256:ec2bced6e087`, the session-tested image, not a rebuild); `white-whale:previous` = `c346924` |
| Restart with the rotation tool (stop, switch), 18:57 | `/health` 200 at 18:59; container on `sha256:ec2bced6e087` |
| `/admin/flags` | Generation 0. Every value as before except two that the `tools/ww up` restore had set to their defaults (`WW_STEP_TIMING` `0`, `WW_SPEC_ACCEPT` `exact`) and the rotation tool leaves unset; plus the new `WW_METRICS_FORMAT` (unset = `json`) |
| Container environment | The same non-default settings (`WW_PREFIX_OWN_OUTPUT_KV=1`, `WW_Q_EPILOGUE_BF16=1`, ...); the other differences are default values listed or not |
| `/metrics` | JSON by default (`build.revision` `9aa9b52`, `prefill_count` present); Prometheus for `Accept: text/plain` |
| Streamed chat through LiteLLM | `ok`, 10 completion tokens (7 reasoning), usage chunk present |
| Xid | 0 before and after; no error lines in the engine log |

Rollback: `tools/ww rollback` (to `white-whale:c346924`).
