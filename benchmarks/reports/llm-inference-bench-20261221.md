# Community benchmark: llm-inference-bench on White Whale and vLLM (2026-12-21 PST)

Session record of one run of the community tool
[llm-inference-bench](https://github.com/local-inference-lab/llm-inference-bench) against production White Whale and,
in the same GPU-lock window, against the vLLM stack on the same 1214 pack. Read it for the tool's numbers, what content
they measure, and how they relate to [BENCHMARKS.md](../../BENCHMARKS.md). Plan:
[plans/llm-inference-bench-20261221.md](../harness/plans/llm-inference-bench-20261221.md); raw data:
[results/agents/llm-inference-bench-20261221/](../results/agents/llm-inference-bench-20261221/).

> **Correction (2026-12-21, after the run):** White Whale now sends `continuous_usage_stats`
> (`white-whale:9aa9b52`). Session bench-compat re-ran the same command against it: the tool's own aggregates now
> agree with the server-side counts within ±0.1 % (Prometheus) and ±1.3 % (JSON poll)
> ([re-run](bench-compat-20261221.md#llm-inference-bench-re-run)). [BENCHMARKS.md](../../BENCHMARKS.md#llm-inference-bench)
> uses those re-run numbers. This report's records below are unchanged.
>
> **Correction (2026-12-21, later):** the re-run used the harness test pins. Production measured as it serves with
> the same command ([llm-inference-bench-prod-20261221](llm-inference-bench-prod-20261221.md)) agrees with this
> report's server-side counts within −1.4 to +4.1 % per cell; BENCHMARKS.md now uses that run.

## Setup

| | |
|---|---|
| Tool | `llm_decode_bench.py` v0.9.2, commit [`13ffdf582ef2`](https://github.com/local-inference-lab/llm-inference-bench/tree/13ffdf582ef271645a8b75fa7902ecf15f600c24) (2026-11-30), unmodified; venv with httpx 0.29.0, rich 15.0.0, psutil 7.2.2, nvidia-ml-py 13.620.70, Python 3.14.7 |
| Profile | The tool's standardized `lil-bench` `standard` profile (`lil_bench/standard.py`), run through `llm_decode_bench.py` with the arguments `lil-bench` builds; `lil-bench` itself was not used (it needs an upload token and runs p2pmark beside the server) |
| Change from `standard` | Concurrency 1, 2, 4, 6 instead of 1, 8, 16: both servers run at most 6 requests (`WW_MAX_SEQS=6`, vLLM `--max-num-seqs 6`), and `lil-bench` skips cells above the server's limit as "expected with this configuration" |
| White Whale | Production container `white-whale`, image `white-whale:latest` = `c346924` (v1.5.0), production's flags, drafter as served (released DSpark head, solo width 6, lookup drafting on) |
| vLLM | `dsv41-flash-exl3` from model-cli, image `dsv41-flash-1214-exl3-3bpw-sm120-lmcache` (`sha256:3689a42b8a15`), DSpark k = 5, as served; booted 14:47:47, healthy after 311 s, two short untimed warm-up requests |
| Runs | One run per engine (not the two-boot rule of [BENCHMARKS.md](../../BENCHMARKS.md)); White Whale 14:36:39–14:45:25, vLLM 14:54:15–15:03:18 |
| Lock | GPU job lock held 14:36:39–15:08:57 for both engines and the restore |

The decode command (White Whale; vLLM identical apart from `--output`), from `WW_COMMAND.txt`:

```
python -I llm_decode_bench.py --host http://127.0.0.1 --port 8001 --model 'DeepSeek V4.1 Flash' \
  --concurrency 1,2,4,6 --contexts 0,65536,131072 --duration 30 --max-tokens 2048 --display-mode plain \
  --output <engine>/decode.json --no-resume --no-calibration-cache --hw-monitor-interval 2 \
  --standalone-prefill --prefill-contexts 32768,131072 --prefill-duration 20
```

The key reached the tool only through `LLM_BENCH_API_KEY`; no result file contains it.

## Host

| Fact | White Whale run | vLLM run |
|---|---|---|
| `hf download` processes | 0 | 0 |
| `nr_dirty` (pages) | 1,012 before, 1,466 after | 1,125 before, 1,190 after |
| `/proc/pressure/io` some avg10 | 0.02 before, 0.00 after | 0.34 before, 0.00 after |
| CPU socket power cap (`hwmon5` `amd_hsmp_hwmon`) | 225 W | 225 W |
| RTX PRO 6000 ×2 | stock: max SM 3,090 MHz, memory 14,001 MHz, 600 W limit, no locked clocks | same |
| Engram shards 47 / 48 in the page cache | 100 % / 100 % before and after (read once at 14:35, when they were 74.6 %) | 0.0 % / 0.0 % after boot; 0.1 % / 5.2 % right after a full read at 14:53; 19.1 % / 23.2 % after the run |

- vLLM's boot evicted the shards, and a full read did not stay resident beside vLLM (59 GiB page cache left). This
  matches [BENCHMARKS.md, page cache](../../BENCHMARKS.md#vllm-prefill-and-the-page-cache): vLLM's decode reads missed
  Engram rows from NVMe.
- Production was restored at 15:07:15 (`white-whale:latest`, healthy 15:08:56), and one chat through LiteLLM
  answered `ok`.

## What the tool decodes

| Property | Value |
|---|---|
| Request | One user message: an architecture-prose padding document (20 fixed sentences, sized to the context) plus a fixed request for "an extremely detailed, comprehensive encyclopedia article about the complete history of mathematics" |
| Concurrent streams | Every stream in a cell sends the same prompt; the decode cells restore that prefix from the cache (White Whale: 8,128 of 8,191 tokens in the smoke test; vLLM: its prefix cache) |
| Sampling | No `temperature` (server default 1), no reasoning field (thinking on by default on both engines), `max_tokens` 2048, `ignore_eos: true`, `stream_options.include_usage` + `continuous_usage_stats` |
| Content generated | **Reasoning prose.** On White Whale 112,556 of 113,648 generated tokens (99.0 %) were thinking, and every request stopped at 2048 inside the thinking: the model never reached the article. vLLM's split was not recorded; its warm-up replies were thinking too |
| Code | None. This is the average / prose class of [Throughput by content class](../../BENCHMARKS.md#throughput-by-content-class), not coding |

**Drafter on this content.** Both drafters engage, at prose rates:

| Engine | Draft rounds | Proposed per round | Accepted per round | Acceptance | Accepted drafts in generated tokens |
|---|---:|---:|---:|---:|---:|
| White Whale, learned (DSpark head, confidence-gated width) | 53,415 | 1.53 | 1.01 | 66.5 % | 48.2 % (with lookup) |
| White Whale, lookup | 123 | 16.7 | 5.28 | 31.6 % | |
| vLLM, DSpark k = 5 | 26,295 | 5.00 | 1.44 | 28.9 % | 59.0 % |

- Per position, vLLM accepted 17,939 / 10,430 / 5,571 / 2,733 / 1,277 tokens (positions 1–5); the tool's accept length
  is 2.34–2.52 tokens per step.
- On code the same heads land 5.49 (White Whale) and 5.19 (vLLM) tokens per C1 404k step
  ([BENCHMARKS.md, Decode](../../BENCHMARKS.md#decode)).

## Method differences between the two engines

| Difference | Effect |
|---|---|
| White Whale has no `continuous_usage_stats`: usage arrives in the last chunk of each request | The tool still labels the source `openai_continuous_usage`, but credits each whole 2048-token request at its end. White Whale's tool aggregate is off by −9 to +28 % per cell (C1 ctx 0: 187.3 against 150.0 server-side) |
| White Whale ignores `ignore_eos` | No effect here: every White Whale request ran to 2048 tokens |
| The tool reads no White Whale `/metrics` (JSON, not Prometheus) | It reports no server validation for White Whale and detects it as an "OpenAI-compatible proxy" |
| Per-cell window | vLLM C4 / C6 requests take longer than the 30 s window (no request completes); the aggregate is still exact for vLLM, from continuous usage |

The White Whale decode numbers below are therefore **server-side**: the engine's `generated_tokens` counter, polled
every 2 s, interpolated over each cell's measured window (the tool's `ready` event plus its window length). They agree
with C × the tool's per-request end-to-end tok/s within −2.3 to +3.2 % and with the tool's per-client p50 at C1 within
1.2 %. The tool's own headline is kept in a column.

## Results

### Sustained decode, aggregate tok/s (reasoning prose)

Bold marks the leader; Δ % = (White Whale server-side − vLLM) ÷ vLLM.

| Context | C | White Whale (server-side) | White Whale (tool headline) | vLLM (tool) | Δ % |
|---|---:|---:|---:|---:|---:|
| 0 | 1 | **150.0** | 187.3 | 89.3 | +68.1 % |
| 0 | 2 | **225.9** | 205.8 | 134.8 | +67.6 % |
| 0 | 4 | **327.9** | 414.1 | 168.7 | +94.3 % |
| 0 | 6 | **385.7** | 446.6 | 190.7 | +102.2 % |
| 64k | 1 | **142.2** | 160.7 | 99.9 | +42.3 % |
| 64k | 2 | **220.9** | 266.8 | 136.5 | +61.9 % |
| 64k | 4 | **324.7** | 375.1 | 173.8 | +86.9 % |
| 64k | 6 | **385.5** | 413.0 | 197.2 | +95.5 % |
| 128k | 1 | **142.5** | 160.9 | 100.8 | +41.4 % |
| 128k | 2 | **223.7** | 285.6 | 130.5 | +71.4 % |
| 128k | 4 | **319.8** | 350.2 | 163.5 | +95.6 % |
| 128k | 6 | **388.3** | 370.1 | 201.9 | +92.3 % |

### Per-client latency (tool, client side)

| Context | C | Per-client tok/s p50, WW / vLLM | TTFT p50 s, WW / vLLM | ITL p50 ms, WW / vLLM |
|---|---:|---|---|---|
| 0 | 1 | **150.4** / 94.1 | **0.041** / 0.218 | **6.65** / 10.76 |
| 0 | 6 | **67.2** / 32.9 | **0.205** / 0.543 | **14.88** / 30.43 |
| 64k | 1 | **140.6** / 102.7 | **0.042** / 0.288 | **7.11** / 9.73 |
| 64k | 6 | **58.4** / 35.2 | **0.184** / 0.638 | **17.14** / 28.38 |
| 128k | 1 | **143.6** / 104.7 | **0.060** / 0.324 | **6.97** / 9.57 |
| 128k | 6 | **64.3** / 33.9 | **0.357** / 1.208 | **15.54** / 29.52 |

- TTFT in the decode cells is a warm first token: the shared prompt is restored from each engine's prefix cache.
- C2 and C4 rows, time to second token and request counts are in `tables.md` in the raw data.

### Cold prefill (tool's standalone profile, client prompt tokens ÷ TTFT)

| Context | Prompt tokens | White Whale tok/s (TTFT s, N) | vLLM tok/s (TTFT s, N) | Δ % |
|---|---:|---|---|---:|
| 32k | 32,743 | **14,459** (2.27, 8) | 13,166 (2.49, 5) | +9.8 % |
| 128k | 130,965 | **15,632** (8.38, 3) | 13,717 (9.55, 2) | +14.0 % |

vLLM's prefill ran with its Engram shards 0–5 % resident ([Host](#host)); BENCHMARKS.md compares prefill against its
71–73 % resident run.

### GSM8K (tool's accuracy mode)

| | White Whale | vLLM |
|---|---|---|
| Items | 200 of 1,319: the tool's deterministic evenly spread subset (`--profile-runs 200`) | same |
| Settings | temperature 0, `max_tokens` 131,072, C6 (`--profile-concurrency 6`; default 30), thinking on (server default) | same |
| Accuracy | **96.0 %** (192 / 200), Wilson 95 % 92.3–98.0 % | 95.5 % (191 / 200), Wilson 95 % 91.7–97.6 % |
| Completion tokens mean / p90 | 212 / 384 | 243 / 392 |
| Truncated, unparseable, errors | 0 | 0 |

- The default full set (1,319 items) did not fit the lock window.
- The tool's paired comparison (`gsm8k-paired.log`): +0.5 points, exact McNemar p = 1, flips 0 against 1; equal.
- The repo's own GSM8K-200 (99.0 against 98.5 %, [BENCHMARKS.md](../../BENCHMARKS.md)) uses a different prompt,
  subset and scorer, so the levels are not comparable.

## Against the repo harness

The tool's cells are reasoning prose; the harness's headline decode rows are code. Nearest cells:

| Class | Fixture | White Whale | vLLM | Source |
|---|---|---:|---:|---|
| **Prose (average)** | Tool, C1 128k, reasoning prose | 142.5 | 100.8 | this report |
| **Prose (average)** | Tool, C6 128k, reasoning prose | 388.3 | 201.9 | this report |
| **Prose (average)** | Harness, C6 ~400k essays, pass 2 | 338.5 | 221.2 | [BENCHMARKS.md, Decode](../../BENCHMARKS.md#decode) |
| Coding / peak | Harness, C1 ~128k code edit (decode matrix) | 456.3 | 260.9 | [BENCHMARKS.md, decode matrix](../../BENCHMARKS.md#aggregate-decode-toks-per-run) |
| Coding / peak | Harness, C6 ~128k code edit (decode matrix) | 727.8 | 572.2 | same |
| Coding / peak | Harness, short coding decode C1 / C6 | 462.7 / 878.0 | 277.8 / 658.1 | [BENCHMARKS.md, Decode](../../BENCHMARKS.md#decode) |
| Prefill | Tool cold 128k (tok/s) | 15,632 | 13,717 | this report |
| Prefill | Harness cold 196k (tok/s; vLLM run V1, 73 % resident) | 16,131 | 15,202 | [BENCHMARKS.md, Prefill](../../BENCHMARKS.md#prefill) |

Method differences:

| | Tool | Harness |
|---|---|---|
| Content | Thinking about an article request, cut at 2,048 tokens | Code edits (1,500 tokens, greedy), coding asks, 400k essays |
| Sampling | Server default temperature 1 | Greedy for the decode matrix |
| Prompts | All streams share one prompt (restored from cache) | Every client its own module (no shared prefix) |
| Aggregate | Tokens in a 30 s window after a readiness warm-up, streams restarted as they finish | (Generated − first tokens) ÷ first token to last byte, two measured waves |
| Runs | One per engine | Two fresh boots per engine |
| vLLM page cache | Engram 0–23 % resident | 6–43 % (decode matrix and V2), 71–73 % (V1) |

- At ~128k the prose lead is smaller at C1 than on code (+41 against +75 %) and larger at C6 (+92 against +27 %).
- Prose against code at ~128k: vLLM runs at 39 % (C1) and 35 % (C6) of its code-edit rate, White Whale at 31 % and
  53 %.
- White Whale's learned drafter accepts 1.0 token per round on this text; the confidence gate keeps its proposals
  short (1.53 per round). vLLM proposes 5 and accepts 1.44.
- White Whale's prose C6 128k (388.3) is above its harness essays at ~400k (338.5): shorter context, shared prompt.

## Not done

- The full GSM8K set (1,319 items) and the tool's `--tool-eval` mode: they did not fit the lock window.
- A second run per engine.
- The tool's `lil-bench` upload: no token; nothing was uploaded.
