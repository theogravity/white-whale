# llm-inference-bench on production White Whale (2026-12-21 PST)

Session record of one run of the community tool
[llm-inference-bench](https://github.com/local-inference-lab/llm-inference-bench) against production White Whale
exactly as it serves. Read it for the numbers now in [BENCHMARKS.md](../../BENCHMARKS.md#llm-inference-bench) and
[HYPERFLARE.md](../../HYPERFLARE.md), and for why they differ from the pinned re-run they replace. Raw data:
[results/agents/llm-inference-bench-prod-20261221/](../results/agents/llm-inference-bench-prod-20261221/).

## Why this run

The published White Whale column came from the
[bench-compat re-run](bench-compat-20261221.md#llm-inference-bench-re-run), which booted the image through the harness
with its test pins (`WW_PREFIX_OWN_OUTPUT_KV=0`, `WW_IDLE_OWN_OUTPUT=0`, `WW_PREFIX_TURN_STEPS=0`, scratch prefix tier).
Production runs with all three on. This run measures the production container instead.

## Setup

| | |
|---|---|
| Engine | Production container `white-whale`, image `white-whale:latest` = `9aa9b52` (`sha256:ec2bced6e087`), started 18:57 PST, uptime 1,477 s and 1 request before the run |
| Settings | Production's, untouched: `/admin/flags` generation 0 before. Only change: `WW_METRICS_FORMAT=prometheus` set at runtime before the run (generation 1), reset after it (generation 2, every flag equal to the start: `flags-start.json`, `flags-end.json`) |
| Tool | `llm_decode_bench.py` v0.9.2, commit `13ffdf582ef2`, its venv, unmodified; key only through `LLM_BENCH_API_KEY` |
| Command | The command of session llm-inference-bench-20261221; only `--output` differs ([COMMAND.txt](../results/agents/llm-inference-bench-prod-20261221/tool/COMMAND.txt)) |
| Runs | One (the user's choice); decode run 19:23:34–19:32:30 PST |
| Lock | GPU job lock held 19:22:18–19:50:31 |

```
python -I llm_decode_bench.py --host http://127.0.0.1 --port 8001 --model 'DeepSeek V4.1 Flash' \
  --concurrency 1,2,4,6 --contexts 0,65536,131072 --duration 30 --max-tokens 2048 --display-mode plain \
  --output tool/decode.json --no-resume --no-calibration-cache --hw-monitor-interval 2 \
  --standalone-prefill --prefill-contexts 32768,131072 --prefill-duration 20
```

## Host

| Fact | Before | After |
|---|---|---|
| `hf download` processes | 0 | 0 |
| `nr_dirty` (pages) | 1,032 | 1,971 |
| `/proc/pressure/io` some avg10 | 0.03 | 0.00 |
| CPU socket power cap | 225 W | 225 W |
| RTX PRO 6000 ×2 | stock: max SM 3,090 MHz, memory 14,001 MHz, 600 W limit, no locked clocks | same |
| Engram shards 47 / 48 in the page cache | 100 % / 100 % (read once at 19:22) | 100 % / 100 % |
| Xid | 0 | 0 |

## Results

The tool detected the engine through the `vllm:*` aliases, read its Prometheus counters, and took every cell's
aggregate from continuous usage. No cell was capacity-limited or underfilled; every request ran to 2,048 tokens.

### Decode, aggregate tok/s (reasoning prose, T = 1)

| Context | C | White Whale, tool | Tool server (Prometheus) | Δ | JSON poll (2 s) | Δ | vLLM | Hyperflare |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 150.9 | 150.8 | +0.0 % | 151.5 | −0.4 % | 89.3 | **231.0** |
| 0 | 2 | 233.3 | 233.2 | +0.0 % | 231.8 | +0.6 % | 134.8 | **359.2** |
| 0 | 4 | 338.8 | 338.7 | +0.0 % | 336.7 | +0.6 % | 168.7 | **521.1** |
| 0 | 6 | 401.5 | 401.4 | +0.0 % | 397.1 | +1.1 % | 190.7 | **655.1** |
| 64k | 1 | 143.0 | 143.0 | +0.0 % | 142.0 | +0.7 % | 99.9 | **233.5** |
| 64k | 2 | 223.3 | 223.2 | +0.0 % | 218.3 | +2.3 % | 136.5 | **369.2** |
| 64k | 4 | 320.0 | 320.0 | +0.0 % | 320.5 | −0.1 % | 173.8 | **515.3** |
| 64k | 6 | 388.4 | 388.4 | +0.0 % | 389.9 | −0.4 % | 197.2 | **638.0** |
| 128k | 1 | 146.1 | 146.0 | +0.0 % | 144.5 | +1.1 % | 100.8 | **230.7** |
| 128k | 2 | 225.0 | 225.0 | +0.0 % | 224.0 | +0.4 % | 130.5 | **356.1** |
| 128k | 4 | 328.2 | 328.0 | +0.0 % | 326.4 | +0.6 % | 163.5 | **517.2** |
| 128k | 6 | 390.1 | 389.8 | +0.1 % | 389.1 | +0.3 % | 201.9 | **652.6** |

- vLLM: [session llm-inference-bench-20261221](llm-inference-bench-20261221.md); Hyperflare:
  [session hyperflare-20261221](hyperflare-comparison-20261221.md#llm-inference-bench). Both unchanged.
- Server-side validation: within 0.1 % of the tool's Prometheus count in every cell, −0.4 to +2.3 % of the JSON
  `generated_tokens` poll (interpolated over the cell window, the coarser of the two).
- Hyperflare leads White Whale by +53 to +67 % per cell; White Whale leads vLLM by +43 to +111 %.
- TTFT p50 (warm, the shared prompt is restored from the prefix cache): C1 0.037–0.044 s, C6 0.141–0.168 s.

### Cold prefill (tool's standalone profile)

| Context | Prompt tokens | TTFT s (N) | White Whale tok/s | Server (Prometheus) | vLLM | Hyperflare |
|---|---:|---:|---:|---:|---:|---:|
| 32k | 32,734 | 2.25 (5) | 14,518 | 14,541 | 13,166 | **22,115** |
| 128k | 130,949 | 8.10 (2) | 16,163 | 16,179 | 13,717 | **23,086** |

- Hyperflare +52 / +43 % over White Whale; White Whale +10 / +18 % over vLLM.

### `/metrics` over the decode run

| Counter (after − before) | Production run | Pinned re-run |
|---|---:|---:|
| Generated tokens (reasoning) | 114,673 (114,601) | 111,602 (110,997) |
| Learned drafter: rounds, proposed / accepted per round, acceptance | 52,670, 1.56 / 1.04, 66.8 % | 51,215, 1.57 / 1.04, 66.4 % |
| Lookup drafter: rounds, proposed / accepted per round | 152, 16.95 / 4.55 | 174, 17.48 / 4.98 |
| `own_output.kv_reused_decode_rows`, `kv_restores`, replays | 0, 0, 0 | 0 (off) |
| Expert-cache misses (miss rate) | 108,315 (0.50 %) | 193,948 (0.93 %) |
| Decode layers that fetched a missing expert (`fetch_split_layers`) | 88,288 | 148,859 |

- Decode-KV reuse and own-output replay never engaged: every request is a fresh single-message prompt, never an
  extension of the engine's previous answer.

## Against the pinned run

| Context | C1 prod / pinned | C2 | C4 | C6 |
|---|---|---|---|---|
| 0 | 150.9 / 132.5 (+13.9 %) | 233.3 / 217.0 (+7.5 %) | 338.8 / 327.2 (+3.6 %) | 401.5 / 394.0 (+1.9 %) |
| 64k | 143.0 / 140.8 (+1.6 %) | 223.3 / 221.0 (+1.0 %) | 320.0 / 316.9 (+1.0 %) | 388.4 / 378.7 (+2.6 %) |
| 128k | 146.1 / 138.6 (+5.4 %) | 225.0 / 212.8 (+5.7 %) | 328.2 / 327.6 (+0.2 %) | 390.1 / 385.3 (+1.2 %) |

- Prefill: 14,518 / 16,163 against 14,623 / 16,209 tok/s (−0.7 / −0.3 %, flat).
- Production is higher in every decode cell. Acceptance per step is equal (tool accept length 1.94–2.19 across both
  runs); the difference is step rate (C1 context 0: 70.1 against 62.0 steps/s).
- The settings that differ did not act: the own-output counters stayed at 0 in production.
- Likeliest cause, not isolated: engine state. The pinned engine had run greedy code (the planning identity gate) and
  the API checks before the tool (45 requests), so its expert cache held a code-shaped set; it missed 79 % more
  experts over the run. The gap is largest on the first cell (C1 context 0, run first) and shrinks as the cache adapts.
- T = 1 content also varies run to run; C1 cells hold two requests each. One run per side.

## Against the earlier server-side counts

Session llm-inference-bench-20261221 measured production v1.5.0 (`c346924`, same engine without the API changes)
and counted server-side, because the tool's own aggregate was wrong then:

| Context | C1 now / then | C2 | C4 | C6 |
|---|---|---|---|---|
| 0 | 150.9 / 150.0 | 233.3 / 225.9 | 338.8 / 327.9 | 401.5 / 385.7 |
| 64k | 143.0 / 142.2 | 223.3 / 220.9 | 320.0 / 324.7 | 388.4 / 385.5 |
| 128k | 146.1 / 142.5 | 225.0 / 223.7 | 328.2 / 319.8 | 390.1 / 388.3 |

- −1.4 to +4.1 % per cell: the two production runs agree, and the tool now reports production correctly.

## GSM8K

The tool's GSM8K mode at its defaults (1,319 items, concurrency 30, temperature 0;
[GSM8K_COMMAND.txt](../results/agents/llm-inference-bench-prod-20261221/tool/GSM8K_COMMAND.txt)) did not fit:

- the 18-minute budget stopped it with 1,318 of 1,319 requests completed (server counters), so the tool wrote no
  result;
- not re-run. The full set needs ~19 minutes on production at this concurrency.

The tool requests temperature 0 in this mode, so White Whale and vLLM decoded greedily in the earlier GSM8K-200
rows; only Hyperflare (fixed T = 1) sampled. The documents that said "all at T = 1" carry a dated correction.

## Production at the end

`/health` 200, `/admin/flags` values equal to the start (generation 2 after the set and the reset), `/metrics` JSON
again for clients without an `Accept` header, Xid 0 → 0, no requests in flight.
