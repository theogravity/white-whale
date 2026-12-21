# Plan: llm-inference-bench community run, 2026-12-21

Goal: measure production White Whale (and, in the same lock window, the vLLM stack on the same pack) with the
community tool [llm-inference-bench](https://github.com/local-inference-lab/llm-inference-bench), as served.

| Item | Value |
|---|---|
| Tool | `llm_decode_bench.py` v0.9.2, commit `13ffdf582ef2`, venv with httpx 0.29.0, rich 15.0.0, psutil 7.2.2, nvidia-ml-py |
| Profile | The `lil-bench` `standard` profile (`lil_bench/standard.py`), run through `llm_decode_bench.py` with the arguments `lil-bench` builds |
| Change from `standard` | Concurrency `1,2,4,6` instead of `1,8,16`: both servers run at most 6 requests (`WW_MAX_SEQS=6`, vLLM `--max-num-seqs 6`), and `lil-bench` skips cells above the server's limit as "expected with this configuration" |
| Contexts | Decode 0, 64k, 128k; standalone cold prefill 32k, 128k (20 s each) |
| Cells | 12 decode cells, 30 s each, `max_tokens` 2048; tool defaults otherwise (temperature unset = server default 1, no reasoning field, `ignore_eos` sent) |
| Budget | About 15 min per engine; GSM8K (tool accuracy mode) only if the lock window allows |
| Engine settings | Unchanged: production as served (drafter on for both) |
| Gates before the timed run | No `hf download`; `nr_dirty` < 20,000 pages; `/proc/pressure/io` avg10 about 0; Engram shards 47/48 fully resident (read once if not); 225 W CPU cap; stock GPU clocks |
| Records | `/metrics` before/after each run (White Whale JSON: `generated_tokens`, `draft_proposed`, `draft_accepted`, `spec`; vLLM Prometheus spec-decode counters); a 2 s `/metrics` poll during the White Whale run |
| Lock | GPU job lock held for the whole window; `/tmp/ww-llmbench.RUNNING` / `.DONE` |
| Order | White Whale timed run, (GSM8K), stop White Whale, vLLM boot + 2 warm-up requests, Engram shard read, vLLM timed run, (GSM8K), stop vLLM, restore White Whale, health + one LiteLLM chat |

Known method differences to state in the report:

- White Whale has no `stream_options.continuous_usage_stats`: its usage arrives once per finished request, so the
  tool's "aggregate tok/s" credits whole requests at their end. Cross-checks: White Whale's server-side
  `generated_tokens` over each cell window (2 s poll) and C x per-request end-to-end tok/s.
- White Whale ignores `ignore_eos`; requests can end at EOS before 2048 tokens.
- Thinking is on by default in White Whale; the tool counts reasoning chunks as output.
