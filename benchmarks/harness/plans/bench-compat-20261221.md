# Plan: bench compatibility check (llm-inference-bench), 2026-12-21

Goal: verify on the GPU that the three API changes of `feature/bench-compat` (continuous usage, `ignore_eos`,
Prometheus `/metrics`) work against the real engine, change no output, and that the community tool
[llm-inference-bench](https://github.com/local-inference-lab/llm-inference-bench) now measures White Whale correctly:
its own aggregate within about 2 % of the server-side counts per cell, with its server-side validation available.
Previous run and its method gaps: `benchmarks/reports/llm-inference-bench-20261221.md` on branch
`session/llm-inference-bench-20261221`.

| Item | Value |
|---|---|
| Image | `white-whale:9aa9b52` (`feature/bench-compat` 9aa9b52), booted by the harness (`server_up`, `STOP_PRODUCTION=1`): `production.env` + the harness pins (`WW_THINK_STYLE=none`, `WW_PREFIX_TURN_STEPS=0`, `WW_IDLE_OWN_OUTPUT=0`, `WW_PREFIX_OWN_OUTPUT_KV=0`, `WW_DEFAULT_MAX_TOKENS` unset), scratch prefix tier |
| Lock | `gpu_lock_take` for the whole session; refused (exit 75) = retry every 10 min |
| Identity | Greedy planning C1 (`tools/app_build.py --tasks planning`): hash must start with `61da3309f2d4` (the 1214 pack, harness pins) |
| API checks (live, tiny requests) | `tools/api_conformance.py --base` (SDK parsers; two known false FAILs on live content); `live_checks.py`: continuous-usage stream (monotonic, final = finish chunk, text and tokens equal to the plain request), `ignore_eos` (runs to `max_tokens`, `length`, no end-of-sequence text, prefix equal to the plain answer), `/metrics` JSON by default, Prometheus on `Accept: text/plain` / `?format=prometheus`, the runtime flip of `WW_METRICS_FORMAT` |
| Tool run | `WW_METRICS_FORMAT=prometheus` set at runtime (`POST /admin/flags`), then the previous session's exact command (`WW_COMMAND.txt`; only `--output` differs); reset afterwards |
| Host gates before the timed run | No `hf download`; `nr_dirty` < 20,000 pages; `/proc/pressure/io` some avg10 < 0.5; Engram shards 47/48 fully resident (read once if not); record the 225 W CPU cap and stock GPU clocks |
| Records | 2 s JSON `/metrics` poll (`?format=json`) during the tool run; Prometheus and JSON samples before and after; Xid before and after; engine log scan |
| Pass | Every cell: the tool's `aggregate_source` is `openai_continuous_usage`, its aggregate within ~2 % of its own Prometheus `server_gen_throughput` and of the JSON-poll interpolation; the tool reports engine vLLM (compatibility aliases) with metrics available; no Xid, no fatal line |
| Budget | Boot ~5 min, identity ~5 min, checks ~5 min, tool run ~10 min, restore ~5 min: ~30 min of lock time |
| End | Flags reset, harness engine down, production restored by the restore rule (`tools/ww up`, then `white-whale:latest`), health and one LiteLLM chat |
