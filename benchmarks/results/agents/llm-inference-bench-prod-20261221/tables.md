Tool 0.9.2, engine detected: vllm, metrics available: True, temperature None, max_tokens 2048, ignore_eos True

| Context | C | Tool aggregate tok/s | Source | Tool server (Prometheus) tok/s | Δ tool vs Prometheus | JSON poll tok/s | Δ tool vs JSON poll | Output tokens avg | Requests done | Accept len (tool) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 150.9 | openai_continuous_usage | 150.8 | +0.0 % | 151.5 | -0.4 % | 2048 | 2 | 2.15 |
| 0 | 2 | 233.3 | openai_continuous_usage | 233.2 | +0.0 % | 231.8 | +0.6 % | 2048 | 3 | 2.05 |
| 0 | 4 | 338.8 | openai_continuous_usage | 338.7 | +0.0 % | 336.7 | +0.6 % | 2048 | 4 | 2.02 |
| 0 | 6 | 401.5 | openai_continuous_usage | 401.4 | +0.0 % | 397.1 | +1.1 % | 2048 | 6 | 2.02 |
| 64k | 1 | 143.0 | openai_continuous_usage | 143.0 | +0.0 % | 142.0 | +0.7 % | 2048 | 2 | 2.11 |
| 64k | 2 | 223.3 | openai_continuous_usage | 223.2 | +0.0 % | 218.3 | +2.3 % | 2048 | 2 | 2.00 |
| 64k | 4 | 320.0 | openai_continuous_usage | 320.0 | +0.0 % | 320.5 | -0.1 % | 2048 | 4 | 1.96 |
| 64k | 6 | 388.4 | openai_continuous_usage | 388.4 | +0.0 % | 389.9 | -0.4 % | 2048 | 6 | 2.00 |
| 128k | 1 | 146.1 | openai_continuous_usage | 146.0 | +0.0 % | 144.5 | +1.1 % | 2048 | 2 | 2.19 |
| 128k | 2 | 225.0 | openai_continuous_usage | 225.0 | +0.0 % | 224.0 | +0.4 % | 2048 | 2 | 2.05 |
| 128k | 4 | 328.2 | openai_continuous_usage | 328.0 | +0.0 % | 326.4 | +0.6 % | 2048 | 4 | 2.08 |
| 128k | 6 | 390.1 | openai_continuous_usage | 389.8 | +0.1 % | 389.1 | +0.3 % | 2048 | 6 | 2.03 |

Largest |Δ|: 2.3 %

Prefill (standalone cold profile):

| Context | Prompt tokens | TTFT s | Client tok/s | N | Method | Server tok/s | Server valid |
|---|---:|---:|---:|---:|---|---:|---|
| 32k | 32,734 | 2.25 | 14,518 | 5 | client | 14,541 | prometheus:local_compute  |
| 128k | 130,949 | 8.10 | 16,163 | 2 | client | 16,179 | prometheus:local_compute  |
