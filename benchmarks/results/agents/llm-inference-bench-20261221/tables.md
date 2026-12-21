## vllm  (tool 0.9.2, engine detected: vllm, temperature None, max_tokens 2048, ignore_eos sent True)

### Prefill (standalone cold profile)

| Context | Prompt tokens | TTFT s | Client tok/s | N | Method |
|---|---:|---:|---:|---:|---|
| 32k | 32,743 | 2.49 | 13,166 | 5 | client |
| 128k | 130,965 | 9.55 | 13,717 | 2 | client |

### Sustained decode

| Context | C | Aggregate tok/s (tool) | C x e2e per-user tok/s | Per-user tok/s p50 | TTFT p50 s | TTST p50 ms | ITL p50 ms | Output tokens avg | Requests done | Source | Server gen tok/s (tool, Prometheus) | Accept len (tool) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 0 | 1 | 89.3 | 83.0 | 94.1 | 0.218 | 32.8 | 10.76 | 2048 | 1 | openai_continuous_usage | 89.2 | 2.52 |
| 0 | 2 | 134.8 | 132.8 | 75.1 | 0.289 | 42.6 | 13.46 | 2048 | 2 | openai_continuous_usage | 134.8 | 2.35 |
| 0 | 4 | 168.7 | 0.0 | 45.3 | 0.502 | 60.7 | 22.08 | 1583 | 0 | openai_continuous_usage | 168.5 | 2.39 |
| 0 | 6 | 190.7 | 0.0 | 32.9 | 0.543 | 99.4 | 30.43 | 1153 | 0 | openai_continuous_usage | 190.5 | 2.36 |
| 64k | 1 | 99.9 | 101.1 | 102.7 | 0.288 | 14.9 | 9.73 | 2048 | 1 | openai_continuous_usage | 99.9 | 2.45 |
| 64k | 2 | 136.5 | 137.6 | 71.8 | 0.380 | 6.1 | 13.93 | 2048 | 2 | openai_continuous_usage | 136.4 | 2.34 |
| 64k | 4 | 173.8 | 0.0 | 46.0 | 0.750 | 0.8 | 21.72 | 1554 | 0 | openai_continuous_usage | 173.5 | 2.44 |
| 64k | 6 | 197.2 | 0.0 | 35.2 | 0.638 | 1.3 | 28.38 | 1177 | 0 | openai_continuous_usage | 196.8 | 2.46 |
| 128k | 1 | 100.8 | 107.8 | 104.7 | 0.324 | 0.3 | 9.57 | 2048 | 1 | openai_continuous_usage | 100.7 | 2.44 |
| 128k | 2 | 130.5 | 131.1 | 75.1 | 0.495 | 1.0 | 13.48 | 2048 | 2 | openai_continuous_usage | 130.4 | 2.35 |
| 128k | 4 | 163.5 | 0.0 | 43.4 | 0.766 | 1.6 | 23.06 | 1508 | 0 | openai_continuous_usage | 163.3 | 2.42 |
| 128k | 6 | 201.9 | 0.0 | 33.9 | 1.208 | 3.1 | 29.52 | 1148 | 0 | openai_continuous_usage | 201.4 | 2.43 |

### vLLM /metrics spec-decode counters, decode run (after - before)

- vllm:generation_tokens_total: 64,302
- vllm:spec_decode_num_accepted_tokens_created: 0
- vllm:spec_decode_num_accepted_tokens_per_pos_created[pos0]: 0
- vllm:spec_decode_num_accepted_tokens_per_pos_created[pos1]: 0
- vllm:spec_decode_num_accepted_tokens_per_pos_created[pos2]: 0
- vllm:spec_decode_num_accepted_tokens_per_pos_created[pos3]: 0
- vllm:spec_decode_num_accepted_tokens_per_pos_created[pos4]: 0
- vllm:spec_decode_num_accepted_tokens_per_pos_total[pos0]: 17,939
- vllm:spec_decode_num_accepted_tokens_per_pos_total[pos1]: 10,430
- vllm:spec_decode_num_accepted_tokens_per_pos_total[pos2]: 5,571
- vllm:spec_decode_num_accepted_tokens_per_pos_total[pos3]: 2,733
- vllm:spec_decode_num_accepted_tokens_per_pos_total[pos4]: 1,277
- vllm:spec_decode_num_accepted_tokens_total: 37,950
- vllm:spec_decode_num_draft_tokens_created: 0
- vllm:spec_decode_num_draft_tokens_total: 131,475
- vllm:spec_decode_num_drafts_created: 0
- vllm:spec_decode_num_drafts_total: 26,295
- accepted per draft round 1.44 of 5.00 proposed; acceptance 28.9%; accepted share of generated tokens 59.0%

### GSM8K

- .metadata.max_tokens: 131072
- .metadata.max_tokens_omitted: False
- .metadata.correct_regex: 
- .metadata.dataset_items_total: 1319
- .metadata.temperature: 0.0

## ww  (tool 0.9.2, engine detected: openai_proxy, temperature None, max_tokens 2048, ignore_eos sent True)

### Prefill (standalone cold profile)

| Context | Prompt tokens | TTFT s | Client tok/s | N | Method |
|---|---:|---:|---:|---:|---|
| 32k | 32,743 | 2.27 | 14,459 | 8 | client |
| 128k | 130,965 | 8.38 | 15,632 | 3 | client |

### Sustained decode

| Context | C | Aggregate tok/s (tool) | C x e2e per-user tok/s | Per-user tok/s p50 | TTFT p50 s | TTST p50 ms | ITL p50 ms | Output tokens avg | Requests done | Source | Server gen tok/s | Reasoning share | Learned acc / prop per round | Lookup acc / prop (rounds) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 0 | 1 | 187.3 | 149.6 | 150.4 | 0.041 | 16.5 | 6.65 | 2048 | 2 | openai_continuous_usage | 150.0 | 100 % | 1.18 / 1.95 | 0 / 0 (0) |
| 0 | 2 | 205.8 | 228.1 | 115.8 | 0.075 | 20.0 | 8.63 | 2048 | 3 | openai_continuous_usage | 225.9 | 100 % | 0.97 / 1.38 | 0 / 0 (0) |
| 0 | 4 | 414.1 | 331.7 | 83.2 | 0.091 | 25.7 | 12.01 | 2048 | 4 | openai_continuous_usage | 327.9 | 100 % | 0.97 / 1.44 | 7 / 32 (2) |
| 0 | 6 | 446.6 | 392.0 | 67.2 | 0.205 | 30.2 | 14.88 | 2048 | 6 | openai_continuous_usage | 385.7 | 92 % | 0.95 / 1.41 | 3 / 40 (2) |
| 64k | 1 | 160.7 | 141.4 | 140.6 | 0.042 | 11.1 | 7.11 | 2048 | 2 | openai_continuous_usage | 142.2 | 100 % | 1.09 / 1.74 | 29 / 72 (4) |
| 64k | 2 | 266.8 | 224.8 | 110.7 | 0.079 | 15.9 | 9.04 | 2048 | 2 | openai_continuous_usage | 220.9 | 100 % | 0.98 / 1.42 | 11 / 64 (4) |
| 64k | 4 | 375.1 | 327.7 | 78.9 | 0.133 | 16.2 | 12.68 | 2048 | 4 | openai_continuous_usage | 324.7 | 100 % | 1.01 / 1.49 | 86 / 229 (14) |
| 64k | 6 | 413.0 | 397.9 | 58.4 | 0.184 | 20.4 | 17.14 | 2048 | 6 | openai_continuous_usage | 385.5 | 100 % | 0.96 / 1.40 | 41 / 152 (9) |
| 128k | 1 | 160.9 | 141.4 | 143.6 | 0.060 | 10.9 | 6.97 | 2048 | 2 | openai_continuous_usage | 142.5 | 100 % | 1.13 / 1.87 | 29 / 112 (6) |
| 128k | 2 | 285.6 | 218.6 | 112.7 | 0.100 | 12.6 | 8.88 | 2048 | 2 | openai_continuous_usage | 223.7 | 100 % | 1.01 / 1.49 | 17 / 98 (6) |
| 128k | 4 | 350.2 | 321.8 | 80.5 | 0.110 | 19.5 | 12.42 | 2048 | 4 | openai_continuous_usage | 319.8 | 99 % | 0.97 / 1.47 | 33 / 160 (9) |
| 128k | 6 | 370.1 | 400.1 | 64.3 | 0.357 | 22.8 | 15.54 | 2048 | 5 | openai_continuous_usage | 388.3 | 100 % | 1.00 / 1.45 | 57 / 212 (13) |

### White Whale /metrics, decode run (after - before)

- generated_tokens: 113,648
- reasoning_tokens: 112,556
- draft_proposed: 83,535
- draft_accepted: 54,833
- requests_completed: 67
- prefix_reused_tokens: 5,894,208
- spec.learned: {'proposed': 81483, 'accepted': 54184, 'rounds': 53415}, accepted per round 1.01, acceptance 66.5%
- spec.lookup: {'proposed': 2052, 'accepted': 649, 'rounds': 123}, accepted per round 5.28, acceptance 31.6%
- share of generated tokens that were accepted drafts: 48.2%

### GSM8K

- .metadata.max_tokens: 131072
- .metadata.max_tokens_omitted: False
- .metadata.correct_regex: 
- .metadata.dataset_items_total: 1319
- .metadata.temperature: 0.0

