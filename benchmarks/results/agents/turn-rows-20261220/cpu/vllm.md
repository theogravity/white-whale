# vLLM computed prompt rows, planning C3 T = 1, cmp-20261220 (prom deltas before/after the run)

| Run | Requests (`request_prefill_kv_computed_tokens_count`) | Computed tokens (`_sum`) | Per request | Prompt tokens | Prefix-cache hits |
|---|---:|---:|---:|---:|---:|
| V1 | 105 | 101,421 | 966 | 4,823,085 | 4,721,664 |
| V2 | 107 | 97,924 | 915 | 5,043,972 | 4,946,048 |

Source: ../../session-cmp-20261220/cmp/V{1,2}.prom-app-plan-c3-t1-s1000-{before,after}.txt
