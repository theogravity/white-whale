| Fixture | Hyperflare (2.65 bpw) H1 / H2 | Hyperflare mean | White Whale (3 bpw) mean | vLLM (3 bpw) | Δ HF vs WW | Δ HF vs vLLM |
|---|---:|---:|---:|---:|---:|---:|
| Cold prefill rate 60k (tok/s, mean of seed sets a and b) | 20,776 / 20,727 | **20,752** | 15,938 | 15,446 (V1) | +30.2 % | +34.3 % |
| Cold prefill rate 196k (tok/s) | 22,031 / 22,198 | **22,114** | 16,131 | 15,202 (V1) | +37.1 % | +45.5 % |
| Cold prefill rate 505k (tok/s) | 22,069 / 21,908 | **21,989** | 15,454 | 14,130 (V1) | +42.3 % | +55.6 % |
| Cold TTFT 60k (s) | 2.89 / 2.90 | **2.90** | 3.77 | 3.89 (V1) | -23.2 % | -25.6 % |
| Cold TTFT 196k (s) | 8.88 / 8.82 | **8.85** | 12.13 | 12.87 (V1) | -27.1 % | -31.3 % |
| Cold TTFT 505k (s) | 22.89 / 23.06 | **22.97** | 32.69 | 35.75 (V1) | -29.7 % | -35.7 % |
| Warm exact-repeat TTFT 60k (s) | 0.048 / 0.052 | **0.050** | 0.058 | 0.172 | -13.9 % | -70.9 % |
| Warm exact-repeat TTFT 196k (s) | 0.061 / 0.070 | **0.065** | 0.083 | 0.257 | -21.3 % | -74.6 % |
| Warm exact-repeat TTFT 505k (s) | 0.080 / 0.107 | **0.093** | 0.123 | 0.399 | -24.4 % | -76.6 % |
| Six-client 404k cold prime: last first token (s) | 116.1 / 115.7 | **115.9** | 155.7 | 195.1 (V1) | -25.6 % | -40.6 % |
| Six-client 404k cold prime: mean TTFT (s) | 114.9 / 115.0 | **114.9** | 155.6 | 122.0 (V1) | -26.1 % | -5.8 % |
| Six-client 404k cold prime: first client's TTFT (s) | 112.5 / 113.3 | 112.9 | 155.6 | **45.4** (V1) | -27.5 % | +148.9 % |
| Prime aggregate prefill rate (tok/s) | 20,873 / 20,953 | **20,913** | 15,564 | 12,421 (V1) | +34.4 % | +68.4 % |
| Second cold 6 x 404k prefill (C6 wave 0, last first token, s) | 110.9 / 116.1 | **113.5** | 156.3 | 182.6 (V1) | -27.4 % | -37.8 % |
| C1 404k coding decode, mean of waves 1-2 (tok/s) | 435.3 / 453.5 | **444.4** | 317.5 | 287.7 | +40.0 % | +54.5 % |
| C6 404k coding decode, mean of waves 1-2 (tok/s) | 711.3 / 738.8 | **725.0** | 589.3 | 429.7 | +23.0 % | +68.7 % |
| C6 404k first token after the prime, slowest client (s) | 0.53 / 0.54 | **0.54** | 0.71 | 1.83 | -24.7 % | -70.7 % |
| C1 404k first token (s) | 0.04 / 0.05 | **0.04** | 0.13 | 0.38 | -66.4 % | -88.4 % |
| 25.6k edits C1, measured wave (tok/s) | 393.4 / 456.6 | 425.0 | **454.7** | 290.6 | -6.5 % | +46.3 % |
| 25.6k edits C6, measured wave (tok/s) | 849.4 / 817.4 | 833.4 | **877.9** | 578.0 | -5.1 % | +44.2 % |
| Six concurrent cold 25.6k edits sharing a prefix, slowest first token (s) | 8.13 / 7.67 | 7.90 | 2.45 | 2.42 | +222.8 % | +225.9 % |
| 25.6k edits C6, measured wave, median first token (s) | 7.02 / 7.24 | 7.13 | **0.26** | 0.59 | +2606.7 % | +1107.2 % |
| Short coding decode C1, median of 6 waves (tok/s) | 446.2 / 447.6 | 446.9 | **462.7** | 277.8 | -3.4 % | +60.9 % |
| Short coding decode C4 (tok/s) | 614.9 / 554.6 | 584.8 | **830.8** | 576.4 | -29.6 % | +1.5 % |
| Short coding decode C6 (tok/s) | 757.6 / 662.8 | 710.2 | **878.0** | 658.1 | -19.1 % | +7.9 % |
| 400k essays pass 1: cold prime of six ~401k (s) | 113.7 / 110.0 | **111.9** | 156.1 | 170.1 (V1) | -28.3 % | -34.2 % |
| 400k essays pass 1: decode, mean of 2 waves (tok/s) | 497.3 / 545.2 | **521.3** | 318.6 | 147.9 | +63.6 % | +252.4 % |
| 400k essays pass 2: restore six cached ~401k (s) | 0.71 / 0.70 | **0.70** | 0.84 | 1.38 | -16.1 % | -49.1 % |
| 400k essays pass 2: decode, mean of 2 waves (tok/s) | 537.5 / 511.5 | **524.5** | 338.5 | 221.2 | +55.0 % | +137.1 % |
| 400k needles: hits of 5 | 5 / 5 | 5 | 5 | 5 | +0.0 % | +0.0 % |
| 400k needles: mean s per request | 18.9 / 18.5 | **18.7** | 26.1 | 29.8 (V1) | -28.5 % | -37.4 % |
| Planning C1, T = 0 (tok/s; Hyperflare samples at T = 1) | 284.2 / 309.8 | **297.0** | 196.7 | 198.9 | +51.0 % | +49.3 % |
| Planning C1, T = 1, seed base 1000 (tok/s) | 280.7 / 274.4 | **277.6** | 187.0 | 186.8 | +48.5 % | +48.6 % |
| Planning C1, T = 1, seed base 20261210 (tok/s) | 275.0 / - | **275.0** | 178.2 | 192.4 | +54.3 % | +43.0 % |
| Planning C3, T = 1, aggregate (tok/s) | 396.5 / 347.9 | **372.2** | 292.5 | 302.4 | +27.3 % | +23.1 % |
| Default (code) set C1, T = 0 (tok/s; Hyperflare samples at T = 1) | 356.1 / 334.2 | 345.2 | **515.1** | 315.7 | -33.0 % | +9.3 % |
| Default set C1, T = 1, seed base 20261210 (tok/s) | 348.0 / 340.6 | **344.3** | 227.3 | 244.7 | +51.5 % | +40.7 % |
| Agent turns: tool turns, median TTFT (s) | 0.084 / 0.080 | **0.082** | 0.144 | 0.178 | -43.3 % | -54.0 % |
| Agent turns: user turns, median TTFT (s) | 0.113 / 0.107 | **0.110** | 0.193 | 0.249 | -42.9 % | -55.7 % |
| Agent turns: all requests, median TTFT (s) | 0.086 / 0.083 | **0.084** | 0.111 | 0.192 | -23.8 % | -56.0 % |
| Boot to serving (s) | 35 / 35 | **35** | 79 | 324 | -55.7 % | -89.2 % |
