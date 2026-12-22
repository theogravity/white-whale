| Fixture | Hyperflare (2.65 bpw) H1 / H2 | Hyperflare mean | White Whale (3 bpw) mean | vLLM (3 bpw) | Δ HF vs WW | Δ HF vs vLLM |
|---|---:|---:|---:|---:|---:|---:|
| Cold prefill rate 60k (tok/s, mean of seed sets a and b) | 20,450 / 20,027 | **20,238** | 15,938 | 15,446 (V1) | +27.0 % | +31.0 % |
| Cold prefill rate 196k (tok/s) | 21,517 / 22,333 | **21,925** | 16,131 | 15,202 (V1) | +35.9 % | +44.2 % |
| Cold prefill rate 505k (tok/s) | 21,164 / 21,979 | **21,572** | 15,454 | 14,130 (V1) | +39.6 % | +52.7 % |
| Cold TTFT 60k (s) | 2.94 / 3.00 | **2.97** | 3.77 | 3.89 (V1) | -21.2 % | -23.7 % |
| Cold TTFT 196k (s) | 9.10 / 8.76 | **8.93** | 12.13 | 12.87 (V1) | -26.4 % | -30.6 % |
| Cold TTFT 505k (s) | 23.87 / 22.98 | **23.43** | 32.69 | 35.75 (V1) | -28.3 % | -34.5 % |
| Warm exact-repeat TTFT 60k (s) | 0.055 / 0.050 | **0.052** | 0.058 | 0.172 | -10.5 % | -69.7 % |
| Warm exact-repeat TTFT 196k (s) | 0.069 / 0.070 | **0.069** | 0.083 | 0.257 | -16.4 % | -73.0 % |
| Warm exact-repeat TTFT 505k (s) | 0.114 / 0.109 | **0.112** | 0.123 | 0.399 | -9.4 % | -72.0 % |
| Six-client 404k cold prime: last first token (s) | 119.5 / 116.1 | **117.8** | 155.7 | 195.1 (V1) | -24.4 % | -39.6 % |
| Six-client 404k cold prime: mean TTFT (s) | 118.4 / 114.9 | **116.6** | 155.6 | 122.0 (V1) | -25.1 % | -4.4 % |
| Six-client 404k cold prime: first client's TTFT (s) | 117.5 / 113.4 | 115.4 | 155.6 | **45.4** (V1) | -25.8 % | +154.6 % |
| Prime aggregate prefill rate (tok/s) | 20,286 / 20,873 | **20,579** | 15,564 | 12,421 (V1) | +32.2 % | +65.7 % |
| Second cold 6 x 404k prefill (C6 wave 0, last first token, s) | 114.0 / 114.8 | **114.4** | 156.3 | 182.6 (V1) | -26.8 % | -37.3 % |
| C1 404k coding decode, mean of waves 1-2 (tok/s) | 461.3 / 476.9 | **469.1** | 317.5 | 287.7 | +47.7 % | +63.1 % |
| C6 404k coding decode, mean of waves 1-2 (tok/s) | 699.2 / 750.3 | **724.7** | 589.3 | 429.7 | +23.0 % | +68.7 % |
| C6 404k first token after the prime, slowest client (s) | 0.61 / 0.54 | **0.58** | 0.71 | 1.83 | -18.7 % | -68.3 % |
| C1 404k first token (s) | 0.04 / 0.05 | **0.05** | 0.13 | 0.38 | -65.2 % | -88.0 % |
| 25.6k edits C1, measured wave (tok/s) | 452.5 / 482.0 | **467.3** | 454.7 | 290.6 | +2.8 % | +60.8 % |
| 25.6k edits C6, measured wave (tok/s) | 859.9 / 828.2 | 844.1 | **877.9** | 578.0 | -3.9 % | +46.0 % |
| Six concurrent cold 25.6k edits sharing a prefix, slowest first token (s) | 8.03 / 8.18 | 8.10 | 2.45 | 2.42 | +231.0 % | +234.2 % |
| 25.6k edits C6, measured wave, median first token (s) | 7.48 / 7.17 | 7.32 | **0.26** | 0.59 | +2678.8 % | +1139.4 % |
| Short coding decode C1, median of 6 waves (tok/s) | 455.7 / 434.2 | 445.0 | **462.7** | 277.8 | -3.8 % | +60.2 % |
| Short coding decode C4 (tok/s) | 499.5 / 528.7 | 514.1 | **830.8** | 576.4 | -38.1 % | -10.8 % |
| Short coding decode C6 (tok/s) | 662.9 / 647.6 | 655.3 | **878.0** | 658.1 | -25.4 % | -0.4 % |
| 400k essays pass 1: cold prime of six ~401k (s) | 109.7 / 114.9 | **112.3** | 156.1 | 170.1 (V1) | -28.1 % | -34.0 % |
| 400k essays pass 1: decode, mean of 2 waves (tok/s) | 527.5 / 525.1 | **526.3** | 318.6 | 147.9 | +65.2 % | +255.8 % |
| 400k essays pass 2: restore six cached ~401k (s) | 91.06 / 90.86 | 90.96 | **0.84** | 1.38 | +10739.5 % | +6470.6 % |
| 400k essays pass 2: decode, mean of 2 waves (tok/s) | 332.1 / 311.0 | 321.6 | **338.5** | 221.2 | -5.0 % | +45.4 % |
| 400k needles: hits of 5 | 5 / 5 | 5 | 5 | 5 | +0.0 % | +0.0 % |
| 400k needles: mean s per request | 18.4 / 18.5 | **18.5** | 26.1 | 29.8 (V1) | -29.4 % | -38.1 % |
| Planning C1, T = 0 (tok/s; Hyperflare samples at T = 1) | 284.8 / 273.5 | **279.2** | 196.7 | 198.9 | +41.9 % | +40.3 % |
| Planning C1, T = 1, seed base 1000 (tok/s) | 291.4 / 283.4 | **287.4** | 187.0 | 186.8 | +53.7 % | +53.8 % |
| Planning C1, T = 1, seed base 20261210 (tok/s) | - / 276.4 | **276.4** | 178.2 | 192.4 | +55.1 % | +43.7 % |
| Planning C3, T = 1, aggregate (tok/s) | 425.9 / 297.7 | **361.8** | 292.5 | 302.4 | +23.7 % | +19.6 % |
| Default (code) set C1, T = 0 (tok/s; Hyperflare samples at T = 1) | 337.7 / 326.9 | 332.3 | **515.1** | 315.7 | -35.5 % | +5.3 % |
| Default set C1, T = 1, seed base 20261210 (tok/s) | 348.7 / 339.3 | **344.0** | 227.3 | 244.7 | +51.4 % | +40.6 % |
| Agent turns: tool turns, median TTFT (s) | 0.095 / 0.086 | **0.090** | 0.144 | 0.178 | -37.4 % | -49.2 % |
| Agent turns: user turns, median TTFT (s) | 0.114 / 0.112 | **0.113** | 0.193 | 0.249 | -41.6 % | -54.6 % |
| Agent turns: all requests, median TTFT (s) | 0.088 / 0.088 | **0.088** | 0.111 | 0.192 | -20.6 % | -54.1 % |
| Boot to serving (s) | 30 / 31 | **30** | 79 | 324 | -61.4 % | -90.6 % |
