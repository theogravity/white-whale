| Fixture | White Whale N1 / N2 | WW mean | vLLM V1 / V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|
| Cold TTFT 60k (s, mean of seed sets a and b) | 3.78 / 3.77 | **3.77** | 3.89 / 5.23 | **4.56** | -17.3 % |
| Cold TTFT 196k (s) | 12.13 / 12.14 | **12.13** | 12.87 / 17.31 | **15.09** | -19.6 % |
| Cold TTFT 505k (s) | 32.76 / 32.61 | **32.69** | 35.75 / 47.21 | **41.48** | -21.2 % |
| Warm exact-repeat TTFT 60k (s) | 0.061 / 0.055 | **0.058** | 0.169 / 0.176 | **0.172** | -66.2 % |
| Warm exact-repeat TTFT 196k (s) | 0.077 / 0.089 | **0.083** | 0.258 / 0.256 | **0.257** | -67.7 % |
| Warm exact-repeat TTFT 505k (s) | 0.115 / 0.131 | **0.123** | 0.417 / 0.381 | **0.399** | -69.1 % |
| Six-client 404k cold prime: last first token (s) | 155.6 / 155.9 | **155.7** | 195.1 / 235.0 | **215.1** | -27.6 % |
| Six-client 404k cold prime: mean TTFT (s) | 155.5 / 155.8 | **155.6** | 122.0 / 140.2 | **131.1** | +18.7 % |
| Six-client 404k cold prime: first client's TTFT (s) | 155.4 / 155.8 | **155.6** | 45.4 / 45.2 | **45.3** | +243.6 % |
| Prime aggregate prefill rate (tok/s) | 15,579 / 15,550 | **15,564** | 12,421 / 10,315 | **11,368** | +36.9 % |
| Second cold 6 x 404k prefill (C6 wave 0, last first token, s) | 156.3 / 156.2 | **156.3** | 182.6 / 233.3 | **208.0** | -24.9 % |
| C1 404k coding decode, mean of waves 1-2 (tok/s) | 317.5 / 317.5 | **317.5** | 291.5 / 283.9 | **287.7** | +10.4 % |
| C1 404k step (ms) | 17.26 / 17.25 | **17.26** | 17.76 / 17.90 | **17.83** | -3.2 % |
| C1 404k tokens per step | 5.49 / 5.49 | **5.49** | 5.19 / 5.09 | **5.14** | +6.9 % |
| C6 404k coding decode, mean of waves 1-2 (tok/s) | 589.2 / 589.5 | **589.3** | 428.6 / 430.8 | **429.7** | +37.1 % |
| C6 404k step from client spans (ms) | 43.6 / 43.6 | **43.6** | 67.8 / 68.2 | **68.0** | -35.9 % |
| C6 404k tokens per step per sequence | 4.29 / 4.29 | **4.29** | 4.85 / 4.90 | **4.87** | -12.0 % |
| C6 404k first token after the prime, slowest client (s) | 0.71 / 0.71 | **0.71** | 1.62 / 2.03 | **1.83** | -61.0 % |
| C1 404k first token (s) | 0.13 / 0.13 | **0.13** | 0.40 / 0.36 | **0.38** | -65.5 % |
| 25.6k edits C1, measured wave (tok/s) | 454.5 / 454.8 | **454.7** | 299.6 / 281.5 | **290.6** | +56.5 % |
| 25.6k edits C6, measured wave (tok/s) | 883.1 / 872.7 | **877.9** | 581.5 / 574.6 | **578.0** | +51.9 % |
| Six concurrent cold 25.6k edits sharing a prefix (C6 wave 0), slowest first token (s) | 2.51 / 2.38 | **2.45** | 2.37 / 2.48 | **2.42** | +1.0 % |
| 25.6k edits C6, measured wave, median first token (s) | 0.23 / 0.30 | **0.26** | 0.60 / 0.58 | **0.59** | -55.4 % |
| Short coding decode C1, median of 6 waves (tok/s) | 461.6 / 463.7 | **462.7** | 285.0 / 270.6 | **277.8** | +66.6 % |
| Short coding decode C4 (tok/s) | 831.1 / 830.4 | **830.8** | 575.2 / 577.6 | **576.4** | +44.1 % |
| Short coding decode C6 (tok/s) | 877.5 / 878.5 | **878.0** | 662.6 / 653.6 | **658.1** | +33.4 % |
| 400k essays pass 1: cold prime of six ~401k (s) | 156.2 / 156.0 | **156.1** | 170.1 / 222.6 | **196.4** | -20.5 % |
| 400k essays pass 1: decode, mean of 2 waves (tok/s) | 322.5 / 314.8 | **318.6** | 149.7 / 146.2 | **147.9** | +115.4 % |
| 400k essays pass 2: restore six cached ~401k (s) | 0.84 / 0.83 | **0.84** | 1.36 / 1.41 | **1.38** | -39.4 % |
| 400k essays pass 2: decode, mean of 2 waves (tok/s) | 338.5 / 338.4 | **338.5** | 226.9 / 215.6 | **221.2** | +53.0 % |
| 400k needles: hits of 5 | 5 / 5 | **5** | 5 / 5 | **5** | +0.0 % |
| 400k needles: mean s per request | 26.1 / 26.1 | **26.1** | 29.8 / 38.0 | **33.9** | -22.9 % |
| Planning C1, T = 0 (tok/s) | 196.6 / 196.7 | **196.7** | 197.2 / 200.6 | **198.9** | -1.1 % |
| Planning C1, T = 1, seed base 1000 (tok/s) | 188.3 / 185.6 | **187.0** | 186.7 / 187.0 | **186.8** | +0.1 % |
| Planning C1, T = 1, seed base 20261210 (tok/s) | 177.9 / 178.6 | **178.2** | 194.4 / 190.4 | **192.4** | -7.3 % |
| Planning C3, T = 1, aggregate (tok/s) | 296.2 / 288.8 | **292.5** | 309.7 / 295.1 | **302.4** | -3.3 % |
| Default (code) set C1, T = 0 (tok/s) | 514.4 / 515.9 | **515.1** | 324.2 / 307.2 | **315.7** | +63.2 % |
| Default set C1, T = 1, seed base 20261210 (tok/s) | 227.3 / 227.3 | **227.3** | 252.7 / 236.7 | **244.7** | -7.1 % |
| Agent turns: tool turns, median TTFT (s) | 0.139 / 0.149 | **0.144** | 0.175 / 0.180 | **0.178** | -18.8 % |
| Agent turns: user turns, median TTFT (s) | 0.194 / 0.193 | **0.193** | 0.248 / 0.249 | **0.249** | -22.3 % |
| Agent turns: all requests, median TTFT (s) | 0.111 / 0.111 | **0.111** | 0.187 / 0.197 | **0.192** | -42.2 % |
| Boot to serving (s) | 79 / 79 | **79** | 329 / 318 | **324** | -75.6 % |
