| Fixture | White Whale N1 / N2 | WW mean | vLLM V1 / V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|
| Cold TTFT 60k (s, mean of seed sets a and b) | 4.12 / 4.11 | **4.12** | 3.89 / 5.23 | **4.56** | -9.8 % |
| Cold TTFT 196k (s) | 12.86 / 12.84 | **12.85** | 12.87 / 17.31 | **15.09** | -14.8 % |
| Cold TTFT 505k (s) | 33.80 / 33.83 | **33.82** | 35.75 / 47.21 | **41.48** | -18.5 % |
| Warm exact-repeat TTFT 60k (s) | 0.100 / 0.082 | **0.091** | 0.169 / 0.176 | **0.172** | -47.2 % |
| Warm exact-repeat TTFT 196k (s) | 0.077 / 0.079 | **0.078** | 0.258 / 0.256 | **0.257** | -69.7 % |
| Warm exact-repeat TTFT 505k (s) | 0.108 / 0.109 | **0.108** | 0.417 / 0.381 | **0.399** | -72.9 % |
| Six-client 404k cold prime: last first token (s) | 226.0 / 225.6 | **225.8** | 195.1 / 235.0 | **215.1** | +5.0 % |
| Six-client 404k cold prime: mean TTFT (s) | 225.9 / 225.5 | **225.7** | 122.0 / 140.2 | **131.1** | +72.1 % |
| Six-client 404k cold prime: first client's TTFT (s) | 225.8 / 225.5 | **225.7** | 45.4 / 45.2 | **45.3** | +398.3 % |
| Prime aggregate prefill rate (tok/s) | 10,724 / 10,743 | **10,734** | 12,421 / 10,315 | **11,368** | -5.6 % |
| Second cold 6 x 404k prefill (C6 wave 0, last first token, s) | 160.8 / 159.8 | **160.3** | 182.6 / 233.3 | **208.0** | -22.9 % |
| C1 404k coding decode, mean of waves 1-2 (tok/s) | 317.7 / 316.8 | **317.2** | 291.5 / 283.9 | **287.7** | +10.3 % |
| C1 404k step (ms) | 17.25 / 17.29 | **17.27** | 17.76 / 17.90 | **17.83** | -3.1 % |
| C1 404k tokens per step | 5.49 / 5.49 | **5.49** | 5.19 / 5.09 | **5.14** | +6.9 % |
| C6 404k coding decode, mean of waves 1-2 (tok/s) | 592.6 / 591.7 | **592.1** | 428.6 / 430.8 | **429.7** | +37.8 % |
| C6 404k step from client spans (ms) | 43.4 / 43.5 | **43.4** | 67.8 / 68.2 | **68.0** | -36.2 % |
| C6 404k tokens per step per sequence | 4.29 / 4.29 | **4.29** | 4.85 / 4.90 | **4.87** | -12.0 % |
| C6 404k first token after the prime, slowest client (s) | 0.69 / 0.69 | **0.69** | 1.62 / 2.03 | **1.83** | -62.2 % |
| C1 404k first token (s) | 0.13 / 0.13 | **0.13** | 0.40 / 0.36 | **0.38** | -65.3 % |
| 25.6k edits C1, measured wave (tok/s) | 453.2 / 452.8 | **453.0** | 299.6 / 281.5 | **290.6** | +55.9 % |
| 25.6k edits C6, measured wave (tok/s) | 882.0 / 887.4 | **884.7** | 581.5 / 574.6 | **578.0** | +53.0 % |
| Six concurrent cold 25.6k edits sharing a prefix (C6 wave 0), slowest first token (s) | 2.92 / 2.96 | **2.94** | 2.37 / 2.48 | **2.42** | +21.3 % |
| 25.6k edits C6, measured wave, median first token (s) | 0.23 / 0.28 | **0.25** | 0.60 / 0.58 | **0.59** | -57.2 % |
| Short coding decode C1, median of 6 waves (tok/s) | 461.6 / 459.7 | **460.7** | 285.0 / 270.6 | **277.8** | +65.8 % |
| Short coding decode C4 (tok/s) | 827.3 / 827.8 | **827.6** | 575.2 / 577.6 | **576.4** | +43.6 % |
| Short coding decode C6 (tok/s) | 875.7 / 873.3 | **874.5** | 662.6 / 653.6 | **658.1** | +32.9 % |
| 400k essays pass 1: cold prime of six ~401k (s) | 227.6 / 226.7 | **227.1** | 170.1 / 222.6 | **196.4** | +15.7 % |
| 400k essays pass 1: decode, mean of 2 waves (tok/s) | 315.4 / 315.1 | **315.3** | 149.7 / 146.2 | **147.9** | +113.1 % |
| 400k essays pass 2: restore six cached ~401k (s) | 0.86 / 0.81 | **0.84** | 1.36 / 1.41 | **1.38** | -39.6 % |
| 400k essays pass 2: decode, mean of 2 waves (tok/s) | 337.9 / 338.2 | **338.1** | 226.9 / 215.6 | **221.2** | +52.8 % |
| 400k needles: hits of 5 | 5 / 5 | **5** | 5 / 5 | **5** | +0.0 % |
| 400k needles: mean s per request | 29.1 / 29.2 | **29.2** | 29.8 / 38.0 | **33.9** | -14.0 % |
| Planning C1, T = 0 (tok/s) | 197.4 / 197.1 | **197.3** | 197.2 / 200.6 | **198.9** | -0.8 % |
| Planning C1, T = 1, seed base 1000 (tok/s) | 184.6 / 186.9 | **185.7** | 186.7 / 187.0 | **186.8** | -0.6 % |
| Planning C1, T = 1, seed base 20261210 (tok/s) | 179.2 / 182.2 | **180.7** | 194.4 / 190.4 | **192.4** | -6.0 % |
| Planning C3, T = 1, aggregate (tok/s) | 241.8 / 247.5 | **244.7** | 309.7 / 295.1 | **302.4** | -19.1 % |
| Default (code) set C1, T = 0 (tok/s) | 652.8 / 655.6 | **654.2** | 324.2 / 307.2 | **315.7** | +107.2 % |
| Default set C1, T = 1, seed base 20261210 (tok/s) | 233.4 / 237.3 | **235.3** | 252.7 / 236.7 | **244.7** | -3.8 % |
| Agent turns: tool turns, median TTFT (s) | 0.175 / 0.175 | **0.175** | 0.175 / 0.180 | **0.178** | -1.6 % |
| Agent turns: user turns, median TTFT (s) | 0.199 / 0.198 | **0.199** | 0.248 / 0.249 | **0.249** | -20.2 % |
| Agent turns: all requests, median TTFT (s) | 0.162 / 0.157 | **0.160** | 0.187 / 0.197 | **0.192** | -16.7 % |
| Boot to serving (s) | 79 / 95 | **87** | 329 / 318 | **324** | -73.1 % |
