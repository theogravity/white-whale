| Run | image | ~25k C1 | ~400k C1 | C2 | C3 | C4 | C5 | C6 | hashes vs check N1 | 400k misses | capacity | floor GPU1/2 MiB (cell) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| A | white-whale:413f851 | 444.8 | **411.5** | 481.7 | 580.1 | 648.8 | 666.9 | 672.5 | identical | 22,426 | 12902 | 980 (C6) / 884 (C6) |
| P | white-whale:522d84e | 444.8 | **384.0** | 448.6 | 563.0 | 630.5 | 584.1 | 607.5 | identical | 22,190 | 12902 | 1,208 (C6) / 986 (C5) |
| Q | white-whale:413f851 | 438.3 | **410.5** | 478.8 | 575.9 | 649.7 | 669.0 | 671.8 | identical | 57,818 | 12902 | 1,050 (C6) / 1,246 (C6) |
| R | white-whale:413f851 | 434.7 | **407.1** | 476.6 | 572.7 | 644.1 | 662.5 | 646.4 | identical | 22,210 | 12902 | 1,244 (C5) / 1,036 (C5) |
| O1 | white-whale:522d84e | 444.9 | **410.9** | 483.3 | 579.3 | 649.0 | 672.0 | 669.2 | identical | 22,241 | 12902 | 1,280 (C6) / 1,430 (C6) |
| N1 | white-whale:522d84e | 441.0 | **410.6** | 481.4 | 580.7 | 650.5 | 665.7 | 669.7 | identical | 26,888 | 12902 | 1,212 (C6) / 1,212 (C5) |
| N2 | white-whale:522d84e | 444.7 | **411.3** | 479.0 | 564.9 | 619.1 | 632.4 | 615.8 | identical | 26,918 | 12902 | 1,158 (C3) / 988 (C6) |

Host sampler during the ~400k measured windows (C1-C6):

- A: io some avg10 21.4–27.1 %, Dirty 25.9–27.8 GiB, Engram resident 100.7 GiB, major faults +11456
- P: io some avg10 18.4–26.6 %, Dirty 26.0–28.0 GiB, Engram resident 40.0 GiB, major faults +332186
- Q: io some avg10 20.6–29.4 %, Dirty 26.2–28.1 GiB, Engram resident 95.7 GiB, major faults +7874
- R: io some avg10 21.4–28.8 %, Dirty 26.5–28.1 GiB, Engram resident 63.8 GiB, major faults +44445
