| Arm | C6 agg tok/s | C6 per client | C6 step / fwd ms | C1 tok/s | C1 ms/step | plan1 tok/s | VRAM floor c6 / c1 / plan1 (MiB, GPU 1, 2) | 505k TTFT s |
|---|---:|---:|---|---:|---:|---:|---|---:|
| C1 | 575.5 | 95.9 | 39.2 / 36.23 | 305.5 | 17.93 | 187.07 | 1560, 2636 / 3630, 4024 / 3904, 4080 | 48.01 |
| S50 | 567.5 | 94.6 | 39.56 / 35.553 | 295.7 | 18.27 | 267.86 | 1660, 1776 / 4160, 3170 / 4104, 3102 | - |
| S53 | 559.0 | 93.2 | 42.2 / 36.048 | 303.0 | 18.21 | 183.3 | 1550, 1550 / 3520, 2850 / 3516, 2790 | 47.01 |
| C2 | 577.5 | 96.2 | 39.06 / 36.491 | 307.7 | 17.8 | 187.45 | 1562, 2638 / 3636, 4022 / 3922, 4084 | - |

Per-phase /metrics deltas:

c6: | Arm | misses | hits | decode_expert_fills | upload_stream_uploads | expert_jobs_dev0 | expert_jobs_dev1 | expert_ms_dev0 | expert_ms_dev1 | hop_wait_ms | scratch_recoveries | oom_retries |
  | C1 | 11817 | 1759941 | 10499 | 73080 | 847128 | 830904 | 8680.6 | 8612.4 | 1872.9 | 0 | 0 |
  | S50 | 19144 | 1760165 | 16717 | 73440 | 850413 | 833727 | 8695.4 | 8611.5 | 2051.9 | 0 | 0 |
  | S53 | 18781 | 1728141 | 16603 | 69960 | 834892 | 819121 | 8545.8 | 8466.1 | 2056.9 | 0 | 0 |
  | C2 | 11882 | 1759876 | 10537 | 73080 | 847128 | 830904 | 8681.4 | 8614.6 | 1836.7 | 0 | 0 |

c1: | Arm | misses | hits | decode_expert_fills | upload_stream_uploads | expert_jobs_dev0 | expert_jobs_dev1 | expert_ms_dev0 | expert_ms_dev1 | hop_wait_ms | scratch_recoveries | oom_retries |
  | C1 | 1701 | 394989 | 1365 | 50040 | 187599 | 187254 | 2079.6 | 2102.1 | 585.8 | 0 | 0 |
  | S50 | 2897 | 399175 | 2339 | 50760 | 189825 | 190206 | 2107.0 | 2133.4 | 692.8 | 0 | 0 |
  | S53 | 2651 | 390988 | 2156 | 49680 | 185355 | 186480 | 2058.5 | 2093.1 | 663.8 | 0 | 0 |
  | C2 | 1702 | 394988 | 1366 | 50040 | 187599 | 187254 | 2075.6 | 2097.9 | 558.8 | 0 | 0 |

plan1: | Arm | misses | hits | decode_expert_fills | upload_stream_uploads | expert_jobs_dev0 | expert_jobs_dev1 | expert_ms_dev0 | expert_ms_dev1 | hop_wait_ms | scratch_recoveries | oom_retries |
  | C1 | 17825 | 2655266 | 17294 | 454080 | 1288539 | 1264409 | 14905.1 | 14896.7 | 5482.1 | 0 | 0 |
  | S50 | 49092 | 6536053 | 48766 | 941680 | 3215985 | 3165848 | 36090.4 | 36078.3 | 12470.9 | 0 | 0 |
  | S53 | 32629 | 4736795 | 31790 | 812240 | 2305302 | 2266022 | 26679.8 | 26702.8 | 9639.1 | 0 | 0 |
  | C2 | 17828 | 2655263 | 17297 | 454080 | 1288539 | 1264409 | 14905.8 | 14884.9 | 5401.4 | 0 | 0 |

Hashes against C1 (c6 rows, c1 rows, plan1 task) and against the frozen / prime references:
  C1: equal to C1 {'c6': True, 'c1': True, 'plan1': True}; vs reference {'c6': '18/18', 'c1': '3/3', 'plan1': '1/1'}; xid 0 -> 0
  S50: equal to C1 {'c6': False, 'c1': True, 'plan1': False}; vs reference {'c6': '18/18', 'c1': '3/3', 'plan1': '1/1'}; xid 0 -> 0
  S53: equal to C1 {'c6': False, 'c1': False, 'plan1': False}; vs reference {'c6': '18/18', 'c1': '3/3', 'plan1': '1/1'}; xid 0 -> 0
  C2: equal to C1 {'c6': True, 'c1': True, 'plan1': True}; vs reference {'c6': '18/18', 'c1': '3/3', 'plan1': '1/1'}; xid 0 -> 0
