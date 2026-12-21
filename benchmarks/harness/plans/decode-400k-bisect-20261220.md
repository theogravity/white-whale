# Plan: decode-400k-bisect (2026-12-20)

Question: where did ~400k decode lose ~3 % between the 2026-12-16 decode matrix (`white-whale:413f851`, C1 423.7 tok/s)
and the 2026-12-20 decode check (`white-whale:522d84e`, C1 411.0 tok/s, flags on and off)?
Report: [decode-400k-bisect-20261220](../../reports/decode-400k-bisect-20261220.md).

## Arms (one fresh boot each, the check's fixture and measurement)

- Driver: the check's `session.sh` / `matrix.sh` (copied to `results/agents/decode-400k-bisect-20261220/`), plus
  `IMAGE_<run>` per run, a 15 s host sampler (IO / memory pressure, Engram page-cache residency, Dirty, major faults) and
  host facts (kernel, driver, governor, THP, memory, block writers) at start and end.
- Settings: harness `production.env` + the matrix pins + the seven prompt-path flags = 0 (the check's O1 arm) on every
  image; older images ignore the unknown names (one warning line).
- Fixture: `decode.sh` C1–C6, WAVES=3, VARY=7, 1,500 tokens, DISTINCT=1, PRIME=1 at ~25k (700) then ~400k (10,080).
- Order: A = `413f851` (does it reproduce 423.7 today?), P = `522d84e` (control).
  - A ≈ P ≈ 411: host or environment (compare host facts with 12-16) or the context order (12-16 ran 4k → 400k);
    a third boot with the 12-16 order separates the two if time allows.
  - A ≈ 424: B = `cca4636` (v1.2.0), C = `c39f589` (v1.3.0), then images in between.
- Gates: hashes equal to the check's rows; Xid unchanged per boot; host settings (225 W, LACT, GPU caps) unchanged.

## Budget

~10 min per boot, at most ~1.5 h of GPU time including waits. GPU job lock (exit 75 → retry every 5 min), STOP_PRODUCTION=1,
restore trap; scratch tiers deleted per boot.
