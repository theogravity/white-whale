# Plan: decode-clean (2026-12-20)

Re-run of [decode-400k-bisect](../../reports/decode-400k-bisect-20261220.md) and the [decode check](../../reports/decode-check-20261220.md)
after the USB disk write finished (22:30 PST: nr_dirty 1,538 pages, IO pressure 0.00). Results go to an addendum of the
bisect report.

- Driver: the bisect's `session.sh` / `matrix.sh`, copied to `results/agents/decode-clean-20261220/`; host facts
  (nr_dirty, writeback, IO pressure, Engram page-cache bytes, major faults) before every boot; the 15 s sampler adds
  nr_dirty, `/mnt/models` reads and `/home` writes.
- Runs, one fresh boot each, the check's fixture (C1–C6, ~25k then ~400k):
  - B1 = `white-whale:413f851`, the seven prompt-path flags = 0 (bisect run A's settings): does it give 423.7 again?
  - N1, N2 = `white-whale:522d84e` with production's settings (the check's N1 / N2), against the 12-16 matrix means.
- Gates: hashes equal to the check's N1; Xid unchanged; host settings unchanged; stop if Dirty or IO pressure is high
  before a boot (recorded, judged after).
- Budget ~35 min of GPU time; GPU job lock (exit 75 → retry every 5 min); no reboot (needs the user).
