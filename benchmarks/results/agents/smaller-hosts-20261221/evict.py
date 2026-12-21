#!/usr/bin/env python3
"""Session smaller-hosts-20261221: drop the page cache of every file under the given directories
(posix_fadvise DONTNEED; clean, unmapped pages only), so the next reader (the capped engine container) is charged
for them. The caller checks residency with fincore."""
import os, sys
for d in sys.argv[1:]:
    n = tot = 0
    for root, _, files in os.walk(d):
        for f in files:
            p = os.path.join(root, f)
            try:
                fd = os.open(p, os.O_RDONLY)
            except OSError:
                continue
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                n += 1; tot += os.fstat(fd).st_size
            finally:
                os.close(fd)
    print(f"{d}: fadvise DONTNEED on {n} files, {tot/2**30:.1f} GiB")
