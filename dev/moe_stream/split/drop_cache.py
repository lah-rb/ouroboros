#!/usr/bin/env python3
"""Drop clean page-cache pages of big files (no root): posix_fadvise(DONTNEED) on every file of 16 MiB or more under the given
trees. A MiMo window pins 96 GiB at once; if that has to be reclaimed from the page cache while it is pinned, the memory pressure
makes systemd-oomd kill the window's scope (2026-12-23 13:27). Pages mapped by a running process stay."""

import os
import sys


def free_gib():
    for ln in open("/proc/meminfo"):
        if ln.startswith("MemFree:"):
            return int(ln.split()[1]) / 1048576


os.sync()
before, n = free_gib(), 0
for root in sys.argv[1:]:
    for d, _dirs, files in os.walk(os.path.realpath(root), followlinks=False):
        for f in files:
            p = os.path.join(d, f)
            try:
                if os.path.islink(p) or os.path.getsize(p) < 16 << 20:
                    continue
                fd = os.open(p, os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    n += 1
                finally:
                    os.close(fd)
            except OSError:
                pass
print(f"evicted the cache of {n} files: MemFree {before:.1f} -> {free_gib():.1f} GiB")
