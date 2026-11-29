#!/usr/bin/env python3
"""The copy-to-card benchmark's matrix (2026-11-29, step 19): builds upload_bench.cpp and runs it. GPUs must be idle.

Every configuration copies 4 GB to each card named, three times; the table shows the median GB/s a card.

    python dev/moe_stream/upload_bench.py [--repeats 3] [--total-gb 4]
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD = Path.home() / "tmp/moe_stripe/upload_bench"
PIECE = 3342336  # half of one expert weight (6,684,672 bytes): what one card gets in one copy
# threads a card, piece, copies between waits (0 = one wait at the end), call
CFGS = [
    (1, PIECE, 1, "2d"), (1, PIECE, 1, "1d"), (1, PIECE, 3, "2d"), (1, PIECE, 3, "1d"), (1, PIECE, 15, "1d"), (1, PIECE, 0, "1d"),
    (2, PIECE, 1, "2d"), (3, PIECE, 1, "2d"), (4, PIECE, 1, "2d"), (8, PIECE, 1, "2d"),
    (2, PIECE, 0, "1d"), (4, PIECE, 0, "1d"), (8, PIECE, 0, "1d"),
    (1, 262144, 1, "1d"), (1, 1048576, 1, "1d"), (1, 3 * PIECE, 1, "1d"), (1, 15 * PIECE, 1, "1d"), (1, 60 * PIECE, 1, "1d"),
]  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--total-gb", type=float, default=4.0)
    ap.add_argument("--mems", default="malloc,huge")
    ap.add_argument("--devs", default="01,0,1")
    a = ap.parse_args()
    BUILD.mkdir(parents=True, exist_ok=True)
    exe = BUILD / "upload_bench"
    subprocess.run(["g++", "-O2", "-std=c++17", "-o", str(exe), str(HERE / "upload_bench.cpp"), "-I/usr/include",
                    "-L/usr/lib/x86_64-linux-gnu", "-lcudart", "-lpthread"], check=True)  # fmt: skip
    rows: dict = {}
    for rep in range(a.repeats):
        for mem in a.mems.split(","):
            for devs in a.devs.split(","):
                cmd = [str(exe), "--mem", mem, "--devs", devs, "--total-gb", str(a.total_gb)]
                for c in CFGS:
                    cmd += ["--cfg", ",".join(str(x) for x in c)]
                out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
                for line in out.splitlines():
                    r = json.loads(line)
                    key = (r["mem"], r["devs"], r["threads"], r["piece"], r["queue"], r["call"])
                    rows.setdefault(key, {"huge_kb": r["huge_kb"], "runs": []})["runs"].append(r["gb_s"])
    table = []
    for (mem, devs, threads, piece, queue, call), v in rows.items():
        med = [round(statistics.median(x), 2) for x in zip(*v["runs"])]
        table.append({"mem": mem, "huge_kb": v["huge_kb"], "devs": devs, "threads": threads, "piece": piece, "queue": queue, "call": call,
                      "gb_s": med, "runs": v["runs"]})  # fmt: skip
    out = HERE / "results" / f"upload_bench_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(table, indent=1))
    print("| memory | cards | threads a card | piece | waits | call | GB/s a card |\n|---|---|---|---|---|---|---|")
    for r in table:
        waits = "after every copy" if r["queue"] == 1 else "once at the end" if r["queue"] == 0 else f"every {r['queue']} copies"
        print(f"| {r['mem']} | {r['devs']} | {r['threads']} | {r['piece'] / 1e6:.2f} MB | {waits} | {r['call']} | {' / '.join(f'{x:.2f}' for x in r['gb_s'])} |")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
