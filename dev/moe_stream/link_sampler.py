#!/usr/bin/env python3
"""Do the cards' PCIe links hold their speed through a streamed run? (2026-11-29, step 16) Needs no root.

An idle card's link drops to 2.5 GT/s (the driver's power saving). This reads each card's current link speed from
sysfs about 200 times a second until it gets SIGTERM, then writes every change with its wall time and the share of
samples at each speed. Start it before a run and stop it after; cut the samples to the run's phases with --report.

    python -u dev/moe_stream/link_sampler.py --out results/link_<stamp>.json &      # stop with SIGTERM
    python dev/moe_stream/link_sampler.py --report results/link_<stamp>.json --from <unix s> --to <unix s>
"""

from __future__ import annotations

import argparse
import json
import signal
import time
from collections import Counter
from pathlib import Path

CARDS = {"card0": "0000:01:00.0", "card1": "0000:02:00.0"}
PERIOD = 0.005


def speed(dev: str) -> str:
    return Path(f"/sys/bus/pci/devices/{dev}/current_link_speed").read_text().strip()


def shares(changes: list, start: float, end: float) -> dict:
    """Seconds at each speed between start and end, from the list of [time, card, speed] changes."""
    out: dict = {c: Counter() for c in CARDS}
    for card in CARDS:
        mine = [(t, s) for t, c, s in changes if c == card]
        for (t0, s), (t1, _) in zip(mine, mine[1:] + [(end, "")]):
            lo, hi = max(t0, start), min(t1, end)
            if hi > lo:
                out[card][s] += hi - lo
    return {c: {s: round(v, 3) for s, v in n.items()} for c, n in out.items()}


def report(path: Path, start: float | None, end: float | None) -> None:
    d = json.loads(path.read_text())
    start, end = start or d["start"], end or d["end"]
    print(f"{end - start:.1f} s, {d['samples']} samples in all at {d['samples'] / (d['end'] - d['start']):.0f} a second")
    for card, n in shares(d["changes"], start, end).items():
        total = sum(n.values())
        print(f"  {card}: " + ", ".join(f"{s} {100 * v / total:.2f} % ({v:.2f} s)" for s, v in sorted(n.items(), key=lambda x: -x[1])))
    inside = [(t, c, s) for t, c, s in d["changes"] if start < t <= end]
    print(f"  changes inside the span: {len(inside)}")
    for t, c, s in inside[:40]:
        print(f"    +{t - start:8.3f} s  {c} -> {s}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    ap.add_argument("--report", type=Path)
    ap.add_argument("--from", dest="start", type=float)
    ap.add_argument("--to", dest="end", type=float)
    a = ap.parse_args()
    if a.report:
        return report(a.report, a.start, a.end)
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    last: dict = {}
    changes: list = []
    samples = 0
    start = time.time()
    while not stop:
        now = time.time()
        for card, dev in CARDS.items():
            s = speed(dev)
            if last.get(card) != s:
                changes.append([round(now, 4), card, s])
                last[card] = s
        samples += 1
        time.sleep(PERIOD)
    a.out.write_text(json.dumps({"start": start, "end": time.time(), "samples": samples, "period_s": PERIOD, "cards": CARDS, "changes": changes}, indent=1))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
