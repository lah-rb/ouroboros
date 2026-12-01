#!/usr/bin/env python3
"""The table of a follow-up window (measure_followup.py), and what each arm's rates make of a chat turn. 2026-12-01, step 42.

For every arm: the cold first prompt's read rate, the two hot follow-ups' read rates, the generation rate of the first
turn (256 tokens) and after the follow-ups (32 tokens each), the RAM cache's share of the loads; then the time of a
chat turn that reads R new tokens and writes W, R / (the follow-ups' mean read rate) + W / (the first turn's
generation rate), for a few (R, W).

    python dev/moe_stream/followup_table.py results/followup_window_<stamp>.json [more windows ...]
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

TURNS = [(350, 500), (350, 2000), (2000, 500)]


def rates(run: dict) -> dict | None:
    t = [x["timings"] for x in run.get("turns", [])]
    if len(t) < 3:
        return None
    ram = re.search(r"of \d+ loads \(([0-9.]+)%\)", run.get("stream_ram") or "")
    return {
        "first": t[0].get("prompt_per_second"), "f1": t[1].get("prompt_per_second"), "f2": t[2].get("prompt_per_second"),
        "gen": t[0].get("predicted_per_second"), "g1": t[1].get("predicted_per_second"), "g2": t[2].get("predicted_per_second"),
        "ram": float(ram.group(1)) if ram else None,
    }  # fmt: skip


def f(x: float | None, d: int = 2) -> str:
    return "–" if x is None else f"{x:.{d}f}"


def main() -> None:
    rows = []
    for p in sys.argv[1:]:
        for run in json.loads(Path(p).read_text())["runs"]:
            rows.append((run, rates(run)))
    print("| arm | slots / -ub / ctx | first prompt, cold | follow-ups, hot | generation, first turn | after the follow-ups | RAM share |")
    print("|---|---|---|---|---|---|---|")
    for run, r in rows:
        cfg = f"{run['slots']} / {run['ub']} / {run.get('ctx', 8192)}"
        if r is None:
            print(f"| {run['arm']} | {cfg} | {(run.get('error') or 'no turns')[:60]} | | | | |")
            continue
        print(f"| {run['arm']} | {cfg} | {f(r['first'])} | {f(r['f1'])} / {f(r['f2'])} | {f(r['gen'])} | {f(r['g1'])} / {f(r['g2'])} | {f(r['ram'], 0)} % |")
    print()
    print("| arm | " + " | ".join(f"read {a}, write {b}" for a, b in TURNS) + " |")
    print("|---|" + "---|" * len(TURNS))
    for run, r in rows:
        if r is None:
            continue
        read = (r["f1"] + r["f2"]) / 2
        print(f"| {run['arm']} | " + " | ".join(f"{a / read + b / r['gen']:.0f} s" for a, b in TURNS) + " |")


if __name__ == "__main__":
    main()
