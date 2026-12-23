#!/usr/bin/env python3
"""Does the member's drive reading slow the member? A few minutes on the cards, before anything is built that reads while it serves.

    drive_beside.py --mac-sh SH [--rates 5,50,300] [--tokens 128]

A split run of rung 4's unseen text at the served settings, first quiet, then with a reader on the Mac pulling experts (20 MB each) at
each rate, then quiet again. The set that follows a session reads about 30 a second, the lookahead's section would read about 300.
The table: tok/s, the member's own time and the round trip, and what the reader got. The record is --out/drive_beside_<time>.json.

It needs what a window needs (rung4.py: the cards free, LLMVP stopped) and runs its checks. On the Mac expert_reader_paced and
offsets.txt are in --mac-reader. Expected (registered 2026-12-22): nothing to see at 5 and 50 (within 2 %); at 300 a second the member's p50 up
by 5 to 15 % and tok/s down by 1 to 4 %, because the reads take about 7 of the machine's 800 GB/s of memory but some of the
CPU cores that the serving thread's spin shares.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time

import rung4 as R

ARM = "beside"


class Beside(R.Window):
    extra: dict = {}

    def __init__(self, a) -> None:
        super().__init__(a)
        a.rates, a.tokens, a.mac_reader = (self.extra[k] for k in ("--rates", "--tokens", "--mac-reader"))  # fmt: skip

    def reader(self, rate: str) -> subprocess.Popen:
        d = self.a.mac_reader
        return subprocess.Popen(
            [str(self.a.mac_sh), f"cd {d} && rm -f paced.pid && ./expert_reader_paced offsets.txt {rate} paced.pid"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )  # fmt: skip

    def stop_reader(self, p: subprocess.Popen) -> dict:
        d = self.a.mac_reader
        subprocess.run([str(self.a.mac_sh), f"test -e {d}/paced.pid && kill $(cat {d}/paced.pid)"], check=False, timeout=30)  # fmt: skip
        said = p.communicate(timeout=60)[0].strip()
        return json.loads(said.splitlines()[-1])

    def step_beside(self) -> None:
        self.start_member()
        m = self.config.model
        path = self.text("beside.text", R.TEMPLATE.format(R.TEXTS["unseen"]))
        rows = []
        for i, rate in enumerate(["", *self.a.rates.split(","), ""]):
            name = f"{ARM}.{i}.{rate or 'quiet'}"
            reader = self.reader(rate) if rate else None
            try:
                row = self.cuda(
                    f"{name}.0", "--io-threads", str(m.moe_stream_io_threads), "--direct", "--special", "--ctx", str(m.n_ctx),
                    "--ub", "512", "--text", str(path), "--predict", str(self.a.tokens), env=self.env, split=True,
                )  # fmt: skip
            finally:
                read = self.stop_reader(reader) if reader else None
            self.must(ARM, name, self.whole(row), {"tok/s": self.tps(row), "reader": read})
            s = row["split"]
            rows.append({"reading": rate or "quiet", "tok/s": self.tps(row), "member_ms": s["t_member_ms"], "round_trip_ms": s["t_remote_ms"], "reader": read})  # fmt: skip
            self.results["the member with its drive reading"] = rows
            self.save()
        print("| reads a second | tok/s | member p50 / p99, ms | round trip p50 / p99 | the reader: got a second | ms a read p50 / p99 |\n|---|---|---|---|---|---|")  # fmt: skip
        for r in rows:
            g, t, e = r["member_ms"], r["round_trip_ms"], r["reader"]
            got = f"{e['read a second']} | {e['ms a read p50']} / {e['p99']}" if e else " | "
            print(f"| {r['reading']} | {r['tok/s']} | {g['p50']:.2f} / {g['p99']:.2f} | {t['p50']:.2f} / {t['p99']:.2f} | {got} |")  # fmt: skip


def main() -> int:
    R.Window = Beside
    R.STEPS[ARM] = (8, 20)
    extra = {"--rates": "5,50,300", "--tokens": "128", "--mac-reader": "~/tmp/rig_mac_split_20261222/p1d"}  # fmt: skip
    argv = sys.argv[1:]
    for k in list(extra):
        if k in argv:
            i = argv.index(k)
            extra[k] = argv[i + 1]
            del argv[i : i + 2]
    Beside.extra = extra
    sys.argv = ["rung4.py", *argv, "window", "--steps", ARM, "--tag", f"drive_beside_{time.strftime('%H%M%S')}"]  # fmt: skip
    return R.main()


if __name__ == "__main__":
    raise SystemExit(main())
