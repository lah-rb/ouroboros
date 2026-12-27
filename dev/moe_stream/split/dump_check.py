#!/usr/bin/env python3
"""Does rung3_driver --dump change what a run computes? An eval callback cuts the graph after the tensor it asks for, and under tensor
split a cut after a partial sum leaves it unreduced: what follows is wrong, silently (tree adaf5feeb). rung4.py's 4a dumps l_out-0
and compares logits computed after it.

    dump_check.py cards              4a's model on both cards, no member: about a minute; refuses if a card or port 8008 is busy
    dump_check.py cpu --rpc-server B the same on two CPU devices

One continuation, forced: without the callback, again, with 4a's dump, and with a dump of layer 0's MoE output, which is a partial
sum. PASS: the first three have the same logits bit for bit and as many all-reduces, and the last differs (else this check is blind).
"""

from __future__ import annotations

import argparse
import contextlib
import signal
import subprocess
import sys
import time
from pathlib import Path

import rung3 as r3
import rung4 as R

ARMS = (("plain", ()), ("again", ()), ("l_out", ("--dump", "l_out-0")), ("partial", ("--dump", "ffn_moe_out-0")))  # fmt: skip


@contextlib.contextmanager
def devices(server: Path | None):
    """The driver's --rpc value: two CPU servers, ended with the block (None: the cards)."""
    if server is None:
        yield None
        return
    ports = [R.MOCK_PORT + 1, R.MOCK_PORT + 2]
    up = [subprocess.Popen([str(server), "-H", "127.0.0.1", "-p", str(p), "-d", "CPU", "-t", "4"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for p in ports]  # fmt: skip
    try:
        time.sleep(2)
        yield ("--rpc", ",".join(f"127.0.0.1:{p}" for p in ports))
    finally:
        for s in up:
            s.terminate()
            s.wait(timeout=10)


def compare(w: R.Window) -> bool:
    text = ("--text", str(w.text("code", R.CODE)))
    row = {"free": w.cuda("free.0", *text, "--predict", "96", env=w.waves())}
    forced = (*text, "--forced", str(w.runs / "free.0.ids"))
    for name, extra in ARMS:
        row[name] = w.cuda(f"{name}.0", *forced, *extra, env=w.waves())
        w.must(
            "dump",
            f"{name} completes",
            row[name]["end"] == "complete",
            row[name]["end"],
        )
    base = w.logits("plain.0")
    same = {n: w.logits(f"{n}.0").tobytes() == base.tobytes() for n, _ in ARMS}
    for n, _ in ARMS:
        print(f"{n}: logits {'the same' if same[n] else 'DIFFERENT'}, all-reduces {row[n]['allreduces']}; {r3.brief(w.agreement('plain', n))}")  # fmt: skip
    reduces = len({row[n]["allreduces"] for n in ("plain", "again", "l_out")}) == 1
    w.check("dump", "two runs without the callback are identical", same["again"], same)
    w.check("dump", "4a's dump changes nothing", same["l_out"] and reduces, {n: r["allreduces"] for n, r in row.items()})  # fmt: skip
    w.check("dump", "a cut after a partial sum shows here", not same["partial"], same)
    return not w.failed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=("cards", "cpu"))
    ap.add_argument("--out", type=Path, default=Path.home() / "tmp/rig_mac_split_20261222/rung4")  # fmt: skip
    ap.add_argument("--rpc-server", type=Path)
    a = ap.parse_args()
    if (a.what == "cpu") != (a.rpc_server is not None):
        ap.error("--rpc-server goes with cpu")
    a.tag, a.prompt = f"dump_{a.what}_{time.strftime('%Y%m%d_%H%M%S')}", []
    a.experts = a.out / "inputs/qwen3.experts.npz"
    a.what = "rehearse" if a.what == "cpu" else "window"
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped by a signal"))
    try:
        with R.Lock(a.out / "window.lock"), devices(a.rpc_server) as rpc:
            w = R.Window(a)
            w.a.model, w.a.threads, w.rehearsal = R.GATE_MODEL, 8, rpc
            w.deadline = time.time() + 600
            w.guard()
            try:
                ok = compare(w)
            finally:
                w.save()
    except R.Stop as exc:
        print(f"REFUSED OR STOPPED: {exc}")
        return 2
    print("DUMP CHECK PASS" if ok else "DUMP CHECK FAIL: " + "; ".join(w.failed))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
