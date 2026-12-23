#!/usr/bin/env python3
"""The split protocol's test vectors: whole frames as llmvp/inference/split_wire.py writes them, for a
C++ implementation to be held to byte for byte.

    python dev/moe_stream/split/wire_vectors.py > dev/moe_stream/split/wire_vectors.txt

One line a frame: its name, then its bytes in hex. ``!`` before a name marks a frame that must be refused
when it is read, and the ERROR code's name follows the hex. The streaming tree's tools/split-member/
test-split-wire.cpp builds the same frames from the same values and reads the refused ones; it carries a
copy of wire_vectors.txt.
"""

from __future__ import annotations

import struct
import sys

from load_wire import split_wire

sw = split_wire()

N_EMBD = 4
IDS = struct.pack("<6i", 3, -1, 7, -1, 0, 383)
WEIGHTS = struct.pack("<6f", 0.5, 0.0, 0.25, 0.0, -1.5, 1e-7)
X = struct.pack("<8f", 1.0, -2.0, 3.5, -0.0, 1e-38, 1e38, 0.1, 7.0)

HELLO = sw.Hello(
    tree_commit=bytes(range(20)),
    model_fingerprint=bytes(range(32, 64)),
    placement_hash=bytes(range(200, 232)),
    n_embd=6144,
    k_max=8,
    max_rows=512,
    member_index=1,
    deadline_ms=2500,
    keepalive_ms=750,
    client_id="rig é",
)


SWAPS = [sw.Swap(69, 383, 0), sw.Swap(1, 7, 300)]


def frames() -> list[tuple[str, bytes]]:
    m = sw.MsgType
    f = sw.frame_bytes
    return [
        ("hello", f(m.HELLO, 1, [sw.encode_hello(HELLO)])),
        (
            "ready",
            f(
                m.READY,
                1,
                [
                    sw.encode_ready(
                        sw.Ready(2, 6144, 5140, 512, 103077642240, "build", "MTL0")
                    )
                ],
            ),
        ),
        (
            "refuse",
            f(
                m.REFUSE,
                1,
                [
                    sw.encode_refuse(
                        sw.Refuse(sw.Check.GEOMETRY, "a", "b", "it does not fit")
                    )
                ],
            ),
        ),
        (
            "eval",
            f(
                m.EVAL,
                0xFFFFFFFF,
                sw.eval_parts(69, 3, 2, IDS, WEIGHTS, X, n_embd=N_EMBD),
            ),
        ),
        ("result", f(m.RESULT, 7, sw.result_parts(69, 2, 1234, X, n_embd=N_EMBD))),
        ("swap", f(m.SWAP, 8, [sw.encode_swap(SWAPS, 500)])),
        (
            "swapped",
            f(m.SWAPPED, 8, [sw.encode_swapped(sw.Swapped(3, 1234567890123))]),
        ),
        ("ping", f(m.PING, 2)),
        ("pong", f(m.PONG, 2)),
        ("stats", f(m.STATS, 3)),
        ("bye", f(m.BYE, 4)),
        (
            "error",
            f(m.ERROR, 0, [sw.encode_error(sw.ErrorCode.STOPPING, "stopping")]),
        ),
        (
            "error-cut",  # a text over 1,024 bytes is cut before a character it would split
            f(
                m.ERROR,
                9,
                [sw.encode_error(sw.ErrorCode.INTERNAL, "x" * 1023 + "é" + "y")],
            ),
        ),
    ]


def refused() -> list[tuple[str, bytes, str]]:
    good = dict(frames())
    hello = good["hello"]
    evaluation = good["eval"]
    swap = good["swap"]

    def patched(frame: bytes, at: int, raw: bytes) -> bytes:
        return frame[:at] + raw + frame[at + len(raw) :]

    def resized(frame: bytes, body: bytes) -> bytes:
        return patched(frame[:16], 12, struct.pack("<I", len(body))) + body

    cases = [
        ("bad-magic", patched(good["ping"], 0, b"X")),
        ("flags", patched(good["ping"], 5, b"\x01")),
        ("reserved", patched(good["ping"], 6, b"\x01")),
        ("unknown-type", patched(good["ping"], 4, b"\x40")),
        ("over-the-bound", patched(good["ping"], 12, struct.pack("<I", 4097))),
        ("hello-short", resized(hello, hello[16:60])),
        ("hello-trailing", resized(hello, hello[16:] + b"\0")),
        ("hello-text-overrun", patched(hello, 16 + 108, struct.pack("<H", 900))),
        ("hello-not-utf8", patched(hello, 16 + 110, b"\xff")),
        ("hello-deadline", patched(hello, 16 + 16, struct.pack("<I", 99))),
        ("hello-no-rows", patched(hello, 16 + 12, struct.pack("<I", 0))),
        ("eval-short", resized(evaluation, evaluation[16:20])),
        ("eval-k-0", patched(evaluation, 16 + 2, struct.pack("<H", 0))),
        ("eval-k-over", patched(evaluation, 16 + 2, struct.pack("<H", 9))),
        ("eval-rows-0", patched(evaluation, 16 + 4, struct.pack("<I", 0))),
        ("eval-rows-over", patched(evaluation, 16 + 4, struct.pack("<I", 513))),
        ("swap-count", patched(swap, 16, struct.pack("<I", 3))),
        ("swap-waits-too-long", patched(swap, 16 + 4, struct.pack("<I", 1001))),
        ("swap-reserved", patched(swap, 16 + 8 + 6, b"\x01")),
        ("eval-length", patched(evaluation, 16 + 4, struct.pack("<I", 3))),
    ]
    return [(name, raw, reading(raw)) for name, raw in cases]


def reading(raw: bytes) -> str:
    """The code this module refuses the frame with, read through a Conn as a member reads it."""
    import socket
    import time

    a, b = socket.socketpair()
    try:
        a.sendall(raw)
        a.close()
        conn = sw.Conn(b, peer="vector", spin=False)
        frame = conn.recv(deadline_ns=time.perf_counter_ns() + 10**9, max_body=4096)
        if frame.type is sw.MsgType.HELLO:
            sw.decode_hello(frame.body)
        elif frame.type is sw.MsgType.SWAP:
            sw.decode_swap(frame.body, deadline_ms=2000)
        else:
            sw.decode_eval(frame.body, n_embd=N_EMBD, k_max=8, max_rows=512)
    except sw.ProtocolViolation as exc:
        return exc.code.name
    finally:
        b.close()
    raise AssertionError("a frame that must be refused was read")


def text() -> str:
    out = [f"{name} {raw.hex()}" for name, raw in frames()]
    out += [f"!{name} {raw.hex()} {code}" for name, raw, code in refused()]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    sys.stdout.write(text())
