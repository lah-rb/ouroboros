#!/usr/bin/env python3
"""A running member server against what the protocol says it must refuse (rung 2b).

    member_refusals.py --listen ADDR:PORT --placement placement.json --tree-commit HEX --out record.json

The member dials ADDR:PORT (it does whenever no rig holds it); each case is one connection. A wrong HELLO must be
refused naming its check, a bad request answered with its ERROR code, and after every one of them the member must
dial again and serve: the last case is a good session. Prints one line a case; exit 1 if any differs.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import socket
import sys
from pathlib import Path

import mock_model as mm
import numpy as np
from load_wire import split_wire

sw = split_wire()


def flipped(raw: bytes) -> bytes:
    return bytes([raw[0] ^ 1]) + raw[1:]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--listen", required=True)
    ap.add_argument("--placement", type=Path, required=True)
    ap.add_argument("--tree-commit", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    p = mm.load_placement(a.placement)
    good = sw.Hello(
        tree_commit=bytes.fromhex(a.tree_commit),
        model_fingerprint=p.fingerprint,
        placement_hash=p.hash,
        n_embd=p.n_embd,
        k_max=p.k,
        max_rows=2,
        client_id="member_refusals",
    )
    ls = socket.socket()
    ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    ls.bind(sw.parse_endpoint(a.listen))
    ls.listen(1)
    ls.settimeout(20)

    def attach(hello):
        sock, peer = ls.accept()
        return sw.attach_on(
            sock, f"{peer[0]}:{peer[1]}", hello, expected_resident=p.experts
        )

    layer = p.layers[0]
    held = p.held[layer]
    absent = next(e for e in range(p.n_expert) if e not in set(held.tolist()))
    x = np.ones((1, p.n_embd), np.float32)
    w = np.full((1, p.k), 0.5, np.float32)

    def asking(*ids):
        row = np.full((1, p.k), -1, np.int32)
        row[0, : len(ids)] = ids
        return lambda s: s.eval(layer, row, w, x, k=p.k, n_rows=1)

    def other_layer(s):
        row = np.full((1, p.k), -1, np.int32)
        row[0, 0] = held[0]
        s.eval(60000, row, w, x, k=p.k, n_rows=1)

    def second_hello(s):
        s._exchange(
            sw.MsgType.HELLO, [sw.encode_hello(good)], sw.MsgType.READY, 4096, str
        )

    def serves(s):
        s.ping()
        res = asking(int(held[0]), int(held[1]))(s)
        assert np.isfinite(np.frombuffer(res.y, np.float32)).all()
        none = asking()(s)  # a row that asks nothing is zeros
        assert not np.frombuffer(none.y, np.float32).any()
        assert s.stats()["requests"] >= 2
        assert s.close(), "BYE was not answered by a close"

    r = dataclasses.replace
    cases = [
        ("PROTOCOL_VERSION", r(good, version=2), None),
        ("MODE", r(good, mode=2), None),
        ("TREE_COMMIT", r(good, tree_commit=flipped(good.tree_commit)), None),
        (
            "MODEL_FINGERPRINT",
            r(good, model_fingerprint=flipped(good.model_fingerprint)),
            None,
        ),
        ("PLACEMENT_HASH", r(good, placement_hash=flipped(good.placement_hash)), None),
        ("MEMBER_INDEX", r(good, member_index=1), None),
        ("GEOMETRY", r(good, n_embd=good.n_embd + 1), None),
        ("GEOMETRY", r(good, max_rows=1 << 20), None),
        ("NOT_PLACED", good, asking(absent)),
        ("NOT_PLACED", good, other_layer),
        ("BAD_REQUEST", good, asking(int(held[0]), int(held[0]))),
        ("BAD_REQUEST", good, asking(-2)),
        ("BAD_SEQUENCE", good, second_hello),
        ("served", good, serves),
    ]
    rows, failed = [], 0
    for want, hello, act in cases:
        detail = ""
        try:
            session = attach(hello)
            got = "READY"
            if act is not None:
                act(session)
                got = "served"
        except sw.SplitRefused as exc:
            got, detail = exc.check.name, str(exc)
        except sw.ProtocolViolation as exc:
            got, detail = exc.code.name, str(exc)
        failed += got != want
        rows.append({"want": want, "got": got, "detail": detail})
        print(
            f"{'ok  ' if got == want else 'FAIL'} {want}: {detail or got}", flush=True
        )
    a.out.write_text(json.dumps(rows, indent=1) + "\n")
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
