#!/usr/bin/env python3
"""The member's set following the text, on the rig's cards with the real member (FOLLOW.md; what is expected is below).

    follow_cards.py --mac-sh SH prep                    no card: the Mac's member (the split-follow build) and --split-check
    follow_cards.py --mac-sh SH window --tag NAME [--steps follow,4g]

rung4.py's window with the config mimo-v2.6-pro-split-follow, its bundle and its own member: it runs the same guards (the cards free,
LLMVP stopped, the Mac's lock) and stops what it started. Its files are under ~/tmp/rig_mac_split_20261222/split_follow/cards.

    step      GPU minutes (expected / budget)
    follow     18 / 32     each text with the fixed set and with the set that follows, 384 tokens; the first text twice, bit for bit
    leaned     14 / 25     a long turn (2,048 tokens) as the split would serve it: a lean of 0.5 that favours the member, fixed and following
    4g          3 / 10     LLMVP boots the config, one completion, health's block, stop

Registered 2026-12-22, before it ran (tok/s over 384 tokens; the gain is of a pair in one window):

    text                                        fixed   follows   gain
    unseen (the river text)                     4.45    4.9       +10 % (+3 to +17)
    code (the first window's)                   4.55    4.9       +7 %  (+1 to +14)
    turn (a coding request, as Ouroboros's)     4.6     4.8       +5 %  (-1 to +10)

    The step leaned, registered 2026-12-23 05:30: fixed 7.8 tok/s (7.0 to 8.8), following +2 % (-2 to +6 %).
    The two runs of follow.unseen are bit-identical; no timeout; 4 to 9 swaps a token; the decode waits under 1 ms a token for them.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

import rung4 as R
from load_wire import split_wire

sw = split_wire()

TURN = (
    "You are the implementation engineer of a small Python project, a terminal inventory game. The file `store.py` holds a class Store "
    "with add(item, count), remove(item, count) and total(). Players report that removing more items than there are leaves a negative "
    "count. State the cause you expect, write the corrected class in full with type hints, and list the tests you would add, with what "
    "each one protects."
)
ARMS = (
    ("fixed.unseen", "unseen", False),
    ("follow.unseen", "unseen", True),
    ("follow.unseen.again", "unseen", True),
    ("fixed.code", "code", False),
    ("follow.code", "code", True),
    ("fixed.turn", "turn", False),
    ("follow.turn", "turn", True),
)
TOKENS = 384
LONG = 2048
#: a lean of 0.5 on the routing and on the guesses, the member's experts favoured: the lean stage's fastest arm at that cost
LEAN = {"LLAMA_MOE_STREAM_ROUTE_LEAN": "0.5", "LLAMA_MOE_STREAM_LOOKAHEAD_LEAN": "0.5", "LLAMA_MOE_STREAM_SPLIT_LEAN": "1"}  # fmt: skip


class Cards(R.Window):
    def prep(self) -> None:
        super().prep()
        if self.a.what == "prep":
            self.member_alone()

    def member_alone(self) -> None:
        """The real member on Metal, no card: experts swapped out and in again answer bit for bit as before, the others answer the same
        while it reads, and what a swap costs an answer."""
        doc = json.loads(self.a.placement.read_text())
        m = doc["model"]
        hello = sw.Hello(
            tree_commit=bytes.fromhex(self.a.commit), model_fingerprint=bytes.fromhex(m["fingerprint"].split(":")[1]),
            placement_hash=bytes.fromhex(doc["hash"].split(":")[1]), n_embd=m["n_embd"], k_max=m["n_expert_used"], max_rows=1, client_id="follow_cards",
        )  # fmt: skip
        member = str(self.a.member_addr)
        sock = sw.accept_from(f"{self.a.rig_addr}:{self.port}", member, wait_ms=20000)
        s = sw.attach_on(sock, member, hello, expected_resident=doc["budget"]["experts"])  # fmt: skip
        held = {int(b): ids for b, ids in doc["members"][0]["layers"].items()}
        blocks = sorted(held)
        rng = np.random.default_rng(3)
        x = {b: rng.standard_normal(m["n_embd"], np.float32) for b in blocks}
        w = np.full(4, 0.25, np.float32)

        def answer(b, ids):
            r = s.eval(b, np.array(ids, np.int32), w, x[b], k=4, n_rows=1)
            return bytes(r.y), r.t_remote_ns / 1e6

        moved = {b: held[b][:4] for b in blocks}  # 276 experts, more than a stretch may name
        kept = {b: held[b][4:8] for b in blocks}
        new = {b: [e for e in range(m["n_expert"]) if e not in set(held[b])][:4] for b in blocks}  # fmt: skip
        before = {b: (answer(b, moved[b])[0], answer(b, kept[b])[0]) for b in blocks}
        quiet = [answer(b, kept[b])[1] for _ in range(10) for b in blocks]

        def swap(out, into):
            t0, busy, wrong = time.perf_counter(), [], 0
            left = s.swap([sw.Swap(b, o, i) for b in blocks for o, i in zip(out[b], into[b])]).pending  # fmt: skip
            while left:
                for b in blocks:
                    y, ms = answer(b, kept[b])
                    busy.append(ms)
                    wrong += y != before[b][1]
                left = s.swap([]).pending
            return time.perf_counter() - t0, busy, wrong

        took, busy, wrong = swap(moved, new)
        other = {b: answer(b, new[b])[0] for b in blocks}
        back, busy2, wrong2 = swap(new, moved)
        same = sum(answer(b, moved[b])[0] == before[b][0] for b in blocks)
        n = 4 * len(blocks)
        self.check("prep", "experts read back in answer as before", same == len(blocks) and all(other[b] != before[b][0] for b in blocks), f"{same} of {len(blocks)} layers")  # fmt: skip
        self.check("prep", "the others answer the same while it reads", wrong + wrong2 == 0 and len(busy) > 0, {"asked": len(busy) + len(busy2), "wrong": wrong + wrong2})  # fmt: skip
        q = lambda v: [round(float(np.percentile(v, p)), 2) for p in (50, 99)]  # noqa: E731
        self.reading("prep", "swaps", {"experts": n, "seconds": [round(took, 2), round(back, 2)], "a second": round(2 * n / (took + back)), "round trip p50 / p99 ms, quiet": q(quiet), "while it reads": q(busy + busy2)})  # fmt: skip
        # leave with the set moved, as every session that followed does, and come back at once
        s.swap([sw.Swap(b, o, i) for b in blocks for o, i in zip(moved[b], new[b])])
        s.close()
        said, t0 = [], time.perf_counter()
        while not said or said[-1] == "NOT_READY":
            try:
                sock = sw.accept_from(f"{self.a.rig_addr}:{self.port}", member, wait_ms=2000)  # fmt: skip
                s = sw.attach_on(sock, member, hello, expected_resident=doc["budget"]["experts"])  # fmt: skip
                said.append("READY")
            except sw.SplitRefused as exc:
                said.append(exc.check.name)
        same = sum(answer(b, moved[b])[0] == before[b][0] for b in blocks)
        self.check("prep", "after a session that moved the set it says NOT_READY, then READY with the placement", said[0] == "NOT_READY" and said[-1] == "READY" and same == len(blocks), {"answers": len(said), "last": said[-1], "seconds": round(time.perf_counter() - t0, 1), "layers as before": same})  # fmt: skip
        s.close()

    def start_member(self) -> None:
        """Up, and holding the placement: after an arm whose set moved the member reads for some seconds and says NOT_READY."""
        super().start_member()
        for _ in range(60):
            check = self.split_check()
            if check.returncode == 0:
                return
            if "NOT_READY" not in check.stdout + check.stderr:
                break
            time.sleep(1)
        raise R.Stop(f"the member is not ready: {(check.stdout + check.stderr).strip()[-300:]}")

    def step_follow(self) -> None:
        self.start_member()
        m = self.config.model
        args = ("--io-threads", str(m.moe_stream_io_threads), "--direct", "--special", "--ctx", str(m.n_ctx), "--ub", "512", "--predict", str(TOKENS))  # fmt: skip
        speeds, lost = {}, []
        for name, text, follow in ARMS:
            self.start_member()  # again, if it is gone
            path = self.text(f"follow.text.{text}", R.TEMPLATE.format(R.TEXTS[text]))
            row = self.cuda(f"follow.{name}.0", *args, "--text", str(path), *(["--follow"] if follow else []), env=self.env, split=True)  # fmt: skip
            s = row.get("split") or {}
            f = s.get("follow")
            ok = self.whole(row) and bool(f) == follow and (not follow or f["swaps"] > 0)  # fmt: skip
            speeds[name] = self.tps(row) if row["end"] == "complete" else None
            visits = s.get("requests", 0) + s.get("layers_without", 0)
            self.check("follow", name, ok, {
                "tok/s": speeds[name], "tokens": row.get("positions"), "end": row["end"], "why": row.get("why"), "experts a layer visit": round(s["pairs"] / visits, 3) if visits else None,
                "follow": f, "member_ms": s.get("t_member_ms"), "guessing": [ln.split(" = ", 1)[1] for ln in self.stat_lines(f"follow.{name}.0") if ln.startswith(("read-ahead", "upload-ahead"))],
            })  # fmt: skip
            if not ok:
                lost.append(name)
            self.save()
        for text in ("unseen", "code", "turn"):
            a, b = speeds[f"fixed.{text}"], speeds[f"follow.{text}"]
            if a and b:
                self.reading("follow", f"gain on {text}", f"{100 * (b / a - 1):+.1f} % ({a} to {b} tok/s)")  # fmt: skip
        if lost:
            raise R.Stop(f"follow: {', '.join(lost)}")
        one, two = (self.logits(f"follow.{n}.0") for n in ("follow.unseen", "follow.unseen.again"))  # fmt: skip
        same = one.tobytes() == two.tobytes()
        self.must("follow", "two runs that follow are identical", same, {"bit-identical": same})  # fmt: skip


    def step_leaned(self) -> None:
        m = self.config.model
        path = self.text("lean.text.turn", R.TEMPLATE.format(TURN))
        got = {}
        for name, follow in (("fixed", False), ("follow", True)):
            self.start_member()
            row = self.cuda(
                f"lean.{name}.turn.0", "--io-threads", str(m.moe_stream_io_threads), "--direct", "--special", "--ctx", str(m.n_ctx), "--ub", "512",
                "--predict", str(LONG), "--text", str(path), *(["--follow"] if follow else []), env={**self.env, **LEAN}, split=True,
            )  # fmt: skip
            s = row.get("split") or {}
            ok = self.whole(row) and s.get("lean_favours_member") is True and bool(s.get("follow")) == follow  # fmt: skip
            got[name] = self.tps(row) if ok else None
            visits = s.get("requests", 0) + s.get("layers_without", 0)
            self.check("leaned", f"{name}.turn", ok, {
                "tok/s": got[name], "tokens": row.get("positions"), "end": row["end"], "why": row.get("why"), "follow": s.get("follow"),
                "experts a layer visit": round(s["pairs"] / visits, 3) if visits else None, "member_ms": s.get("t_member_ms"), "wait_ms": s.get("decode_wait_ms"),
            })  # fmt: skip
            self.save()
        if None in got.values():
            raise R.Stop(f"leaned: {[k for k, v in got.items() if v is None]}")
        self.reading("leaned", "following, on a long turn under the lean", f"{100 * (got['follow'] / got['fixed'] - 1):+.1f} % ({got['fixed']} to {got['follow']} tok/s)")  # fmt: skip


def main() -> int:
    R.Window = Cards
    R.CONFIG = "mimo-v2.6-pro-split-follow"
    R.TEXTS["turn"] = TURN
    R.STEPS["follow"] = (18, 32)
    R.STEPS["leaned"] = (14, 25)
    R.NEXT = "follow,4g"
    for k, v in (
        ("--out", str(Path.home() / "tmp/rig_mac_split_20261222/split_follow/cards")),
        ("--mac-dir", "~/tmp/rig_mac_split_20261222/p6f"),
        ("--mac-bin", "~/build/ouro_trees/split-follow/build-split/bin/split-member"),
    ):
        if k not in sys.argv:
            sys.argv += [k, v]
    return R.main()


if __name__ == "__main__":
    raise SystemExit(main())
