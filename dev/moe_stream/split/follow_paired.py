#!/usr/bin/env python3
"""Following against the fixed set on THE SAME long turn, under the favoured lean of 0.5: speed, and how far from exact each is.

    follow_paired.py --mac-sh SH window --tag NAME [--free DIR]

follow_cards.py's step ``leaned`` let each arm write its own text (a lean's routing depends on what is held, so the two parted at token 88):
+11.8 % is between two different texts. Here each of those two texts (DIR, that window's runs) is forced on the set that did not write it, and
on the exact split; the set that wrote it needs no second run, its logits at every token are there.

    26 GPU minutes expected, 40 at most: 2 leaned runs and 2 exact ones of 2,048 tokens.

Registered 2026-12-23 05:55, before it ran: following is +2 to +6 % faster on each text (the replay's thinking texts give -0.3 to +3.6 %, code +10 %; both texts
are nearly all thinking). KLD from exact, following against fixed: the same within 10 % over the first 512 tokens, following 5 to 15 % lower after them, because
more of the router's own choices are held.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import follow_cards as F
import rung4 as R

FREE = Path.home() / "tmp/rig_mac_split_20261222/split_follow/cards/lean1"


def ln_softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    x -= x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


def distance(exact: np.ndarray, arm: np.ndarray, rows: int = 64) -> tuple:
    """(KLD of the arm from exact, whether both put the same token first) at every position."""
    kld, same = [], []
    for i in range(0, len(exact), rows):
        p, q = ln_softmax(exact[i : i + rows]), ln_softmax(arm[i : i + rows])
        kld.append((np.exp(p) * (p - q)).sum(1))
        same.append(p.argmax(1) == q.argmax(1))
    return np.concatenate(kld), np.concatenate(same)


class Paired(F.Cards):
    free = FREE

    def step_paired(self) -> None:
        m = self.config.model
        prompt = self.free / "lean.text.turn.txt"
        args = ("--io-threads", str(m.moe_stream_io_threads), "--direct", "--special", "--ctx", str(m.n_ctx), "--ub", "512", "--text", str(prompt))  # fmt: skip
        ids = {who: self.free / f"lean.{who}.turn.0.ids" for who in ("fixed", "follow")}
        speed = {who: self.tps(R.json.loads((self.free / f"lean.{who}.turn.0.json").read_text())) for who in ids}  # fmt: skip
        other = {"fixed": "follow", "follow": "fixed"}
        jobs = [(w, other[w], True) for w in ids] + [(w, "exact", False) for w in ids]
        for writer, who, lean in jobs:
            self.start_member()
            name = f"paired.{writer}_text.{who}.0"
            row = self.cuda(
                name, *args, "--forced", str(ids[writer]), *(["--follow"] if who == "follow" else []),
                env={**self.env, **(F.LEAN if lean else {})}, split=True,
            )  # fmt: skip
            s = row.get("split") or {}
            visits = s.get("requests", 0) + s.get("layers_without", 0)
            ok = self.whole(row) and s.get("lean_favours_member") is lean and bool(s.get("follow")) == (who == "follow")  # fmt: skip
            self.must("paired", f"the {writer} set's text, {who}", ok, {
                "tok/s": self.tps(row) if ok else None, "tokens": row.get("positions"), "end": row["end"], "why": row.get("why"),
                "experts a layer visit": round(s["pairs"] / visits, 3) if visits else None, "follow": s.get("follow"),
            })  # fmt: skip
            if lean:
                got = {who: self.tps(row), writer: speed[writer]}
                self.reading("paired", f"following on the {writer} set's text", f"{100 * (got['follow'] / got['fixed'] - 1):+.1f} % ({got['fixed']} to {got['follow']} tok/s)")  # fmt: skip
            self.save()

    def compare(self) -> None:
        """How far each set is from exact, by stretch of the text. No card."""
        for writer, who in (("fixed", "follow"), ("follow", "fixed")):
            exact = self.logits(f"paired.{writer}_text.exact.0")
            arms = {
                writer: np.fromfile(self.free / f"lean.{writer}.turn.0.logits", np.float32).reshape(exact.shape),
                who: self.logits(f"paired.{writer}_text.{who}.0"),
            }  # fmt: skip
            far = {a: distance(exact, x) for a, x in arms.items()}
            stretches = [(a, min(a + 512, len(exact))) for a in range(0, len(exact), 512)] + [(0, len(exact))]  # fmt: skip
            for a, b in stretches:
                f, g = (far[k][0][a:b] for k in ("fixed", "follow"))
                d = g - f
                n = len(d) // 32
                e = d[: n * 32].reshape(n, 32).mean(1).std(ddof=1) / n**0.5  # tokens near each other move together
                self.reading("paired", f"{writer} set's text, tokens {a} to {b}: KLD from exact", f"fixed {f.mean():.5f}, following {g.mean():.5f}, difference {d.mean():+.5f} ± {e:.5f}; same first token {100 * far['fixed'][1][a:b].mean():.1f} / {100 * far['follow'][1][a:b].mean():.1f} %")  # fmt: skip
            self.save()

    def close(self) -> None:
        super().close()  # the member and the cards first
        if (self.runs / "paired.follow_text.exact.0.logits").exists():
            self.compare()


def main() -> int:
    if "--free" in sys.argv:
        i = sys.argv.index("--free")
        Paired.free = Path(sys.argv[i + 1])
        del sys.argv[i : i + 2]
    F.Cards = Paired
    R.STEPS["paired"] = (26, 40)
    if "--steps" not in sys.argv:
        sys.argv += ["--steps", "paired"]
    return F.main()


if __name__ == "__main__":
    raise SystemExit(main())
