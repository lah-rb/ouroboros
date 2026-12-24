#!/usr/bin/env python3
"""The split on a model with another always-on part: what its card gate asks beyond the split's own (split_gate.sh runs it).

    variant_cards.py --mac-sh SH refusals [--config C]           no card: each model's member refuses the other model's rig, by name
    variant_cards.py --mac-sh SH window --tag NAME [--config C]  19 minutes expected, 46 at most

C is a split config that extends mimo-v2.6-pro-split-lean05 and names its own model: by default mimo-v2.6-pro-split-iq4xs-lean05.

    step      GPU minutes (expected / budget)
    refusals    2 / 5     the first line's, in the window (the cards idle)
    slots       3 / 7     how many expert slots a layer fit on the cards at the config's window: one more than the config says, and it
    layer1      3 / 6     the first MoE layer's output with the member and without, one text, exact: only the experts' arithmetic may differ
    serve      11 / 28    LLMVP on C: serve_cards.py's conversation; its long turn's tok/s, against 7.54 for the Q8_0 part (2026-12-23)

Registered 2026-12-23 21:30, before it ran: 19 slots fit and 20 do not; what layer 1's experts add differs by under 0.01 of its length at every
position (0.004 at most on gpt-oss-20b between two CPU kernels; two experts exchanged read 0.59 on OLMoE); the long turn 8.2 tok/s (7.6 to 9.0).
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np

import follow_cards as F
import rung4 as R
import serve_cards as V

VARIANT = "mimo-v2.6-pro-split-iq4xs-lean05"
ORIGINAL = "mimo-v2.6-pro-split-lean05"
#: of what the first MoE layer's experts add, at any position
LAYER1_OFF = 0.05
#: over 512 tokens, so that a prompt's waves of a full micro-batch are read
LONG_TEXT = " ".join([R.CODE] * 14)


class Cards(V.Cards):
    def refusals(self) -> None:
        """The two models' members and boot checks, crossed: the handshake must notice that the machines hold different models."""
        if self.held_member is not None:
            self.held_member.stop()
            self.held_member = None
        for config in (self.serves, ORIGINAL):
            other = ORIGINAL if config != ORIGINAL else self.serves
            self.hold(config)
            said = self.ask(config)
            self.check("refusals", f"{config}: its own member is accepted", said.returncode == 0, said.stdout.strip()[-200:])  # fmt: skip
            said = self.ask(other)
            text = (said.stdout + said.stderr).strip()
            self.check("refusals", f"a rig on {other} is refused by the member of {config}", said.returncode == 1 and "MODEL_FINGERPRINT" in text, text[-300:])  # fmt: skip
            self.held_member.stop()
            self.held_member = None

    def step_refusals(self) -> None:
        self.refusals()
        if any(f.get("pass") is False for f in self.results["refusals"]):
            raise R.Stop("refusals")
        self.hold(self.serves)  # for the steps after this one

    def hold(self, config: str) -> None:
        """The Mac's member with ``config``'s model and placement."""
        from core.config import load_named_config

        split = load_named_config(config).model.split
        self.a.placement, self.a.mac_model = split.placement, str(split.members[0].model)  # fmt: skip
        R.CONFIG = config
        self.start_member()

    def ask(self, config: str) -> subprocess.CompletedProcess:
        keep, R.CONFIG = R.CONFIG, config
        try:
            return self.split_check()
        finally:
            R.CONFIG = keep

    def run_args(self, tokens: int) -> tuple:
        m = self.config.model
        return ("--io-threads", str(m.moe_stream_io_threads), "--direct", "--special", "--ctx", str(m.n_ctx), "--ub", "512", "--predict", str(tokens))  # fmt: skip

    def step_slots(self) -> None:
        self.start_member()
        text = self.text("slots.text", R.TEMPLATE.format(LONG_TEXT))
        stated, fits = self.config.model.moe_stream_slots, None
        keep = self.a.slots
        try:
            for n in range(stated + 1, stated - 4, -1):
                self.start_member()  # ready again: a set that followed is read back first
                self.a.slots = n
                row = self.cuda(f"slots.{n}.0", *self.run_args(24), "--text", str(text), "--follow", env={**self.env, **F.LEAN}, split=True)  # fmt: skip
                self.reading("slots", f"{n} slots", {"end": row["end"], "tok/s": self.tps(row) if row["end"] == "complete" else None})  # fmt: skip
                self.settle()
                if row["end"] == "complete":
                    fits = n
                    said = (self.runs / f"slots.{n}.0.err").read_text(errors="replace")
                    self.must("slots", "the original's pack serves it", "experts packed (format 3)" in said and "reading the GGUF instead" not in said, [ln[-200:] for ln in said.splitlines() if "experts packed" in ln])  # fmt: skip
                    break
        finally:
            self.a.slots = keep
        self.must("slots", f"the config's {stated} slots fit", fits is not None and fits >= stated, f"{fits} is the most that ran; write it in the config" if fits != stated else f"{fits}, and not one more")  # fmt: skip

    def step_layer1(self) -> None:
        """Layer 1 is the first with experts, and its input is this machine's own work: with the member and without it only the experts'
        arithmetic can differ. What the experts add is the layer's output less what went in, so two runs without the member give both.
        """
        text = ("--text", str(self.text("layer1.text", R.TEMPLATE.format(R.CODE))))
        went, forced = {}, ()
        for name, dump in (("out", "l_out-1"), ("inp", "ffn_inp-1")):
            row = self.cuda(f"layer1.{name}.0", *self.run_args(64), *text, *forced, "--dump", dump, env=self.env)  # fmt: skip
            self.must("layer1", f"without the member, {dump}", row["end"] == "complete", row["end"])  # fmt: skip
            forced = ("--forced", str(self.runs / "layer1.out.0.ids"))
            self.settle()
        same = self.logits("layer1.out.0").tobytes() == self.logits("layer1.inp.0").tobytes()  # fmt: skip
        self.must("layer1", "looking changes nothing: both runs have the same logits", same, same)  # fmt: skip
        self.start_member()
        row = self.cuda("layer1.split.0", *self.run_args(64), *text, *forced, "--dump", "l_out-1", env=self.env, split=True)  # fmt: skip
        self.must("layer1", "with the member", self.whole(row), row["end"])
        for name in ("out", "inp", "split"):
            went[name] = np.fromfile(self.runs / f"layer1.{name}.0.dump", np.float32).reshape(63, -1)  # fmt: skip
        added = np.linalg.norm(went["out"] - went["inp"], axis=1)
        off = np.linalg.norm(went["split"] - went["out"], axis=1) / added
        asked = int((off > 0).sum())
        self.must("layer1", "the member's experts are this model's", asked > len(off) / 2 and off.max() < LAYER1_OFF, {
            "positions": len(off), "where it was asked": asked, "off by, of what the experts add: median": float(np.median(off)), "most": float(off.max()),
        })  # fmt: skip
        got = self.agreement("layer1.out", "layer1.split")
        self.reading("layer1", "the text's logits, split against alone", R.r3.brief(got))  # fmt: skip


def main() -> int:
    config = VARIANT
    if "--config" in sys.argv:
        i = sys.argv.index("--config")
        config = sys.argv[i + 1]
        del sys.argv[i : i + 2]
    R.CONFIG = Cards.serves = config
    if "refusals" in sys.argv:
        sys.argv[sys.argv.index("refusals")] = "prep"
        Cards.prep = Cards.refusals
    V.Cards = Cards
    R.STEPS |= {"refusals": (2, 5), "slots": (3, 7), "layer1": (3, 6)}
    if "--steps" not in sys.argv:
        sys.argv += ["--steps", "refusals,slots,layer1,serve"]
    return V.main()


if __name__ == "__main__":
    raise SystemExit(main())
