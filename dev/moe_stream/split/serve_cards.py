#!/usr/bin/env python3
"""The split through LLMVP: sessions, a rewind, and what health says of the set that follows, on mimo-v2.6-pro-split-lean05.

    serve_cards.py window --tag NAME --mac-sh SH [--steps serve]        the cards (rung4.py's guards and member)
    serve_cards.py rehearse --tree BUILT_TREE --model OLMOE.gguf --placement P.json     the same on this machine's CPU, a real split-member

    step     GPU minutes (expected / budget)
    serve      15 / 28

ONE SEAT, SO ONE SESSION AT A TIME. A session holds its seat until it ends, and a split serves one stream: a second session waits for the
first to end. So two sessions never take turns inside each other, and health's ``switches`` can only count a new session that finds the
Mac's experts moved. What is run, and what health must show after each:

    a   a session: a long coding turn (2,048 tokens), a short turn        starts +1; the second turn starts nothing and keeps the set
        the short turn taken back and sent again                          rewinds +1 at least, starts nothing
    b   asked for while a is open                                         it waits; a ends and it has the seat
        a long prompt, 512 tokens                                         starts +1, switches +1: the read-back runs beside the prompt
    c   right after b, a short prompt                                     starts +1, switches +1: here the decode waits for the read-back

Registered 2026-12-23 08:40, before it ran: the long turn 7.8 to 9.0 tok/s; the wait at b's first token under 1 s, at c's 1 to 7 s; no
timeout; one rewind for the one taken back. Between two turns of a session a rewind may be counted too, where LLMVP cuts the seat's
cells back to the turn's end: read, not judged.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import follow_cards as F
import rung4 as R

SERVED = "mimo-v2.6-pro-split-lean05"
FOLLOW = "every sequence tokens movedNow swaps commits starts switches rewinds waitMsTotal waitMsMax memberReadMs"
HEALTH = "{ health { status split { members { state requests timeouts nearDeadline } follow { " + FOLLOW + " } } } }"  # fmt: skip
TURN = (
    "query($r: SessionTurnRequest!) { sessionCompletion(request: $r) { text tokensGenerated generatedTokens promptTokens "
    "freshPrefillTokens prefillMs decodeMs sessionTurnId endReason historyReplayTokens } }"
)
LONG_PROMPT = (
    "Below is the log of a play test of a terminal inventory game. Read it and say which three problems a player would notice first, "
    "and why. "
    + " ".join(
        f"Step {i}: the player enters 'take {name} {n}', the game answers 'You now hold {n + i % 3} {name}', and the list shows {n}."
        for i, (name, n) in enumerate(
            [("copper", 3), ("rope", 1), ("lantern", 2), ("quartz", 7), ("flask", 4), ("map", 1), ("chisel", 2), ("salt", 9)] * 2
        )
    )
)  # fmt: skip


class Served:
    """The conversation with a server and its checks; ``w`` has graphql() and check()."""

    def __init__(self, w, long: int, middle: int, short: int) -> None:
        self.w, self.long, self.middle, self.short = w, long, middle, short

    def ask(self, query: str, variables: dict | None = None) -> dict:
        got = self.w.graphql(query, variables)
        if got.get("errors"):
            raise R.Stop(f"the server said: {json.dumps(got['errors'])[:600]}")
        return got["data"]

    def health(self) -> dict:
        split = self.ask(HEALTH)["health"]["split"]
        self.member = split["members"][0]
        return split["follow"]

    def start(self) -> str:
        return self.ask("mutation { startSession { sessionId } }")["startSession"]["sessionId"]  # fmt: skip

    def end(self, session: str) -> None:
        self.ask("mutation($s: String!) { endSession(sessionId: $s) }", {"s": session})

    def turn(self, session: str, prompt: str, tokens: int, effort: int) -> dict:
        r = {"sessionId": session, "prompt": prompt, "maxTokens": tokens, "temperature": 0.0, "effort": effort}  # fmt: skip
        got = self.ask(TURN, {"r": r})["sessionCompletion"]
        got["tok/s"] = round(1000 * got["generatedTokens"] / got["decodeMs"], 2) if got["decodeMs"] else None  # fmt: skip
        got.pop("text")
        return got

    def step(self, name: str, before: dict, turn: dict, **wants) -> dict:
        """The counters after a turn against what should have happened: field -> the least and the most it may have grown."""
        now = self.health()
        grew = {k: round(now[k] - before[k], 1) for k in now if k not in ("every", "sequence")}  # fmt: skip
        off = {k: grew[k] for k, (low, high) in wants.items() if not low <= grew[k] <= high}  # fmt: skip
        ok = not off and self.member["state"] == "ready" and self.member["timeouts"] == 0  # fmt: skip
        self.w.check("serve", name, ok, {"turn": turn, "health": now, "grew": grew, "not as expected": off})  # fmt: skip
        return now

    def run(self) -> None:
        none = (0, 0)
        h = self.health()
        a = self.start()
        t = self.turn(a, F.TURN, self.long, 100)
        self.w.reading("serve", "a long turn through LLMVP", f"{t['tok/s']} tok/s over {t['generatedTokens']} tokens")  # fmt: skip
        h = self.step("a new session's first turn", h, t, starts=(1, 1), swaps=(1, 1e9), rewinds=none)  # fmt: skip
        t = self.turn(a, "Now list only the names of the tests, one a line.", self.short, 0)  # fmt: skip
        held = h["movedNow"]
        h = self.step("its second turn keeps the set", h, t, starts=none)
        self.w.check("serve", "the set was not put back between the turns", h["movedNow"] > held / 2, {"before": held, "after": h["movedNow"]})  # fmt: skip
        got = self.ask("mutation($s: String!, $t: Int!) { rewindSessionTurn(sessionId: $s, turnId: $t) { ok reason turnCount } }", {"s": a, "t": t["sessionTurnId"]})["rewindSessionTurn"]  # fmt: skip
        self.w.check("serve", "a turn is taken back", got["ok"], got)
        t = self.turn(a, "Now list only the names of the tests, in one line.", self.short, 0)  # fmt: skip
        h = self.step("the turn after a rewind", h, t, starts=none, rewinds=(1, 1e9))

        other: list = []
        waiter = threading.Thread(target=lambda: other.append(self.start()), daemon=True)  # fmt: skip
        waiter.start()
        time.sleep(3)
        waits = waiter.is_alive() and not other
        self.end(a)
        waiter.join(60)
        self.w.check("serve", "a second session waits for the first to end, then has the seat", waits and len(other) == 1, {"waited": waits, "got it": len(other)})  # fmt: skip
        b = other[0]
        t = self.turn(b, LONG_PROMPT, self.middle, 0)
        h = self.step("a new session with a long prompt", h, t, starts=(1, 1), switches=(1, 1), waitMsTotal=(0, 1000 + 1e9 * self.w.slow_prompt))  # fmt: skip
        self.end(b)
        c = self.start()
        t = self.turn(c, "What is calcite?", self.short, 0)
        self.step("a new session with a short prompt, right after", h, t, starts=(1, 1), switches=(1, 1), waitMsTotal=(0, 8000))  # fmt: skip
        self.end(c)


class Cards(F.Cards):
    slow_prompt = False
    serves = SERVED

    def step_serve(self) -> None:
        from onboarding._gate import worker_env

        self.start_member()
        with self.served(self.serves, worker_env(), "serve.server.log") as boot_s:
            self.reading("serve", "boot", f"{boot_s} s")
            Served(self, 2048, 512, 160).run()
        bad = [f["check"] for f in self.results.get("serve", []) if f.get("pass") is False]  # fmt: skip
        if bad:
            raise R.Stop(f"serve: {', '.join(bad)}")


class Rehearsal(R.Window):
    """The same conversation with OLMoE on this machine's CPU: a real split-member, the same bundle with its cards hidden."""

    slow_prompt = True  # a CPU reads the long prompt in a moment: the read-back is not hidden

    def __init__(self, a) -> None:
        self.a, self.out = a, a.out
        self.runs = a.out / "rehearse"
        self.runs.mkdir(parents=True, exist_ok=True)
        self.results, self.failed = {}, []
        self.deadline = time.time() + 1500
        self.held_member = None

    def go(self) -> int:
        port = 47717
        cfg, persona = self.runs / "olmoe-split-lean05.yaml", self.runs / "persona.md"
        persona.write_text("You answer briefly.\n")
        cfg.write_text(f"""extends: {SERVED}
cache_strategy: batched
model:
  swa_full: true
  name: olmoe-split-lean05
  family: chatml
  path: {self.a.model}
  n_ctx: 4096
  model_max_context: 4096
  n_gpu_layers: 0
  split_mode: none
  tensor_split: null
  flash_attn_type: "off"
  moe_stream_slots: 24
  moe_stream_direct: false
  moe_stream_split_listen: "127.0.0.1:{port}"
  moe_stream_split_members: ["127.0.0.1"]
  moe_stream_split_member_models: [{self.a.model}]
  moe_stream_split_placement: {self.a.placement}
  thinking_available: false
  thinking: "off"
  ouro_env: {{LLAMA_MOE_STREAM_RAM_CACHE_GB: "2", LLAMA_MOE_STREAM_PREFETCH: "2", LLAMA_MOE_STREAM_UPLOAD_AHEAD: "1"}}
prompt:
  persona_file: {persona}
knowledge:
  tokens_bin: {self.runs}/olmoe.tokens.bin
""")
        bins = self.a.tree / "build-cpu/bin"
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
        with (self.runs / "member.log").open("w") as log:
            member = subprocess.Popen(
                [str(bins / "split-member"), "--model", str(self.a.model), "--placement", str(self.a.placement), "--rig", f"127.0.0.1:{port}",
                 "--address", "127.0.0.1", "--refuse-if-port", "0", "--margin-mib", "0", "--device", "CPU"],
                env={**env, "LD_LIBRARY_PATH": str(bins)}, stdout=log, stderr=subprocess.STDOUT,
            )  # fmt: skip
            try:
                with self.served(str(cfg), env, "serve.server.log") as boot_s:
                    self.reading("serve", "boot", f"{boot_s} s")
                    Served(self, 400, 200, 40).run()
            finally:
                member.terminate()
                member.wait(30)
                (self.runs / "results.json").write_text(json.dumps(self.results, indent=1, default=float))  # fmt: skip
        print("FAILED: " + "; ".join(self.failed) if self.failed else "all passed")
        return 1 if self.failed else 0


def main() -> int:
    if sys.argv[1:2] == ["rehearse"]:
        ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
        ap.add_argument("what")
        for k in ("--tree", "--model", "--placement", "--out"):
            ap.add_argument(k, type=Path, required=True)
        return Rehearsal(ap.parse_args()).go()
    F.Cards = Cards
    R.STEPS["serve"] = (15, 28)
    if "--steps" not in sys.argv:
        sys.argv += ["--steps", "serve"]
    return F.main()


if __name__ == "__main__":
    raise SystemExit(main())
