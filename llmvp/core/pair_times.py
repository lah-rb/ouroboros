#!/usr/bin/env python3
"""
One log line for each question and its answer (a chat pair)

What the line says, all of it on the server's own clock and counted from the
moment the question reached the completion it was put to:

  seat_wait    how long the pair waited for a seat, summed
               when it took one more than once;
  first_token  until the model wrote its first token, reasoning included;
  first_text   until the first of the ANSWER was handed on for the asker. With
               a model that reasons first this, not first_token, is the wait a
               reader feels. "-" when there was no text;
  generated    tokens the model wrote for the pair, over every generation it
               took (the rounds of a tool loop, a second try). "~" before the
               number when a backend kept no count and it is an estimate;
  speed        those tokens over the time spent writing them (each generation
               from its first token to its end): the pace ONE asker saw, not
               the server's throughput;
  seats_busy   seats held by a request when the pair got its own, itself
               included, over the seats there are; then the fewest and the
               most seen at the end of each of its generations. "?" for a
               backend that keeps no such count;
  total        until the answer was complete, or the pair ended without one.

The outcome is one of: answered, empty (it ended with no text), failed, and
"asker left" (the asker stopped listening before the end).

The id is eight hex digits of the prompt's SHA-1. A caller that knows what it
asked can find its line; the question itself is not put in this log.

Who writes the line: whoever made the PairTimes. core/inference.py makes one
for a completion that is called directly. A caller that puts one question to
several completions (api/public_face.py asks again after an empty answer)
makes its own, hands it to each of them, and writes one line for them all.

Covered: run_completion, stream_completion, run_raw_completion,
run_chat_completion (its id hashes the last message's text), run_tool_completion
and stream_tool_completion. Sessions and vision keep their own accounting. Time spent waiting for room in the KV pool AFTER a seat was taken
is not told apart: it is part of first_token.

The stages. Whoever keeps the times may also LISTEN to the pair (listen): it
is then told, as they happen, of the stages that pass with no text to show
for them, so that it can tell the asker what is going on (api/public_face.py
sends a streaming asker a notice). The stages:

  "asking"   a seat is asked for. ``outlook``: why it will not be handed out
             at once, "full" (every seat is held) or "warming" (the backend
             is starting, scaling or refreshing its context); None when one
             is free.
  "seated"   the seat is taken (with every seat_taken).
  "tool"     the model called a tool, which runs now. ``tool``: its name;
             ``notice``: what the tool says it is doing, "" when it says
             nothing (tools/registry.py, Tool.notice).

Nothing is told when nobody listens, and a listener that fails is not the
answer's concern.
"""

import hashlib
import logging
import re
import time
from typing import Any, Callable, Optional

log = logging.getLogger("llm-mvp")

#: The line, for whoever reads the log back (parse_line).
_LINE_RE = re.compile(
    r"💬 Chat pair (?P<id>[0-9a-f]{8}) \[(?P<mode>[^\]]*)\] (?P<outcome>[a-z ]+): "
    r"seat_wait=(?P<seat_wait>[0-9.]+)s, first_token=(?P<first_token>[0-9.]+|-)s?, "
    r"first_text=(?P<first_text>[0-9.]+|-)s?, generated=(?P<estimated>~?)"
    r"(?P<tokens>\d+) tok, speed=(?P<speed>[0-9.]+) tok/s, "
    r"seats_busy=(?P<seats>\?|\d+/\d+ \(\d+-\d+\)), "
    r"generations=(?P<generations>\d+), tries=(?P<tries>\d+), "
    r"total=(?P<total>[0-9.]+)s"
)


def pair_id(prompt: str) -> str:
    """The id a pair's line carries: eight hex digits of the prompt's SHA-1."""
    return hashlib.sha1(prompt.encode("utf-8", "replace")).hexdigest()[:8]


class PairTimes:
    """What one question and its answer cost in time. Every method is safe to
    call at any point and none of them can fail the answer."""

    def __init__(
        self, prompt: str, mode: str, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._clock = clock
        self._asked = clock()
        self._logged = False
        self.id = pair_id(prompt)
        self.mode = mode
        self.tries = 1
        self.seat_wait = 0.0
        self.first_token: Optional[float] = None
        self.first_text: Optional[float] = None
        self.tokens = 0
        self.estimated = False
        self.writing = 0.0
        self.generations = 0
        self.seats_total: Optional[int] = None
        self.seats_first: Optional[int] = None
        self.seats_low: Optional[int] = None
        self.seats_high: Optional[int] = None
        self.total: Optional[float] = None
        self.outcome = ""
        self._listener: Optional[Callable[..., None]] = None

    def _since_asked(self, ago: float = 0.0) -> float:
        return max(0.0, self._clock() - self._asked - max(0.0, ago))

    def listen(self, listener: Optional[Callable[..., None]]) -> None:
        """Have ``listener(stage, **detail)`` called at each stage the pair
        reaches (see the top of this module); None stops it."""
        self._listener = listener

    def stage(self, name: str, /, **detail: Any) -> None:
        """The pair has reached stage ``name``: tell the listener, if any."""
        if self._listener is None:
            return
        try:
            self._listener(name, **detail)
        except Exception:  # noqa: BLE001 — a word lost is not an answer lost
            log.debug("pair %s: listener failed at %s", self.id, name, exc_info=True)

    def seat_taken(self, backend: Any, waited: float) -> None:
        """The pair has a seat, after ``waited`` seconds for it."""
        self.seat_wait += max(0.0, waited)
        self.seats(backend)
        self.stage("seated")

    def seats(self, backend: Any) -> None:
        """Note how many seats are held just now."""
        try:
            busy, total = backend.seats_in_use()
            busy, total = int(busy), int(total)
        except Exception:  # noqa: BLE001 — a backend with no count, or no word
            return
        self.seats_total = total
        if self.seats_first is None:
            self.seats_first = self.seats_low = self.seats_high = busy
            return
        self.seats_low = min(self.seats_low, busy)
        self.seats_high = max(self.seats_high, busy)

    def token(self, ago: float = 0.0) -> None:
        """The model wrote a token (``ago`` seconds ago). The first one counts."""
        if self.first_token is None:
            self.first_token = self._since_asked(ago)

    def text(self) -> None:
        """Some of the answer was handed on for the asker. The first counts."""
        if self.first_text is None:
            self.first_text = self._since_asked()

    def generation(self, tokens: int, seconds: float, estimated: bool = False) -> None:
        """One generation is over: ``tokens`` written in ``seconds`` of writing."""
        self.generations += 1
        self.tokens += max(0, int(tokens))
        self.writing += max(0.0, seconds)
        self.estimated = self.estimated or estimated

    @property
    def speed(self) -> float:
        return self.tokens / self.writing if self.writing > 0 else 0.0

    def log(self, outcome: str = "") -> None:
        """Write the pair's line, once: later calls do nothing. With no
        ``outcome`` it is "answered", or "empty" when no text was handed on."""
        if self._logged:
            return
        self._logged = True
        self.total = self._since_asked()
        self.outcome = outcome or (
            "answered" if self.first_text is not None else "empty"
        )
        try:
            log.info("%s", self.line())
        except Exception:  # noqa: BLE001 — a line lost is not an answer lost
            pass

    def line(self) -> str:
        def seconds(value: Optional[float]) -> str:
            return "-" if value is None else f"{value:.2f}s"

        seats = "?"
        if self.seats_first is not None:
            seats = (
                f"{self.seats_first}/{self.seats_total} "
                f"({self.seats_low}-{self.seats_high})"
            )
        return (
            f"💬 Chat pair {self.id} [{self.mode}] {self.outcome}: "
            f"seat_wait={self.seat_wait:.2f}s, "
            f"first_token={seconds(self.first_token)}, "
            f"first_text={seconds(self.first_text)}, "
            f"generated={'~' if self.estimated else ''}{self.tokens} tok, "
            f"speed={self.speed:.1f} tok/s, seats_busy={seats}, "
            f"generations={self.generations}, tries={self.tries}, "
            f"total={seconds(self.total)}"
        )


def parse_line(line: str) -> Optional[dict]:
    """A pair's line read back as its facts, or None for any other line."""
    m = _LINE_RE.search(line)
    if m is None:
        return None

    def seconds(key: str) -> Optional[float]:
        return None if m[key] == "-" else float(m[key])

    facts = {
        "id": m["id"],
        "mode": m["mode"],
        "outcome": m["outcome"],
        "seat_wait": seconds("seat_wait"),
        "first_token": seconds("first_token"),
        "first_text": seconds("first_text"),
        "tokens": int(m["tokens"]),
        "tokens_estimated": bool(m["estimated"]),
        "tokens_per_second": float(m["speed"]),
        "generations": int(m["generations"]),
        "tries": int(m["tries"]),
        "total": seconds("total"),
    }
    seats = re.fullmatch(r"(\d+)/(\d+) \((\d+)-(\d+)\)", m["seats"])
    if seats:
        first, total, low, high = (int(g) for g in seats.groups())
        facts.update(
            seats_busy=first, seats_total=total, seats_low=low, seats_high=high
        )
    return facts
