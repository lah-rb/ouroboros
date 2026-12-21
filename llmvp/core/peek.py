"""Live text of in-flight generations: the peek registry (2026-12-02).

Nothing showed what a long turn was producing until it ended. Health reports
counts only, and the ``thinking`` query was filled only at completion and held
one shared slot (so under batched concurrency it blended streams). A
Qwen3-Next paragraph orbit and a MiMo build turn reasoning 25k tokens were
both opaque while they ran (operator, 2026-12-02: "How difficult would it be
to add a peek ... that returns the generation up to the point of request for
thinking and response blocks").

Both decode paths register the raw text here as it streams, keyed by the
caller's request id: the batched relay (``_batched_stream``), which carries
completions, streams, session turns and vision answers, and the private
generation loop (``generate_stream_sync``; the private vision path's until it
went on 2026-12-21). ``view`` splits a snapshot into
thinking and answer with the same FSM labeller the completion path runs at the
end of a turn.

Cost on the decode path: one list append per emitted piece, under a lock. The
registry keeps the in-flight entries and the last ``RECENT`` finished ones, so
a turn can still be read just after it ends.
"""

from __future__ import annotations

import collections
import itertools
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

log = logging.getLogger("llm-mvp")

RECENT = 8

GENERATING = "generating"
COMPLETED = "completed"
CANCELLED = "cancelled"
FAILED = "failed"


@dataclass
class LiveGeneration:
    """One generation's raw text, as emitted so far."""

    key: str  # the request id, or "anon-<n>" when the caller sent none
    request_id: str
    family: str
    # Whether the generation prompt ended with the think opener; None = let
    # the FSM infer it (session turns: the session layer holds the flag).
    prefilled_think: Optional[bool]
    started: float  # time.monotonic()
    parts: list = field(default_factory=list)
    state: str = GENERATING
    finished: Optional[float] = None


class PeekRegistry:
    """In-flight generations plus the last few finished ones. Thread-safe:
    the private generation loop appends from a worker thread, the batched
    path from the event loop."""

    def __init__(self, recent: int = RECENT) -> None:
        self._lock = threading.Lock()
        self._active: dict = {}
        self._recent: collections.deque = collections.deque(maxlen=recent)
        self._seq = itertools.count(1)

    def open(
        self,
        request_id: str = "",
        *,
        family: str = "",
        prefilled_think: Optional[bool] = None,
    ) -> LiveGeneration:
        rid = str(request_id or "")
        with self._lock:
            key = rid or f"anon-{next(self._seq)}"
            if key in self._active:
                # The same id twice in flight (a retry racing its original):
                # both stay visible rather than one hiding the other.
                key = f"{key}#{next(self._seq)}"
            live = LiveGeneration(
                key=key,
                request_id=rid,
                family=str(family or ""),
                prefilled_think=prefilled_think,
                started=time.monotonic(),
            )
            self._active[key] = live
            return live

    def append(self, live: Optional[LiveGeneration], text: str) -> None:
        if live is None or not text:
            return
        with self._lock:
            live.parts.append(text)

    def close(self, live: Optional[LiveGeneration], state: str = COMPLETED) -> None:
        if live is None:
            return
        with self._lock:
            if self._active.get(live.key) is not live:
                return  # already closed
            del self._active[live.key]
            live.state = state
            live.finished = time.monotonic()
            self._recent.append(live)

    def snapshot(
        self, request_id: Optional[str] = None, include_recent: bool = False
    ) -> list:
        """``(entry, text, state, elapsed_s)`` tuples, copied under the lock.

        With ``request_id``: the entries whose request id (or key) matches,
        in flight first, then finished, newest first. Without: everything in
        flight (oldest first), then the finished ones newest first when
        ``include_recent``.
        """
        now = time.monotonic()
        with self._lock:
            active = sorted(self._active.values(), key=lambda e: e.started)
            recent = list(reversed(self._recent))
            if request_id:
                rid = str(request_id)
                pool = [e for e in active + recent if rid in (e.request_id, e.key)]
            else:
                pool = active + (recent if include_recent else [])
            return [
                (
                    e,
                    "".join(e.parts),
                    e.state,
                    (e.finished if e.finished is not None else now) - e.started,
                )
                for e in pool
            ]

    def clear(self) -> None:
        """Forget everything (tests; a model swap may call it too)."""
        with self._lock:
            self._active.clear()
            self._recent.clear()


_registry = PeekRegistry()


def get_registry() -> PeekRegistry:
    return _registry


def split(text: str, family: str, prefilled_think: Optional[bool] = None) -> tuple:
    """``(thinking, answer, now)`` for raw model output, possibly partial.

    The completion path's FSM labeller (``core.fsm_labeller``), so a finished
    turn splits exactly as its response did. ``now`` is the phase of the last
    labelled text: "thinking", "answer", "none" (only delimiters so far), or
    "unsplit" when the labeller failed and ``answer`` carries the raw text.
    A family with no delimiter pattern has no thinking: all of it is answer.
    """
    if not text:
        return "", "", "none"
    try:
        from formats.registry import get_renderer

        delim = get_renderer(family).delimiter_pattern() if family else ""
    except Exception:  # noqa: BLE001 — an unknown family has no split
        delim = ""
    if not delim:
        return "", text.strip(), "answer" if text.strip() else "none"
    try:
        from core.fsm_labeller import featurize, label_atoms

        labelled = label_atoms(
            featurize(text, family=family),
            family=family,
            prefilled_think=prefilled_think,
        )
    except Exception as exc:  # noqa: BLE001 — a peek must never raise
        log.debug("peek: FSM split failed (%s); returning raw text", exc)
        return "", text, "unsplit"
    thinking = "".join(t for t, lbl in labelled if lbl == "T").strip()
    answer = "".join(t for t, lbl in labelled if lbl == "C").strip()
    now = "none"
    for t, lbl in reversed(labelled):
        if lbl in ("T", "C") and t.strip():
            now = "thinking" if lbl == "T" else "answer"
            break
    return thinking, answer, now


def view(
    request_id: Optional[str] = None,
    *,
    tail: Optional[int] = None,
    include_recent: bool = False,
) -> list:
    """The peek query's rows: one dict per matching generation, split.

    ``tail`` keeps only the last ``tail`` characters of thinking and answer
    (the ``*_chars`` fields still give the full lengths).
    """

    def _tail(s: str) -> str:
        if tail is None or int(tail) < 0:
            return s
        return s[-int(tail) :] if int(tail) else ""

    rows = []
    for e, text, state, elapsed in _registry.snapshot(request_id, include_recent):
        thinking, answer, now = split(text, e.family, e.prefilled_think)
        rows.append(
            {
                "request_id": e.request_id,
                "key": e.key,
                "state": state,
                "elapsed_seconds": round(elapsed, 2),
                "now": now,
                "thinking": _tail(thinking),
                "answer": _tail(answer),
                "thinking_chars": len(thinking),
                "answer_chars": len(answer),
                "raw_chars": len(text),
            }
        )
    return rows
