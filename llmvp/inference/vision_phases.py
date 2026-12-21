"""Where batched vision requests spend their time (2026-10-06).

Muse's four vision streams averaged 2.7 DECODING over 66 h while the lanes
kept five rounds live 77 % of the time. The missing streams were inside the
batched path but not decoding: a table read waited a median 22 s (p95 159 s)
between entering the stream semaphore and its first decode step, and the
server could not say where -- the engine seats it shares with text, the one
encoder lease, the encode, or the embedding install.

This tracker answers that. Every request moves through the PHASES in order;
`live` counts the requests in each phase now and `seconds` integrates those
counts over time, so the average number of requests in a phase over ANY
window is d(seconds)/d(wall time) -- exact, not sampled. The capacity
GraphQL type carries the primary's, and the mission's lane report prints the
averages over each interval.

One record per loaded model (the backend's ``vision_phases``), since
2026-12-21: a hot secondary serves batched vision on its own engine, and one
process-wide record would have counted its requests as the primary's.
"""

from __future__ import annotations

import threading
import time
from typing import Callable, Dict, Optional

#: In order: the stream semaphore (vision_batched_max_streams), a batched
#: engine seat (shared with text), the encoder lease, tokenize + encode +
#: embedding install, then generation (engine admission included).
PHASES = ("sem_wait", "seat_wait", "encoder_wait", "install", "decode")


class VisionPhases:
    """One model's live counts and integrated seconds per phase."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._live: Dict[str, int] = dict.fromkeys(PHASES, 0)
        self._seconds: Dict[str, float] = dict.fromkeys(PHASES, 0.0)
        self._t = clock()
        self.requests = 0

    def _advance(self, now: float) -> None:
        dt = now - self._t
        if dt > 0:
            for phase, n in self._live.items():
                if n:
                    self._seconds[phase] += n * dt
        self._t = now

    def enter(self, phase: str) -> float:
        with self._lock:
            now = self._clock()
            self._advance(now)
            self._live[phase] += 1
        return now

    def leave(self, phase: str, since: float) -> float:
        """Close one request's stay in `phase`; returns its duration."""
        with self._lock:
            now = self._clock()
            self._advance(now)
            self._live[phase] = max(0, self._live[phase] - 1)
        return now - since

    def served(self) -> None:
        with self._lock:
            self.requests += 1

    def snapshot(self) -> dict:
        with self._lock:
            self._advance(self._clock())
            return {
                "live": dict(self._live),
                "seconds": dict(self._seconds),
                "requests": self.requests,
            }


class RequestPhases:
    """One request's walk through the phases of ``tracker`` (the serving
    model's record). `begin` closes the open phase and opens the next; `end`
    closes it. Call `end` on EVERY exit path (a finally) so a cancelled or
    failed request never leaves a live count."""

    def __init__(self, tracker: VisionPhases) -> None:
        self._tracker = tracker
        self.durations: Dict[str, float] = {}
        self._open: Optional[str] = None
        self._since = 0.0

    def begin(self, phase: str) -> None:
        self.end()
        self._since = self._tracker.enter(phase)
        self._open = phase

    def end(self) -> None:
        if self._open is not None:
            dt = self._tracker.leave(self._open, self._since)
            self.durations[self._open] = self.durations.get(self._open, 0.0) + dt
            self._open = None

    def summary(self) -> str:
        return " ".join(
            f"{p.replace('_wait', '')} {self.durations.get(p, 0.0):.1f}s"
            for p in PHASES
        )
