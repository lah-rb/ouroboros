"""Does this work fit right now? — an OPTIMIZER, never a guarantee.

THE SAFETY ARGUMENT, first, because everything else follows from it.

LLMVP's own admission control is the correctness backstop. `_size_against_pool`
admits at full budget, shrinks to fit above a floor, queues below it, and
fails only what can never fit. That logic runs on the server, holds the
authoritative numbers, and cannot be raced. This module exists purely to
stop us SENDING work that will queue — nothing here is load-bearing for
correctness, and any future change that makes this model authoritative
about remote state is a bug, not an optimization.

That asymmetry is what makes the reservation scheme safe. Holding a
reservation too long makes us conservative: we under-dispatch and lose
throughput. Dropping one too early makes us over-dispatch — and the
server absorbs it by shrinking or queueing. One error costs speed, the
other costs nothing but a queued request. So every ambiguous case here
resolves toward holding on.

THE RACE, precisely. We dispatch at t0 against snapshot seq=k. The server
admits at t1 and publishes seq=k+1 at t2. Between t0 and t2 the snapshot
under-reports our own draw, so a second dispatch in that window would
spend the same cells twice. Reservations cover exactly that gap.

Reservations retire on whichever comes first:
  * the request finishes (the common case, and exact);
  * a snapshot arrives with seq > issued_against + 1, meaning a full
    publish cycle has elapsed SINCE the dispatch, so the admit is
    necessarily reflected in what we are now reading;
  * a wall-clock settle timeout, which catches a request that died
    without telling us.

Note what is deliberately absent: matching reservations to individual
server streams. The snapshot carries no request id, and adding one would
couple this client to the server's internals — the coupling the whole
capacity design exists to avoid.

TWO LIMITS, NOT ONE. Seats are concurrency; cells are context. Free KV
does not manufacture a seat, and a free seat does not make a large prompt
fit. Work needs both, and the two exhaust independently.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Dict

logger = logging.getLogger(__name__)

# What a lane may run when we have NO capacity signal at all. One: the
# behaviour the system had before any of this existed, so the worst case
# of the whole capacity stack is "no faster than before".
DEGRADED_WIDTH = 1


@dataclass
class Reservation:
    token: str
    lane: str
    seats: int
    est_kv: int
    issued_at: float
    issued_against_seq: int


@dataclass
class Verdict:
    """Why admission was refused, in words a log can use."""

    admitted: bool
    reason: str = ""
    free_cells: int = 0
    free_seats: int = 0


class CapacityModel:
    """Local view of remote capacity, minus what we have already spent."""

    def __init__(self, feed=None, policy: str = "full") -> None:
        self._feed = feed
        #: "full" -- today's checks (serving, fatal, queue depth, seats,
        #: cells); "liveness" -- refuse only when the host is unreachable,
        #: not serving, or fatal (symmetric lanes P3: a remote host whose
        #: capacity numbers are not yet trusted -- the Mac's unified pool
        #: reports the POOL, not the seat).
        self.policy = policy
        self._pending: Dict[str, Reservation] = {}
        self._counter = 0
        self._reservation_settle_s = 30.0
        # Floor under the seq-based release: no reservation clears until
        # at least this long after dispatch, because `seq` is moved by
        # every seat and can advance in milliseconds (measured min gap
        # 46 ms). Sized above a dispatch -> admit round trip.
        self._min_settle_s = 5.0
        self._now = time.monotonic  # seam for tests
        # Secondaries the gate has refused as unloaded on purpose and logged
        # (once each, until it sees them otherwise).
        self._told_unloaded: set[str] = set()

    # -- accounting ------------------------------------------------------

    def _reap(self, seq: int) -> None:
        """Drop reservations the server has certainly accounted for.

        THE SEQ RULE NEEDS A FLOOR, and the reason is measured. The rule
        reads "a publish cycle has elapsed since we dispatched, so our
        admit is in the numbers" — which silently assumes OUR dispatch is
        what moved `seq`. It is not: every seat's admits and retires move
        it. Observed beside the live mission, consecutive publishes came
        as little as 46 ms apart, so under any burst a reservation could
        clear seq+1 long before our own request reached the engine, and
        the model would hand the same cells out twice at exactly the
        moment the pool was busiest.

        So a seq-based release also has to be older than the dispatch ->
        admit round trip. Completion (the exact signal, and the common
        case) still releases immediately; the timeout still catches a
        request that died silently.
        """
        now = self._now()
        for token, r in list(self._pending.items()):
            age = now - r.issued_at
            settled_by_seq = (
                seq > r.issued_against_seq + 1 and age >= self._min_settle_s
            )
            settled_by_time = age > self._reservation_settle_s
            if settled_by_seq or settled_by_time:
                del self._pending[token]

    def effective(self) -> tuple[int, int]:
        """(free_cells, free_seats) after subtracting our own in-flight."""
        snap = self._feed.snapshot() if self._feed else None
        if snap is None:
            return (0, 0)
        self._reap(snap.seq)
        held_kv = sum(r.est_kv for r in self._pending.values())
        held_seats = sum(r.seats for r in self._pending.values())
        return (
            max(0, snap.free_cells - held_kv),
            max(0, snap.seats_free - held_seats),
        )

    # -- the gate --------------------------------------------------------

    def admit(
        self, lane: str, est_kv: int, seats: int = 1, served_by: str = ""
    ) -> Verdict:
        """May this unit of work start now? ``served_by``: the hot secondary
        that serves it (Lane.served_by), whose own capacity decides; "" for
        the primary."""
        if served_by:
            return self._admit_served_by(served_by, est_kv, seats)
        if self.policy == "liveness":
            return self._admit_liveness()
        snap = self._feed.snapshot() if self._feed else None

        if snap is None:
            return self._no_signal()

        # A PARKED ENGINE STILL SHOWS FREE CELLS. Dispatching into a
        # context rebuild is the bug `serving` exists to prevent.
        if not snap.serving:
            return Verdict(False, "server not serving (paused or rebuilding)")
        if snap.engine_fatal:
            return Verdict(False, f"engine fatal: {snap.engine_fatal[:60]}")

        free_cells, free_seats = self.effective()

        # WAITING > 0 MEANS STOP, not "try harder". The server's queue is
        # head-blocking by design, so adding load behind a queued request
        # only lengthens its wait.
        if snap.waiting > 0:
            return Verdict(
                False, f"server queue depth {snap.waiting}", free_cells, free_seats
            )

        # SEATS ARE THE TEXT POOL'S limit, and only work that runs there
        # may be refused for want of one. `seats=0` means "served by
        # something else" — paddle on its own device, muse's separate
        # vision contexts — and gating those on the text pool starves a
        # whole GPU on the other one's contention. Observed live: "ocr: no
        # free seat" refusing paddle work while paddle was idle.
        if seats and free_seats < seats:
            return Verdict(
                False, f"no free seat ({free_seats} free)", free_cells, free_seats
            )

        # Legacy snapshots know seats but not cells; admit on seats alone
        # rather than reading an unknown 0 as "full".
        # WORK THAT OPENS NO TEXT STREAM IS NOT BOUND BY THE TEXT POOL.
        # `est_kv == 0 and seats == 0` says this unit is served elsewhere
        # entirely — paddle OCR is a subprocess against its own resident
        # model, figure reads run on separate vision contexts. Neither
        # allocates a cell in the batched text cell, so charging them
        # min_admit_budget refuses them exactly when muse is busy. This is
        # the same mistake as gating them on seats, surviving one check
        # further down: observed live as "ocr: needs 512 cells, 0 free"
        # while paddle had capacity to spare.
        if snap.knows_kv and (est_kv or seats):
            needed = est_kv + snap.min_admit_budget
            if free_cells < needed:
                return Verdict(
                    False,
                    f"needs {needed} cells, {free_cells} free",
                    free_cells,
                    free_seats,
                )

        return Verdict(True, "fits", free_cells, free_seats)

    def _admit_served_by(self, model: str, est_kv: int, seats: int) -> Verdict:
        """A unit a hot SECONDARY serves (OCR on paddle beside muse), gated on
        that model's own state: its residentCapacity entry, polled by the
        feed. Until 2026-12-21 such a lane read the PRIMARY's serving, fatal
        and queue state: paddle work was refused while muse's queue was deep
        and paddle idle, and admitted while paddle itself was parked.

        Only work that opens no text stream is gated this way (it takes no
        text seat and no cells of the primary's pool, and the secondary's are
        not accounted here): a lane declaring seats or cells is a fault.

        The secondary unloaded on purpose (health.unloadedModels): refused,
        with what resumes it, and logged once (2026-12-22: it was admitted as
        "not hot", and its work loaded it back). Not hot otherwise in a fresh
        reading: admitted, its work loads it (the OCR tool's preflight, cold
        after a restart); no fresh reading yet: admitted on a live link, as the
        server is the backstop; the link down: refused."""
        if seats or est_kv:
            raise ValueError(
                f"a lane served by {model!r} declares {seats} text seat(s) and "
                f"{est_kv} cells: only work that opens no text stream is gated "
                "on a secondary's capacity"
            )
        feed = self._feed
        if feed is None:
            return self._no_signal()
        feed.want_resident(model)
        if feed.link_state() == "down":
            return Verdict(False, "host unreachable")
        if not feed.residents_known():
            return Verdict(True, f"no reading of {model} yet")
        if feed.unloaded_on_purpose(model):
            from agent.paths import pdf_extract_lib

            reason = str(pdf_extract_lib("llmvp_wire").UnloadedOnPurpose(model))
            if model not in self._told_unloaded:
                self._told_unloaded.add(model)
                logger.warning("capacity gate: %s", reason)
            return Verdict(False, reason)
        self._told_unloaded.discard(model)
        snap = feed.resident_snapshot(model)
        if snap is None:
            return Verdict(True, f"{model} not hot (its work loads it)")
        if not snap.serving:
            return Verdict(False, f"{model} not serving (paused or rebuilding)")
        if snap.engine_fatal:
            return Verdict(False, f"{model} engine fatal: {snap.engine_fatal[:60]}")
        if snap.waiting > 0:
            return Verdict(False, f"{model} queue depth {snap.waiting}")
        return Verdict(True, f"fits ({model})")

    def _no_signal(self) -> Verdict:
        """No capacity signal at all — the caller's own conservative default
        governs, and it is the pre-capacity behaviour rather than a stall."""
        inflight = len(self._pending)
        if inflight >= DEGRADED_WIDTH:
            return Verdict(False, "no capacity signal (degraded to width 1)")
        return Verdict(True, "degraded")

    def _admit_liveness(self) -> Verdict:
        feed = self._feed
        state = (
            feed.link_state()
            if feed is not None and hasattr(feed, "link_state")
            else "unknown"
        )
        if state == "down":
            return Verdict(False, "host unreachable")
        snap = feed.snapshot() if feed is not None else None
        if snap is not None:
            if not snap.serving:
                return Verdict(False, "server not serving (paused or rebuilding)")
            if snap.engine_fatal:
                return Verdict(False, f"engine fatal: {snap.engine_fatal[:60]}")
        return Verdict(True, f"liveness ({state})")

    def reserve(self, lane: str, est_kv: int, seats: int = 1) -> str:
        """Record what we are about to spend, before the server sees it."""
        snap = self._feed.snapshot() if self._feed else None
        self._counter += 1
        token = f"{lane}-{self._counter}"
        self._pending[token] = Reservation(
            token=token,
            lane=lane,
            seats=seats,
            est_kv=est_kv,
            issued_at=self._now(),
            issued_against_seq=snap.seq if snap else 0,
        )
        return token

    def resize(self, token: str, est_kv: int) -> None:
        """The unit now knows what it will ACTUALLY draw.

        DOWNWARD ONLY. Shrinking hands the difference to the sibling lanes
        immediately, which is what lets several small documents run in
        parallel instead of the first lane sitting on the whole pool.
        Growing is refused because it is a second admission decision, and
        this model is an optimizer with the engine as the authority — see
        the safety argument in the module docstring.
        """
        r = self._pending.get(token)
        if r is None:
            return
        try:
            est_kv = int(est_kv)
        except (TypeError, ValueError):
            return
        if 0 < est_kv < r.est_kv:
            r.est_kv = est_kv

    def release(self, token: str) -> None:
        """The request finished — exact, and the common case."""
        self._pending.pop(token, None)

    @property
    def inflight(self) -> int:
        return len(self._pending)


# Margin over an EXACT token count. The count is of the text we hold; the
# server wraps it in a chat template (role markers, system framing) before
# decoding, and that wrapper is not ours to measure. 10% covers it with
# room, and unlike the char heuristic it scales with the thing it protects.
TOKENIZE_MARGIN = 1.10
