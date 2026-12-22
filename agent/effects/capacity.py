"""Serving-capacity feed — what LLMVP can accept, learned over the wire.

WHY A SUBSCRIPTION AND NOT A SHARED OBJECT. The agent and the inference
server are separate programs with a service boundary between them, and
that boundary is the thing that makes multi-process and multi-machine
operation possible later. A local semaphore mirroring the server's seats
would be faster to write and would quietly make this one program in two
pieces: it would assume it is the only client, and it would be wrong the
first time a second agent connected. Capacity is therefore something the
server SAYS, over graphql-transport-ws, and never something this process
infers about the server's internals.

WHY A SUBSCRIPTION AND NOT A POLL. Capacity changes when a stream is
admitted or retires — moments the server knows exactly and a client can
only guess at. A poller either runs hot (a request per interval to learn
nothing) or runs cold (dispatching against a stale picture). Neither
error is necessary when the server can simply push.

DEGRADATION, NOT STALLING. Everything below has a rung under it:

    subscription  ->  poll health { capacity }
                  ->  no signal at all (caller falls back to width 1)

The last rung is exactly today's behaviour, so the worst case of this
whole module is "no faster than before", never a stall. Every rung
transition logs at WARNING: silent degradation is how a 48k-token gate
went on quietly guarding a 131k pool.

Timing knobs are instance attributes, not module constants, so tests
drive the real loop with them set to zero (TESTING.md; the pattern comes
from InferenceEffect's health watchdog).
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

# The subscription document. Sent as a string for the same reason the rest
# of this codebase does (agent/effects/inference.py): there is no schema
# client here, and adding one to send six lines of GraphQL is not a trade
# worth making.
_CAPACITY_FIELDS = """
    seq serving
    seatsTotal seatsFree seatsCheckedOut
    kvPoolTokens freeCells liveOccupancy pinnedOccupancy
    poolSlack minAdmitBudget nCtxSeq staticPrefixTokens
    activeStreams waiting prefillBudget engineFatal"""

CAPACITY_SUBSCRIPTION = (
    "\nsubscription Capacity {\n  capacity {" + _CAPACITY_FIELDS + "\n  }\n}\n"
)

CAPACITY_HEALTH_QUERY = (
    "\nquery CapacityHealth {\n  health {\n    status\n    capacity {"
    + _CAPACITY_FIELDS
    + "\n    }\n  }\n}\n"
)

# Every hot secondary's capacity (LLMVP health.residentCapacity, 2026-12-21),
# polled: the subscription carries the primary's frames alone. Read by the
# admission of a lane a secondary serves (Lane.served_by).
RESIDENT_CAPACITY_QUERY = (
    "\nquery ResidentCapacity {\n  health {\n    residentCapacity {\n      model"
    + _CAPACITY_FIELDS
    + "\n    }\n    unloadedModels\n  }\n}\n"
)

# Where batched vision requests spend their time (LLMVP
# inference/vision_phases.py, 2026-10-06): integrated request-seconds per
# phase, so the difference between two reads over the wall time between them
# is the AVERAGE number of requests in each phase. A SEPARATE best-effort
# query, never part of the subscription: the capacity feed must not lose its
# push channel over telemetry.
VISION_PHASES_QUERY = """
query VisionPhases {
  health {
    capacity {
      visionStreamsCap visionRequests
      visionSemWaitS visionSeatWaitS visionEncoderWaitS visionInstallS visionDecodeS
    }
  }
}
"""

#: (report label, GraphQL field) in the order a request walks them.
VISION_PHASE_FIELDS = (
    ("sem", "visionSemWaitS"),
    ("seat", "visionSeatWaitS"),
    ("encoder", "visionEncoderWaitS"),
    ("install", "visionInstallS"),
    ("decode", "visionDecodeS"),
)


def vision_phase_brief(prev: dict, cur: dict) -> str:
    """Average requests per phase between two vision_phases() reads, e.g.
    "4 streams: decode 2.71 install 0.32 encoder 0.05 seat 0.61 sem 0.80 | 41 req (492/h)".
    "" when the reads cannot be compared (no time passed, server restarted)."""
    dt = float(cur.get("t", 0)) - float(prev.get("t", 0))
    if dt <= 0 or cur.get("visionRequests", 0) < prev.get("visionRequests", 0):
        return ""
    avg = {
        label: max(0.0, (cur.get(f, 0.0) - prev.get(f, 0.0)) / dt)
        for label, f in VISION_PHASE_FIELDS
    }
    n = int(cur.get("visionRequests", 0) - prev.get("visionRequests", 0))
    order = ("decode", "install", "encoder", "seat", "sem")
    return (
        f"{int(cur.get('visionStreamsCap', 0))} streams: "
        + " ".join(f"{k} {avg[k]:.2f}" for k in order)
        + f" | {n} req ({n * 3600 / dt:.0f}/h)"
    )


@dataclass
class Snapshot:
    """One capacity reading, plus how we came by it.

    `source` and `received_at` are local metadata, not server fields: a
    scheduler must be able to tell a pushed snapshot from a polled one and
    a fresh one from a stale one, and neither question is answerable from
    the server's payload alone.
    """

    seq: int = 0
    serving: bool = True
    seats_total: int = 0
    seats_free: int = 0
    seats_checked_out: int = 0
    kv_pool_tokens: int = 0
    free_cells: int = 0
    live_occupancy: int = 0
    pinned_occupancy: int = 0
    pool_slack: int = 0
    min_admit_budget: int = 512
    n_ctx_seq: int = 0
    static_prefix_tokens: int = 0
    active_streams: int = 0
    waiting: int = 0
    prefill_budget: int = 0
    engine_fatal: Optional[str] = None

    source: str = "none"  # "ws" | "poll" | "none"
    received_at: float = 0.0

    @classmethod
    def from_graphql(cls, payload: dict, source: str, now: float) -> "Snapshot":
        def i(key: str, default: int = 0) -> int:
            try:
                return int(payload.get(key) or default)
            except (TypeError, ValueError):
                return default

        return cls(
            seq=i("seq"),
            serving=bool(payload.get("serving", True)),
            seats_total=i("seatsTotal"),
            seats_free=i("seatsFree"),
            seats_checked_out=i("seatsCheckedOut"),
            kv_pool_tokens=i("kvPoolTokens"),
            free_cells=i("freeCells"),
            live_occupancy=i("liveOccupancy"),
            pinned_occupancy=i("pinnedOccupancy"),
            pool_slack=i("poolSlack"),
            min_admit_budget=i("minAdmitBudget", 512),
            n_ctx_seq=i("nCtxSeq"),
            static_prefix_tokens=i("staticPrefixTokens"),
            active_streams=i("activeStreams"),
            waiting=i("waiting"),
            prefill_budget=i("prefillBudget"),
            engine_fatal=payload.get("engineFatal"),
            source=source,
            received_at=now,
        )

    @property
    def knows_kv(self) -> bool:
        """Whether free_cells is a real measurement (a ws or poll snapshot
        from a server that reports its pool)."""
        return self.source in ("ws", "poll") and self.kv_pool_tokens > 0


class CapacityFeed:
    """Keeps a current Snapshot, by whatever means still work."""

    def __init__(
        self,
        graphql_url: str,
        *,
        post_fn: Optional[Callable[[str], Any]] = None,
    ) -> None:
        self.graphql_url = graphql_url
        # Injected rather than imported so tests need no server and no
        # HTTP: the fallback rung is the part most likely to be wrong, so it
        # has to be the easiest part to exercise.
        self._post_fn = post_fn

        self._snapshot: Optional[Snapshot] = None
        self._task: Optional[asyncio.Task] = None
        self._stopping = False
        self._source = "none"
        self._waiters: list[asyncio.Future] = []

        # Timing knobs — instance attributes so tests can zero them.
        self._connect_timeout_s = 10.0
        self._backoff_initial_s = 1.0
        self._backoff_max_s = 30.0
        self._poll_fallback_s = 5.0
        # How long a snapshot survives AFTER the link drops. Short: once
        # disconnected we no longer learn about admits or retires.
        self._snapshot_stale_s = 15.0
        # Backstop for a connection that is open but delivering nothing.
        # Far above the measured 27.7 s median publish gap, because on a
        # push feed a long quiet period is normal and means "no change".
        # Read in TWO places that must agree: snapshot() ages the feed out
        # at this bound, and _subscribe_once bounds recv() by it so the
        # transport reconnects at the same moment (the 2026-08-26 stall
        # was the first half working without the second). 0 disables the
        # recv bound (tests).
        self._absolute_stale_s = 900.0

        self._connected = False
        self._disconnected_at: Optional[float] = None
        # LINK STATE (symmetric lanes P3): when any rung last worked and when
        # every rung last failed. A host is DOWN only when the link failed --
        # a connected server that has published no snapshot yet (a freshly
        # swapped or idle LLMVP) is UP, not down (the idle-server deadlock).
        self._last_ok: Optional[float] = None
        self._last_fail: Optional[float] = None
        self._link_window_s = 60.0

        self._backoff = self._backoff_initial_s
        self._sleep = asyncio.sleep  # seam: tests record instead of sleeping

        # HOT SECONDARIES (2026-12-21): their capacity, polled every
        # _resident_poll_s while a lane asks for one (want_resident), since no
        # frame of theirs is pushed. A model absent from a poll is not hot.
        self._resident_task: Optional[asyncio.Task] = None
        self._residents_wanted: set[str] = set()
        self._residents: dict[str, Snapshot] = {}
        # the models unloaded on purpose, as the same poll read them (2026-12-22)
        self._unloaded: frozenset[str] = frozenset()
        self._residents_at: Optional[float] = None  # when a poll last answered
        self._resident_poll_s = 5.0

    # -- lifecycle -------------------------------------------------------

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._stopping = False
            self._task = asyncio.create_task(self._run(), name="capacity-feed")
        if self._resident_task is None or self._resident_task.done():
            self._resident_task = asyncio.create_task(
                self._poll_residents_loop(), name="capacity-feed-residents"
            )

    async def stop(self) -> None:
        self._stopping = True
        tasks = [t for t in (self._task, self._resident_task) if t is not None]
        self._task = self._resident_task = None
        for task in tasks:
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass

    # -- hot secondaries ---------------------------------------------------

    def want_resident(self, model: str) -> None:
        """A lane served by the secondary ``model`` asks for its capacity:
        the poll loop reads residentCapacity from now on."""
        self._residents_wanted.add(model)

    def residents_known(self) -> bool:
        """Whether a residentCapacity poll answered within _snapshot_stale_s:
        without one, resident_snapshot's None says nothing."""
        at = self._residents_at
        return at is not None and time.monotonic() - at <= self._snapshot_stale_s

    def resident_snapshot(self, model: str) -> Optional[Snapshot]:
        """``model``'s entry in the last fresh poll, or None: not hot (when
        residents_known), or no fresh poll."""
        return self._residents.get(model) if self.residents_known() else None

    def unloaded_on_purpose(self, model: str) -> bool:
        """Whether the last fresh poll lists ``model`` among the models a
        deliberate unloadModel took down (health.unloadedModels); False with no
        fresh poll."""
        return self.residents_known() and model in self._unloaded

    async def poll_residents(self) -> bool:
        """One residentCapacity read; True when it answered. Never raises:
        a failed read leaves the last one to age out."""
        if self._post_fn is None:
            return False
        try:
            data = await self._post_fn(RESIDENT_CAPACITY_QUERY)
            if not data or data.get("errors"):
                return False
            health = (data.get("data") or {}).get("health") or {}
            rows, unloaded = health.get("residentCapacity"), health.get(
                "unloadedModels"
            )
            if rows is None or unloaded is None:
                return False  # a server without the fields
            now = time.monotonic()
            self._residents = {
                str(r["model"]): Snapshot.from_graphql(r, "poll", now)
                for r in rows
                if r.get("model")
            }
            self._unloaded = frozenset(str(n) for n in unloaded)
            self._residents_at = now
            return True
        except Exception as exc:  # noqa: BLE001 — capacity never breaks a caller
            logger.debug("resident capacity read failed: %s", exc)
            return False

    async def _poll_residents_loop(self) -> None:
        while not self._stopping:
            if self._residents_wanted:
                await self.poll_residents()
            # not the _sleep seam: that one records the subscription ladder's
            # backoffs (tests)
            await asyncio.sleep(self._resident_poll_s)

    # -- reading ---------------------------------------------------------

    async def vision_phases(self) -> Optional[dict]:
        """One VISION_PHASES_QUERY read plus its local monotonic time, or
        None (no poster, unreachable, or a server without the fields).
        Never raises: this is telemetry."""
        if self._post_fn is None:
            return None
        try:
            data = await self._post_fn(VISION_PHASES_QUERY)
            if not data or data.get("errors"):
                return None
            cap = ((data.get("data") or {}).get("health") or {}).get("capacity")
            if not cap or not cap.get("visionStreamsCap"):
                return None  # vision is not batched on this server
            out = {k: float(v or 0) for k, v in cap.items()}
            out["t"] = time.monotonic()
            return out
        except Exception as exc:  # noqa: BLE001
            logger.debug("vision phases read failed: %s", exc)
            return None

    def snapshot(self) -> Optional[Snapshot]:
        """The freshest reading, or None when we cannot vouch for it.

        AGE IS NOT STALENESS ON A PUSH FEED, and getting this wrong makes
        the whole capacity system inert. Capacity only changes when a
        stream is admitted or retires; through a network-bound discovery
        stretch nothing changes for minutes, and the server is right to
        say nothing. Measured beside the live mission over 25 minutes:
        median gap between publishes 27.7 s, and the original 15 s age cap
        would have declared the feed dead in 46 intervals out of 25
        minutes — every lane degrading to width 1 while the subscription
        sat there perfectly healthy.

        So what actually invalidates a snapshot is losing the CONNECTION:
        while we are connected, silence means "nothing changed" and the
        last frame is current by construction. Once disconnected we no
        longer know what we missed, and the age cap applies from the
        moment the link dropped.

        `_snapshot_stale_s` is kept as an absolute backstop against a
        connection that is nominally open but delivering nothing.
        """
        snap = self._snapshot
        if snap is None:
            return None
        now = time.monotonic()
        age = now - snap.received_at

        # A PUSHED frame on a live link: silence means nothing changed, so
        # only the backstop applies.
        if snap.source == "ws" and self._connected:
            return snap if age <= self._absolute_stale_s else None

        # A PULLED frame has no such guarantee — nobody promised to tell us
        # about the next change, so its freshness is simply its age.
        if snap.source == "poll":
            return snap if age <= self._snapshot_stale_s else None

        # A pushed frame whose link has since dropped: we stopped learning
        # about admits and retires at the drop, so age from there.
        since_drop = now - (self._disconnected_at or snap.received_at)
        return snap if since_drop <= self._snapshot_stale_s else None

    def link_state(self, now: Optional[float] = None) -> str:
        """ "up" | "down" | "unknown" -- reachability, not capacity."""
        now = time.monotonic() if now is None else now
        if self._connected:
            return "up"
        if self._last_ok is not None and now - self._last_ok <= self._link_window_s:
            return "up"
        if self._last_fail is not None and (
            self._last_ok is None or self._last_fail >= self._last_ok
        ):
            return "down"
        return "unknown"

    @property
    def source(self) -> str:
        return self._source

    def _publish(self, snap: Snapshot) -> None:
        self._last_ok = time.monotonic()
        self._publish_snapshot(snap)

    def _publish_snapshot(self, snap: Snapshot) -> None:
        self._snapshot = snap
        if snap.source != self._source:
            logger.warning(
                "capacity feed: %s -> %s (free_cells=%s seats=%s/%s)",
                self._source,
                snap.source,
                snap.free_cells if snap.knows_kv else "unknown",
                snap.seats_free,
                snap.seats_total,
            )
            self._source = snap.source
        for fut in self._waiters:
            if not fut.done():
                fut.set_result(snap)
        self._waiters.clear()

    async def wait_for_change(self, timeout: float) -> Optional[Snapshot]:
        """Block until the next snapshot arrives. The scheduler's wake-up:
        capacity freeing IS a stream retiring, so a worker that could not
        be admitted waits on this rather than on a timer."""
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._waiters.append(fut)
        try:
            return await asyncio.wait_for(fut, timeout=timeout)
        except asyncio.TimeoutError:
            return None
        finally:
            if fut in self._waiters:
                self._waiters.remove(fut)

    # -- the ladder ------------------------------------------------------

    async def _run(self) -> None:
        while not self._stopping:
            try:
                await self._subscribe_once()
                self._backoff = self._backoff_initial_s  # clean disconnect
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 — every failure degrades
                logger.warning(
                    "capacity subscription lost (%s: %s); falling back",
                    type(exc).__name__,
                    str(exc)[:120],
                )
                await self._fallback_once()
                if self._stopping:
                    # Do not spend a backoff we have already decided not to
                    # use — shutdown would otherwise wait out the full
                    # interval before noticing.
                    break
                await self._sleep(self._backoff)
                self._backoff = min(self._backoff * 2, self._backoff_max_s)

    async def _ws_url(self) -> str:
        url = self.graphql_url
        if url.startswith("https://"):
            return "wss://" + url[len("https://") :]
        if url.startswith("http://"):
            return "ws://" + url[len("http://") :]
        return url

    async def _connect(self):
        import websockets

        return await websockets.connect(
            await self._ws_url(),
            subprotocols=["graphql-transport-ws"],
            open_timeout=self._connect_timeout_s,
        )

    async def _subscribe_once(self) -> None:
        """One connection's lifetime, speaking graphql-transport-ws.

        Hand-rolled on purpose (see the module docstring): the protocol is
        six message types, while the reconnect policy wrapped around it is
        the part that needs to be ours.
        """
        conn = await self._connect()
        try:
            await conn.send(json.dumps({"type": "connection_init", "payload": {}}))
            ack = json.loads(await conn.recv())
            if ack.get("type") != "connection_ack":
                raise RuntimeError(f"no connection_ack (got {ack.get('type')!r})")
            await conn.send(
                json.dumps(
                    {
                        "id": "cap",
                        "type": "subscribe",
                        "payload": {"query": CAPACITY_SUBSCRIPTION},
                    }
                )
            )
            # Subscribed and listening: from here, silence means "nothing
            # changed" rather than "we have lost track".
            self._connected = True
            self._last_ok = time.monotonic()
            self._disconnected_at = None
            from websockets.exceptions import ConnectionClosedOK

            while True:
                # THE STALENESS WATCHDOG. `async for raw in conn` here is
                # what turned the 2026-08-26 half-open stall into a
                # permanent width-1 degradation: the server stopped
                # delivering to THIS socket while keeping it open (WS-level
                # pings still answered), so no exception ever fired and the
                # reconnect ladder below never ran — snapshot() correctly
                # aged the feed out via _absolute_stale_s and nothing acted
                # on it. A fresh subscriber on the same server received
                # frames immediately (seq 1196-1198), proving the fix is a
                # reconnect. Bounding recv() by the SAME constant closes
                # the loop: detection now reaches the transport, and the
                # push-feed philosophy is preserved — 900 s is ~32x the
                # measured median publish gap, so a healthy quiet link is
                # never churned.
                try:
                    raw = await asyncio.wait_for(
                        conn.recv(), timeout=self._absolute_stale_s or None
                    )
                except asyncio.TimeoutError:
                    raise RuntimeError(
                        f"no frame for {self._absolute_stale_s:.0f}s with the "
                        "link open — server-side delivery stalled; reconnecting"
                    ) from None
                except ConnectionClosedOK:
                    return  # server closed cleanly (the old async-for exit)
                msg = json.loads(raw)
                kind = msg.get("type")
                if kind == "next":
                    data = ((msg.get("payload") or {}).get("data") or {}).get(
                        "capacity"
                    )
                    if data:
                        self._publish(
                            Snapshot.from_graphql(data, "ws", time.monotonic())
                        )
                elif kind == "error":
                    # A subscription error is not a transient: drop straight
                    # to the poll rung instead of reconnecting forever.
                    raise RuntimeError(f"subscription error: {msg.get('payload')}")
                elif kind == "complete":
                    return
                elif kind == "ping":
                    await conn.send(json.dumps({"type": "pong"}))
        finally:
            # Link down — we stop learning about admits and retires here,
            # which is the moment the snapshot starts aging out.
            if self._connected:
                self._connected = False
                self._disconnected_at = time.monotonic()
            try:
                await conn.close()
            except Exception:  # noqa: BLE001
                pass

    async def _fallback_once(self) -> None:
        """The poll rung. Never raises — this IS the failure path."""
        if self._post_fn is not None:
            try:
                data = await self._post_fn(CAPACITY_HEALTH_QUERY)
                cap = (((data or {}).get("data") or {}).get("health") or {}).get(
                    "capacity"
                )
                if cap:
                    self._publish(Snapshot.from_graphql(cap, "poll", time.monotonic()))
                    return
            except Exception as exc:  # noqa: BLE001
                logger.debug("capacity poll failed: %s", exc)
        # Last rung: nothing. snapshot() will go stale and return None, which
        # is the caller's signal to use its conservative default -- and the
        # link is DOWN (link_state) until a rung works again.
        self._last_fail = time.monotonic()
