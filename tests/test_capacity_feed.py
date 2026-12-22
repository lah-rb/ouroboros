"""The capacity feed: the wire protocol, and the ladder under it.

Driven through the REAL loop with the timing knobs zeroed and the socket
replaced at a seam — the discipline from tests/test_health_watchdog.py,
which exists because a watchdog whose loop can only be tested by waiting
does not get tested.

The properties under test are the failure ones. A capacity feed that
works when the server is healthy is worth little; what matters is that
losing the subscription degrades to polling, an old server degrades to
seats-only, and losing everything degrades to the behaviour the system
had before any of this was written.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from agent.effects.capacity import CapacityFeed, Snapshot

CAP_PAYLOAD = {
    "seq": 7,
    "serving": True,
    "seatsTotal": 4,
    "seatsFree": 3,
    "kvPoolTokens": 65536,
    "freeCells": 41000,
    "liveOccupancy": 24000,
    "minAdmitBudget": 512,
    "staticPrefixTokens": 1765,
    "waiting": 0,
}


class _FakeConn:
    """A graphql-transport-ws server, scripted.

    Frames are served through recv() — matching the production loop, which
    reads recv() under the staleness watchdog rather than iterating the
    connection. Exhausting the script raises ConnectionClosedOK, the real
    library's graceful-close signal. `hang_after_frames=True` instead
    leaves the link OPEN and silent — the 2026-08-26 stall shape."""

    def __init__(self, frames, *, ack=True, hang_after_frames=False):
        self._frames = list(frames)
        self._ack = ack
        self._acked = False
        self._hang = hang_after_frames
        self.sent: list[dict] = []
        self.closed = False

    async def send(self, raw):
        self.sent.append(json.loads(raw))

    async def recv(self):
        from websockets.exceptions import ConnectionClosedOK

        if not self._acked:
            self._acked = True
            return json.dumps(
                {"type": "connection_ack"}
                if self._ack
                else {"type": "connection_error"}
            )
        if self._frames:
            return json.dumps(self._frames.pop(0))
        if self._hang:
            await asyncio.Event().wait()  # open link, nothing arriving
        raise ConnectionClosedOK(None, None)

    async def close(self):
        self.closed = True


def _feed(conn=None, **kw):
    feed = CapacityFeed("http://127.0.0.1:8008/graphql", **kw)
    feed._connect_timeout_s = 0
    feed._backoff_initial_s = 0
    feed._backoff_max_s = 0
    feed._poll_fallback_s = 0
    if conn is not None:
        feed._connect = lambda: _ready(conn)
    return feed


async def _ready(value):
    return value


# ── the wire ──────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_handshake_then_snapshot():
    conn = _FakeConn(
        [{"type": "next", "id": "cap", "payload": {"data": {"capacity": CAP_PAYLOAD}}}]
    )
    feed = _feed(conn)
    await feed._subscribe_once()

    kinds = [m["type"] for m in conn.sent]
    assert kinds[0] == "connection_init" and kinds[1] == "subscribe"
    snap = feed.snapshot()
    assert snap is not None
    assert (snap.free_cells, snap.seats_free, snap.seq) == (41000, 3, 7)
    assert snap.source == "ws"
    assert conn.closed, "the connection is closed on the way out"


@pytest.mark.asyncio
async def test_ping_is_answered_with_pong():
    """An unanswered ping ends the connection and costs a reconnect."""
    conn = _FakeConn([{"type": "ping"}, {"type": "complete"}])
    feed = _feed(conn)
    await feed._subscribe_once()
    assert {"type": "pong"} in conn.sent


@pytest.mark.asyncio
async def test_missing_ack_is_an_error_not_a_hang():
    conn = _FakeConn([], ack=False)
    feed = _feed(conn)
    with pytest.raises(RuntimeError, match="connection_ack"):
        await feed._subscribe_once()


@pytest.mark.asyncio
async def test_schema_error_raises_so_the_ladder_can_degrade():
    """An old server errors on the unknown `capacity` field. That is a
    version gap, not a transient — reconnecting forever would starve the
    scheduler of the fallback it could have had immediately."""
    conn = _FakeConn(
        [{"type": "error", "id": "cap", "payload": [{"message": "no such field"}]}]
    )
    feed = _feed(conn)
    with pytest.raises(RuntimeError, match="subscription error"):
        await feed._subscribe_once()


@pytest.mark.asyncio
async def test_open_but_silent_link_forces_a_reconnect():
    """The 2026-08-26 stall: the server keeps the socket open (WS pings
    answered) but stops delivering frames. No exception means the ladder
    never runs — the feed must treat bounded silence as a lost link."""
    conn = _FakeConn(
        [{"type": "next", "id": "cap", "payload": {"data": {"capacity": CAP_PAYLOAD}}}],
        hang_after_frames=True,
    )
    feed = _feed(conn)
    feed._absolute_stale_s = 0.05
    with pytest.raises(RuntimeError, match="delivery stalled"):
        await feed._subscribe_once()
    assert conn.closed
    # The last pushed frame was still published before the stall.
    assert feed.snapshot() is not None


# ── the ladder ────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_falls_back_to_polling():
    polled = {"n": 0}

    async def post(query):
        polled["n"] += 1
        return {"data": {"health": {"capacity": {**CAP_PAYLOAD, "freeCells": 100}}}}

    feed = _feed(post_fn=post)
    await feed._fallback_once()
    snap = feed.snapshot()
    assert snap.source == "poll" and snap.free_cells == 100
    assert polled["n"] == 1


@pytest.mark.asyncio
async def test_total_failure_leaves_no_snapshot_rather_than_zeros():
    """Zeros would read as 'server full' and stall every lane. None makes
    the caller use its own conservative default instead."""

    async def dead(*a, **k):
        raise ConnectionError("down")

    feed = _feed(post_fn=dead)
    await feed._fallback_once()
    assert feed.snapshot() is None


@pytest.mark.asyncio
async def test_backoff_grows_and_is_bounded():
    """Recorded, not slept — the loop's timing is asserted directly."""
    slept: list[float] = []

    feed = CapacityFeed("http://x/graphql")
    feed._backoff_initial_s = 1.0
    feed._backoff_max_s = 4.0
    feed._sleep = lambda s: _record(slept, s)
    attempts = {"n": 0}

    async def always_fail():
        attempts["n"] += 1
        if attempts["n"] > 5:
            feed._stopping = True
        raise ConnectionError("nope")

    feed._subscribe_once = always_fail
    await feed._run()
    assert slept == [1.0, 2.0, 4.0, 4.0, 4.0], slept


@pytest.mark.asyncio
async def test_a_clean_disconnect_resets_the_backoff():
    """A subscription that ends cleanly (the server closed it) starts the next
    failure's wait from the first rung, not from where the last outage left
    it; the round that finds the feed stopping waits for nothing."""
    slept: list[float] = []

    feed = CapacityFeed("http://x/graphql")
    feed._backoff_initial_s = 1.0
    feed._backoff_max_s = 8.0
    feed._sleep = lambda s: _record(slept, s)
    script = iter(["fail", "fail", "fail", "clean", "fail", "stop"])

    async def subscribe_once():
        step = next(script)
        if step == "clean":
            return
        if step == "stop":
            feed._stopping = True
        raise ConnectionError(step)

    feed._subscribe_once = subscribe_once
    await feed._run()
    assert slept == [1.0, 2.0, 4.0, 1.0], slept


async def _record(bucket, seconds):
    bucket.append(seconds)


# ── staleness ─────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_stale_snapshot_reads_as_no_snapshot():
    """Acting on a stale capacity picture is worse than admitting we have
    none: one dispatches confidently into the past, the other degrades."""
    import time as _t

    feed = _feed()
    feed._snapshot_stale_s = 5.0
    received = _t.monotonic() - 10.0  # twice the stale limit ago
    feed._publish(Snapshot(free_cells=1000, source="ws", received_at=received))
    assert feed._snapshot is not None
    assert feed.snapshot() is None


@pytest.mark.asyncio
async def test_wait_for_change_wakes_on_the_next_snapshot():
    """A worker that could not be admitted waits on capacity FREEING —
    which is a stream retiring — rather than on a timer."""
    feed = _feed()
    waiter = asyncio.create_task(feed.wait_for_change(timeout=2.0))
    await asyncio.sleep(0)
    import time as _t

    feed._publish(Snapshot(free_cells=999, source="ws", received_at=_t.monotonic()))
    got = await waiter
    assert got is not None and got.free_cells == 999


# ── staleness is about the LINK, not the clock ────────────────────────


@pytest.mark.asyncio
async def test_a_quiet_but_connected_feed_is_not_stale():
    """MEASURED REGRESSION. Beside the live mission the median gap
    between publishes was 27.7 s, because capacity only changes on admit
    and retire and a network-bound stretch changes nothing. The original
    15 s age cap declared the feed dead in 46 intervals over 25 minutes —
    every lane would have degraded to width 1 against a perfectly healthy
    subscription. On a push feed, silence while connected means "nothing
    changed", not "we lost track".
    """
    import time as _t

    feed = _feed()
    feed._snapshot_stale_s = 15.0
    feed._connected = True
    old = Snapshot(free_cells=1000, source="ws", received_at=_t.monotonic() - 120)
    feed._publish(old)
    assert feed.snapshot() is not None, "120s of quiet on a live link is fine"
    assert feed.snapshot().free_cells == 1000


@pytest.mark.asyncio
async def test_a_dropped_link_ages_the_snapshot_out():
    """Once disconnected we no longer learn about admits or retires, so
    the last frame stops being current — and the clock starts at the
    DROP, not at the frame."""
    import time as _t

    feed = _feed()
    feed._snapshot_stale_s = 10.0
    feed._connected = True
    feed._publish(Snapshot(free_cells=1000, source="ws", received_at=_t.monotonic()))
    feed._connected = False
    feed._disconnected_at = _t.monotonic()
    assert feed.snapshot() is not None, "just dropped — still usable"
    feed._disconnected_at = _t.monotonic() - 11
    assert feed.snapshot() is None, "link gone long enough to have missed changes"


@pytest.mark.asyncio
async def test_an_open_but_silent_link_still_has_a_backstop():
    """A connection can be nominally open and delivering nothing. The
    backstop sits far above the measured publish gap so it never fires on
    ordinary quiet."""
    import time as _t

    feed = _feed()
    feed._connected = True
    feed._absolute_stale_s = 900.0
    feed._publish(Snapshot(free_cells=1, source="ws", received_at=_t.monotonic() - 901))
    assert feed.snapshot() is None


# ── hot secondaries, polled (2026-12-21) ──────────────────────────────


def _residents(*rows, unloaded=()):
    return {
        "data": {
            "health": {"residentCapacity": list(rows), "unloadedModels": list(unloaded)}
        }
    }


@pytest.mark.asyncio
async def test_a_residentcapacity_poll_reads_each_secondary_by_name():
    asked = []

    async def post(query):
        asked.append(query)
        return _residents({**CAP_PAYLOAD, "model": "paddle-ocr-vl", "waiting": 2})

    feed = _feed(post_fn=post)
    assert (
        not feed.residents_known() and feed.resident_snapshot("paddle-ocr-vl") is None
    )
    assert await feed.poll_residents()
    assert "residentCapacity" in asked[0] and "model" in asked[0]
    snap = feed.resident_snapshot("paddle-ocr-vl")
    assert feed.residents_known() and snap.waiting == 2 and snap.source == "poll"
    assert (
        feed.resident_snapshot("ovis-ocr2") is None
    )  # absent from a fresh poll: not hot
    feed._snapshot_stale_s = 0.0
    assert (
        not feed.residents_known() and feed.resident_snapshot("paddle-ocr-vl") is None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [ConnectionError("down"), {"errors": [{"message": "no such field"}]}, {"data": {}}],
    ids=["unreachable", "errors", "no-field"],
)
async def test_a_failed_poll_reads_as_no_reading(answer):
    async def post(query):
        if isinstance(answer, Exception):
            raise answer
        return answer

    feed = _feed(post_fn=post)
    assert not await feed.poll_residents()
    assert not feed.residents_known()


@pytest.mark.asyncio
async def test_the_poll_loop_reads_only_while_a_lane_wants_a_secondary():
    polls = []

    async def post(query):
        polls.append(query)
        return _residents()

    feed = _feed(post_fn=post)
    feed._resident_poll_s = 0.0
    feed._connect = lambda: (_ for _ in ()).throw(ConnectionError("no ws in tests"))
    feed.start()
    try:
        await asyncio.sleep(0.05)
        assert not [q for q in polls if "residentCapacity" in q]
        feed.want_resident("paddle-ocr-vl")
        await asyncio.sleep(0.05)
        assert [q for q in polls if "residentCapacity" in q]
    finally:
        await feed.stop()
    assert feed._resident_task is None


@pytest.mark.asyncio
async def test_the_poll_reads_the_models_unloaded_on_purpose():
    async def post(query):
        assert "unloadedModels" in query
        return _residents(unloaded=["paddle-ocr-vl"])

    feed = _feed(post_fn=post)
    assert not feed.unloaded_on_purpose("paddle-ocr-vl")  # no reading yet
    assert await feed.poll_residents()
    assert feed.unloaded_on_purpose("paddle-ocr-vl")
    assert not feed.unloaded_on_purpose("ovis-ocr2")
    feed._snapshot_stale_s = 0.0
    assert not feed.unloaded_on_purpose("paddle-ocr-vl")  # stale: says nothing
