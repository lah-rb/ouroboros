"""Agent-side snapshot plumbing: mock parity, traces, GraphQL variables.

The effects layer's contract for the semi-permanent snapshot tier:
session_snapshot/purge_inference_snapshot/start_inference_session(
from_snapshot=) behave identically (shape-wise) on MockEffects and
LocalEffects, and the GraphQL client sends the exact variable shapes
the server's schema expects.
"""

from __future__ import annotations

import asyncio

import pytest

from agent.effects.mock import MockEffects

# ── mock parity ───────────────────────────────────────────────────────


def test_mock_snapshot_fork_seeds_turns():
    fx = MockEffects(inference_responses=["r1", "r2", "r3"])

    async def drive():
        sid = await fx.start_inference_session()
        await fx.session_inference(sid, "ingest the paper")
        info = await fx.session_snapshot(sid, "paper:x")
        await fx.end_inference_session(sid)

        forked = await fx.start_inference_session(from_snapshot="paper:x")
        await fx.session_inference(forked, "pack pass")
        return info, forked

    info, forked = asyncio.run(drive())
    assert info["key"] == "paper:x" and info["turn_count"] == 1
    # Fork seeded with the snapshot's turn, then its own appended.
    turns = fx._mock_sessions[forked]
    assert [t["prompt"] for t in turns] == ["ingest the paper", "pack pass"]


def test_mock_snapshot_survives_session_end_until_purge():
    fx = MockEffects(inference_responses=["a"])

    async def drive():
        sid = await fx.start_inference_session()
        await fx.session_snapshot(sid, "k")
        await fx.end_inference_session(sid)
        # Snapshot survives the session end...
        s2 = await fx.start_inference_session(from_snapshot="k")
        await fx.end_inference_session(s2)
        # ...until the explicit purge.
        assert await fx.purge_inference_snapshot("k") is True
        assert await fx.purge_inference_snapshot("k") is False
        with pytest.raises(KeyError):
            await fx.start_inference_session(from_snapshot="k")

    asyncio.run(drive())


def test_mock_duplicate_snapshot_key_raises():
    fx = MockEffects()

    async def drive():
        sid = await fx.start_inference_session()
        await fx.session_snapshot(sid, "k")
        with pytest.raises(RuntimeError, match="already exists"):
            await fx.session_snapshot(sid, "k")

    asyncio.run(drive())


class _Host:
    """One server's inference client: records the snapshot calls it gets."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.calls: list[tuple] = []

    async def start_session(self, config=None, from_snapshot=None):
        self.calls.append(("start", from_snapshot))
        return f"{self.name}-s{len(self.calls)}"

    async def session_snapshot(self, session_id, key):
        self.calls.append(("snapshot", session_id, key))
        return {"key": key, "tokens": 42, "resident": False, "turn_count": 2}

    async def purge_snapshot(self, key):
        self.calls.append(("purge", key))
        return True


def test_local_snapshot_goes_to_the_server_holding_the_session(tmp_path):
    """The LocalEffects half of the parity: a session opened on a routed lane
    is snapshotted on THAT lane's server (its context lives there), the fork
    and the purge go there too, and the snapshot and both session starts are
    traced, the fork's naming its snapshot. Before 2026-12-13 only MockEffects
    ran these calls (the 2026-12-13 audit)."""
    from agent.effects.local import LocalEffects
    from agent.trace import SessionSnapshot, SessionStart, step_context

    hosts = {"": _Host("default"), "curate": _Host("curate")}
    curate = "http://localhost:2/graphql"
    fx = LocalEffects(
        working_directory=str(tmp_path),
        llmvp_endpoint="http://localhost:1/graphql",
        llmvp_domains={"curate": {"endpoint": curate}},
        history_mode="off",
        inference_factory=lambda endpoint, **_: hosts[
            "curate" if endpoint == curate else ""
        ],
    )
    events = []

    async def record(event):
        events.append(event)

    fx.emit_trace = record

    async def drive():
        with step_context("m", 1, "curate_paper", "ingest"):
            sid = await fx.start_inference_session({}, domain="curate")
            info = await fx.session_snapshot(sid, "paper:x")
            fork = await fx.start_inference_session(
                {}, from_snapshot="paper:x", domain="curate"
            )
            purged = await fx.purge_inference_snapshot("paper:x", domain="curate")
        return sid, info, fork, purged

    sid, info, fork, purged = asyncio.run(drive())
    assert hosts[""].calls == []
    assert hosts["curate"].calls == [
        ("start", None),
        ("snapshot", sid, "paper:x"),
        ("start", "paper:x"),
        ("purge", "paper:x"),
    ]
    assert info["key"] == "paper:x" and purged is True and fork != sid
    (snap,) = [e for e in events if isinstance(e, SessionSnapshot)]
    assert (snap.session_id, snap.key, snap.tokens, snap.resident) == (
        sid,
        "paper:x",
        42,
        False,
    )
    starts = [
        (e.session_id, e.from_snapshot) for e in events if isinstance(e, SessionStart)
    ]
    assert starts == [(sid, ""), (fork, "paper:x")]


# ── GraphQL variable shapes ───────────────────────────────────────────


def test_graphql_client_sends_expected_variables(monkeypatch):
    from agent.effects.inference import InferenceEffect

    sent = []

    class _Resp:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            q = sent[-1]["json"]["query"]
            if "startSession" in q:
                return {"data": {"startSession": {"sessionId": "s1"}}}
            if "sessionSnapshot" in q:
                return {
                    "data": {
                        "sessionSnapshot": {
                            "key": "k",
                            "tokens": 42,
                            "resident": True,
                            "turnCount": 2,
                        }
                    }
                }
            return {"data": {"purgeSnapshot": True}}

    class _Client:
        async def post(self, endpoint, json=None):
            sent.append({"endpoint": endpoint, "json": json})
            return _Resp()

    client = InferenceEffect("http://x/graphql")

    async def _get_client():
        return _Client()

    monkeypatch.setattr(client, "_get_client", _get_client)

    async def drive():
        sid = await client.start_session({"ttl_seconds": 600}, from_snapshot="paper:x")
        info = await client.session_snapshot(sid, "k")
        purged = await client.purge_snapshot("k")
        return sid, info, purged

    sid, info, purged = asyncio.run(drive())
    assert sid == "s1" and purged is True
    assert info == {"key": "k", "tokens": 42, "resident": True, "turn_count": 2}

    start_vars = sent[0]["json"]["variables"]["config"]
    assert start_vars == {"ttlSeconds": 600, "fromSnapshot": "paper:x"}
    snap_vars = sent[1]["json"]["variables"]
    assert snap_vars == {"sessionId": "s1", "key": "k"}
    assert "fromSnapshot: String" not in sent[0]["json"]["query"]  # via $config
    assert "purgeSnapshot" in sent[2]["json"]["query"]
