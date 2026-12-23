"""A split whose member's set FOLLOWS THE SESSION (model.moe_stream_split_follow, 2026-12-22;
dev/moe_stream/split/FOLLOW.md): when the engine says a sequence starts again, and what health shows.

The set is the session's state, and the streaming tree moves it by itself from the tokens a sequence decodes. One thing
it cannot see: a seat given to a new session begins behind a forked persona head, on the sequence id of the seat's last
owner. So the engine says so, ONCE, when a seat is handed out (BatchedEngine.issue_seat), and never again for that
session: not at its next turn, not when a turn checkpoint is restored, not for a head swap or a replay after a context
rebuild, though these put a head on the seat as a handout does.

Real here: the backend's acquire and release, the session manager and the engine (conftest's Rig over CellCtx), and the
SplitWatch. The model is conftest's FakeSplitModel, which records each start. The config's side is in
test_config_split.py, the placement's table in test_split_link.py, the catalog's in test_config_catalog_rules.py.
"""

from __future__ import annotations

import asyncio

import pytest

import core.session_manager as sm
from conftest import FakeSplitModel, Rig, SeatEngine, make_config, seat_backend
from conftest import split_raw as _raw
from core.config import Config, get_config, set_config
from inference.split_link import SplitWatch

TURNS = [
    ("What is 2+2?", "Let me add.</think>\n\nIt is 4."),
    ("And 3+3?", "Again.</think>\n\nSix."),
]


def _split(follow=True):
    return Config(**_raw(moe_stream_split_follow=follow)).model.split


@pytest.fixture
def rig(monkeypatch):
    """Rig on a split model, its seats handed out and taken back by the real backend."""
    prev = getattr(get_config, "_config", None)

    def build(*, resident=False, follow=True) -> Rig:
        set_config(
            make_config(model_extra={"family": "qwen", "thinking_available": True})
        )
        r = Rig("qwen", resident=resident)
        monkeypatch.setattr(sm, "get_cached_tokenizer", lambda: r.tok)
        r.model = FakeSplitModel()
        r.eng.options.split = SplitWatch(r.model, _split(follow))
        del r.backend.acquire_instance, r.backend.release_instance
        r.seat.pinned = False
        r.backend._pool_queue = asyncio.Queue()
        r.backend._pool_queue.put_nowait(r.seat)
        return r

    yield build
    if prev is not None:
        set_config(prev)
    else:
        get_config._config = None


PROFILES = pytest.mark.parametrize(
    "resident", [False, True], ids=["replay", "resident"]
)


# ── the one call: a seat given to a new session ──────────────────────────────


@PROFILES
def test_each_new_session_starts_its_seats_sequence_and_no_later_turn_does(
    rig, resident
):
    """The second session gets the first's seat, so the first's sequence id: the case the tree cannot tell."""
    r = rig(resident=resident)
    for n in (1, 2):
        sid = r.start()
        assert r.model.follow_starts == [r.seat.seq] * n
        for prompt, text in TURNS:
            r.turn(sid, prompt, text)
        assert len(r.submitted) == n * len(TURNS)
        assert r.model.follow_starts == [r.seat.seq] * n
        asyncio.run(r.mgr.end_session(sid))
        assert r.model.follow_starts == [r.seat.seq] * n, "a release starts nothing"


def test_the_start_comes_before_the_sessions_first_decode_and_on_its_head(rig):
    r = rig()
    seen = []
    record = r.model.split_follow_start

    def start(seq):
        seen.append((r.seat.n_tokens, r.seat.static_len, len(r.ctx.decoded_rows())))
        record(seq)

    r.model.split_follow_start = start
    decoded = len(r.ctx.decoded_rows())
    r.start()
    head = r.eng._persona_heads["default"].n_tokens
    assert head > 0 and seen == [(head, head, decoded)]


def test_a_request_without_a_session_starts_its_sequence_too(rig):
    """A completion takes a seat as a session does, and is as new to it."""
    r = rig()

    async def twice():
        for _ in range(2):
            await r.backend.release_instance(await r.backend.acquire_instance())

    asyncio.run(twice())
    assert r.model.follow_starts == [r.seat.seq] * 2


# ── the same session: no call ────────────────────────────────────────────────


def test_a_restored_turn_checkpoint_starts_nothing(rig):
    """An abandoned turn is put back from its checkpoint at the next turn's start; each kept turn restores its own."""
    r = rig(resident=False)
    sid = r.start()
    r.turn(sid, *TURNS[0])
    r.abandon(sid, "Something else?", "Wandering")
    before = r.restores()
    r.turn(sid, *TURNS[1])
    assert r.restores() > before > 0
    assert r.model.follow_starts == [r.seat.seq]


@PROFILES
def test_a_replay_after_a_context_rebuild_starts_nothing(rig, resident):
    """The seat is prepared on its head again (restore_session_static), as at a handout, for the SAME session."""
    r = rig(resident=resident)
    sid = r.start()
    r.turn(sid, *TURNS[0])
    r.rebuild()
    prepared = []
    prepare = r.eng.prepare_seat
    r.eng.prepare_seat = lambda *a, **k: prepared.append(a) or prepare(*a, **k)
    r.turn(sid, *TURNS[1])
    assert prepared, "the replay prepared the seat"
    assert r.model.follow_starts == [r.seat.seq]


def test_a_head_put_back_on_the_seat_starts_nothing(rig):
    r = rig(resident=False)
    r.start()
    head = r.eng._persona_heads["default"]
    r.eng.install_head_sync(r.seat, head)
    r.backend.restore_session_static(r.seat)
    r.seat.purge_to(head.n_tokens)
    assert r.model.follow_starts == [r.seat.seq]


# ── off, or gone: nothing is called ──────────────────────────────────────────


def test_a_fixed_set_is_never_started(rig):
    """The bundle of a split without the feature has no such function to call."""
    r = rig(follow=False)
    r.turn(r.start(), *TURNS[0])
    assert r.model.follow_starts == []


def test_an_engine_without_a_split_hands_seats_out_as_before(rig):
    r = rig()
    r.eng.options.split = None
    r.turn(r.start(), *TURNS[0])
    assert len(r.submitted) == 1


def test_a_freed_model_is_not_called():
    model = FakeSplitModel()
    watch = SplitWatch(model, _split())
    watch.follow_start(2)
    watch.detach()
    watch.follow_start(3)
    assert model.follow_starts == [2]


# ── health ───────────────────────────────────────────────────────────────────

_QUERY = """{ health { status split { members { state } follow { every priorSha256
    sequence tokens movedNow swaps commits starts switches rewinds waitMsTotal
    waitMsMax memberReadMs } } } }"""


@pytest.fixture
def ask(monkeypatch):
    """The split block of the health query, for a watch on a fake model."""
    import api.graphql_api as gql

    def run(model, *, follow=True, detached=False):
        b = seat_backend()
        b._split_watch = SplitWatch(model, _split(follow))
        if detached:
            b._split_watch.detach()
        b._engine = SeatEngine()
        b._engine.health = dict
        monkeypatch.setattr(gql, "get_health_status", b.get_health_status)
        result = asyncio.run(gql.schema.execute(_QUERY))
        assert result.errors is None, result.errors
        return result.data["health"]["split"]

    return run


def test_health_shows_the_set_that_follows(ask):
    model = FakeSplitModel()
    model.follow()
    assert ask(model)["follow"] == {
        "every": 16,
        "priorSha256": "sha256:" + "33" * 32,
        "sequence": 2,
        "tokens": 640,
        "movedNow": 31,
        "swaps": 120,
        "commits": 38,
        "starts": 3,
        "switches": 1,
        "rewinds": 2,
        "waitMsTotal": 41.5,
        "waitMsMax": 6.25,
        "memberReadMs": 910.75,
    }


def test_health_has_no_follow_block_for_a_fixed_set_or_a_freed_model(ask):
    model = FakeSplitModel()
    assert ask(model, follow=False) == {"members": [{"state": "ready"}], "follow": None}
    model.follow()
    assert ask(model, detached=True) == {
        "members": [{"state": "detached"}],
        "follow": None,
    }


def test_a_report_without_its_follow_block_is_no_fixed_set(ask, caplog):
    """The feature is on and the bundle does not report it: the split reads as unreadable, never as a fixed set."""
    assert ask(FakeSplitModel()) is None
    assert "the split is unreadable" in caplog.text
