"""Semi-permanent session snapshots: backend seq ops + manager lifecycle.

The curator's ingest-once tier: session_snapshot pins a session's KV
under a key (surviving session end/TTL), start_session(from_snapshot=)
forks from it, purge_snapshot frees it. Manager tests pin the lifecycle
wiring (turn_count seeding, replay fallback, windowing forbid); the
backend's registry tests (replay entries, the stale sweep, the refresh
decision) run on the real backend. The pool's per-instance seq-op tests
(capture, hot fork, cold rebuild, capacity) went with pool mode on
2026-12-11; the batched band's are in test_batched_snapshots.py.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from core.session_manager import (
    SessionManager,
    SessionSnapshotOverflow,
    SessionState,
)
from inference.backends.llama_cpp_backend import LlamaCppBackend
from conftest import schema_config, session_turn_stubs  # noqa: E402

# ── backend-level: the registry ───────────────────────────────────────


def _make_backend(snapshot_max=2, flow_band=False) -> LlamaCppBackend:
    config = SimpleNamespace(
        cache_strategy="batched",
        resources=SimpleNamespace(cpu_threads=1, max_concurrent_requests=1),
        app=SimpleNamespace(backend_timeout=0.2),
        model=SimpleNamespace(
            family="",
            session_snapshot_max=snapshot_max,
            flow_kv_cache=flow_band,
            flow_kv_cache_max=4,
        ),
    )
    backend = LlamaCppBackend(schema_config(config))
    backend._resident_active = True
    backend._resident_static_len = 3
    return backend


def test_fork_unknown_key_raises():
    backend = _make_backend()
    with pytest.raises(KeyError):
        backend.fork_snapshot_seq(SimpleNamespace(seq=0), "nope")


def test_replay_registration_is_cold_only():
    backend = _make_backend()
    backend._resident_active = False
    info = backend.register_replay_snapshot("r", [7, 8, 9])
    assert info == {"tokens": 3, "resident": False}
    listing = backend.list_snapshots()
    assert listing[0]["key"] == "r" and listing[0]["resident"] is False
    # a second registration under the same key would silently replace the
    # first one's history: refused, the entry kept
    with pytest.raises(RuntimeError, match="already exists"):
        backend.register_replay_snapshot("r", [1])
    assert backend._snap_registry["r"]["dyn_tokens"] == [7, 8, 9]


# ── manager-level: lifecycle wiring against a fake backend ────────────


class FakeSnapBackend:
    """Implements exactly the snapshot surface the manager touches."""

    def __init__(self, resident=True):
        self._resident_active = resident
        self._snap_registry: dict = {}
        self.fork_calls: list = []
        self.purged: list = []

    async def acquire_instance(self, persona=None):
        return SimpleNamespace(n_tokens=3, save_state=lambda: "S0")

    async def release_instance(self, inst):
        pass

    def snapshot_working_seq(self, inst, key):
        self._snap_registry[key] = {
            "dyn_tokens": [40, 41],
            "static_len": 3,
            "turn_count": 0,
            "created_at": 0.0,
            "resident": True,
        }
        return {"tokens": 5, "resident": True}

    def register_replay_snapshot(self, key, dyn):
        self._snap_registry[key] = {
            "dyn_tokens": list(dyn),
            "static_len": 0,
            "turn_count": 0,
            "created_at": 0.0,
            "resident": False,
        }
        return {"tokens": len(dyn), "resident": False}

    def fork_snapshot_seq(self, inst, key):
        self.fork_calls.append(key)
        return 5

    def purge_snapshot(self, key):
        self.purged.append(key)
        return self._snap_registry.pop(key, None) is not None

    def list_snapshots(self):
        return [{"key": k} for k in self._snap_registry]


def test_manager_snapshot_records_turn_count_and_links_session():
    backend = FakeSnapBackend()
    mgr = SessionManager(backend)
    sess = SessionState(instance=SimpleNamespace(cells_lost=None), turn_count=2)
    mgr._sessions["s1"] = sess

    info = asyncio.run(mgr.session_snapshot("s1", "paper:x"))
    assert info == {"key": "paper:x", "tokens": 5, "resident": True, "turn_count": 2}
    assert backend._snap_registry["paper:x"]["turn_count"] == 2
    assert sess.snapshot_key == "paper:x"


def test_a_failed_fork_releases_its_seat_and_raises():
    """The seat was acquired and pinned before the fork; an escaping error
    left it leased with no session, and the seat reaper skips pinned seats:
    one seat lost for good per failed call. It is unpinned, released, and
    the error reaches the caller."""

    class _Seat(SimpleNamespace):
        pinned = False

    seat = _Seat(n_tokens=3)

    class _Failing(FakeSnapBackend):
        released: list = []

        async def acquire_instance(self, persona=None):
            return seat

        async def release_instance(self, inst):
            self.released.append((inst, inst.pinned))

        def fork_snapshot_seq(self, inst, key):
            raise RuntimeError("cross-persona fork refused")

    backend = _Failing()
    backend._snap_registry["k"] = {"dyn_tokens": [40], "turn_count": 1}
    mgr = SessionManager(backend)
    with pytest.raises(RuntimeError, match="cross-persona"):
        asyncio.run(mgr.start_session(from_snapshot="k"))
    assert backend.released == [(seat, False)], "released, unpinned first"
    assert mgr._sessions == {}


def test_manager_fork_seeds_turn_count_resident():
    backend = FakeSnapBackend()
    backend._snap_registry["k"] = {
        "dyn_tokens": [40, 41],
        "static_len": 3,
        "turn_count": 3,
        "created_at": 0.0,
        "resident": True,
    }
    mgr = SessionManager(backend)
    info = asyncio.run(mgr.start_session(from_snapshot="k"))
    sess = mgr._sessions[info.session_id]
    assert sess.snapshot_forked is True
    assert sess.turn_count == 3  # first turn renders the turn transition
    assert backend.fork_calls == ["k"]
    asyncio.run(mgr.end_session(info.session_id))


def test_manager_fork_replay_seeds_token_history():
    backend = FakeSnapBackend(resident=False)
    backend._snap_registry["k"] = {
        "dyn_tokens": [7, 8, 9],
        "static_len": 0,
        "turn_count": 1,
        "created_at": 0.0,
        "resident": False,
    }
    mgr = SessionManager(backend)
    info = asyncio.run(mgr.start_session(from_snapshot="k"))
    sess = mgr._sessions[info.session_id]
    assert sess.token_history == [7, 8, 9]
    assert sess.turn_count == 1
    assert backend.fork_calls == []  # replay path never touches seq ops
    asyncio.run(mgr.end_session(info.session_id))


def test_manager_fork_unknown_key_raises_before_acquire():
    backend = FakeSnapBackend()
    backend.acquire_instance = None  # would explode if reached
    mgr = SessionManager(backend)
    with pytest.raises(KeyError):
        asyncio.run(mgr.start_session(from_snapshot="missing"))


def test_manager_purge_delegates():
    backend = FakeSnapBackend()
    backend._snap_registry["k"] = {"dyn_tokens": [], "static_len": 0}
    mgr = SessionManager(backend)
    assert asyncio.run(mgr.purge_snapshot("k")) is True
    assert backend.purged == ["k"]
    assert asyncio.run(mgr.purge_snapshot("k")) is False


def test_snapshot_overflow_is_a_runtime_error():
    # The windowing branch raises this instead of shifting shared cells;
    # subclassing RuntimeError keeps generic handlers working.
    assert issubclass(SessionSnapshotOverflow, RuntimeError)


def test_windowing_forbid_on_snapshot_linked_sessions(monkeypatch):
    """Drive session_turn to the windowing branch with a snapshot-linked
    session and a context too small for the turn — must raise, not window."""

    class _Model:
        family = "chatml"

    session_turn_stubs(monkeypatch, [1] * 50)

    windowed = []

    class _Backend:
        _resident_active = True
        _resident_static_len = 3
        # Phase 2a: the manager reads config from its backend.
        config = schema_config(model=_Model(), generation=SimpleNamespace())

        def _window_resident_seq(self, inst, n_keep):
            windowed.append(n_keep)
            return 3

        def generate_stream_async(self, **kw):
            async def _gen():
                yield "ok"

            return _gen()

    inst = SimpleNamespace(n_tokens=90, _n_ctx=100, cells_lost=None)
    mgr = SessionManager(_Backend())
    sess = SessionState(instance=inst, snapshot_forked=True)
    mgr._sessions["s1"] = sess

    async def drive():
        async for _ in mgr.session_turn("s1", "hi", max_tokens=64, temperature=0.7):
            pass

    with pytest.raises(SessionSnapshotOverflow):
        asyncio.run(drive())
    assert windowed == [], "snapshot-linked session must never window"

    # Identical setup WITHOUT snapshot linkage windows normally.
    sess.snapshot_forked = False
    asyncio.run(drive())
    assert windowed == [3]


# ── refresh gating (the pre-existing live-session refresh bug) ────────


# ── memory hardening: sweep, caps, terminal events ────────────────────


def test_stale_snapshot_sweep_purges_old_entries(monkeypatch):
    # Ported 2026-12-11 from pinned pool captures to registry entries: the
    # sweep reads the registry alone.
    backend = _make_backend()
    backend.register_replay_snapshot("old", [40, 41])
    backend._snap_registry["old"]["created_at"] -= 10_000
    backend.register_replay_snapshot("fresh", [40, 41])
    swept = backend.sweep_stale_snapshots(7200)
    assert swept == 1
    assert "old" not in backend._snap_registry
    assert "fresh" in backend._snap_registry
    assert backend.sweep_stale_snapshots(0) == 0  # 0 disables


def test_replay_registry_count_cap():
    backend = _make_backend(snapshot_max=1)
    backend._resident_active = False
    for i in range(8):  # cap = max(8, snapshot_max*4)
        backend.register_replay_snapshot(f"k{i}", [1, 2])
    import pytest as _pytest

    with _pytest.raises(RuntimeError, match="registry at capacity"):
        backend.register_replay_snapshot("overflow", [1, 2])


def test_end_session_pushes_terminal_event():
    backend = FakeSnapBackend()
    mgr = SessionManager(backend)
    q: asyncio.Queue = asyncio.Queue()
    sess = SessionState(instance=SimpleNamespace(), listener=q)
    mgr._sessions["s1"] = sess
    asyncio.run(mgr.end_session("s1"))
    ev = q.get_nowait()
    assert ev.event_type == "closed"
