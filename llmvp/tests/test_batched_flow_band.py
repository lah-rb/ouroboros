"""The stateless flow cache on the batched engine.

Was a documented pool-only deferral ("the persona head already delivers the
dominant prefill saving") — but the persona head covers only the GLOBAL
static, and production runs batched: 67% of production prompt tokens were
redundant re-reads, and the measured flow payout at realistic head sizes is
3.51s/call = 49% of prefill (glm corrected pilot, 2026-07-30).

Mechanics under test: BUILD = on a stream's NORMAL completion the decode
thread range-copies [0, prefix_len) off its seat onto a flow-band seq — the
dynamic tail and the generation sit above the range and are excluded. HIT =
whole-seq install onto a fresh seat via the control inbox. Pins are LRU to the
band size and die with the context on rebuild.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from inference.batched_engine import FlowPin, SeqSlot, plan_seq_map

# ── engine-side capture/install with a recording ctx ────────────────────


class _Ctx:
    def __init__(self):
        self.ops: list[tuple] = []

    def memory_seq_rm(self, seq, p0, p1):
        self.ops.append(("rm", seq, p0, p1))

    def memory_seq_cp(self, src, dst, p0, p1):
        self.ops.append(("cp", src, dst, p0, p1))


def _engine(flow_slots=2):
    """A minimal object carrying the engine's flow surface — the real methods
    bound onto it, so the logic under test is the production code."""
    from collections import OrderedDict

    import inference.batched_engine as mod

    e = SimpleNamespace(
        _llama=SimpleNamespace(_ctx=_Ctx()),
        _seq_map=plan_seq_map(4, [], [], snapshots=0, flow_slots=flow_slots),
        _flow_pins=OrderedDict(),
        h_flow_builds=0,
        h_flow_hits=0,
        h_flow_evicts=0,
        _seats=[],
        profile=mod.CacheProfile(),
        _copied_seqs=set(),
        _ring_cut_seqs=set(),
        _persona_heads={},
    )
    e._seat_rm = mod.BatchedEngine._seat_rm.__get__(e)
    e._persona_debt = mod.BatchedEngine._persona_debt.__get__(e)
    e._drop_checkpoint = mod.BatchedEngine._drop_checkpoint.__get__(e)
    e._window_held = mod.BatchedEngine._window_held.__get__(e)
    e._capture_flow = mod.BatchedEngine._capture_flow.__get__(e)
    e.control = lambda fn: SimpleNamespace(result=lambda timeout=None: fn())
    e.install_flow_sync = mod.BatchedEngine.install_flow_sync.__get__(e)
    return e


def _done_stream(seat_seq=1, n_past=12, key="ops:plan", plen=8):
    """At capture time (inside _retire, BEFORE the seat update) the seat's
    n_tokens still holds the persona-head length — only the stream's n_past
    carries the true decoded position. The fixture models exactly that:
    seat.n_tokens is deliberately BELOW plen, so a guard that reads the seat
    instead of the stream rejects every capture (the live-acceptance bug)."""
    seat = SimpleNamespace(seq=seat_seq, n_tokens=2)
    return SimpleNamespace(
        slot=seat,
        stream_id="s1",
        n_past=n_past,
        req=SimpleNamespace(flow_build=(key, plen, list(range(plen))), flow_hit=False),
    )


class TestBuildCapture:
    def test_capture_is_a_range_copy_excluding_tail_and_generation(self):
        e = _engine()
        e._capture_flow(_done_stream(n_past=12, plen=8))
        band = list(e._seq_map.flow_seqs)
        pin = e._flow_pins["ops:plan"]
        assert pin.seq in band and pin.n_tokens == 8
        ctx = e._llama._ctx
        assert (
            "cp",
            1,
            pin.seq,
            0,
            8,
        ) in ctx.ops, (
            "must copy ONLY [0, prefix_len) — the tail and generation sit above"
        )
        assert e.h_flow_builds == 1

    def test_short_stream_pins_nothing(self):
        """A stream that never reached the head boundary (KV-pressure cut,
        early stop) must not pin a truncated prefix as if it were the head."""
        e = _engine()
        e._capture_flow(_done_stream(n_past=5, plen=8))
        assert e._flow_pins == {}

    def test_lru_evicts_the_oldest_and_reuses_its_seq(self):
        e = _engine(flow_slots=1)
        e._capture_flow(_done_stream(key="a", plen=4, n_past=6))
        seq_a = e._flow_pins["a"].seq
        e._capture_flow(_done_stream(key="b", plen=4, n_past=6, seat_seq=2))
        assert "a" not in e._flow_pins
        assert e._flow_pins["b"].seq == seq_a
        assert e.h_flow_evicts == 1

    def test_duplicate_key_is_a_noop(self):
        e = _engine()
        e._capture_flow(_done_stream())
        ops_before = len(e._llama._ctx.ops)
        e._capture_flow(_done_stream(seat_seq=3))
        assert len(e._llama._ctx.ops) == ops_before


class TestHitInstall:
    def test_install_replaces_the_seat_and_counts(self):
        e = _engine()
        pin = FlowPin("ops:plan", 4, 8, list(range(8)))
        e._flow_pins["ops:plan"] = pin
        seat = SeqSlot(seq=2, n_tokens=3, static_len=3, input_ids=[0, 1, 2])
        e.install_flow_sync(seat, pin)
        ctx = e._llama._ctx
        assert ("rm", 2, 0, -1) in ctx.ops
        assert ("cp", 4, 2, -1, -1) in ctx.ops
        assert seat.n_tokens == 8
        assert seat.input_ids == list(range(8))
        assert e.h_flow_hits == 1


class TestRetireCaptures:
    """The real engine's _retire on a BUILD stream. The capture's first guard,
    ``reason is None and error is None``, was unreachable: every successful
    retirement carries a reason ("completed" on EOS, "length" on the cap), and
    the live acceptance measured 0 builds ever. It discriminates on the error
    and the two reasons that leave a partial or poisoned prefix."""

    def _stream(self, plen=4):
        from conftest import (
            EOG,
            FakeCtx,
            FakeSampler,
            engine_with as _engine_with,
            make_request as _req,
        )

        eng = _engine_with(FakeCtx(), samplers={"a": FakeSampler([10, EOG])})
        eng._seq_map = plan_seq_map(2, [], [], snapshots=0, flow_slots=2)
        req = _req("a", [100, 101, 102])
        req._stream_id = "a"
        req.flow_build = ("ops:plan", plen, [1, 2, 100, 101][:plen])
        eng._admit(req)
        return eng, req

    def test_a_stream_that_completes_pins_its_head(self):
        eng, req = self._stream()
        for _ in range(3):
            eng._step()
        assert req.out.done and req.out.error is None
        pin = eng._flow_pins["ops:plan"]
        assert pin.n_tokens == 4 and pin.seq in list(eng._seq_map.flow_seqs)
        assert (0, pin.seq, 0, 4) in eng._llama._ctx.seq_cp_calls
        assert eng.h_flow_builds == 1

    @pytest.mark.parametrize("reason", ["kv_pressure_truncated", "abandoned"])
    def test_a_cut_stream_pins_nothing(self, reason):
        eng, _req = self._stream()
        eng._step()  # prefilled: past the head boundary
        (s,) = eng._streams.values()
        eng._retire(s, reason=reason)
        assert eng._flow_pins == {} and eng.h_flow_builds == 0

    def test_an_errored_stream_pins_nothing(self):
        eng, _req = self._stream()
        eng._step()
        (s,) = eng._streams.values()
        eng._retire(s, error=RuntimeError("decode failed"))
        assert eng._flow_pins == {}


class TestBackendWiring:
    """_batched_stream's half: a HIT installs the pin on a fresh seat and moves
    the static/dynamic split to the pin's end; a MISS asks the engine to BUILD.
    Under a pinned flow prefix the per-request effort is refused: the pin
    replaced the seat's whole content, and a reasoning head install would throw
    it away."""

    PROMPT = [1, 2, 3, 40, 41]

    def _submitted(self, *, pinned, effort=None):
        import asyncio

        from inference.generate_options import GenerateOptions
        from conftest import (
            SeatEngine as FakeEngine,
            seat_backend as _backend,
            wire_seats as _wire,
        )

        class _Engine(FakeEngine):
            installed: list = []

            def install_flow_sync(self, seat, pin):
                self.installed.append((seat.seq, pin.key))
                seat.n_tokens = pin.n_tokens

            def submit(self, req):
                self.submitted.append(req)
                req.out.finish()
                return "stream-1"

        be, engine = _backend(), _Engine()
        be._batched_map = plan_seq_map(1, [], [], snapshots=0, flow_slots=2)
        resolved = []
        be._resolve_head = lambda e: resolved.append(e)
        if pinned:
            engine._flow_pins["ops:plan"] = FlowPin("ops:plan", 2, 3, [1, 2, 3])
        options = GenerateOptions(flow_key="ops:plan", flow_prefix_len=3, effort=effort)

        async def scenario():
            (seat,) = _wire(be, engine)
            return await be.generate_async(
                seat, list(self.PROMPT), max_tokens=8, temperature=1.0, options=options
            )

        asyncio.run(scenario())
        (req,) = engine.submitted
        return req, engine, resolved

    def test_a_hit_installs_the_pin_and_prefills_only_the_tail(self):
        req, engine, resolved = self._submitted(pinned=True, effort=50)
        assert engine.installed == [(2, "ops:plan")]
        assert req.flow_hit and req.flow_build is None
        assert (req.prompt_tokens, req.kv_base) == ([40, 41], 3)
        assert resolved == [], "the effort is refused under a pinned prefix"

    def test_a_miss_asks_the_engine_to_build(self):
        req, engine, resolved = self._submitted(pinned=False, effort=50)
        assert engine.installed == [] and not req.flow_hit
        assert req.flow_build == ("ops:plan", 3, [1, 2, 3])
        assert req.flow_key == "ops:plan"
        assert resolved == [50], "with no pin the effort is honoured"

    def test_rebuild_clears_the_pins(self):
        from collections import OrderedDict

        from inference.batched_engine import BatchedEngine

        eng = SimpleNamespace(
            _flow_pins=OrderedDict(k=FlowPin("k", 5, 3, [1, 2, 3])),
            _seats=[],
            _batch=object(),
            _copied_seqs=set(),
            _ring_cut_seqs=set(),
        )
        eng.lose_cells = lambda: BatchedEngine.lose_cells(eng)
        heads = {"default": "head"}
        assert BatchedEngine.repin(eng, heads, {}) == 1
        assert not eng._flow_pins and eng._persona_heads == heads
        assert eng._batch is None  # made again against the new context

    def test_health_reports_the_engines_flow_counters(self):
        from conftest import SeatEngine as FakeEngine, seat_backend as _backend

        be, engine = _backend(), FakeEngine()
        engine._flow_pins = {"a": None, "b": None}
        engine.h_flow_builds, engine.h_flow_hits, engine.h_flow_evicts = 3, 5, 1
        engine.health = lambda: {}
        be._engine = engine
        info = be.get_health_status()
        assert (info["flow_builds"], info["flow_hits"], info["flow_evicts"]) == (
            3,
            5,
            1,
        )
        assert info["flow_cache_entries"] == 2
