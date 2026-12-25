"""Repeated fatal decodes that a context rebuild does NOT fix -> stop serving.

WHY. llama_decode -3 has several causes and most of them heal: SWA-boundary
corruption on a pinned prefix, a one-off Metal command-buffer failure. The
batched engine rebuilds the shared context (BatchedEngine._on_fatal), the
sticky error latch clears, work resumes — and that machinery works.

What does NOT heal is a configuration whose decode cannot fit. On 2026-07-28
the Hy3 ceiling ladder found exactly that: n_ctx 49152 and 65536 both LOADED,
both reported healthy, and both failed EVERY decode with
`llama_decode failed (code -3): Graph computation failed internally`. The rung
above rebooted the machine while the process held 108 GB of weights resident.

So -3 is a LEADING indicator — it appeared two rungs before the crash, while
the box was still entirely healthy — but only in its unhealed form. These tests
pin the distinction, because getting it wrong in either direction is expensive:
killing on the first -3 takes the server down for faults it recovers from, and
never killing leaves it rebuilding and failing until the kernel gives up.
"""

from __future__ import annotations

from types import SimpleNamespace

from inference.batched_engine import UNHEALED_LIMIT
from conftest import schema_config
from conftest import (
    FakeCtx,
    FakeSampler,
    engine_with as _engine_with,
    make_request as _req,
    make_slot as _slot,
)

BOOM = "llama_decode failed (code -3): Graph computation failed internally"


def _engine(decodes):
    """An engine whose decodes follow ``decodes`` (an exception or a code), with
    a rebuild that always succeeds and an unservable hook that records."""
    script = [RuntimeError(d) if isinstance(d, str) else d for d in decodes]
    eng = _engine_with(FakeCtx(decode_script=script), samplers={})
    eng.rebuilds, eng.declared = 0, []
    eng._rebuild_fn = lambda: setattr(eng, "rebuilds", eng.rebuilds + 1)
    eng.options.on_unservable = eng.declared.append
    return eng


def _one_step(eng, n: int) -> None:
    """Admit one request and run one step; a fatal decode goes to _on_fatal,
    as the decode loop sends it."""
    rid = f"r{n}"
    eng._sampler_factory = lambda req: FakeSampler([10])
    req = _req(rid, [100], slot=_slot(0))
    req._stream_id = rid
    eng._admit(req)
    try:
        eng._step()
    except RuntimeError as exc:
        eng._on_fatal(exc)
    eng._streams.clear()


class TestASingleFailureIsNotFatal:
    def test_one_failure_heals_and_does_not_stop_the_server(self):
        """The healable case. -3 on a stale latch is routine and recovers."""
        eng = _engine([BOOM])
        _one_step(eng, 0)
        assert eng.rebuilds == 1 and eng.declared == []
        h = eng.health()
        assert h["engine_fatal"] is None and h["unhealed_decode_failures"] == 0


class TestHealThenFailAgain:
    def test_repeated_unhealed_failures_declare_unservable_and_park(self):
        """The Hy3 49152/65536 signature: fail, rebuild, fail, rebuild, fail."""
        eng = _engine([BOOM] * (UNHEALED_LIMIT + 1))
        for n in range(UNHEALED_LIMIT + 1):
            _one_step(eng, n)
        assert eng.declared == [UNHEALED_LIMIT]
        # the last failure is not rebuilt: a rebuild would allocate the
        # context that cannot decode once more
        assert eng.rebuilds == UNHEALED_LIMIT
        assert eng.health()["engine_fatal"] is not None
        assert eng.health()["unhealed_decode_failures"] == UNHEALED_LIMIT

    def test_one_failure_short_of_the_limit_keeps_serving(self):
        eng = _engine([BOOM] * UNHEALED_LIMIT)
        for n in range(UNHEALED_LIMIT):
            _one_step(eng, n)
        assert eng.declared == []
        assert eng.health()["engine_fatal"] is None
        assert eng.health()["unhealed_decode_failures"] == UNHEALED_LIMIT - 1

    def test_the_limit_is_at_least_two(self):
        assert UNHEALED_LIMIT >= 2, (
            "a limit of 1 would kill on the first post-heal failure, which is "
            "still within the range a transient command-buffer fault produces"
        )


class TestRecoveryResets:
    def test_a_decode_that_lands_clears_the_count(self):
        """Without this the escalation aims at the wrong thing: a slow drip of
        unrelated transients over a long run would eventually trip it."""
        eng = _engine([BOOM, BOOM, 0, BOOM, BOOM])
        _one_step(eng, 0)
        _one_step(eng, 1)
        assert eng.health()["unhealed_decode_failures"] == 1
        _one_step(eng, 2)  # a clean decode
        assert eng.health()["unhealed_decode_failures"] == 0
        _one_step(eng, 3)  # the first failure after a clean decode counts nothing
        assert eng.health()["unhealed_decode_failures"] == 0
        _one_step(eng, 4)
        assert eng.health()["unhealed_decode_failures"] == 1
        assert eng.declared == [] and eng.health()["engine_fatal"] is None


class TestTheBackendStopsTheProcess:
    def _backend(self, monkeypatch):
        import os

        from inference.backends.llama_cpp_backend import LlamaCppBackend

        b = LlamaCppBackend(
            schema_config(
                cache_strategy="batched",
                resources=SimpleNamespace(cpu_threads=1, max_concurrent_requests=1),
                app=SimpleNamespace(backend_timeout=0.2),
                model=SimpleNamespace(name="m", family="", n_ctx=4096),
            )
        )
        b.signalled = 0
        # Intercept the self-SIGTERM so the test process survives its own guard.
        monkeypatch.setattr(
            os, "kill", lambda *_a, **_k: setattr(b, "signalled", b.signalled + 1)
        )
        return b

    def test_it_shuts_the_process_down_once(self, monkeypatch):
        """Refusing work while still holding the weights does not protect the
        machine — releasing the memory is the only action that does."""
        b = self._backend(monkeypatch)
        b._declare_unservable(UNHEALED_LIMIT)
        b._declare_unservable(UNHEALED_LIMIT + 1)
        assert b._unservable is True and b.signalled == 1

    def test_warming_the_engine_wires_the_backends_hooks(self, monkeypatch):
        """_warm_batched is where the engine gets everything the backend
        owns; each unwired hook fails quietly. Without the rebuild every latch
        failure parks the engine instead of healing it; without the
        unservable hook the escalation above never stops the process; without
        the snapshot band's occupancy admission over-reports free cells (the
        2026-08-25 over-admission); and a seat sized at the pool's n_ctx
        rather than the per-stream ceiling lets one stream grow past the
        model's trained range; without the backend's served name a secondary's
        engine publishes its capacity as the primary's (2026-12-21); without
        the split watch a member lost while idle goes unseen (2026-12-22)."""
        from conftest import make_config
        from inference.backends.llama_cpp_backend import LlamaCppBackend
        from inference.batched_engine import PersonaHead

        b = LlamaCppBackend(
            make_config(
                model_extra={"n_ctx": 32768, "model_max_context": 8192},
                generation_extra={"token_record": False},  # no vocabulary here
            ),
            resident_name="paddle-ocr-vl",
        )
        b._primary_instance = SimpleNamespace(
            _n_ctx=32768, _ctx=object(), _seed=1, _model=object()
        )
        head = PersonaHead(name="default", seq=2, tokens=[1, 2])
        monkeypatch.setattr(b, "_pin_batched_heads", lambda: ({"default": head}, {}))
        b._split_watch = SimpleNamespace(lost=lambda: False)
        b._warm_batched()
        eng = b._engine
        try:
            assert eng._rebuild_fn == b._rebuild_batched_context
            assert eng.options.on_unservable == b._declare_unservable
            assert eng.options.split is b._split_watch
            assert eng.options.extra_occupancy == b._batched_band_occupancy
            assert eng.options.extra_occupancy_by_key == b._batched_band_by_key
            assert eng._seats == b._engine_seats and len(eng._seats) == 2
            assert [s._n_ctx for s in eng._seats] == [8192, 8192]
            assert eng._persona_heads == {"default": head}
            assert eng.options.model_name == "paddle-ocr-vl"
        finally:
            eng.shutdown()

    def test_health_reports_the_engines_counts(self, monkeypatch):
        b = self._backend(monkeypatch)
        b._engine = SimpleNamespace(
            health=lambda: {},
            h_head_reads=0,
            h_decode_failures=3,
            h_latch_heals=2,
            h_unhealed_decode_failures=1,
            _flow_pins={},
            h_flow_builds=0,
            h_flow_hits=0,
            h_flow_evicts=0,
        )
        b._h_decode_failures = 1  # a vision context's
        info = b.get_health_status()
        assert info["decode_failures"] == 4
        assert info["latch_heals"] == 2
        assert info["unhealed_decode_failures"] == 1
        assert info["unservable"] is False


class TestItIsVisibleToClients:
    def test_health_exposes_the_decode_signals(self):
        """The agent-side watchdog reads health. An unservable backend it
        cannot see is one it will keep sending work to."""
        from api.graphql_api import HealthStatus

        for f in ("decode_failures", "unhealed_decode_failures", "unservable"):
            assert f in HealthStatus.__annotations__
