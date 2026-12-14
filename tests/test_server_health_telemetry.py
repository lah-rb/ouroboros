"""The server's cache/feature register, folded into the run's trace.

THE GAP (2026-07-30): flow_builds/hits/evicts/fallbacks, the strategy triple,
and context_refreshes lived ONLY in health and were never persisted. A finished
run therefore could not answer the questions it was most useful for — did the
flow cache actually fire, which substrate did this model land on, and did a
context refresh wipe the caches mid-run. The agent already queried health for
the watchdog and threw the answer away.

Two design rules are load-bearing and tested here:
  * an UNREPORTED register records NOTHING, never a zero — a zero is
    indistinguishable from "the flow cache never fired", which is the exact
    question this exists to answer
  * the summary reports the DELTA, because flowHits is cumulative over the
    server's lifetime and its absolute value says nothing about one run
"""

from __future__ import annotations

import pytest

from agent.trace import finalize_ledger, fold_event, new_ledger


def _ledger_with(*snaps: dict) -> dict:
    led = new_ledger()
    for s in snaps:
        fold_event(led, {"event_type": "health_sample", "health": s})
    return led


class TestTheDeltaIsThePoint:
    def test_counters_report_last_minus_first(self):
        led = _ledger_with(
            {"flowHits": 10, "flowBuilds": 2}, {"flowHits": 47, "flowBuilds": 9}
        )
        srv = finalize_ledger(led, 1000.0)["server"]
        assert srv["delta"]["flowHits"] == 37
        assert srv["delta"]["flowBuilds"] == 7

    def test_a_flag_that_is_on_but_never_fires_is_visible(self):
        """The finding this was built for: the band is allocated and unused."""
        led = _ledger_with({"flowHits": 5}, {"flowHits": 5})
        assert finalize_ledger(led, 1000.0)["server"]["delta"]["flowHits"] == 0

    def test_a_mid_run_refresh_is_flagged_as_a_comparability_warning(self):
        """A refresh wipes the flow band and demotes hot snapshots, so a run
        that took one is not measuring the same machine as one that did not."""
        led = _ledger_with({"contextRefreshes": 0}, {"contextRefreshes": 2})
        srv = finalize_ledger(led, 1000.0)["server"]
        assert srv["cache_wiped_mid_run"] is True

    def test_no_refresh_is_not_flagged(self):
        led = _ledger_with({"contextRefreshes": 3}, {"contextRefreshes": 3})
        assert finalize_ledger(led, 1000.0)["server"]["cache_wiped_mid_run"] is False


class TestUnsampledIsNotZero:
    def test_an_unsampled_run_reports_none(self):
        assert finalize_ledger(new_ledger(), 1000.0)["server"] is None

    def test_an_empty_snapshot_is_ignored_entirely(self):
        """cache_health() returns {} when the server does not report — that
        must not create a first/last pair of zeros."""
        led = _ledger_with({}, {})
        assert finalize_ledger(led, 1000.0)["server"] is None

    def test_one_sample_yields_the_triple_but_NO_delta(self):
        """A single sample makes first and last the same snapshot, so every
        counter differences to 0 — which reads as "the flow cache never fired"
        when the truth is "we never measured twice". The strategy triple is a
        constant and survives one sample; the delta must be withheld."""
        led = _ledger_with({"flowHits": 12, "sessionStrategy": "resident"})
        srv = finalize_ledger(led, 1000.0)["server"]
        assert srv["strategy"] == "resident"
        assert srv["delta"] is None, "a 1-sample delta would be a fabrication"
        assert srv["cache_wiped_mid_run"] is None
        assert srv["samples"] == 1


class TestTheStrategyTriple:
    def test_strategy_is_taken_from_health_not_config(self):
        """OPEN_TASKS §12: resident is a REQUEST the architecture can refuse,
        so the substrate a run actually used is knowable only from health."""
        led = _ledger_with(
            {
                "sessionStrategy": "full_replay",
                "sessionCanShift": False,
                "residentRequested": True,
                "flowHits": 0,
            },
            {
                "sessionStrategy": "full_replay",
                "sessionCanShift": False,
                "residentRequested": True,
                "flowHits": 0,
            },
        )
        srv = finalize_ledger(led, 1000.0)["server"]
        assert srv["strategy"] == "full_replay"
        assert srv["can_shift"] is False
        assert (
            srv["resident_requested"] is True
        ), "requested-and-refused must stay distinguishable from never-requested"

    def test_late_sample_wins_for_gauges(self):
        led = _ledger_with(
            {"nCtxSeq": 1024, "flowHits": 0}, {"nCtxSeq": 4096, "flowHits": 0}
        )
        assert finalize_ledger(led, 1000.0)["server"]["n_ctx_seq"] == 4096


class _Recording:
    """A LocalEffects whose inference client is ``client`` and whose trace
    events are recorded as well as emitted (widened by subclass, so every
    other path is the real one)."""

    @staticmethod
    def effects(tmp_path, client):
        from agent.effects.local import LocalEffects

        class Recorded(LocalEffects):
            async def emit_trace(self, event):
                self.events.append(event)
                await super().emit_trace(event)

        fx = Recorded(
            working_directory=str(tmp_path),
            history_mode="off",
            inference_factory=lambda **_: client,
        )
        fx.events = []
        return fx


class _Register:
    """The inference client's cache_health: ``answer`` each call (raised when
    it is an exception); records the calls."""

    def __init__(self, answer):
        self.answer = answer
        self.calls = 0

    async def cache_health(self):
        self.calls += 1
        if isinstance(self.answer, Exception):
            raise self.answer
        return dict(self.answer)


class TestTheSampler:
    """LocalEffects._maybe_sample_server_health, run (it is called once per
    inference). Its tests used to be a copy of its cadence rule and substring
    checks of its source; dropping the first sample (which the delta needs),
    or logging a failure at debug again, passed all of them (2026-12-13)."""

    @pytest.mark.asyncio
    async def test_the_first_call_and_every_nth_sample(self, tmp_path):
        from agent.effects.local import _HEALTH_SAMPLE_EVERY as every

        register = _Register({"flowHits": 3})
        fx = _Recording.effects(tmp_path, register)
        sampled = []
        for n in range(1, 8 * every + 1):
            before = register.calls
            await fx._maybe_sample_server_health()
            if register.calls > before:
                sampled.append(n)
        assert sampled == [1] + list(range(every, 8 * every + 1, every))

    @pytest.mark.asyncio
    async def test_a_register_reaches_the_trace_as_a_health_sample(self, tmp_path):
        from agent.trace import HealthSample

        fx = _Recording.effects(tmp_path, _Register({"flowHits": 3, "nCtxSeq": 4096}))
        await fx._maybe_sample_server_health()
        (event,) = fx.events
        assert isinstance(event, HealthSample)
        assert event.health == {"flowHits": 3, "nCtxSeq": 4096}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "answer", [{}, RuntimeError("register unreadable")], ids=["empty", "raises"]
    )
    async def test_a_failed_read_warns_once_and_never_raises(
        self, tmp_path, caplog, answer
    ):
        """Telemetry must not break a run, and must not fail quietly either:
        it logged at debug, and a construction bug was invisible for a sweep."""
        import logging

        from agent.effects.local import _HEALTH_SAMPLE_EVERY as every

        fx = _Recording.effects(tmp_path, _Register(answer))
        with caplog.at_level(logging.DEBUG, logger="agent.effects.local"):
            for _ in range(3 * every):
                await fx._maybe_sample_server_health()
        warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert len(warnings) == 1
        assert (warnings[0].exc_info is not None) is isinstance(answer, Exception)
        assert fx.events == []


class TestTheClientsRead:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "answer",
        [ConnectionError("refused"), {"errors": [{"message": "no health"}]}],
        ids=["transport-error", "graphql-error"],
    )
    async def test_cache_health_reads_a_bad_server_as_not_reported(self, answer):
        from agent.effects.inference import InferenceEffect

        class _Client:
            async def post(self, *a, **kw):
                if isinstance(answer, Exception):
                    raise answer

                class _A:
                    def raise_for_status(self):
                        return None

                    def json(self):
                        return answer

                return _A()

        fx = InferenceEffect(endpoint="http://unused")
        fx._client = _Client()
        assert await fx.cache_health() == {}


class TestTheEmissionPathItself:
    """THE TEST THAT WAS MISSING, and its absence cost a sweep.

    The first version of this module only fed `fold_event` a hand-built dict
    — `{"event_type": "health_sample", "health": {...}}` — which passes
    happily while the real emit site is broken. It WAS broken: it constructed
    `TraceEvent(..., payload={...})`, and TraceEvent has no `payload` field,
    so every call raised TypeError into a broad `except Exception` and the
    register was silently absent from every trace. Fixture and production
    disagreed, and only the fixture was tested.

    So: build the event the way the emit site builds it, and require that a
    real fold of a real serialized event reaches the ledger.
    """

    def test_healthsample_constructs_and_carries_the_register(self):
        from agent.trace import HealthSample

        ev = HealthSample(mission_id="m1", health={"flowHits": 3})
        assert ev.event_type == "health_sample"
        assert ev.health == {"flowHits": 3}

    def test_a_serialized_event_folds_into_the_ledger(self):
        """to_dict() is what the trace writer persists — fold what it emits,
        not what the test imagines it emits."""
        from agent.trace import HealthSample

        led = new_ledger()
        for hits in (4, 11):
            fold_event(led, HealthSample(health={"flowHits": hits}).to_dict())
        assert finalize_ledger(led, 1000.0)["server"]["delta"]["flowHits"] == 7
