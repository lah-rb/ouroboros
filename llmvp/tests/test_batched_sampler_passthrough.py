"""The batched sampler must forward every configured knob.

`_build_generate_kwargs` has emitted penalty_last_n and the DRY keys since the
qwen loop work, and the pool path (removed 2026-12-11) forwarded them to
Llama.generate(). `build_sampling_params` only ever read 8 fields, so on the
batched engine those mitigations were silently INERT — configured, logged,
and doing nothing. These tests pin the passthrough.

The sampling classes are ouro_llama's (ouro_llama/sampling.py), from the
suite's test binding (tests/conftest.py, ouro_test_binding); until 2026-12-11
an autouse fixture installed a fork config here and the fork's classes served.
"""

from types import SimpleNamespace

from inference.batched_engine import build_sampling_params
from inference.generate_options import GenerateOptions


def _params(**kwargs):
    base = {"temp": 0.7, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
    base.update(kwargs)
    return build_sampling_params(base, seed=1, fallback_seed=1)


class TestAlwaysSetKnobs:
    def test_core_sampling_knobs_survive(self):
        p = _params(repeat_penalty=1.05, presence_penalty=0.3)
        assert (p.temp, p.top_p, p.top_k, p.min_p) == (0.7, 0.95, 20, 0.0)
        assert p.repeat_penalty == 1.05
        assert p.presence_penalty == 0.3


class TestOptInKnobsReachTheSampler:
    def test_penalty_last_n_forwarded(self):
        assert _params(penalty_last_n=800).penalty_last_n == 800

    def test_dry_sampler_forwarded(self):
        p = _params(
            dry_multiplier=0.8,
            dry_base=1.75,
            dry_allowed_length=3,
            dry_penalty_last_n=-1,
        )
        assert p.dry_multiplier == 0.8
        assert p.dry_base == 1.75
        assert p.dry_allowed_length == 3
        assert p.dry_penalty_last_n == -1

    def test_penalty_freq_forwarded(self):
        assert _params(penalty_freq=0.4).penalty_freq == 0.4

    def test_logit_bias_becomes_llama_logit_bias_entries(self):
        p = _params(logit_bias={25: -100.0})
        assert len(p.logit_bias) == 1
        assert p.logit_bias[0].token == 25
        assert p.logit_bias[0].bias == -100.0


class TestUnconfiguredModelsAreUnchanged:
    def test_absent_knobs_keep_library_defaults(self):
        p = _params()
        assert p.dry_multiplier == 0.0  # DRY off
        assert p.penalty_freq == 0.0
        assert not p.logit_bias

    def test_explicit_none_is_ignored(self):
        p = _params(penalty_last_n=None, dry_multiplier=None, logit_bias=None)
        assert p.dry_multiplier == 0.0
        assert not p.logit_bias


def _submitted(options=GenerateOptions()):
    """The StreamRequest ``generate_async`` hands the engine for ``options``."""
    import asyncio

    from conftest import (
        SeatEngine as FakeEngine,
        seat_backend as _backend,
        wire_seats as _wire,
    )

    class _Engine(FakeEngine):
        def submit(self, req):
            self.submitted.append(req)
            req.out.finish()  # the stream ends at once, cleanly
            return "stream-1"

    be, engine = _backend(), _Engine()

    async def scenario():
        (seat,) = _wire(be, engine)
        return await be.generate_async(
            seat, [1, 2, 3], max_tokens=8, temperature=1.0, options=options
        )

    assert asyncio.run(scenario()) == ""
    (req,) = engine.submitted
    return req


class TestDegenRetryOverridesReachTheBatchedStream:
    """session_turn_complete's degeneration retry re-drives the turn with
    sampling_overrides (presence 1.5, a widened penalty window). The pool path
    merged them; _batched_stream dropped them (2026-12-11), so a batched retry
    ran at its temperature alone."""

    def test_overrides_are_merged_over_the_config_defaults(self):
        req = _submitted(
            GenerateOptions(
                sampling_overrides={"presence_penalty": 1.5, "penalty_last_n": 2048}
            )
        )
        kw = req.sampling_kwargs
        assert kw["presence_penalty"] == 1.5 and kw["penalty_last_n"] == 2048
        assert kw["temp"] == 1.0 and "reset" not in kw
        p = build_sampling_params(kw, seed=1, fallback_seed=1)
        assert (p.presence_penalty, p.penalty_last_n) == (1.5, 2048)
        # and a first attempt, with none, keeps the config's defaults
        kw = _submitted().sampling_kwargs
        assert kw["presence_penalty"] == 0.0 and "penalty_last_n" not in kw


class TestTheThinkBansReachTheBatchedStream:
    """A request's think-shut (qwen3.8 with its thinking off, 2026-11-27: a
    ``</think>`` mid-answer in 5-6 of 175) and think-hold (the laguna opener)
    ride GenerateOptions to the engine's stream, whose sampler then bans the
    close tag. The sampler builder's own tests start from the kwargs; this is
    the hop before them."""

    @staticmethod
    def _banned(params, token):
        class _Cand:
            def __init__(self, tid):
                self.id, self.logit = tid, 1.0

        arr = SimpleNamespace(data=[_Cand(t) for t in range(32)], size=32)
        (custom,) = params.custom_samplers
        custom.apply_func(arr)
        return [c.id for c in arr.data if c.logit <= -1e29] == [token]

    def test_think_shut_reaches_the_streams_sampler(self):
        req = _submitted(GenerateOptions(think_shut={"close_id": 19, "open_id": 18}))
        assert req.sampling_kwargs["think_shut"] == {"close_id": 19, "open_id": 18}
        p = build_sampling_params(req.sampling_kwargs, seed=1, fallback_seed=1)
        assert self._banned(p, 19)

    def test_think_hold_reaches_the_streams_sampler(self):
        req = _submitted(GenerateOptions(think_hold={"token_id": 21, "n": 4}))
        assert req.sampling_kwargs["think_hold"] == {"token_id": 21, "n": 4}
        p = build_sampling_params(req.sampling_kwargs, seed=1, fallback_seed=1)
        assert self._banned(p, 21)

    def test_a_request_with_neither_arms_nothing(self):
        req = _submitted()
        assert not {"think_shut", "think_hold"} & set(req.sampling_kwargs)
