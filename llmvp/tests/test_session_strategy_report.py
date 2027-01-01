"""The effective session KV strategy must be a REPORTED FACT, not an inference.

WHY THIS EXISTS. hy3-reap-200b ran a full 2h tier arm on the full-replay path,
paying O(n^2) session re-prefill — 60.8% of run wall clock at the 58-minute mark
— and nothing in any log said so. The path had to be reverse-engineered from
`static=0 tok` buried in a generation line, and the one fact that would have
settled whether the flat path was even AVAILABLE (`memory_can_shift()`) had never
been queried, because the gate that asks ran only when resident was REQUESTED.

Three states must stay distinguishable, because only one of them is a bug:
  - never requested          -> resident inactive, and that may be correct
  - requested and denied     -> silent fallback, the OPEN_TASKS §4 wrinkle
  - requested and granted    -> flat
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from inference.backends.llama_cpp_backend import LlamaCppBackend
from conftest import schema_config  # noqa: E402


class ShiftCtx:
    """Context double whose can_shift answer is scripted."""

    def __init__(self, can_shift=True, raises=False, n_ctx_seq=0):
        self._can_shift = can_shift
        self._raises = raises
        self._n_ctx_seq = n_ctx_seq

    def int(self, key):
        return {"n_ctx_seq": self._n_ctx_seq}[key]

    def memory_can_shift(self):
        if self._raises:
            raise RuntimeError("binding does not expose memory_can_shift")
        return self._can_shift


def _backend(resident_requested=False) -> LlamaCppBackend:
    """The full profile asks for the resident cache; the restricted one never
    does."""
    config = SimpleNamespace(
        cache_strategy="batched" if resident_requested else "hybrid_batched",
        resources=SimpleNamespace(
            cpu_threads=1,
            max_concurrent_requests=1,
        ),
        app=SimpleNamespace(backend_timeout=0.2),
        model=SimpleNamespace(
            family="",
            n_ctx=4096,
            session_snapshot_max=0,
            flow_kv_cache=False,
            flow_kv_cache_max=4,
        ),
    )
    return LlamaCppBackend(schema_config(config))


def _with_ctx(backend, can_shift=True, raises=False, n_ctx=32768, n_seq_max=1):
    backend._primary_instance = SimpleNamespace(
        # a split cache: llama.cpp gives each sequence n_ctx / n_seq_max
        _ctx=ShiftCtx(can_shift, raises, n_ctx_seq=n_ctx // n_seq_max),
        context_params=SimpleNamespace(n_ctx=n_ctx, n_seq_max=n_seq_max),
    )
    return backend


class TestAskCanShift:
    def test_reports_the_arch_answer(self):
        b = _with_ctx(_backend(), can_shift=True)
        assert b._ask_can_shift() is True

    def test_reports_a_negative_answer(self):
        b = _with_ctx(_backend(), can_shift=False)
        assert b._ask_can_shift() is False

    def test_an_unaskable_question_is_none_not_false(self):
        """None means UNKNOWN. Collapsing it to False would publish a measured
        'this arch cannot' from a question that was never answered — the same
        class of error as reading absent trace content as a negative finding."""
        b = _with_ctx(_backend(), raises=True)
        assert b._ask_can_shift() is None

    def test_asking_does_not_require_having_requested(self):
        """The whole point: a config that does not ask for the resident cache
        (the restricted profile) still learns whether the flat path was
        available to it."""
        b = _with_ctx(_backend(resident_requested=False), can_shift=True)
        assert b._resident_requested is False
        assert b._ask_can_shift() is True


class TestEffectiveStrategy:
    def test_resident_when_active(self):
        b = _with_ctx(_backend(resident_requested=True))
        b._resident_active = True
        assert b._session_strategy() == "resident"

    def test_full_replay_when_resident_inactive(self):
        """Non-resident is full_replay by construction: the legacy save_state
        splice was deleted 2026-07-30 and its config key is refused."""
        b = _with_ctx(_backend())
        assert b._session_strategy() == "full_replay"

    def test_requested_but_denied_still_reports_the_path_it_landed_on(self):
        """The §4 wrinkle: the request was granted by config and refused by the
        arch. Strategy must name where it ACTUALLY landed, not what was asked."""
        b = _with_ctx(_backend(resident_requested=True), can_shift=False)
        b._resident_active = False  # what the gate would have set
        b._session_can_shift = False
        assert b._session_strategy() == "full_replay"


class TestStrategyLogLine:
    def _log(self, backend, caplog) -> str:
        with caplog.at_level(logging.INFO):
            backend._log_session_strategy()
        return "\n".join(r.getMessage() for r in caplog.records)

    def test_names_strategy_and_the_arch_answer(self, caplog):
        b = _with_ctx(_backend(), can_shift=True)
        b._session_can_shift = True
        out = self._log(b, caplog)
        assert "session strategy: full_replay" in out
        assert "memory_can_shift=True" in out

    def test_flags_a_flat_path_left_on_the_table(self, caplog):
        """hy3 exactly: quadratic re-prefill by omission, not by necessity. This
        is the line that makes the cost visible without a forensic dig."""
        b = _with_ctx(_backend(resident_requested=False), can_shift=True)
        b._session_can_shift = True
        out = self._log(b, caplog)
        assert "resident AVAILABLE but not enabled" in out

    def test_does_not_cry_wolf_when_the_arch_genuinely_cannot(self, caplog):
        b = _with_ctx(_backend(resident_requested=False), can_shift=False)
        b._session_can_shift = False
        out = self._log(b, caplog)
        assert "AVAILABLE but not enabled" not in out

    def test_unknown_is_not_reported_as_an_opportunity(self, caplog):
        """An unanswered question must not become an actionable claim."""
        b = _with_ctx(_backend(resident_requested=False), raises=True)
        b._session_can_shift = None
        out = self._log(b, caplog)
        assert "memory_can_shift=unknown" in out
        assert "AVAILABLE but not enabled" not in out

    def test_reports_the_fragmented_per_seq_window(self, caplog):
        """n_ctx_seq = n_ctx / n_seq_max is a silent context amputation when it
        bites (OLMo's 65k became 5,632/seq, 2026-07-22), so it is reported even
        when it is benign."""
        b = _with_ctx(_backend(), n_ctx=32768, n_seq_max=2)
        b._session_can_shift = True
        out = self._log(b, caplog)
        assert "n_ctx_seq=16384" in out

    def test_a_broken_context_does_not_break_the_load(self, caplog):
        """Telemetry must never be the reason a server fails to start."""

        class _Broken:
            def int(self, key):
                raise RuntimeError("the context cannot answer")

        b = _backend()
        b._primary_instance = SimpleNamespace(
            _ctx=_Broken(), context_params=SimpleNamespace(n_ctx=4096, n_seq_max=2)
        )
        out = self._log(b, caplog)
        assert "session strategy: full_replay" in out and "n_ctx_seq=0" in out

    def test_the_window_is_the_one_the_context_measured(self, caplog):
        """Not the display arithmetic n_ctx / n_seq_max, which misled once (it
        assumed /2 for a config the stock bands split /12): a unified cache
        gives every sequence the whole allocation."""
        b = _backend()
        b._primary_instance = SimpleNamespace(
            _ctx=ShiftCtx(n_ctx_seq=32768),
            context_params=SimpleNamespace(n_ctx=32768, n_seq_max=2),
        )
        b._session_can_shift = True
        assert "n_ctx_seq=32768" in self._log(b, caplog)


class _Model:
    """The loaded model as _settle_session_strategy reads it."""

    def __init__(self, flags=(), rope_type=0, n_swa=0):
        self.flags, self.rope_type, self.n_swa = set(flags), rope_type, n_swa

    def flag(self, name):
        return name in self.flags

    def int(self, key):
        return {"rope_type": self.rope_type, "n_swa": self.n_swa}[key]


def _settled(strategy, model, can_shift, *, swa_full=True, n_ctx=32768, seq=0):
    """A backend after _settle_session_strategy on ``model`` (a _Model) under
    cache_strategy ``strategy``; the primary's context answers ``can_shift``
    and gives each sequence ``seq`` cells (n_ctx when 0)."""
    b = LlamaCppBackend(
        schema_config(
            cache_strategy=strategy,
            resources=SimpleNamespace(cpu_threads=1, max_concurrent_requests=1),
            app=SimpleNamespace(backend_timeout=0.2),
            model=SimpleNamespace(family="", n_ctx=n_ctx, swa_full=swa_full),
        )
    )
    b._primary_instance = SimpleNamespace(
        _model=model,
        _ctx=ShiftCtx(can_shift, n_ctx_seq=seq or n_ctx),
        _n_ctx=n_ctx,
        context_params=SimpleNamespace(n_ctx=n_ctx, n_seq_max=1),
    )
    b._settle_session_strategy()
    return b


class TestTheLoadedModelSettlesTheStrategy:
    """What initialize() decides once the model is loaded
    (_settle_session_strategy). The M-RoPE exception is for ATTENTION caches:
    the GDN qwens and qwen4exp are IMROPE too, on a hybrid memory whose
    recurrent half refuses the tail seq_rm the resident purge, strip and
    window rely on (2026-09-22) -- granted there, it would hand a replay-only
    model the resident path. And a restricted profile full-replays whatever
    the arch answered."""

    @pytest.mark.parametrize(
        "strategy, model, can_shift, swa_full, resident, can_shift_after",
        [
            ("batched", _Model(), True, True, True, True),
            ("batched", _Model(rope_type=8), False, True, True, False),
            ("hybrid_batched", _Model({"hybrid"}, 40), False, False, False, False),
            ("hybrid_batched", _Model({"recurrent"}), True, False, False, False),
            ("windowed_batched", _Model(n_swa=4096), True, False, False, False),
        ],
        ids=["attention", "mrope-attention", "imrope-hybrid", "recurrent", "swa"],
    )
    def test_the_resident_cache_and_the_shift_answer(
        self, caplog, strategy, model, can_shift, swa_full, resident, can_shift_after
    ):
        with caplog.at_level(logging.INFO):
            b = _settled(strategy, model, can_shift, swa_full=swa_full)
        # the strategy line is said at every load, whatever was requested
        said = "resident" if resident else "full_replay"
        assert f"session strategy: {said}" in caplog.text
        assert b._resident_active is resident
        assert b._session_can_shift is can_shift_after
        assert b._is_hybrid is bool(model.flags)
        assert b._swa_window == (model.n_swa if not swa_full else 0)

    @pytest.mark.parametrize(
        "strategy, model, swa_full, full_window, swa_window",
        [
            ("batched", _Model(n_swa=128), True, 128, 0),
            ("batched", _Model(), True, 0, 0),
            ("hybrid_batched", _Model({"hybrid"}, 40, n_swa=1024), True, 0, 0),
            ("windowed_batched", _Model(n_swa=1024), False, 0, 1024),
        ],
        ids=["full-size", "no-window", "hybrid", "windowed"],
    )
    def test_the_full_profile_is_told_the_window_its_cuts_are_checked_against(
        self, strategy, model, swa_full, full_window, swa_window
    ):
        """swa_full sizes the window layers' cache; it does not make llama.cpp
        keep a cell its sequence has moved a window past (2027-01-01)."""
        b = _settled(strategy, model, swa_full, swa_full=swa_full)
        b._per_seq_window_streams = lambda: False
        ctx = SimpleNamespace(int={"n_rs_seq": 0}.__getitem__)
        profile = b._cache_profile(SimpleNamespace(_ctx=ctx))
        assert (profile.full_window, profile.swa_window) == (full_window, swa_window)

    @pytest.mark.parametrize(
        "strategy, model, can_shift, swa_full, refusal",
        [
            ("batched", _Model({"hybrid"}), True, True, "needs cache_strategy: hybrid"),
            ("hybrid_batched", _Model(), True, False, "names the restricted profile"),
            ("batched", _Model(), False, True, "needs the resident-seq cache"),
        ],
        ids=["hybrid-on-full", "restricted-on-attention", "full-cannot-shift"],
    )
    def test_a_profile_the_model_cannot_serve_is_refused(
        self, strategy, model, can_shift, swa_full, refusal
    ):
        with pytest.raises(RuntimeError, match=refusal):
            _settled(strategy, model, can_shift, swa_full=swa_full)

    def test_the_primary_is_clamped_to_its_true_per_seq_window(self):
        """Under kv_unified: false llama.cpp splits the allocation across
        sequences (n_ctx_seq ~ n_ctx / n_seq_max), and every guard keyed off
        the primary's _n_ctx, the TOTAL allocation, was blind to it: OLMo's
        65,536 -> 5,632 (its first design prompt failed to decode), qwen3.5's
        264,192 -> 22,016 (silent amputation), hy3's 2,730-cell window below
        its own 1,793-token static prefix (2026-07-29). The window is cached
        for the health read (test_n_ctx_seq_health_read.py)."""
        b = _settled("batched", _Model(), True, n_ctx=65536, seq=5632)
        p = b._primary_instance
        assert (p._n_ctx, p._n_ctx_seq, p._n_ctx_pool) == (5632, 5632, 5632)
        assert b.get_health_status()["n_ctx_seq"] == 5632


class TestInfoDict:
    def test_probe_can_read_the_verdict_without_parsing_logs(self):
        b = _with_ctx(_backend(resident_requested=False), can_shift=True)
        b._session_can_shift = True
        info = b.get_health_status()
        assert {
            k: info[k]
            for k in ("session_strategy", "session_can_shift", "resident_requested")
        } == {
            "session_strategy": "full_replay",
            "session_can_shift": True,
            "resident_requested": False,
        }

    def test_never_requested_and_requested_but_denied_are_distinguishable(self):
        never = _with_ctx(_backend(resident_requested=False), can_shift=False)
        never._session_can_shift = False
        denied = _with_ctx(_backend(resident_requested=True), can_shift=False)
        denied._session_can_shift = False
        # Same strategy, different diagnosis — only the second is a config bug.
        assert never._session_strategy() == denied._session_strategy()
        assert never._resident_requested != denied._resident_requested
