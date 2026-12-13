"""Qwen3 deliberation-orbit mitigations (dev/qwen3_loop_research.md).

Three layers, each opt-in per config so other models' sampling is
untouched: a widened penalty window + DRY sampler passthrough in the
backend's generate kwargs, and a one-shot degeneration retry at the
vendor recovery recipe (temp 1.0 + presence 1.5) in the session layer.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from conftest import make_config
from core.session_manager import SessionManager
from inference.backends.llama_cpp_backend import LlamaCppBackend
from inference.repetition import DegenerateGenerationError

DRY_GEN = {
    "penalty_last_n": 2048,
    "dry_multiplier": 0.8,
    "dry_base": 1.75,
    "dry_allowed_length": 2,
    "dry_penalty_last_n": -1,
}


# ── backend kwargs passthrough ─────────────────────────────────────────


def test_generate_kwargs_default_omits_dry_and_window():
    backend = LlamaCppBackend(make_config())
    kwargs = backend._build_generate_kwargs(0.7)
    assert "dry_multiplier" not in kwargs
    assert "penalty_last_n" not in kwargs  # library default (64) untouched


def test_generate_kwargs_pass_dry_and_window_when_configured():
    backend = LlamaCppBackend(make_config(generation_extra=DRY_GEN))
    kwargs = backend._build_generate_kwargs(0.7)
    assert kwargs["penalty_last_n"] == 2048
    assert kwargs["dry_multiplier"] == 0.8
    assert kwargs["dry_base"] == 1.75
    assert kwargs["dry_allowed_length"] == 2
    assert kwargs["dry_penalty_last_n"] == -1


def test_generate_kwargs_dry_defaults_fill_in():
    backend = LlamaCppBackend(make_config(generation_extra={"dry_multiplier": 0.5}))
    kwargs = backend._build_generate_kwargs(0.7)
    assert kwargs["dry_multiplier"] == 0.5
    assert kwargs["dry_base"] == 1.75
    assert kwargs["dry_allowed_length"] == 2
    assert kwargs["dry_penalty_last_n"] == -1


@pytest.mark.parametrize("setting", [{"dry_base": 0.0}, {"dry_allowed_length": 0}])
def test_a_dry_setting_of_zero_is_refused_at_load(setting):
    """A zero here was once served as the default (1.75 / 2) without a word;
    the schema refuses it instead."""
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        make_config(generation_extra={"dry_multiplier": 0.8, **setting})


# ── qwen configs actually carry the posture ────────────────────────────


def _qwen_config_paths() -> "list[Path]":
    """Every qwen config on disk, DISCOVERED rather than enumerated.

    The hardcoded list broke the suite when an experimental config was retired
    (qwen3-next-coder-80b-a3-jit, 2026-07-27: an old JIT mechanism no longer
    relevant). A test whose job is "the posture is present wherever it should
    be" should not also assert which experiments exist — retiring a config is
    a normal act, and making it a test failure taxes exactly the kind of
    cheap experimentation the configs directory is for.

    Discovery also fixes the inverse bug the list had: a NEW qwen config was
    silently unchecked until someone remembered to add it here.
    """
    from pathlib import Path

    from core.config import kind_configs

    root = Path(__file__).resolve().parents[1] / "configs"
    # family folders included (2026-10-15: a flat glob silently dropped every qwen family)
    return [p for p in kind_configs("", root) if p.name.startswith("qwen")]


def _qwen_ids() -> "list[str]":
    return [p.stem for p in _qwen_config_paths()]


def test_there_are_qwen_configs_to_check():
    """Guard the guard: a glob that matches nothing would make every posture
    assertion below vacuously pass."""
    assert _qwen_config_paths(), "no qwen configs found — the glob is wrong"


@pytest.mark.parametrize("path", _qwen_config_paths(), ids=_qwen_ids())
def test_qwen_configs_carry_loop_posture(path):
    from pathlib import Path

    from core.config import Config, _load_raw_with_inheritance

    # Resolve `extends:` before validating. The posture properties are
    # inheritable and SHOULD be inherited — a variant config that differs
    # only in path/name carries the base's loop mitigations by definition.
    # Reading the raw file instead made every extends-based qwen config fail
    # this guard on missing required keys, which reads as "the posture is
    # absent" when it is present via the base (2026-09-06,
    # qwen3-next-80b-a3 instruct variant).
    raw, _base, _over = _load_raw_with_inheritance(path, Path(path).parent)
    cfg = Config.model_validate(raw)
    gen = cfg.generation
    # DRY removed 2026-07-22 (isolation test): it converted the catchable
    # coherent orbit into an uncatchable noise-slot loop. The rest of the
    # posture stays — widened window, degen retry, vendor-floor temperature.
    assert not gen.dry_multiplier  # DRY OFF on qwen configs pending isolation
    assert gen.penalty_last_n == 2048
    assert gen.degen_retry_enabled is True
    assert (gen.temperature_floor or 0) >= 0.7  # orbit survives 0.5


# ── degeneration retry (session layer) ─────────────────────────────────


def make_manager(generation_extra: dict | None = None) -> SessionManager:
    backend = SimpleNamespace(
        config=make_config(
            model_extra={"family": "chatml"},
            generation_extra=generation_extra,
        )
    )
    return SessionManager(backend)


def install_turns(mgr, monkeypatch, outcomes):
    """Replace session_turn with a script: each entry is an exception to
    raise or a text to yield. Records (temperature, sampling_overrides)."""
    calls = []

    def fake_session_turn(
        session_id,
        prompt,
        max_tokens=256,
        temperature=0.7,
        grammar=None,
        raw=False,
        sampling_overrides=None,
        effort=None,
    ):
        outcome = outcomes[len(calls)]
        calls.append((temperature, sampling_overrides))

        async def agen():
            if isinstance(outcome, Exception):
                raise outcome
            yield outcome

        return agen()

    monkeypatch.setattr(mgr, "session_turn", fake_session_turn)
    monkeypatch.setattr("core.interaction_logger.log_raw_generation", lambda **k: None)
    monkeypatch.setattr("core.session_manager.log_interaction", lambda **k: None)
    # Pin the no-delimiter path: other test modules leave thinking-enabled
    # renderers/configs installed globally, which routes the raw text
    # through the FSM strip and empties it. The retry logic under test is
    # upstream of extraction.
    monkeypatch.setattr(
        "core.session_manager._get_format_renderer",
        lambda family: SimpleNamespace(delimiter_pattern=lambda: None),
    )
    return calls


def test_degen_retry_redrives_once_at_recovery_recipe(monkeypatch):
    mgr = make_manager(
        {
            "degen_retry_enabled": True,
            "penalty_last_n": 2048,
        }
    )
    calls = install_turns(
        mgr,
        monkeypatch,
        [DegenerateGenerationError("long-cycle repetition: test"), "recovered"],
    )

    async def main():
        return await mgr.session_turn_complete("s1", "prompt", 128, 0.5)

    text, tokens, cache = asyncio.run(main())
    assert text == "recovered"
    assert len(calls) == 2
    assert calls[0] == (0.5, None)  # first attempt: caller's sampling
    retry_temp, retry_overrides = calls[1]
    assert retry_temp == 1.0
    assert retry_overrides == {"presence_penalty": 1.5, "penalty_last_n": 2048}


def test_degen_retry_disabled_by_default(monkeypatch):
    mgr = make_manager()
    calls = install_turns(
        mgr, monkeypatch, [DegenerateGenerationError("degenerate: test")]
    )

    async def main():
        await mgr.session_turn_complete("s1", "prompt", 128, 0.5)

    with pytest.raises(DegenerateGenerationError):
        asyncio.run(main())
    assert len(calls) == 1


def test_degen_retry_gives_up_after_second_failure(monkeypatch):
    mgr = make_manager({"degen_retry_enabled": True})
    calls = install_turns(
        mgr,
        monkeypatch,
        [
            DegenerateGenerationError("degenerate: test"),
            DegenerateGenerationError("degenerate: again"),
        ],
    )

    async def main():
        await mgr.session_turn_complete("s1", "prompt", 128, 0.5)

    with pytest.raises(DegenerateGenerationError):
        asyncio.run(main())
    assert len(calls) == 2


def test_degen_retry_custom_recipe(monkeypatch):
    mgr = make_manager(
        {
            "degen_retry_enabled": True,
            "degen_retry_temperature": 0.9,
            "degen_retry_presence_penalty": 2.0,
        }
    )
    calls = install_turns(
        mgr,
        monkeypatch,
        [DegenerateGenerationError("degenerate: test"), "ok"],
    )

    async def main():
        return await mgr.session_turn_complete("s1", "prompt", 128, 0.5)

    text, _, _ = asyncio.run(main())
    assert text == "ok"
    assert calls[1][0] == 0.9
    assert calls[1][1]["presence_penalty"] == 2.0


@pytest.mark.parametrize(
    "generation, window",
    [
        ({"penalty_last_n": 4096}, 2048),  # the sampler's window is not the retry's
        ({}, 2048),  # unset sampler window: the retry's own default
        ({"penalty_last_n": 4096, "degen_retry_penalty_last_n": 1024}, 1024),
    ],
)
def test_degen_retry_widens_to_its_own_window(monkeypatch, generation, window):
    """penalty_last_n is the sampler's lookback (unset = the library's 64);
    the retry's window is degen_retry_penalty_last_n (2048). The retry read
    penalty_last_n, with 2048 standing in for an unset one."""
    mgr = make_manager({"degen_retry_enabled": True, **generation})
    calls = install_turns(
        mgr,
        monkeypatch,
        [DegenerateGenerationError("degenerate: test"), "ok"],
    )

    async def main():
        return await mgr.session_turn_complete("s1", "prompt", 128, 0.5)

    asyncio.run(main())
    assert calls[1][1]["penalty_last_n"] == window


@pytest.mark.parametrize(
    "field, value",
    [
        ("degen_retry_temperature", None),
        ("degen_retry_temperature", 0.0),
        ("degen_retry_presence_penalty", None),
        ("degen_retry_presence_penalty", 0.0),
        ("degen_retry_penalty_last_n", 0),
        ("repetition_max_run", None),
        ("repetition_max_run", 0),
        ("repetition_max_cycle_period", 0),
        ("repetition_min_cycle_reps", 0),
        ("session_temp_floor_after_turn", None),
        ("max_tokens_default", None),
        ("max_tokens_default", 0),
        ("temperature_default", None),
    ],
)
def test_a_generation_default_cannot_be_stated_away(field, value):
    """The schema states each of these defaults once. A null (or a 0 that the
    readers used to replace with their own default) is refused at load
    instead of being served as a value written in code."""
    from pydantic import ValidationError

    from core.config import GenerationConfig

    with pytest.raises(ValidationError, match=field):
        GenerationConfig(**{field: value})


def test_the_generation_defaults_are_the_schemas():
    from core.config import GenerationConfig

    gen = GenerationConfig()
    assert (gen.max_tokens_default, gen.temperature_default) == (256, 0.7)
    assert (
        gen.degen_retry_temperature,
        gen.degen_retry_presence_penalty,
        gen.degen_retry_penalty_last_n,
    ) == (1.0, 1.5, 2048)
    assert (
        gen.repetition_max_run,
        gen.repetition_max_cycle_period,
        gen.repetition_min_cycle_reps,
    ) == (48, 8, 12)
    assert gen.session_temp_floor_after_turn == 2
    assert gen.penalty_last_n is None  # the library's window
