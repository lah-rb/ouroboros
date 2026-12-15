"""The tekken family's settings line is switched per model (2026-12-14, the owner: "Give the family a switch for
the line since I still consider it maintained").

formats/tekken.yaml writes ``[MODEL_SETTINGS]{"reasoning_effort": ...}[/MODEL_SETTINGS]`` after the system block
(``system_block.post_system``) and marks it per model (``post_system_per_model: true``); each config of the family
states whether its model's template writes it (``model.post_system_line``, required). The two templates, banked
under tests/fixtures/ from the GGUF headers (2026-12-14):

- mistral_medium35_chat_template.jinja (unsloth/Mistral-Medium-3.5-128B-GGUF, IQ4_XS): writes the line before the
  first user message; [MODEL_SETTINGS] and [/MODEL_SETTINGS] are control tokens 36 and 37 of its vocabulary.
- devstral2_chat_template.jinja (byteshape/Devstral-Small-2-24B-Instruct-2512-GGUF, IQ4_XS-4.04bpw): no such line,
  no such token.

Each model's head is pinned against its own template, from the real config through the static head builder's own
renderer call (preprocessing/builder.py: the resolved resting point, template_bos).
"""

from __future__ import annotations

import logging
from pathlib import Path

import jinja2
import pytest
import yaml
from conftest import make_config  # noqa: E402
from pydantic import ValidationError

from core import config as C
from core.config import Config
from formats.effort import resolve_effort
from formats.registry import _FORMATS_DIR, clear_cache, get_renderer, load_schema
from formats.schema import FormatSchema

FIXTURES = Path(__file__).resolve().parent / "fixtures"
PERSONA = "You are a mineralogist."
MISTRAL_MEDIUM = "mistral-medium-3.5-128b.yaml"
DEVSTRAL = "devstral-2-small-24b.yaml"


def _config(name: str) -> Config:
    raw, _base, _ovr = C._resolve_raw_config(
        C.CONFIGS_DIR / name, logging.getLogger("test"), apply_n_ctx=False
    )
    return C._build_config(raw)


def _head(cfg: Config, effort=None) -> str:
    """The static head as preprocessing/builder.py renders it, then the first
    user turn and the generation prompt."""
    clear_cache()
    r = get_renderer(cfg.model.family).for_config(cfg.model)
    point = resolve_effort(r.s, effort, model_cfg=cfg.model)
    segs = r.render_system_segments(
        persona=PERSONA, effort=point, emit_bos=cfg.model.template_bos
    )
    return (
        "".join(t for t, _ in segs)
        + r.render_user("Name a carbonate.")
        + r.render_generation_prompt(point)
    )


def _template(fixture: str, system: str, **kw) -> str:
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)

    def _raise(message):
        raise jinja2.exceptions.TemplateError(message)

    env.globals["raise_exception"] = _raise
    env.globals["strftime_now"] = lambda fmt: "14-12-2026"
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": "Name a carbonate."},
    ]
    src = (FIXTURES / fixture).read_text(encoding="utf-8")
    return env.from_string(src).render(messages=messages, **kw)


# what the family's system template makes of the persona
SYSTEM = f"You are a helpful assistant.\n{PERSONA}"


@pytest.mark.parametrize("effort,native", [(None, "none"), (0, "none"), (100, "high")])
def test_mistral_mediums_head_is_its_template_with_the_settings_line(effort, native):
    cfg = _config(MISTRAL_MEDIUM)
    assert cfg.model.post_system_line is True
    ours = _head(cfg, effort)
    assert ours == _template(
        "mistral_medium35_chat_template.jinja", SYSTEM, reasoning_effort=native
    )


def test_mistral_mediums_resting_head_is_byte_identical_to_before_the_switch():
    """The head mistral-medium-3.5-128b served before 2026-12-14 (its resting
    point, default_effort 10 -> "none"), byte for byte."""
    assert _head(_config(MISTRAL_MEDIUM)) == (
        f"<s>[SYSTEM_PROMPT]{SYSTEM}[/SYSTEM_PROMPT]"
        '[MODEL_SETTINGS]{"reasoning_effort": "none"}[/MODEL_SETTINGS]'
        "[INST]Name a carbonate.[/INST]"
    )


@pytest.mark.parametrize("effort", [None, 0, 50, 100])
def test_devstrals_head_is_its_template_with_no_settings_line(effort):
    cfg = _config(DEVSTRAL)
    assert cfg.model.post_system_line is False
    ours = _head(cfg, effort)
    assert ours == _template(
        "devstral2_chat_template.jinja", SYSTEM, bos_token="<s>", eos_token="</s>"
    )
    assert "[MODEL_SETTINGS]" not in ours


def test_the_switch_and_not_the_thinking_flag_keeps_the_line_out():
    """Devstral's head carried no line before the switch too: its config's
    thinking_available false resolves an empty line. The switch states the
    model's own fact, so a Devstral that could think still writes none, and a
    model that writes the line keeps it whatever its effort."""
    cfg = _config(DEVSTRAL)
    thinking = cfg.model.model_copy(
        update={"thinking_available": True, "thinking": "per_request"}
    )
    for effort in (0, 50, 100):
        r = resolve_effort(load_schema("tekken"), effort, model_cfg=thinking)
        assert r.line == "", effort
    with_line = thinking.model_copy(update={"post_system_line": True})
    assert resolve_effort(load_schema("tekken"), 100, model_cfg=with_line).line == (
        "high"
    )


# ── the config states it, validated against the family ───────────────


def test_a_tekken_config_must_state_whether_its_template_writes_the_line():
    with pytest.raises(ValidationError, match="post_system_line is required"):
        make_config({"family": "tekken"})
    for stated in (True, False):
        cfg = make_config({"family": "tekken", "post_system_line": stated})
        assert cfg.model.post_system_line is stated


@pytest.mark.parametrize("family", ["harmony", "hunyuan3", "inkling", "qwen"])
def test_a_family_whose_line_is_not_per_model_refuses_the_switch(family):
    """hunyuan3 and inkling have a post_system line that every model of the
    family writes; harmony and qwen have none."""
    with pytest.raises(ValidationError, match="post_system_line is stated"):
        make_config({"family": family, "post_system_line": True})


# ── the format states whether its line is per model ───────────────────


def _tekken_raw() -> dict:
    return yaml.safe_load((_FORMATS_DIR / "tekken.yaml").read_text(encoding="utf-8"))


def test_a_family_with_a_post_system_line_states_its_scope():
    raw = _tekken_raw()
    del raw["system_block"]["post_system_per_model"]
    with pytest.raises(ValidationError, match="post_system_per_model is required"):
        FormatSchema.model_validate(raw)


def test_a_family_without_a_post_system_line_refuses_the_scope():
    raw = yaml.safe_load((_FORMATS_DIR / "qwen.yaml").read_text(encoding="utf-8"))
    raw["system_block"]["post_system_per_model"] = True
    with pytest.raises(ValidationError, match="no post_system line"):
        FormatSchema.model_validate(raw)


def test_a_per_model_line_is_the_familys_only_effort_slot():
    """A model without the line resolves an empty line, which would also
    silence another slot."""
    raw = _tekken_raw()
    raw["system_block"]["reasoning_prefix"] = "Reasoning: {reasoning}\n"
    with pytest.raises(ValidationError, match="another effort slot"):
        FormatSchema.model_validate(raw)


def test_a_render_with_no_stated_switch_writes_no_line():
    """A loaded tekken config always states the switch; a render that has
    none to read (no config, tooling) writes the line for no model."""
    clear_cache()
    for model_cfg in (None, make_config().model):  # the test config: harmony
        r = resolve_effort(load_schema("tekken"), 100, model_cfg=model_cfg)
        assert r.line == "", model_cfg
