"""
Unit tests for core/config.py and formats/ modules.
"""

import pytest
from pathlib import Path
from unittest.mock import patch
import yaml
import tempfile

from core.config import (
    ModelConfig,
    PromptConfig,
    KnowledgeConfig,
    Config,
    _read_pointer_file,
    _default_config_path,
    load_config,
    get_config,
    set_config,
)

# ── Config Model Tests ─────────────────────────────────────────────


def test_model_config_creation():
    """Test ModelConfig creation with valid data including family."""
    config_data = {
        "name": "test-model",
        "family": "harmony",
        "path": "/path/to/model.gguf",
        "n_ctx": 3000,
        "n_gpu_layers": -1,
        "seed": -1,
        "verbose": False,
        "flash_attention": True,
        "batch_size": 512,
    }
    model_config = ModelConfig(**config_data)
    assert model_config.name == "test-model"
    assert model_config.family == "harmony"
    assert str(model_config.path) == "/path/to/model.gguf"


def test_model_config_requires_family():
    """Test that ModelConfig requires family field."""
    with pytest.raises(Exception):
        ModelConfig(
            name="test",
            path="/tmp/test.gguf",
            n_ctx=4096,
            n_gpu_layers=-1,
            seed=-1,
            verbose=False,
        )


def test_prompt_config_defaults():
    """Test PromptConfig with new fields."""
    prompt_config = PromptConfig()
    assert prompt_config.persona_file is None
    assert prompt_config.tools_file is None


def test_prompt_config_with_files():
    """Test PromptConfig with persona and tools."""
    prompt_config = PromptConfig(
        persona_file="./knowledge/SOUL.md",
        tools_file="./knowledge/tools.txt",
    )
    assert str(prompt_config.persona_file) == "knowledge/SOUL.md"
    assert str(prompt_config.tools_file) == "knowledge/tools.txt"


def test_knowledge_config_no_source_path():
    """Test that KnowledgeConfig no longer has source_path."""
    config = KnowledgeConfig(tokens_bin="/tmp/tokens.bin", token_limit=32000)
    assert not hasattr(config, "source_path")
    assert str(config.tokens_bin) == "/tmp/tokens.bin"


# ── Config Discovery Tests ─────────────────────────────────────────


def test_read_pointer_file_no_file():
    """Test _read_pointer_file when pointer file doesn't exist."""
    with patch.object(Path, "is_file", return_value=False):
        result = _read_pointer_file()
        assert result is None


def test_read_pointer_file_empty():
    """Test _read_pointer_file with empty content."""
    with (
        patch.object(Path, "is_file", return_value=True),
        patch.object(Path, "read_text", return_value=""),
    ):
        result = _read_pointer_file()
        assert result is None


def test_default_config_path_no_pointer():
    """Test _default_config_path when no pointer file exists."""
    with patch.object(Path, "is_file", return_value=False):
        with pytest.raises(FileNotFoundError, match="No configuration file"):
            _default_config_path()


# ── Integration Tests ──────────────────────────────────────────────


def test_config_integration():
    """Test loading a configuration with the new schema."""
    test_config_data = {
        "app": {"host": "0.0.0.0", "port": 8000, "log_level": "info"},
        "model": {
            "name": "test-model",
            "family": "harmony",
            "path": "/tmp/test.gguf",
            "n_ctx": 3000,
            "n_gpu_layers": -1,
            "seed": -1,
            "verbose": False,
        },
        "prompt": {
            "persona_file": "./knowledge/SOUL.md",
        },
        "generation": {},
        "knowledge": {
            "tokens_bin": "/tmp/tokens.bin",
            "token_limit": 31000,
        },
        "resources": {"cpu_threads": 4, "max_concurrent_requests": 4},
        "logging": {"enabled": False, "directory": "./logs"},
    }

    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(test_config_data, f)
        temp_config_path = Path(f.name)

    try:
        loaded_config = load_config(temp_config_path)
        assert isinstance(loaded_config, Config)
        assert loaded_config.model.family == "harmony"
        assert loaded_config.prompt.persona_file is not None

        set_config(loaded_config)
        global_config = get_config()
        assert global_config == loaded_config
    finally:
        temp_config_path.unlink()


# ── Format Schema Tests ────────────────────────────────────────────


def test_format_schema_loading():
    """Test that format schemas load and validate."""
    from formats.registry import load_schema, available_families

    families = available_families()
    assert "harmony" in families
    assert "chatml" in families

    for family in families:
        schema = load_schema(family)
        assert schema.family == family
        assert schema.tokens.msg_open
        assert schema.tokens.gen_stop
        # THE REAL INVARIANT IS THAT TURNS ARE UNAMBIGUOUSLY DELIMITED, and
        # there are two ways to achieve it. Laguna (2026-07-26) closes every
        # role explicitly (<user>...</user>). Hunyuan-3 (2026-07-28) does not
        # close user or system turns AT ALL — its template emits
        # `user_token + content` and lets the NEXT role's opener delimit, so
        # the sequence is unambiguous without a closer anywhere but the
        # assistant turn, which ends on EOS.
        #
        # This was originally "no role closes with nothing", which the laguna
        # comment already justified relaxing once: forcing a generic msg_close
        # would push a fake value into a spec where it could leak into rendered
        # output. Hunyuan is the same argument one step further — inventing a
        # user-turn closer would inject a token the model never saw in
        # training. So the assertion follows the property instead of the shape.
        opener_delimited = all(
            (schema.role_tokens.get(r) or schema.tokens).msg_open
            for r in schema.roles
            if r != "system"  # hunyuan emits the system prompt bare after BOS
        )
        for role in schema.roles:
            rt = schema.role_tokens.get(role)
            closed = schema.tokens.msg_close or (rt and rt.msg_close)
            assert closed or opener_delimited, (
                f"{family}/{role} has no close token and the family does not "
                f"delimit turns by the next role's opener either — a rendered "
                f"conversation would run its turns together"
            )


def test_format_renderer_harmony():
    """Test Harmony format rendering."""
    from formats.registry import get_renderer, clear_cache

    clear_cache()
    r = get_renderer("harmony")

    # Pin the policy: get_config falls through to the ACTIVE production
    # config, whose "on" would route everything high. per_request + no
    # effort + no default_effort exercises the None -> 0 rule this asserts.
    from types import SimpleNamespace as _NS
    from unittest.mock import patch as _patch

    _cfg = _NS(
        model=_NS(thinking="per_request", thinking_available=True, default_effort=None)
    )
    with _patch("core.config.get_config", return_value=_cfg):
        # System + developer split
        output = r.render_system(persona="Test persona", date="2026-01-01")
    assert "<|start|>system<|message|>" in output
    assert "<|start|>developer<|message|>" in output
    # Channel directive comes from harmony.yaml's system_block.channel_directive.
    assert "# Valid channels: analysis, final" in output
    # None -> default_effort, unset -> 0 -> harmony's nearest point, 10 =
    # low (the 2026-08-03 rule: an unrouted request is a cheap request).
    assert "Reasoning: low" in output
    assert "Test persona" in output

    # User
    assert r.render_user("Hello") == "<|start|>user<|message|>Hello<|end|>"

    # Generation prompt — no channel token
    gen = r.render_generation_prompt()
    assert gen == "<|start|>assistant"

    # Stop tokens — completion mode stops on gen_stop plus fake user turn
    assert r.stop_tokens() == ["<|return|>", "<|start|>user"]
    # Session mode currently matches completion mode (the assistant
    # opener was removed after e75 — see stop_tokens() design note)
    assert r.stop_tokens(mode="session") == ["<|return|>", "<|start|>user"]

    # Delimiter pattern
    assert r.delimiter_pattern() == "<|channel|>final*<|message|>"

    # Turn transition
    assert r.render_turn_transition() == "<|end|>\n"

    # Developer override
    dev = r.render_developer("Reasoning: low")
    assert "<|start|>developer<|message|>Reasoning: low<|end|>" == dev


def test_format_renderer_chatml():
    """Test ChatML format rendering."""
    from formats.registry import get_renderer, clear_cache

    clear_cache()
    r = get_renderer("chatml")

    # System with persona (no developer split)
    output = r.render_system(persona="Test persona")
    assert "<|im_start|>system" in output
    assert "Test persona" in output
    assert "developer" not in output

    # User
    assert r.render_user("Hi") == "<|im_start|>user\nHi<|im_end|>"

    # Generation prompt includes <think> tag at a THINKING effort (high is
    # Step's top, 100). (An unrouted request takes default_effort, and the
    # ambient config varies with test order — pin both.)
    from types import SimpleNamespace as _NS0
    from unittest.mock import patch as _patch0

    _cfg0 = _NS0(
        model=_NS0(thinking="per_request", thinking_available=True, default_effort=None)
    )
    with _patch0("core.config.get_config", return_value=_cfg0):
        gen = r.render_generation_prompt(100)
    assert "<|im_start|>assistant" in gen
    assert "<think>" in gen

    # The think GATE (Step-3.7 mechanics) is each effort point's `think`:
    # 10 / 50 / 100 (low / medium / high) prefill the opener; the 0 point is
    # the probe-measured off state, which OMITS it.
    from types import SimpleNamespace as _NS
    from unittest.mock import patch as _patch

    _cfg = _NS(
        model=_NS(thinking="per_request", thinking_available=True, default_effort=None)
    )
    with _patch("core.config.get_config", return_value=_cfg):
        # REVISED 2026-08-03 (operator): low maps to STEP-LOW — shallow
        # thinking WITH the opener; suppression is mode "off"'s job and beats
        # the gate — and, since 2026-12-04, the 0 point's.
        assert "<think>" in r.render_generation_prompt(10)
        assert "<think>" in r.render_generation_prompt(50)
        assert "<think>" in r.render_generation_prompt(100)
        assert "<think>" not in r.render_generation_prompt(0)
        assert r.render_generation_prompt(0) == "<|im_start|>assistant\n"
    _off = _NS(model=_NS(thinking="off", thinking_available=True, default_effort=None))
    with _patch("core.config.get_config", return_value=_off):
        assert "<think>" not in r.render_generation_prompt(10)

    # Stop tokens — completion mode stops on im_end plus fake user turn
    assert r.stop_tokens() == ["<|im_end|>", "<|im_start|>user"]
    # Session mode currently matches completion mode (the assistant
    # opener was removed after e75 — see stop_tokens() design note)
    assert r.stop_tokens(mode="session") == ["<|im_end|>", "<|im_start|>user"]

    # Delimiter
    assert r.delimiter_pattern() == "</think>"

    # Developer override is empty for ChatML
    assert r.render_developer("anything") == ""


# ── default_effort / effort_points / the thinking_mode alias ───────


def _model_cfg(**overrides):
    base = {
        "name": "t",
        "family": "harmony",
        "path": "/tmp/m.gguf",
        "n_ctx": 4096,
        "n_gpu_layers": -1,
        "seed": -1,
        "verbose": False,
    }
    base.update(overrides)
    return ModelConfig(**base)


def test_thinking_mode_validation():
    """DEPRECATED ALIAS (transition): thinking_mode accepts the legacy names
    (+None), normalizes, rejects junk — and maps into default_effort through
    the one LEGACY_NAMES table."""
    assert _model_cfg().thinking_mode is None
    assert _model_cfg().default_effort is None  # -> 0 at resolution
    for level, effort in (
        ("none", 0),
        ("low", 10),
        ("medium", 50),
        ("high", 75),
        ("xhigh", 100),
        ("max", 100),
    ):
        m = _model_cfg(thinking_mode=level)
        assert (m.thinking_mode, m.default_effort) == (level, effort)
    # case-insensitive + whitespace normalization
    assert _model_cfg(thinking_mode=" High ").thinking_mode == "high"
    with pytest.raises(Exception):
        _model_cfg(thinking_mode="ultra")
    # default_effort is the real field: stated, it wins over the alias
    assert _model_cfg(thinking_mode="low", default_effort=90).default_effort == 90


def test_default_effort_validation():
    assert _model_cfg(default_effort=0).default_effort == 0
    assert _model_cfg(default_effort=100).default_effort == 100
    for bad in (-1, 101, "75", "high", True, 7.5):
        with pytest.raises(Exception):
            _model_cfg(default_effort=bad)


def test_effort_points_override_is_validated_by_the_format_shape():
    m = _model_cfg(
        effort_points=[
            {"at": 100, "think": True, "line": "high"},
            {"at": 0, "think": False, "line": ""},
        ]
    )
    assert [p.at for p in m.effort_points] == [0, 100]  # sorted
    for bad in (
        [],  # at least one point
        [{"at": 5, "think": True}, {"at": 5, "think": False}],  # duplicate at
        [{"at": 101, "think": True}],  # off the line
        [{"at": 5, "think": True, "lne": "typo"}],  # unknown key
        {"points": []},  # not the list shape
    ):
        with pytest.raises(Exception):
            _model_cfg(effort_points=bad)


def test_harmony_reasoning_driven_by_config():
    """Harmony's inline {reasoning} slot reflects the requested effort.
    None -> default_effort (unset -> 0) -> the nearest point, low (the
    2026-08-03 rule: an unrouted request is a cheap request)."""
    from formats.registry import get_renderer, clear_cache

    clear_cache()
    r = get_renderer("harmony")
    from types import SimpleNamespace as _NS
    from unittest.mock import patch as _patch

    _cfg = _NS(
        model=_NS(thinking="per_request", thinking_available=True, default_effort=None)
    )
    with _patch("core.config.get_config", return_value=_cfg):
        assert "Reasoning: high" in r.render_system(effort=75)
        assert "Reasoning: low" in r.render_system(effort=None)
    # default_effort (it was thinking_mode) is what an unrouted request gets
    _cfg.model.default_effort = 50
    with _patch("core.config.get_config", return_value=_cfg):
        assert "Reasoning: medium" in r.render_system(effort=None)
        assert "Reasoning: high" in r.render_system(effort=100)


def test_chatml_reasoning_prefix_gated():
    """Step/chatml render a top-of-system 'Reasoning:' prefix from the
    resolved point's line (low / medium / high at 10 / 50 / 100; the 0 point
    carries "low" so its head is the same length)."""
    from formats.registry import get_renderer, clear_cache

    clear_cache()
    r = get_renderer("chatml")

    from types import SimpleNamespace as _NS
    from unittest.mock import patch as _patch

    _cfg = _NS(
        model=_NS(thinking="per_request", thinking_available=True, default_effort=None)
    )
    # IDENTITY lines as of 2026-07-25 (revised after the blind boss panel):
    # each point renders Step's own dial word; all MUST stay equal-length so
    # the mid-session head splice remains legal.
    with _patch("core.config.get_config", return_value=_cfg):
        with_level = r.render_system(persona="P", effort=50)
        assert "Reasoning: medium" in with_level
        assert "Reasoning: high" in r.render_system(persona="P", effort=100)
        assert "Reasoning: low" in r.render_system(persona="P", effort=10)
        assert "Reasoning: low" in r.render_system(persona="P", effort=0)
        # prefix sits at the very top of the system content (before identity)
        assert with_level.index("Reasoning: medium") < with_level.index(
            "helpful assistant"
        )
        # None takes default_effort (unset -> 0): the line RENDERS at the
        # floor rather than disappearing. (The qwen family, split out of
        # this spec, has no Reasoning prefix at all — that is where the old
        # "no line for generic Qwen" property lives on.)
        without = r.render_system(persona="P", effort=None)
        assert "Reasoning: low" in without


def test_tekken_reasoning_mode_inert():
    """Binary families (Mistral/tekken) never render a Reasoning line — effort
    is the `thinking` bool, not a level."""
    from formats.registry import get_renderer, clear_cache

    clear_cache()
    r = get_renderer("tekken")
    assert "Reasoning:" not in r.render_system(persona="P", effort=100)


def test_format_renderer_assistant_history():
    """Test multi-turn assistant history rendering."""
    from formats.registry import get_renderer, clear_cache

    clear_cache()
    r = get_renderer("harmony")

    # With thinking — should produce two channel blocks
    history = r.render_assistant_history("Answer", thinking="Reasoning...")
    assert "<|channel|>analysis" in history
    assert "<|channel|>final" in history
    assert "Reasoning..." in history
    assert "Answer" in history

    # Without thinking — single final channel block
    history = r.render_assistant_history("Answer")
    assert "<|channel|>final" in history
    assert "<|channel|>analysis" not in history


# ── per-family reasoning settings on the effort line ───────────────────
#
# The caller asks for ONE integer, 0-100 (formats/effort.py). Each family
# places its native settings on that line (an `effort:` block); bimodal
# models (thinking on/off) are two points. Families wave 2 has not converted
# still declare the old canonical-level map (ReasoningSpec), which the
# TRANSITION SHIM (formats/schema._legacy_effort_spec) places on the line.
# Until 2026-12-04 an absent map was identity — harmony's behavior.


def test_harmony_effort_points_render_its_level_words():
    """Harmony (converted, gpt-oss: 10||50||100) renders the same words it
    rendered as an identity map, byte for byte, at the efforts that
    correspond to the old levels — and 100 / the legacy xhigh serve "high",
    never the literal "xhigh" gpt-oss was not trained on."""
    from formats.registry import get_renderer, clear_cache

    clear_cache()
    r = get_renderer("harmony")
    assert not hasattr(r.s, "reasoning")  # the old map is retired
    for effort, word in ((10, "low"), (50, "medium"), (75, "high"), (100, "high")):
        out = r.render_system(persona="P", effort=effort, date="2026-01-01")
        assert f"Reasoning: {word}\n" in out, (effort, out)
    for legacy, word in (("low", "low"), ("medium", "medium"), ("high", "high")):
        out = r.render_system(persona="P", reasoning=legacy, date="2026-01-01")
        assert f"Reasoning: {word}\n" in out, (legacy, out)
    assert "xhigh" not in r.render_system(persona="P", reasoning="xhigh")


def test_effort_points_substitute_family_text():
    """A declared point's line is the text the slot renders (it was the
    reasoning.levels map's text until 2026-12-04)."""
    from formats.schema import FormatSchema
    from formats.renderer import FormatRenderer

    spec = FormatSchema.model_validate(
        {
            "family": "probe",
            "tokens": {
                "msg_open": "<s>",
                "msg_content": "\n",
                "msg_close": "</s>",
                "gen_stop": "</s>",
                "history_close": "</s>",
            },
            "roles": {"system": "system", "user": "user", "assistant": "model"},
            "thinking": {"style": "inline_tags"},
            "system_block": {
                "template": "{reasoning_prefix}{persona}",
                "reasoning_prefix": "[{reasoning}]",
            },
            "effort": {
                "points": [
                    {"at": 10, "think": True, "line": "OFF"},
                    {"at": 50, "think": True, "line": "OFF"},
                    {"at": 100, "think": True, "line": "ON"},
                ]
            },
        }
    )
    r = FormatRenderer(spec)
    assert [(p.at, p.line) for p in spec.effort.points] == [
        (10, "OFF"),
        (50, "OFF"),
        (100, "ON"),
    ]
    assert "[ON]" in r.render_system(persona="P", effort=100)
    assert "[ON]" in r.render_system(persona="P", effort=75)  # tie -> 100
    # bimodal collapse: two points render the SAME text, so the backend
    # dedupes them to one pinned head rather than two.
    assert "[OFF]" in r.render_system(persona="P", effort=10)
    assert "[OFF]" in r.render_system(persona="P", effort=50)
    assert "[OFF]" in r.render_system(persona="P", effort=0)


def test_no_request_renders_a_name_literally():
    """Until 2026-12-04 an unmapped level FELL THROUGH as literal text
    ("[low]" from a map that only knew high) — the defect the effort line
    exists to end: the gate compared by rank while the head looked up by
    name, so xhigh on a map that stopped at high wrote "xhigh" into the
    system block. Now every request resolves to one of the family's own
    points; a junk value raises at the boundary instead of rendering."""
    from formats.schema import FormatSchema
    from formats.renderer import FormatRenderer

    spec = FormatSchema.model_validate(
        {
            "family": "probe2",
            "tokens": {
                "msg_open": "<s>",
                "msg_content": "\n",
                "msg_close": "</s>",
                "gen_stop": "</s>",
                "history_close": "</s>",
            },
            "roles": {"system": "system", "user": "user", "assistant": "model"},
            "thinking": {"style": "inline_tags"},
            "system_block": {
                "template": "{reasoning_prefix}{persona}",
                "reasoning_prefix": "[{reasoning}]",
            },
            # one native setting — the old map that only knew high
            "effort": {"points": [{"at": 100, "think": True, "line": "ON"}]},
        }
    )
    r = FormatRenderer(spec)
    assert "[ON]" in r.render_system(persona="P", effort=100)
    for legacy in ("none", "low", "medium", "xhigh", "max"):
        out = r.render_system(persona="P", reasoning=legacy)
        assert "[ON]" in out and f"[{legacy}]" not in out, (legacy, out)
    for effort in range(0, 101):
        assert "[ON]" in r.render_system(persona="P", effort=effort)
    with pytest.raises(ValueError):
        r.render_system(persona="P", reasoning="ultra")


# ── Gemma 4 golden test vs the official chat template ─────────────────
#
# formats/gemma.yaml previously modelled Gemma 3 (<start_of_turn> framing,
# "no system role") while gemma-4-31b.yaml was its only consumer — so Gemma 4
# was served with the wrong framing entirely. This pins our rendering against
# the REAL template (tests/fixtures/gemma4_chat_template.jinja, pulled from
# google/gemma-4-26B-A4B-it) so it cannot silently drift again.


def test_gemma4_rendering_matches_official_template():
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import patch

    jinja2 = pytest.importorskip("jinja2")
    tpl_path = (
        Path(__file__).resolve().parent / "fixtures" / "gemma4_chat_template.jinja"
    )
    if not tpl_path.is_file():
        pytest.skip("official gemma-4 template not banked")

    from formats.registry import get_renderer, clear_cache

    env = jinja2.Environment()
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(Exception(m))
    tpl = env.from_string(tpl_path.read_text())

    messages = [
        {"role": "system", "content": "PERSONA"},
        {"role": "user", "content": "Hello"},
    ]

    def render_ours(effort=None):
        clear_cache()
        r = get_renderer("gemma")
        # per_request: the per-turn on/off toggle lives in the request's
        # EFFORT (100 -> <|think|>, 0 -> padding), not the policy flag; "off"
        # would prefill the CLOSED empty thought channel and cancel the
        # <|think|> head.
        cfg = SimpleNamespace(
            model=SimpleNamespace(
                thinking="per_request", thinking_available=True, default_effort=None
            )
        )
        with patch("core.config.get_config", return_value=cfg):
            segs = r.render_system_segments(persona="PERSONA", effort=effort)
            system = "".join(s[0] if isinstance(s, tuple) else str(s) for s in segs)
            # Production (build_full_prompt) forwards the per-request effort
            # to the generation prompt too — that is where the think gate
            # lives, so the golden render must mirror it.
            # Spec owns BOS as of the 2026-08-03 fleet audit — the first
            # framing segment IS <bos>; prepending again doubles it.
            return system + r.render_user("Hello") + r.render_generation_prompt(effort)

    def render_official(enable_thinking):
        return tpl.render(
            messages=messages,
            bos_token="<bos>",
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            tools=None,
        )

    # ── Thinking ON (the 100 point; the old medium/high levels are 50 and
    # 75, which resolve to it — a tie goes to the higher point). With no
    # default_effort an UNROUTED request is 0, so the enabled branch needs
    # an effort. BYTE-EQUAL to the official enable_thinking branch,
    # generation prompt included. The old pinned deviation (prefilling the <|channel>thought
    # opener) claimed behavioral equivalence off a short-prompt probe; two
    # full tier runs (2026-08-03) falsified it — under production prompts
    # both 26B-A4B and 31b answered the off-distribution opener with an
    # immediate <channel|> close on EVERY turn, i.e. silent thinking-OFF.
    expected_on = render_official(True)
    for effort in (100, 75, 50):
        ours_on = render_ours(effort=effort)
        assert (
            ours_on == expected_on
        ), f"{effort}:\nexpected: {expected_on!r}\nours    : {ours_on!r}"

    # ── Thinking OFF — the 0 point (the router's old "low"). ONE remaining known
    # deviation: the off-state system slot is PADDED ("  \n",
    # token-length-matched to "<|think|>\n") so the mid-session head splice
    # stays legal; official emits nothing there. The generation prompt's
    # pre-closed empty channel now matches the official disabled branch
    # exactly.
    official_off = render_official(False)
    assert official_off.endswith("<|channel>thought\n<channel|>")
    expected_off = official_off.replace("<|turn>system\n", "<|turn>system\n  \n", 1)
    # None -> 0 with no default_effort; 10 (the legacy "low") is nearest 0.
    for effort in (0, 10, None):
        ours_off = render_ours(effort=effort)
        assert (
            ours_off == expected_off
        ), f"{effort}:\nexpected: {expected_off!r}\nours    : {ours_off!r}"


def test_gemma4_uses_turn_framing_not_gemma3():
    """Guard against a regression to the Gemma-3 spec."""
    from formats.registry import get_renderer, clear_cache

    clear_cache()
    r = get_renderer("gemma")
    assert r.s.tokens.msg_open == "<|turn>"
    assert "start_of_turn" not in r.s.tokens.msg_open
    assert r.s.roles.get("system") == "system"  # Gemma 4 HAS a system role
    assert r.s.traits.fold_system_into_first_user is False


def test_reasoning_prefix_survives_edge_trim():
    """A whitespace-padded reasoning prefix must NOT be eaten by the cosmetic
    edge-trim — otherwise the head-splice's equal-length check silently
    refuses every swap (fail-safe, but invisibly broken)."""
    from formats.schema import FormatSchema
    from formats.renderer import FormatRenderer

    spec = FormatSchema.model_validate(
        {
            "family": "probe3",
            "tokens": {
                "msg_open": "<s>",
                "msg_content": "\n",
                "msg_close": "</s>",
                "gen_stop": "</s>",
                "history_close": "</s>",
            },
            "roles": {"system": "system", "user": "user", "assistant": "model"},
            "thinking": {"style": "inline_tags"},
            "system_block": {
                "template": "{reasoning_prefix}{persona}",
                "reasoning_prefix": "{reasoning}\n",
            },
            # bimodal: the off-state is PADDED to keep both heads equal length
            "effort": {
                "points": [
                    {"at": 0, "think": False, "line": "  "},
                    {"at": 100, "think": True, "line": "<|think|>"},
                ]
            },
        }
    )
    r = FormatRenderer(spec)
    on = r.render_system(persona="P", effort=100)
    off = r.render_system(persona="P", effort=0)
    assert "<|think|>\n" in on
    assert "  \n" in off, f"padding was stripped: {off!r}"


# ── template-supplied BOS (tokens.bos) ────────────────────────────────
#
# Mistral GGUFs set tokenizer.ggml.add_bos_token=false, so llama.cpp does NOT
# prepend BOS — the chat template owns it. Our format layer had no BOS concept
# at all, so every Mistral prompt went out WITHOUT its sequence-start token.
# Live 2026-07-22: Mistral Medium 3.5 answered "What is 2+2?" with
# " the number of a$)bz20)b$n)5 ..." (character salad) BOS-less, and "4" once
# the BOS was restored — same model, same server, same prompt.


def test_tekken_declares_template_bos():
    from formats.registry import get_renderer, clear_cache

    clear_cache()
    r = get_renderer("tekken")
    assert r.s.tokens.bos == "<s>"
    segs = r.render_system_segments(persona="P")
    rendered = "".join(s[0] if isinstance(s, tuple) else str(s) for s in segs)
    assert rendered.startswith("<s>[SYSTEM_PROMPT]"), rendered[:60]
    # exactly once — a duplicated BOS is its own corruption
    assert rendered.count("<s>") == 1


@pytest.mark.parametrize("family", ["harmony", "chatml"])
def test_other_families_emit_no_bos(family):
    # gemma left this list 2026-08-03: its official template emits
    # {{ bos_token }} and the unsloth GGUFs set add_bos_token=false, so the
    # spec now declares <bos> (see formats/gemma.yaml) — same class as
    # tekken/hy3.
    """bos is opt-in: families whose tokenizer adds BOS itself must not get a
    duplicate, and their rendering must be unchanged by this feature."""
    from formats.registry import get_renderer, clear_cache

    clear_cache()
    r = get_renderer(family)
    assert r.s.tokens.bos == ""
    segs = r.render_system_segments(persona="P", date="2026-01-01")
    rendered = "".join(s[0] if isinstance(s, tuple) else str(s) for s in segs)
    assert not rendered.startswith("<s>")


def test_template_bos_per_model_override():
    """BOS is per-MODEL, not per-family: the two Mistral builds disagree
    despite identical tokenizer metadata (add_bos_token absent from both,
    same bos_id). Small-4 breaks WITH <s>, Medium-3.5 breaks WITHOUT it."""
    from formats.registry import get_renderer, clear_cache

    clear_cache()
    r = get_renderer("tekken")

    def head(emit_bos):
        segs = r.render_system_segments(persona="P", emit_bos=emit_bos)
        return "".join(s[0] if isinstance(s, tuple) else str(s) for s in segs)

    assert head(None).startswith("<s>")  # family default
    assert head(True).startswith("<s>")  # explicit on
    assert not head(False).startswith("<s>")  # explicit off wins
    assert head(False).startswith("[SYSTEM_PROMPT]")


def test_tekken_post_system_emits_valid_reasoning_effort():
    """The official template raises on any reasoning_effort outside
    none|high, so an unmapped/empty line would emit a malformed block.
    0-74 serve "none" (the old low AND medium), 75-100 "high"."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from formats.registry import get_renderer, clear_cache

    clear_cache()
    r = get_renderer("tekken")
    cfg = SimpleNamespace(
        model=SimpleNamespace(
            thinking="per_request", thinking_available=True, default_effort=None
        )
    )
    cases = (
        (None, "none"),
        (0, "none"),
        (10, "none"),
        (50, "none"),
        (74, "none"),
        (75, "high"),
        (100, "high"),
    )
    with patch("core.config.get_config", return_value=cfg):
        for effort, expected in cases:
            segs = r.render_system_segments(persona="P", effort=effort)
            j = "".join(s[0] if isinstance(s, tuple) else str(s) for s in segs)
            assert f'{{"reasoning_effort": "{expected}"}}' in j, (effort, j[-90:])
            assert r.render_generation_prompt(effort) == ""  # head-borne dial


# ── OLMo 3.1 golden test vs the GGUF-embedded template ────────────────
#
# OLMo is function-calling-trained: its template appends a no-functions
# capability declaration to every system message. Plain chatml omitted it
# (off-distribution system block) — formats/olmo.yaml adds it. Pin our
# rendering against the REAL template (tests/fixtures/olmo31_chat_template.jinja,
# extracted from the GGUF) so it cannot drift.


def test_olmo_rendering_matches_gguf_template():
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import patch

    jinja2 = pytest.importorskip("jinja2")
    tpl_path = (
        Path(__file__).resolve().parent / "fixtures" / "olmo31_chat_template.jinja"
    )
    if not tpl_path.is_file():
        pytest.skip("olmo GGUF template not banked")

    from formats.registry import get_renderer, clear_cache

    env = jinja2.Environment()
    tpl = env.from_string(tpl_path.read_text())
    official = tpl.render(
        messages=[
            {"role": "system", "content": "PERSONA"},
            {"role": "user", "content": "Hello"},
        ],
        add_generation_prompt=True,
        eos_token="<|endoftext|>",
    )

    clear_cache()
    r = get_renderer("olmo")
    cfg = SimpleNamespace(
        model=SimpleNamespace(
            thinking="per_request", thinking_available=True, default_effort=None
        )
    )
    with patch("core.config.get_config", return_value=cfg):
        segs = r.render_system_segments(persona="PERSONA")
        system = "".join(s[0] if isinstance(s, tuple) else str(s) for s in segs)
        ours = system + r.render_user("Hello") + r.render_generation_prompt()

    # Three pinned deviations (see formats/olmo.yaml header):
    #  1. identity line — our system template prefixes the generic identity
    #     before the persona; official passes system content through as-is.
    #  2. message boundaries — bare <|im_end|> without the trailing newline
    #     (chatml tokenization-boundary rationale).
    #  (A third pinned deviation — "<think>\n" with an appended newline —
    #  was REMOVED 2026-08-03: the fleet audit set open_tag_newline: false,
    #  so ours now ends at bare "<think>" exactly as the official template
    #  does.)
    expected = official.replace(
        "<|im_start|>system\nPERSONA",
        "<|im_start|>system\nYou are a helpful assistant.\nPERSONA",
        1,
    ).replace("<|im_end|>\n", "<|im_end|>")
    assert ours == expected, f"\nexpected: {expected!r}\nours    : {ours!r}"
    # The load-bearing details, asserted directly so a template rewrite
    # cannot silently drop them:
    assert (
        "You do not currently have access to any functions. <functions></functions>"
        in ours
    )


def test_pool_mode_rejects_high_concurrency():
    """The alternating pool allocates a full KV context per slot; the
    2026-07-24 crash was decode_mode silently defaulting to 'pool' with
    max_concurrent 32 (32 x 16GB contexts). Must fail at load."""
    import pytest as _pytest

    from core.config import load_config
    from pathlib import Path
    import tempfile
    import yaml as _yaml

    from core.config import resolve_config_path

    base = _yaml.safe_load(resolve_config_path("gpt-oss-120b-a5").read_text())
    base["resources"]["max_concurrent_requests"] = 32
    base["resources"]["decode_mode"] = "pool"
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        _yaml.dump(base, f)
        p = Path(f.name)
    try:
        with _pytest.raises(ValueError, match="PER SLOT"):
            load_config(p)
    finally:
        p.unlink()


def _load_variant(name: str, **edits):
    """Load configs/<name>.yaml with dotted-key edits applied, via a temp file."""
    from core.config import load_config
    from pathlib import Path
    import tempfile
    import yaml as _yaml

    from core.config import resolve_config_path

    base = _yaml.safe_load(resolve_config_path(name).read_text())
    for key, value in edits.items():
        section, field = key.split("__")
        base.setdefault(section, {})[field] = value
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        _yaml.dump(base, f)
        p = Path(f.name)
    try:
        return load_config(p)
    finally:
        p.unlink()


def test_tensor_split_refuses_a_multi_seat_pool():
    """split_mode tensor holds ONE llama context per model: llama.cpp aborts
    building a second (GGML_ASSERT in ggml-backend-meta, 2026-09-29, not
    memory). A pool builds one per seat, so 2 seats must fail at load."""
    import pytest as _pytest

    with _pytest.raises(ValueError, match="(?i)one llama context per model"):
        _load_variant(
            "gpt-oss-120b-a5",
            model__split_mode="tensor",
            resources__decode_mode="pool",
            resources__max_concurrent_requests=2,
        )


def test_tensor_split_allows_one_pool_seat_and_the_batched_engine():
    """One pool seat is one context; the batched engine is one context for
    every stream (tensor-split muse runs 8 seats this way)."""
    one = _load_variant(
        "gpt-oss-120b-a5",
        model__split_mode="tensor",
        resources__decode_mode="pool",
        resources__max_concurrent_requests=1,
    )
    assert one.model.split_mode == "tensor"
    many = _load_variant(
        "gpt-oss-120b-a5",
        model__split_mode="tensor",
        resources__decode_mode="batched",
        resources__max_concurrent_requests=8,
    )
    assert many.working_seats == 8


def test_backend_refuses_a_second_context_on_tensor_split(monkeypatch):
    """The runtime guard: raise (one failed request) before llama.cpp's
    assert aborts the server (every request dies)."""
    import sys
    import types

    import pytest as _pytest

    from inference.backends.llama_cpp_backend import LlamaCppBackend

    be = LlamaCppBackend.__new__(LlamaCppBackend)
    be.config = types.SimpleNamespace(
        model=types.SimpleNamespace(name="muse", split_mode="tensor")
    )
    with _pytest.raises(RuntimeError, match="one llama context per model"):
        be._create_vision_instance(object())
    # A pool seat (pool only, and the fork's: the fork-drop plan's stage 3
    # removes it) imports the fork's internals before it refuses; a stand-in
    # module keeps the fork itself out of the suite.
    fork = types.ModuleType("llama_cpp")
    fork.internals = types.ModuleType("llama_cpp.internals")
    monkeypatch.setitem(sys.modules, "llama_cpp", fork)
    with _pytest.raises(RuntimeError, match="a pool seat"):
        be._create_shared_instance(object())
    be.config.model.split_mode = "layer"
    be._refuse_second_context_on_tensor_split("anything")  # no-op off tensor


def test_max_concurrent_requests_is_optional_and_defaults_by_mode():
    """Uncapped by default as of 2026-07-26. Seats were measured nearly free
    (128 streams = ~2.7% of a 393k pool, ladder clean 1->128), so a fixed
    admission cap does no useful work — the real limiter is pool cells. The
    old default of 32 cost ~40% of achievable throughput.

    Pool mode is NOT uncapped: it allocates a full KV context per slot, which
    is how the 2026-07-24 machine crash happened.
    """
    from types import SimpleNamespace

    from core.config import (
        DEFAULT_BATCHED_SEATS,
        DEFAULT_POOL_SLOTS,
        resolve_working_seats,
    )

    batched = SimpleNamespace(max_concurrent_requests=None, decode_mode="batched")
    assert resolve_working_seats(batched) == DEFAULT_BATCHED_SEATS == 128

    pool = SimpleNamespace(max_concurrent_requests=None, decode_mode="pool")
    assert resolve_working_seats(pool) == DEFAULT_POOL_SLOTS == 1

    # an explicit value still pins the width — the machinery is kept
    pinned = SimpleNamespace(max_concurrent_requests=3, decode_mode="batched")
    assert resolve_working_seats(pinned) == 3


def test_laguna_family_renders_its_xml_framing_and_close_only_thinking(monkeypatch):
    """Laguna onboarding (2026-07-26). PREPARED but never rendered against the
    real model — the arch is absent from our b9860 llama.cpp build.

    Three things this pins, each of which burned a prior onboarding:
    - per-role XML framing (<user>...</user>), NOT chatml's <|im_start|>, so
      it is a real family rather than a chatml alias;
    - thinking ON prefills the OPEN tag (template: "<assistant>" + "<think>");
    - thinking OFF prefills the CLOSE TAG ALONE. A THIRD variant — step-3.7
      OMITS the opener, gemma-4 supplies a full empty block, laguna supplies
      close-only — so it cannot be inferred from the other families.

    NOTE: the first version of this test wrapped the thinking-OFF assertions in
    a signature check that silently skipped them, so mutating the close-only
    branch changed nothing. It drives the real config path now.
    """
    from types import SimpleNamespace

    import formats.renderer as rmod
    from formats.registry import clear_cache, get_renderer

    clear_cache()
    r = get_renderer("laguna")

    sys_block = r.render_system(persona="PERSONA")
    assert sys_block.startswith("<system>"), sys_block[:40]
    assert sys_block.endswith("</system>\n")
    assert "<|im_start|>" not in sys_block, "leaked chatml framing"

    def _cfg(thinking: bool):
        return SimpleNamespace(model=SimpleNamespace(thinking=thinking))

    monkeypatch.setattr(rmod, "get_config", lambda: _cfg(True), raising=False)
    import core.config as ccfg

    monkeypatch.setattr(ccfg, "get_config", lambda: _cfg(True))
    on = r.render_generation_prompt()
    assert on.startswith("<assistant>"), on[:40]
    assert "<think>" in on, f"thinking ON must prefill the opener: {on!r}"

    monkeypatch.setattr(ccfg, "get_config", lambda: _cfg(False))
    off = r.render_generation_prompt()
    assert "</think>" in off, f"thinking OFF must prefill the close tag: {off!r}"
    assert "<think>" not in off.replace("</think>", ""), (
        f"laguna must NOT supply an opener when thinking is off (that is the "
        f"gemma form, not this one): {off!r}"
    )


def test_laguna_gets_think_marker_handling_in_the_fsm():
    """The OLMo lesson, restated for the derivation refactor (2026-07-26).

    An unregistered thinking family used to fall to the unknown-family default
    and leave a "think>" residue at the head of extracted CONTENT — a
    SyntaxError as line 1 of a generated file — while capturing zero thinking.
    Registration was a manual two-place edit; it is now DERIVED from
    formats/laguna.yaml, so this asserts the OUTCOME rather than table
    membership: laguna must be treated exactly like chatml.
    """
    from core.fsm_labeller import _shape_for, _structural_cats_for, _ThinkShape

    assert _shape_for("laguna") is _ThinkShape.ANGLE
    assert _structural_cats_for("laguna") == _structural_cats_for("chatml")


# ── Hunyuan-3 golden test vs the GGUF-embedded template ───────────────
#
# The think dial was broken for a reason the gemma family already taught:
# the official template gates the GENERATION PROMPT on reasoning_effort
# (low/high prefill the opener, no_think prefills the pre-closed empty
# block, undefined renders a bare assistant token), and our serving ran
# thinking:false + no prefill flags = the UNDEFINED branch — so all levels
# behaved identically and the 2026-07-28 "dial does not work" conclusion
# measured an undelivered control. Also corrected here: bos was "" on the
# belief the template supplies it — but we replace the template, and the
# GGUF's add_bos_token is absent (BPE -> no auto-BOS), so sequences had no
# begin-of-sentence token at all. This pins ours byte-equal to the real
# template (tests/fixtures/hy3_chat_template.jinja, banked from the served GGUF) at
# every effort point, including the default.


def test_hy3_rendering_matches_official_template():
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import patch

    jinja2 = pytest.importorskip("jinja2")
    tpl_path = Path(__file__).resolve().parent / "fixtures" / "hy3_chat_template.jinja"
    if not tpl_path.is_file():
        pytest.skip("official hy3 template not banked")

    from formats.registry import get_renderer, clear_cache

    env = jinja2.Environment()
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(Exception(m))
    tpl = env.from_string(tpl_path.read_text())

    def render_official(effort):
        kw = {
            "messages": [
                {
                    "role": "system",
                    "content": "You are a helpful assistant.\nPERSONA",
                },
                {"role": "user", "content": "Hello"},
            ],
            "add_generation_prompt": True,
            "tools": None,
        }
        if effort is not None:
            kw["reasoning_effort"] = effort
        return tpl.render(**kw)

    clear_cache()
    r = get_renderer("hunyuan3")
    cfg = SimpleNamespace(
        model=SimpleNamespace(
            thinking="per_request", thinking_available=True, default_effort=None
        )
    )

    def render_ours(effort):
        with patch("core.config.get_config", return_value=cfg):
            segs = r.render_system_segments(persona="PERSONA", effort=effort)
            system = "".join(t for t, _ in segs)
            return system + r.render_user("Hello") + r.render_generation_prompt(effort)

    # effort -> the hy3 effort the official template must agree at. The old
    # routing table (operator, 2026-08-03: None/low -> no_think, medium ->
    # low, high -> high) at the efforts that correspond now: 0, 10, 100.
    # 50 and 75 (the legacy medium / high names) land on low and high.
    for effort, hy3_effort in (
        (None, "no_think"),  # no default_effort -> 0
        (0, "no_think"),
        (10, "low"),
        (50, "low"),
        (75, "high"),
        (100, "high"),
    ):
        ours, official = render_ours(effort), render_official(hy3_effort)
        assert ours == official, (
            f"effort={effort} vs hy3 {hy3_effort}:\n"
            f"ours    : {ours!r}\nofficial: {official!r}"
        )


def test_hy3_bos_is_the_real_token_and_thinking_gates():
    """The two corrected fields, pinned independently of the golden render."""
    from formats.registry import load_schema, clear_cache

    clear_cache()
    s = load_schema("hunyuan3")
    assert s.tokens.bos == "<｜hy_begin_of_sentence:opensource｜>"
    assert s.thinking.prefill_closed_when_disabled is True
    assert s.thinking.open_tag_newline is False
    # the gate: no_think closes it, hy3's low and high open it
    assert [(p.at, p.think, p.line) for p in s.effort.points] == [
        (0, False, "no_think"),
        (10, True, "low"),
        (100, True, "high"),
    ]


# ── Qwen 3.5/3.6 golden test vs the GGUF-embedded template ────────────
#
# Split out of chatml 2026-08-03 (fleet think-dial audit): under the shared
# spec a per-request `low` rendered a BARE assistant turn — qwen's official
# suppressed branch is '<think>\n\n</think>\n\n' and was never delivered
# (the hy3 undefined-branch class) — while step-3.7's Reasoning line rode
# along as off-template system text. formats/qwen.yaml owns qwen now.


def test_qwen_rendering_matches_official_template():
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import patch

    jinja2 = pytest.importorskip("jinja2")
    tpl_path = (
        Path(__file__).resolve().parent / "fixtures" / "qwen36_chat_template.jinja"
    )
    if not tpl_path.is_file():
        pytest.skip("official qwen3.6 template not banked")

    from formats.registry import get_renderer, clear_cache

    env = jinja2.Environment()
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(Exception(m))
    tpl = env.from_string(tpl_path.read_text())

    def render_official(enable_thinking):
        kw = {
            "messages": [
                {"role": "system", "content": "You are a helpful assistant.\nPERSONA"},
                {"role": "user", "content": "Hello"},
            ],
            "add_generation_prompt": True,
            "tools": None,
        }
        if enable_thinking is not None:
            kw["enable_thinking"] = enable_thinking
        return tpl.render(**kw)

    clear_cache()
    r = get_renderer("qwen")
    cfg = SimpleNamespace(
        model=SimpleNamespace(
            thinking="per_request", thinking_available=True, default_effort=None
        )
    )

    def render_ours(effort):
        with patch("core.config.get_config", return_value=cfg):
            segs = r.render_system_segments(persona="PERSONA", effort=effort)
            system = "".join(t for t, _ in segs)
            return system + r.render_user("Hello") + r.render_generation_prompt(effort)

    # The 100 point (the old medium/high: 50, 75 resolve to it) -> official
    # enabled; the 0 point (the old low: 10 resolves to it) AND None (no
    # default_effort -> 0) -> official DISABLED. (Production qwen configs run
    # thinking: "on", which serves the top point -> enabled.)
    for effort in (50, 75, 100):
        ours, official = render_ours(effort), render_official(True)
        assert (
            ours == official
        ), f"effort={effort}:\nours    : {ours!r}\nofficial: {official!r}"
    for effort in (0, 10, None):
        ours, official = render_ours(effort), render_official(False)
        assert (
            ours == official
        ), f"{effort}/suppressed:\nours    : {ours!r}\nofficial: {official!r}"
    assert "<think>\n\n</think>\n\n" in ours  # the exact suppressed bytes


# ── Qwen 3.8 ──────────────────────────────────────────────────────────
# 3.8 keeps 3.6's binary <think> prefill and ADDS an independent three-level
# reasoning_effort dial rendered as a sentence atop the system message —
# exactly the "Reasoning-effort line" that formats/qwen.yaml correctly denies
# for 3.5/3.6. Hence its own family. Two facts this test exists to pin:
# medium emits NOTHING (the neutral baseline), and the template aliases
# high -> xhigh itself, so both canonical names render the xhigh sentence.


def test_qwen38_rendering_matches_official_template():
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import patch

    jinja2 = pytest.importorskip("jinja2")
    tpl_path = (
        Path(__file__).resolve().parent / "fixtures" / "qwen38_chat_template.jinja"
    )
    if not tpl_path.is_file():
        pytest.skip("official qwen3.8 template not banked")

    from formats.registry import get_renderer, clear_cache

    env = jinja2.Environment()
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(Exception(m))
    tpl = env.from_string(tpl_path.read_text())

    def render_official(*, effort=None, enable_thinking=None):
        kw = {
            "messages": [
                {"role": "system", "content": "You are a helpful assistant.\nPERSONA"},
                {"role": "user", "content": "Hello"},
            ],
            "add_generation_prompt": True,
            "tools": None,
        }
        if effort is not None:
            kw["reasoning_effort"] = effort
        if enable_thinking is not None:
            kw["enable_thinking"] = enable_thinking
        return tpl.render(**kw)

    clear_cache()
    r = get_renderer("qwen38")
    cfg = SimpleNamespace(
        model=SimpleNamespace(
            thinking="per_request", thinking_available=True, default_effort=None
        )
    )

    def render_ours(effort):
        with patch("core.config.get_config", return_value=cfg):
            segs = r.render_system_segments(persona="PERSONA", effort=effort)
            system = "".join(t for t, _ in segs)
            return system + r.render_user("Hello") + r.render_generation_prompt(effort)

    # Effort axis: our effort (the old level's) -> the official effort it
    # must reproduce. 75 and 100 (high, xhigh) collapse because the TEMPLATE
    # aliases them (not us); 50 (medium) collapses onto low because the
    # official neutral measured near-xhigh depth live (8,939 vs 10,180 mean
    # CoT tokens on the first tier arm) — the family has no genuine middle,
    # and the bimodal-collapse convention maps the planning tier onto the
    # elastic brief sentence rather than the unbounded neutral.
    for effort, official_effort in (
        (10, "low"),
        (50, "low"),
        (75, "xhigh"),
        (100, "xhigh"),
    ):
        ours, official = render_ours(effort), render_official(effort=official_effort)
        assert (
            ours == official
        ), f"effort={effort}:\nours    : {ours!r}\nofficial: {official!r}"

    # No effort renders the official NEUTRAL baseline any more — if 50 ever
    # renders it again, planning-tier steps silently regain near-xhigh
    # depth. The neutral is asserted structurally: the official medium form
    # carries no effort sentence, and none of our thinking renders reproduce
    # it.
    neutral_official = render_official(effort="medium")
    assert "Reasoning effort is set to" not in neutral_official
    for effort in range(0, 101):
        assert render_ours(effort) != neutral_official, effort
    # ...and the dial still moves: brief != deep.
    assert render_ours(50) == render_ours(10) != render_ours(100)

    # low is SHALLOW, not off — the opener is still prefilled.
    assert render_ours(10).endswith("<|im_start|>assistant\n<think>\n")
    assert "brief and focused" in render_ours(10)

    # Thinking-off is the other axis, and carries NO effort sentence. Since
    # 2026-12-04 it is the 0 point, byte-equal to the official form (and
    # the default: no default_effort -> 0).
    off = render_official(enable_thinking=False)
    assert off.endswith("<think>\n\n</think>\n\n")
    assert "Reasoning effort is set to" not in off
    assert render_ours(0) == off, f"\nours    : {render_ours(0)!r}\nofficial: {off!r}"
    assert render_ours(None) == off


def test_genprompt_newline_audit_families():
    """laguna / glm4 / olmo-think official genprompts carry NO newline after
    the opener (templates f0ae8663 / 257e6e85 / 0c4c4e49); ours matched the
    generic '<think>\n' convention until the 2026-08-03 audit."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from formats.registry import get_renderer, clear_cache

    clear_cache()
    cfg = SimpleNamespace(
        model=SimpleNamespace(
            thinking="per_request", thinking_available=True, default_effort=None
        )
    )
    with patch("core.config.get_config", return_value=cfg):
        # per_request + the 100 point = the enabled branch (None -> 0, off)
        assert (
            get_renderer("laguna").render_generation_prompt(100) == "<assistant><think>"
        )
        assert (
            get_renderer("glm4").render_generation_prompt(100) == "<|assistant|><think>"
        )
        olmo = get_renderer("olmo").render_generation_prompt(100)
        assert olmo.endswith("<think>") and not olmo.endswith("<think>\n")
    # disabled forms: laguna/glm4 close-only, unchanged by the newline knob
    cfg_off = SimpleNamespace(model=SimpleNamespace(thinking=False))
    with patch("core.config.get_config", return_value=cfg_off):
        clear_cache()
        assert get_renderer("laguna").render_generation_prompt().endswith("</think>")
        assert get_renderer("glm4").render_generation_prompt().endswith("</think>")


# ── DeepSeek-V4 golden test vs the GGUF-embedded template ─────────────
#
# INTAKE 2026-08-03. Every prior family that shipped broken did so because
# nobody rendered it against its own template: tekken's `thinking: true`
# lied for weeks, gemma served <|think|> as literal bytes on every run, hy3
# served the undefined-effort branch with no BOS. This test renders the
# real template and asserts ours matches byte-for-byte at every level.
#
# It already earned its place: it caught the generation prompt rendering
# '<｜assistant｜>' where the template says '<｜Assistant｜>' — the family's
# roles were spelled lower-case, producing an off-distribution token
# sequence that no log would have shown.


def _deepseek4_official(**kw):
    """Render the banked GGUF template. Skips if it is not present."""
    import re
    from pathlib import Path

    import pytest

    tpl_path = Path(__file__).parent / "fixtures" / "deepseek4_chat_template.jinja"
    if not tpl_path.exists():
        pytest.skip("deepseek4 template not banked")
    jinja2 = pytest.importorskip("jinja2")
    src = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", tpl_path.read_text())
    env = jinja2.Environment(keep_trailing_newline=True)
    env.globals["strftime_now"] = lambda f: "2026-08-03"
    return env.from_string(src).render(
        messages=[
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "Q?"},
        ],
        add_generation_prompt=True,
        **kw,
    )


def _deepseek4_renderer(monkeypatch, policy="per_request"):
    from types import SimpleNamespace

    import core.config as ccfg
    from formats.registry import clear_cache, get_renderer

    cfg = SimpleNamespace(
        model=SimpleNamespace(
            thinking=policy, thinking_available=True, family="deepseek4"
        )
    )
    monkeypatch.setattr(ccfg, "get_config", lambda: cfg)
    clear_cache()
    return get_renderer("deepseek4")


def test_deepseek4_rendering_matches_official_template(monkeypatch):
    r = _deepseek4_renderer(monkeypatch)
    # The template supplies no BOS and the GGUF sets add_bos_token=false, so
    # we DECLARE one (see formats/deepseek4.yaml). Compare on the remainder.
    bos = "<｜begin▁of▁sentence｜>"
    # The old levels at the efforts that correspond now: none/low -> 0,
    # medium -> 75 (the HIGH paragraph), high -> 100 (MAX); 10 -> off too.
    for level, kw in (
        (None, dict(thinking=False)),
        (0, dict(thinking=False)),
        (10, dict(thinking=False)),
        (75, dict(thinking=True)),
        (100, dict(thinking=True)),
    ):
        ours = r.render_system(persona="SYS", effort=level) + r.render_user("Q?")
        ours += r.render_generation_prompt(level)
        assert ours.startswith(bos), f"{level}: BOS must lead — {ours[:30]!r}"
        official = _deepseek4_official(**kw)
        # high/max prepend an effort paragraph to the system block; compare
        # the structural tail, which is what the dial actually changes.
        assert ours[len(bos) :].endswith(
            official[-40:]
        ), f"level {level}: ours {ours[-40:]!r} != official {official[-40:]!r}"


def test_deepseek4_thinking_dial_is_close_only_when_off(monkeypatch):
    """Laguna's third suppression form: the disabled branch prefills the
    CLOSE tag ALONE — no opener — and the enabled branch prefills the
    opener. Getting this backwards is silent thinking-OFF."""
    r = _deepseek4_renderer(monkeypatch)
    off = r.render_generation_prompt(0)
    on = r.render_generation_prompt(100)
    assert off == "<｜Assistant｜></think>", repr(off)
    assert on == "<｜Assistant｜><think>", repr(on)
    assert "<think>" not in off.replace("</think>", ""), "opener leaked into OFF"


def test_deepseek4_role_casing_is_exact(monkeypatch):
    """CASE IS LOAD-BEARING — '<｜Assistant｜>', never '<｜assistant｜>'."""
    r = _deepseek4_renderer(monkeypatch)
    assert r.render_user("x") == "<｜User｜>x"
    assert r.render_generation_prompt(None).startswith("<｜Assistant｜>")


def test_deepseek4_is_registered_in_the_fsm_labeller():
    """The OLMo lesson: an unregistered thinking family leaves a 'think>'
    residue at the head of extracted CONTENT. Registration is DERIVED from
    the format yaml — this asserts the outcome, not table membership."""
    from core.fsm_labeller import _shape_for, _structural_cats_for, _ThinkShape

    assert _shape_for("deepseek4") is _ThinkShape.ANGLE
    assert _structural_cats_for("deepseek4") == _structural_cats_for("chatml")


def test_deepseek4_ternary_depth_dial(monkeypatch):
    """OPERATOR WIRING 2026-08-03: the model is effectively TERNARY —
    off / high / max — because the template has a reasoning_effort branch
    for 'high' and 'max' and nothing else. Canonical levels compressed:
    none/low -> no thinking, medium -> HIGH directive, high -> MAX
    directive; on the effort line those are 0, 75 and 100 (DeepSeek's own
    high and max, as on deepseek41). Both HALVES must agree: the structural
    prefill (opener vs close-only) AND the prose directive prepended to the
    system block. Wiring one half only is how gemma shipped a dead dial."""
    r = _deepseek4_renderer(monkeypatch)

    for level in (None, 0, 10, 37):
        assert r.render_generation_prompt(level).endswith("</think>")
        body = r.render_system(persona="P", effort=level)
        assert "Reasoning Effort" not in body, f"{level} must add no directive"

    med = r.render_system(persona="P", effort=75)
    high = r.render_system(persona="P", effort=100)
    assert r.render_generation_prompt(75).endswith("<think>")
    assert r.render_generation_prompt(100).endswith("<think>")
    # the legacy medium (50) lands on the HIGH paragraph, as it rendered
    assert r.render_system(persona="P", effort=50) == med
    assert med.count("Reasoning Effort") == 1 and high.count("Reasoning Effort") == 1
    # medium -> the template's HIGH paragraph; high -> its MAX paragraph.
    assert "Absolute maximum with no shortcuts" in med, med[:80]
    assert "Beyond maximum" in high, high[:80]
    # The em-dash survived extraction (a naive unescape mangles it, and a
    # directive off by one character is off-distribution).
    assert "—" in high, "max directive lost its em-dash"
    assert med != high, "medium and high must not collapse to one directive"


class TestNemotronRendering:
    """Byte-parity with the official nemotron_h_moe template (2026-08-22).

    The family exists for ONE byte-level difference from qwen: the disabled
    branch is '<think></think>' with no inner blank line and no trailing
    newlines. A dial that renders off-template is a dial the model ignores —
    the defect class that cost gemma a full tier arm — so both branches are
    pinned here against the strings read out of the GGUF.
    """

    OFFICIAL_ENABLED = "<|im_start|>assistant\n<think>\n"
    OFFICIAL_DISABLED = "<|im_start|>assistant\n<think></think>"

    def _r(self):
        from formats.registry import get_renderer

        return get_renderer("nemotron")

    def test_enabled_branch_is_byte_exact(self):
        r = self._r()
        for effort in (50, 75, 100):  # the 100 point
            assert r.render_generation_prompt(effort) == self.OFFICIAL_ENABLED

    def test_disabled_branch_is_byte_exact_and_not_qwens(self):
        r = self._r()
        got = r.render_generation_prompt(0)
        assert got == self.OFFICIAL_DISABLED
        assert r.render_generation_prompt(10) == self.OFFICIAL_DISABLED
        # The specific way this could regress: inheriting qwen's literal.
        assert got != "<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def test_no_reasoning_effort_line(self):
        """The template is dial-less (binary enable_thinking). A 'Reasoning:'
        line would be step-3.7's mechanic, off-template here."""
        r = self._r()
        segs = r.render_system_segments(persona="P", effort=100, tools="")
        assert "Reasoning:" not in "".join(t for t, _ in segs)

    def test_turn_boundary_matches_the_template_loop(self):
        r = self._r()
        assert r.render_user("hello") == "<|im_start|>user\nhello<|im_end|>\n"


# ── DeepSeek-V4.1 golden test vs the GGUF-embedded template ───────────
#
# INTAKE 2026-12-04 (DeepSeek-V4.1-Flash-1017). The template is unsloth's
# port of the official encoding.py, banked at tests/fixtures/deepseek41_chat_template.jinja.
# Three things V4's family cannot express, each pinned here: the <｜System｜>
# opener, the numeric effort line written in thinking mode only (even with no
# system message, and never as an empty <｜System｜> in chat mode), and past
# turns rendered close-tag-only with their reasoning dropped.


def _deepseek41_template():
    from pathlib import Path

    import pytest

    tpl_path = Path(__file__).parent / "fixtures" / "deepseek41_chat_template.jinja"
    if not tpl_path.exists():
        pytest.skip("deepseek41 template not banked")
    jinja2 = pytest.importorskip("jinja2")
    env = jinja2.Environment(keep_trailing_newline=True)

    def _raise(msg):
        raise ValueError(msg)

    env.globals["raise_exception"] = _raise
    return env.from_string(tpl_path.read_text())


def _deepseek41_renderer(monkeypatch, policy="per_request"):
    from types import SimpleNamespace

    import core.config as ccfg
    from formats.registry import clear_cache, get_renderer

    cfg = SimpleNamespace(
        model=SimpleNamespace(
            thinking=policy, thinking_available=True, family="deepseek41"
        )
    )
    monkeypatch.setattr(ccfg, "get_config", lambda: cfg)
    clear_cache()
    return get_renderer("deepseek41")


# effort -> the template's own kwargs. The first four are the old levels at
# the efforts that correspond to them (the operator's deepseek4 wiring: none/
# low chat mode = 0, medium the template's "high" = 75, high its "max" = 100);
# the rest are NATIVE values inside the 1-100 range, which the template takes
# as an integer reasoning_effort.
_DS41_EFFORTS = (
    (None, dict(thinking=False)),  # no default_effort -> 0
    (0, dict(thinking=False)),
    (75, dict(thinking=True, reasoning_effort="high")),
    (100, dict(thinking=True, reasoning_effort="max")),
    (1, dict(thinking=True, reasoning_effort=1)),
    (37, dict(thinking=True, reasoning_effort=37)),
    (50, dict(thinking=True, reasoning_effort="low")),  # the template's "low"
)


def test_deepseek41_rendering_matches_official_template(monkeypatch):
    t = _deepseek41_template()
    r = _deepseek41_renderer(monkeypatch)
    for effort, kw in _DS41_EFFORTS:
        for persona in ("SYS", ""):
            ours = r.render_system(persona=persona, effort=effort)
            ours += r.render_user("Q?") + r.render_generation_prompt(effort)
            msgs = [{"role": "system", "content": persona}] if persona else []
            msgs += [{"role": "user", "content": "Q?"}]
            official = t.render(messages=msgs, add_generation_prompt=True, **kw)
            assert ours == official, f"{effort}/{persona!r}: {ours!r} != {official!r}"


def test_deepseek41_history_is_close_only_with_reasoning_dropped(monkeypatch):
    t = _deepseek41_template()
    r = _deepseek41_renderer(monkeypatch)
    for effort, kw in _DS41_EFFORTS:
        ours = r.render_system(persona="SYS", effort=effort) + r.render_user("Q?")
        ours += r.render_assistant_history("A1", thinking="R1")
        ours += r.render_user("Q2") + r.render_generation_prompt(effort)
        official = t.render(
            messages=[
                {"role": "system", "content": "SYS"},
                {"role": "user", "content": "Q?"},
                {"role": "assistant", "content": "A1", "reasoning_content": "R1"},
                {"role": "user", "content": "Q2"},
            ],
            add_generation_prompt=True,
            **kw,
        )
        assert ours == official, f"{effort}: {ours!r} != {official!r}"
    assert r.render_assistant_history("A1", thinking="R1") == (
        "<｜Assistant｜></think>A1<｜end▁of▁sentence｜>"
    )


def test_deepseek41_chat_mode_without_system_has_no_system_frame(monkeypatch):
    """omit_empty_system: '<｜System｜>' framing nothing is off-template."""
    r = _deepseek41_renderer(monkeypatch)
    assert r.render_system(persona="", effort=0) == "<｜begin▁of▁sentence｜>"
    on = r.render_system(persona="", effort=100)
    assert on.startswith("<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 100 (")
    assert on.endswith("reasoning)\n\n")


def test_deepseek41_dial_prefills(monkeypatch):
    r = _deepseek41_renderer(monkeypatch)
    assert r.render_generation_prompt(None) == "<｜Assistant｜></think>"
    assert r.render_generation_prompt(0) == "<｜Assistant｜></think>"
    for effort in (1, 37, 75, 100):
        assert r.render_generation_prompt(effort) == "<｜Assistant｜><think>"


def test_deepseek41_effort_is_native_inside_its_range(monkeypatch):
    """The effort line's own example (operator: "V4.1: 0-100"): every value
    in 1-100 is written as itself, in the template's words."""
    r = _deepseek41_renderer(monkeypatch)
    out = r.render_system(persona="SYS", effort=37)
    assert out == (
        "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 37 (range 1-100, the "
        "higher the value, the more thorough the reasoning)\n\nSYS"
    )
    point = r.resolve(37)
    assert (point.at, point.native, point.think) == (37, True, True)
    # The deprecated names map through LEGACY_NAMES — INSIDE the range, so a
    # legacy "low" thinks at 10 here (chat mode is effort 0).
    assert "Reasoning Effort: 10 (" in r.render_system(persona="", reasoning="low")
    assert "Reasoning Effort: 75 (" in r.render_system(persona="", reasoning="high")
    assert r.render_generation_prompt(reasoning="none") == "<｜Assistant｜></think>"


def test_deepseek41_is_registered_in_the_fsm_labeller():
    from core.fsm_labeller import _shape_for, _structural_cats_for, _ThinkShape

    assert _shape_for("deepseek41") is _ThinkShape.ANGLE
    assert _structural_cats_for("deepseek41") == _structural_cats_for("chatml")


# ── GLM-5 golden test vs the GGUF-embedded template ───────────────────
#
# INTAKE 2026-12-06 (GLM-5.3-Flash, unsloth UD-Q4_K_XL), banked at
# tests/fixtures/glm5_chat_template.jinja. What glm4's family cannot express, each pinned
# here: the effort line in a system block of its own (written on every render,
# and alone when there is no system message), a generation prompt that always
# opens <think>, the think pair before every past answer, and no turn closer.


# TWO templates share the family. GLM-5.3 (the full model, arch glm-dsa; intake
# 2026-12-07, banked at tests/fixtures/glm_dsa_chat_template.jinja) differs from Flash's
# only where a message carries media: it has no image / video / audio markers
# and writes a <reminder> instead. Text renders byte for byte the same, and
# these tests hold both to that.
_GLM5_TEMPLATES = ("glm5_chat_template.jinja", "glm_dsa_chat_template.jinja")


def _glm5_template(name="glm5_chat_template.jinja"):
    from pathlib import Path

    import pytest

    tpl_path = Path(__file__).parent / "fixtures" / name
    if not tpl_path.exists():
        pytest.skip(f"{name} not banked")
    jinja2 = pytest.importorskip("jinja2")
    # the template uses {% break %}
    env = jinja2.Environment(
        keep_trailing_newline=True, extensions=["jinja2.ext.loopcontrols"]
    )
    return env.from_string(tpl_path.read_text())


def _glm5_renderer(monkeypatch, policy="per_request"):
    from types import SimpleNamespace

    import core.config as ccfg
    from formats.registry import clear_cache, get_renderer

    cfg = SimpleNamespace(
        model=SimpleNamespace(
            thinking=policy,
            thinking_available=True,
            family="glm5",
            default_effort=None,
        )
    )
    monkeypatch.setattr(ccfg, "get_config", lambda: cfg)
    clear_cache()
    return get_renderer("glm5")


# effort -> the template's own kwargs. The template knows low / high / max and
# reads anything else, and an unset effort, as max; there is no off form, so 0
# is its Low, and an effort between two points goes to the nearer one.
_GLM5_EFFORTS = (
    (0, dict(reasoning_effort="low")),
    (10, dict(reasoning_effort="low")),
    (50, dict(reasoning_effort="high")),
    (75, dict(reasoning_effort="high")),
    (90, dict(reasoning_effort="max")),
    (100, dict(reasoning_effort="max")),
    (100, dict()),  # the template's own default
)


@pytest.mark.parametrize("template_name", _GLM5_TEMPLATES)
def test_glm5_rendering_matches_official_template(monkeypatch, template_name):
    t = _glm5_template(template_name)
    r = _glm5_renderer(monkeypatch)
    for effort, kw in _GLM5_EFFORTS:
        for persona in ("SYS", ""):
            ours = r.render_system(persona=persona, effort=effort)
            ours += r.render_user("Q?") + r.render_generation_prompt(effort)
            msgs = [{"role": "system", "content": persona}] if persona else []
            msgs += [{"role": "user", "content": "Q?"}]
            official = t.render(messages=msgs, add_generation_prompt=True, **kw)
            assert ours == official, f"{effort}/{persona!r}: {ours!r} != {official!r}"


@pytest.mark.parametrize("template_name", _GLM5_TEMPLATES)
def test_glm5_history_keeps_the_think_pair_and_has_no_closer(
    monkeypatch, template_name
):
    t = _glm5_template(template_name)
    r = _glm5_renderer(monkeypatch)
    for thinking in ("R1", None):
        ours = r.render_system(persona="SYS", effort=100) + r.render_user("Q?")
        ours += r.render_assistant_history("A1", thinking=thinking)
        ours += r.render_user("Q2") + r.render_generation_prompt(100)
        past = {"role": "assistant", "content": "A1"}
        if thinking:
            past["reasoning_content"] = thinking
        official = t.render(
            messages=[
                {"role": "system", "content": "SYS"},
                {"role": "user", "content": "Q?"},
                past,
                {"role": "user", "content": "Q2"},
            ],
            add_generation_prompt=True,
        )
        assert ours == official, f"{thinking}: {ours!r} != {official!r}"
    assert r.render_assistant_history("A1") == "<|assistant|><think></think>A1"
    assert r.render_assistant_history("A1", thinking="R1") == (
        "<|assistant|><think>R1</think>A1"
    )
    assert r.render_turn_transition() == ""


def test_glm5_effort_block_stands_alone_without_a_system_message(monkeypatch):
    """reasoning_block_sep: the second <|system|> opens the system message's
    block, so with no system message it must not be written."""
    r = _glm5_renderer(monkeypatch)
    assert r.render_system(persona="", effort=100) == (
        "[gMASK]<sop><|system|>Reasoning Effort: Max"
    )
    assert r.render_system(persona="SYS", effort=10) == (
        "[gMASK]<sop><|system|>Reasoning Effort: Low<|system|>SYS"
    )
    # the role token is FRAMING (a control token), the persona content
    segs = r.render_system_segments(persona="SYS", effort=75)
    assert ("<|system|>", True) in segs and ("SYS", False) in segs


def test_glm5_always_opens_thinking_and_stops_on_its_three_terminators(monkeypatch):
    r = _glm5_renderer(monkeypatch)
    for effort in (None, 0, 10, 50, 75, 100):
        assert r.render_generation_prompt(effort) == "<|assistant|><think>"
        assert r.prefills_think_opener(effort) is True
    stops = r.stop_tokens()
    for tok in ("<|endoftext|>", "<|user|>", "<|observation|>"):
        assert tok in stops, (tok, stops)


def test_glm5_is_registered_in_the_fsm_labeller():
    from core.fsm_labeller import _shape_for, _structural_cats_for, _ThinkShape

    assert _shape_for("glm5") is _ThinkShape.ANGLE
    assert _structural_cats_for("glm5") == _structural_cats_for("glm4")


def test_reasoning_block_sep_defaults_off():
    """Opt-in: every other family's system block renders as before."""
    from formats.schema import SystemBlockSpec

    assert SystemBlockSpec(template="{persona}").reasoning_block_sep == ""


def test_omit_empty_system_and_history_close_only_default_off():
    """The two new switches are opt-in: every other family renders as before."""
    from formats.schema import ThinkingSpec, TraitsSpec

    assert TraitsSpec().omit_empty_system is False
    assert ThinkingSpec(style="inline_tags").history_close_only is False
