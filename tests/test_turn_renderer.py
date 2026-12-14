"""Tests for agent/turn_renderer.py.

Step C migration, Phase 3.

Coverage areas:
  - Banner derivation for each response shape, plus override
  - Section source dispatch: ref / template / literal / dynamic template
  - Conditional omission when ref resolves empty, required override
  - Title prepending — default off, enabled via `title`
  - Envelope rendering for json_document with x-example
  - Envelope for unsupported shapes raises (intentional Phase 3 placeholder)
  - Template file loading, caching, malformed-template diagnostics
  - Substitution patterns compatible with PromptRenderer
"""

from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import pytest

from typing import get_args

from agent.models import TurnDefinition
from agent.schema_registry import SchemaNotFoundError, SchemaRegistry
from agent.turn_renderer import _BANNERS as SHAPE_BANNERS
from agent.turn_renderer import TurnRenderError, TurnRenderer

# ──────────────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────────────


@pytest.fixture
def prompts_dir(tmp_path: Path) -> Path:
    """Create a minimal turn-format template tree for tests."""
    (tmp_path / "personas").mkdir()
    (tmp_path / "personas" / "env_detector.yaml").write_text(dedent("""
            id: personas/env_detector
            content: |
              ---ACT AS---
              You are a project environment detection module.
              ---END---
            """).strip())
    (tmp_path / "set_env").mkdir()
    (tmp_path / "set_env" / "project_scan.yaml").write_text(dedent("""
            id: set_env/project_scan
            content: |
              ## Project files
              Working directory: {input.working_directory}

              {context.project_file_list}
            """).strip())
    (tmp_path / "set_env" / "detect_tooling_rules.yaml").write_text(dedent("""
            id: set_env/detect_tooling_rules
            content: |
              Determine validation commands for each file extension.
            """).strip())
    # Alternate kind-specific templates for the dynamic-ref test
    (tmp_path / "patch").mkdir()
    (tmp_path / "patch" / "rewrite_class_instruction.yaml").write_text(dedent("""
            id: patch/rewrite_class_instruction
            content: |
              Rewrite this class.
            """).strip())
    (tmp_path / "patch" / "rewrite_function_instruction.yaml").write_text(dedent("""
            id: patch/rewrite_function_instruction
            content: |
              Rewrite this function.
            """).strip())
    return tmp_path


@pytest.fixture
def schema_registry() -> SchemaRegistry:
    """A minimal registry with the validation_env_config schema for
    envelope rendering."""
    return SchemaRegistry(
        {
            "validation_env_config": {
                "type": "object",
                "x-example": {
                    "interactive_prompt": "> ",
                    "py": {
                        "syntax": [
                            "python",
                            "-c",
                            "import ast; ast.parse(open('{file}').read())",
                        ],
                    },
                },
            },
            "no_example_schema": {
                "type": "object",
                # deliberately missing x-example
            },
        }
    )


@pytest.fixture
def renderer(prompts_dir: Path, schema_registry: SchemaRegistry) -> TurnRenderer:
    return TurnRenderer(prompts_dir, schema_registry)


def _make_turn(**overrides) -> TurnDefinition:
    """Build a minimal valid json_document turn for tests, with
    overrides for the fields being tested."""
    base = {
        "response_shape": "json_document",
        "sections": [
            {"type": "instruction", "literal": "Do the thing."},
            {"type": "envelope"},
        ],
        "transitions": {"default": "next", "no_answer": "failed"},
        "response": {"schema_id": "validation_env_config"},
    }
    base.update(overrides)
    return TurnDefinition.model_validate(base)


# ──────────────────────────────────────────────────────────────────────
# Banner
# ──────────────────────────────────────────────────────────────────────


# ── Table helpers ─────────────────────────────────────────────────────
#
# C7 (2026-07-25) is PARAMETRIZATION ONLY. Every assertion below is the one
# the pre-table function made, moved verbatim into a row — no claim was
# strengthened, weakened, or re-specified. That separation is deliberate:
# parametrizing and re-specifying are different changes, and mixing them
# means a green suite proves neither. Converting these prose pins to
# structural assertions is a SEPARATE commit (C7b) if it happens at all.
#
# HONESTY NOTE on which side of the TESTING.md line these sit: the code /
# ref / literal / banner tables are largely PROSE PINS — they assert exact
# rendered strings. For a prompt renderer some of that genuinely is the
# contract (the model must see exactly these markers and fence tags), but a
# table makes prose pins cheaper to maintain and therefore more entrenched.
# They are honest about being prose pins rather than dressed up as
# structural ones.


def _render(renderer, turn, ns=None):
    return renderer.render(
        turn, namespaces=ns or {"input": {}, "context": {}, "meta": {}}
    )


def _assert_text(
    prompt, must_contain=(), must_not_contain=(), starts_with="", must_contain_ci=()
):
    assert (
        must_contain or must_not_contain or starts_with or must_contain_ci
    ), "row must assert something about the rendered prompt"
    if starts_with:
        assert prompt.startswith(starts_with), f"prompt starts {prompt[:60]!r}"
    for s in must_contain:
        assert s in prompt, f"missing {s!r}"
    for s in must_not_contain:
        assert s not in prompt, f"unexpectedly present: {s!r}"
    for s in must_contain_ci:
        assert s.lower() in prompt.lower(), f"missing (ci) {s!r}"


def _option_line(prompt: str, key: str, description: str) -> str:
    """The rest of the one line that names an option by its key and its
    description (both the test's own data): where the renderer puts what it
    says about that option, e.g. its argument."""
    lines = [ln for ln in prompt.splitlines() if key in ln and description in ln]
    assert len(lines) == 1, f"{key!r}: {len(lines)} lines in\n{prompt}"
    return lines[0].replace(key, "", 1).replace(description, "", 1)


_BANNERS = [
    pytest.param({}, SHAPE_BANNERS["json_document"] + "\n", id="json_document_default"),
    pytest.param(
        {"mode_banner": "=== TEST EVALUATION ==="},
        "=== TEST EVALUATION ===\n",
        id="explicit_mode_banner_override",
    ),
]


@pytest.mark.parametrize("overrides,expected_prefix", _BANNERS)
def test_banner(renderer: TurnRenderer, overrides, expected_prefix) -> None:
    assert _render(renderer, _make_turn(**overrides)).startswith(expected_prefix)


_ENVELOPE = {"type": "envelope"}

_REF_SECTIONS = [
    pytest.param(
        [{"type": "problem", "ref": {"$ref": "input.target_file_path"}}, _ENVELOPE],
        {"input": {"target_file_path": "models.py"}, "context": {}, "meta": {}},
        ["models.py"],
        [],
        id="ref_resolves_value",
    ),
    # Site #19's conditional problem section — target_file_path is optional and
    # the section disappears when absent. The title's absence IS the omission
    # signal (it would only render if the section did).
    pytest.param(
        [
            {"type": "role", "template": "personas/env_detector"},
            {
                "type": "problem",
                "ref": {"$ref": "input.target_file_path"},
                "title": "Target",
            },
            {"type": "instruction", "literal": "Always present."},
            _ENVELOPE,
        ],
        {"input": {}, "context": {}, "meta": {}},
        ["Always present."],
        ["## Target"],
        id="ref_omitted_when_source_absent",
    ),
    pytest.param(
        [
            {
                "type": "problem",
                "ref": {"$ref": "input.missing"},
                "required": True,
                "title": "Problem",
            },
            _ENVELOPE,
        ],
        {"input": {}, "context": {}, "meta": {}},
        ["## Problem"],
        [],
        id="ref_required_renders_header_even_when_empty",
    ),
    # An empty string is functionally equivalent to missing for omission.
    pytest.param(
        [
            {
                "type": "problem",
                "ref": {"$ref": "input.target_file_path"},
                "title": "Target",
            },
            {"type": "instruction", "literal": "Only instruction."},
            _ENVELOPE,
        ],
        {"input": {"target_file_path": ""}, "context": {}, "meta": {}},
        ["Only instruction."],
        ["## Target"],
        id="ref_empty_string_treated_as_absent",
    ),
]


@pytest.mark.parametrize("sections,ns,must_contain,must_not_contain", _REF_SECTIONS)
def test_ref_sections(renderer, sections, ns, must_contain, must_not_contain) -> None:
    _assert_text(
        _render(renderer, _make_turn(sections=sections), ns),
        must_contain,
        must_not_contain,
    )


# Site #10's kind-aware instruction — a context var holds the template id.
_DYNAMIC_TEMPLATE = [
    pytest.param(
        "context.kind_instruction_template",
        {"kind_instruction_template": "patch/rewrite_class_instruction"},
        ["Rewrite this class."],
        [],
        id="dynamic_template_class_case",
    ),
    pytest.param(
        "context.kind_instruction_template",
        {"kind_instruction_template": "patch/rewrite_function_instruction"},
        ["Rewrite this function."],
        [],
        id="dynamic_template_function_case",
    ),
    # Ref resolves to nothing -> section omitted, but the envelope survives.
    pytest.param(
        "context.not_set",
        {},
        ["```json"],
        ["Rewrite this"],
        id="dynamic_template_empty_omits_section",
    ),
]


@pytest.mark.parametrize("ref,context,must_contain,must_not_contain", _DYNAMIC_TEMPLATE)
def test_dynamic_template_ref(
    renderer, ref, context, must_contain, must_not_contain
) -> None:
    turn = _make_turn(
        sections=[{"type": "instruction", "template": {"$ref": ref}}, _ENVELOPE]
    )
    _assert_text(
        _render(renderer, turn, {"input": {}, "context": context, "meta": {}}),
        must_contain,
        must_not_contain,
    )


_LITERALS = [
    pytest.param(
        "What would you do next?",
        {},
        ["What would you do next?"],
        id="literal_renders_verbatim",
    ),
    pytest.param(
        "Working directory: {input.working_directory}",
        {"working_directory": "/tmp/proj"},
        ["Working directory: /tmp/proj"],
        id="literal_substitutes_namespace_ref",
    ),
    pytest.param(
        "Path: [{input.missing}]",
        {},
        ["Path: []"],
        id="literal_missing_value_substitutes_empty",
    ),
    # JSON-like braces must NOT be substituted — the regex requires a
    # namespace prefix followed by a dot.
    pytest.param(
        'Emit JSON like: {"choice": "x"}',
        {},
        ['{"choice": "x"}'],
        id="literal_passes_json_braces_through",
    ),
]


@pytest.mark.parametrize("literal,input_ns,must_contain", _LITERALS)
def test_literal_sections(renderer, literal, input_ns, must_contain) -> None:
    turn = _make_turn(sections=[{"type": "instruction", "literal": literal}, _ENVELOPE])
    _assert_text(
        _render(renderer, turn, {"input": input_ns, "context": {}, "meta": {}}),
        must_contain,
    )


def _code_turn(language: str):
    return TurnDefinition.model_validate(
        {
            "response_shape": "code",
            "sections": [{"type": "instruction", "literal": "x"}, _ENVELOPE],
            "transitions": {"default": "write", "no_answer": "failed"},
            "response": {"language": language},
        }
    )


_CODE_ENVELOPE = [
    # Single-language: one fenced example, python tag, `# === FILE:` marker.
    pytest.param(
        "python",
        "",
        ["```python", "# === FILE:", "file.py"],
        [],
        SHAPE_BANNERS["code"],
        [],
        id="python_single_language",
    ),
    # Known languages get their conventional extension. These three were one
    # function with an internal loop; as rows they are individually reported.
    pytest.param("rust", "", ["file.rs"], [], "", [], id="ext_mapping_rust"),
    pytest.param(
        "typescript", "", ["file.ts"], [], "", [], id="ext_mapping_typescript"
    ),
    pytest.param("go", "", ["file.go"], [], "", [], id="ext_mapping_go"),
    # Unknown language: the name itself is the fallback extension.
    pytest.param(
        "esoteric-lang",
        "",
        ["file.esoteric-lang"],
        [],
        "",
        [],
        id="unknown_language_falls_back_to_name",
    ),
    # A whole-file JSON write gets the dedicated MARKER-FREE envelope: a
    # ```json fence with no `# === FILE:` line (it is a comment, invalid in
    # JSON). Detected from the target extension even though response.language
    # is the coarse 'python' default the create flow sets. This row is not an
    # `expect_marker=False` variant of the others — it asserts a different
    # envelope literal AND the absence of the marker REQUIREMENT text.
    pytest.param(
        "python",
        "save_data.json",
        ["```json", "```json\n<complete file content>\n```"],
        ["first line inside the fence must be"],
        "",
        ["no comments"],
        id="json_target_marker_free_envelope",
    ),
    # The fence tag follows the ACTUAL target, not the coarse default — and
    # the marker STAYS for YAML, which has comments.
    pytest.param(
        "python",
        "world_data.yaml",
        ["```yaml", "file.yaml", "# === FILE:"],
        ["```python"],
        "",
        [],
        id="target_extension_beats_coarse_language",
    ),
    # No target: fall back to response.language (prior behavior preserved).
    pytest.param(
        "rust",
        "",
        ["```rust", "file.rs"],
        [],
        "",
        [],
        id="no_target_falls_back_to_language",
    ),
    # A non-JSON target flows through the unchanged full-file envelope.
    pytest.param(
        "python",
        "engine.py",
        ["# === FILE:", "```python"],
        [],
        "",
        [],
        id="non_json_target_unchanged",
    ),
]


@pytest.mark.parametrize(
    "language,target,must_contain,must_not_contain,starts_with,must_contain_ci",
    _CODE_ENVELOPE,
)
def test_code_envelope(
    renderer,
    language,
    target,
    must_contain,
    must_not_contain,
    starts_with,
    must_contain_ci,
) -> None:
    ns = {
        "input": {"target_file_path": target} if target else {},
        "context": {},
        "meta": {},
    }
    _assert_text(
        _render(renderer, _code_turn(language), ns),
        must_contain,
        must_not_contain,
        starts_with,
        must_contain_ci,
    )


# ── Render errors ─────────────────────────────────────────────────────
#
# Collected from several clusters because they share one shape: build a turn,
# render it, expect the named error type matching a message fragment. These
# match OUR OWN error strings (not a third party's), which is the case
# TESTING.md tolerates — the message is the diagnostic contract.

_EMPTY_NS = {"input": {}, "context": {}, "meta": {}}

_RENDER_ERRORS = [
    pytest.param(
        {
            "sections": [
                {
                    "type": "instruction",
                    "template": {"$ref": "context.must_be_set"},
                    "required": True,
                },
                _ENVELOPE,
            ]
        },
        TurnRenderError,
        "resolved to empty",
        id="dynamic_template_empty_but_required",
    ),
    pytest.param(
        {"response": {"schema_id": "no_example_schema"}},
        TurnRenderError,
        "x-example",
        id="json_envelope_schema_missing_example",
    ),
    # The registry's own refusal, which names the schemas it has.
    pytest.param(
        {"response": {"schema_id": "not_registered"}},
        SchemaNotFoundError,
        "not in the registry",
        id="json_envelope_unknown_schema",
    ),
]


@pytest.mark.parametrize("overrides,error,match", _RENDER_ERRORS)
def test_render_errors(renderer, overrides, error, match) -> None:
    with pytest.raises(error, match=match):
        renderer.render(_make_turn(**overrides), namespaces=_EMPTY_NS)


_MENU_ERRORS = [
    # A menu with no options anywhere is a configuration error — surfaced
    # immediately rather than emitting a list the model cannot choose from.
    pytest.param(
        "empty_menu", {"empty_menu": []}, "no options", id="menu_empty_options"
    ),
    pytest.param(
        "nowhere", {}, "not found in namespaces", id="menu_projection_missing"
    ),
]


@pytest.mark.parametrize("projection,input_ns,match", _MENU_ERRORS)
def test_menu_option_errors(renderer, projection, input_ns, match) -> None:
    turn = TurnDefinition.model_validate(
        {
            "response_shape": "menu_single",
            "sections": [{"type": "options"}, _ENVELOPE],
            "transitions": {"default": "a", "no_answer": "b"},
            "response": {
                "options_from": {"source": "projection", "projection": projection}
            },
        }
    )
    with pytest.raises(TurnRenderError, match=match):
        renderer.render(turn, namespaces={"input": input_ns, "context": {}, "meta": {}})


def test_every_response_shape_has_a_banner() -> None:
    """A shape added to TurnDefinition.response_shape without a banner would
    be refused only when a turn of that shape renders; this finds it from
    the typed declaration."""
    shapes = get_args(TurnDefinition.model_fields["response_shape"].annotation)
    assert set(shapes) == set(SHAPE_BANNERS)


# ──────────────────────────────────────────────────────────────────────
# Content sections — ref
# ──────────────────────────────────────────────────────────────────────


# ──────────────────────────────────────────────────────────────────────
# Content sections — template
# ──────────────────────────────────────────────────────────────────────


def test_template_section_loads_and_substitutes(
    renderer: TurnRenderer,
) -> None:
    turn = _make_turn(
        sections=[
            {"type": "evidence", "template": "set_env/project_scan"},
            {"type": "envelope"},
        ]
    )
    prompt = renderer.render(
        turn,
        namespaces={
            "input": {"working_directory": "/tmp/project"},
            "context": {"project_file_list": "- models.py\n- main.py"},
            "meta": {},
        },
    )
    assert "## Project files" in prompt
    assert "Working directory: /tmp/project" in prompt
    assert "- models.py" in prompt


def test_template_section_missing_template_raises(
    renderer: TurnRenderer,
) -> None:
    turn = _make_turn(
        sections=[
            {"type": "evidence", "template": "does/not/exist"},
            {"type": "envelope"},
        ]
    )
    with pytest.raises(TurnRenderError, match="Turn template not found"):
        renderer.render(turn, namespaces={"input": {}, "context": {}, "meta": {}})


def test_template_cached_across_renders(
    renderer: TurnRenderer, prompts_dir: Path
) -> None:
    """Same template used twice — renderer should hit the cache on the
    second load."""
    turn = _make_turn(
        sections=[
            {"type": "evidence", "template": "set_env/project_scan"},
            {"type": "envelope"},
        ]
    )
    namespaces = {
        "input": {"working_directory": "/a"},
        "context": {"project_file_list": "x"},
        "meta": {},
    }
    prompt1 = renderer.render(turn, namespaces)

    # Mutate the source file on disk — cached render should NOT pick it up
    (prompts_dir / "set_env" / "project_scan.yaml").write_text(
        "id: set_env/project_scan\ncontent: 'CHANGED'"
    )
    prompt2 = renderer.render(turn, namespaces)

    assert prompt1 == prompt2, "Template should have been served from cache"


def test_template_with_sections_key_rejected_with_helpful_message(
    prompts_dir: Path, renderer: TurnRenderer
) -> None:
    """Legacy multi-section format must be rejected with a clear
    diagnostic — mixing formats silently is a foot-gun."""
    (prompts_dir / "legacy.yaml").write_text(dedent("""
            id: legacy
            sections:
              - id: greeting
                content: hello
            """).strip())
    turn = _make_turn(
        sections=[
            {"type": "evidence", "template": "legacy"},
            {"type": "envelope"},
        ]
    )
    with pytest.raises(TurnRenderError, match="legacy `sections:` format"):
        renderer.render(turn, namespaces={"input": {}, "context": {}, "meta": {}})


def test_template_missing_content_field_raises(
    prompts_dir: Path, renderer: TurnRenderer
) -> None:
    (prompts_dir / "bad.yaml").write_text("id: bad\nsomething_else: value\n")
    turn = _make_turn(
        sections=[
            {"type": "evidence", "template": "bad"},
            {"type": "envelope"},
        ]
    )
    with pytest.raises(TurnRenderError, match="missing required `content`"):
        renderer.render(turn, namespaces={"input": {}, "context": {}, "meta": {}})


# ──────────────────────────────────────────────────────────────────────
# Content sections — dynamic template ref
# ──────────────────────────────────────────────────────────────────────


# ──────────────────────────────────────────────────────────────────────
# Content sections — literal
# ──────────────────────────────────────────────────────────────────────


# ──────────────────────────────────────────────────────────────────────
# Title handling
# ──────────────────────────────────────────────────────────────────────


def test_section_without_title_has_no_header(
    renderer: TurnRenderer,
) -> None:
    turn = _make_turn(
        sections=[
            {"type": "instruction", "literal": "bare text"},
            {"type": "envelope"},
        ]
    )
    prompt = renderer.render(turn, namespaces={"input": {}, "context": {}, "meta": {}})
    assert not [ln for ln in prompt.splitlines() if ln.startswith("## ")], prompt


def test_section_with_title_prepends_header(renderer: TurnRenderer) -> None:
    turn = _make_turn(
        sections=[
            {
                "type": "target_entity",
                "ref": {"$ref": "input.path"},
                "title": "Target file",
            },
            {"type": "envelope"},
        ]
    )
    prompt = renderer.render(
        turn,
        namespaces={"input": {"path": "models.py"}, "context": {}, "meta": {}},
    )
    assert "## Target file\nmodels.py" in prompt


def test_section_title_substitutes_namespace_refs(
    renderer: TurnRenderer,
) -> None:
    """Title supports {namespace.path} placeholders — exercised by
    Site #15's `Current File: {input.target_file_path}` pattern."""
    turn = _make_turn(
        sections=[
            {
                "type": "target_entity",
                "ref": {"$ref": "context.file_body"},
                "title": "Current File: {input.target_file_path}",
            },
            {"type": "envelope"},
        ]
    )
    prompt = renderer.render(
        turn,
        namespaces={
            "input": {"target_file_path": "app/main.py"},
            "context": {"file_body": "def hello(): pass\n"},
            "meta": {},
        },
    )
    assert "## Current File: app/main.py" in prompt
    assert "def hello" in prompt


# ──────────────────────────────────────────────────────────────────────
# Envelope — json_document
# ──────────────────────────────────────────────────────────────────────


def test_json_document_envelope_includes_fenced_example(
    renderer: TurnRenderer,
) -> None:
    turn = _make_turn()
    prompt = renderer.render(turn, namespaces={"input": {}, "context": {}, "meta": {}})
    assert "```json" in prompt
    assert '"interactive_prompt": "> "' in prompt
    assert '"py":' in prompt


# ──────────────────────────────────────────────────────────────────────
# Envelope — other shapes raise (Phase 3 placeholder)
# ──────────────────────────────────────────────────────────────────────


def test_prose_envelope_omitted_cleanly(renderer: TurnRenderer) -> None:
    """Prose shape has no structured envelope — the envelope section is
    omitted from the rendered prompt without leaving trailing
    whitespace. The banner plus SOUL primer carry mode priming."""
    turn = TurnDefinition.model_validate(
        {
            "response_shape": "prose",
            "sections": [
                {"type": "instruction", "literal": "summarize what you saw"},
                {"type": "envelope"},
            ],
            "transitions": {"default": "a", "no_answer": "b"},
            "response": {},
        }
    )
    prompt = renderer.render(turn, namespaces={"input": {}, "context": {}, "meta": {}})
    # Banner + instruction only; no envelope fragment
    assert prompt.startswith(SHAPE_BANNERS["prose"])
    assert "summarize what you saw" in prompt
    assert "```" not in prompt  # no JSON/code fence
    # No trailing whitespace from an empty envelope section
    assert prompt == prompt.rstrip()
    assert not prompt.endswith("\n\n")


# ──────────────────────────────────────────────────────────────────────
# Code envelope
# ──────────────────────────────────────────────────────────────────────


def test_menu_options_resolve_from_context_key(renderer: TurnRenderer) -> None:
    turn = TurnDefinition.model_validate(
        {
            "response_shape": "menu_single",
            "sections": [{"type": "options"}, {"type": "envelope"}],
            "transitions": {"default": "a", "no_answer": "b"},
            "response": {
                "options_from": {
                    "source": "context",
                    "context_key": "dynamic_menu",
                },
            },
        }
    )
    prompt = renderer.render(
        turn,
        namespaces={
            "input": {},
            "context": {
                "dynamic_menu": [
                    {"id": "alpha", "description": "First option"},
                    {"id": "beta", "description": "Second option"},
                ]
            },
            "meta": {},
        },
    )
    _option_line(prompt, "alpha", "First option")
    _option_line(prompt, "beta", "Second option")


def test_menu_options_sourced_then_embedded(renderer: TurnRenderer) -> None:
    """Options from `options_from` render first, then the options declared
    inline via `response.options`: the two sources are additive."""
    turn = TurnDefinition.model_validate(
        {
            "response_shape": "menu_single",
            "sections": [{"type": "options"}, {"type": "envelope"}],
            "transitions": {"default": "a", "no_answer": "b"},
            "response": {
                "options_from": {"source": "context", "context_key": "opts"},
                "options": {
                    "proceed": {"key": "proceed", "description": "Continue"},
                    "revise": {"key": "revise", "description": "Rework the plan"},
                },
            },
        }
    )
    ctx = {"opts": [{"key": "conclude", "description": "End the session"}]}
    prompt = renderer.render(turn, namespaces={"input": {}, "context": ctx, "meta": {}})
    conclude_idx = prompt.find("**conclude**")
    proceed_idx = prompt.find("**proceed**")
    revise_idx = prompt.find("**revise**")
    assert -1 < conclude_idx < proceed_idx < revise_idx


def test_menu_compound_arg_shown_in_options_and_envelope(
    renderer: TurnRenderer,
) -> None:
    """menu_compound: each option with an `arg` shows the arg name in
    the rendered list, and the envelope example includes the arg."""
    turn = TurnDefinition.model_validate(
        {
            "response_shape": "menu_compound",
            "sections": [{"type": "options"}, {"type": "envelope"}],
            "transitions": {"default": "a", "no_answer": "b"},
            "response": {
                "options": {
                    "shell_command": {
                        "key": "shell_command",
                        "description": "Run a shell command",
                        "arg": {
                            "name": "command",
                            "description": "The command to run",
                        },
                    },
                    "send_input": {
                        "key": "send_input",
                        "description": "Send input to session",
                        "arg": {
                            "name": "text",
                            "description": "Input to send",
                        },
                    },
                },
            },
        }
    )
    prompt = renderer.render(turn, namespaces={"input": {}, "context": {}, "meta": {}})
    assert prompt.startswith(SHAPE_BANNERS["menu_compound"])
    # Each option's line names its argument
    assert "command" in _option_line(prompt, "shell_command", "Run a shell command")
    assert "text" in _option_line(prompt, "send_input", "Send input to session")
    # Envelope example has both "choice" and an arg field
    assert '"choice":' in prompt
    # Uses the first option's arg name as the concrete example
    assert "shell_command" in prompt
    assert '"command":' in prompt


def test_menu_embedded_option_dedup_by_key(renderer: TurnRenderer) -> None:
    """An embedded option that shares a key with a sourced option is
    skipped, so the model doesn't see duplicates."""
    turn = TurnDefinition.model_validate(
        {
            "response_shape": "menu_single",
            "sections": [{"type": "options"}, {"type": "envelope"}],
            "transitions": {"default": "a", "no_answer": "b"},
            "response": {
                "options_from": {"source": "context", "context_key": "opts"},
                "options": {
                    "my_option": {
                        "key": "my_option",
                        "description": "Dup — should skip",
                    },
                    "conclude": {"key": "conclude", "description": "End"},
                },
            },
        }
    )
    ctx = {"opts": [{"key": "my_option", "description": "Primary slot"}]}
    prompt = renderer.render(turn, namespaces={"input": {}, "context": ctx, "meta": {}})
    # The sourced description wins, the embedded dup is suppressed
    assert "Primary slot" in prompt
    assert "Dup — should skip" not in prompt
    # The non-duplicate embedded option still lands
    assert "**conclude**" in prompt


# ──────────────────────────────────────────────────────────────────────
# Integration — full set_env-style turn
# ──────────────────────────────────────────────────────────────────────


def test_full_set_env_turn_renders_expected_structure(
    renderer: TurnRenderer,
) -> None:
    """End-to-end: a turn shaped like Site #19's detect_tooling, with
    all section types set_env needs.

    Verifies the rendered prompt contains every expected piece:
      - =   === banner at the top
      - Persona block (role template)
      - Evidence block with working dir + file list
      - Conditional problem section present (target_file_path given)
      - Instruction block
      - Envelope with fenced JSON example
    """
    turn = TurnDefinition.model_validate(
        {
            "response_shape": "json_document",
            "sections": [
                {"type": "role", "template": "personas/env_detector"},
                {"type": "evidence", "template": "set_env/project_scan"},
                {"type": "problem", "ref": {"$ref": "input.target_file_path"}},
                {
                    "type": "instruction",
                    "template": "set_env/detect_tooling_rules",
                },
                {"type": "envelope"},
            ],
            "transitions": {"default": "persist_env", "no_answer": "failed"},
            "config": {"temperature": "t*0.0"},
            "response": {"schema_id": "validation_env_config"},
        }
    )
    prompt = renderer.render(
        turn,
        namespaces={
            "input": {
                "working_directory": "/tmp/project",
                "target_file_path": "models.py",
            },
            "context": {
                "project_file_list": "- models.py\n- main.py\n- pyproject.toml"
            },
            "meta": {"flow_name": "set_env", "step_id": "detect_tooling"},
        },
    )

    # Structure: banner at top
    assert prompt.startswith(SHAPE_BANNERS["json_document"])

    # All expected content appears
    assert "---ACT AS---" in prompt  # from role template
    assert "project environment detection module" in prompt
    assert "Working directory: /tmp/project" in prompt  # from evidence template
    assert "- models.py" in prompt
    assert "models.py" in prompt  # from problem ref
    assert "Determine validation commands" in prompt  # from instruction template
    assert "```json" in prompt  # from envelope
    assert '"interactive_prompt": "> "' in prompt  # envelope x-example

    # Sanity: sections separated by blank lines, not crushed together
    assert prompt.count("\n\n") >= 4


# ══════════════════════════════════════════════════════════════════════
# Regression: the menu_compound envelope takes its arg name from the whole
# merged option list, not only the embedded options. b6c live-test bug.
# ══════════════════════════════════════════════════════════════════════


def test_menu_compound_envelope_uses_sourced_option_arg_name(
    renderer: TurnRenderer,
) -> None:
    """The b6c trace exposed this: pick_action's only embedded option
    (examine_another_file) had no arg, while the run-command option
    (arg.name = "command") came from another source. The envelope only
    inspected response.options, found no arg, and fell through to the
    placeholder "argument": "value".

    Consequence: the model copied the placeholder and emitted
    {"choice": "run_command", "argument": "grep ..."}. The runtime's
    _extract_menu_arg looked up the option's declared arg.name
    ("command"), missed it, returned None, and execute_investigation_tool
    silently no-op'd for 6+ consecutive turns.

    Fix: the envelope example consults resolve_options (the same merged
    list the model sees in the Options section).
    """
    turn = TurnDefinition.model_validate(
        {
            "response_shape": "menu_compound",
            "sections": [{"type": "options"}, {"type": "envelope"}],
            "transitions": {"default": "a", "no_answer": "b"},
            "response": {
                "options_from": {"source": "context", "context_key": "opts"},
                # The embedded option has NO arg (mirrors pick_action's
                # examine_another_file).
                "options": {
                    "examine_another_file": {
                        "key": "examine_another_file",
                        "description": "Switch to another file",
                    },
                },
            },
        }
    )
    ctx = {
        "opts": [
            {
                "key": "run_command",
                "description": "Run a shell command in the project directory",
                "arg": {"name": "command", "description": "The command to run"},
            }
        ]
    }
    prompt = renderer.render(turn, namespaces={"input": {}, "context": ctx, "meta": {}})

    # The example's arg key must be the sourced option's declared arg name.
    # If the test reads "argument": "value" we have regressed.
    assert '"command":' in prompt, (
        'Envelope must emit the declared arg name ("command" from the '
        'sourced run_command option), not the "argument" placeholder.'
    )
    assert '"argument":' not in prompt, (
        "Envelope must not leak the placeholder arg name when a real "
        "option with an arg is available."
    )
    # And the example's chosen key should be the option that had the arg
    assert '"choice": "run_command"' in prompt


def test_menu_compound_envelope_prefers_first_arg_bearing_option(
    renderer: TurnRenderer,
) -> None:
    """When multiple options declare args, use the first in the merged
    order (sourced first, then embedded).
    """
    turn = TurnDefinition.model_validate(
        {
            "response_shape": "menu_compound",
            "sections": [{"type": "options"}, {"type": "envelope"}],
            "transitions": {"default": "a", "no_answer": "b"},
            "response": {
                "options_from": {"source": "context", "context_key": "opts"},
                "options": {
                    "second": {
                        "key": "second",
                        "description": "Second option",
                        "arg": {"name": "second_arg", "description": "d"},
                    },
                    "third": {
                        "key": "third",
                        "description": "Third option",
                        "arg": {"name": "third_arg", "description": "d"},
                    },
                },
            },
        }
    )
    ctx = {
        "opts": [
            {
                "key": "first",
                "description": "First option",
                "arg": {"name": "first_arg", "description": "d"},
            }
        ]
    }
    prompt = renderer.render(turn, namespaces={"input": {}, "context": ctx, "meta": {}})
    # The sourced "first" comes before the embedded ones — so its arg is used.
    assert '"first_arg":' in prompt
    assert '"second_arg":' not in prompt
    assert '"third_arg":' not in prompt


def test_menu_envelopes_emit_one_block_directive(
    renderer: TurnRenderer,
) -> None:
    """The cycle-13 cascade in the a4d run started when the model
    emitted three concatenated JSON objects in a single
    plan_interaction response — json_repair merged them with
    last-key-wins, the empty third object's empty text routed the
    session to close_failure, and the truncated 2-turn transcript
    drove the eval to "insufficient evidence" → false → diagnose
    cascade.

    The SOUL.md JSON hedge is upstream context; this envelope
    reminder is at the response cursor itself, where the model is
    actively composing output. Both menu_single and menu_compound
    envelopes must say "one JSON object" to set cardinality
    expectations right before the model writes.
    """
    # menu_single — no arg, simple choice
    single_turn = TurnDefinition.model_validate(
        {
            "response_shape": "menu_single",
            "sections": [{"type": "options"}, {"type": "envelope"}],
            "transitions": {"default": "a", "no_answer": "b"},
            "response": {
                "options": {
                    "alpha": {"key": "alpha", "description": "First"},
                    "beta": {"key": "beta", "description": "Second"},
                },
            },
        }
    )
    single_prompt = renderer.render(
        single_turn, namespaces={"input": {}, "context": {}, "meta": {}}
    )
    assert (
        "Respond with one JSON object:" in single_prompt
    ), "menu_single envelope must emit cardinality directive at cursor"

    # menu_compound — option with an arg
    compound_turn = TurnDefinition.model_validate(
        {
            "response_shape": "menu_compound",
            "sections": [{"type": "options"}, {"type": "envelope"}],
            "transitions": {"default": "a", "no_answer": "b"},
            "response": {
                "options": {
                    "send_input": {
                        "key": "send_input",
                        "description": "Send text",
                        "arg": {"name": "text", "description": "input text"},
                    },
                },
            },
        }
    )
    compound_prompt = renderer.render(
        compound_turn, namespaces={"input": {}, "context": {}, "meta": {}}
    )
    assert (
        "Respond with one JSON object:" in compound_prompt
    ), "menu_compound envelope must emit cardinality directive at cursor"


def test_an_optional_menu_argument_is_shown_as_optional(
    renderer: TurnRenderer,
) -> None:
    """The model is told which argument it may leave out (a session's close
    reason), in the same line that names the argument."""
    turn = TurnDefinition.model_validate(
        {
            "response_shape": "menu_compound",
            "sections": [{"type": "options"}, {"type": "envelope"}],
            "transitions": {"default": "a", "no_answer": "b"},
            "response": {
                "options": {
                    "send_input": {
                        "key": "send_input",
                        "description": "Send input",
                        "arg": {"name": "text", "description": "Input to send"},
                    },
                    "close": {
                        "key": "close",
                        "description": "End the session",
                        "arg": {
                            "name": "reason",
                            "description": "Why",
                            "optional": True,
                        },
                    },
                },
            },
        }
    )
    prompt = renderer.render(turn, namespaces={"input": {}, "context": {}, "meta": {}})
    send = _option_line(prompt, "send_input", "Send input")
    close = _option_line(prompt, "close", "End the session")
    assert "text" in send and "optional" not in send
    assert "reason" in close and "optional" in close
