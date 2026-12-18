"""Regression tests for ``parse_llm_json``.

Coverage focus:
  - Single JSON parsing (sanity)
  - Markdown code fences and stop tokens are handled by json_repair
    directly (no preprocessing pass needed)
  - Multi-JSON / harmony-format multi-final-block input: the first
    dict's trailing-whitespace string content is preserved (the
    071-cycle-14 cascade trigger). json_repair alone strips that
    content; ``_isolate_first_json`` restores it.
  - ``decode_braced``: strict decoding of a reply's {...} span.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from agent.llm_json import _isolate_first_json, decode_braced, parse_llm_json

FIXTURES = Path(__file__).parent / "fixtures" / "llm_json"

# ── parse_llm_json: one reply, one dict ───────────────────────────────

_PARSES = [
    pytest.param(
        '{"choice": "send_input", "text": "go north\\n"}',
        {"choice": "send_input", "text": "go north\n"},
        id="plain",
    ),
    pytest.param(
        '```json\n{"goal_met": true, "summary": "done"}\n```',
        {"goal_met": True, "summary": "done"},
        id="fenced",
    ),
    # A fenced object followed by explanation prose: the same recovery as
    # test_fenced_json_preserves_trailing_newline_in_value.
    pytest.param(
        '```json\n{"text": "use key\\n"}\n```\nThat opens the door.',
        {"text": "use key\n"},
        id="fenced_then_prose",
    ),
    # Small models leak chat-template stop tokens; json_repair handles these
    # directly, with no preprocessing pass of ours.
    pytest.param(
        '{"choice": "trace", "symbol_ref": "engine.py:foo"}<|im_end|>',
        {"choice": "trace", "symbol_ref": "engine.py:foo"},
        id="stop_token",
    ),
    # When the model emits several JSONs, the first dict wins ...
    pytest.param(
        '{"choice": "trace", "symbol_ref": "first.py:foo"}'
        '{"choice": "trace", "symbol_ref": "second.py:bar"}',
        {"choice": "trace", "symbol_ref": "first.py:foo"},
        id="multi_json_first_dict",
    ),
    # ... and keeps the trailing whitespace of its last string value
    # (generalizes test_multi_json_preserves_first_dict_trailing_newline).
    pytest.param(
        '{"choice": "send_input", "text": "look\\n"}'
        '{"choice": "close", "reason": "wrap"}',
        {"choice": "send_input", "text": "look\n"},
        id="multi_json_trailing_newline",
    ),
    # Prose BEFORE the object. json_repair strips trailing whitespace from
    # string values whenever the object does not stand alone, prose before it
    # included. A planned bare Enter ({"text": "\n"}) after a sentence became
    # "" and the play-test session closed as a failure on the "press Enter"
    # goal itself (GLM placement cycle 6).
    pytest.param(
        'I will press Enter now.\n{"choice": "send_input", "text": "\\n"}',
        {"choice": "send_input", "text": "\n"},
        id="prose_before_bare_newline",
    ),
    pytest.param(
        'Going north.\n{"choice": "send_input", "text": "go north\\n"}',
        {"choice": "send_input", "text": "go north\n"},
        id="prose_before_trailing_newline",
    ),
    pytest.param(
        'The prompt shows {room} first. {"choice": "send_input", "text": "\\n"}',
        {"choice": "send_input", "text": "\n"},
        id="braces_in_the_prose",
    ),
]


@pytest.mark.parametrize("raw, expected", _PARSES)
def test_parse_llm_json(raw, expected) -> None:
    assert parse_llm_json(raw) == expected


# ── a reply that is valid JSON is read as written, never repaired ─────


def test_a_valid_fenced_architecture_is_not_repaired() -> None:
    """Inkling 2 Small's tier arm, 2026-12-17 (tier_20261217-131221, cycle 0).

    The design answer is one fenced block of strictly valid JSON: seven
    modules, ten interfaces, 20,454 characters. json_repair, given the fenced
    text, does not take its strict path and its heuristics split the second
    module's 3,233-character ``responsibility`` string at the commas inside
    it: the result had 20 "modules" (two objects and 18 string fragments), a
    top-level key named after a room, and no interfaces. The architecture
    salvage then dropped the 18 fragments and stored two modules, the build
    turn was asked for two files, and the four other files the model wrote in
    that turn were skipped as undeclared.
    """
    raw = (FIXTURES / "inkling2_small_design_20261217.txt").read_text()
    inner = re.fullmatch(r"```json\s*\n(.*)\n```\s*", raw.strip(), re.S).group(1)
    written = json.loads(inner)  # the model's own document, strictly decoded

    got = parse_llm_json(raw)

    assert got == written
    assert [m["file"] for m in got["modules"]] == [
        "models.py",
        "world.py",
        "parser.py",
        "saveload.py",
        "combat.py",
        "engine.py",
        "main.py",
    ]
    assert len(got["interfaces"]) == 10


_VALID = {
    "execution": {"run_command": "python main.py"},
    "modules": [
        {
            "file": "world.py",
            "responsibility": "rooms: a 'b' (exits N c, E d — gated by flags['x']); {'k': False}.",
        },
        {"file": "main.py", "responsibility": 'prints "ok"\n'},
    ],
}


@pytest.mark.parametrize(
    "wrap",
    [
        "{}",
        "```json\n{}\n```",
        "```\n{}\n```\n",
        "Here is the design.\n\n```json\n{}\n```\nIt has two modules.",
        "The design:\n{}",
    ],
    ids=["bare", "fenced", "plain_fence", "prose_around_a_fence", "prose_before"],
)
def test_valid_json_decodes_to_exactly_what_was_written(wrap) -> None:
    """Whatever stands around it, a strictly valid object comes back as
    ``json.loads`` reads it: every string whole, trailing whitespace kept."""
    text = json.dumps(_VALID, indent=2, ensure_ascii=False)
    assert parse_llm_json(wrap.replace("{}", text)) == _VALID


@pytest.mark.parametrize(
    "raw, expected",
    [
        # An empty object or an array met in the prose is not the answer, and
        # does not stop the object after it from being found.
        (
            'Start from state = {} then. {"choice": "send_input", "text": "\\n"}',
            {"choice": "send_input", "text": "\n"},
        ),
        (
            'Options are [1, 2]. {"choice": "close", "reason": "done"}',
            {"choice": "close", "reason": "done"},
        ),
        # A whole reply that IS an empty object, or an array, stays what it is
        # (an array of objects gives its first, as before).
        ("{}", {}),
        ('```json\n[{"a": 1}, {"b": 2}]\n```', {"a": 1}),
        ("[1, 2, 3]", [1, 2, 3]),
    ],
    ids=[
        "empty_object_in_prose",
        "array_in_prose",
        "empty_reply",
        "fenced_array",
        "bare_array",
    ],
)
def test_what_strict_decoding_leaves_to_the_repair_path(raw, expected) -> None:
    assert parse_llm_json(raw) == expected


def test_the_first_object_still_wins_when_only_a_later_one_is_valid() -> None:
    """Strict decoding is tried on the FIRST object only. A first object that
    needs repair (a trailing comma) is still the model's intended one; a valid
    object after it does not displace it."""
    raw = '{"choice": "trace", "symbol_ref": "first.py:foo",}\n{"choice": "close"}'
    assert parse_llm_json(raw) == {"choice": "trace", "symbol_ref": "first.py:foo"}


def test_fenced_json_preserves_trailing_newline_in_value() -> None:
    """Fenced reply must NOT lose a string value's trailing newline.

    The PTY "phantom" root cause: the model fences its menu reply, and
    json_repair eats trailing whitespace from the first object's last string
    value whenever trailing slop follows it — here the closing ``` fence. That
    silently turned ``"look\\n"`` into ``"look"``, so the game's input() sat
    blocked on an unterminated line and the harness reported a hang. The
    multi-JSON recovery only fired when the slop was itself JSON; the fence is
    not, so it slipped through. Recovery now triggers on any trailing content.
    """
    raw = '```json\n{"choice": "send_input", "text": "look\\n"}\n```'
    assert parse_llm_json(raw) == {"choice": "send_input", "text": "look\n"}


def test_multi_json_preserves_first_dict_trailing_newline() -> None:
    """The 071-cycle-14 cascade trigger.

    The model emitted two ``<|channel|>final`` blocks: the first
    a ``send_input`` with ``"\\n"`` (to trigger room re-description
    after drop), the second a ``close``. json_repair on the full
    text returns a list of two dicts, but it strips the trailing
    newline from the first dict's ``text`` value (treats inter-JSON
    content as separator slop and eats whitespace from the
    preceding string). Without the recovery, ``text`` becomes
    empty, send_interaction's empty-input guard fires, and the
    session terminates via close_failure before the look-after-drop
    step runs.

    With ``_isolate_first_json`` restoring the first JSON's source
    span and re-parsing it standalone, the newline survives and the
    framework executes the model's actual intent for at least the
    first action.
    """
    raw = (
        "<|channel|>analysis<|message|>Now step 4: press Enter to "
        "get room description again.<|end|><|start|>assistant"
        "<|channel|>final <|constrain|>json<|message|>"
        '{"choice": "send_input", "text": "\\n"}'
        "<|end|><|start|>assistant<|channel|>analysis<|message|>"
        "We need to see output.<|end|><|start|>assistant"
        "<|channel|>final <|constrain|>json<|message|>"
        '{"choice": "close", "reason": "Test completed."}'
    )
    result = parse_llm_json(raw)
    assert result == {
        "choice": "send_input",
        "text": "\n",
    }, f"trailing newline must survive multi-JSON parsing; got {result!r}"


# ── Brace scanner unit ────────────────────────────────────────────────

_SPANS = [
    pytest.param('{"a": 1}{"b": 2}', '{"a": 1}', id="first_balanced_span"),
    # Braces inside a quoted string don't fool the balance counter.
    pytest.param(
        '{"key": "val with } inside"}{"second": 2}',
        '{"key": "val with } inside"}',
        id="string_braces",
    ),
    # Escaped quotes inside a string don't end the string.
    pytest.param(
        '{"key": "she said \\"hi\\""}{"second": 2}',
        '{"key": "she said \\"hi\\""}',
        id="escaped_quote",
    ),
    pytest.param("no brace here", None, id="no_brace"),
    # A half-open object never reaches depth 0.
    pytest.param('{"unclosed":', None, id="unbalanced"),
]


@pytest.mark.parametrize("text, span", _SPANS)
def test_isolate_first_json(text, span) -> None:
    assert _isolate_first_json(text) == span


# ── Pydantic validation path still works ──────────────────────────────


def test_pydantic_validation_passes_with_isolated_recovery() -> None:
    """When the multi-JSON recovery path runs, the recovered dict
    still passes through to the optional pydantic validation."""
    from pydantic import BaseModel

    class Action(BaseModel):
        choice: str
        text: str = ""

    raw = '{"choice": "send_input", "text": "\\n"}{"choice": "close"}'
    result = parse_llm_json(raw, model=Action)
    assert result is not None
    assert result.choice == "send_input"
    assert result.text == "\n"


# ── decode_braced: strict decoding of a reply's {...} span ────────────


def test_the_span_decodes_or_none():
    assert decode_braced('verdict: {"a": [1, 2]} done') == {"a": [1, 2]}
    assert decode_braced("no braces") is None
    assert decode_braced("{not json}") is None
    assert decode_braced(None) is None  # type: ignore[arg-type]


def test_strict_false_admits_raw_control_characters():
    text = '{"old": "a\tb"}'
    assert decode_braced(text) is None
    assert decode_braced(text, strict=False) == {"old": "a\tb"}


def test_a_named_repair_is_tried_after_the_raw_span():
    broken = '{"places": [{"edits": [1]}], "fixable": true}'.replace("[1]}]", "[1]}]}]")
    repair = (r'\]\s*\}\s*\]\s*,\s*"fixable"', '], "fixable"')
    assert decode_braced(broken) is None
    assert decode_braced(broken, repairs=(repair,)) is not None
