"""Runtime integration tests for menu-shape turn handling.

Exercises the menu-specific branches in `_execute_turn_inference`:
  - JSON {"choice": "..."} parsing via _extract_menu_choice
  - Retry on unparseable menu response (same protocol as empty-text
    retry for non-menu shapes)
  - turn_outcome="option:<key>" on successful match
  - turn_outcome="no_answer" when all retries fail to yield a choice
  - publish_selection deposits the option key under the declared name
  - _resolve_turn_transition routes option:<key> to per-option target
    when declared, else to default

Step C Batch B (mission_control Site #9).
"""

from __future__ import annotations


import pytest

from agent.effects.protocol import InferenceResult
from agent.models import FlowDefinition, FlowMeta, StepInput, TurnDefinition
from agent.runtime import _execute_turn_inference, _resolve_turn_transition
from agent.trace import InferenceCall, step_context
from tests.conftest import ScriptedInferenceEffects

pytestmark = pytest.mark.usefixtures("real_schema_registry")


def _menu_turn_with_projection(publish_selection: str | None = "selected"):
    """Build a menu_single turn that sources options from a projection."""
    turn_dict = {
        "response_shape": "menu_single",
        "sections": [
            {"type": "instruction", "literal": "Pick one.", "required": True},
            {"type": "options", "required": True},
            {"type": "envelope", "required": True},
        ],
        "transitions": {"default": "act", "no_answer": "recheck"},
        "response": {
            "options_from": {
                "source": "projection",
                "projection": "menu_items",
            },
        },
    }
    if publish_selection is not None:
        turn_dict["response"]["publish_selection"] = publish_selection
    return TurnDefinition.model_validate(turn_dict)


def _wrap_in_flow(turn: TurnDefinition) -> FlowDefinition:
    return FlowDefinition.model_validate(
        {
            "flow": "t",
            "steps": {
                "pick": {
                    "action": "inference",
                    "description": "pick",
                    "turn": turn.model_dump(),
                },
                "act": {
                    "action": "noop",
                    "description": "a",
                    "terminal": True,
                    "status": "success",
                },
                "recheck": {
                    "action": "noop",
                    "description": "r",
                    "terminal": True,
                    "status": "retry",
                },
            },
            "entry": "pick",
        }
    )


def _make_step_input(context: dict | None = None) -> StepInput:
    return StepInput(
        task="t",
        context=context or {},
        config={},
        params={},
        meta=FlowMeta(flow_name="t", step_id="pick"),
        effects=None,
    )


# ──────────────────────────────────────────────────────────────────────
# Successful choice path
# ──────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_menu_successful_choice_sets_option_outcome(
    runtime_prompts_root,
) -> None:
    """Valid JSON choice → turn_outcome='option:<key>', publishes the
    selection under publish_selection."""
    turn = _menu_turn_with_projection()
    flow = _wrap_in_flow(turn)
    effects = ScriptedInferenceEffects(
        [
            InferenceResult(
                text='```json\n{"choice": "file_a.py"}\n```',
                tokens_generated=6,
            )
        ]
    )

    out = await _execute_turn_inference(
        step_def=flow.steps["pick"],
        step_input=_make_step_input(),
        flow_def=flow,
        inputs={
            "menu_items": [
                {"id": "file_a.py", "description": "A — something"},
                {"id": "file_b.py", "description": "B — something else"},
            ],
        },
        effects=effects,
    )

    assert out.result["turn_outcome"] == "option:file_a.py"
    assert out.result["attempts"] == 1
    # publish_selection deposits the key
    assert out.context_updates["selected"] == "file_a.py"
    # Transition routes to default (no per-option override declared)
    assert _resolve_turn_transition(flow.steps["pick"].turn, out) == "act"


@pytest.mark.asyncio
async def test_menu_choice_normalized_case_and_separators(
    runtime_prompts_root,
) -> None:
    """Model may uppercase or transpose underscores/hyphens — match_option
    normalizes. Exercises the full path: extractor → runtime outcome."""
    turn = _menu_turn_with_projection()
    flow = _wrap_in_flow(turn)
    effects = ScriptedInferenceEffects(
        [
            # Hyphen instead of underscore, different case
            InferenceResult(
                text='{"choice": "FILE-A.py"}',
                tokens_generated=4,
            )
        ]
    )

    out = await _execute_turn_inference(
        step_def=flow.steps["pick"],
        step_input=_make_step_input(),
        flow_def=flow,
        inputs={
            "menu_items": [
                {"id": "file_a.py", "description": "A"},
                {"id": "file_b.py", "description": "B"},
            ],
        },
        effects=effects,
    )

    # FILE-A.py normalizes to file_a.py — paths contain dots, so the
    # raw-match path handles the case-insensitive compare.
    assert out.result["turn_outcome"] == "option:file_a.py"


# ──────────────────────────────────────────────────────────────────────
# Retry on unparseable menu response
# ──────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_menu_unparseable_response_retries(runtime_prompts_root) -> None:
    """Non-empty but non-JSON response → retry. Third attempt succeeds."""
    turn_dict = _menu_turn_with_projection().model_dump()
    turn_dict["retries"] = 3
    turn = TurnDefinition.model_validate(turn_dict)
    flow = _wrap_in_flow(turn)

    effects = ScriptedInferenceEffects(
        [
            InferenceResult(text="I would pick file_a.", tokens_generated=5),
            InferenceResult(text="```\nfile_a.py looks good\n```", tokens_generated=6),
            InferenceResult(text='{"choice": "file_a.py"}', tokens_generated=4),
        ]
    )

    out = await _execute_turn_inference(
        step_def=flow.steps["pick"],
        step_input=_make_step_input(),
        flow_def=flow,
        inputs={
            "menu_items": [
                {"id": "file_a.py", "description": "A"},
                {"id": "file_b.py", "description": "B"},
            ],
        },
        effects=effects,
    )

    assert out.result["turn_outcome"] == "option:file_a.py"
    assert out.result["attempts"] == 3
    assert effects.calls_made == 3


@pytest.mark.asyncio
async def test_menu_exhausted_retries_emits_no_answer(
    runtime_prompts_root,
) -> None:
    """All attempts fail to parse → no_answer outcome."""
    turn_dict = _menu_turn_with_projection().model_dump()
    turn_dict["retries"] = 2
    turn = TurnDefinition.model_validate(turn_dict)
    flow = _wrap_in_flow(turn)

    effects = ScriptedInferenceEffects(
        [
            InferenceResult(text="not valid", tokens_generated=2),
            InferenceResult(text="also not valid", tokens_generated=3),
            InferenceResult(text="still not", tokens_generated=2),
        ]
    )

    out = await _execute_turn_inference(
        step_def=flow.steps["pick"],
        step_input=_make_step_input(),
        flow_def=flow,
        inputs={
            "menu_items": [{"id": "file_a.py", "description": "A"}],
        },
        effects=effects,
    )

    assert out.result["turn_outcome"] == "no_answer"
    assert out.result["attempts"] == 3
    # publish_selection NOT populated since no valid choice
    assert "selected" not in out.context_updates
    assert _resolve_turn_transition(flow.steps["pick"].turn, out) == "recheck"


@pytest.mark.asyncio
async def test_menu_invalid_choice_key_treated_as_unparseable(
    runtime_prompts_root,
) -> None:
    """Model returns JSON with a 'choice' value that isn't a valid
    option key → same as unparseable: retry, then no_answer."""
    turn_dict = _menu_turn_with_projection().model_dump()
    turn_dict["retries"] = 1
    turn = TurnDefinition.model_validate(turn_dict)
    flow = _wrap_in_flow(turn)

    effects = ScriptedInferenceEffects(
        [
            InferenceResult(text='{"choice": "nonexistent.py"}', tokens_generated=5),
            InferenceResult(text='{"choice": "another_fake.py"}', tokens_generated=5),
        ]
    )

    out = await _execute_turn_inference(
        step_def=flow.steps["pick"],
        step_input=_make_step_input(),
        flow_def=flow,
        inputs={
            "menu_items": [{"id": "file_a.py", "description": "A"}],
        },
        effects=effects,
    )

    assert out.result["turn_outcome"] == "no_answer"
    assert effects.calls_made == 2
    # The retry is never the identical prompt: it names the rejected choice
    # and the valid keys (a stateless retry has no context to show it why).
    first, retry = effects.prompts_seen
    note = "\n".join(set(retry.splitlines()) - set(first.splitlines()))
    assert "nonexistent.py" in note and "file_a.py" in note, note


# ──────────────────────────────────────────────────────────────────────
# Per-option transition routing
# ──────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_option_outcome_routes_via_transitions_options_map(
    runtime_prompts_root,
) -> None:
    """If transitions.options maps a chosen key → a specific step,
    routing uses that instead of default."""
    turn_dict = _menu_turn_with_projection().model_dump()
    turn_dict["transitions"] = {
        "default": "act",
        "no_answer": "recheck",
        "options": {"__conclude__": "finish_up"},
    }
    turn = TurnDefinition.model_validate(turn_dict)
    flow_dict = _wrap_in_flow(turn).model_dump()
    flow_dict["steps"]["finish_up"] = {
        "action": "noop",
        "description": "f",
        "terminal": True,
        "status": "complete",
    }
    flow = FlowDefinition.model_validate(flow_dict)

    effects = ScriptedInferenceEffects(
        [InferenceResult(text='{"choice": "__conclude__"}', tokens_generated=5)]
    )

    out = await _execute_turn_inference(
        step_def=flow.steps["pick"],
        step_input=_make_step_input(),
        flow_def=flow,
        inputs={
            "menu_items": [
                {"id": "file_a.py", "description": "A"},
                {"id": "__conclude__", "description": "Stop here"},
            ],
        },
        effects=effects,
    )

    assert out.result["turn_outcome"] == "option:__conclude__"
    assert _resolve_turn_transition(flow.steps["pick"].turn, out) == "finish_up"


# ──────────────────────────────────────────────────────────────────────
# publish_selection
# ──────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_publish_selection_absent_no_key_published(
    runtime_prompts_root,
) -> None:
    """When turn doesn't declare publish_selection, the selected key is
    NOT published — only the raw response goes to inference_response."""
    turn = _menu_turn_with_projection(publish_selection=None)
    flow = _wrap_in_flow(turn)
    effects = ScriptedInferenceEffects(
        [InferenceResult(text='{"choice": "file_a.py"}', tokens_generated=4)]
    )

    out = await _execute_turn_inference(
        step_def=flow.steps["pick"],
        step_input=_make_step_input(),
        flow_def=flow,
        inputs={"menu_items": [{"id": "file_a.py", "description": "A"}]},
        effects=effects,
    )

    assert out.result["turn_outcome"] == "option:file_a.py"
    # No extra context key
    assert "selected" not in out.context_updates
    # inference_response still holds the full text
    assert out.context_updates["inference_response"] == '{"choice": "file_a.py"}'


# ──────────────────────────────────────────────────────────────────────
# Soundness: inference traced on the session_id-set-but-no-session path
# ──────────────────────────────────────────────────────────────────────


class _TracingNoSessionEffects:
    """run_inference + emit_trace, but deliberately NO session_inference, so
    hasattr(effects, 'session_inference') is False. Like every real effects
    object it RECORDS the turns it serves (the runtime only annotates them)."""

    def __init__(self):
        self.trace_events: list = []

    async def run_inference(self, prompt, config_overrides=None):
        from agent.trace import build_inference_call

        result = InferenceResult(
            text='```json\n{"choice": "a"}\n```', tokens_generated=3
        )
        await self.emit_trace(
            build_inference_call(
                result,
                prompt=prompt,
                response_text=result.text,
                thinking="",
                wall_ms=0.0,
                config_overrides=config_overrides,
                purpose="action_inference",
            )
        )
        return result

    async def emit_trace(self, event):
        self.trace_events.append(event)


@pytest.mark.asyncio
async def test_inference_traced_when_session_id_set_but_no_session_inference(
    runtime_prompts_root,
) -> None:
    """A step whose context carries session_id but whose effects lack
    session_inference falls through to run_inference — and MUST still be
    recorded, exactly once, with the runtime's annotation (purpose
    step_inference). The effect that served the call records it; the runtime
    never emits a second row for the fallthrough."""
    turn = _menu_turn_with_projection()
    flow = _wrap_in_flow(turn)
    effects = _TracingNoSessionEffects()

    with step_context(mission_id="m", cycle=0, flow="t", step="pick"):
        await _execute_turn_inference(
            step_def=flow.steps["pick"],
            step_input=_make_step_input(context={"session_id": "sess-1"}),
            flow_def=flow,
            inputs={"menu_items": [{"id": "a", "description": "A"}]},
            effects=effects,
        )

    inf = [e for e in effects.trace_events if isinstance(e, InferenceCall)]
    # The point of the fix: the fallthrough inference is traced (pre-fix it was
    # invisible because the guard was `not session_id`). Exactly one event.
    assert len(inf) == 1, "fallthrough inference must be traced exactly once"
    assert inf[0].purpose == "step_inference"


# ──────────────────────────────────────────────────────────────────────
# A menu reply cut at its token limit (operator, 2026-12-14: one resend
# with a note saying it was cut, a warning on the first cut, a second cut
# stops the turn)
# ──────────────────────────────────────────────────────────────────────


class _NotingEffects(ScriptedInferenceEffects):
    """The scripted stub plus the mission-note channel the token-limit
    warning uses."""

    def __init__(self, responses):
        super().__init__(responses)
        self.notes: list[dict] = []

    async def push_note(self, content, category="general", tags=None, source_flow=""):
        self.notes.append({"content": content, "tags": list(tags or [])})
        return True


class _NotingSessionEffects(_NotingEffects):
    """A memoryful session: each turn gets an id, a rejected one is taken
    back before the retry."""

    def __init__(self, responses):
        super().__init__(responses)
        self.rewound: list[int] = []

    async def session_inference(self, session_id, prompt, config_overrides=None):
        result = await self.run_inference(prompt, config_overrides)
        result.session_turn_id = self.calls_made
        return result

    async def rewind_inference_session_turn(self, session_id, turn_id):
        self.rewound.append(turn_id)
        return {"ok": True, "reason": "rolled_back"}


def _cut(text: str, tokens: int = 4096) -> InferenceResult:
    """A reply whose generation stopped at its token limit."""
    return InferenceResult(
        text=text, tokens_generated=tokens, generated_tokens=tokens, truncated=True
    )


_CUT_TEXT = "Weighing the two files: file_a.py holds the parser, and"
_ITEMS = {
    "menu_items": [
        {"id": "file_a.py", "description": "A"},
        {"id": "file_b.py", "description": "B"},
    ]
}


def _limited_menu(retries: int = 3) -> FlowDefinition:
    turn_dict = _menu_turn_with_projection().model_dump()
    turn_dict["retries"] = retries
    turn_dict["config"] = {"max_tokens": 4096}
    return _wrap_in_flow(TurnDefinition.model_validate(turn_dict))


async def _pick(flow, effects, context: dict | None = None):
    return await _execute_turn_inference(
        step_def=flow.steps["pick"],
        step_input=_make_step_input(context),
        flow_def=flow,
        inputs=_ITEMS,
        effects=effects,
        _step_name="pick",
    )


@pytest.mark.asyncio
async def test_a_cut_menu_reply_is_resent_once_with_the_cut_note_and_warned(
    runtime_prompts_root, caplog
) -> None:
    """The first cut reply without a valid choice is resent with the note
    that names the cut and the tokens it had (not the note for a reply that
    named no choice), and the operator hears of it as of a capped empty
    reply: one WARNING, one mission note tagged token_limit."""
    from agent.runtime import (
        _cut_menu_reply_warning,
        _menu_rejection_note,
        _namespaces,
        _with_turn_feedback,
    )

    flow = _limited_menu()
    effects = _NotingEffects(
        [
            _cut(_CUT_TEXT),
            InferenceResult(text='{"choice": "file_b.py"}', tokens_generated=6),
        ]
    )

    with caplog.at_level("WARNING", logger="agent.runtime"):
        out = await _pick(flow, effects)

    assert out.result["turn_outcome"] == "option:file_b.py"
    assert effects.calls_made == 2
    first, resend = effects.prompts_seen
    ns = _namespaces(_ITEMS, {}, "t", "pick")
    turn = flow.steps["pick"].turn
    assert resend == _with_turn_feedback(
        first, _menu_rejection_note(turn, ns, _CUT_TEXT, 1, retry=True, cut_after=4096)
    )
    assert resend != _with_turn_feedback(
        first, _menu_rejection_note(turn, ns, _CUT_TEXT, 1, retry=True)
    )
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert warnings == [_cut_menu_reply_warning("t", "pick", 4096, 4096, resent=True)]
    assert [n["tags"] for n in effects.notes] == [["token_limit", "t", "pick"]]
    assert effects.notes[0]["content"] == warnings[0]


@pytest.mark.asyncio
async def test_a_second_cut_menu_reply_stops_the_turn(runtime_prompts_root) -> None:
    """A second cut takes no_answer at once, with attempts left: the third
    scripted reply is never asked for. The operator was warned at the first
    cut, so the second adds no note."""
    from agent.runtime import _second_cut_observation

    flow = _limited_menu(retries=3)
    effects = _NotingEffects(
        [
            _cut(_CUT_TEXT),
            _cut('{"choice": "file_', tokens=4096),
            InferenceResult(text='{"choice": "file_a.py"}', tokens_generated=6),
        ]
    )

    out = await _pick(flow, effects)

    assert effects.calls_made == 2
    assert out.result["turn_outcome"] == "no_answer"
    assert _resolve_turn_transition(flow.steps["pick"].turn, out) == "recheck"
    assert out.observations == _second_cut_observation("t", "pick", 4096, 4096)
    assert len(effects.notes) == 1


@pytest.mark.asyncio
async def test_a_cut_reply_between_other_rejections_still_counts_as_one_cut(
    runtime_prompts_root,
) -> None:
    """Cuts are counted per turn, not in a row: a cut, an ordinary rejection
    and a second cut stop the turn at the third attempt."""
    flow = _limited_menu(retries=3)
    effects = _NotingEffects(
        [
            _cut(_CUT_TEXT),
            InferenceResult(text='{"choice": "file_c.py"}', tokens_generated=6),
            _cut(_CUT_TEXT),
            InferenceResult(text='{"choice": "file_a.py"}', tokens_generated=6),
        ]
    )

    out = await _pick(flow, effects)

    assert effects.calls_made == 3
    assert out.result["turn_outcome"] == "no_answer"


@pytest.mark.asyncio
async def test_a_cut_on_the_last_attempt_is_warned_without_a_promised_resend(
    runtime_prompts_root, caplog
) -> None:
    """With no attempt left the warning does not say the reply is resent."""
    from agent.runtime import _cut_menu_reply_warning

    flow = _limited_menu(retries=0)
    effects = _NotingEffects([_cut(_CUT_TEXT)])

    with caplog.at_level("WARNING", logger="agent.runtime"):
        out = await _pick(flow, effects)

    assert out.result["turn_outcome"] == "no_answer"
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert warnings == [_cut_menu_reply_warning("t", "pick", 4096, 4096, resent=False)]


@pytest.mark.asyncio
async def test_a_session_turn_stopped_by_a_second_cut_tells_the_next_turn(
    runtime_prompts_root,
) -> None:
    """On a session turn the first cut reply is taken back before the
    resend; the second stays in the session, so the note queued for the
    session's next turn is the cut note, never one asking for a choice."""
    from agent.runtime import _menu_rejection_note, _namespaces

    flow = _limited_menu(retries=3)
    effects = _NotingSessionEffects([_cut(_CUT_TEXT), _cut(_CUT_TEXT, tokens=3900)])
    context = {"inference_session_id": "s1"}

    out = await _pick(flow, effects, context)

    assert out.result["turn_outcome"] == "no_answer"
    assert effects.rewound == [1]
    ns = _namespaces(_ITEMS, context, "t", "pick")
    assert out.context_updates["session_injections"] == [
        _menu_rejection_note(
            flow.steps["pick"].turn, ns, _CUT_TEXT, 2, retry=False, cut_after=3900
        )
    ]


def test_the_cut_note_does_not_ask_for_the_argument_the_cut_left_out() -> None:
    """A menu_compound reply cut before its argument: the note names the cut
    and the tokens, lists the options, and does not ask for the missing
    field by name (the cut, not the model, left it out)."""
    from agent.runtime import _menu_rejection_note

    turn = TurnDefinition.model_validate(
        {
            "response_shape": "menu_compound",
            "sections": [
                {"type": "options", "required": True},
                {"type": "envelope", "required": True},
            ],
            "transitions": {"default": "a", "no_answer": "b"},
            "response": {
                "options": {
                    "run_command": {
                        "key": "run_command",
                        "description": "Run a command",
                        "arg": {"name": "command", "description": "the command"},
                    },
                    "conclude": {"key": "conclude", "description": "Done"},
                }
            },
        }
    )
    text = '{"choice": "run_command"'
    plain = _menu_rejection_note(turn, {}, text, 1, retry=True, missing_arg="command")
    cut = _menu_rejection_note(
        turn, {}, text, 1, retry=True, missing_arg="command", cut_after=8192
    )

    assert '"command"' in plain and "8192" not in plain
    assert '"command"' not in cut and "'command'" not in cut
    assert "8192" in cut
    assert "run_command" in cut and "conclude" in cut


def _compound_flow(retries: int) -> FlowDefinition:
    turn = TurnDefinition.model_validate(
        {
            "response_shape": "menu_compound",
            "sections": [
                {"type": "options", "required": True},
                {"type": "envelope", "required": True},
            ],
            "transitions": {"default": "act", "no_answer": "recheck"},
            "response": {
                "options": {
                    "run_command": {
                        "key": "run_command",
                        "description": "Run a command",
                        "arg": {"name": "command", "description": "the command"},
                    },
                    "conclude": {"key": "conclude", "description": "Done"},
                },
                "publish_selection": "selected",
            },
            "config": {"max_tokens": 4096},
            "retries": retries,
        }
    )
    return _wrap_in_flow(turn)


@pytest.mark.asyncio
async def test_a_reply_cut_inside_its_argument_is_never_run_as_the_argument(
    runtime_prompts_root,
) -> None:
    """The lenient JSON parser closes a reply cut inside its argument, so it
    would read as a valid choice carrying the cut-off text. A cut reply is
    not parsed (AGENT.md: truncated output is never parsed): it is resent,
    and the argument published is the complete one."""
    flow = _compound_flow(retries=3)
    effects = _NotingEffects(
        [
            _cut(
                '{"choice": "run_command", "command": "cat > a.py <<\'EOF\'\nimport os'
            ),
            InferenceResult(
                text='{"choice": "run_command", "command": "ls"}', tokens_generated=12
            ),
        ]
    )

    out = await _pick(flow, effects)

    assert effects.calls_made == 2
    assert out.result["turn_outcome"] == "option:run_command"
    assert out.context_updates["selected_arg"] == "ls"


@pytest.mark.asyncio
async def test_a_cut_reply_on_the_last_attempt_is_not_taken_as_a_choice(
    runtime_prompts_root,
) -> None:
    """The choice is read once more after the attempts; a cut reply is not
    read there either, so it never routes or publishes a selection."""
    flow = _compound_flow(retries=0)
    effects = _NotingEffects([_cut('{"choice": "conclude"}\nAnd to explain why, ')])

    out = await _pick(flow, effects)

    assert out.result["turn_outcome"] == "no_answer"
    assert "selected" not in out.context_updates
