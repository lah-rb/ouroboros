"""Runtime integration tests for the turn-based inference path.

These tests exercise the Phase 4 wiring in agent/runtime.py:
  - _execute_turn_inference renders via TurnRenderer, runs inference
    with turn.retries+1 attempts on empty response, and classifies
    the outcome as "default" or "no_answer".
  - _resolve_turn_transition routes to turn.transitions based on that
    outcome.
  - The existing prompt_template path remains untouched by turn work.

Step C migration, Phase 4.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from textwrap import dedent
from typing import Any

import pytest

from agent.effects.protocol import FailureKind, InferenceResult
from agent.errors import FlowRuntimeError
from agent.models import (
    FlowDefinition,
    StepDefinition,
    StepInput,
    StepOutput,
    TurnDefinition,
)
from agent.runtime import (
    _execute_inference_action,
    _execute_turn_inference,
    _resolve_turn_transition,
    execute_flow,
)
from agent.schema_registry import SchemaRegistry, set_default_registry
from agent.turn_renderer import _BANNERS
from tests.conftest import entered_with

# ──────────────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────────────


@pytest.fixture
def demo_schema_registry():
    """Inject a demo schema so json_document turns can render envelopes."""
    registry = SchemaRegistry(
        {
            "demo": {
                "type": "object",
                "properties": {"result": {"type": "string"}},
                "required": ["result"],
                "x-example": {"result": "example"},
            }
        }
    )
    set_default_registry(registry)
    yield registry
    set_default_registry(None)


@pytest.fixture
def prompts_dir(runtime_prompts_root: Path) -> Path:
    """A minimal prompts directory the runtime's turn renderer reads."""
    tmp_path = runtime_prompts_root
    (tmp_path / "personas").mkdir()
    (tmp_path / "demo").mkdir()

    (tmp_path / "personas" / "tester.yaml").write_text(dedent("""
            id: personas/tester
            content: |
              ---ACT AS---
              You are a test subject.
              ---END---
            """).strip())

    (tmp_path / "demo" / "instructions.yaml").write_text(dedent("""
            id: demo/instructions
            content: |
              Produce a demo result for {input.task_name}.
            """).strip())
    return tmp_path


@dataclass
class StubInferenceEffects:
    """Configurable effects double: returns a scripted sequence of
    InferenceResults on each inference call.

    Honors run_inference for stateless calls; tests can also set a
    session_id via fixtures to exercise the session path.
    """

    responses: list[InferenceResult]
    prompts_seen: list[str] = field(default_factory=list)
    calls_made: int = 0

    async def run_inference(
        self,
        prompt: str,
        config_overrides: dict | None = None,
    ) -> InferenceResult:
        self.prompts_seen.append(prompt)
        if self.calls_made >= len(self.responses):
            raise RuntimeError(
                f"Stub exhausted: made {self.calls_made} calls, "
                f"only {len(self.responses)} responses scripted"
            )
        result = self.responses[self.calls_made]
        self.calls_made += 1
        return result


def _turn(**overrides) -> TurnDefinition:
    """A json_document turn over the demo schema, routing to done / failed;
    keyword overrides replace whole fields (retries, config, sections,
    transitions, ...)."""
    base = {
        "response_shape": "json_document",
        "sections": [
            {"type": "instruction", "literal": "x", "required": True},
            {"type": "envelope", "required": True},
        ],
        "transitions": {"default": "done", "no_answer": "failed"},
        "response": {"schema_id": "demo"},
    }
    base.update(overrides)
    return TurnDefinition.model_validate(base)


def _demo_flow_def(
    step_name: str = "generate",
    *,
    turn: TurnDefinition | None = None,
    terminal_success: str = "done",
) -> FlowDefinition:
    """Build a minimal flow with one inference step + terminal targets
    for success/failure routing."""
    if turn is None:
        turn = _turn()

    return FlowDefinition.model_validate(
        {
            "flow": "test_flow",
            "steps": {
                step_name: {
                    "action": "inference",
                    "description": "test step",
                    "turn": turn.model_dump(),
                },
                "done": {
                    "action": "noop",
                    "description": "success",
                    "terminal": True,
                    "status": terminal_success,
                },
                "failed": {
                    "action": "noop",
                    "description": "failure",
                    "terminal": True,
                    "status": "failed",
                },
            },
            "entry": step_name,
        }
    )


def _make_step_input(context: dict[str, Any] | None = None) -> StepInput:
    """Minimal StepInput — runtime doesn't need most fields for these
    turn-path tests."""
    from agent.models import FlowMeta

    return StepInput(
        task="test",
        context=context or {},
        config={},
        params={},
        meta=FlowMeta(flow_name="test_flow", step_id="generate"),
        effects=None,
    )


# ──────────────────────────────────────────────────────────────────────
# _execute_turn_inference — happy path
# ──────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_turn_inference_non_empty_response_returns_default_outcome(
    demo_schema_registry, prompts_dir
) -> None:
    """A single non-empty response → turn_outcome="default", one attempt."""
    flow = _demo_flow_def()
    effects = StubInferenceEffects(
        responses=[
            InferenceResult(
                text="here is the summary",
                tokens_generated=5,
                finished=True,
            )
        ]
    )

    step_output = await _execute_turn_inference(
        step_def=flow.steps["generate"],
        step_input=_make_step_input(),
        flow_def=flow,
        inputs={},
        effects=effects,
        _step_name="generate",
    )

    assert step_output.result["turn_outcome"] == "default"
    assert step_output.result["attempts"] == 1
    assert step_output.result["text"] == "here is the summary"
    assert step_output.context_updates["inference_response"] == "here is the summary"
    # Published empty on success, so an earlier step's error is never read
    # as this turn's.
    assert step_output.context_updates["inference_error"] == ""
    assert effects.calls_made == 1


@pytest.mark.asyncio
async def test_a_turn_step_publishes_the_runtime_keys_lint_counts(
    demo_schema_registry, prompts_dir
) -> None:
    """flow_lint counts agent.models.TURN_RUNTIME_KEYS as published by every
    runtime-owned turn step; this pins that list to what the runtime writes."""
    from agent.models import TURN_RUNTIME_KEYS

    flow = _demo_flow_def()
    effects = StubInferenceEffects(
        responses=[InferenceResult(text="ok", tokens_generated=1, finished=True)]
    )
    step_output = await _execute_turn_inference(
        step_def=flow.steps["generate"],
        step_input=_make_step_input(),
        flow_def=flow,
        inputs={},
        effects=effects,
        _step_name="generate",
    )
    assert set(step_output.context_updates) == TURN_RUNTIME_KEYS


@pytest.mark.parametrize(
    "result, published",
    [
        # A multi-file batch generation that hit the token ceiling
        # (finish_reason == length) is sliced for whatever completed; the
        # slicer reports the truncation so missing files route to per-file
        # creation instead of being misread as the model omitting them.
        # inference_tokens_generated rides along for the batch economics note.
        pytest.param(
            InferenceResult(text="partial output", tokens_generated=42, truncated=True),
            {"inference_truncated": True, "inference_tokens_generated": 42},
            id="truncated",
        ),
        pytest.param(
            InferenceResult(text="complete output", tokens_generated=7),
            {
                "inference_truncated": False,
                "inference_tokens_generated": 7,
                "inference_degenerate": False,
                "inference_request_id": "",
            },
            id="clean",
        ),
        # The server aborted the turn as degenerate: the text is empty here,
        # but the partial generation sits in its runaway-capture log under
        # the request id, and the batch slicer salvages completed FILE
        # blocks from it (bartowski 2026-08-02: 8 of 9 files complete in a
        # discarded 45k-token orbit). Both keys are read through getattr
        # defaults, so a renamed field would publish False / "" for ever.
        pytest.param(
            InferenceResult(
                text="",
                tokens_generated=0,
                error="degenerate",
                failure=FailureKind.DEGENERATE,
                request_id="ouro-x",
            ),
            {"inference_degenerate": True, "inference_request_id": "ouro-x"},
            id="degenerate",
        ),
    ],
)
@pytest.mark.asyncio
async def test_a_turn_publishes_its_generation_health(
    result, published, prompts_dir
) -> None:
    flow = _demo_flow_def(
        turn=_turn(response_shape="code", response={"language": ""}, retries=0)
    )
    step_output = await _execute_turn_inference(
        step_def=flow.steps["generate"],
        step_input=_make_step_input(),
        flow_def=flow,
        inputs={},
        effects=StubInferenceEffects(responses=[result]),
    )
    assert published, "a row must name at least one key"
    assert {k: step_output.context_updates[k] for k in published} == published


@pytest.mark.asyncio
async def test_turn_inference_publishes_keys_map_to_response(
    demo_schema_registry, prompts_dir
) -> None:
    """The `publishes` list on the step still maps to the response text."""
    step = StepDefinition.model_validate(
        {
            "action": "inference",
            "description": "t",
            "turn": _turn().model_dump(),
            "publishes": ["summary", "my_response"],
        }
    )
    flow = FlowDefinition.model_validate(
        {
            "flow": "test",
            "steps": {
                "generate": step.model_dump(),
                "done": {
                    "action": "noop",
                    "description": "d",
                    "terminal": True,
                    "status": "success",
                },
                "failed": {
                    "action": "noop",
                    "description": "f",
                    "terminal": True,
                    "status": "failed",
                },
            },
            "entry": "generate",
        }
    )
    effects = StubInferenceEffects(
        responses=[InferenceResult(text="hello world", tokens_generated=2)]
    )

    step_output = await _execute_turn_inference(
        step_def=flow.steps["generate"],
        step_input=_make_step_input(),
        flow_def=flow,
        inputs={},
        effects=effects,
    )

    assert step_output.context_updates["summary"] == "hello world"
    assert step_output.context_updates["my_response"] == "hello world"
    assert step_output.context_updates["inference_response"] == "hello world"


# ──────────────────────────────────────────────────────────────────────
# _execute_turn_inference — retry behavior
# ──────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_turn_inference_retries_on_empty_response(
    demo_schema_registry, prompts_dir
) -> None:
    """Empty responses → retry up to turn.retries+1 attempts. Third
    attempt succeeds."""
    flow = _demo_flow_def(turn=_turn(retries=3))
    effects = StubInferenceEffects(
        responses=[
            InferenceResult(text="", tokens_generated=0),
            InferenceResult(text="", tokens_generated=0),
            InferenceResult(text="finally got one", tokens_generated=3),
        ]
    )

    step_output = await _execute_turn_inference(
        step_def=flow.steps["generate"],
        step_input=_make_step_input(),
        flow_def=flow,
        inputs={},
        effects=effects,
    )

    assert step_output.result["turn_outcome"] == "default"
    assert step_output.result["attempts"] == 3
    assert step_output.result["text"] == "finally got one"
    assert effects.calls_made == 3


@pytest.mark.asyncio
async def test_turn_inference_exhausts_retries_emits_no_answer(
    demo_schema_registry, prompts_dir
) -> None:
    """All attempts return empty → turn_outcome="no_answer"."""
    flow = _demo_flow_def(turn=_turn(retries=2))  # 3 total attempts
    effects = StubInferenceEffects(
        responses=[
            InferenceResult(text="", tokens_generated=0),
            InferenceResult(text="   ", tokens_generated=0),  # whitespace also empty
            InferenceResult(text="", tokens_generated=0),
        ]
    )

    step_output = await _execute_turn_inference(
        step_def=flow.steps["generate"],
        step_input=_make_step_input(),
        flow_def=flow,
        inputs={},
        effects=effects,
    )

    assert step_output.result["turn_outcome"] == "no_answer"
    assert step_output.result["attempts"] == 3
    assert effects.calls_made == 3


@pytest.mark.asyncio
async def test_turn_inference_zero_retries_means_single_attempt(
    demo_schema_registry, prompts_dir
) -> None:
    """retries=0 → one attempt total, no retry even on empty response."""
    flow = _demo_flow_def(turn=_turn(retries=0))
    effects = StubInferenceEffects(
        responses=[InferenceResult(text="", tokens_generated=0)]
    )

    step_output = await _execute_turn_inference(
        step_def=flow.steps["generate"],
        step_input=_make_step_input(),
        flow_def=flow,
        inputs={},
        effects=effects,
    )

    assert step_output.result["turn_outcome"] == "no_answer"
    assert step_output.result["attempts"] == 1
    assert effects.calls_made == 1


@dataclass
class _NotingStubEffects(StubInferenceEffects):
    """The stub plus the mission-note channel, recording each note."""

    notes: list[dict] = field(default_factory=list)

    async def push_note(self, content, category="general", tags=None, source_flow=""):
        self.notes.append(
            {
                "content": content,
                "category": category,
                "tags": list(tags or []),
                "source_flow": source_flow,
            }
        )
        return True


@pytest.mark.asyncio
async def test_an_empty_reply_cut_at_the_token_limit_is_not_resent(
    demo_schema_registry, prompts_dir, caplog
) -> None:
    """An empty reply whose generation stopped at max_tokens is not resent
    (the same request at the same limit ends the same way): the turn takes
    no_answer after one call, logs a WARNING naming flow, step, limit and
    tokens generated, and leaves the same fact as a mission note."""
    flow = _demo_flow_def(turn=_turn(retries=3, config={"max_tokens": 4096}))
    effects = _NotingStubEffects(
        responses=[
            InferenceResult(
                text="", tokens_generated=4096, generated_tokens=4096, truncated=True
            ),
            # Must NOT be consumed: a capped empty reply is not resent.
            InferenceResult(text="never reached", tokens_generated=2),
        ]
    )

    with caplog.at_level("WARNING", logger="agent.runtime"):
        step_output = await _execute_turn_inference(
            step_def=flow.steps["generate"],
            step_input=_make_step_input(),
            flow_def=flow,
            inputs={},
            effects=effects,
            _step_name="generate",
        )

    assert effects.calls_made == 1
    assert step_output.result["turn_outcome"] == "no_answer"
    assert step_output.result["attempts"] == 1
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    for fact in ("test_flow/generate", "max_tokens 4096", "after 4096 tokens"):
        assert fact in warnings[0]
    assert [n["tags"] for n in effects.notes] == [
        ["token_limit", "test_flow", "generate"]
    ]
    assert effects.notes[0]["content"] == warnings[0]
    assert step_output.observations == warnings[0]


@pytest.mark.asyncio
async def test_an_empty_reply_not_cut_at_the_limit_is_still_retried(
    demo_schema_registry, prompts_dir
) -> None:
    """An empty reply that ended on its own (not truncated) keeps the retry,
    and leaves no token-limit note."""
    flow = _demo_flow_def(turn=_turn(retries=1, config={"max_tokens": 4096}))
    effects = _NotingStubEffects(
        responses=[
            InferenceResult(text="", tokens_generated=12, truncated=False),
            InferenceResult(text="an answer", tokens_generated=2),
        ]
    )

    step_output = await _execute_turn_inference(
        step_def=flow.steps["generate"],
        step_input=_make_step_input(),
        flow_def=flow,
        inputs={},
        effects=effects,
    )

    assert effects.calls_made == 2
    assert step_output.result["turn_outcome"] == "default"
    assert effects.notes == []


@pytest.mark.asyncio
async def test_turn_inference_error_breaks_out_of_retry_loop(
    demo_schema_registry, prompts_dir
) -> None:
    """Inference errors → no retry; classify as no_answer immediately."""
    flow = _demo_flow_def(turn=_turn(retries=3))
    effects = StubInferenceEffects(
        responses=[
            InferenceResult(
                text="",
                tokens_generated=0,
                finished=False,
                error="connection refused",
            ),
            # Should NOT be consumed — errors don't retry.
            InferenceResult(text="never reached", tokens_generated=1),
        ]
    )

    step_output = await _execute_turn_inference(
        step_def=flow.steps["generate"],
        step_input=_make_step_input(),
        flow_def=flow,
        inputs={},
        effects=effects,
    )

    assert step_output.result["turn_outcome"] == "no_answer"
    assert step_output.result["attempts"] == 1
    assert step_output.result["error"] == "connection refused"
    assert effects.calls_made == 1
    # The step after a no_answer must be able to tell "never served" from
    # "the model did not answer" (FIX_LIST tier_20260924 §11.1): the error
    # rides the context, not only the observation string.
    assert step_output.context_updates["inference_error"] == "connection refused"


# ──────────────────────────────────────────────────────────────────────
# _execute_turn_inference — config + rendering
# ──────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_turn_inference_config_comes_from_turn_not_step_input(
    demo_schema_registry, prompts_dir
) -> None:
    """turn.config.temperature is authoritative for turn-based steps,
    not the merged step_input.config."""
    flow = _demo_flow_def(turn=_turn(config={"temperature": "t*0.0"}))

    captured_config: dict[str, Any] = {}

    class CapturingEffects:
        async def run_inference(
            self, prompt: str, config_overrides: dict | None = None
        ) -> InferenceResult:
            if config_overrides:
                captured_config.update(config_overrides)
            return InferenceResult(text="ok", tokens_generated=1)

    effects = CapturingEffects()
    await _execute_turn_inference(
        step_def=flow.steps["generate"],
        step_input=_make_step_input(),
        flow_def=flow,
        inputs={},
        effects=effects,
    )

    assert captured_config.get("temperature") == "t*0.0"


@pytest.mark.asyncio
async def test_turn_inference_prompt_rendered_via_turn_renderer(
    demo_schema_registry, prompts_dir
) -> None:
    """The prompt sent to inference includes the banner and rendered
    sections — evidence TurnRenderer is being used."""
    turn = _turn(
        sections=[
            {"type": "role", "template": "personas/tester", "required": True},
            {"type": "instruction", "template": "demo/instructions", "required": True},
            {"type": "envelope", "required": True},
        ]
    )
    flow = _demo_flow_def(turn=turn)
    effects = StubInferenceEffects(
        responses=[InferenceResult(text='{"result": "x"}', tokens_generated=5)]
    )

    await _execute_turn_inference(
        step_def=flow.steps["generate"],
        step_input=_make_step_input(),
        flow_def=flow,
        inputs={"task_name": "verify"},
        effects=effects,
    )

    prompt = effects.prompts_seen[0]
    assert prompt.startswith(_BANNERS["json_document"])
    assert "test subject" in prompt  # from persona template
    assert "Produce a demo result for verify" in prompt  # input substitution
    assert "```json" in prompt  # envelope


# ──────────────────────────────────────────────────────────────────────
# _resolve_turn_transition
# ──────────────────────────────────────────────────────────────────────


_ROUTES = {
    "default": "dflt_step",
    "no_answer": "na_step",
    "options": {"__conclude__": "end_session", "my_option": "other_step"},
}


@pytest.mark.parametrize(
    "result, expected",
    [
        pytest.param({"turn_outcome": "default"}, "dflt_step", id="default"),
        pytest.param({"turn_outcome": "no_answer"}, "na_step", id="no_answer"),
        # Absent turn_outcome (should not happen; a regression defence)
        # falls to default, not no_answer.
        pytest.param({}, "dflt_step", id="outcome_missing"),
        # A menu outcome "option:<key>" routes via transitions.options.
        pytest.param(
            {"turn_outcome": "option:__conclude__"}, "end_session", id="option"
        ),
        pytest.param(
            {"turn_outcome": "option:my_option"}, "other_step", id="other_option"
        ),
        # An option key not in transitions.options takes default.
        pytest.param(
            {"turn_outcome": "option:unknown_key"}, "dflt_step", id="unmapped_option"
        ),
    ],
)
def test_resolve_turn_transition(result, expected) -> None:
    out = StepOutput(result=result, observations="")
    assert _resolve_turn_transition(_turn(transitions=_ROUTES), out) == expected


# ──────────────────────────────────────────────────────────────────────
# The prompt_template path
# ──────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_an_inference_step_with_neither_turn_nor_template_is_refused() -> None:
    """flows/shared/flow.cue refuses this shape at compile time; the runtime
    refuses it too, naming both fields, rather than render nothing."""
    step = StepDefinition(action="inference", description="neither")
    flow = FlowDefinition(flow="t", entry="s", steps={"s": step})

    with pytest.raises(FlowRuntimeError, match="prompt_template.*turn"):
        await _execute_inference_action(
            step_def=step,
            step_input=_make_step_input(),
            flow_def=flow,
            inputs={},
            effects=StubInferenceEffects(responses=[]),
        )


# ══════════════════════════════════════════════════════════════════════
# Regression tests — issues discovered during the Step C live test
# ══════════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
async def test_turn_inference_consumes_session_injections_into_prompt() -> None:
    """Regression: turn-based inference steps must consume seed
    injections queued by upstream actions (start_diagnosis_session,
    run_session's start_session, etc.). Pre-fix, _execute_turn_inference
    bypassed the queue entirely — the model got a bare turn-render with
    no error context, no file contents, no charter.

    Verifies:
      - Queued injections get prepended to the rendered prompt
      - The injection queue drains via context_updates so a single seed
        doesn't replay on every subsequent inference
    """
    from agent.session_injections import queue as queue_injection

    turn = TurnDefinition.model_validate(
        {
            "response_shape": "menu_single",
            "sections": [
                {"type": "instruction", "literal": "Pick one:", "required": True},
                {"type": "options", "required": True},
                {"type": "envelope", "required": True},
            ],
            "response": {
                "options": {
                    "yes": {"key": "yes", "description": "y"},
                    "no": {"key": "no", "description": "n"},
                },
            },
            "transitions": {"default": "next", "no_answer": "fail"},
            "retries": 0,
        }
    )
    step_def = StepDefinition.model_validate(
        {
            "action": "inference",
            "description": "test",
            "turn": turn.model_dump(by_alias=True),
        }
    )
    flow_def = FlowDefinition.model_validate(
        {"flow": "t", "steps": {"s": step_def.model_dump(by_alias=True)}, "entry": "s"}
    )

    # Build a context with a seed injection queued, as start_session would.
    context: dict[str, Any] = {"inference_session_id": "sess-42"}
    queue_injection(context, context, "SEED CONTEXT: error=ModuleNotFoundError")

    step_input = StepInput(
        task="t",
        context=context,
        config={},
        params={},
        meta=_make_meta(),
        effects=None,
        turn=turn,
    )

    class CapturingSessionEffects:
        def __init__(self) -> None:
            self.prompt_seen = ""

        async def session_inference(self, session_id, prompt, config_overrides=None):
            self.prompt_seen = prompt
            return InferenceResult(text='{"choice": "yes"}', tokens_generated=3)

        async def emit_trace(self, ev):  # no-op
            pass

    effects = CapturingSessionEffects()
    out = await _execute_turn_inference(
        step_def=step_def,
        step_input=step_input,
        flow_def=flow_def,
        inputs={},
        effects=effects,
    )

    # Seed reached the model
    assert "SEED CONTEXT: error=ModuleNotFoundError" in effects.prompt_seen
    # Turn's own rendered content is still there after the seed
    assert "Pick one:" in effects.prompt_seen
    # Queue drains the seed via consume — but for menu turns with a
    # successfully-extracted choice, an acceptance signal is queued
    # afterward (e39 round). The original seed must be gone from
    # the queue; only the new acceptance signal remains.
    remaining = out.context_updates.get("session_injections", [])
    assert "SEED CONTEXT" not in " ".join(remaining)
    # Acceptance signal queued for the next turn
    assert any("was accepted" in s for s in remaining)


@pytest.mark.asyncio
async def test_turn_inference_does_not_double_emit_trace_on_session_path() -> None:
    """Regression: _execute_turn_inference was emitting InferenceCall
    while LocalEffects.session_inference also emits one — producing two
    trace rows per logical inference and inflating cost reports 2x.
    The runtime emit should be skipped when session_id is set."""
    from agent.trace import InferenceCall

    turn = TurnDefinition.model_validate(
        {
            "response_shape": "prose",
            "sections": [
                {"type": "instruction", "literal": "Describe.", "required": True},
                {"type": "envelope", "absent_means": "prose has none"},
            ],
            "response": {},
            "transitions": {"default": "next", "no_answer": "fail"},
            "retries": 0,
        }
    )
    step_def = StepDefinition.model_validate(
        {
            "action": "inference",
            "description": "test",
            "turn": turn.model_dump(by_alias=True),
        }
    )
    flow_def = FlowDefinition.model_validate(
        {"flow": "t", "steps": {"s": step_def.model_dump(by_alias=True)}, "entry": "s"}
    )
    step_input = StepInput(
        task="t",
        context={"inference_session_id": "sess-7"},
        config={},
        params={},
        meta=_make_meta(),
        effects=None,
        turn=turn,
    )

    class CountingEffects:
        def __init__(self) -> None:
            self.emit_count = 0

        async def session_inference(self, session_id, prompt, config_overrides=None):
            return InferenceResult(text="some prose", tokens_generated=2)

        async def emit_trace(self, ev):
            if isinstance(ev, InferenceCall):
                self.emit_count += 1

    effects = CountingEffects()
    await _execute_turn_inference(
        step_def=step_def,
        step_input=step_input,
        flow_def=flow_def,
        inputs={},
        effects=effects,
    )

    # LocalEffects emits; runtime does NOT duplicate on the session path.
    # This stub is the effects layer itself, so it emits zero (we don't
    # exercise LocalEffects here) — the check is that the RUNTIME path
    # doesn't fire its own emit when session_id is present.
    assert effects.emit_count == 0, (
        f"Runtime should not emit InferenceCall on session path "
        f"(LocalEffects.session_inference owns that). Got {effects.emit_count}."
    )


@pytest.mark.asyncio
async def test_turn_inference_still_emits_trace_on_stateless_path() -> None:
    """Complement to the above: on the stateless run_inference path the
    EFFECT records the turn (exactly one row), carrying the runtime's
    annotation — purpose ``step_inference`` and the retry index — and the
    runtime adds no row of its own."""
    from agent.trace import InferenceCall, build_inference_call

    turn = TurnDefinition.model_validate(
        {
            "response_shape": "prose",
            "sections": [
                {"type": "instruction", "literal": "Describe.", "required": True},
                {"type": "envelope", "absent_means": "prose has none"},
            ],
            "response": {},
            "transitions": {"default": "next", "no_answer": "fail"},
            "retries": 0,
        }
    )
    step_def = StepDefinition.model_validate(
        {
            "action": "inference",
            "description": "test",
            "turn": turn.model_dump(by_alias=True),
        }
    )
    flow_def = FlowDefinition.model_validate(
        {"flow": "t", "steps": {"s": step_def.model_dump(by_alias=True)}, "entry": "s"}
    )
    # No inference_session_id / edit_session_id / session_id in context
    step_input = StepInput(
        task="t",
        context={},
        config={},
        params={},
        meta=_make_meta(),
        effects=None,
        turn=turn,
    )

    class CountingEffects:
        def __init__(self) -> None:
            self.events: list = []

        async def run_inference(self, prompt, config_overrides=None):
            result = InferenceResult(text="some prose", tokens_generated=2)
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

        async def emit_trace(self, ev):
            if isinstance(ev, InferenceCall):
                self.events.append(ev)

    effects = CountingEffects()
    await _execute_turn_inference(
        step_def=step_def,
        step_input=step_input,
        flow_def=flow_def,
        inputs={},
        effects=effects,
    )

    assert len(effects.events) == 1, (
        f"the stateless turn must be recorded exactly once, by the effect "
        f"(the runtime only annotates). Got {len(effects.events)}."
    )
    ev = effects.events[0]
    assert ev.purpose == "step_inference" and ev.call_attempt == 1
    assert ev.prompt_content and "Describe." in ev.prompt_content


def _make_meta():
    from agent.models import FlowMeta

    return FlowMeta(flow_name="t", step_id="s")


# ══════════════════════════════════════════════════════════════════════
# Regression tests — issues discovered in the a85f381e live run
# ══════════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
async def test_a_turn_step_reads_the_ambient_session_keys_it_does_not_declare() -> None:
    """Regression (a85f381e): AMBIENT_CONTEXT_KEYS held only
    ``session_injections``, so a turn step that declared only its flow's own
    session key (diagnose_issue's ``diagnosis_session_id``) had
    ``inference_session_id`` stripped by the runtime's context filter.
    pick_file and pick_action found no session, fell back to stateless
    run_inference, never consumed the queued seed, and hit 180 s timeouts
    (18x in the trace) on a bare menu.

    Run through execute_flow, so the filter (_build_step_input) is on the
    path: the session path is taken with the upstream session's id, and the
    queued seed reaches the prompt."""
    from agent.session_injections import queue as queue_injection

    turn = TurnDefinition.model_validate(
        {
            "response_shape": "prose",
            "sections": [
                {"type": "instruction", "literal": "Describe.", "required": True},
                {"type": "envelope", "absent_means": "prose has none"},
            ],
            "response": {},
            "transitions": {"default": "done", "no_answer": "done"},
            "retries": 0,
        }
    )
    flow_def = FlowDefinition.model_validate(
        {
            "flow": "t",
            "steps": {
                "s": {
                    "action": "inference",
                    "description": "declares only its flow's own session key",
                    "turn": turn.model_dump(by_alias=True),
                    "context": {"required": ["diagnosis_session_id"]},
                },
                "done": {"action": "noop", "terminal": True, "status": "done"},
            },
            "entry": "s",
        }
    )
    # As if start_diagnosis_session already ran: both ids, and a seed.
    inputs: dict[str, Any] = {
        "diagnosis_session_id": "diag-42",
        "inference_session_id": "diag-42",
    }
    queue_injection(inputs, inputs, "SEED CONTEXT: error=ModuleNotFoundError")

    class PathRecordingEffects:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str | None, str]] = []

        async def session_inference(self, session_id, prompt, config_overrides=None):
            self.calls.append(("session", session_id, prompt))
            return InferenceResult(text="ok", tokens_generated=1)

        async def run_inference(self, prompt, config_overrides=None):
            self.calls.append(("stateless", None, prompt))
            return InferenceResult(text="ok", tokens_generated=1)

    async def noop(step_input: StepInput) -> StepOutput:
        return StepOutput(result={})

    effects = PathRecordingEffects()
    flow_def = entered_with(flow_def, *inputs)
    result = await execute_flow(flow_def, inputs, {"noop": noop}, effects=effects)

    assert result.status == "done"
    assert [(path, sid) for path, sid, _ in effects.calls] == [("session", "diag-42")]
    assert "SEED CONTEXT: error=ModuleNotFoundError" in effects.calls[0][2]


@pytest.mark.asyncio
async def test_turn_inference_menu_arg_preserves_trailing_newline_when_fenced() -> None:
    """End-to-end guard for the PTY "phantom": a fenced menu_compound reply
    whose arg ends in ``\\n`` must publish that arg WITH the newline intact.

    The model fences its reply (```` ```json … ``` ````); json_repair ate the
    trailing ``\\n`` from the command arg because the closing fence is trailing
    slop, so a ``send_input`` of ``"look\\n"`` reached the PTY as ``"look"`` and
    the game's input() blocked forever — a hang the harness mis-reported as a
    program defect. Fixed in parse_llm_json (recovery now fires on any trailing
    content); this asserts the whole runtime path preserves it.
    """
    turn = TurnDefinition.model_validate(
        {
            "response_shape": "menu_compound",
            "sections": [
                {"type": "instruction", "literal": "Pick:", "required": True},
                {"type": "options", "required": True},
                {"type": "envelope", "required": True},
            ],
            "response": {
                "options": {
                    "send_input": {
                        "key": "send_input",
                        "description": "Send input to the program",
                        "arg": {"name": "text", "description": "Text to send"},
                    },
                },
                "publish_selection": "planned_action",
            },
            "transitions": {
                "default": "next",
                "no_answer": "fail",
                "options": {"send_input": "exec"},
            },
            "retries": 0,
        }
    )
    step_def = StepDefinition.model_validate(
        {
            "action": "inference",
            "description": "test",
            "turn": turn.model_dump(by_alias=True),
        }
    )
    flow_def = FlowDefinition.model_validate(
        {
            "flow": "t",
            "steps": {"s": step_def.model_dump(by_alias=True)},
            "entry": "s",
        }
    )
    step_input = StepInput(
        task="t",
        context={},
        config={},
        params={},
        meta=_make_meta(),
        effects=None,
        turn=turn,
    )

    class ScriptedEffects:
        async def run_inference(self, prompt, config_overrides=None):
            # Fenced reply, exactly as small models emit it.
            return InferenceResult(
                text='```json\n{"choice": "send_input", "text": "look\\n"}\n```',
                tokens_generated=10,
            )

        async def emit_trace(self, ev):
            pass

    out = await _execute_turn_inference(
        step_def=step_def,
        step_input=step_input,
        flow_def=flow_def,
        inputs={},
        effects=ScriptedEffects(),
    )

    assert out.context_updates.get("planned_action") == "send_input"
    assert out.context_updates.get("planned_action_arg") == "look\n", (
        f"trailing newline must survive the fenced menu_compound path; got "
        f"{out.context_updates.get('planned_action_arg')!r}"
    )
