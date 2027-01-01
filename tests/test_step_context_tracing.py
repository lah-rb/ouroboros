"""Tests for the ``step_context`` plumbing and session-inference trace events.

Background
----------
Before this instrumentation, ``session_inference`` calls fired directly
from inside actions — every turn in ``diagnosis_session_actions`` and
the AST-edit actions — were invisible to the trace. The runtime's
``_execute_inference_action`` emitted ``InferenceCall`` events only for
steps declared as ``action: inference``; 19 in-action session call sites
were a black box. See the a12 trace post-mortem for impact.

The §4.7 contextvars approach binds mission_id/cycle/flow/step around
each action dispatch; effects read it opportunistically when emitting
trace events. These tests assert:

1. The context var is bound inside a ``step_context`` block and cleared
   afterward, preserving any prior value.
2. Effects' ``session_inference`` emits an ``InferenceCall`` trace event
   with the bound context when called inside a step.
3. Outside a step, ``session_inference`` does not emit a trace event
   (callers from tests/tooling don't pollute the trace).
4. LocalEffects itself emits SessionStart/SessionEnd, CommandRun,
   McpToolCall and NotePushed inside a step, and nothing outside one.
"""

from __future__ import annotations

import sys

import pytest

from agent.effects.local import LocalEffects
from agent.effects.mock import MockEffects
from agent.trace import (
    _NOTE_PREVIEW_CHARS,
    _OUTPUT_PREVIEW_CHARS,
    CommandRun,
    InferenceCall,
    McpToolCall,
    NotePushed,
    SessionEnd,
    SessionStart,
    get_step_context,
    step_context,
)

# ── context var plumbing ─────────────────────────────────────────────


def test_step_context_is_none_outside_block():
    """No step context bound at module-import-time or in test setup."""
    assert get_step_context() is None


def test_step_context_binds_fields_inside_block():
    """Inside the block, get_step_context returns the bound dict."""
    with step_context(
        mission_id="m1", cycle=7, flow="diagnose_issue", step="start_session"
    ):
        ctx = get_step_context()
        assert ctx is not None
        assert ctx["mission_id"] == "m1"
        assert ctx["cycle"] == 7
        assert ctx["flow"] == "diagnose_issue"
        assert ctx["step"] == "start_session"


def test_step_context_restores_prior_value_after_exit():
    """Token-based reset preserves nesting semantics."""
    with step_context(mission_id="outer", cycle=1, flow="f_outer", step="s_outer"):
        assert get_step_context()["flow"] == "f_outer"
        with step_context(mission_id="inner", cycle=2, flow="f_inner", step="s_inner"):
            assert get_step_context()["flow"] == "f_inner"
        # After inner exits, outer is restored.
        assert get_step_context()["flow"] == "f_outer"
    # After outer exits, baseline is None.
    assert get_step_context() is None


# ── Sub-flows inherit the parent step's attribution ──────────────────
#
# A sub-flow's inputs come from its input_map, which never carries the
# loop's synthetic _trace_cycle, and rarely the goal. Every sub-flow row
# (run_session's tester turns, patch's writes) recorded cycle 0 and no goal
# (tier_20260924-191710: 358 turns; the cycle-40 fix commit read cyc=0).


def _two_level(child_input_map: dict) -> dict:
    from agent.models import FlowDefinition, StepDefinition

    def _then_done(**kw):
        return StepDefinition(
            resolver={
                "type": "rule",
                "rules": [{"condition": "true", "transition": "done"}],
            },
            **kw,
        )

    def _done():
        return StepDefinition(
            action="noop", description="end", terminal=True, status="success"
        )

    return {
        "parent": FlowDefinition(
            flow="parent",
            input={"optional": ["mission_id", "goal_id", "flow_directive"]},
            entry="call",
            steps={
                "call": _then_done(
                    action="flow",
                    flow="child",
                    description="run the child",
                    input_map=child_input_map,
                ),
                "done": _done(),
            },
        ),
        "child": FlowDefinition(
            flow="child",
            input={"optional": ["mission_id", "goal_id", "flow_directive"]},
            entry="peek",
            steps={
                "peek": _then_done(action="peek", description="look"),
                "done": _done(),
            },
        ),
    }


async def _run_two_level(child_input_map: dict) -> dict:
    from agent.models import StepOutput
    from agent.runtime import execute_flow

    seen: dict = {}

    async def peek(step_input) -> StepOutput:
        seen.update(get_step_context() or {})
        return StepOutput(result={})

    async def noop(step_input) -> StepOutput:
        return StepOutput(result={})

    flows = _two_level(child_input_map)
    await execute_flow(
        flow_def=flows["parent"],
        inputs={
            "mission_id": "m1",
            "_trace_cycle": 40,
            "goal_id": "g-parent",
            "flow_directive": "Fix the examine command",
        },
        action_registry={"peek": peek, "noop": noop},
        effects=MockEffects(),
        flow_registry=flows,
    )
    return seen


@pytest.mark.asyncio
async def test_a_sub_flow_step_inherits_the_parent_steps_attribution():
    seen = await _run_two_level({})
    assert seen["flow"] == "child" and seen["step"] == "peek"
    assert seen["mission_id"] == "m1"
    assert seen["cycle"] == 40
    assert seen["goal_id"] == "g-parent"
    assert seen["flow_directive"] == "Fix the examine command"


@pytest.mark.asyncio
async def test_a_sub_flows_own_goal_wins_over_the_parents():
    seen = await _run_two_level({"goal_id": "g-child"})
    assert seen["goal_id"] == "g-child"
    assert seen["cycle"] == 40


@pytest.mark.asyncio
async def test_a_steps_observations_reach_its_step_end_bounded():
    """The quality gate's PASSING conclusion was unrecoverable after the fact:
    no note (fail-only), no trace field, and a server log truncated per boot.
    StepEnd carries the step's observations, capped so it stays a review aid
    (the old test built a StepEnd by hand and never ran the cap)."""
    from agent.models import StepOutput
    from agent.runtime import _OBSERVATIONS_PREVIEW_CAP, execute_flow
    from agent.trace import StepEnd

    long_text = "the gate passed: " + "x" * 5000

    async def talk(step_input) -> StepOutput:
        return StepOutput(result={}, observations=long_text)

    async def noop(step_input) -> StepOutput:
        return StepOutput(result={})

    flows = _two_level({})
    fx = MockEffects()
    await execute_flow(
        flow_def=flows["child"],
        inputs={"mission_id": "m1"},
        action_registry={"peek": talk, "noop": noop},
        effects=fx,
        flow_registry=flows,
    )
    (end,) = [e for e in fx.trace_events if isinstance(e, StepEnd) and e.step == "peek"]
    assert end.observations_preview == long_text[:_OBSERVATIONS_PREVIEW_CAP]


# ── Effects-side emission ────────────────────────────────────────────


@pytest.mark.asyncio
async def test_mock_session_inference_emits_trace_event_inside_step_context():
    """When called inside step_context, MockEffects emits InferenceCall."""
    effects = MockEffects(inference_responses=["acknowledged"])
    session_id = await effects.start_inference_session()

    with step_context(
        mission_id="test-mission",
        cycle=3,
        flow="diagnose_issue",
        step="start_session",
    ):
        await effects.session_inference(session_id, "seed prompt")

    inference_events = [e for e in effects.trace_events if isinstance(e, InferenceCall)]
    assert len(inference_events) == 1
    event = inference_events[0]
    assert event.flow == "diagnose_issue"
    assert event.step == "start_session"
    assert event.cycle == 3
    assert event.mission_id == "test-mission"
    assert event.purpose == "session_inference"
    assert event.tokens_in > 0  # "seed prompt" splits into two tokens


@pytest.mark.asyncio
async def test_mock_session_inference_outside_step_context_no_trace_event():
    """Calls from outside a bound step context do not emit trace events."""
    effects = MockEffects(inference_responses=["response"])
    session_id = await effects.start_inference_session()

    # No step_context wrapper.
    await effects.session_inference(session_id, "prompt")

    inference_events = [e for e in effects.trace_events if isinstance(e, InferenceCall)]
    assert inference_events == []


@pytest.mark.asyncio
async def test_mock_session_inference_emits_one_event_per_turn():
    """Each call within the block emits exactly one event."""
    effects = MockEffects(inference_responses=["r1", "r2", "r3"])
    session_id = await effects.start_inference_session()

    with step_context(
        mission_id="m", cycle=1, flow="diagnose_issue", step="trace_symbols"
    ):
        await effects.session_inference(session_id, "turn 1")
        await effects.session_inference(session_id, "turn 2")
        await effects.session_inference(session_id, "turn 3")

    inference_events = [e for e in effects.trace_events if isinstance(e, InferenceCall)]
    assert len(inference_events) == 3
    # All three carry the same step attribution because they fire in
    # the same step_context block.
    assert all(e.step == "trace_symbols" for e in inference_events)
    assert all(e.purpose == "session_inference" for e in inference_events)


# ── LocalEffects' own emission ───────────────────────────────────────
#
# The five events below are emitted by LocalEffects (agent/effects/local.py).
# Until 2026-12-13 they were tested on MockEffects, which carries its own copy
# of the emission code: switching all five production sites off left the suite
# green. These drive LocalEffects in a temporary workspace; the trace sink is
# its own `emit_trace` (overridden to collect), the inference client a stub (no
# server), the MCP client a stub (no subprocess).


class _StubSessions:
    """The two session calls LocalEffects makes on its inference client."""

    async def start_session(self, config, from_snapshot=None):
        return "sess-1"

    async def end_session(self, session_id):
        return True


class _StubMcp:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    async def connect(self, server_command, server_name="", env=None):
        return "conn-7f3a"

    async def call_tool(self, connection_id, tool_name, arguments=None, timeout=60.0):
        if self.fail:
            raise RuntimeError("search quota exhausted")
        return {"results": ["a", "b"]}


class _TracedLocal(LocalEffects):
    def __init__(self, workspace, *, mcp_fails: bool = False) -> None:
        super().__init__(
            working_directory=str(workspace),
            inference_factory=lambda **_: _StubSessions(),
        )
        self.events: list = []
        self._mcp_client = _StubMcp(fail=mcp_fails)

    async def emit_trace(self, event) -> None:
        self.events.append(event)

    def of(self, kind) -> list:
        return [e for e in self.events if isinstance(e, kind)]


def _mission(workspace):
    from agent.persistence.models import MissionConfig, MissionState

    return MissionState(
        objective="o",
        status="active",
        config=MissionConfig(working_directory=str(workspace)),
    )


def _in_step(step: str = "s", flow: str = "f"):
    return step_context(mission_id="m", cycle=4, flow=flow, step=step)


@pytest.mark.asyncio
async def test_a_session_start_and_end_are_traced_with_their_own_steps(tmp_path):
    fx = _TracedLocal(tmp_path)
    with _in_step("start_session", "diagnose_issue"):
        sid = await fx.start_inference_session({"ttl_seconds": 600})
    with _in_step("end_session", "diagnose_issue"):
        assert await fx.end_inference_session(sid) is True
    (start,) = fx.of(SessionStart)
    (end,) = fx.of(SessionEnd)
    assert (start.session_id, start.config, start.step) == (
        "sess-1",
        {"ttl_seconds": 600},
        "start_session",
    )
    assert (end.session_id, end.success, end.step) == ("sess-1", True, "end_session")
    assert end.span_ms >= 0 and start.flow == end.flow == "diagnose_issue"


@pytest.mark.asyncio
async def test_a_command_is_traced_with_its_outcome(tmp_path):
    fx = _TracedLocal(tmp_path)
    with _in_step("execute_commands", "interact"):
        await fx.run_command(["echo", "hi"])
        await fx.run_command(["no-such-binary-xyz"])
    ran, missing = fx.of(CommandRun)
    assert (ran.command, ran.return_code, ran.timed_out) == ("echo hi", 0, False)
    assert ran.stdout_preview == "hi\n" and ran.wall_ms > 0
    assert (ran.flow, ran.step, ran.cycle) == ("interact", "execute_commands", 4)
    assert missing.command == "no-such-binary-xyz" and missing.return_code == -1
    assert missing.stderr_preview


@pytest.mark.asyncio
async def test_a_commands_long_output_is_cut_in_the_trace(tmp_path):
    fx = _TracedLocal(tmp_path)
    size = _OUTPUT_PREVIEW_CHARS + 500
    with _in_step():
        result = await fx.run_command(
            [sys.executable, "-c", f"print('x' * {size}, end='')"]
        )
    assert len(result.stdout) == size  # the caller gets it whole
    (event,) = fx.of(CommandRun)
    assert len(event.stdout_preview) < size and "truncated" in event.stdout_preview


@pytest.mark.asyncio
@pytest.mark.parametrize("fails", [False, True], ids=["answered", "raised"])
async def test_an_mcp_call_is_traced_under_its_server_name(tmp_path, fails):
    fx = _TracedLocal(tmp_path, mcp_fails=fails)
    with _in_step("search", "research"):
        conn = await fx.mcp_connect("exa", server_command=["exa-server"])
        try:
            await fx.mcp_call_tool(conn, "web_search_exa", {"query": "q", "n": 5})
        except RuntimeError:
            assert fails
    (event,) = fx.of(McpToolCall)
    assert (event.server, event.tool) == ("exa", "web_search_exa")  # not conn-7f3a
    assert set(event.arg_keys) == {"query", "n"} and event.step == "search"
    if fails:
        assert (event.error, event.result_preview) == ("search quota exhausted", "")
    else:
        assert event.error == "" and "results" in event.result_preview


@pytest.mark.asyncio
async def test_a_note_is_traced_with_whether_it_was_saved(tmp_path):
    fx = _TracedLocal(tmp_path)
    long_note = "root cause in loader.py " + "y" * _NOTE_PREVIEW_CHARS
    with _in_step("compile_diagnosis", "diagnose_issue"):
        # No mission saved yet: nothing to append to.
        assert await fx.push_note("lost", category="general") is False
        await fx.save_mission(_mission(tmp_path))
        assert await fx.push_note(
            long_note,
            category="failure_analysis",
            tags=["loader"],
            source_flow="diagnose_issue",
        )
    unsaved, saved = fx.of(NotePushed)
    assert unsaved.success is False
    assert saved.success is True
    assert (saved.category, saved.tags, saved.source_flow) == (
        "failure_analysis",
        ["loader"],
        "diagnose_issue",
    )
    assert saved.content_preview.startswith("root cause in loader.py")
    assert "truncated" in saved.content_preview


@pytest.mark.asyncio
async def test_nothing_is_traced_outside_a_step(tmp_path):
    """Calls from tests and tooling, outside any flow step, leave no events."""
    fx = _TracedLocal(tmp_path)
    await fx.save_mission(_mission(tmp_path))
    sid = await fx.start_inference_session()
    await fx.end_inference_session(sid)
    await fx.run_command(["echo", "hi"])
    conn = await fx.mcp_connect("exa", server_command=["exa-server"])
    await fx.mcp_call_tool(conn, "web_search_exa", {"query": "q"})
    assert await fx.push_note("a note") is True
    assert fx.events == []
