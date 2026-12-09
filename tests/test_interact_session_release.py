"""The tester's inference session is released on EVERY evaluation exit.

THE INCIDENT (tier_20260924-191710, 24 times — FIX_LIST §11.2). The tester's
plan turn was refused at the window (262,715 of 262,144 tokens); run_session
closed the PTY and handed the inference session up for the evaluation, by
design; the evaluation was refused too, and its `no_answer` edge went to
`flush_transient_failure` — past `end_eval_session_failure`, the step that
ends the session. The seat stayed held. The report compiler then waited the
server's 180 s and failed "busy", the next diagnosis waited another 180 s and
failed the same way, and the server's TTL freed the seat only minutes later.
Sessions started 377, ended 353.

The fix is an invariant on the compiled graph, pinned here: nothing that can
run inside the tester's session hands off to the flush steps directly. Every
evaluation exit, including a lost verdict, passes through the close first (a
no-op when the session was already released).
"""

from __future__ import annotations

import pytest

from tests.conftest import compiled_flows

CLOSE = "end_eval_session_failure"
FLUSH = ("flush_transient_failure", "flush_transient_success")


def _interact_steps() -> dict:
    return compiled_flows()["interact"]["steps"]


def test_a_lost_verdict_closes_the_session_before_the_failure_path():
    steps = _interact_steps()
    for name in ("evaluate_in_session", "evaluate_outcome"):
        assert steps[name]["turn"]["transitions"]["no_answer"] == CLOSE, name
    close = steps[CLOSE]
    assert close["action"] == "end_inference_session"
    assert close["resolver"]["rules"][0]["transition"] == "flush_transient_failure"


def test_no_inference_turn_in_interact_reaches_a_flush_without_the_close():
    """The invariant behind the fix. A turn's default, no_answer and option
    transitions may lead anywhere except straight to a flush step — the
    session a turn may be running in has to be closed on the way."""
    steps = _interact_steps()
    offenders = []
    for name, step in steps.items():
        transitions = (step.get("turn") or {}).get("transitions") or {}
        options = transitions.get("options") or {}
        targets = [transitions.get("default"), transitions.get("no_answer")]
        targets += list(options.values()) if isinstance(options, dict) else []
        if any(t in FLUSH for t in targets if t):
            offenders.append(name)
    assert offenders == []


# ── the quality gate's UX session (audited 2026-11-16) ──────────────────
#
# quality_gate opens one memoryful session, through run_session. Audited for
# the §11.2 leak: every step that judges it has a single `true` rule, so an
# empty or refused assessment still routes to a close — there is no edge past
# one. The pin below keeps it that way: with the closes removed from the
# graph, nothing after the session is reachable from it.


def _successors(step: dict) -> set[str]:
    out = {r["transition"] for r in (step.get("resolver") or {}).get("rules") or []}
    transitions = (step.get("turn") or {}).get("transitions") or {}
    out |= {transitions.get("default"), transitions.get("no_answer")}
    options = transitions.get("options") or {}
    out |= set(options.values()) if isinstance(options, dict) else set()
    return {t for t in out if t}


def _reachable(steps: dict, start: str, *, without) -> set[str]:
    closes = {without} if isinstance(without, str) else set(without)
    seen: set[str] = set()
    frontier = [start]
    while frontier:
        name = frontier.pop()
        if name in seen or name in closes or name not in steps:
            continue
        seen.add(name)
        frontier.extend(_successors(steps[name]))
    return seen


def test_every_path_out_of_the_quality_gates_ux_session_passes_the_close():
    steps = compiled_flows()["quality_gate"]["steps"]
    # Two closes since §6.2: release_ux_session (the assessment did not fit
    # in the session) and end_ux_session (a no-op after the first).
    closes = ("release_ux_session", "end_ux_session")
    for close in closes:
        assert steps[close]["action"] == "end_inference_session"
    # The session is live from run_ux_verification on; without a close, only
    # the steps that run INSIDE it are reachable — never the stateless
    # assessment, the summary or a terminal.
    assert _reachable(steps, "run_ux_verification", without=closes) == {
        "run_ux_verification",
        "choose_ux_eval_mode",
        "evaluate_ux_session",
        "check_ux_assessment",
    }
    # ...and the same holds for interact's evaluation, by the same reading.
    interact = _interact_steps()
    for close in ("end_eval_session_success", "end_eval_session_failure"):
        assert interact[close]["action"] == "end_inference_session"
    past_the_close = _reachable(interact, "evaluate_in_session", without=CLOSE)
    assert "flush_transient_failure" not in past_the_close
    assert "compile_report_failure" not in past_the_close


# ── the quality gate's assessment has a stateless path (FIX_LIST §6.2) ──
#
# The gate's UX session has no turn budget by design, so it is the session
# most likely to fill the window; the assessment rode it unconditionally and,
# refused, came back empty — and the summary includes it only `when` it is
# non-empty, so the gate's verdict was formed without its UX half and nothing
# said so. interact got a chooser for its verdict; the gate now uses the same
# one, and an assessment that is lost anyway is recorded as lost.


def test_the_gate_chooses_where_to_assess_and_the_stateless_path_releases_first():
    steps = compiled_flows()["quality_gate"]["steps"]
    assert steps["run_ux_verification"]["resolver"]["rules"][0]["transition"] == (
        "choose_ux_eval_mode"
    )
    choose = steps["choose_ux_eval_mode"]
    assert choose["action"] == "probe_eval_context"
    # Sized on THIS step's prompt and objective, not interact's.
    assert choose["params"] == {
        "objective_key": "mission_objective",
        "templates": ["quality_gate/evaluate_ux_session"],
    }
    rules = choose["resolver"]["rules"]
    assert rules[0] == {
        "condition": "result.in_session_fits == true",
        "transition": "evaluate_ux_session",
    }
    assert rules[1]["transition"] == "release_ux_session"
    release = steps["release_ux_session"]
    assert release["resolver"]["rules"][0]["transition"] == "evaluate_ux_stateless"
    stateless = steps["evaluate_ux_stateless"]
    # The transcript rides under its own key, fitted to the window; the
    # in-session step renders the same template and must not see it.
    assert stateless["fit"] == {"ux_transcript": "tail"}
    assert stateless["pre_compute"][0]["output_key"] == "ux_transcript"
    assert "inference_session_id" not in stateless["context"]["optional"]
    for judge in ("evaluate_ux_session", "evaluate_ux_stateless"):
        assert steps[judge]["resolver"]["rules"] == [
            {"condition": "true", "transition": "check_ux_assessment"}
        ]
        assert steps[judge]["publishes"] == ["ux_session_assessment"]


def _assessment_prompt(context: dict) -> str:
    from pathlib import Path

    from agent.loader import PromptRenderer

    prompts = Path(__file__).resolve().parents[1] / "prompts"
    return PromptRenderer(prompts).render(
        "quality_gate/evaluate_ux_session",
        {
            "input": {"mission_objective": "build a game"},
            "context": context,
            "meta": {},
        },
    )


def test_the_assessment_prompt_shows_the_transcript_only_when_it_is_given_one():
    transcript = "> start\nRuined Bell Tower\n> quit\nGoodbye."
    stateless = _assessment_prompt({"ux_transcript": transcript})
    assert transcript in stateless
    # In session the model already holds every turn: terminal_output is in
    # the step's context, and must not be printed a second time.
    in_session = _assessment_prompt({"terminal_output": transcript})
    assert transcript not in in_session
    assert in_session == _assessment_prompt({})


# ── a lost assessment says so ───────────────────────────────────────────


def _note_input(**context):
    from agent.effects.mock import MockEffects
    from agent.models import FlowMeta, StepInput

    return StepInput(
        context=dict(context),
        params={},
        meta=FlowMeta(flow_name="quality_gate", step_id="check_ux_assessment"),
        effects=MockEffects(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "context, said",
    [
        (
            {
                "ux_session_assessment": "",
                "inference_error": "Prompt (265673 tokens) exceeds context window (262144)",
            },
            "exceeds context window",
        ),
        ({"ux_session_assessment": "  "}, "the assessment turn returned nothing"),
        ({}, "the assessment turn returned nothing"),
    ],
    ids=["refused-at-the-window", "blank", "absent"],
)
async def test_a_lost_assessment_is_recorded_as_not_judged(context, said):
    from agent.actions.interactive_actions import action_note_lost_ux_assessment

    out = await action_note_lost_ux_assessment(_note_input(**context))

    assert out.result == {"assessment_lost": True}
    recorded = out.context_updates["ux_session_assessment"]
    assert said in recorded
    assert "NOT judged" in recorded
    # ...and the summary's own section now has something to print.
    assert recorded.strip()


@pytest.mark.asyncio
async def test_an_assessment_that_arrived_is_left_alone():
    from agent.actions.interactive_actions import action_note_lost_ux_assessment

    out = await action_note_lost_ux_assessment(
        _note_input(
            ux_session_assessment="`examine` printed nothing for visible items."
        )
    )

    assert out.result == {"assessment_lost": False}
    assert out.context_updates == {}


@pytest.mark.asyncio
async def test_the_probe_sizes_the_gates_own_prompt():
    """probe_eval_context was interact's: it sized interact's evaluator
    prompt and read interact's objective. A caller names its own."""
    from agent.actions.interactive_actions import action_probe_eval_context
    from agent.effects.mock import MockEffects
    from agent.models import FlowMeta, StepInput

    out = await action_probe_eval_context(
        StepInput(
            context={},  # no tester session: the stateless path is the answer
            inputs={"mission_objective": "build a game"},
            params={
                "objective_key": "mission_objective",
                "templates": ["quality_gate/evaluate_ux_session"],
            },
            meta=FlowMeta(flow_name="quality_gate", step_id="choose_ux_eval_mode"),
            effects=MockEffects(),
        )
    )

    assert out.result["in_session_fits"] is False
