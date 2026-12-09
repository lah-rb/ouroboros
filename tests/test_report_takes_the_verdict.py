"""An interact report carries the evaluator's verdict verbatim, and a round
whose verdict was LOST says so and is retested, not diagnosed.

THE INCIDENT (tier_20260924-191710 — FIX_LIST §2.1, §6.1, §16.1, §22.2).
compile_directive_report summarized every interact round a second time, by
inference over the transcript, and that second summary — not the evaluator's
verdict — became `DirectiveReport.summary`, the next diagnosis's "What
happened" and the escalation brief's account of the goal. Of the run's 75
failed rounds that had a verdict, 28 were re-told as success ("successfully
launched … no visible errors" against `goal_met: false`; seq 107642 said the
session "ran successfully" of a round the evaluator headlined "Hollow Bishop
never reached"). The other 24 failed rounds had no verdict at all — the
evaluation turn was refused at the window — and shipped "interact completed
with status: failed", which the sweep diagnosed 24 times.

Now: the evaluator's `headline` and `summary` ride to the compiler and ARE
the report, with no second inference; a failed interact round with neither
key is a lost verdict, named from the turn's own `inference_error`, which the
sweep retests directly. Other flows have no evaluator and still summarize by
inference.
"""

from __future__ import annotations

import pytest

from agent.actions.mission_actions import action_functional_sweep_next
from agent.actions.reporting_actions import action_compile_directive_report
from agent.effects.mock import MockEffects
from agent.models import FlowMeta, StepInput
from agent.persistence.models import (
    DirectiveReport,
    GoalRecord,
    MissionConfig,
    MissionState,
)
from tests.conftest import compiled_flows

HEADLINE = "No NPC dialogue exercised; Hollow Bishop never reached or confronted."
SUMMARY = (
    "Expected the session to talk to an NPC and reach the Hollow Bishop. "
    "Observed only early exploration, a Bog Thrall fight and quit; no `talk` "
    "command was attempted."
)
TRANSCRIPT = "> start\nRuined Bell Tower\n> quit\nGoodbye."


def _compile(effects: MockEffects, flow_name: str, status: str, **ctx) -> StepInput:
    return StepInput(
        context=dict(ctx),
        params={"flow_name": flow_name, "status": status},
        meta=FlowMeta(flow_name=flow_name, step_id="compile_report", attempt=1),
        effects=effects,
    )


def _report(out) -> DirectiveReport:
    return DirectiveReport(**out.context_updates["directive_report"])


# ── the verdict is the report ───────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["failed", "success"])
async def test_the_evaluators_verdict_is_the_report_and_no_second_summary_runs(
    status,
):
    fx = MockEffects(inference_responses=["The session ran successfully."])
    out = await action_compile_directive_report(
        _compile(
            fx,
            "interact",
            status,
            headline=HEADLINE,
            summary=SUMMARY,
            terminal_output=TRANSCRIPT,
        )
    )
    rep = _report(out)
    assert rep.summary == SUMMARY
    assert rep.headline == HEADLINE
    assert rep.verdict_lost is False
    assert fx.calls_to("run_inference") == []  # the re-telling is gone


@pytest.mark.asyncio
async def test_a_veto_names_the_checks_the_evaluator_never_saw():
    fx = MockEffects()
    out = await action_compile_directive_report(
        _compile(
            fx,
            "interact",
            "failed",
            headline="Quit exits cleanly.",
            summary="Observed `quit` return to the shell with exit code 0.",
            acceptance_vetoed=True,
            validation_results=[
                {"name": "replay: quit prints Goodbye", "passed": False},
                {"name": "replay: start", "passed": True},
            ],
        )
    )
    rep = _report(out)
    assert rep.summary.startswith("Observed `quit`")
    assert "vetoed the pass: replay: quit prints Goodbye" in rep.summary
    assert "replay: start" not in rep.summary.split("vetoed")[1]
    assert rep.acceptance_vetoed is True
    assert fx.calls_to("run_inference") == []


# ── a lost verdict says so ──────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "inference_error, expected",
    [
        (
            "GraphQL errors: Prompt (265673 tokens) exceeds context window (262144)",
            "exceeds context window",
        ),
        ("GraphQL errors: All inference instances are busy", "instances are busy"),
        ("", "no parseable answer after the retries"),
    ],
)
async def test_a_lost_verdict_is_named_from_the_turns_own_error(
    inference_error, expected
):
    fx = MockEffects(inference_responses=["The session ran successfully."])
    out = await action_compile_directive_report(
        _compile(
            fx,
            "interact",
            "failed",
            terminal_output=TRANSCRIPT,
            inference_response="",
            inference_error=inference_error,
        )
    )
    rep = _report(out)
    assert rep.verdict_lost is True
    assert rep.summary.startswith("The evaluator returned no verdict: ")
    assert expected in rep.summary
    assert "was not judged" in rep.summary
    assert fx.calls_to("run_inference") == []


@pytest.mark.asyncio
async def test_other_flows_still_summarize_by_inference():
    """file_ops has no evaluator: headline/summary keys there (if any) are not
    a verdict, and the inference summary stays."""
    fx = MockEffects(
        inference_responses=["Patched engine.py; the import check failed."]
    )
    out = await action_compile_directive_report(
        _compile(
            fx,
            "file_ops",
            "failed",
            headline="not a verdict",
            summary="not a verdict",
            files_changed=["engine.py"],
        )
    )
    rep = _report(out)
    assert rep.summary == "Patched engine.py; the import check failed."
    assert rep.verdict_lost is False
    assert len(fx.calls_to("run_inference")) == 1


# ── the sweep retests a lost verdict ────────────────────────────────────


def _mission(goal: GoalRecord) -> MissionState:
    return MissionState(
        objective="build a text adventure",
        status="active",
        config=MissionConfig(working_directory="/tmp/x"),
        goals=[goal],
    )


def _sweep_input(mission: MissionState) -> StepInput:
    return StepInput(
        context={"mission": mission},
        inputs={},
        params={},
        meta=FlowMeta(flow_name="mission_control", step_id="functional_sweep_next"),
        effects=MockEffects(mission=mission),
    )


@pytest.mark.asyncio
async def test_a_lost_verdict_is_retested_not_diagnosed_and_leaves_the_streak():
    g = GoalRecord(
        description="Hollow Bishop final boss exists.",
        type="functional",
        status="incomplete",
        interaction_mode="exploratory",
        retest_streak=2,
        reports=[
            DirectiveReport(
                flow="interact",
                status="failed",
                summary=(
                    "The evaluator returned no verdict: Prompt (265673 tokens) "
                    "exceeds context window (262144). The session's behaviour "
                    "was not judged."
                ),
                verdict_lost=True,
            )
        ],
    )
    m = _mission(g)
    out = await action_functional_sweep_next(_sweep_input(m))
    assert out.result.get("needs_test") is True
    dc = out.context_updates["dispatch_config"]
    assert dc["flow"] == "interact"
    assert "lost verdict" in dc["flow_directive"]
    assert "exceeds context window" in dc["flow_directive"]
    assert g.retest_count == 1
    assert g.retest_streak == 2  # infrastructure never feeds an escalation


@pytest.mark.asyncio
async def test_a_judged_failure_still_diagnoses():
    g = GoalRecord(
        description="Hollow Bishop final boss exists.",
        type="functional",
        status="incomplete",
        interaction_mode="exploratory",
        reports=[
            DirectiveReport(
                flow="interact", status="failed", summary=SUMMARY, headline=HEADLINE
            )
        ],
    )
    m = _mission(g)
    out = await action_functional_sweep_next(_sweep_input(m))
    assert out.result.get("needs_fix") is True
    dc = out.context_updates["dispatch_config"]
    assert dc["flow"] == "diagnose_issue"
    # 16.1 / 22.2: the verdict, not a re-telling, is "What happened".
    assert dc["what_happened"] == SUMMARY
    assert dc["error_headline"] == HEADLINE


# ── compiled flow graph ─────────────────────────────────────────────────


def test_the_verdict_keys_reach_the_compiler():
    steps = compiled_flows()["interact"]["steps"]
    for parser in ("parse_evaluation", "evaluate_deterministic"):
        assert "summary" in steps[parser]["publishes"], parser
        assert "headline" in steps[parser]["publishes"], parser
    for compiler in ("compile_report_success", "compile_report_failure"):
        optional = steps[compiler]["context"]["optional"]
        assert "summary" in optional and "headline" in optional, compiler
    # The lost-verdict cause is the evaluation turn's own error.
    assert "inference_error" in steps["compile_report_failure"]["context"]["optional"]
