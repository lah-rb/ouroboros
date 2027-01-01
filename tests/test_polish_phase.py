"""The polish phase (rank 60) — a consumer pass above the quality gate.

THE RISK THIS FILE GUARDS. Adding polish moves the terminal rule from rank 50
to rank 60 and turns the quality gate from TERMINAL into a flag_unset rule.
Every mission in the fleet completes through that path. The ladder's answers
under the default (top_phase: quality) and the polish ceiling are rows of
tests/test_top_phase_ceiling.py::test_the_ladder_under_each_ceiling; this file
holds the gate-pass step, the terminal rule, the consumer's session and its
findings' triage.
"""

from __future__ import annotations

import pytest

from agent.flow_sets import FLOW_SETS, PHASE_RANKS, evaluate_phases
from agent.models import FlowMeta, StepInput
from agent.persistence.models import GoalRecord, MissionConfig, MissionState
from tests._admission_script import then_admitted

CODE_CORE_PHASES = FLOW_SETS["code_core"].phases


def _mission(**cfg) -> MissionState:
    base = dict(working_directory="/tmp/x", top_phase="quality")
    base.update(cfg)
    m = MissionState(objective="build a thing", config=MissionConfig(**base))
    m.architecture = {"run_command": "python main.py"}
    m.environment_verified = True
    m.tests_verified = True
    return m


def _done_goal(t: str = "functional") -> GoalRecord:
    return GoalRecord(description="d", type=t, status="complete")


def _step(context: dict) -> StepInput:
    return StepInput(context=context, meta=FlowMeta(flow_name="polish", step_id="x"))


# ── the gate pass the default path completes through ────────────────


@pytest.mark.asyncio
async def test_the_gate_pass_step_sets_the_flag_the_ladder_completes_on():
    """mark_quality_verified is the step every quality-ceiling mission
    completes through (dispatch_quality_gate's success route). Without the
    flag the ladder answers 'quality' again and the gate is re-dispatched
    every cycle until the budget runs out."""
    from agent.actions.polish_actions import action_mark_quality_verified

    m = _mission()
    m.goals = [_done_goal()]
    assert evaluate_phases(m, CODE_CORE_PHASES)[0] == "quality"
    out = await action_mark_quality_verified(_step({"mission": m}))
    assert out.context_updates["mission"] is m
    assert evaluate_phases(m, CODE_CORE_PHASES)[0] == "complete"


# ── the ladder itself ────────────────────────────────────────────────


def test_the_terminal_rule_sits_at_the_top_of_the_ladder():
    terminal = [r for r in CODE_CORE_PHASES if r.kind == "terminal"]
    assert len(terminal) == 1, "exactly one terminal rule"
    assert terminal[0].rank == PHASE_RANKS["polish"]
    # It must resolve to completion, not to a gate name — a terminal that
    # named the polish phase re-dispatched the gate forever.
    assert terminal[0].phase == "complete"


# ── the consumer's session voice and entry point ─────────────────────


def test_the_session_persona_defaults_to_the_operator():
    """Every pre-2026-08-23 caller passes no persona and must be unchanged."""
    from agent.actions.interactive_actions import (
        OPERATOR_PERSONA,
        _session_persona,
    )

    assert _session_persona("") == OPERATOR_PERSONA
    assert _session_persona("personas/operator") == OPERATOR_PERSONA


def test_the_consumer_persona_is_a_different_voice():
    from agent.actions.interactive_actions import (
        OPERATOR_PERSONA,
        _session_persona,
    )

    consumer = _session_persona("personas/consumer")
    assert consumer != OPERATOR_PERSONA


def test_an_unknown_persona_falls_back_rather_than_failing_the_run():
    from agent.actions.interactive_actions import (
        OPERATOR_PERSONA,
        _session_persona,
    )

    assert _session_persona("personas/does_not_exist") == OPERATOR_PERSONA


def test_harvest_books_the_entry_even_with_no_findings():
    """A consumer who wanted nothing changed is a RESULT, not a failed run.

    Booking only on findings would let a satisfied pass re-enter forever.
    """
    import asyncio

    from agent.actions.polish_actions import action_harvest_polish_findings
    from agent.models import StepInput

    m = _mission(top_phase="polish")
    m.quality_verified = True
    out = asyncio.run(
        then_admitted(action_harvest_polish_findings)(
            StepInput(context={"mission": m, "polish_findings": "[]"}, params={})
        )
    )
    assert m.polish_entries == 1
    assert m.quality_verified is True, "no findings must not force a re-gate"
    assert out.result["proposed"] == 0


def test_harvest_lands_functional_goals_and_forces_a_re_gate():
    import asyncio

    from agent.actions.polish_actions import action_harvest_polish_findings
    from agent.models import StepInput

    m = _mission(top_phase="polish")
    m.quality_verified = True
    triaged = [
        {
            "description": "the help text mentions saving",
            "class": "functional",
            "route": "fix",
            "pass_criteria": "The user types `help`; its answer names `save`.",
        },
        {
            "description": "the second room's prose is as vivid as the first's",
            "class": "quality",
            "route": "fix",
        },
    ]
    asyncio.run(
        then_admitted(action_harvest_polish_findings)(
            StepInput(context={"mission": m, "triaged_findings": triaged}, params={})
        )
    )
    landed = [g for g in m.goals if g.origin == "polish_gate"]
    assert {g.type for g in landed} == {"functional", "quality"}
    assert m.quality_verified is False, "consumer findings must re-open the gate"
    assert m.polish_entries == 1


def test_a_repeated_finding_reopens_rather_than_duplicating():
    import asyncio

    from agent.actions.polish_actions import action_harvest_polish_findings
    from agent.models import StepInput

    m = _mission(top_phase="polish", polish_max_entries=2)
    triaged = [{"description": "the help text mentions saving", "route": "fix"}]
    asyncio.run(
        then_admitted(action_harvest_polish_findings)(
            StepInput(context={"mission": m, "triaged_findings": triaged}, params={})
        )
    )
    for g in m.goals:
        g.status = "complete"
    asyncio.run(
        then_admitted(action_harvest_polish_findings)(
            StepInput(context={"mission": m, "triaged_findings": triaged}, params={})
        )
    )
    polish_goals = [g for g in m.goals if g.origin == "polish_gate"]
    assert len(polish_goals) == 1, "a rephrased repeat must not spawn a second goal"
    assert polish_goals[0].status == "incomplete"
    assert m.polish_entries == 2


# ── phase stacking: a reopen must not re-verify what it already earned ─


def test_completing_at_a_phase_earns_the_flags_below_it():
    from agent.flow_sets import FLOW_SETS, flags_satisfied_at

    CODE_CORE_PHASES = FLOW_SETS["code_core"].phases

    assert flags_satisfied_at("quality", CODE_CORE_PHASES) == [
        "environment_verified",
        "tests_verified",
        "quality_verified",
    ]
    # Stopping at structural earns nothing — no flag rule sits at or below it.
    assert flags_satisfied_at("structural", CODE_CORE_PHASES) == []
    # test_suite earns environment and its own, but NOT quality above it.
    assert "quality_verified" not in flags_satisfied_at("test_suite", CODE_CORE_PHASES)


def test_an_unknown_or_empty_completed_phase_earns_nothing():
    """A legacy mission carries completed_at_phase="" — it must not be read as
    a licence to skip verification."""
    from agent.flow_sets import FLOW_SETS, flags_satisfied_at

    CODE_CORE_PHASES = FLOW_SETS["code_core"].phases

    assert flags_satisfied_at("", CODE_CORE_PHASES) == []
    assert flags_satisfied_at("nonsense", CODE_CORE_PHASES) == []


def test_a_quality_completed_mission_reopened_at_polish_goes_straight_to_polish():
    """The behaviour the seeding exists for.

    Before it, this mission re-ran the quality gate whose fresh UX session
    harvested four `untested:` goals for features it had already verified.
    """
    from agent.flow_sets import FLOW_SETS, flags_satisfied_at

    CODE_CORE_PHASES = FLOW_SETS["code_core"].phases

    m = _mission(top_phase="polish")
    m.goals = [_done_goal()]
    m.completed_at_phase = "quality"
    # what `mission resume` now does
    for flag in flags_satisfied_at(m.completed_at_phase, CODE_CORE_PHASES):
        setattr(m, flag, True)

    phase, _ = evaluate_phases(m, CODE_CORE_PHASES)
    assert phase == "polish", "a quality-complete mission must not re-gate quality"


def test_seeding_does_not_skip_a_phase_the_mission_never_reached():
    """Reopened at polish having only completed at test_suite: quality is still
    owed and must run before the consumer ever sees the build."""
    from agent.flow_sets import FLOW_SETS, flags_satisfied_at

    CODE_CORE_PHASES = FLOW_SETS["code_core"].phases

    m = _mission(top_phase="polish")
    m.goals = [_done_goal()]
    m.completed_at_phase = "test_suite"
    for flag in flags_satisfied_at(m.completed_at_phase, CODE_CORE_PHASES):
        setattr(m, flag, True)

    phase, _ = evaluate_phases(m, CODE_CORE_PHASES)
    assert phase == "quality"


# ── triage: complaint -> route ────────────────────────────────────────
#
# The consumer states a COMPLAINT; a goal description is read downstream as a
# SPECIFICATION (diagnose renders it as "THE GOAL: <text>"). On the qwen3.8
# polish run a model spent a 12,000-token turn unable to tell which it had
# been handed — "If goal is desired behavior ... main is wrong. If goal is bug
# report ... current code might be fixed?" — and the finding that caused it
# carried four separate requirements in one sentence, which no single fix and
# no single acceptance check could satisfy. Triage runs after the consumer is
# gone, sees the architecture, rewrites to target state and routes.


def _route(raw: str):
    import asyncio

    from agent.actions.polish_actions import action_route_polish_findings
    from agent.models import StepInput

    return asyncio.run(
        action_route_polish_findings(
            StepInput(context={"inference_response": raw}, params={})
        )
    )


def test_triage_splits_fix_from_design():
    out = _route(
        '```json\n{"findings": ['
        '{"description": "the help text names how to save", "class": "functional", "route": "fix"},'
        '{"description": "death warns, keeps progress, and allows continuing", '
        '"class": "functional", "route": "design"}]}\n```'
    )
    routed = out.context_updates["triaged_findings"]
    assert [f["route"] for f in routed] == ["fix", "design"]
    assert out.result["design"] == 1


def test_an_unroutable_finding_degrades_to_fix():
    """Failing closed would DROP a consumer's complaint — the one outcome this
    gate exists to prevent. The fix loop has always carried these."""
    out = _route(
        '{"findings": [{"description": "the prose is flat", "class": "quality"}]}'
    )
    routed = out.context_updates["triaged_findings"]
    assert routed[0]["route"] == "fix"


def test_design_findings_become_a_directive_not_goals():
    import asyncio

    from agent.actions.polish_actions import action_harvest_polish_findings
    from agent.models import StepInput

    m = _mission(top_phase="polish")
    m.quality_verified = True
    triaged = [
        {
            "description": "the help text names how to save",
            "class": "functional",
            "route": "fix",
        },
        {
            "description": "death warns, keeps progress, and allows continuing",
            "class": "functional",
            "route": "design",
        },
    ]
    asyncio.run(
        then_admitted(action_harvest_polish_findings)(
            StepInput(context={"mission": m, "triaged_findings": triaged}, params={})
        )
    )

    filed = [g for g in m.goals if g.origin == "polish_gate"]
    assert [g.description for g in filed] == ["the help text names how to save"]
    assert "death warns, keeps progress" in m.pending_directive
    assert len(m.polish_designed) == 1
    assert m.quality_verified is False  # a directive is landed work too
    assert m.polish_entries == 1


def test_a_design_finding_is_not_re_routed_on_a_later_entry():
    """It carries no goal to dedup against, so without the signature list the
    same complaint would spend a replan on every later entry, forever."""
    import asyncio

    from agent.actions.polish_actions import action_harvest_polish_findings
    from agent.models import StepInput

    m = _mission(top_phase="polish")
    triaged = [
        {
            "description": "death warns and keeps progress",
            "class": "functional",
            "route": "design",
        }
    ]
    for _ in range(2):
        m.pending_directive = ""  # replan consumed it between entries
        asyncio.run(
            then_admitted(action_harvest_polish_findings)(
                StepInput(
                    context={"mission": m, "triaged_findings": triaged}, params={}
                )
            )
        )

    assert len(m.polish_designed) == 1
    assert m.pending_directive == "", "the repeat must not raise a second directive"
    assert m.polish_entries == 2


def test_findings_without_a_triage_verdict_file_nothing_and_warn_the_operator():
    """The untriaged fallback filed conclude's raw complaints, every
    functional one without a pass description (loop 3 of qwen3.8's open
    polish arm, 2026-12-21). Without a verdict nothing is filed; the findings
    go to the operator, verbatim, under "Warnings"."""
    import asyncio

    from agent.actions.polish_actions import action_harvest_polish_findings
    from agent.models import StepInput
    from agent.persistence.models import OPERATOR_WARNING_TAGS

    m = _mission(top_phase="polish")
    m.quality_verified = True
    findings = (
        '[{"description": "the help text never mentions save", "class": "functional"}]'
    )
    out = asyncio.run(
        then_admitted(action_harvest_polish_findings)(
            StepInput(context={"mission": m, "polish_findings": findings}, params={})
        )
    )
    assert out.result["triage_failed"] is True
    assert not [g for g in m.goals if g.origin == "polish_gate"]
    assert not m.pending_directive
    (note,) = m.notes
    assert set(note.tags) & set(OPERATOR_WARNING_TAGS)
    assert "the help text never mentions save" in note.content
    assert m.polish_entries == 1, "the entry is booked"
    assert m.quality_verified is True, "nothing landed, nothing to re-gate"


def test_the_formatter_accepts_the_raw_string_conclude_emits():
    """THE no-op. polish_findings is carried through as the raw fenced JSON
    string, not a parsed list. Taking only lists handed triage an empty set,
    so it reported "the user reported nothing" and harvest silently fell back
    to untriaged filing — the step ran, logged, and did nothing."""
    from agent.formatters import format_polish_findings

    raw = (
        '```json\n{"findings": [{"description": "the help text never mentions '
        'save", "class": "functional"}]}\n```'
    )
    out = format_polish_findings({"source": raw}, {})
    assert "the help text never mentions save" in out
    assert "reported nothing" not in out


def test_a_failed_triage_files_nothing_and_says_why(caplog):
    """The gate's triage_failure (a reply no named repair or re-ask made
    usable) is never taken for "nothing found", and never filed around."""
    import asyncio
    import logging

    from agent.actions.polish_actions import action_harvest_polish_findings
    from agent.models import StepInput

    m = _mission(top_phase="polish")
    findings = (
        '[{"description": "the help text never mentions save", "class": "functional"}]'
    )
    with caplog.at_level(logging.ERROR):
        asyncio.run(
            then_admitted(action_harvest_polish_findings)(
                StepInput(
                    context={
                        "mission": m,
                        "polish_findings": findings,
                        "triaged_findings": [],
                        "triage_failure": "it is not valid JSON (the fault)",
                    },
                    params={},
                )
            )
        )
    assert not m.goals
    assert "it is not valid JSON (the fault)" in m.notes[0].content
    assert any("triage failed" in r.message for r in caplog.records)


# ── pass descriptions, written from the consumer's session ────────────
#
# Operator, 2026-12-19: "extending the descriptions to the other consumers
# with appropriate context provided, like the consumer session." A design
# goal's pass description is written from the plan; a consumer's complaint has
# no plan section behind it, so triage writes it from what the person typed,
# what the program printed and what they said they expected. Before this,
# polish goals were one-line headlines and their play-tests passed on the
# narrowest reading (the qwen3.8 polish campaign: every goal the next
# consumer entry re-reported had closed on an LLM verdict alone).

_SESSION_CRITERIA = (
    "With tasks in the list, the user types `done` and the number `list` "
    "prints; in the session `done 2` answered 'no task with id 2'. Afterwards "
    "`list` shows the task as done."
)


def _harvest(m, triaged) -> None:
    import asyncio

    from agent.actions.polish_actions import action_harvest_polish_findings

    asyncio.run(
        then_admitted(action_harvest_polish_findings)(
            StepInput(context={"mission": m, "triaged_findings": triaged}, params={})
        )
    )


def test_triage_keeps_each_functional_findings_pass_description():
    out = _route(
        '{"findings": ['
        '{"description": "a task is marked done by its listed number", '
        '"class": "functional", "route": "fix", '
        f'"pass_criteria": "{_SESSION_CRITERIA}"}},'
        '{"description": "messages read in one voice", "class": "quality", '
        '"route": "fix", "pass_criteria": "ignored"}]}'
    )
    fix, quality = out.context_updates["triaged_findings"]
    assert fix["pass_criteria"] == _SESSION_CRITERIA
    # quality goals are patched, never play-tested: nothing would read one
    assert "pass_criteria" not in quality


@pytest.mark.parametrize(
    "extra, why",
    [("", "missing"), (', "pass_criteria": {"not": "text"}', "not a string")],
)
def test_a_functional_finding_without_a_usable_pass_description_is_filed_loudly(
    extra, why, caplog
):
    """Never dropped (the gate exists so a complaint is not lost), never
    quiet: its goal will be play-tested on its headline alone."""
    import logging

    with caplog.at_level(logging.WARNING, logger="agent.actions.polish_actions"):
        out = _route(
            '{"findings": [{"description": "a task is marked done by its '
            f'listed number", "class": "functional", "route": "fix"{extra}}}]}}'
        )
    (routed,) = out.context_updates["triaged_findings"]
    assert routed["pass_criteria"] == ""
    assert any(
        r.levelname == "WARNING"
        and "a task is marked done" in r.getMessage()
        and why in r.getMessage()
        for r in caplog.records
    )


def test_a_fix_finding_files_its_goal_with_its_pass_description():
    m = _mission(top_phase="polish")
    _harvest(
        m,
        [
            {
                "description": "a task is marked done by its listed number",
                "class": "functional",
                "route": "fix",
                "pass_criteria": _SESSION_CRITERIA,
            },
            {"description": "messages read in one voice", "class": "quality"},
        ],
    )
    functional, quality = [g for g in m.goals if g.origin == "polish_gate"]
    assert (functional.type, functional.pass_criteria) == (
        "functional",
        _SESSION_CRITERIA,
    )
    assert _SESSION_CRITERIA in functional.statement()
    assert (quality.type, quality.pass_criteria) == ("quality", "")


def test_a_re_reported_finding_is_retested_against_the_new_sessions_description():
    """The goal passed the old description and the consumer still reports
    it: held to the old one, the retest would pass again."""
    m = _mission(top_phase="polish", polish_max_entries=2)
    finding = {
        "description": "a task is marked done by its listed number",
        "class": "functional",
        "route": "fix",
        "pass_criteria": "the first session's description",
    }
    _harvest(m, [finding])
    (goal,) = m.goals
    goal.status = "complete"
    _harvest(m, [{**finding, "pass_criteria": _SESSION_CRITERIA}])
    assert [g.pass_criteria for g in m.goals] == [_SESSION_CRITERIA]
    assert goal.status == "incomplete"


def test_a_design_finding_carries_its_pass_description_into_the_directive():
    """It becomes goals in replan, from the directive: the session's
    grounding must ride along, under the label every model reads it by."""
    from agent.persistence.models import goal_statement

    m = _mission(top_phase="polish")
    text = "archiving asks first, and an archived task can be brought back"
    _harvest(
        m,
        [
            {
                "description": text,
                "class": "functional",
                "route": "design",
                "pass_criteria": _SESSION_CRITERIA,
            }
        ],
    )
    assert not [g for g in m.goals if g.origin == "polish_gate"]
    assert goal_statement(text, _SESSION_CRITERIA) in m.pending_directive


# The consumer_session section of the triage step, as the runtime builds it.
_TRANSCRIPT = "[Turn 1] (send_input)\n  > done 2\nno task with id 2"
_ANSWER = "I typed the number the list showed me and it said there was no task."
_REFLECTION = "By the end I stopped trusting the numbers."


def _triage_prompt(accumulator: dict) -> str:
    """The triage prompt rendered from the compiled step: its context filter,
    its pre_compute chain, then the template."""
    from agent.loader import PromptRenderer, run_pre_compute
    from agent.runtime import _build_step_input
    from tests.conftest import REPO_ROOT, load_compiled_flow

    flow = load_compiled_flow("polish_gate")
    step = flow.steps["triage_findings"]
    si = _build_step_input(step, "triage_findings", flow, accumulator, {})
    namespaces = {"input": {}, "context": dict(si.context), "meta": {}}
    run_pre_compute(step.pre_compute, namespaces)
    return PromptRenderer(str(REPO_ROOT / "prompts")).render(
        step.prompt_template.template, namespaces
    )


def _accumulator(**extra) -> dict:
    """The polish flow's accumulator at triage: what the steps before it
    published."""
    findings = (
        '{"findings": [{"description": "done says there is no task 2", '
        '"class": "functional"}]}'
    )
    return {
        "polish_findings": findings,
        "terminal_output": _TRANSCRIPT,
        "questionnaire_answers": [
            {"question": "What confused you?", "answer": _ANSWER}
        ],
        "experience_summary": _REFLECTION,
        "project_manifest": {},
        "shipped_docs": {},
        **extra,
    }


def test_triage_writes_from_the_consumers_session():
    """The transcript (what they typed and what the program printed), their
    answers and their reflection all reach the step that writes the pass
    description, with the rules every writer of one shares."""
    from agent.goal_factory import pass_description_rules
    from tests.conftest import load_compiled_flow

    prompt = _triage_prompt(_accumulator())
    for evidence in (_TRANSCRIPT, "Q1. What confused you?", _ANSWER, _REFLECTION):
        assert evidence in prompt
    # conclude's reply is shown once, never as the answers
    assert prompt.count("done says there is no task 2") == 1
    step = load_compiled_flow("polish_gate").steps["triage_findings"]
    (rules,) = [
        pc.params
        for pc in step.pre_compute
        if pc.formatter == "format_pass_description_rules"
    ]
    assert pass_description_rules(**rules) in prompt


def test_triage_fits_the_transcript_to_the_window():
    """Sized at render time, never a character cut (format_session_tail
    refuses one)."""
    from tests.conftest import load_compiled_flow

    step = load_compiled_flow("polish_gate").steps["triage_findings"]
    assert step.fit == {"consumer_session": "tail"}
    assert "consumer_session" in step.prompt_template.context_keys


def test_triage_without_a_transcript_still_renders_the_persons_account():
    prompt = _triage_prompt(_accumulator(terminal_output=""))
    assert "The person's session, as the terminal showed it" not in prompt
    assert _ANSWER in prompt and _REFLECTION in prompt


def _first_json_block(text: str, after: str) -> str:
    start = text.index("```json\n", text.index(after)) + len("```json\n")
    return text[start : text.index("\n```", start)]


def test_the_triage_prompts_example_files_goals_with_their_pass_descriptions():
    """The ✅ example fed back as triage's reply, through routing and
    harvest: the field the prompt spells and the field the reader takes
    cannot drift apart."""
    import asyncio
    import json

    from agent.actions.polish_actions import action_route_polish_findings

    example = _first_json_block(_triage_prompt(_accumulator()), "CORRECT")
    entries = json.loads(example)["findings"]
    routed = asyncio.run(
        action_route_polish_findings(
            StepInput(context={"inference_response": example}, params={})
        )
    ).context_updates["triaged_findings"]
    m = _mission(top_phase="polish")
    _harvest(m, routed)

    fixes = [e for e in entries if e["route"] == "fix" and e["class"] == "functional"]
    docs = [e for e in entries if e["route"] == "docs"]
    designs = [e for e in entries if e["route"] == "design"]
    assert fixes and docs and designs
    filed = {g.description: g for g in m.goals if g.type == "functional"}
    for e in fixes + docs:
        assert filed[e["description"]].pass_criteria == e["pass_criteria"]
        assert filed[e["description"]].docs_remedy is (e in docs)
    for e in designs:
        assert e["pass_criteria"] in m.pending_directive


def test_triage_contention_reference_lists_only_verified_behaviors():
    """The settled-behaviour half of triage's contention trigger checks
    against this list. Structural goals stay out (the architecture block
    already covers modules) and incomplete goals stay out (the product has
    committed to nothing an unfinished goal describes)."""
    from agent.formatters import format_polish_verified_behaviors

    goals = [
        GoalRecord(
            description="player can drop items", type="functional", status="complete"
        ),
        GoalRecord(
            description="death warns before restarting",
            type="functional",
            status="complete",
        ),
        GoalRecord(description="wip behaviour", type="functional", status="incomplete"),
        GoalRecord(description="engine module", type="structural", status="complete"),
    ]
    out = format_polish_verified_behaviors({"source": goals}, {})
    assert "player can drop items" in out
    assert "death warns before restarting" in out
    assert "wip behaviour" not in out
    assert "engine module" not in out
    assert format_polish_verified_behaviors({"source": ""}, {}) == "(none verified yet)"


def test_the_brief_writer_is_told_how_the_product_starts():
    """write_brief's entry section names the flow input the step declares
    (input_keys: architecture_run_command); nothing publishes a context key
    `run_command` in polish_gate, which rendered as an empty line."""
    from agent.loader import PromptRenderer
    from tests.conftest import REPO_ROOT

    text = PromptRenderer(str(REPO_ROOT / "prompts")).render(
        "polish_gate/write_brief",
        {
            "input": {"architecture_run_command": "python main.py --play"},
            "context": {},
            "meta": {},
        },
    )
    assert "python main.py --play" in text


# ── the consumer brief and the questionnaire ─────────────────────────

_AUTHORED = (
    "notes the authoring step kept for itself\n"
    "---ORIENTATION---\nYou bought a lighthouse game. Type `help`.\n"
    "---END ORIENTATION---\n"
    "---QUESTIONNAIRE---\n1. What confused you first?\n2. Did you finish?\n"
    "---END QUESTIONNAIRE---\n"
)


@pytest.mark.asyncio
async def test_the_brief_and_the_questions_go_to_different_places():
    """Written in one call, split here: the orientation (with the shipped
    docs) is all the consumer is given, and the questions must not reach the
    session they would influence."""
    from agent.actions.polish_actions import action_split_consumer_brief

    out = await action_split_consumer_brief(
        _step({"inference_response": _AUTHORED, "shipped_docs": {}})
    )
    assert out.result == {"has_questions": True}
    charter = out.context_updates["consumer_charter"]
    questions = out.context_updates["questionnaire"]
    assert charter.startswith("You bought a lighthouse game. Type `help`.\n")
    assert "confused" in questions and "confused" not in charter
    assert "notes the authoring step" not in charter + questions


@pytest.mark.asyncio
async def test_a_brief_without_an_orientation_spends_the_entry():
    from agent.actions.polish_actions import action_split_consumer_brief

    raw = "---QUESTIONNAIRE---\n1. Anything?\n---END QUESTIONNAIRE---\n"
    out = await action_split_consumer_brief(_step({"inference_response": raw}))
    assert out.failure is not None
    assert out.context_updates == {"consumer_charter": "", "questionnaire": ""}


@pytest.mark.asyncio
async def test_each_answer_is_paired_with_the_question_it_answers():
    """One question per turn: prepare exposes the head, each recorded answer
    pops it and exposes the next."""
    from agent.actions.polish_actions import (
        action_prepare_questionnaire,
        action_record_answer,
    )

    questions = "1. What confused you first?\n2. Did you finish?\n3. Would you pay?"
    out = await action_prepare_questionnaire(_step({"questionnaire": questions}))
    ctx = dict(out.context_updates)
    assert out.result == {"has_next": True, "count": 3}
    for answer in ("the map", "yes", "maybe"):
        assert ctx["question_current"] == ctx["question_queue"][0]
        out = await action_record_answer(_step({**ctx, "inference_response": answer}))
        ctx.update(out.context_updates)
    assert out.result == {"has_next": False, "answered": 3}
    assert ctx["questionnaire_answers"] == [
        {"question": "What confused you first?", "answer": "the map"},
        {"question": "Did you finish?", "answer": "yes"},
        {"question": "Would you pay?", "answer": "maybe"},
    ]
