"""The functional survey: one play session over the whole program, many goals.

THE CASE. On a live run the functional sweep tested the design's goals one
per cycle through interact: the play itself (172 short session turns) took
47 minutes, the per-goal deliberation around it (charter, evaluation,
regression-check derivation: 69 turns) took 264, and the cycle cap parked
the sweep before the end of the program was ever tested. The operator's
ruling: "front loading a flow that play tests for evidence of multiple goals
confirmed working ... If the artifact produced isn't functional enough to
test then the step gives up and hands the badly broken artifact to the one
by one sweep. If it works well it is an opportunity to clear many goals at
once and focus on the broken stuff."

Pinned here:
  * the dispatch (mission_actions._sweep_survey): the switch, the once-only
    flag set and saved at dispatch, the startup goal, the repair profile,
    each eligibility condition, the two-goal floor, and the re-check after
    the loop completes the startup goal;
  * the evidence check: a `confirmed` verdict stands only on a quote of what
    the named turn printed, whole lines;
  * the batch store: each confirmed goal through interact's own store body;
  * the booking: confirmed goals complete with a report, every other goal is
    left untouched and reportless (so the sweep plays it fresh), one note;
  * the flow end to end on test doubles: a booked survey, and every give-up
    path returning with nothing booked and the tester's session closed;
  * the graph: every exit after the session passes a close, and every
    code-pipeline controller dispatches the survey.

The switch's travel lives with its carriers: a mission YAML and `mission
create` in tests/test_mission_create_flags.py, the tier runner's league
default and override in tests/test_tier_runner.py and test_tier_extend.py.
"""

from __future__ import annotations

import json

import pytest

from agent.actions.mission_actions import action_functional_sweep_next
from agent.actions.pipeline_actions import action_store_goal_acceptance
from agent.actions.survey_actions import (
    action_book_survey_results,
    action_check_survey_evidence,
    action_store_survey_acceptance,
)
from agent.effects.mock import MockEffects
from agent.effects.protocol import CommandResult
from agent.loader import load_compiled, resolve_mapping
from agent.models import FlowMeta, StepInput
from agent.paths import flows_dir
from agent.persistence.models import (
    DirectiveReport,
    GoalRecord,
    MissionConfig,
    MissionState,
)
from tests.conftest import compiled_flow, compiled_flows, iter_archive

MISSION_CONTROLS = (
    "mission_control",
    "mission_control_swarm",
    "mission_control_integrated",
    "mission_control_contracted",
)


# ── builders ────────────────────────────────────────────────────────────


def _goal(gid: str, **kw) -> GoalRecord:
    """A design goal waiting for its first play test: what the survey takes."""
    base = {
        "id": gid,
        "description": f"capability {gid} works",
        "type": "functional",
        "status": "incomplete",
        "origin": "design",
        "interaction_mode": "exploratory",
    }
    return GoalRecord(**{**base, **kw})


def _startup(**kw) -> GoalRecord:
    """The synthetic startup goal, complete unless told otherwise."""
    base = {
        "id": "startup",
        "description": "Program starts cleanly and exits without errors",
        "type": "functional",
        "status": "complete",
        "origin": "design",
        "interaction_mode": "deterministic",
    }
    return GoalRecord(**{**base, **kw})


def _mission(goals, *, survey=True, **config) -> MissionState:
    return MissionState(
        objective="build a to-do list program",
        status="active",
        goals=list(goals),
        config=MissionConfig(
            working_directory="/tmp/x", functional_survey=survey, **config
        ),
    )


def _sweep(mission) -> tuple[StepInput, MockEffects]:
    fx = MockEffects(mission=mission)
    return (
        StepInput(
            context={"mission": mission},
            params={},
            meta=FlowMeta(flow_name="mission_control", step_id="functional_sweep_next"),
            effects=fx,
        ),
        fx,
    )


def _si(fx=None, inputs=None, params=None, **context) -> StepInput:
    return StepInput(
        context=context,
        inputs=inputs or {},
        params=params or {},
        meta=FlowMeta(flow_name="survey", step_id="x"),
        effects=fx if fx is not None else MockEffects(),
    )


# ── the dispatch ────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_survey_goes_out_with_the_eligible_goals_and_the_flag_saved():
    m = _mission([_startup(), _goal("g1"), _goal("g2")])
    step_input, fx = _sweep(m)

    out = await action_functional_sweep_next(step_input)

    assert out.result == {"sweep_complete": False, "needs_survey": True}
    dc = out.context_updates["dispatch_config"]
    assert dc["flow"] == "survey"
    assert dc["survey_goals"] == [
        {"id": "g1", "description": "capability g1 works"},
        {"id": "g2", "description": "capability g2 works"},
    ]
    assert dc["flow_directive"].strip()
    # Set AT dispatch and saved before the survey runs: a survey that crashes
    # is never dispatched twice.
    assert m.survey_dispatched is True
    assert fx.call_count("save_mission") == 1
    assert fx._state["mission"].survey_dispatched is True


@pytest.mark.asyncio
async def test_the_survey_reads_each_goal_as_its_statement():
    """A goal's pass description goes to the survey with its headline, as it
    goes to every other model that is put the goal (GoalRecord.statement)."""
    described = _goal(
        "g1", pass_criteria="The user types `add`; the list shows the task."
    )
    plain = _goal("g2")
    si, _ = _sweep(_mission([_startup(), described, plain]))
    out = await action_functional_sweep_next(si)
    listed = out.context_updates["dispatch_config"]["survey_goals"]
    goals = {g["id"]: g["description"] for g in listed}
    assert goals["g1"] == described.statement()
    assert "---PASS DESCRIPTION" in goals["g1"] and "`add`" in goals["g1"]
    assert goals["g2"] == plain.description


@pytest.mark.asyncio
async def test_once_dispatched_the_sweep_tests_goals_one_by_one():
    m = _mission([_startup(), _goal("g1"), _goal("g2")])
    m.survey_dispatched = True
    out = await action_functional_sweep_next(_sweep(m)[0])

    assert "needs_survey" not in out.result
    assert out.result["needs_test"] is True
    assert out.context_updates["dispatch_config"]["goal_id"] == "g1"


@pytest.mark.asyncio
async def test_with_the_switch_off_the_survey_never_goes_out():
    m = _mission([_startup(), _goal("g1"), _goal("g2")], survey=False)
    out = await action_functional_sweep_next(_sweep(m)[0])

    assert out.result["needs_test"] is True
    assert m.survey_dispatched is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "goals",
    [
        [_startup(status="incomplete"), _goal("g1"), _goal("g2")],
        [_goal("g1"), _goal("g2")],
    ],
    ids=["startup-incomplete", "no-startup-goal"],
)
async def test_no_survey_before_the_program_is_known_to_start(goals):
    m = _mission(goals)
    out = await action_functional_sweep_next(_sweep(m)[0])

    assert "needs_survey" not in out.result
    assert m.survey_dispatched is False


@pytest.mark.asyncio
async def test_the_repair_profile_never_surveys():
    """Its goals go to the repo's own tests or straight to diagnosis."""
    m = _mission([_startup(), _goal("g1"), _goal("g2")], task_profile="repair")
    out = await action_functional_sweep_next(_sweep(m)[0])

    assert "needs_survey" not in out.result
    assert m.survey_dispatched is False


@pytest.mark.asyncio
async def test_one_eligible_goal_is_the_one_by_one_sweeps_case():
    m = _mission([_startup(), _goal("g1")])
    out = await action_functional_sweep_next(_sweep(m)[0])

    assert out.result["needs_test"] is True
    assert m.survey_dispatched is False


# A goal the sweep would not send to its default verify play test, or that
# something has tested already: never in the survey list.
_INELIGIBLE = {
    "has-a-report": {
        "reports": [DirectiveReport(flow="interact", status="failed", summary="x")]
    },
    "complete": {"status": "complete"},
    "structural": {"type": "structural"},
    "mode-unset": {"interaction_mode": None},
    "quality-gate-origin": {"origin": "quality_gate", "finding_signature": "f"},
    "directive-origin": {"origin": "directive"},
    "capability-absent": {"capability_absent": True},
    "carries-checks": {
        "acceptance_checks": [{"command": "true", "name": "n", "required": True}]
    },
}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", list(_INELIGIBLE))
async def test_an_ineligible_goal_is_left_out_of_the_survey(case):
    m = _mission(
        [_startup(), _goal("g1"), _goal("bad", **_INELIGIBLE[case]), _goal("g2")]
    )
    out = await action_functional_sweep_next(_sweep(m)[0])

    assert out.result.get("needs_survey") is True, case
    surveyed = [g["id"] for g in out.context_updates["dispatch_config"]["survey_goals"]]
    assert surveyed == ["g1", "g2"], case


@pytest.mark.asyncio
async def test_the_survey_goes_out_once_the_loop_completes_the_startup_goal():
    """An interact-verified startup goal completes only inside the sweep's
    loop, after the check before it ran: without the re-check the loop went
    on to send the first design goal to a play test of its own."""
    startup = _startup(
        status="incomplete",
        reports=[DirectiveReport(flow="interact", status="success", summary="ok")],
    )
    m = _mission([startup, _goal("g1"), _goal("g2")])
    out = await action_functional_sweep_next(_sweep(m)[0])

    assert startup.status == "complete"
    assert out.result.get("needs_survey") is True
    surveyed = [g["id"] for g in out.context_updates["dispatch_config"]["survey_goals"]]
    assert surveyed == ["g1", "g2"]


@pytest.mark.parametrize("controller", MISSION_CONTROLS)
def test_every_code_pipeline_controller_dispatches_the_survey(controller):
    steps = compiled_flow(controller)["steps"]
    rules = steps["functional_sweep_next"]["resolver"]["rules"]
    targets = [r["transition"] for r in rules]
    survey_rule = {
        "condition": "result.needs_survey == true",
        "transition": "dispatch_functional_survey",
    }
    assert survey_rule in rules
    assert targets.index("dispatch_functional_survey") < targets.index(
        "dispatch_functional_test"
    )
    tail = steps["dispatch_functional_survey"]["tail_call"]
    assert tail["flow"] == "survey"
    # Every input the survey requires is mapped, and no goal is named: the
    # survey books its own per-goal results.
    required = compiled_flows()["survey"]["input"]["required"]
    assert set(required) <= set(tail["input_map"])
    assert "goal_id" not in tail["input_map"]


# ── the evidence check ──────────────────────────────────────────────────

_HISTORY = [
    {
        "turn": 0,
        "action": "shell_command",
        "input": "python main.py",
        "output": "Welcome to Todo\n> ",
        "status": "settled",
    },
    {
        "turn": 1,
        "action": "send_input",
        "input": "add buy milk",
        "output": "Added: buy milk (#1)\n1 task open\n> ",
        "status": "settled",
    },
    {
        "turn": 2,
        "action": "write_file",
        "input": "notes.txt",
        "output": "[wrote 4 bytes to notes.txt]",
        "status": "written",
    },
    {
        "turn": 3,
        "action": "send_input",
        "input": "Added: buy milk (#1)",
        "output": "[not run: the program is still running]",
        "status": "refused",
    },
]
_SURVEYED = [
    {"id": "g1", "description": "Adding a task lists it"},
    {"id": "g2", "description": "Removing a task drops it"},
]
_QUOTE = "Added: buy milk (#1)\n1 task open"


def _evaluation(*entries, headline="h", summary="s") -> str:
    body = {"headline": headline, "summary": summary, "goals": list(entries)}
    return "```json\n" + json.dumps(body) + "\n```"


def _entry(gid="g1", verdict="confirmed", turn=1, quote=_QUOTE, note="added one"):
    return {
        "goal_id": gid,
        "verdict": verdict,
        "turn": turn,
        "output_quote": quote,
        "note": note,
    }


async def _check(*entries, history=_HISTORY, response=None):
    return await action_check_survey_evidence(
        _si(
            inputs={"survey_goals": _SURVEYED},
            inference_response=(
                response if response is not None else _evaluation(*entries)
            ),
            session_history=list(history),
        )
    )


# (the entry for g1, whether it stands, the reason a refused one names)
_EVIDENCE = {
    "the quote is what the turn printed": (_entry(), True, ""),
    "lines are compared stripped, blank lines ignored": (
        _entry(quote="  Added: buy milk (#1)  \n\n1 task open\n"),
        True,
        "",
    ),
    "a turn the session does not have": (_entry(turn=7), False, "no turn 7"),
    "a turn that is not a number": (_entry(turn="1"), False, "names no session turn"),
    "no turn": (_entry(turn=None), False, "names no session turn"),
    "part of a line": (_entry(quote="Added: buy milk"), False, "did not print"),
    "a line another turn printed": (
        _entry(quote="Welcome to Todo"),
        False,
        "did not print",
    ),
    "an empty quote": (_entry(quote=""), False, "quotes nothing"),
    "a blank quote": (_entry(quote="  \n "), False, "quotes nothing"),
    "a quote that is not text": (
        _entry(quote=["Added: buy milk (#1)"]),
        False,
        "quotes nothing",
    ),
    "a write_file turn": (
        _entry(turn=2, quote="[wrote 4 bytes to notes.txt]"),
        False,
        "sent nothing to the program",
    ),
    "a refused turn": (
        _entry(turn=3, quote="[not run: the program is still running]"),
        False,
        "sent nothing to the program",
    ),
    "a verdict outside the schema": (
        _entry(verdict="Confirmed"),
        False,
        "'Confirmed' is none of",
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", list(_EVIDENCE))
async def test_a_confirmation_stands_only_on_what_its_turn_printed(case):
    entry, stands, reason = _EVIDENCE[case]
    out = await _check(entry, _entry("g2", "not_exercised", None, "", "never reached"))

    verified = out.context_updates["survey_verified"]
    findings = {f["id"]: f for f in out.context_updates["survey_findings"]}
    assert out.result["verified_count"] == (1 if stands else 0), case
    if stands:
        assert [v["id"] for v in verified] == ["g1"]
        assert verified[0]["turn"] == 1
        assert verified[0]["description"] == "Adding a task lists it"
        assert "g1" not in findings
    else:
        assert verified == []
        assert findings["g1"]["verdict"] == "not_exercised"
        assert reason in findings["g1"]["unverified"], case
    assert findings["g2"]["verdict"] == "not_exercised"
    assert findings["g2"]["unverified"] == ""


@pytest.mark.asyncio
async def test_an_entry_for_a_goal_not_surveyed_is_dropped():
    out = await _check(
        _entry(gid="nope"), _entry(gid="g2", verdict="failed", turn=None, quote="")
    )

    assert out.result["dropped_count"] == 1
    assert out.result["verified_count"] == 0
    findings = {f["id"]: f for f in out.context_updates["survey_findings"]}
    assert set(findings) == {"g1", "g2"}
    assert findings["g2"]["verdict"] == "failed"
    # g1 had no entry of its own: not exercised.
    assert findings["g1"]["verdict"] == "not_exercised"


@pytest.mark.asyncio
async def test_the_first_entry_for_a_goal_stands():
    out = await _check(
        _entry(gid="g1", verdict="failed", turn=None, quote=""),
        _entry(gid="g1"),
    )
    assert out.result["verified_count"] == 0
    findings = {f["id"]: f for f in out.context_updates["survey_findings"]}
    assert findings["g1"]["verdict"] == "failed"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    ["The tester added a task and it worked.", '```json\n["g1"]\n```', ""],
    ids=["prose", "a-list", "empty"],
)
async def test_an_evaluation_that_is_no_verdict_confirms_nothing(response):
    out = await _check(response=response)

    assert out.result["verified_count"] == 0
    assert {f["id"] for f in out.context_updates["survey_findings"]} == {"g1", "g2"}


@pytest.mark.asyncio
async def test_the_evaluations_headline_and_summary_ride_along():
    out = await action_check_survey_evidence(
        _si(
            inputs={"survey_goals": _SURVEYED},
            inference_response=_evaluation(_entry(), headline="H", summary="S"),
            session_history=_HISTORY,
        )
    )
    assert out.context_updates["survey_headline"] == "H"
    assert out.context_updates["survey_summary"] == "S"


# ── the batch store: interact's own store body, per goal ───────────────


def _checks(*items) -> str:
    return "```json\n" + json.dumps({"checks": list(items)}) + "\n```"


_GOOD = "test -s good.json"
_BAD = "test -s bad.json"


def _probe_fx(mission) -> MockEffects:
    """Candidates probe green or red by command, as the validate-on-create
    probe runs them (/bin/sh -c)."""
    return MockEffects(
        mission=mission,
        commands={
            f"/bin/sh -c {_GOOD}": CommandResult(0, "", "", "good"),
            f"/bin/sh -c {_BAD}": CommandResult(
                1,
                "Choose: 1) New 2) Load\n",
                "EOFError: EOF when reading a line\n",
                "bad",
            ),
        },
    )


@pytest.mark.asyncio
async def test_the_batch_store_grounds_each_confirmed_goal_as_the_single_store_does():
    g1, g2, spent = _goal("g1"), _goal("g2"), _goal("g3", acceptance_derive_attempts=2)
    m = _mission([g1, g2, spent])
    fx = _probe_fx(m)
    reply = _checks(
        {"goal_id": "g1", "command": _GOOD, "description": "kept"},
        {"goal_id": "g1", "command": _BAD, "description": "dropped as non-passing"},
        {"goal_id": "g3", "command": _GOOD, "description": "g3 needs no derivation"},
        {"goal_id": "elsewhere", "command": _GOOD, "description": "not confirmed"},
        {"command": _GOOD, "description": "names no goal"},
    )
    out = await action_store_survey_acceptance(
        _si(
            fx,
            params={"goals": [{"id": "g1"}, {"id": "g2"}, {"id": "g3"}]},
            inference_response=reply,
        )
    )

    # g1: what interact's single store does with the same two candidates.
    twin = _goal("twin")
    await action_store_goal_acceptance(
        _si(
            _probe_fx(_mission([twin])),
            inputs={"goal_id": "twin"},
            mission=_mission([twin]),
            inference_response=_checks(
                {"command": _GOOD, "description": "kept"},
                {"command": _BAD, "description": "dropped as non-passing"},
            ),
        )
    )
    assert g1.acceptance_checks == twin.acceptance_checks
    assert [c["command"] for c in g1.acceptance_checks] == [_GOOD]
    assert g1.acceptance_grounded is True
    # g2: confirmed, no check derived for it — an attempt, as an empty single
    # derivation counts one.
    assert g2.acceptance_checks == [] and g2.acceptance_grounded is False
    assert g2.acceptance_derive_attempts == 1
    # g3: past the derivation cap, the single path would not derive: untouched.
    assert spent.acceptance_checks == [] and spent.acceptance_derive_attempts == 2
    assert fx._state["mission"] is m and fx.call_count("save_mission") == 1
    # Nothing is handed on for a repair: g1 kept a check, and g2 had no
    # candidate whose failure could be shown.
    assert out.result == {"grounded": 1, "unarmed": 0}
    assert out.context_updates == {"survey_unarmed": [], "survey_failed_checks": []}


@pytest.mark.asyncio
async def test_a_goal_whose_every_check_was_dropped_is_handed_on_with_what_each_printed():
    """The survey's first run against a model (2026-12-19) confirmed twelve
    goals and stored no check: every derived check skipped the program's
    title menu, each died there, and the survey had no second derivation."""
    g1, g2 = _goal("g1"), _goal("g2")
    fx = _probe_fx(_mission([g1, g2]))
    entry = {"id": "g1", "description": "d", "turn": 1, "output_quote": _QUOTE}
    out = await action_store_survey_acceptance(
        _si(
            fx,
            params={"goals": [entry, {"id": "g2"}]},
            inference_response=_checks(
                {"goal_id": "g1", "command": _BAD, "description": "dies at the menu"},
                {"goal_id": "g2", "command": _GOOD, "description": "kept"},
            ),
        )
    )
    assert out.result == {"grounded": 1, "unarmed": 1}
    assert out.context_updates["survey_unarmed"] == [entry]
    assert out.context_updates["survey_failed_checks"] == [
        {
            "goal_id": "g1",
            "command": _BAD,
            "return_code": 1,
            "stdout": "Choose: 1) New 2) Load\n",
            "stderr": "EOFError: EOF when reading a line\n",
        }
    ]
    assert g1.acceptance_derive_attempts == 1 and g1.acceptance_grounded is False


def test_the_dropped_checks_are_shown_with_their_exit_code_and_output():
    from agent.formatters import format_failed_checks

    shown = format_failed_checks(
        {
            "source": [
                {
                    "goal_id": "g1",
                    "command": _BAD,
                    "return_code": 1,
                    "stdout": "Choose: 1) New 2) Load\n",
                    "stderr": "EOFError: EOF when reading a line\n",
                },
                {
                    "goal_id": "g2",
                    "command": "true",
                    "return_code": 3,
                    "stdout": "",
                    "stderr": "",
                },
            ]
        },
        {},
    )
    assert shown == (
        "- goal_id: g1\n"
        f"  check: {_BAD}\n"
        "  exit code: 1\n"
        "  it printed:\n"
        "    Choose: 1) New 2) Load\n"
        "    EOFError: EOF when reading a line\n"
        "\n"
        "- goal_id: g2\n"
        "  check: true\n"
        "  exit code: 3\n"
        "  it printed nothing"
    )


# ── the booking ─────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_confirmed_goals_complete_with_a_report_and_the_rest_are_untouched():
    g1 = _goal("g1", regression_reopened=True)
    g2, g3 = _goal("g2"), _goal("g3")
    m = _mission([_startup(), g1, g2, g3])
    m.survey_dispatched = True
    fx = MockEffects(mission=m)
    await action_book_survey_results(
        _si(
            fx,
            survey_verified=[
                {
                    "id": "g1",
                    "description": g1.description,
                    "turn": 1,
                    "output_quote": _QUOTE,
                    "note": "added one",
                }
            ],
            survey_findings=[
                {"id": "g2", "description": g2.description, "verdict": "failed",
                 "note": "remove printed an error", "unverified": ""},
                {"id": "g3", "description": g3.description, "verdict": "not_exercised",
                 "note": "", "unverified": "the session has no turn 9"},
            ],  # fmt: skip
            survey_headline="added and listed; remove broke",
            survey_summary="played to the end",
        )
    )

    # g1: completed by the sweep's own step (the regression flag it clears)
    # and its report relocated by the archive sweep, as after any booking.
    assert g1.status == "complete" and g1.regression_reopened is False
    assert g1.reports_archived == 1
    archived = list(iter_archive(fx._get_persistence().agent_dir, "g1", "report"))
    assert [(r["flow"], r["status"]) for r in archived] == [("survey", "success")]
    assert _QUOTE in archived[0]["summary"]
    # g2, g3: no report, no status change — the sweep plays them fresh.
    for g in (g2, g3):
        assert (g.status, g.reports, g.reports_archived) == ("incomplete", [], 0)
    # One note, after the save, naming the goals left to the sweep.
    note = fx._state["mission"].notes[-1]
    assert note.source_flow == "survey" and note.category == "codebase_observation"
    assert {"g2", "g3"} <= set(note.tags)
    assert "g2" in note.content and "g3" in note.content

    out = await action_functional_sweep_next(_sweep(fx._state["mission"])[0])
    dc = out.context_updates["dispatch_config"]
    assert (out.result.get("needs_test"), dc["flow"], dc["goal_id"]) == (
        True,
        "interact",
        "g2",
    )


@pytest.mark.asyncio
async def test_a_goal_no_longer_waiting_is_not_booked_again():
    done = _goal("g1", status="complete")
    m = _mission([done])
    await action_book_survey_results(
        _si(
            MockEffects(mission=m),
            survey_verified=[
                {"id": "g1", "description": "d", "turn": 1, "output_quote": _QUOTE}
            ],
        )
    )
    assert done.reports == [] and done.reports_archived == 0


# ── the flow, end to end on test doubles ────────────────────────────────

_CHARTER = "## ROLE\nA tester.\n## LAUNCH\npython main.py\n## ROUTE\n1. add buy milk"
_LAUNCH = '{"choice": "shell_command", "command": "python main.py"}'
_ADD = '{"choice": "send_input", "text": "add buy milk"}'
_CLOSE = '{"choice": "close", "reason": "done"}'
_PLAYED = [_CHARTER, _LAUNCH, _ADD, _CLOSE, _CLOSE]
_CONFIRMS_G1 = _evaluation(
    _entry(gid="g1", turn=1),
    _entry(gid="g2", verdict="not_exercised", turn=None, quote="", note="no remove"),
)
_DERIVED = _checks({"goal_id": "g1", "command": _GOOD, "description": "kept"})


class _SurveyFx(MockEffects):
    """MockEffects whose terminal prints the to-do program's lines for
    `add buy milk` (send_input outputs come from `commands` by text). Keeps
    each stateless prompt whole (`prompts`; the call record keeps a head)."""

    def __init__(self, mission, replies):
        self.prompts: list[str] = []
        super().__init__(
            mission=mission,
            inference_responses=replies,
            commands={
                "add buy milk": CommandResult(
                    0, "Added: buy milk (#1)\n1 task open\n", "", ""
                ),
                f"/bin/sh -c {_GOOD}": CommandResult(0, "", "", "good"),
                f"/bin/sh -c {_BAD}": CommandResult(
                    1,
                    "Choose: 1) New 2) Load\n",
                    "EOFError: EOF when reading a line\n",
                    "bad",
                ),
            },
        )

    async def run_inference(self, prompt, *args, **kwargs):
        self.prompts.append(prompt)
        return await super().run_inference(prompt, *args, **kwargs)


async def _run_survey(fx):
    from agent.actions.registry import build_action_registry
    from agent.runtime import execute_flow, init_renderers

    init_renderers()
    flows = load_compiled(str(flows_dir()))
    inputs = {
        "mission_id": "m1",
        "flow_directive": "Survey the whole program in one play session.",
        "survey_goals": [
            {"id": "g1", "description": "Adding a task lists it"},
            {"id": "g2", "description": "Removing a task drops it"},
        ],
        "working_directory": "/tmp/x",
        # The loop materializes the projection from the mission.
        "interaction_context": {"objective": "A task list."},
    }
    result = await execute_flow(
        flow_def=flows["survey"],
        inputs=inputs,
        action_registry=build_action_registry(),
        effects=fx,
        flow_registry=flows,
        max_steps=80,
    )
    tail = result.tail_call or {}
    returned = resolve_mapping(
        tail.get("input_map") or {},
        {"input": result.context, "context": result.context},
    )
    return result, tail.get("flow"), returned


def _sessions_left_open(fx) -> set:
    return set(getattr(fx, "_mock_active_sessions", set()))


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_schema_registry")
async def test_a_played_survey_books_what_it_confirmed_and_returns():
    g1, g2 = _goal("g1"), _goal("g2")
    fx = _SurveyFx(_mission([_startup(), g1, g2]), [*_PLAYED, _CONFIRMS_G1, _DERIVED])

    result, flow, returned = await _run_survey(fx)

    assert result.steps_executed[-3:] == [
        "book_results",
        "flush_transient_booked",
        "report_booked",
    ]
    assert (flow, returned["last_status"], returned["last_goal_id"]) == (
        "mission_control",
        "success",
        "",
    )
    m = fx._state["mission"]
    booked = {g.id: g for g in m.goals}
    assert booked["g1"].status == "complete"
    assert [c["command"] for c in booked["g1"].acceptance_checks] == [_GOOD]
    assert (booked["g2"].status, booked["g2"].reports) == ("incomplete", [])
    assert _sessions_left_open(fx) == set()


_DROPPED = _checks(
    {"goal_id": "g1", "command": _BAD, "description": "dies at the menu"}
)


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_schema_registry")
async def test_a_survey_whose_checks_were_all_dropped_derives_once_more_shown_why():
    g1, g2 = _goal("g1"), _goal("g2")
    fx = _SurveyFx(
        _mission([_startup(), g1, g2]), [*_PLAYED, _CONFIRMS_G1, _DROPPED, _DERIVED]
    )

    result, flow, returned = await _run_survey(fx)

    assert result.steps_executed[-7:] == [
        "derive_checks",
        "store_checks",
        "repair_checks",
        "store_repaired_checks",
        "book_results",
        "flush_transient_booked",
        "report_booked",
    ]
    booked = {g.id: g for g in fx._state["mission"].goals}
    assert booked["g1"].status == "complete"
    assert [c["command"] for c in booked["g1"].acceptance_checks] == [_GOOD]
    assert booked["g1"].acceptance_grounded is True
    # The repair derivation is the last model call: it is asked for g1 only,
    # and reads the dropped check, its exit code and what it printed.
    first, repair = fx.prompts[-2:]
    assert "CHECKS THAT DID NOT PASS" not in first
    for shown in (
        "CHECKS THAT DID NOT PASS",
        f"check: {_BAD}",
        "exit code: 1",
        "EOFError: EOF when reading a line",
        "Choose: 1) New 2) Load",
        "- goal_id: g1",
    ):
        assert shown in repair, shown
    assert "- goal_id: g2" not in repair
    assert _sessions_left_open(fx) == set()


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_schema_registry")
async def test_the_repair_derivation_runs_once_and_the_goal_is_booked_either_way():
    g1, g2 = _goal("g1"), _goal("g2")
    fx = _SurveyFx(
        _mission([_startup(), g1, g2]),
        [*_PLAYED, _CONFIRMS_G1, _DROPPED, _DROPPED, _DERIVED],
    )

    result, _, returned = await _run_survey(fx)

    assert result.steps_executed.count("repair_checks") == 1
    assert result.steps_executed.count("store_repaired_checks") == 1
    assert result.steps_executed[-3:] == [
        "book_results",
        "flush_transient_booked",
        "report_booked",
    ]
    booked = {g.id: g for g in fx._state["mission"].goals}
    assert booked["g1"].status == "complete"
    assert booked["g1"].acceptance_checks == []
    assert booked["g1"].acceptance_derive_attempts == 2
    assert returned["last_status"] == "success"
    # The fifth reply was never asked for.
    assert fx._inference_index == len(_PLAYED) + 3


@pytest.mark.asyncio
async def test_the_repair_store_touches_only_the_goals_the_repair_was_asked_for():
    """A goal the first derivation wrote nothing for was not put to the
    repair, so the repair's store must not count a second attempt on it."""
    g1, g2 = _goal("g1"), _goal("g2", acceptance_derive_attempts=1)
    fx = _probe_fx(_mission([g1, g2]))
    await action_store_survey_acceptance(
        _si(
            fx,
            params={"goals": [{"id": "g1"}]},
            inference_response=_checks(
                {"goal_id": "g1", "command": _GOOD, "description": "kept"},
                {"goal_id": "g2", "command": _GOOD, "description": "not asked for"},
            ),
        )
    )
    assert [c["command"] for c in g1.acceptance_checks] == [_GOOD]
    assert g2.acceptance_checks == [] and g2.acceptance_derive_attempts == 1


# Each give-up path: the replies after the charter that lead to it, and the
# step the flow turns back at.
_GIVE_UPS = {
    "no charter": (["", "", "", ""], "plan_survey"),
    "a session that ran no turn": ([_CHARTER, _CLOSE, _CLOSE], "run_session"),
    "the evaluation is lost": ([*_PLAYED, "", "", "", ""], "evaluate_outcome"),
    "the program never got usable": (
        [
            *_PLAYED,
            _evaluation(
                _entry(gid="g1", verdict="failed", turn=None, quote="", note="crashed"),
                _entry(gid="g2", verdict="not_exercised", turn=None, quote=""),
            ),
        ],
        "check_evidence",
    ),
    "nothing is verified": (
        [*_PLAYED, _evaluation(_entry(gid="g1", quote="Removed: buy milk"))],
        "check_evidence",
    ),
}


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_schema_registry")
@pytest.mark.parametrize("case", list(_GIVE_UPS))
async def test_every_give_up_books_nothing_closes_the_session_and_returns(case):
    replies, turned_back_at = _GIVE_UPS[case]
    g1, g2 = _goal("g1"), _goal("g2")
    fx = _SurveyFx(_mission([_startup(), g1, g2]), replies)
    notes_before = len(fx._state["mission"].notes)

    result, flow, returned = await _run_survey(fx)

    steps = result.steps_executed
    assert turned_back_at in steps, case
    assert steps[steps.index(turned_back_at) + 1] == "end_session_gave_up", case
    assert steps[-3:] == ["end_session_gave_up", "flush_transient_gave_up", "gave_up"]
    assert not {"derive_checks", "store_checks", "book_results"} & set(steps)
    assert (flow, returned["last_status"], returned["last_goal_id"]) == (
        "mission_control",
        "failed",
        "",
    )
    m = fx._state["mission"]
    for g in m.goals[1:]:
        assert (g.status, g.reports, g.acceptance_checks) == ("incomplete", [], [])
    assert len(m.notes) == notes_before
    assert _sessions_left_open(fx) == set(), case


class _InSessionFx(_SurveyFx):
    """The verdict fits in the tester's session (interact's chooser)."""

    async def cache_health(self):
        return {"nCtxSeq": 131072}

    def session_tokens(self, session_id):
        return 2000


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_schema_registry")
@pytest.mark.parametrize(
    "verdict, last",
    [(_CONFIRMS_G1, "report_booked"), ("", "gave_up")],
    ids=["booked", "verdict-lost"],
)
async def test_the_in_session_verdict_closes_the_session_on_both_exits(verdict, last):
    fx = _InSessionFx(
        _mission([_startup(), _goal("g1"), _goal("g2")]),
        [*_PLAYED, verdict, "", "", "", _DERIVED],
    )
    result, _flow, _returned = await _run_survey(fx)

    assert "evaluate_in_session" in result.steps_executed
    assert "release_session_for_eval" not in result.steps_executed
    assert result.steps_executed[-1] == last
    assert _sessions_left_open(fx) == set()


# ── the graph: every exit after the session passes a close ──────────────


def _successors(step: dict) -> set[str]:
    out = {r["transition"] for r in (step.get("resolver") or {}).get("rules") or []}
    transitions = (step.get("turn") or {}).get("transitions") or {}
    out |= {transitions.get("default"), transitions.get("no_answer")}
    out |= set((transitions.get("options") or {}).values())
    return {t for t in out if t}


def _reachable(steps: dict, start: str, closes: set[str]) -> set[str]:
    seen: set[str] = set()
    frontier = [start]
    while frontier:
        name = frontier.pop()
        if name in seen or name in closes or name not in steps:
            continue
        seen.add(name)
        frontier.extend(_successors(steps[name]))
    return seen


def test_every_exit_after_the_session_passes_a_close():
    """run_session leaves the tester's inference session open on purpose.
    With the closes taken out of the graph, only the steps that run INSIDE
    that session are reachable from it — never a derivation, a booking, a
    flush or a return (interact's §11.2 leak: a lost verdict that skipped
    the close held the seat)."""
    steps = compiled_flow("survey")["steps"]
    closes = {n for n, s in steps.items() if s["action"] == "end_inference_session"}
    assert closes == {
        "release_session_for_eval",
        "end_session_confirmed",
        "end_session_gave_up",
    }
    assert _reachable(steps, "run_session", closes) == {
        "run_session",
        "choose_eval_mode",
        "evaluate_in_session",
        "check_evidence",
    }
    # Every way the flow ends passes one of them first, the charter's
    # no_answer included (no session is open yet; the close is a no-op).
    ends = {n for n, s in steps.items() if s.get("tail_call") or s.get("terminal")}
    assert ends == {"report_booked", "gave_up"}
    assert not ends & _reachable(steps, "snapshot_workspace", closes)


def test_the_give_up_path_books_nothing():
    steps = compiled_flow("survey")["steps"]
    after = _reachable(steps, "end_session_gave_up", set())
    assert after == {"end_session_gave_up", "flush_transient_gave_up", "gave_up"}
    tail = steps["gave_up"]["tail_call"]
    assert tail["flow"] == "mission_control"
    assert tail["input_map"]["last_goal_id"] == {"$ref": "input.goal_id", "default": ""}
    assert "goal_id" not in compiled_flows()["survey"]["input"]["required"]


# ── the mission's two new fields ────────────────────────────────────────


def test_a_survey_flag_on_a_stored_mission_reads_back(tmp_path):
    """Both new fields persist through the mission document."""
    from agent.persistence.manager import PersistenceManager

    pm = PersistenceManager(str(tmp_path))
    pm.init_agent_dir()
    m = _mission([_startup()])
    m.survey_dispatched = True
    pm.save_mission(m)
    back = pm.load_mission()
    assert (back.config.functional_survey, back.survey_dispatched) == (True, True)
