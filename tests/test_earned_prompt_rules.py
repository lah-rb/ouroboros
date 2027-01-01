"""Prompt rules that incidents paid for: their wording is watched, never pinned.

The owner's ruling of 2026-12-14: "Only evidenced prompt pins should be kept
and should be softened to warnings." A prompt pin is an assertion that fails
when the wording of a prompt, a directive or a message to the model changes
while behaviour does not (TESTING.md, "What a test must never be"). Pins
whose rule is tied to something that happened (a run, a date, what the model
did wrong without the wording) were moved here from their files; the rest
were deleted.

Each row names where the text comes from, the anchor(s) that carry the rule
(or the retired wording that must stay out), and the evidence. The test
loads or builds the text and calls ``warn_if_earned_rule_gone``
(tests/conftest.py), which issues an ``EarnedPromptRuleWarning`` when an
anchor is gone and never fails. A reword that keeps the rule in other words
is fine: update the row's anchor. A rule dropped on purpose: delete its row.
What still fails is a broken test, not a reword: a builder that can no
longer run its production code, a row without wording or evidence, or a
prompt file the code itself refuses to start without.

The module mark below keeps the warning visible in pytest's summary and stops
any ``-W error`` from turning it into a failure (mark filters apply after the
command line's). The filter is not in pyproject.toml on purpose: a pytest
table there would become LLMVP's config too (llmvp/pyproject.toml has none).
"""

from __future__ import annotations

import asyncio
import json
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import yaml

import agent.actions.mission_actions as mission_actions
from agent.actions.curation_actions import _PACK_PREFACE
from agent.actions.diagnosis_session_actions import (
    _RETEST_STREAK_ESCALATE,
    ENV_ATTEMPT_TARGET,
    action_conclude_diagnosis,
    action_goal_search_gate,
    action_start_diagnosis_session,
    repeat_target_warning,
)
from agent.actions.escalation_actions import action_escalation_propose
from agent.actions.file_ops_actions import _pyproject_coherence_error
from agent.actions.interactive_actions import (
    action_confirm_close_gate,
    action_flush_transient_files,
    action_note_lost_ux_assessment,
    action_send_interaction,
)
from agent.actions.pipeline_actions import action_parse_dep_check_result
from agent.effects.mock import MockEffects
from agent.effects.protocol import CommandResult
from agent.formatters import format_last_turn
from agent.models import FlowMeta, StepInput
from agent.persistence.models import (
    ArchitectureState,
    CheckFinding,
    DirectiveReport,
    GoalRecord,
    MissionConfig,
    MissionState,
    ModuleSpec,
    NoteRecord,
)
from agent.projections import _recent_issues
from agent.renderers import render_batch_blueprint, render_data_contracts
from agent.runtime import _menu_rejection_note
from agent.turn_renderer import TurnRenderer
from tests.conftest import (
    REPO_ROOT,
    blanks,
    load_compiled_flow,
    warn_if_earned_rule_gone,
)

pytestmark = [
    pytest.mark.filterwarnings("always::tests.conftest.EarnedPromptRuleWarning"),
    # A Turn row renders through the default schema registry: start it clean.
    pytest.mark.usefixtures("real_schema_registry"),
]


# ── where the text comes from ─────────────────────────────────────────


@dataclass(frozen=True)
class Prompt:
    """A prompt file, prompts/<id>.yaml: its ``content``, or every section's
    ``content`` of a sectioned template (a ``when:`` section counts too)."""

    id: str

    @property
    def where(self) -> str:
        return f"prompts/{self.id}.yaml"

    def text(self) -> str | None:
        path = REPO_ROOT / "prompts" / f"{self.id}.yaml"
        if not path.exists():
            return None
        data = yaml.safe_load(path.read_text()) or {}
        if isinstance(data.get("content"), str):
            return data["content"]
        sections = data.get("sections") or []
        return "\n\n".join(str(s.get("content") or "") for s in sections) or None


@dataclass(frozen=True)
class Turn:
    """A step's turn of a compiled flow, rendered by the real renderer."""

    flow: str
    step: str
    namespaces: dict = field(default_factory=dict, hash=False)

    @property
    def where(self) -> str:
        return f"the {self.flow}.{self.step} turn"

    def text(self) -> str | None:
        try:
            turn = load_compiled_flow(self.flow).steps[self.step].turn
        except KeyError:
            return None
        if turn is None:
            return None
        return TurnRenderer(REPO_ROOT / "prompts").render(
            turn, blanks(**self.namespaces)
        )


@dataclass(frozen=True)
class Built:
    """Text production code builds at run time (a directive, a note, a brief)."""

    name: str
    build: Callable[[], str] = field(hash=False)

    @property
    def where(self) -> str:
        return self.name

    def text(self) -> str | None:
        return self.build()


@dataclass(frozen=True)
class EarnedRule:
    rule: str
    source: Prompt | Turn | Built
    evidence: str
    anchors: tuple[str, ...] = ()
    absent: tuple[str, ...] = ()


# ── builders for text made at run time ────────────────────────────────
#
# Each runs the production code that writes the text, with the least input
# that reaches the wording. Nothing here asserts: a builder that stops
# reaching its text shows up as the row's warning.


def _run(action, context=None, *, inputs=None, params=None, effects=None, **meta):
    """One action on a StepInput; `meta` holds FlowMeta's fields."""
    return asyncio.run(
        action(
            StepInput(
                context=context or {},
                inputs=inputs or {},
                params=params or {},
                meta=FlowMeta(**meta),
                effects=effects if effects is not None else MockEffects(),
            )
        )
    )


def _mission(goals=(), root="/tmp/x", **kw) -> MissionState:
    return MissionState(
        objective="o",
        status="active",
        config=MissionConfig(working_directory=root, **kw.pop("config", {})),
        goals=list(goals),
        **kw,
    )


def _injections(out) -> str:
    return "\n".join(map(str, out.context_updates.get("session_injections") or []))


def _conclusion_challenge() -> str:
    """The re-ask a conclusion gets when the test it says is failing passes."""
    test_file = "tests/test_export_writes_header.py"
    node = f"{test_file}::test_export_writes_header"
    run = f"/bin/sh -c python -m pytest -q --no-header -p no:cacheprovider {node}"
    conclusion = {
        "target_file": "export.py",
        "target_symbol": "export",
        "root_cause": f"The test {test_file} fails because export drops the header.",
        "change_spec": "write the header first",
        "kind": "fix",
        "confidence": "HIGH",
        "recommended_flow": "file_ops",
    }
    grep_hit = f"./{test_file}:1:def test_export_writes_header\n"
    fx = MockEffects(
        inference_responses=["```json\n" + json.dumps(conclusion) + "\n```"],
        files={"export.py": "def export():\n    return ''\n"},
        commands={
            "grep": CommandResult(
                return_code=0, stdout=grep_hit, stderr="", command="grep"
            ),
            run: CommandResult(
                return_code=0, stdout="1 passed in 0.01s", stderr="", command=run
            ),
        },
    )
    context = {
        "diagnosis_session_id": "s1",
        "investigation_turn": 3,
        "traced_symbols": [],
    }
    out = _run(
        action_conclude_diagnosis,
        context,
        effects=fx,
        flow_name="diagnose_issue",
        step_id="conclude",
    )
    return _injections(out)


def _blueprint_with_canon() -> str:
    """The batch blueprint for one data file that has a content brief."""
    shape = {
        "file": "world.json",
        "consumed_by": "loader.py",
        "structure": "rooms: list",
        "example": "",
        "content_brief": "A ruin called the Caverns of Nyx.",
    }
    arch = {
        "run_command": "python main.py",
        "creation_order": ["world.json"],
        "modules": [],
        "data_shapes": [shape],
    }
    return render_batch_blueprint({"source": arch}, {})


def _sibling_goal_block() -> str:
    """What a fix dispatch on a shared file says about the file's other goals."""

    def goal(desc: str, status: str = "incomplete") -> GoalRecord:
        return GoalRecord(
            description=desc,
            type="structural",
            associated_files=["world.yaml"],
            status=status,
        )

    target = goal("fix exits")
    mission = _mission([target, goal("rooms[2].exits"), goal("the Keep", "complete")])
    return mission_actions._related_goal_context(mission, target, ["world.yaml"])


def _data_contracts() -> str:
    shape = {
        "file": "d.json",
        "consumed_by": "e.py",
        "structure": "x: list",
        "example": '{"x": []}',
    }
    return render_data_contracts(
        {"source": {"data_shapes": [shape], "state_shapes": []}}, namespaces={}
    )


def _escalation_proposal_note() -> str:
    # draft_proposal's reply, after the propose_fix pick named ui.py.
    raw = '```python\n# === FILE: ui.py ===\nprint("ok")\n```\n'
    out = _run(
        action_escalation_propose,
        {"inference_response": raw, "escalation_choice_arg": "ui.py"},
        effects=MockEffects(files={}),
        flow_name="escalate",
        step_id="do_propose",
    )
    return "\n\n".join(out.context_updates.get("session_injections") or [])


def _structural_sweep(mission: MissionState, files: dict[str, str]) -> str:
    """The serial structural sweep's dispatch directive over `files`."""
    try:
        out = _run(
            mission_actions.action_structural_sweep_next,
            {"mission": mission},
            effects=MockEffects(mission=mission, files=files),
            flow_name="mission_control",
            step_id="structural_sweep_next",
        )
    finally:
        mission_actions._SEAM_GATE_MEMO.pop(str(mission.id), None)
    return out.context_updates["dispatch_config"]["flow_directive"]


def _serial_mission(root: str, files, goals) -> MissionState:
    return _mission(
        goals,
        root=root,
        config={"structural_mode": "serial"},
        architecture=ArchitectureState(
            run_command=f"python {files[-1]}",
            creation_order=list(files),
            modules=[ModuleSpec(file=f, responsibility=f) for f in files],
        ),
        notes=[],
    )


def _built_goals(files) -> list[GoalRecord]:
    return [
        GoalRecord(
            description=f, type="structural", associated_files=[f], status="complete"
        )
        for f in files
    ]


def _serial_lint_directive() -> str:
    """The serial sweep's ask when lint failed on a file."""
    goal = GoalRecord(
        description="engine loads", type="structural", associated_files=["engine.py"]
    )
    goal.reports.append(
        DirectiveReport(
            flow="file_ops",
            status="success",
            summary="",
            checks_failed=["lint: engine.py"],
            check_findings=[CheckFinding(kind="lint", file="engine.py")],
        )
    )
    with tempfile.TemporaryDirectory() as root:
        Path(root, "engine.py").write_text("x = 1\n")
        mission = _serial_mission(root, ["engine.py"], [goal])
        return _structural_sweep(mission, {})


def _seam_gate_member_directive() -> str:
    """The seam gate's directive when code uses a member its class does not
    define (`self.nnpcs` for `npcs`)."""
    files = {
        "game.py": (
            "class Game:\n    def __init__(self):\n        self.npcs = {}\n\n"
            "    def talk(self):\n        return self.nnpcs\n"
        ),
        "main.py": "from game import Game\n\n\ndef run():\n    return Game().talk()\n\n\nrun()\n",
    }
    with tempfile.TemporaryDirectory() as root:
        for name in files:
            Path(root, name).write_text("# on disk\n")
        mission = _serial_mission(root, list(files), _built_goals(files))
        return _structural_sweep(mission, files)


def _diagnosis_seed() -> str:
    """The diagnosis seed of a round after an earlier one that traced
    symbols, traced a name the project does not define, and concluded."""
    attempt = {
        "target_file": "game.py",
        "target_symbol": "Game.equip",
        "flow": "file_ops",
        "reason": "fix did not hold",
        "diagnosis_summary": "check the weakness first",
        "prior_traced": ["combat.py:CombatEngine"],
        "prior_unresolved": ["engine.py:E.ghost"],
    }
    out = _run(
        action_start_diagnosis_session,
        {"goal_description": "g", "failed_attempts_context": [attempt]},
        inputs={"goal_id": "g1"},
        flow_name="diagnose_issue",
        step_id="start_session",
    )
    return _injections(out)


def _diagnosis_seed_with_findings() -> str:
    """The diagnosis seed of a goal holding an earlier escalation's summary."""
    goal = GoalRecord(description="saving works", type="functional")
    goal.search_findings = "the harness is broken; the sessions passed"
    goal.search_findings_source = "stuck-goal escalation"
    mission = _mission([goal])
    out = _run(
        action_start_diagnosis_session,
        {"goal_description": "saving works"},
        inputs={"mission_id": mission.id, "goal_id": goal.id},
        effects=MockEffects(mission=mission),
        flow_name="diagnose_issue",
        step_id="start_session",
    )
    return "\n".join(
        str(v) for v in out.context_updates.values() if isinstance(v, (str, list))
    )


def _dev_dependency_gate_reason() -> str:
    reply = {
        "missing_dependencies": [],
        "missing_dev_dependencies": ["pytest"],
        "details": [
            {"file": "tests/test_engine.py", "import": "pytest", "package": "pytest"}
        ],
        "install_command": "uv add --dev pytest",
    }
    out = _run(
        action_parse_dep_check_result,
        {"inference_response": json.dumps(reply)},
        flow_name="quality_gate",
        step_id="parse_dep_result",
    )
    return out.context_updates["gate_failure_reason"]


def _lost_ux_assessment_note() -> str:
    out = _run(
        action_note_lost_ux_assessment,
        flow_name="quality_gate",
        step_id="check_ux_assessment",
    )
    return out.context_updates["ux_session_assessment"]


def _manifest_repair_brief() -> str:
    manifest = (
        '[project]\nname = "x"\ndependencies = ["PyYAML>=6.0"]\n\n'
        '[project.optional-dependencies]\ndev = ["ruff>=0.4.0"]\n'
        'pytest = "^7.4"\n'
    )
    return _pyproject_coherence_error("pyproject.toml", manifest) or ""


def _streak_brief(reports) -> str:
    """The retest-streak escalation's brief and expected outcome for a goal
    whose streak reached the gate with these play-test reports."""
    goal = GoalRecord(
        description="The reliquary can be reached.",
        type="functional",
        status="incomplete",
        retest_streak=_RETEST_STREAK_ESCALATE,
        reports=reports,
    )
    mission = _mission([goal])
    out = _run(
        action_goal_search_gate,
        inputs={"goal_id": goal.id},
        effects=MockEffects(mission=mission),
        flow_name="diagnose_issue",
        step_id="search_gate",
    )
    cu = out.context_updates
    return cu["search_brief"] + "\n\n" + cu["expected_outcome"]


def _streak_brief_failed_play_tests() -> str:
    def play(**kw):
        return DirectiveReport(flow="interact", status="failed", **kw)

    lost = "The evaluator returned no verdict: busy."
    return _streak_brief(
        [
            play(
                summary="Reliquary never reached.", headline="Reliquary never reached."
            ),
            play(summary=lost, verdict_lost=True),
        ]
    )


def _streak_brief_vetoed_passes() -> str:
    vetoed = DirectiveReport(
        flow="interact",
        status="failed",
        summary="Quit exits cleanly.",
        headline="Quit exits cleanly.",
        acceptance_vetoed=True,
    )
    return _streak_brief([vetoed, vetoed])


def _recent_issues_of_every_fate() -> str:
    """Recent issues for each fate of a diagnosis's proposed fix, and one of
    each entry kind."""
    t = "2026-09-28T{:02d}:00:00+00:00"

    def report(flow, status, hour, summary="s"):
        return DirectiveReport(
            flow=flow, status=status, summary=summary, timestamp=t.format(hour)
        )

    def note(tags=("goal:g1",), source="diagnose_issue"):
        return NoteRecord(
            content="Recommended fix: swap the two checks",
            category="failure_analysis",
            tags=list(tags),
            source_flow=source,
            timestamp=t.format(2),
        )

    diag = report("diagnose_issue", "diagnosed", 3)
    cases = [
        (
            [report("interact", "failed", 1, "never reached"), diag],
            "incomplete",
            note(),
        ),
        ([diag, report("file_ops", "success", 4)], "incomplete", note()),
        ([diag, report("file_ops", "failed", 4, "bail")], "incomplete", note()),
        ([diag], "complete", note()),
        ([], "incomplete", note(())),
        ([], "incomplete", note((), source="author_test")),
    ]
    entries: list[str] = []
    for reports, status, the_note in cases:
        goal = GoalRecord(
            id="g1",
            description="the goal",
            type="functional",
            status=status,
            reports=reports,
        )
        entries += _recent_issues(_mission([goal], notes=[the_note]))
    return "\n".join(entries)


def _common_cause_brief() -> str:
    """The regression sweep's brief when three goals' checks fail identically."""
    goals = [
        GoalRecord(
            id=f"g{i}",
            description=f"goal {i}",
            type="functional",
            status="complete",
            acceptance_checks=[
                {"command": f"check_{i}", "name": f"check_{i}", "required": True}
            ],
            acceptance_grounded=True,
        )
        for i in range(3)
    ]
    failing = {
        f"/bin/sh -c check_{i}": CommandResult(
            return_code=1, stdout="", stderr="No module named pytest", command=""
        )
        for i in range(3)
    }
    out = _run(
        mission_actions.action_regression_sweep,
        {"mission": _mission(goals), "last_goal_id": ""},
        inputs={"last_goal_id": ""},
        effects=MockEffects(commands=failing),
        flow_name="mission_control",
        step_id="regression_sweep_next",
    )
    return out.context_updates["env_failure_evidence"]


def _close_question_after_an_exit() -> str:
    """The close question when the program run ended after a send_input."""
    history = [
        {"turn": 0, "status": "settled", "child_running": True},
        {"turn": 1, "status": "process_exited", "child_running": False},
    ]
    out = _run(
        action_confirm_close_gate,
        {
            "mcp_session_id": "s1",
            "inference_session_id": "inf1",
            "session_history": history,
            "launch_command": "python main.py",
            "planned_action": "send_input",
            "planned_action_arg": "attack\n",
        },
        flow_name="run_session",
        step_id="confirm_close",
    )
    return out.context_updates["session_injections"][0]


def _apply_patch_refusal() -> str:
    """What a play-test session is told when it tries apply_patch."""
    out = _run(
        action_send_interaction,
        {
            "mcp_connection_id": "c1",
            "mcp_session_id": "s1",
            "session_history": [],
            "planned_action": "shell_command",
            "planned_action_arg": "apply_patch <<'EOF'\n*** Begin Patch\nEOF",
        },
        flow_name="run_session",
        step_id="execute_interaction",
    )
    return out.context_updates["session_history"][-1]["output"]


def _quality_gate_retest_directive() -> str:
    """The post-fix retest directive of a quality-gate goal with a repro."""
    goal = GoalRecord(
        description="`drop` does nothing",
        type="functional",
        status="incomplete",
        origin="quality_gate",
        repro_commands=["take key", "drop key"],
    )
    return mission_actions._functional_retest_directive(goal, after="fix")


def _reopened_built_goal_directive() -> str:
    """The dispatch directive for a capability_absent goal that was built,
    verified, archived and reopened by a sweep."""
    goal = GoalRecord(
        description="Player can enter the boss room from the guard room",
        type="functional",
        status="incomplete",
        origin="directive",
        capability_absent=True,
        interaction_mode="exploratory",
        reports=[
            DirectiveReport(flow="interact", status="success", summary="spec"),
            DirectiveReport(flow="file_ops", status="success", summary="built"),
            DirectiveReport(flow="interact", status="success", summary="works"),
        ],
    )
    mission = _mission([goal])

    def sweep():
        return _run(
            mission_actions.action_functional_sweep_next,
            {"mission": mission},
            flow_name="mission_control",
            step_id="functional_sweep_next",
        )

    sweep()  # verified: complete
    goal.reports, goal.status = [], "incomplete"  # archived, then reopened
    return sweep().context_updates["dispatch_config"].get("flow_directive", "")


def _unflushed_state_note() -> str:
    """The note the transient flush leaves when the workspace holds a
    program-written file the declaration does not match."""
    mission = _mission(
        architecture=ArchitectureState(
            modules=[ModuleSpec(file="main.py")], transient_files=["save.json"]
        ),
    )
    rm = CommandResult(return_code=0, stdout="", stderr="", command="rm")
    effects = MockEffects(
        files={"main.py": "SAVE = 'game_state.json'", "game_state.json": "{}"},
        commands={"rm": rm},
        mission=mission,
    )
    _run(
        action_flush_transient_files,
        effects=effects,
        flow_name="interact",
        step_id="flush_transient_success",
    )
    return effects._state["notes"][-1]["content"]


def _last_turn_blocks() -> str:
    """format_last_turn's block for each kind of terminal turn."""
    turns = [
        {"turn": 4, "action": "shell_command", "command": "ls", "output": "a.txt"},
        {"turn": 5, "action": "send_input", "input": "north", "output": "a hall"},
        {"turn": 6, "action": "read_output", "output": "a hall"},
    ]
    return "\n\n".join(format_last_turn({"source": [t]}, {}) for t in turns)


# ── the rules ─────────────────────────────────────────────────────────

_AUTHOR = Prompt("diagnose/author_test")
_DERIVE = Prompt("interact/derive_goal_acceptance")
_SURVEY_DERIVE = Prompt("survey/derive_goal_acceptance")
_SEED = Built("the diagnosis seed after an earlier round", _diagnosis_seed)
_RECENT = Built("the charter's recent issues", _recent_issues_of_every_fate)
_QG_RETEST = Built(
    "a quality-gate goal's retest directive", _quality_gate_retest_directive
)
_LAST_TURN = Built("format_last_turn", _last_turn_blocks)

_TRAP_116 = (
    "TRAP_BRIEF §7, 50b77e25 (2026-07-27): 116 of 116 edits hit the wrong "
    "package while the runtime error named the right file 117 times; "
    '"engine.py has failed 2 times" read as a report on the file, not a reason '
    "to look elsewhere."
)
_ESCALATE_LOOP = (
    "tier_20261204-233840, 74e1b597 (2026-12-05): escalate's prompts still "
    "offered write_file (retired 08-11); the model chose it, was rejected, and "
    "got the identical prompt back 8 times, and conclude reported a fix that was "
    "never applied."
)
_FIX_LIST_14_2 = (
    "tier_20260924-191710 §14.2, 30a4c357 (2026-11-22): recent issues mixed "
    "observations with every diagnosis note, and charter 53666 turned a fix "
    "nobody applied into a test step; the tester spent 75 turns at the wrong "
    "gate."
)
_FICTION = (
    "the Persona 3 safari, c9569b9d / 5c75be85 (2026-08-07): the web hop queried "
    "a goal's fictional nouns verbatim, four queries about a commercial game that "
    "shares the boss's name."
)
_STONE_GUARD = "the Stone Guard, hy3 tier_20260805-235509, 93c7c9b4 (2026-08-06)"
_A4D = (
    "a4d run, cycle 13 (tests/test_turn_renderer.py's docstring; the wording is "
    "older than the history's start, baa824fa 2026-06-10): three concatenated "
    "JSON objects in one plan_interaction reply merged last-key-wins, the empty "
    "text closed the session and cascaded into diagnose."
)

RULES = [
    # ── the regression-test author's brief (diagnose/author_test) ──
    EarnedRule(
        rule="author brief: own every precondition",
        source=_AUTHOR,
        anchors=("OWN EVERY PRECONDITION",),
        evidence=(
            "hy3, 58380bd6 (2026-08-09): a derived `test -f save.json` asserted "
            "on a file the pre-session flush deletes and reopened five goals per "
            "sweep wave; the authoring brief's rule 1 was written from it."
        ),
    ),
    EarnedRule(
        rule="author brief: test both halves of a round trip",
        source=_AUTHOR,
        anchors=("IF THE BEHAVIOUR IS ONE HALF OF A PAIR",),
        evidence=(
            "gpt-oss run, 48359265 (2026-08-10): three authored tests asserted "
            "the save writer's keys while the reader ignored them, and the "
            "broken reader shipped."
        ),
    ),
    EarnedRule(
        rule="author brief: call the code as it is written",
        source=_AUTHOR,
        anchors=("CALL THE CODE AS IT IS ACTUALLY WRITTEN",),
        evidence=(
            "hy3, 6d87fb05 (2026-08-09): the first armed authored test died on "
            "`GameEngine.__init__() got an unexpected keyword argument 'world'`, "
            "red before the fix and after it."
        ),
    ),
    EarnedRule(
        rule="author brief: drive the program with the strings it prints",
        source=_AUTHOR,
        anchors=("DRIVE IT WITH THE STRINGS THE PROGRAM PRINTS",),
        evidence=(
            "gpt-oss run, 48359265 (2026-08-10): a test drove handle_give with "
            "the item's id while the handler resolves display names."
        ),
    ),
    EarnedRule(
        rule="author brief: do not change the working directory",
        source=_AUTHOR,
        anchors=("DO NOT CHANGE THE WORKING DIRECTORY",),
        evidence=(
            "gpt-oss run, 48359265 (2026-08-10): three correct tests chdir'd "
            "away from the program's input, died in setup on FileNotFoundError "
            "and were quarantined as wrong."
        ),
    ),
    EarnedRule(
        rule="author brief: a test must supply the stdin it reads",
        source=_AUTHOR,
        anchors=("IF THE PROGRAM READS STDIN", "monkeypatch.setattr"),
        evidence=(
            "live run, c8e1d7ca (2026-08-10): an authored test stepped into a "
            "room that started combat, blocked on input() under pytest, was "
            "armed, and was quarantined after three counted contradictions."
        ),
    ),
    EarnedRule(
        rule="author brief: a comment is not a step",
        source=_AUTHOR,
        anchors=(
            "A COMMENT IS NOT A STEP",
            "did I actually write that call?",
            "QUANTITY",
        ),
        evidence=(
            "gpt-oss, f7eb92eb (2026-08-10): three authored-test failures in one "
            "run narrated in a comment a step the code never performed; one "
            "asserted a single attack kills a 35 HP monster."
        ),
    ),
    EarnedRule(
        rule="author brief: assert the world after the fix",
        source=_AUTHOR,
        anchors=("EVERY ASSERTION DESCRIBES THE WORLD AFTER THE FIX",),
        evidence=(
            "gpt-oss run, 48359265 (2026-08-10): goblin_scout_flees asserted the "
            "defect's current value as a precondition, and the fix turned it red."
        ),
    ),
    # ── acceptance checks derived from a passing session ──
    EarnedRule(
        rule="derive: no check on a file the program writes at runtime",
        source=_DERIVE,
        anchors=("NEVER ASSERT ON A FILE THE PROGRAM WRITES AT RUNTIME",),
        absent=("saves/slot1.json",),
        evidence=(
            "hy3, 58380bd6 (2026-08-09): a derived `test -f save.json` reopened "
            "five goals per sweep wave and drove the quit goal to 51 retests; "
            "the ✅ examples that taught it were removed."
        ),
    ),
    EarnedRule(
        rule="derive: pin the goal's invariant, not the session's walk",
        source=_DERIVE,
        anchors=(
            "PIN THE GOAL'S INVARIANT, NEVER THIS SESSION'S FINGERPRINT",
            "would this check pass for a different",
        ),
        evidence=(
            "the quit goal, 304dcef3 (2026-08-07): the derived check "
            "current_room_id=='room4' and inventory==['sword'] pinned one "
            "session's walk and vetoed every later pass (8 needless diagnoses)."
        ),
    ),
    EarnedRule(
        rule="derive: an interactive program is still checkable",
        source=_DERIVE,
        anchors=("STILL CHECKABLE", "printf"),
        absent=("NO robust shell-checkable end-state",),
        evidence=(
            "qwen3.8 polish campaign, 9dadc4c6 (2026-08-26): the model quoted the "
            "closing hint 'NO robust shell-checkable end-state' in its reasoning "
            "and returned no checks; 8 of 15 goals completed with zero checks."
        ),
    ),
    # The functional survey's batch derivation restates the three rules above
    # (its legacy section format cannot include the single prompt's text).
    EarnedRule(
        rule="survey derive: no check on a file the program writes at runtime",
        source=_SURVEY_DERIVE,
        anchors=("NEVER ASSERT ON A FILE THE PROGRAM WRITES AT RUNTIME",),
        absent=("saves/slot1.json",),
        evidence=(
            "hy3, 58380bd6 (2026-08-09): a derived `test -f save.json` reopened "
            "five goals per sweep wave and drove the quit goal to 51 retests."
        ),
    ),
    EarnedRule(
        rule="survey derive: pin the goal's invariant, not the session's walk",
        source=_SURVEY_DERIVE,
        anchors=(
            "PIN THE GOAL'S INVARIANT, NEVER THIS SESSION'S FINGERPRINT",
            "would this check pass for a different",
        ),
        evidence=(
            "the quit goal, 304dcef3 (2026-08-07): the derived check "
            "current_room_id=='room4' and inventory==['sword'] pinned one "
            "session's walk and vetoed every later pass (8 needless diagnoses)."
        ),
    ),
    EarnedRule(
        rule="survey derive: an interactive program is still checkable",
        source=_SURVEY_DERIVE,
        anchors=("STILL CHECKABLE", "printf"),
        absent=("NO robust shell-checkable end-state",),
        evidence=(
            "qwen3.8 polish campaign, 9dadc4c6 (2026-08-26): the model quoted the "
            "closing hint 'NO robust shell-checkable end-state' in its reasoning "
            "and returned no checks; 8 of 15 goals completed with zero checks."
        ),
    ),
    # The repair section's earlier row ("a dropped check's script follows the
    # session's own inputs") is gone: its evidence was a framework defect, the
    # checks probed warm with the session's save in place, not a script the
    # model got wrong; the probe is cold now (agent/actions/cold_floor.py).
    EarnedRule(
        rule="survey derive, the repair: an empty output from a quiet test is not what the program printed",
        source=_SURVEY_DERIVE,
        anchors=(
            "CHECKS THAT DID NOT PASS",
            "a quiet test",
            "not what the program printed",
        ),
        evidence=(
            "the survey's retest on gpt-oss-120b-a5, the Mac (2026-12-19, "
            "dev/blind_panel/records/smoke_20261219_gptoss_mac_survey.md): every "
            "dropped check ended in `grep -qF`, each was shown as 'exit code: 1, "
            "it printed nothing', and the repair derivation's only change to "
            "each was to add `2>&1`."
        ),
    ),
    # ── the environment, the design, the build ──
    EarnedRule(
        rule="env brief: the test-install example uses the install style",
        source=Prompt("set_env/detect_tooling_rules"),
        anchors=(
            "Use the SAME tool and style as `install_command` above",
            "uv pip install -r pyproject.toml --extra",
        ),
        absent=("pip install -e",),
        evidence=(
            "live run, 87951df6 (2026-08-10): the test-install example showed "
            "`pip install -e` against the install rule, the model omitted the "
            "field, and a project's declared pytest was never installed."
        ),
    ),
    EarnedRule(
        rule="design: an open map shows one entry, never its real keys",
        source=Prompt("design_and_plan/design_architecture"),
        anchors=("do NOT enumerate the actual keys", "currencies: {USD: US Dollar}"),
        evidence=(
            "063333ac (2026-07-19): a design that listed two sample keys of an "
            "open map made the shape checker false-flag the unlisted `west` "
            "exit, and diagnose looped (the loader traced 91 times)."
        ),
    ),
    EarnedRule(
        rule="design: name the objective's commands as the objective spells them",
        source=Prompt("design_and_plan/design_architecture"),
        anchors=(
            "name every command, option or operation the objective",
            "spelled as the objective spells it",
        ),
        evidence=(
            "tier_20261204-233840, 74e1b597 (2026-12-05): the designer listed the "
            'full verb set only in its reasoning and wrote "validating against '
            'the supported verb set" into the blueprint.'
        ),
    ),
    EarnedRule(
        rule="design critic: shipped content is owned by a declared data file",
        source=Prompt("design_and_plan/critique_coherence"),
        anchors=(
            "is owned by a declared data file",
            "a data file that no module creates is not a gap",
        ),
        evidence=(
            "tier_20261223-223111 (2026-12-24): told that an owner is a module, "
            'the critic asked "Who authors world.json?" of a declared data file '
            "and had the design grow a module that generates the world in code."
        ),
    ),
    EarnedRule(
        rule="create: deliver each objective command under its own name",
        source=Prompt("create_file/generate_content_instruction"),
        anchors=("under the name the objective gives it",),
        evidence=(
            "tier_20261204-233840 (DeepSeek flat-90), 74e1b597 (2026-12-05): "
            "parser.py shipped without take, drop, examine, equip, flee and "
            "status while help advertised them."
        ),
    ),
    EarnedRule(
        rule="blueprint: use the design's canon names verbatim",
        source=Built("the batch blueprint of a data file", _blueprint_with_canon),
        anchors=("use these names, places, and entities verbatim",),
        evidence=(
            "hy3, 5756bd78 (2026-08-06): the construct model never saw the "
            "design's canon and invented a second one (Shadow Lord, Amulet of "
            "Light), so no proper noun of the design goals appeared in the "
            "artifact."
        ),
    ),
    EarnedRule(
        rule="data contracts: use the exact key names",
        source=Built("render_data_contracts", _data_contracts),
        anchors=("MUST use these exact key names",),
        evidence=(
            "b6c (the docstrings of tests/test_rewrite_turn.py and "
            "test_start_edit_session_contracts.py): without the contract block "
            "the model invented a required `player_location` key that "
            "world.yaml does not have."
        ),
    ),
    EarnedRule(
        rule="data contracts: code requires only what the exemplar declares",
        source=Built("render_data_contracts", _data_contracts),
        anchors=("code requires ONLY what it declares",),
        evidence=(
            "qwen serial leg, 4c8282cf (2026-06-11): per-file prompts showed only "
            "the structure prose, models.py invented an initial_dialogue_node "
            "field and a 30-cycle repair loop never saw it."
        ),
    ),
    EarnedRule(
        rule="plan_setup: describe the program the listing shows",
        source=Prompt("project_ops/plan_setup_instruction"),
        anchors=(
            "Describe the program the listing above shows",
            "the names its constants give",
        ),
        evidence=(
            "MiMo lean 1, 00268700 (2026-12-03): its README described 'Crown of "
            "Embers' with saves in saves/ for a game called Gullmourne Light "
            "that writes save.json; three blind judges charged B10."
        ),
    ),
    EarnedRule(
        rule="plan_setup: markdown files take the four-backtick fence",
        source=Prompt("project_ops/plan_setup_instruction"),
        anchors=("wrap .md files in", "FOUR backticks"),
        evidence=(
            "MiMo lean 1's second arm, 8d6b43bc (2026-12-03): it shipped 228 "
            "bytes of README, cut at `## Running`, because the ```markdown fence "
            "closed at its first bare interior opener."
        ),
    ),
    EarnedRule(
        rule="manifest repair brief: the whole rule, not just the shape",
        source=Built("the pyproject coherence error", _manifest_repair_brief),
        anchors=(
            "PEP 508",
            "DELETE the pytest group",
            "do not merely wrap the version in a list",
        ),
        evidence=(
            "resumed run, eed57810 (2026-08-10): told only that an extras group "
            'must be a LIST, the model wrapped the version (pytest = ["^7.4"]), '
            "which passed the check and uv still refused."
        ),
    ),
    # ── the renderer's envelopes ──
    EarnedRule(
        rule="json_document envelope closes with 'return only the JSON'",
        source=Turn("set_env", "detect_tooling"),
        anchors=("Return ONLY the fenced JSON object above",),
        evidence=(
            "laguna-S-2.1, 43c05d4c (2026-07-27): ending on the schema example, "
            "it opened with preamble a JSON extractor reads as nothing (no "
            "install_command on all 24 attempts); the exact prompt replayed gave "
            "1/6 JSON as shipped, 6/6 with the closing directive."
        ),
    ),
    EarnedRule(
        rule="menu_compound envelope asks for one JSON object",
        source=Turn("run_session", "plan_interaction"),
        anchors=("Respond with one JSON object:",),
        evidence=_A4D,
    ),
    EarnedRule(
        rule="menu_single envelope asks for one JSON object",
        source=Turn(
            "mission_control",
            "resolve_fix_target",
            namespaces={
                "input": {"fix_target_menu": [{"id": "a.py", "description": "a"}]},
                "context": {"dispatch_config": {"diagnosis_summary": "a.py fails"}},
            },
        ),
        anchors=("Respond with one JSON object:",),
        evidence=_A4D,
    ),
    # ── the mission's sweeps and directives ──
    EarnedRule(
        rule="fix dispatch: a shared file's goals are one constraint set",
        source=Built("a fix dispatch's sibling-goal block", _sibling_goal_block),
        anchors=("they are one constraint set", "do NOT regress these"),
        evidence=(
            "bossgame A/B postmortem, 97c4ef63 (2026-07-17): world.yaml exit "
            "goals dispatched one at a time oscillated 17<->19 for eight hours, "
            "each fix breaking a reciprocal exit."
        ),
    ),
    EarnedRule(
        rule="serial lint ask: one pass, and declining is an option",
        source=Built("the serial sweep's lint directive", _serial_lint_directive),
        anchors=("ONE pass", "make NO change"),
        evidence=(
            "3b664e85 (2026-07-27): when lint blocked hard, a model hit a ruff "
            "error it could not fix and looped against the gate to the backstop; "
            "the ask states its one-pass bound and lets the model decline."
        ),
    ),
    EarnedRule(
        rule="seam gate: a member mismatch leaves the side to fix open",
        source=Built("the seam gate's member directive", _seam_gate_member_directive),
        anchors=("Decide which side is wrong",),
        absent=("do not edit", "correct"),
        evidence=(
            "MiMo arm 1, 70110211 (2026-12-12): `self.nnpcs` was a typo for "
            "`npcs`, the directive said the call sites were correct, and the fix "
            "added an alias attribute."
        ),
    ),
    EarnedRule(
        rule="common-cause brief: one shared cause, never per-goal fixes",
        source=Built("the regression sweep's common-cause brief", _common_cause_brief),
        anchors=(
            "Diagnose the SHARED cause, not the goals",
            "never dispatch per-goal fixes for one shared cause",
        ),
        evidence=(
            "tmp_cleaner, 3d496aca (2026-08-28): a gutted .venv failed every "
            "pytest check with one stderr line, the sweep read 15 unrunnable "
            "checks as 15 regressions, and one goal took 15 of 34 cycles (the "
            "per-goal clause is worded so since ad9f46aa)."
        ),
    ),
    EarnedRule(
        rule="quality-gate retest: the repro is a route, not a literal requirement",
        source=_QG_RETEST,
        anchors=("not a literal", "different instance"),
        absent=("this exact sequence",),
        evidence=(
            "muse tier arm, 04610ef8 (2026-08-17): a session that proved `drop` "
            "works on the oilskin coat was failed for not using the rusted key, "
            "and the false failure sent a working feature into ~29 minutes of "
            "repair."
        ),
    ),
    EarnedRule(
        rule="a reopened built goal is not told it does not exist yet",
        source=Built(
            "a reopened built goal's directive", _reopened_built_goal_directive
        ),
        absent=("does not exist yet",),
        evidence=(
            "goal daac8ab, 4d043d1f (2026-08-28): a built, verified goal reopened "
            "into the explore charter with the false premise 'does not exist "
            "yet', and its successful verifications went to diagnose 8 times."
        ),
    ),
    EarnedRule(
        rule="repeat warning: the edit is the subject, not the file",
        source=Built(
            "repeat_target_warning('engine.py', 2)",
            lambda: repeat_target_warning("engine.py", 2),
        ),
        anchors=(
            "editing engine.py has failed to resolve the goal 2 times",
            "not that the edits failed to apply",
        ),
        absent=("engine.py has failed 2 times",),
        evidence=_TRAP_116,
    ),
    EarnedRule(
        rule="repeat warning: two equal next moves, not a prohibition",
        source=Built(
            "repeat_target_warning('engine.py', 2)",
            lambda: repeat_target_warning("engine.py", 2),
        ),
        anchors=("sharpen the instruction", "defect lies elsewhere"),
        absent=("DO NOT",),
        evidence=_TRAP_116,
    ),
    EarnedRule(
        rule="repeat warning (environment): the fixes ran, they did not resolve it",
        source=Built(
            "repeat_target_warning(ENV_ATTEMPT_TARGET, 2)",
            lambda: repeat_target_warning(ENV_ATTEMPT_TARGET, 2),
        ),
        anchors=(
            "2 environment fixes have been applied",
            "not that they failed to run",
            "is not environmental",
        ),
        absent=("editing",),
        evidence=_TRAP_116,
    ),
    # ── diagnosis ──
    EarnedRule(
        rule="diagnosis seed: start from the trace ledger, spend traces on the unseen",
        source=_SEED,
        anchors=(
            "Symbols already traced in earlier rounds",
            "Spend your traces on what earlier rounds have NOT seen",
        ),
        evidence=(
            "10h muse arm, 4855f286 (2026-08-16): 69% of the worst charter's "
            "repeat-round traces re-traced symbols an earlier round had already "
            "pulled (round 5 re-traced 6 of its 7)."
        ),
    ),
    EarnedRule(
        rule="diagnosis seed: names that do not exist are not to be reasoned from",
        source=_SEED,
        anchors=("NOT in this project", "do not target, trace or reason from them"),
        evidence=(
            "tier_20260924-191710 (FIX_LIST §20.1), 3d03237c (2026-11-16): six "
            "invented methods rode the trace ledger into a seed as already "
            "traced, the model reasoned 'the ledger says traced, so it exists' "
            "and conclusion 83727 targeted one."
        ),
    ),
    EarnedRule(
        rule="diagnosis seed: keep an earlier round's decision or say why not",
        source=_SEED,
        anchors=("either keeps what they decided or says why it overturns it",),
        evidence=(
            "tier_20260924-191710 §5.2, 30a4c357 (2026-11-22): a second diagnosis "
            "reversed the first one's design decision without ever seeing the "
            "conclusion or the test that recorded it."
        ),
    ),
    EarnedRule(
        rule="diagnosis seed: an escalation's summary is not called a web search",
        source=Built(
            "the diagnosis seed of a goal with findings", _diagnosis_seed_with_findings
        ),
        anchors=("## Earlier escalation (",),
        absent=("web search",),
        evidence=(
            "goal 9bdd7fcda644, FIX_LIST tier_20260924 §8.3: an escalation built "
            "on a false brief reached the next diagnosis headed 'External "
            "findings (web search)', a prior agent's conclusion dressed as "
            "outside evidence."
        ),
    ),
    EarnedRule(
        rule="conclusion challenge: how to stand by a claim the run cannot see",
        source=Built(
            "the conclude re-ask when a cited failing test passes",
            _conclusion_challenge,
        ),
        anchors=("another command, state the session left behind",),
        evidence=(
            "tier_20260924 conclusion 69442, 4996d9a6 (2026-11-16): the cited "
            "test really had failed in the session under bare pytest and passes "
            "under `python -m pytest`, so a passing run only challenges the "
            "conclusion."
        ),
    ),
    EarnedRule(
        rule="conclude: never change the program to make it easier to test",
        source=Prompt("diagnose/conclude"),
        anchors=("NEVER recommend changing the program to make it easier to test",),
        evidence=(
            f"{_STONE_GUARD}: diagnoses r13/r16/r19 found the kill logic "
            "correct, yet the remedy became file edits, including nerfing the "
            "guardian's health."
        ),
    ),
    EarnedRule(
        rule="retest-streak brief: failing play-tests are not called a harness fault",
        source=Built(
            "the retest-streak brief, play-tests failed",
            _streak_brief_failed_play_tests,
        ),
        anchors=(
            "- FAILED — ",
            "- no verdict — ",
            "THE DIAGNOSES AND THE PLAY-TESTS DISAGREE",
            "blocked step",
        ),
        absent=("PASSED", "HARNESS FAILURE"),
        evidence=(
            "tier_20260924-191710 §8.1, 30a4c357 (2026-11-22): three escalations "
            "were told 'each behavioural session PASSED' about play-tests that "
            "had failed (28483: 'Reliquary access unreachable…') and each "
            "concluded the harness was broken."
        ),
    ),
    EarnedRule(
        rule="retest-streak brief: behaviour that held suspects the environment",
        source=Built(
            "the retest-streak brief, behaviour passed and a check vetoed",
            _streak_brief_vetoed_passes,
        ),
        anchors=(
            "behaviour PASSED; the replay check vetoed the pass",
            "SUSPECTED BROAD ENVIRONMENT / HARNESS FAILURE",
            "an environment fix, never a code edit",
            "acceptance check runs and passes",
        ),
        absent=("DISAGREE",),
        evidence=(
            "tmp_cleaner, 3d496aca (2026-08-28): macOS's /tmp reaper gutted the "
            "workspace .venv, 15 unrunnable checks were read as 15 regressions, "
            "diagnosis re-certified the code round after round, and the only "
            "self-heal was quarantining legitimate tests (about 225 cycles)."
        ),
    ),
    EarnedRule(
        rule="recent issues: a diagnosis's fix says what became of it",
        source=_RECENT,
        anchors=(
            "NOT APPLIED — no edit followed it",
            "APPLIED — an edit followed it",
            "attempted — the edit did not land",
            "its goal has since been completed",
            "what became of it was not recorded",
            "It is a proposal, not a description of the program as it is",
        ),
        evidence=_FIX_LIST_14_2,
    ),
    EarnedRule(
        rule="recent issues: each entry says what it is",
        source=_RECENT,
        anchors=(
            "Play-test of",
            "observed: ",
            "PROPOSED the following",
            "did not land",
            "Note (",
        ),
        evidence=_FIX_LIST_14_2,
    ),
    # ── escalation and deep search ──
    EarnedRule(
        rule="escalate work instruction: read-only, the fix is concluded deferred",
        source=Prompt("escalate/work_instruction"),
        anchors=("read-only", "deferred"),
        absent=("write a file", "applied change"),
        evidence=_ESCALATE_LOOP,
    ),
    EarnedRule(
        rule="escalate conclude: no applied change to report",
        source=Prompt("escalate/conclude"),
        absent=("write a file", "applied change"),
        evidence=_ESCALATE_LOOP,
    ),
    EarnedRule(
        rule="escalation persona: offers no write",
        source=Prompt("personas/escalation"),
        absent=("write a file", "applied change"),
        evidence=_ESCALATE_LOOP,
    ),
    EarnedRule(
        rule="escalation seed persona: offers no write",
        source=Prompt("personas/escalation_seed"),
        absent=("write a file", "applied change"),
        evidence=_ESCALATE_LOOP,
    ),
    EarnedRule(
        rule="menu rejection note: nothing was done",
        source=Built(
            "the runtime's menu rejection note",
            lambda: _menu_rejection_note(
                None, {}, '{"choice": "write_file"}', 1, retry=False
            ),
        ),
        anchors=("nothing was done",),
        evidence=(
            "tier_20261204-233840, 74e1b597 (2026-12-05): with no such note, "
            "escalate's conclude read its own rejected action as executed and "
            "reported a fix that had been rejected four times."
        ),
    ),
    EarnedRule(
        rule="escalation proposal: nothing was written, the file is unchanged",
        source=Built("the escalation proposal's note", _escalation_proposal_note),
        anchors=("Nothing was written", "unchanged"),
        evidence=(
            "tier_20261204-233840, 74e1b597 (2026-12-05): the proposal's note was "
            "a log line only, so the model heard the runtime's \"accepted and "
            'executed", read its proposal as applied and concluded "resolved".'
        ),
    ),
    EarnedRule(
        rule="deep_search persona: the project's inventions are not on the web",
        source=Prompt("personas/deep_search"),
        anchors=("do NOT exist on the web", "generalize to the underlying engineering"),
        evidence=_FICTION,
    ),
    EarnedRule(
        rule="deep_search seed persona: the project's inventions are not on the web",
        source=Prompt("personas/deep_search_seed"),
        anchors=("do NOT exist on the web", "generalize to the underlying engineering"),
        evidence=_FICTION,
    ),
    # ── play-tests, the gate, the report ──
    EarnedRule(
        rule="evaluator: judge only the capability the objective names",
        source=Prompt("interact/evaluate_rules"),
        anchors=("Judge ONLY the capability the objective names", "Never require"),
        evidence=(
            "the quit goal, e695d849 (2026-08-07): its first session failed with "
            "'no core gameplay was accomplished', a progress standard nothing in "
            "the rules asked for."
        ),
    ),
    EarnedRule(
        rule="evaluator: a goal with a pass description passes only on all of it",
        source=Prompt("interact/evaluate_rules"),
        anchors=("PASS DESCRIPTION", "is a reason for `goal_met: false`"),
        evidence=(
            "two runs (the operator's brief, 2026-12-19; the potion and the "
            "boss are in tier_20261215-113115's artifact, A/B smoke of "
            "2026-12-15): one-line goals passed on their narrowest reading, "
            "'Healing items can be used mid-combat' on `use kelp_potion`, an "
            "internal id, while the game refused every item name it printed, "
            "and 'Boss has two phases' on 'enters phase two!' while the phase "
            "changed nothing."
        ),
    ),
    EarnedRule(
        rule="survey evaluator: a goal with a pass description is confirmed only on all of it",
        source=Prompt("survey/evaluate_rules"),
        anchors=("PASS DESCRIPTION", "makes the goal `not_exercised`"),
        evidence=(
            "muse-glimmer-30b on the rig, tier_20261215-113115 (2026-12-15): one-line "
            "goals passed on their narrowest reading (a healing item usable only by "
            "an internal id, a boss phase that changed nothing); the survey judges "
            "many goals from one session and must hold each to its description."
        ),
    ),
    EarnedRule(
        rule="survey charter: a pass description's every part is a step on the route",
        source=Prompt("survey/charter"),
        anchors=("PASS DESCRIPTION", "drop none"),
        evidence=(
            "the same run: a play session that never did what a goal's description "
            "names cannot show it (the 2026-12-19 muse arm failed two goals on "
            "sessions that never reached the state their descriptions required)."
        ),
    ),
    EarnedRule(
        rule="charter: a pass description's every part becomes a step and a criterion",
        source=Prompt("interact/charter_function"),
        anchors=("PASS DESCRIPTION", "drop none"),
        evidence=(
            "the operator's brief of 2026-12-19: 'User can talk to NPCs and "
            "receive dialogue' passed when the first line and the options "
            "appeared, no option chosen, and a chosen option only answers on "
            "the next `talk`; a dropped weapon stayed equipped after a pass "
            "that dropped an unequipped sword."
        ),
    ),
    EarnedRule(
        rule="pass description: the program's own names, the state after, what is no longer possible",
        source=Prompt("goals/pass_description"),
        anchors=("never an internal id", "what must NOT be possible afterwards"),
        evidence=(
            "the operator's brief of 2026-12-19 and tier_20261215-113115's "
            "artifact: 'Healing items can be used mid-combat' passed on `use "
            "kelp_potion`, an internal id, while the game refused every item "
            "name it printed; DeepSeek-V4.1-Flash-1214's flee goal passed "
            "while a flee let the player take what every monster guards. The "
            "text is the one the design derivation, the directive planner and "
            "polish triage all read."
        ),
    ),
    EarnedRule(
        rule="consumer persona: read the note and the shipped documentation first",
        source=Prompt("personas/consumer"),
        anchors=("the documentation that shipped", "in your charter"),
        evidence=(
            "qwen3.8's open polish arm, tier_20261220-225153 (2026-12-21/22): "
            "none of 190 consumer turns carried the README, every "
            "discoverability complaint was judged against no manual, and the "
            "game came to print its combat commands on every combat turn; the "
            "operator, 2026-12-22: 'The desire for the challenge is hard to "
            "see emulated in averages.'"
        ),
    ),
    EarnedRule(
        rule="polish questionnaire: ask about the product as a whole",
        source=Prompt("polish_gate/write_brief"),
        anchors=("hung together as", "overly repetitive or distracting"),
        evidence=(
            "the operator, 2026-12-22, from qwen3.8's open polish arm "
            "(tier_20261220-225153): the questionnaires asked only about the "
            "domain's parts, while the game came to repeat its command list "
            "on every combat turn and its location, exits and actions after "
            "every action."
        ),
    ),
    EarnedRule(
        rule="polish triage: a discoverability complaint is checked against the docs first",
        source=Prompt("polish_gate/triage"),
        anchors=(
            "Before you write a program-behaviour goal",
            "Prefer one pointer to instructions repeated",
            "in the product's own voice",
        ),
        evidence=(
            "qwen3.8's open polish arm, tier_20261220-225153 (2026-12-21/22): "
            "every remedy was program behaviour, and the game came to print "
            "'In combat you can: attack Grave Rat, guard, use Bitter Tonic, "
            "flee.' on every combat turn while its README and `help` already "
            "listed the commands; the operator's ruling of 2026-12-22."
        ),
    ),
    EarnedRule(
        rule="design pass: a check that pins a complaint loses; read the authored tests",
        source=Prompt("replan/resolve_contention"),
        anchors=(
            "pins what a user complained about",
            "a test can assert the defect its goal was filed about",
        ),
        evidence=(
            "qwen3.8's open polish arm, tier_20261220-225153 (2026-12-22): goal "
            "71's authored test asserted the defect a person had complained "
            "about ('An unsuccessful ask must not classify the miss or steer "
            "the player'), and its bounce with goal 92 ran for hours before a "
            "hand rescue retired 71's checks."
        ),
    ),
    EarnedRule(
        rule="polish triage: a functional finding's pass description is grounded in the session",
        source=Prompt("polish_gate/triage"),
        anchors=("ALSO CARRIES A PASS DESCRIPTION", "Ground it in that session"),
        evidence=(
            "the operator, 2026-12-19: 'extending the descriptions to the "
            "other consumers with appropriate context provided, like the "
            "consumer session'; and the qwen3.8 polish campaign "
            "(2026-08-22..26, agent/goal_factory.py's docstring): 8 of 15 "
            "polish goals closed on an LLM verdict alone, and every goal the "
            "next consumer entry re-reported came from those eight."
        ),
    ),
    EarnedRule(
        rule="directive planner: each capability carries a pass description, a person's block split among them",
        source=Prompt("replan/decompose_directive"),
        anchors=("`pass_criteria`", "Every part of the block goes to at least one"),
        evidence=(
            "the operator, 2026-12-19: 'extending the descriptions to the "
            "other consumers with appropriate context provided, like the "
            "consumer session'. A polish finding routed to design reaches "
            "goals only through this planner; before, its capabilities were "
            "headlines, and headline-only goals passed on their narrowest "
            "reading (the evaluator row's evidence above)."
        ),
    ),
    EarnedRule(
        rule="gate evaluation: a thing that seems off is reported, never waved through",
        source=Prompt("interact/evaluate_rules"),
        anchors=("it is NOT okay",),
        evidence=(
            "gpt-oss parallel run, 330d798c (2026-06-12): the CoT audit found "
            "cross-wired dialogue and no-op effects noticed in thinking and "
            "never reported."
        ),
    ),
    EarnedRule(
        rule="survey evaluation: a thing that seems off is reported, never waved through",
        source=Prompt("survey/evaluate_rules"),
        anchors=("it is NOT okay",),
        evidence=(
            "gpt-oss parallel run, 330d798c (2026-06-12): the CoT audit found "
            "cross-wired dialogue and no-op effects noticed in thinking and "
            "never reported."
        ),
    ),
    EarnedRule(
        rule="survey charter: the route reaches the end of the program",
        source=Prompt("survey/charter"),
        anchors=("reaches the END of the", "a goal that fits later is tested later"),
        evidence=(
            "the live runs behind the survey (operator, 2026-12-19): the cycle "
            "cap parked the one-by-one sweep before the end game was ever tested."
        ),
    ),
    EarnedRule(
        rule="close question: a program exit is not the model's close reason",
        source=Built(
            "the close question after a program exit", _close_question_after_an_exit
        ),
        anchors=("The program run ended",),
        absent=("stated reason",),
        evidence=(
            "the first exited-path firing, 0717b5aa (2026-08-09): the question "
            "told a model that had just typed `attack` 'Your stated reason for "
            "closing was: \"attack\"', and opened 'You chose to close this "
            "session'."
        ),
    ),
    EarnedRule(
        rule="play-test: apply_patch changed nothing, the tester reports",
        source=Built("the apply_patch refusal in a play-test", _apply_patch_refusal),
        anchors=("the file was NOT changed",),
        evidence=(
            "the fsspec/astropy testers, 91119d5b (2026-07-03): they burned turns "
            "'patching' with apply_patch, a no-op in the container, then "
            "reported the unchanged file as a failure."
        ),
    ),
    EarnedRule(
        rule="last turn: the output is the model's own command's",
        source=_LAST_TURN,
        anchors=("Output of your command",),
        evidence=(
            "e39 (format_last_turn's docstring) and de53bdd0 (2026-06-19): "
            "unframed, the model read its command's output as ambient context "
            "and re-issued the command (46-79% re-requests)."
        ),
    ),
    EarnedRule(
        rule="last turn: no ReAct finality",
        source=_LAST_TURN,
        anchors=("(end of output)",),
        absent=("Observation", "(End of observation.)", "` ran"),
        evidence=(
            "canary v2, de53bdd0 (2026-06-19): the 'Observation ... ran / (End of "
            "observation.)' framing made the model close sessions without "
            "verifying; corewars ran the simulator 0 times and claimed a win "
            "(0/7 vs 1/8)."
        ),
    ),
    EarnedRule(
        rule="unflushed state note: the fix is the declaration",
        source=Built("the transient flush's contamination note", _unflushed_state_note),
        anchors=("The fix is the DECLARATION, not the program",),
        evidence=(
            "hy3, c261d8aa (2026-07-30): the flush matched nothing 22/22 times, "
            "20 of 22 reports resumed a save, and a diagnostician spent 3 goal "
            "attempts and a 10-turn session concluding the code was fine."
        ),
    ),
    EarnedRule(
        rule="quality gate: a lost UX assessment is NOT judged, not a clean session",
        source=Built("the lost UX assessment's note", _lost_ux_assessment_note),
        anchors=("NOT judged",),
        evidence=(
            "tier_20260924 (FIX_LIST §6.2), 30a4c357 (2026-11-22): an assessment "
            "turn refused at the window dropped out of the gate's summary, and "
            "the verdict was formed without its UX half with nothing saying so."
        ),
    ),
    EarnedRule(
        rule="dependency gate: a test-only import is named as the dev group",
        source=Built(
            "the dependency gate's failure reason", _dev_dependency_gate_reason
        ),
        anchors=("dev group",),
        evidence=(
            "deepseek-v4-flash completion run, 86fa61b5 (2026-08-23): a "
            "quarantined test's `import pytest` was filed as `uv add pytest`, "
            "and a text adventure shipped hard-requiring pytest at install time."
        ),
    ),
    # ── the corpus curator ──
    EarnedRule(
        rule="paper review: a derived value is data",
        source=Prompt("curator/review_paper"),
        anchors=("A DERIVED value is still a value",),
        evidence=(
            "39a3ef63 (2026-09-05): 875 of muse's 1,283 corpus_fit denials "
            "(qwen3-next: 122 of 139) named an in-scope technique in the "
            "curator's own summary; peak and composition tables were denied for "
            "not printing the spectrum."
        ),
    ),
    EarnedRule(
        rule="data review: a derived value is data",
        source=Prompt("curator/review_data"),
        anchors=("A DERIVED value is still a value",),
        evidence=(
            "39a3ef63 (2026-09-05), carried into charter mode by 3db4249c "
            "(2026-10-10): 875 of muse's 1,283 corpus_fit denials named an "
            "in-scope technique in the curator's own summary."
        ),
    ),
    EarnedRule(
        rule="pack window preface: pack only this part's values",
        source=Built(
            "the pack window preface",
            lambda: _PACK_PREFACE.format(n=2, total=4, sections=1, heading="Methods"),
        ),
        anchors=("Pack ONLY values stated in THIS part",),
        evidence=(
            "four-arm A/B, 5061bedc (2026-09-04): the softened preface lost "
            "grounded values (289 -> 66, 403 -> 263) and passed fewer windows."
        ),
    ),
]


@pytest.mark.parametrize("row", RULES, ids=[r.rule for r in RULES])
def test_an_earned_rule_keeps_its_wording(row: EarnedRule) -> None:
    assert row.anchors or row.absent, f"{row.rule}: a row must name its wording"
    assert row.evidence.strip(), f"{row.rule}: a row must name its evidence"
    warn_if_earned_rule_gone(
        row.source.text(),
        where=row.source.where,
        rule=row.rule,
        evidence=row.evidence,
        anchors=row.anchors,
        absent=row.absent,
    )


def test_every_rule_is_named_once() -> None:
    names = [r.rule for r in RULES]
    assert len(names) == len(set(names)), "two rows share a rule name"
