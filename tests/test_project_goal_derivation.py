"""Greenfield functional-goal derivation — action_derive_project_goals.

The contract pinned here is COVERAGE: the objective's own scope decides how
many functional goals exist, and the framework does not put a thumb on that
scale — not in the prompt, and not by capping what comes back.

Incident (2026-07-25). The derivation prompt asked for "4-7 functional
goals". Across ten greenfield runs on seven model families the counts came
back 8/8/8/8/9/9/9/10/10 — models sat at or above the stated ceiling, and
the band compressed goal counts into a near-constant unrelated to any
objective's real scope. It was the one confirmed place the framework was
dictating mission shape: the architecture prompt was investigated and
CLEARED on all three plausible charges (filenames, granularity, and
downstream reconcile — dev/anchor_probe.py, dev/granularity_probe.py,
dev/gate_normalization_probe.py), which left this inline f-string as the
real anchor.

These tests pin the CLASS, not the wording: any numeric goal-count band
reintroduced into the prompt fails the first test, whatever phrasing carries
it, and any downstream cap fails the second.

Pass descriptions (operator, 2026-12-19). Each goal in the reply is an
object: a headline (the expected behaviour) and a pass description (what a
session must show for the goal to count as passed, read from the plan). The
reply used to be a list of one-line strings, and play-tests passed on the
headline's narrowest reading. The tests below pin that both fields reach the
goal, that a headline without a pass description still makes one, that the
old bare-string shape is refused, and that the prompt's own example is a
reply the reader takes.
"""

from __future__ import annotations

import json
import re

import pytest

from agent.actions.mission_actions import (
    _GOAL_HEADLINE_KEY as HEADLINE,
    _GOAL_PASS_KEY as PASS,
    _GOALS_KEY as GOALS,
    action_derive_project_goals,
)
from agent.effects.mock import MockEffects
from agent.models import FlowMeta, StepInput
from agent.persistence.models import (
    ArchitectureState,
    MissionConfig,
    MissionState,
    ModuleSpec,
)

# "4-7 goals", "produce 5 to 9 functional goals", "3–6 goals" ...
COUNT_BAND = re.compile(
    r"\b\d+\s*(?:-|–|to)\s*\d+\s+(?:functional\s+)?goals\b", re.IGNORECASE
)
# "produce 6 functional goals", "return 5 goals"
FIXED_COUNT = re.compile(
    r"\b(?:produce|return|give|write|list)\s+\d+\s+(?:functional\s+)?goals\b",
    re.IGNORECASE,
)


class _CapturingEffects(MockEffects):
    """MockEffects that keeps the FIRST prompt it is handed.

    Pass 2 (functional goals) is the first inference this action fires; the
    content-brief pass only runs when the architecture declares data_shapes,
    which these missions deliberately do not.
    """

    def __init__(self, *a, **kw) -> None:
        super().__init__(*a, **kw)
        self.first_prompt: str | None = None

    async def run_inference(self, prompt, config_overrides=None):
        if self.first_prompt is None:
            self.first_prompt = prompt
        return await super().run_inference(prompt, config_overrides)


def _mission(
    objective: str = "Build a thing that does several things.",
) -> MissionState:
    return MissionState(
        objective=objective,
        status="active",
        config=MissionConfig(working_directory="/tmp/x"),
        architecture=ArchitectureState(
            run_command="python main.py",
            creation_order=["models.py", "main.py"],
            modules=[
                ModuleSpec(file="models.py", responsibility="data"),
                ModuleSpec(file="main.py", responsibility="entry"),
            ],
        ),
    )


def _si(mission: MissionState, effects) -> StepInput:
    return StepInput(
        context={"mission": mission, "architecture": mission.architecture},
        params={},
        effects=effects,
        meta=FlowMeta(flow_name="design_and_plan", step_id="derive_goals"),
    )


@pytest.mark.asyncio
async def test_derivation_prompt_does_not_dictate_a_goal_count():
    mission = _mission()
    fx = _CapturingEffects(mission=mission)
    await action_derive_project_goals(_si(mission, fx))

    prompt = fx.first_prompt or ""
    assert prompt, "expected the functional-goal derivation to fire an inference"

    band = COUNT_BAND.search(prompt)
    assert band is None, (
        f"derivation prompt reintroduced a goal-count band: {band.group(0)!r}. "
        "The objective's scope decides the count — see this module's docstring."
    )
    fixed = FIXED_COUNT.search(prompt)
    assert (
        fixed is None
    ), f"derivation prompt reintroduced a fixed goal count: {fixed.group(0)!r}."


@pytest.mark.asyncio
async def test_every_derived_goal_is_recorded_however_many_come_back():
    """A wide objective must not be silently trimmed.

    The prompt is only half the contract — a cap applied to the parsed list
    would re-impose a shape ceiling without any prompt text to show for it.
    """
    descriptions = [f"User can perform capability {i}" for i in range(12)]
    reply = [
        {HEADLINE: d, PASS: f"The session shows capability {i} working."}
        for i, d in enumerate(descriptions)
    ]
    mission = _mission()
    fx = _CapturingEffects(mission=mission, inference_responses=[_reply(reply)])

    await action_derive_project_goals(_si(mission, fx))

    functional = [g.description for g in mission.goals if g.type == "functional"]
    for desc in descriptions:
        assert desc in functional, f"derived goal dropped: {desc!r}"


# ══════════════════════════════════════════════════════════════════════
# Headline + pass description per goal
# ══════════════════════════════════════════════════════════════════════


def _reply(entries) -> str:
    """The derivation's reply: the goal entries under their key, fenced."""
    return "```json\n" + json.dumps({GOALS: entries}) + "\n```"


def _design_goals(mission: MissionState) -> list:
    """The goals Pass 2 made (the synthetic startup goal is Pass 3's)."""
    return [
        g
        for g in mission.goals
        if g.type == "functional" and g.interaction_mode != "deterministic"
    ]


async def _derive(entries) -> MissionState:
    mission = _mission()
    fx = _CapturingEffects(mission=mission, inference_responses=[_reply(entries)])
    await action_derive_project_goals(_si(mission, fx))
    return mission


@pytest.mark.asyncio
async def test_each_goal_takes_its_headline_and_its_pass_description():
    reply = [
        {HEADLINE: "Player can flee from combat", PASS: "flee criteria"},
        {HEADLINE: "Player can drop an item", PASS: "drop criteria"},
    ]
    goals = _design_goals(await _derive(reply))
    assert [(g.description, g.pass_criteria) for g in goals] == [
        ("Player can flee from combat", "flee criteria"),
        ("Player can drop an item", "drop criteria"),
    ]
    assert all(g.origin == "design" for g in goals)


@pytest.mark.asyncio
async def test_a_headline_without_a_pass_description_still_makes_a_goal():
    goals = _design_goals(await _derive([{HEADLINE: "Player can look around"}]))
    assert [(g.description, g.pass_criteria) for g in goals] == [
        ("Player can look around", "")
    ]


@pytest.mark.asyncio
async def test_a_pass_description_written_as_a_list_is_kept_line_by_line():
    reply = [{HEADLINE: "Player can drop an item", PASS: ["first part", "second"]}]
    goals = _design_goals(await _derive(reply))
    assert [g.pass_criteria for g in goals] == ["first part\nsecond"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "entry",
    [
        "Player can flee from combat",  # the old shape: a bare headline
        {PASS: "criteria with no headline"},
        {HEADLINE: "   ", PASS: "blank headline"},
        {HEADLINE: "Player can flee", PASS: {"not": "a string"}},
    ],
)
async def test_an_entry_that_is_not_a_goal_object_is_refused_loudly(entry, caplog):
    """No fallback to the old shape: a bare string would hand the play-test
    a headline to pass on its narrowest reading. The entry is refused with a
    warning, as an unparseable reply is; the well-formed entry beside it
    still makes its goal."""
    good = {HEADLINE: "Player can drop an item", PASS: "drop criteria"}
    with caplog.at_level("WARNING", logger="agent.actions.mission_actions"):
        goals = _design_goals(await _derive([entry, good]))
    assert [g.description for g in goals] == ["Player can drop an item"]
    assert any(
        r.levelname == "WARNING" and repr(entry)[:40] in r.getMessage()
        for r in caplog.records
    ), "a refused entry must be logged"


@pytest.mark.asyncio
async def test_the_prompts_correct_example_is_a_reply_the_reader_takes():
    """The ✅ example is the first fenced json in the prompt. Fed back as the
    reply, every entry must become a goal with its pass description — so the
    example the model copies and the fields the reader takes cannot drift
    apart."""
    mission = _mission()
    fx = _CapturingEffects(mission=mission)
    await action_derive_project_goals(_si(mission, fx))
    prompt = fx.first_prompt or ""
    start = prompt.index("```json\n") + len("```json\n")
    example = json.loads(prompt[start : prompt.index("\n```", start)])[GOALS]

    goals = _design_goals(await _derive(example))
    assert [g.description for g in goals] == [e[HEADLINE] for e in example]
    assert [g.pass_criteria for g in goals] == [e[PASS] for e in example]
    assert all(g.pass_criteria for g in goals)


@pytest.mark.asyncio
async def test_the_prompt_states_the_rules_every_pass_description_writer_shares():
    """What a pass description is lives in one text (prompts/goals/
    pass_description.yaml) that the directive planner and polish triage read
    too; the derivation takes it from there, drawn from the plan, so a
    second inline copy cannot drift from theirs."""
    from agent.goal_factory import pass_description_rules

    mission = _mission()
    fx = _CapturingEffects(mission=mission)
    await action_derive_project_goals(_si(mission, fx))
    shared = pass_description_rules(
        basis="the architectural plan above and the mission objective",
        source="the plan",
    )
    assert shared in (fx.first_prompt or "")


@pytest.mark.asyncio
async def test_the_prompt_carries_each_files_specification():
    """The pass description is read 'according to the architectural plan':
    every structural goal's specification reaches the prompt whole."""
    spec = "Combat loop. FLEE ends combat; the monster keeps guarding its room."
    mission = _mission()
    mission.architecture.modules[0].responsibility = spec
    fx = _CapturingEffects(mission=mission)
    await action_derive_project_goals(_si(mission, fx))
    assert spec in (fx.first_prompt or "")


# ══════════════════════════════════════════════════════════════════════
# Content briefs survive the module/data-shape dedup
# ══════════════════════════════════════════════════════════════════════
#
# THE BUG THIS PINS (gpt-oss tier arm, 2026-08-15). An architecture may
# declare the same path in BOTH `modules` and `data_shapes` — gpt-oss did,
# for `game/data/world_data.yaml`. The dedup skipped the data-shape record
# entirely, so pass 1b never briefed the file, and because
# `render_data_files` reads briefs out of GOAL DESCRIPTIONS, the structural
# walk received no creative requirement at all. It wrote a 2-room stub
# against an objective asking for eight interconnected rooms; the sweep then
# spent two hours making command mechanics pass against that stub and the
# blind judge found five items literally named "Placeholder S/W/O/R/D".
# Dedup must bound GOALS, never briefs.


class _BriefEffects(MockEffects):
    """Keeps the prompts of the content-brief pass; each call gets a functional
    goal (pass 2 is not under test here)."""

    def __init__(self, *a, **kw) -> None:
        goal = json.dumps({GOALS: [{"headline": "A room is shown"}]})
        super().__init__(*a, inference_responses=[goal, goal], **kw)
        self.briefed_paths: list[str] = []

    async def run_inference(self, prompt, config_overrides=None):
        if "CONTENT BRIEF" in prompt:
            self.briefed_paths.append(prompt)
            return await super().run_inference(prompt, config_overrides)
        return await super().run_inference(prompt, config_overrides)


def _mission_with_data_shape(also_a_module: bool) -> MissionState:
    """The world file as a data_shape, optionally ALSO declared a module."""
    from agent.persistence.models import DataShapeContract

    modules = [ModuleSpec(file="game/engine.py", responsibility="engine")]
    if also_a_module:
        modules.append(
            ModuleSpec(file="game/data/world_data.yaml", responsibility="world data")
        )
    return MissionState(
        objective="Build a game with at least eight interconnected rooms.",
        status="active",
        config=MissionConfig(working_directory="/tmp/x"),
        architecture=ArchitectureState(
            run_command="python -m game.main",
            creation_order=["game/engine.py", "game/data/world_data.yaml"],
            modules=modules,
            data_shapes=[
                DataShapeContract(
                    file="game/data/world_data.yaml",
                    consumed_by="game/world.py",
                    structure="rooms: list of {id, name}",
                )
            ],
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("also_a_module", [False, True])
async def test_data_file_is_briefed_even_when_also_declared_a_module(also_a_module):
    """The brief pass must SEE the file in both architectures."""
    mission = _mission_with_data_shape(also_a_module)
    fx = _BriefEffects()
    await action_derive_project_goals(_si(mission, fx))

    assert fx.briefed_paths, (
        "no content-brief inference fired — the data file was dropped from "
        "data_file_goals (dedup swallowed the brief, not just the goal)"
    )
    assert "game/data/world_data.yaml" in fx.briefed_paths[0]


@pytest.mark.asyncio
async def test_the_brief_prompt_names_no_amount_of_its_own():
    """Its example asked for "at least 6 rooms" where the objective asked for
    eight. An amount the task can contradict becomes the model's goal, so the
    only amounts in the prompt are the objective's and the design's."""
    mission = _mission_with_data_shape(also_a_module=False)
    fx = _BriefEffects()
    await action_derive_project_goals(_si(mission, fx))
    (prompt,) = fx.briefed_paths
    ours = prompt.split("For each data file", 1)[1]
    assert not [w for w in ours.split() if any(c.isdigit() for c in w)], ours


@pytest.mark.asyncio
async def test_dedup_still_yields_exactly_one_goal_for_the_shared_path():
    """Fixing the brief must not reintroduce the duplicate goal."""
    mission = _mission_with_data_shape(also_a_module=True)
    await action_derive_project_goals(_si(mission, _BriefEffects()))

    structural = [g for g in mission.goals if g.type == "structural"]
    owning = [
        g for g in structural if "game/data/world_data.yaml" in g.associated_files
    ]
    assert len(owning) == 1, f"expected one goal for the world file, got {len(owning)}"
