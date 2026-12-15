"""agent/actions/pipeline_actions.py: the evaluator's verdict and the
declared-dependencies action. (The dependency claim's manifest repair,
`_declare_dependencies`, is tested in tests/test_dependency_claim.py.)
"""

from __future__ import annotations

import pytest

# ── the evaluator's verdict (interact's parse_evaluation step) ────────

#: (case, the evaluator's reply, the result the action publishes). The
#: resolver after this step reads `goal_met` from it for every interact goal;
#: a reply missing a required field or carrying no JSON must not parse.
VERDICTS = [
    ("fenced", '```json\n{"goal_met": true, "headline": "it saves"}\n```',
     {"parsed": True, "goal_met": True, "headline": "it saves"}),
    ("missing_headline", '{"goal_met": false}',
     {"parsed": False, "missing_fields": ["headline"]}),
    ("prose", "The goal looks met to me.", {"parsed": False}),
    ("not_an_object", "[1, 2]", {"parsed": False}),
    ("empty", "", {"parsed": False}),
]  # fmt: skip


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply, result", [v[1:] for v in VERDICTS], ids=[v[0] for v in VERDICTS]
)
async def test_the_evaluators_verdict_is_published_only_when_whole(reply, result):
    """It ran in no test (2026-12-13 audit)."""
    from agent.actions.pipeline_actions import action_parse_inference_json
    from agent.models import FlowMeta, StepInput

    out = await action_parse_inference_json(
        StepInput(
            context={"inference_response": reply},
            params={"required_fields": ["goal_met", "headline"]},
            meta=FlowMeta(flow_name="interact", step_id="parse_evaluation"),
        )
    )
    assert out.result == result
    published = {k: v for k, v in result.items() if k != "parsed"}
    assert out.context_updates == (published if result["parsed"] else {})


# ── the declared-dependencies action: one note per distinct finding ───


@pytest.mark.asyncio
async def test_the_dependency_claim_notes_each_distinct_finding_once():
    """The action repairs the manifest and pushes one note per distinct set of
    missing imports, known by the note's typed `undeclared_imports`: a re-run
    of project_ops with the same finding adds nothing, and a later finding the
    action cannot repair (the dependencies key it wrote now exists) is noted
    too. One note per mission left that later finding only in the log (owner,
    2026-12-14: "B is the right logging shape")."""
    from agent.actions.pipeline_actions import action_check_declared_dependencies
    from agent.effects.mock import MockEffects
    from agent.models import FlowMeta, StepInput
    from agent.persistence.models import MissionConfig, MissionState

    mission = MissionState(objective="t", config=MissionConfig(working_directory="/w"))
    fx = MockEffects(
        files={
            "pyproject.toml": '[project]\nname = "g"\nversion = "0.1.0"\n',
            "main.py": "import yaml\n",
        },
        mission=mission,
    )

    async def check():
        manifest = {p: "" for p in ("pyproject.toml", "main.py")}
        return await action_check_declared_dependencies(
            StepInput(
                context={"project_manifest": manifest, "mission": mission},
                meta=FlowMeta(flow_name="project_ops", step_id="dep_claim"),
                effects=fx,
            )
        )

    out = await check()
    assert out.context_updates["undeclared_dependencies"] == ["yaml"]
    assert '"PyYAML",' in (await fx.read_file("pyproject.toml")).content
    assert [n.undeclared_imports for n in mission.notes] == [["yaml"]]

    # a later import the manifest (now holding a dependencies key) cannot take,
    # checked twice: the second run finds the same set and adds nothing
    await fx.write_file("main.py", "import yaml\nimport requests\n")
    for _ in range(2):
        out = await check()
        assert out.context_updates["undeclared_dependencies"] == ["requests"]
    assert [n.undeclared_imports for n in mission.notes] == [["yaml"], ["requests"]]
    assert mission.notes[-1].content == out.observations

    # a new import makes a new set, so a new finding
    await fx.write_file("main.py", "import yaml\nimport requests\nimport numpy\n")
    out = await check()
    assert [n.undeclared_imports for n in mission.notes] == [
        ["yaml"],
        ["requests"],
        ["numpy", "requests"],
    ]
    assert {t for n in mission.notes for t in n.tags} == {"dependency_claim"}
