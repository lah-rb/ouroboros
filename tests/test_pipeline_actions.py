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


# ── the declared-dependencies action: one note per mission ────────────


@pytest.mark.asyncio
async def test_the_dependency_claim_declares_and_notes_once_per_mission():
    """The action repairs the manifest and pushes at most ONE note per
    mission, so a re-run of project_ops cannot spam the record. The note it
    wrote is recognised by its tag: the check read the note's words ("dependency
    claim unverified"), so a REPAIRED note never counted and a later run wrote
    a second note (2026-12-13 audit). The action ran in no test."""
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
    assert [n.tags for n in mission.notes] == [["dependency_claim"]]

    # a later import the manifest (now holding a dependencies key) cannot take
    await fx.write_file("main.py", "import yaml\nimport requests\n")
    out = await check()
    assert out.context_updates["undeclared_dependencies"] == ["requests"]
    assert len(mission.notes) == 1, "one note per mission"
