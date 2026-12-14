"""Exemplars flow into per-file creation prompts, not just the gate.

Live failure (qwen serial leg, June 11): per-file prompts rendered only
the structure prose ("npcs: {id: NPC}"), so models.py invented an
'initial_dialogue_node' field, loader.py faithfully validated the
invention, and the data file followed the exemplar — two authorities,
one boot failure, and a 30+ cycle repair loop that could never see the
undeclared field. The exemplar must reach every author the shape
checker will later judge.
"""

from __future__ import annotations

import json

from agent.persistence.models import (
    ArchitectureState,
    DataShapeContract,
    MissionConfig,
    MissionState,
)
from agent.projections import project_file_context
from agent.renderers import render_data_contracts

_EXAMPLE = json.dumps(
    {
        "decks": [
            {
                "name": "starter",
                "cards": [{"front": "2+2", "back": "4", "choices": []}],
            }
        ]
    }
)


def _shape() -> DataShapeContract:
    return DataShapeContract(
        file="decks.yaml",
        consumed_by="engine.py",
        structure="decks: list of {name, cards}",
        example=_EXAMPLE,
    )


def test_render_data_contracts_includes_exemplar():
    block = render_data_contracts(
        {
            "source": {
                "data_shapes": [
                    {
                        "file": "decks.yaml",
                        "consumed_by": "engine.py",
                        "structure": "decks: list of {name, cards}",
                        "example": _EXAMPLE,
                    }
                ],
                "state_shapes": [],
            }
        },
        namespaces={},
    )
    assert '"front": "2+2"' in block  # pretty-printed nested detail


def test_render_data_contracts_no_exemplar_degrades_quietly():
    block = render_data_contracts(
        {
            "source": {
                "data_shapes": [
                    {"file": "d.yaml", "consumed_by": "e.py", "structure": "x: list"}
                ],
                "state_shapes": [],
            }
        },
        namespaces={},
    )
    assert "x: list" in block
    assert "Exemplar" not in block


def test_file_context_projection_carries_example():
    mission = MissionState(
        objective="t",
        config=MissionConfig(working_directory="/tmp/nonexistent-x"),
        architecture=ArchitectureState(
            run_command="python main.py",
            creation_order=["engine.py", "decks.yaml"],
            data_shapes=[_shape()],
        ),
    )
    ctx = project_file_context(mission, {"target_file": "engine.py"})
    shapes = ctx.get("data_shapes", [])
    assert shapes and shapes[0]["example"] == _EXAMPLE
    # And the rendered block built from the projection shows it.
    block = render_data_contracts({"source": ctx}, namespaces={})
    assert '"front": "2+2"' in block


def test_contract_reaches_modules_the_consumer_imports_from():
    # models.py defines the classes loader.py maps the data into — it
    # co-owns the shape (the live inventor of the undeclared field).
    from agent.persistence.models import ModuleSpec

    mission = MissionState(
        objective="t",
        config=MissionConfig(working_directory="/tmp/nonexistent-x"),
        architecture=ArchitectureState(
            run_command="python main.py",
            creation_order=["models.py", "engine.py", "decks.yaml"],
            modules=[
                ModuleSpec(file="models.py", responsibility="data classes"),
                ModuleSpec(
                    file="engine.py",
                    responsibility="consumes decks.yaml",
                    # bare module name — the design turn writes either
                    # form; both must match models.py
                    imports_from={"models": ["Deck", "Card"]},
                ),
                ModuleSpec(file="cli.py", responsibility="frontend"),
            ],
            data_shapes=[_shape()],
        ),
    )
    ctx = project_file_context(mission, {"target_file": "models.py"})
    assert ctx.get("data_shapes"), "consumer-imported module must see the contract"
    assert ctx["data_shapes"][0]["example"] == _EXAMPLE
    # A module outside the consumer's import set stays unburdened.
    ctx_cli = project_file_context(mission, {"target_file": "cli.py"})
    assert not ctx_cli.get("data_shapes")


# ── The mission brief: objective, notes and canon for every author ─────
#
# tier_20261204-233840 (dev/TIER_EXAM_deepseek-v4.1-flash-flat90_2026-12-05.md
# §1–3): the per-file create prompt carried the module's responsibility and
# nothing of the objective, the architecture notes or the content canon, all
# of which the batch blueprint always carried.


def _brief_mission(**arch_kw) -> MissionState:
    from agent.persistence.models import GoalRecord, ModuleSpec

    return MissionState(
        objective="Build a study CLI with the commands add, quiz, stats and quit.",
        goals=[
            GoalRecord(description="Implement cli.py", associated_files=["cli.py"]),
            GoalRecord(description="User can add a card", type="functional"),
            GoalRecord(description="User can see stats", type="functional"),
            GoalRecord(description="  ", type="functional"),
        ],
        config=MissionConfig(working_directory="/tmp/nonexistent-x"),
        architecture=ArchitectureState(
            run_command="python cli.py",
            modules=[
                ModuleSpec(file="cli.py", responsibility="Command loop"),
                ModuleSpec(file="engine.py", responsibility="Reads decks.yaml"),
            ],
            **arch_kw,
        ),
    )


def test_file_context_projection_carries_the_mission_brief():
    shape = _shape()
    shape.content_brief = "A starter deck of capital cities."
    mission = _brief_mission(data_shapes=[shape], notes="Saves write atomically.")
    # cli.py does not consume decks.yaml: the contract stays filtered, the
    # canon is project-wide (any module may name the data's entities).
    ctx = project_file_context(mission, {"target_file": "cli.py"})
    assert ctx["objective"].startswith("Build a study CLI")
    assert ctx["capabilities"] == ["User can add a card", "User can see stats"]
    assert ctx["design_notes"] == "Saves write atomically."
    assert ctx["content_canon"] == [
        {
            "file": "decks.yaml",
            "consumed_by": "engine.py",
            "content_brief": "A starter deck of capital cities.",
        }
    ]
    assert not ctx["data_shapes"]


def test_the_objective_rides_even_without_an_architecture():
    mission = MissionState(
        objective="Write hello.py",
        config=MissionConfig(working_directory="/tmp/nonexistent-x"),
    )
    ctx = project_file_context(mission, {"target_file": "hello.py"})
    assert ctx["objective"] == "Write hello.py"
    assert ctx["design_notes"] == "" and ctx["content_canon"] == []


def test_render_objective_brief_whole_when_it_fits():
    from agent.renderers import render_objective_brief

    ctx = project_file_context(_brief_mission(), {"target_file": "cli.py"})
    out = render_objective_brief({"source": ctx}, {})
    assert out == "Build a study CLI with the commands add, quiz, stats and quit."
    assert render_objective_brief({"source": {}}, {}) == ""
    assert render_objective_brief({"source": None}, {}) == ""


def test_render_objective_brief_over_the_share_falls_back_never_cuts(monkeypatch):
    import agent.context_fit as cf
    from agent.renderers import render_objective_brief

    monkeypatch.setattr(cf, "_last_window", 200)  # share: ~153 chars
    long_objective = "Build a study CLI. " + "It must be pleasant. " * 20
    with_caps = {"objective": long_objective, "capabilities": ["User can add a card"]}
    out = render_objective_brief({"source": with_caps}, {})
    assert out.endswith("- User can add a card")
    assert "It must be pleasant" not in out
    # No capability list: the objective's line outline, still not a cut.
    out = render_objective_brief(
        {"source": {"objective": long_objective, "capabilities": []}}, {}
    )
    assert "1 lines." in out


def test_render_design_canon_notes_and_canon_whole_or_named(monkeypatch):
    import agent.context_fit as cf
    from agent.renderers import render_design_canon

    ctx = {
        "design_notes": "Saves write atomically.",
        "content_canon": [
            {
                "file": "decks.yaml",
                "consumed_by": "engine.py",
                "content_brief": "Capital cities.",
            }
        ],
    }
    out = render_design_canon({"source": ctx}, {})
    assert "Saves write atomically." in out
    assert "decks.yaml" in out and "engine.py" in out
    assert "Capital cities." in out
    assert render_design_canon({"source": {"design_notes": ""}}, {}) == ""

    monkeypatch.setattr(cf, "_last_window", 200)  # share: ~153 chars
    ctx["content_canon"][0]["content_brief"] = "y" * 400
    out = render_design_canon({"source": ctx}, {})
    assert "Saves write atomically." in out
    assert "y" * 400 not in out
    assert "decks.yaml" in out


def test_design_prompt_names_none_of_the_benchmarks_words():
    """The designer of tier_20261204-233840 listed the full verb set in its
    reasoning and wrote "validating against the supported verb set" into
    the blueprint. The design prompt asks for the list itself, in generic
    terms (sanitation doctrine: never the benchmark's domain); its wording
    is an earned rule in tests/test_earned_prompt_rules.py."""
    import pathlib
    import re

    text = (
        pathlib.Path(__file__).parent.parent
        / "prompts"
        / "design_and_plan"
        / "design_architecture.yaml"
    ).read_text()
    norm = re.sub(r"\s+", " ", text)
    for word in ("verb", "monster", "inventory"):
        assert word not in norm.lower(), word
