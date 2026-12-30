"""End-to-end integration tests for the create turn migration (Batch A).

Exercises the real compiled create flow and real templates. Covers:

  - Both generate_content and generate_tests are turn-based code shape
  - Shared-base DRY idiom preserved the correct per-step instruction
  - Code envelope renders with fence-with-path-comment protocol
  - End-to-end execution routes by turn outcome
"""

from __future__ import annotations

import pytest

from agent.effects.protocol import InferenceResult
from agent.loader import load_prompt_text
from agent.runtime import _execute_turn_inference, _resolve_turn_transition
from agent.turn_renderer import _BANNERS
from tests.conftest import ScriptedInferenceEffects

pytestmark = pytest.mark.usefixtures("real_schema_registry")

_CONTENT_INSTRUCTION = "create_file/generate_content_instruction"
_TESTS_INSTRUCTION = "create_file/generate_tests_instruction"


def _first_line(template_id: str) -> str:
    """A template's first line: which instruction a prompt carries."""
    return load_prompt_text(template_id).splitlines()[0]


# ──────────────────────────────────────────────────────────────────────
# Both steps are turn-based with shared shape
# ──────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("step_name", ["generate_content", "generate_tests"])
def test_step_is_turn_based(compiled_create_flow, step_name) -> None:
    step = compiled_create_flow.steps[step_name]
    assert step.turn is not None
    assert step.prompt_template is None
    assert step.turn.response_shape == "code"
    assert step.turn.response.language == "python"


def test_both_steps_share_section_structure_except_instruction(
    compiled_create_flow,
) -> None:
    """DRY idiom: only the instruction template differs between the two."""
    content_turn = compiled_create_flow.steps["generate_content"].turn
    tests_turn = compiled_create_flow.steps["generate_tests"].turn

    content_types = [s.type for s in content_turn.sections]
    tests_types = [s.type for s in tests_turn.sections]
    assert (
        content_types
        == tests_types
        == [
            "role",
            "problem",  # the project objective (2026-12-05)
            "problem",  # the task: this file's responsibility
            "target_entity",
            "dependencies",
            "context_files",  # the architecture spec
            "context_files",  # the design decisions (2026-12-05)
            "instruction",
            "envelope",
        ]
    )

    # Same templates for role/task/dependencies
    for idx in [0, 2, 4]:  # role, task, dependencies
        assert content_turn.sections[idx].template == tests_turn.sections[idx].template
    # Same refs for the objective, the architecture spec and the decisions
    for idx in [1, 5, 6]:
        assert content_turn.sections[idx].ref == tests_turn.sections[idx].ref

    # Instruction templates differ
    content_instr = content_turn.sections[7].template
    tests_instr = tests_turn.sections[7].template
    assert content_instr == "create_file/generate_content_instruction"
    assert tests_instr == "create_file/generate_tests_instruction"
    assert content_instr != tests_instr


def test_both_steps_transitions_and_config(compiled_create_flow) -> None:
    for step_name in ["generate_content", "generate_tests"]:
        turn = compiled_create_flow.steps[step_name].turn
        assert turn.transitions.default == "write_files"
        assert turn.transitions.no_answer == "failed"
        assert turn.config["temperature"] == "t*0.4"


# ──────────────────────────────────────────────────────────────────────
# Rendering with real templates
# ──────────────────────────────────────────────────────────────────────


def test_generate_content_renders_all_sections(
    compiled_create_flow, real_turn_renderer
) -> None:
    turn = compiled_create_flow.steps["generate_content"].turn
    prompt = real_turn_renderer.render(
        turn,
        namespaces={
            "input": {
                "flow_directive": "Build a TodoStore",
                "target_file_path": "engine.py",
            },
            "context": {
                "objective_brief": "A todo app.",
                "data_contract_block": "Todo: {id: int, title: str}",
                "file_excerpts": "### test_engine.py\n...",
                "architecture_spec": "## Architecture\nRepo pattern.",
            },
            "meta": {},
        },
    )

    assert prompt.startswith(_BANNERS[turn.response_shape])
    assert "---ACT AS---" in prompt
    assert "## Task" in prompt
    assert "Build a TodoStore" in prompt
    assert "## Target file\nengine.py" in prompt
    assert "Todo: {id: int, title: str}" in prompt
    assert "Repo pattern" in prompt
    assert _first_line(_CONTENT_INSTRUCTION) in prompt
    # Code envelope present with fence-with-path-comment
    assert "```python" in prompt
    assert "# === FILE:" in prompt


def test_generate_tests_uses_tests_instruction(
    compiled_create_flow, real_turn_renderer
) -> None:
    turn = compiled_create_flow.steps["generate_tests"].turn
    prompt = real_turn_renderer.render(
        turn,
        namespaces={
            "input": {
                "flow_directive": "Test the TodoStore",
                "target_file_path": "test_engine.py",
            },
            "context": {
                "objective_brief": "A todo app.",
                "data_contract_block": "TodoStore: add/remove",
                "file_excerpts": "### engine.py\nclass TodoStore: ...",
                "architecture_spec": "## Architecture",
            },
            "meta": {},
        },
    )
    # The tests-variant instruction, not the content one (read from each
    # template's own first line).
    assert _first_line(_TESTS_INSTRUCTION) in prompt
    assert _first_line(_CONTENT_INSTRUCTION) not in prompt


# ──────────────────────────────────────────────────────────────────────
# End-to-end runtime execution
# ──────────────────────────────────────────────────────────────────────


# The least a create's prompt needs: the file and the objective.
_FILE_CONTEXT = {"target_file": "engine.py", "objective": "A todo app."}


@pytest.mark.asyncio
async def test_generate_content_end_to_end(compiled_create_flow) -> None:
    from agent.models import FlowMeta, StepInput

    step_def = compiled_create_flow.steps["generate_content"]
    step_input = StepInput(
        task="gen",
        context={},
        config={},
        params={},
        meta=FlowMeta(flow_name="create", step_id="generate_content"),
        effects=None,
    )
    effects = ScriptedInferenceEffects(
        [
            InferenceResult(
                text=(
                    "```python\n"
                    "# === FILE: engine.py ===\n"
                    "class TodoStore:\n"
                    "    pass\n"
                    "```\n"
                ),
                tokens_generated=25,
            )
        ]
    )

    out = await _execute_turn_inference(
        step_def=step_def,
        step_input=step_input,
        flow_def=compiled_create_flow,
        inputs={
            "flow_directive": "build",
            "target_file_path": "engine.py",
            "file_context": _FILE_CONTEXT,
        },
        effects=effects,
    )

    assert out.result["turn_outcome"] == "default"
    assert _resolve_turn_transition(step_def.turn, out) == "write_files"


@pytest.mark.asyncio
async def test_generate_content_empty_routes_to_failed(
    compiled_create_flow,
) -> None:
    from agent.models import FlowMeta, StepInput

    step_def = compiled_create_flow.steps["generate_content"]
    step_input = StepInput(
        task="gen",
        context={},
        config={},
        params={},
        meta=FlowMeta(flow_name="create", step_id="generate_content"),
        effects=None,
    )
    effects = ScriptedInferenceEffects(
        [InferenceResult(text="", tokens_generated=0)] * 4  # retries=3 + initial
    )

    out = await _execute_turn_inference(
        step_def=step_def,
        step_input=step_input,
        flow_def=compiled_create_flow,
        inputs={
            "flow_directive": "build",
            "target_file_path": "engine.py",
            "file_context": _FILE_CONTEXT,
        },
        effects=effects,
    )

    assert out.result["turn_outcome"] == "no_answer"
    assert _resolve_turn_transition(step_def.turn, out) == "failed"


# ──────────────────────────────────────────────────────────────────────
# The objective and the design decisions reach every create prompt
# ──────────────────────────────────────────────────────────────────────
#
# tier_20261204-233840 (dev/TIER_EXAM_deepseek-v4.1-flash-flat90_2026-12-05.md
# §1–3): after the batch build failed, each file was created alone, and no
# create prompt carried the objective. parser.py shipped without take, drop,
# examine, equip, flee and status while help advertised them; the note
# "load_game validates version and types" never reached game_state.py; and
# combat.py's prompt held world.py's class bodies but not build_world, so it
# named no item, effect or monster, and the model looped on it for 325
# minutes. These tests render the create prompt from a mission state shaped
# like that run's: the world defined in code, no data shapes, notes set.

# The run's objective (missions/game_challenge_tier.yaml), verbatim.
_RUN_OBJECTIVE = (
    "Build a text adventure game in Python that is genuinely fun to play, and "
    "make it feel like a finished product rather than a prototype. It should "
    "open on a title screen before play begins. Write a command parser "
    "covering movement (go north/south/east/west), inventory handling (take, "
    "drop, use, examine, equip), conversation (talk to), combat (attack, "
    "flee), and the usual utilities: look, status, help, and quit. Help should "
    "tell a new player what they can actually type, and status should show "
    "health, equipment, and location at a glance.\n"
    "Combat is turn-based. The player has health and attack power; weapons and "
    "armour found in the world change those stats once equipped, and healing "
    "items can be used in the middle of a fight. Three regular monsters guard "
    "specific rooms and fight back, each with its own behaviour rather than a "
    "shared script. The final boss has two phases and a weakness to one "
    "special item hidden somewhere in the world; beating it wins the game, and "
    "dying ends the run with an honest defeat screen that offers a restart.\n"
    "Track game state properly — location, stats, equipment, inventory, room "
    "changes, NPC dialogue progression, and which monsters have already been "
    "defeated — and support saving and loading all of it to JSON. Ship a "
    "playable demo world of at least eight connected rooms and five items, "
    "among them a weapon, a piece of armour, a healing item, and the "
    "boss-weakness item, plus two NPCs whose branching dialogue hints at what "
    "the boss is vulnerable to. The game runs from the command line, narrates "
    "combat clearly, and should be winnable by a player who listens to the "
    "NPCs."
)

# The run's architecture notes, verbatim.
_RUN_NOTES = (
    "Flat layout. The world is defined in code (world.py) rather than a data "
    "file. GameState is the single source of truth for all mutable state; "
    "save_game writes the full state to JSON and load_game validates version "
    "and types before applying. The parser is a pure verb/args splitter; "
    "main.py owns dispatch. Combat is a separate module that uses "
    "ui.render_combat for narration. The game opens on a title screen and "
    "supports save/load/quit commands."
)

_RUN_VERBS = (
    "go north/south/east/west",
    "take",
    "drop",
    "use",
    "examine",
    "equip",
    "talk to",
    "attack",
    "flee",
    "look",
    "status",
    "help",
    "quit",
)

_WORLD_CLASSES = '''"""World model and demo world."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Room:
    name: str
    description: str
    connections: dict[str, str] = field(default_factory=dict)
    items: list[str] = field(default_factory=list)
    npcs: list[str] = field(default_factory=list)
    monsters: list[str] = field(default_factory=list)


@dataclass
class Item:
    name: str
    description: str
    type: str


@dataclass
class NPC:
    name: str
    description: str
    dialogue: dict[str, str] = field(default_factory=dict)


@dataclass
class Monster:
    name: str
    description: str
    health: int
    attack: int
    defence: int


@dataclass
class Boss:
    name: str
    description: str
    health: int
    attack: int
    defence: int
    phase: int = 1
    phase_2_threshold: int = 50


@dataclass
class World:
    rooms: dict[str, Room] = field(default_factory=dict)
    items: dict[str, Item] = field(default_factory=dict)
    npcs: dict[str, NPC] = field(default_factory=dict)
    monsters: dict[str, Monster] = field(default_factory=dict)
    boss: Boss | None = None

    def get_monster(self, name: str) -> Monster:
        return self.monsters[name]
'''

_ROOMS = {
    "Great Hall": {"north": "Library", "east": "Armoury", "south": "Courtyard"},
    "Library": {"south": "Great Hall", "east": "Study"},
    "Study": {"west": "Library"},
    "Armoury": {"west": "Great Hall", "north": "Cavern"},
    "Cavern": {"south": "Armoury"},
    "Courtyard": {"north": "Great Hall", "east": "Garden", "south": "Boss Lair"},
    "Garden": {"west": "Courtyard"},
    "Boss Lair": {"north": "Courtyard"},
}
_ITEMS = {
    "Sword": "weapon",
    "Shield": "armour",
    "Healing Potion": "healing",
    "Amulet": "boss_weakness",
    "Map": "extra",
}
_MONSTERS = {"Goblin": (30, 6, 2), "Wolf": (40, 8, 3), "Bandit": (50, 10, 4)}
_NPCS = {
    "Blacksmith": ("weapon", "A good sword is a warrior's best friend."),
    "Sage": ("dragon", "The dragon fears only the ancient amulet."),
}
_ROOM_ITEMS = {
    "Great Hall": ["Healing Potion"],
    "Armoury": ["Sword", "Shield"],
    "Cavern": ["Amulet"],
    "Study": ["Map"],
}
_ROOM_NPCS = {"Armoury": ["Blacksmith"], "Library": ["Sage"]}
_ROOM_MONSTERS = {"Garden": ["Goblin"], "Cavern": ["Wolf"], "Courtyard": ["Bandit"]}


def _world_py() -> str:
    """A world.py like the run's: past the 200-line mark, with the world's
    whole content (items with their types, the monsters, the boss) living in
    the body of build_world rather than in any class the importers name."""
    out = [_WORLD_CLASSES, "", "def build_world() -> World:", "    world = World()"]
    for name, exits in _ROOMS.items():
        out += [
            "",
            f"    world.rooms[{name!r}] = Room(",
            f"        name={name!r},",
            f"        description='You stand in the {name.lower()}.',",
            f"        connections={exits!r},",
            f"        items={_ROOM_ITEMS.get(name, [])!r},",
            f"        npcs={_ROOM_NPCS.get(name, [])!r},",
            f"        monsters={_ROOM_MONSTERS.get(name, [])!r},",
            "    )",
        ]
    for name, kind in _ITEMS.items():
        out += [
            "",
            f"    world.items[{name!r}] = Item(",
            f"        name={name!r},",
            f"        description='A {name.lower()}.',",
            f"        type={kind!r},",
            "    )",
        ]
    for name, (topic, line) in _NPCS.items():
        out += [
            "",
            f"    world.npcs[{name!r}] = NPC(",
            f"        name={name!r},",
            f"        description='The {name.lower()}.',",
            "        dialogue={",
            "            'greeting': 'Well met, traveller.',",
            f"            {topic!r}: {line!r},",
            "        },",
            "    )",
        ]
    for name, (hp, atk, dfn) in _MONSTERS.items():
        out += [
            "",
            f"    world.monsters[{name!r}] = Monster(",
            f"        name={name!r},",
            f"        description='A snarling {name.lower()}.',",
            f"        health={hp},",
            f"        attack={atk},",
            f"        defence={dfn},",
            "    )",
        ]
    out += [
        "",
        "    world.boss = Boss(",
        "        name='Dragon',",
        "        description='An ancient dragon.',",
        "        health=120,",
        "        attack=14,",
        "        defence=6,",
        "    )",
        "    world.rooms['Boss Lair'].monsters.append('Dragon')",
        "    return world",
        "",
    ]
    return "\n".join(out)


def _run_mission(working_directory, *, data_shapes=None, notes=_RUN_NOTES):
    """The run's architecture (modules, interfaces, state contracts, notes),
    its structural goals and a few of its functional goals."""
    from agent.persistence.models import (
        ArchitectureState,
        GoalRecord,
        InterfaceContract,
        MissionConfig,
        MissionState,
        ModuleSpec,
        StateShapeContract,
    )

    modules = [
        ModuleSpec(
            file="world.py",
            responsibility="Defines Room, Item, NPC, Monster, Boss, and World "
            "dataclasses; builds the demo world.",
            defines=["Room", "Item", "NPC", "Monster", "Boss", "World", "build_world"],
        ),
        ModuleSpec(
            file="game_state.py",
            responsibility="Defines GameState; provides save_game and load_game "
            "with JSON serialization and validation.",
            defines=["GameState", "save_game", "load_game"],
            imports_from={"world": ["World"]},
        ),
        ModuleSpec(
            file="parser.py",
            responsibility="Defines Command dataclass and parse_command that "
            "splits raw input into a verb and arguments, validating against the "
            "supported verb set.",
            defines=["Command", "parse_command"],
        ),
        ModuleSpec(
            file="combat.py",
            responsibility="Runs the turn-based combat loop: player attacks, uses "
            "items, or flees; each monster has its own behaviour; the boss has "
            "two phases and a weakness to the amulet item.",
            defines=["run_combat"],
            imports_from={
                "game_state": ["GameState"],
                "world": ["World", "Monster", "Boss"],
            },
        ),
        ModuleSpec(
            file="main.py",
            responsibility="Entry point: title screen, main loop, dispatch.",
            defines=["main"],
            imports_from={
                "world": ["build_world"],
                "parser": ["parse_command"],
                "combat": ["run_combat"],
            },
        ),
    ]
    order = [m.file for m in modules]
    goals = [
        GoalRecord(description=m.responsibility, associated_files=[m.file])
        for m in modules
    ] + [
        GoalRecord(description=d, type="functional")
        for d in (
            "Player can manage inventory with take, drop, use, examine, and equip",
            "Healing items can be used during combat",
            "Each monster has its own behaviour",
            "Boss is weak to the special item",
        )
    ]
    return MissionState(
        objective=_RUN_OBJECTIVE,
        goals=goals,
        config=MissionConfig(working_directory=str(working_directory)),
        architecture=ArchitectureState(
            run_command="python main.py",
            smoke_command='echo "quit" | python main.py',
            modules=modules,
            creation_order=order,
            interfaces=[
                InterfaceContract(
                    caller="main.py",
                    callee="combat.py",
                    symbol="run_combat",
                    signature="run_combat(state: GameState, monster: Monster, "
                    "world: World) -> bool",
                )
            ],
            data_shapes=list(data_shapes or []),
            state_shapes=[
                StateShapeContract(
                    name="save_game.json",
                    owner="game_state.py",
                    consumed_by="game_state.py",
                    structure='{"version": int, "location": str, "health": int}',
                )
            ],
            notes=notes,
        ),
    )


def _render_create(flow, renderer, mission, target: str) -> str:
    """The generate_content prompt exactly as the runtime builds it: the
    projection, then the step's own pre_compute chain, then the turn."""
    from agent.loader import run_pre_compute
    from agent.projections import project_file_context

    file_context = project_file_context(mission, {"target_file": target})
    directive = next(
        g.description for g in mission.goals if target in g.associated_files
    )
    namespaces = {
        "input": {
            "flow_directive": directive,
            "target_file_path": target,
            "file_context": file_context,
        },
        "context": {},
        "meta": {},
    }
    step = flow.steps["generate_content"]
    run_pre_compute(step.pre_compute, namespaces)
    return renderer.render(step.turn, namespaces)


def _section(prompt: str, title: str) -> str:
    """The body of the ``## <title>`` section, up to the next ``## ``."""
    head = f"## {title}\n"
    assert head in prompt, f"no {title!r} section"
    body = prompt.split(head, 1)[1]
    return body.split("\n## ", 1)[0]


def test_parser_prompt_carries_the_objectives_command_list(
    compiled_create_flow, real_turn_renderer, tmp_path
) -> None:
    (tmp_path / "world.py").write_text(_world_py())
    prompt = _render_create(
        compiled_create_flow, real_turn_renderer, _run_mission(tmp_path), "parser.py"
    )
    objective = _section(prompt, "Project objective")
    for verb in _RUN_VERBS:
        assert verb in objective, verb
    assert "Help should tell a new player what they can actually type" in objective
    # Before the per-file task: every create of the mission shares it as a
    # prompt prefix, and the task reads as one part of the whole.
    assert prompt.index("## Project objective") < prompt.index("## Task")
    # That the instruction asks for the objective's commands by their own
    # names is an earned rule: tests/test_earned_prompt_rules.py.


def test_combat_prompt_carries_the_world_it_fights_in(
    compiled_create_flow, real_turn_renderer, tmp_path
) -> None:
    world = _world_py()
    assert world.count("\n") + 1 > 200  # the run's world.py was 290 lines
    (tmp_path / "world.py").write_text(world)
    (tmp_path / "game_state.py").write_text(
        "from world import World\n\nclass GameState:\n    pass\n"
    )
    prompt = _render_create(
        compiled_create_flow, real_turn_renderer, _run_mission(tmp_path), "combat.py"
    )
    existing = _section(prompt, "Existing files")
    # world.py whole: build_world's body, not just the three imported classes
    assert "──── world.py ────" in existing
    assert "def build_world() -> World:" in existing
    for name, kind in _ITEMS.items():
        assert f"name={name!r}" in existing and f"type={kind!r}" in existing
    for name in (*_MONSTERS, "Dragon"):
        assert f"name={name!r}" in existing, name
    assert "world.rooms['Boss Lair'].monsters.append('Dragon')" in existing
    # The objective's combat capabilities ride along with it.
    objective = _section(prompt, "Project objective")
    assert "healing items can be used in the middle of a fight" in objective
    assert "each with its own behaviour rather than a shared script" in objective
    assert "a weakness to one special item" in objective
    # And the architect's notes.
    decisions = _section(prompt, "Design decisions")
    assert "Combat is a separate module that uses ui.render_combat" in decisions


def test_game_state_prompt_carries_the_architecture_notes(
    compiled_create_flow, real_turn_renderer, tmp_path
) -> None:
    (tmp_path / "world.py").write_text(_world_py())
    prompt = _render_create(
        compiled_create_flow,
        real_turn_renderer,
        _run_mission(tmp_path),
        "game_state.py",
    )
    decisions = _section(prompt, "Design decisions")
    assert "load_game validates version and types before applying" in decisions


def test_content_canon_reaches_authors_beyond_the_consumer(
    compiled_create_flow, real_turn_renderer, tmp_path
) -> None:
    """A world kept in a data file: its content brief (the design's canon)
    reaches combat.py, which never reads the file, while the file's
    structure and exemplar stay with the files the contract binds."""
    from agent.persistence.models import DataShapeContract

    brief = (
        "Three guardians: a Goblin that strikes first, a Wolf that flees "
        "below a third of its health, a Bandit that steals an item."
    )
    shape = DataShapeContract(
        file="world.yaml",
        consumed_by="loader.py",
        structure="monsters: list of {id, name, behaviour}",
        example='{"monsters": [{"id": "goblin", "name": "Goblin", '
        '"behaviour": "first_strike"}]}',
        content_brief=brief,
    )
    mission = _run_mission(tmp_path, data_shapes=[shape])
    prompt = _render_create(
        compiled_create_flow, real_turn_renderer, mission, "combat.py"
    )
    decisions = _section(prompt, "Design decisions")
    assert "world.yaml" in decisions and "loader.py" in decisions
    assert brief in decisions
    # The exemplar is the loader's contract, not combat's (relevance filter).
    assert "first_strike" not in _section(prompt, "Data contracts")


def test_no_decisions_are_left_out_and_no_objective_fails(
    compiled_create_flow, real_turn_renderer, tmp_path
) -> None:
    """A design may record no notes; a create that has lost the objective is
    the run above again, and fails (2026-12-30: until then it was sent)."""
    from agent.errors import MissingSectionError

    mission = _run_mission(tmp_path, notes="")
    prompt = _render_create(
        compiled_create_flow, real_turn_renderer, mission, "parser.py"
    )
    assert "## Project objective" in prompt
    assert "## Design decisions" not in prompt

    mission.objective = ""
    with pytest.raises(MissingSectionError, match="objective_brief"):
        _render_create(compiled_create_flow, real_turn_renderer, mission, "parser.py")


def test_each_part_is_fitted_to_the_window_never_cut(
    compiled_create_flow, real_turn_renderer, tmp_path, monkeypatch
) -> None:
    """On a window too small for them, the objective gives way to the
    capability list the design derived from it, a design block that does
    not fit is named, and world.py falls back to its imported classes plus
    every other signature, the pre-2026-12-05 view."""
    import agent.context_fit as cf
    from agent.persistence.models import DataShapeContract

    # share_chars() = a quarter of 2,000 tokens = 1,538 chars: under the
    # objective (~1,900), over the notes (~480) but not notes + canon.
    monkeypatch.setattr(cf, "_last_window", 2000)
    (tmp_path / "world.py").write_text(_world_py())
    canon = DataShapeContract(
        file="lore.yaml", consumed_by="main.py", content_brief="x" * 1200
    )
    mission = _run_mission(tmp_path, data_shapes=[canon])
    prompt = _render_create(
        compiled_create_flow, real_turn_renderer, mission, "combat.py"
    )

    objective = _section(prompt, "Project objective")
    assert "- Healing items can be used during combat" in objective
    assert "genuinely fun to play" not in objective

    decisions = _section(prompt, "Design decisions")
    assert "load_game validates version and types" in decisions
    assert "lore.yaml" in decisions  # named, not shown
    assert "x" * 1200 not in decisions

    existing = _section(prompt, "Existing files")
    assert "build_world" in existing  # named in the signature listing
    assert "name='Wolf'" not in existing
