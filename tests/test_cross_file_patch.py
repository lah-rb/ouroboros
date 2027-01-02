"""Cross-file multi-symbol patch: partition → per-file write → advance → finalize.

Diagnose emits file-qualified related_symbols ("path.py:Class.method").
prepare_next_rewrite partitions them: same-file entries seed rewrite_queue,
cross-file entries land in cross_file_queue. write_patched_file persists each
file as its queue drains; load_next_file advances the batch (re-read +
re-extract) inside the same edit session; finalize closes the session and
assembles the batch summary — unresolved symbols surface there, never
silently dropped.
"""

from __future__ import annotations

import pytest

from agent.actions.ast_actions import (
    action_finalize_edit_session,
    action_load_next_file,
    action_prepare_next_rewrite,
    action_rewrite_symbol_turn,
    action_write_patched_file,
    _build_symbol_table,
)
from agent.effects.mock import MockEffects
from agent.models import FlowMeta, StepInput
from agent.session_injections import peek

_ENGINE = (
    "class GameEngine:\n"
    "    def handle_take(self, item):\n"
    "        return item\n"
    "\n"
    "    def handle_drop(self, item):\n"
    "        return item\n"
)

_PARSER = (
    "def parse_command(raw):\n"
    "    return raw\n"
    "\n"
    "\n"
    "def tokenize(raw):\n"
    "    return raw.split()\n"
)


def _si(effects=None, context=None, params=None) -> StepInput:
    return StepInput(
        context=dict(context or {}),
        params=dict(params or {}),
        meta=FlowMeta(flow_name="patch", step_id="x"),
        effects=effects,
    )


# ── prepare_next_rewrite: partitioning ────────────────────────────────


@pytest.mark.asyncio
async def test_partition_same_file_cross_file_and_bare():
    table = _build_symbol_table("engine.py", _ENGINE)
    si = _si(
        context={"symbol_table": table},
        params={
            "target_symbol": "GameEngine.handle_take",
            "file_path": "engine.py",
            "related_symbols": [
                "engine.py:GameEngine.handle_drop",  # file-qualified, same file
                "parser.py:parse_command",  # cross-file
                "parser.py:tokenize",  # cross-file, same file as above
            ],
        },
    )
    out = await action_prepare_next_rewrite(si)
    assert out.result["has_next"] is True
    cu = out.context_updates
    assert cu["current_symbol"]["name"] == "GameEngine.handle_take"
    assert [s["name"] for s in cu["rewrite_queue"]] == ["GameEngine.handle_drop"]
    assert cu["cross_file_queue"] == [
        {"file": "parser.py", "symbols": ["parse_command", "tokenize"]}
    ]
    assert cu["unresolved_symbols"] == []
    assert cu["files_changed"] == []


@pytest.mark.asyncio
async def test_partition_unresolved_local_recorded_not_dropped():
    table = _build_symbol_table("engine.py", _ENGINE)
    si = _si(
        context={"symbol_table": table},
        params={
            "target_symbol": "GameEngine.handle_take",
            "file_path": "engine.py",
            "related_symbols": ["GameEngine.no_such_method"],
        },
    )
    out = await action_prepare_next_rewrite(si)
    assert out.result["has_next"] is True
    assert out.context_updates["unresolved_symbols"] == [
        "engine.py:GameEngine.no_such_method"
    ]


_TWO_DROPS = _ENGINE + (
    "\n\nclass Bag:\n    def handle_drop(self, item):\n        return None\n"
)


@pytest.mark.parametrize(
    "source, found",
    [(_ENGINE, ["GameEngine.handle_drop"]), (_TWO_DROPS, [])],
    ids=["one class has it", "two classes have it"],
)
@pytest.mark.asyncio
async def test_a_method_named_without_its_class_is_found_when_one_class_has_it(
    source, found
):
    """Diagnoses write `engine.py:handle_drop`. 24 of the 35 names the stored edits
    left unresolved were of this kind, and that part of the fix was not applied."""
    told = [] if found else ["engine.py:handle_drop"]
    si = _si(
        context={"symbol_table": _build_symbol_table("engine.py", source)},
        params={
            "target_symbol": "GameEngine.handle_take",
            "file_path": "engine.py",
            "related_symbols": ["engine.py:handle_drop"],
        },
    )
    here = (await action_prepare_next_rewrite(si)).context_updates
    assert [s["name"] for s in here["rewrite_queue"]] == found
    assert here["unresolved_symbols"] == told

    queue = [{"file": "engine.py", "symbols": ["handle_drop"]}]
    si = _si(
        effects=MockEffects(files={"engine.py": source}),
        context={"cross_file_queue": queue, "unresolved_symbols": []},
    )
    there = (await action_load_next_file(si)).context_updates
    assert [s["name"] for s in [there["current_symbol"]] if s] == found
    assert there["unresolved_symbols"] == told


# ── load_next_file ────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_load_next_file_seeds_queue_and_injects_notice():
    effects = MockEffects(files={"parser.py": _PARSER})
    si = _si(
        effects=effects,
        context={
            "cross_file_queue": [
                {"file": "parser.py", "symbols": ["parse_command", "tokenize"]}
            ],
            "unresolved_symbols": [],
        },
    )
    out = await action_load_next_file(si)
    assert out.result["has_next"] is True
    cu = out.context_updates
    assert cu["file_path"] == "parser.py"
    assert cu["file_content"] == _PARSER
    assert cu["file_content_updated"] == _PARSER
    assert cu["current_symbol"]["name"] == "parse_command"
    assert [s["name"] for s in cu["rewrite_queue"]] == ["tokenize"]
    assert cu["cross_file_queue"] == []
    # File-switch notice queued for the next rewrite turn's inference.
    notices = peek(cu)
    assert len(notices) == 1 and "Now editing parser.py" in notices[0]


@pytest.mark.asyncio
async def test_load_next_file_unreadable_file_recorded_unresolved():
    effects = MockEffects(files={})  # parser.py missing
    si = _si(
        effects=effects,
        context={
            "cross_file_queue": [{"file": "parser.py", "symbols": ["parse_command"]}],
            "unresolved_symbols": [],
        },
    )
    out = await action_load_next_file(si)
    assert out.result["has_next"] is False
    assert out.context_updates["unresolved_symbols"] == ["parser.py:parse_command"]


@pytest.mark.asyncio
async def test_load_next_file_missing_symbol_recorded_skips_to_next():
    effects = MockEffects(files={"parser.py": _PARSER, "models.py": _PARSER})
    si = _si(
        effects=effects,
        context={
            "cross_file_queue": [
                {"file": "parser.py", "symbols": ["ghost_function"]},
                {"file": "models.py", "symbols": ["tokenize"]},
            ],
            "unresolved_symbols": [],
        },
    )
    out = await action_load_next_file(si)
    assert out.result["has_next"] is True
    cu = out.context_updates
    assert cu["file_path"] == "models.py"
    assert cu["current_symbol"]["name"] == "tokenize"
    assert cu["unresolved_symbols"] == ["parser.py:ghost_function"]


@pytest.mark.asyncio
async def test_load_next_file_empty_queue_is_exhausted():
    effects = MockEffects(files={})
    si = _si(effects=effects, context={"cross_file_queue": []})
    out = await action_load_next_file(si)
    assert out.result["has_next"] is False


# ── write_patched_file ────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_write_patched_file_aggregates_across_batch():
    effects = MockEffects(files={})
    out1 = await action_write_patched_file(
        _si(
            effects=effects,
            context={
                "file_path": "engine.py",
                "file_content_updated": _ENGINE,
                "already_rewritten": {"engine.py:GameEngine.handle_take": "x"},
            },
        )
    )
    assert out1.result["write_success"] is True
    assert out1.context_updates["files_changed"] == ["engine.py"]

    out2 = await action_write_patched_file(
        _si(
            effects=effects,
            context={
                "file_path": "parser.py",
                "file_content_updated": _PARSER,
                "files_changed": out1.context_updates["files_changed"],
                "edit_summary_parts": out1.context_updates["edit_summary_parts"],
                "already_rewritten": {
                    "engine.py:GameEngine.handle_take": "x",
                    "parser.py:parse_command": "y",
                },
            },
        )
    )
    assert out2.context_updates["files_changed"] == ["engine.py", "parser.py"]
    assert effects._files["engine.py"] == _ENGINE
    assert effects._files["parser.py"] == _PARSER
    parts = out2.context_updates["edit_summary_parts"]
    assert any("GameEngine.handle_take" in p for p in parts)
    assert any("parse_command" in p for p in parts)


@pytest.mark.asyncio
async def test_write_patched_file_skips_when_no_rewrites_landed():
    effects = MockEffects(files={})
    out = await action_write_patched_file(
        _si(
            effects=effects,
            context={
                "file_path": "engine.py",
                "file_content_updated": _ENGINE,
                "already_rewritten": {},  # every rewrite was rejected
            },
        )
    )
    # Batch continues (next file's symbols are independent) but the
    # unchanged file is neither written nor reported as changed.
    assert out.result["write_success"] is True
    assert out.context_updates["files_changed"] == []
    assert "engine.py" not in effects._files
    assert any(
        "no rewrites landed" in p for p in out.context_updates["edit_summary_parts"]
    )


# ── finalize_edit_session ─────────────────────────────────────────────


@pytest.mark.asyncio
async def test_finalize_closes_session_without_writing():
    effects = MockEffects(files={})
    session_id = await effects.start_inference_session()
    out = await action_finalize_edit_session(
        _si(
            effects=effects,
            context={
                "edit_session_id": session_id,
                "files_changed": ["engine.py", "parser.py"],
                "edit_summary_parts": [
                    "engine.py: rewrote GameEngine.handle_take",
                    "parser.py: rewrote parse_command",
                ],
                "unresolved_symbols": ["models.py:Ghost.method"],
            },
        )
    )
    assert out.failure is None
    assert effects.call_count("write_file") == 0
    assert effects.call_count("end_inference_session") == 1
    summary = out.context_updates["edit_summary"]
    assert "engine.py: rewrote GameEngine.handle_take" in summary
    assert "parser.py: rewrote parse_command" in summary
    assert "models.py:Ghost.method" in summary


@pytest.mark.asyncio
async def test_finalize_failed_when_nothing_changed():
    effects = MockEffects(files={})
    session_id = await effects.start_inference_session()
    out = await action_finalize_edit_session(
        _si(effects=effects, context={"edit_session_id": session_id})
    )
    assert out.failure.message == "No changes applied"
    assert out.context_updates["edit_summary"] == "No changes applied"


# ── rewrite_symbol_turn: file-qualified already_rewritten keys ────────


# ── validation runs per changed file ──────────────────────────────────


@pytest.mark.asyncio
async def test_validation_runs_tiers_for_every_changed_file():
    from agent.actions.pipeline_actions import action_run_validation_checks_from_env
    from agent.effects.protocol import CommandResult

    ok = CommandResult(return_code=0, stdout="", stderr="", command="python")
    effects = MockEffects(commands={"python": ok})
    si = _si(
        effects=effects,
        context={
            "validation_commands": {
                "syntax": ["python", "-c", "compile('{file}')"],
            }
        },
        params={"target": "engine.py", "files": ["engine.py", "parser.py"]},
    )
    out = await action_run_validation_checks_from_env(si)
    assert out.result["all_passing"] is True
    names = [c["name"] for c in out.context_updates["validation_results"]]
    assert names == ["syntax: engine.py", "syntax: parser.py"]


@pytest.mark.asyncio
async def test_validation_falls_back_to_target_when_no_files():
    from agent.actions.pipeline_actions import action_run_validation_checks_from_env
    from agent.effects.protocol import CommandResult

    ok = CommandResult(return_code=0, stdout="", stderr="", command="python")
    effects = MockEffects(commands={"python": ok})
    si = _si(
        effects=effects,
        context={"validation_commands": {"syntax": ["python", "-c", "x"]}},
        params={"target": "engine.py", "files": []},
    )
    out = await action_run_validation_checks_from_env(si)
    names = [c["name"] for c in out.context_updates["validation_results"]]
    assert names == ["syntax: engine.py"]


@pytest.mark.asyncio
async def test_rewrite_turn_records_file_qualified_key():
    effects = MockEffects(
        inference_responses=[
            "```python\ndef parse_command(raw):\n    return raw.lower()\n```"
        ]
    )
    session_id = await effects.start_inference_session()
    table = _build_symbol_table("parser.py", _PARSER)
    current = next(s for s in table if s["name"] == "parse_command")
    si = _si(
        effects=effects,
        context={
            "edit_session_id": session_id,
            "current_symbol": current,
            "file_content": _PARSER,
        },
        params={"file_path": "parser.py"},
    )
    out = await action_rewrite_symbol_turn(si)
    assert out.result["rewrite_success"] is True
    assert list(out.context_updates["already_rewritten"]) == ["parser.py:parse_command"]


# ══════════════════════════════════════════════════════════════════════
# A symbol the spec never asked to change is not a lost fix
# ══════════════════════════════════════════════════════════════════════
#
# MEASURED across two gpt-oss artifacts: 6 of 8 unresolved_edit_target
# warnings were BYSTANDERS — a related symbol the diagnosis only intended to
# CALL, while the whole change sat inside one other method. The warning then
# claimed "that part of the diagnosed fix was NEVER APPLIED", which is false,
# and the warning sweep spent real cycles re-dispatching fixes for symbols
# nothing wanted changed. A channel that is 75% false trains its reader to
# ignore it.
#
# Every case below is a verbatim shape from those two runs.


_ATTACK_SPEC = (
    "In Game.handle_attack, after adding each loot_id to the inventory, "
    "check the item's type via world_data['items'][loot_id].type."
)
_PARSER_SPEC = "Extend parse_command to handle talk and give patterns."

# (spec, ref, warn?)
_SPEC_NAMES = {
    # The two REAL instances: both create-shaped, both worth a warning.
    "real: Game.handle_exits": (
        "Add 'exits' to parse_command. Implement a new Game.handle_exits "
        "method that prints the current room's exits.",
        "src/game.py:Game.handle_exits",
        True,
    ),
    "real: GameEngine.handle_damage": (
        "Extend parse_command to recognize damage. Add a handler method "
        "GameEngine.handle_damage that subtracts the amount.",
        "game.py:GameEngine.handle_damage",
        True,
    ),
    # The false ones: each names a symbol the spec merely CALLS.
    "bystander: _recalc_player_stats": (
        _ATTACK_SPEC,
        "src/game.py:_recalc_player_stats",
        False,
    ),
    "bystander: Game.handle_restart": (
        "In Game.handle_attack, replace the elif result.outcome == 'defeat' "
        "block with code that prints a defeat screen.",
        "src/game.py:Game.handle_restart",
        False,
    ),
    "bystander: handle_give": (_PARSER_SPEC, "game.py:GameEngine.handle_give", False),
    "bystander: handle_inventory": (
        _PARSER_SPEC,
        "game.py:GameEngine.handle_inventory",
        False,
    ),
    # 'In Game.handle_attack, ...' names the CLASS of a dozen bystanders;
    # matching on the class would re-admit every false warning this stops.
    "the class name alone": (
        "In Game.handle_attack, set self.state.equipment['weapon'].",
        "src/game.py:Game.some_other_method",
        False,
    ),
    # Conservative asymmetry: a false negative is a genuinely dropped fix
    # going unreported, a false positive is measured noise. No spec: warn.
    "no spec": ("", "x.py:Foo.bar", True),
    "a blank spec": ("   ", "x.py:Foo.bar", True),
    "a bare function, named": (
        "Rewrite load_world to return objects.",
        "world.py:load_world",
        True,
    ),
    "a bare function, not named": (
        "Rewrite load_world to return objects.",
        "world.py:save_world",
        False,
    ),
    # A data ref is a SECTION ("world.json:monsters") and the spec names the
    # entity inside it: "In world.json, set guardian health <= 10" never says
    # "monsters", yet that is a real unapplied change. Every bystander
    # measured was a Python method; the filter is bounded to what was
    # measured. (Caught by an existing test, not by its author.)
    "data section, entity named": (
        "In world.json, set guardian health <= 10",
        "world.json:monsters",
        True,
    ),
    "data section, nothing named": (
        "Add the north exit.",
        "data/world.yaml:rooms",
        True,
    ),
    "a code ref in the same shape": (
        "In Game.handle_attack, set the equipment slot.",
        "src/game.py:Game.handle_restart",
        False,
    ),
}


@pytest.mark.parametrize("case", list(_SPEC_NAMES))
def test_an_unresolved_ref_warns_only_when_the_spec_names_it(case):
    from agent.actions.ast_actions import _spec_names_symbol

    spec, ref, warn = _SPEC_NAMES[case]
    assert _spec_names_symbol(spec, ref) is warn
