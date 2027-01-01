"""A multi-part module fix must not revert its own write.

FOUND LIVE 2026-07-27, poolside 2h run, goal 1a7564ac. `engine.py` used
`random.choice` with no `import random`. Everything upstream worked:

  - `ruff check --fix` ran and failed with F821 Undefined name `random`
  - the finding reached the prompt WITH file:line (checks_failed +
    terminal_output were both threaded — see mission_actions `gate_output`)
  - the model diagnosed it correctly and declared `kind: module_fix` with
    `module_statement: "import random"` — FIVE separate times
  - `check_module_fix` routed to `run_module_frame_edit` all five times
  - `action_splice_frame` wrote the file and logged success

And `import random` was absent at the end of the run.

THE REVERT. `read_target` loads the file into `context.target_file.content`.
`run_module_frame_edit` writes the frame-edited content TO DISK but publishes
only `files_changed` and `edit_summary` — the sub-flow's `file_content_updated`
never reaches file_ops' context. When `module_fix_symbol_continue` is true the
pass continued straight to `extract_symbols` -> `run_patch`, both sourcing
content from that pre-edit snapshot; the symbol rewrite was spliced into stale
content and `write_patched_file` wrote it back, erasing the import. F821 fired
again, forever.

THE FIX. A `reread_after_module_fix` step on that one arc, so both halves of a
multi-part fix see the same, current file. It must refresh `target_file` itself
rather than just `run_patch`'s `file_content`, because the symbol table's line
and byte offsets are derived from the same value — see
`TestWhyTheSnapshotAndNotJustTheContent`, which proves the off-by-one is real.
"""

from __future__ import annotations

import asyncio
import re

import pytest

from agent.actions.ast_actions import _build_symbol_table
from agent.effects.mock import MockEffects
from agent.models import FlowDefinition
from agent.resolvers.rule import resolve_rule
from tests.conftest import (
    StubStepOutput,
    bare_mission,
    compiled_flow,
    load_compiled_flow,
)

# ── The dispatch, run ────────────────────────────────────────────────
#
# file_ops' real module-fix region (check_exists through run_patch) over the
# real patch_module and patch flows, with the model's two turns scripted: the
# frame editor adds `import random`, the symbol rewrite uses it. Every exit of
# the region is a terminal stub whose status names the step.

_KEEP = (
    "check_exists",
    "read_target",
    "check_module_fix",
    "run_module_frame_edit",
    "reread_after_module_fix",
    "extract_symbols",
    "run_patch",
)
_EXITS = (
    "lookup_env",
    "compile_report_failure",
    "compile_report_bail",
    "run_rewrite",
    "run_add_symbol",
    "run_data_patch",
    "run_create",
    "run_localize",
    "next_import_fix",
)

_NEW_FLEE = (
    "def _do_combat_flee(self, room):\n"
    "    exits = sorted(room.connections)\n"
    "    if not exits:\n"
    "        return None\n"
    "    return random.choice(exits)\n"
)


class _Model(MockEffects):
    """The frame editor adds `import random` to the frame it is shown; the
    symbol rewrite answers with the new `_do_combat_flee`."""

    def __init__(self, files):
        super().__init__(files=files, mission=bare_mission())
        self.turns: list[str] = []

    async def run_inference(self, prompt, config_overrides=None, **kw):
        self.turns.append("frame")
        frame = re.search(r"Frame:\n```[a-z]*\n(.*)```", prompt, re.S).group(1)
        frame = frame.replace("import os\n", "import os\nimport random\n", 1)
        self._inference_responses = [f"```python\n{frame}```"]
        self._inference_index = 0
        return await super().run_inference(prompt, config_overrides, **kw)

    async def session_inference(self, session_id, prompt, config_overrides=None):
        self.turns.append("rewrite")
        self._inference_responses = [f"```python\n{_NEW_FLEE}```"]
        self._inference_index = 0
        return await super().session_inference(session_id, prompt, config_overrides)


def _dispatch(fx, **inputs):
    from agent.actions.registry import build_action_registry
    from agent.runtime import execute_flow

    fo = compiled_flow("file_ops")
    end = {"action": "noop", "description": "end", "terminal": True}
    steps = {name: fo["steps"][name] for name in _KEEP}
    steps.update({name: {**end, "status": name} for name in _EXITS})
    region = FlowDefinition.model_validate(
        {**fo, "steps": steps, "entry": "check_exists", "returns": {}}
    )
    return asyncio.run(
        execute_flow(
            flow_def=region,
            inputs={
                "mission_id": "m",
                "working_directory": "",
                "goal_id": "g",
                "target_file_path": "engine.py",
                "flow_directive": "Fix F821 Undefined name `random` in engine.py",
                "diagnosis_kind": "module_fix",
                "module_statement": "import random",
                **inputs,
            },
            action_registry=build_action_registry(),
            effects=fx,
            flow_registry={n: load_compiled_flow(n) for n in ("patch_module", "patch")},
            max_steps=60,
        )
    )


def test_the_paired_fix_lands_both_halves():
    """The incident's dispatch: a module line AND a symbol change. The frame
    edit writes the import, the re-read hands the symbol routing the file as
    it now is, and the patch is spliced into that: both survive."""
    fx = _Model({"engine.py": _V0})
    result = _dispatch(
        fx,
        target_symbol="GameEngine._do_combat_flee",
        change_spec="import random and flee through a sorted exit",
    )
    assert result.status == "next_import_fix", result.steps_executed
    assert fx.turns == ["frame", "rewrite"]
    final = fx._files["engine.py"]
    assert final.count("import random\n") == 1, final
    assert "        exits = sorted(room.connections)\n" in final, final


def test_a_module_fix_with_no_body_change_goes_to_validation():
    """Only the PAIRED form ever self-reverted; the plain form goes straight
    to validation with the frame edit on disk, and no symbol turn."""
    fx = _Model({"engine.py": _V0})
    result = _dispatch(fx)
    assert result.status == "lookup_env", result.steps_executed
    assert fx.turns == ["frame"]
    assert fx._files["engine.py"] == _V1


def test_a_vanished_file_still_reports_the_module_half():
    """The module edit DID land and files_changed is already published, so a
    re-read that finds no file validates rather than discarding the edit."""
    resolver = compiled_flow("file_ops")["steps"]["reread_after_module_fix"]["resolver"]
    out = resolve_rule(resolver, StubStepOutput({"file_found": False}), {}, {})
    assert out == "lookup_env"


# Two arcs in file_ops follow one edit sub-flow with another in the same pass:
# run_module_frame_edit -> symbol routing (above), and a symbol edit -> the
# import it asked for (tests/test_frame_editor.py runs that one). Every other
# edit goes straight to validation. A NEW arc needs the same refresh, so a
# successful edit's next step is pinned here, resolved by the real resolver:
# when one of these changes, audit the arc.
_AFTER_A_SUCCESSFUL_EDIT = {
    "run_data_patch": "lookup_env",
    "run_patch": "next_import_fix",
    "run_add_symbol": "next_import_fix",
    "run_import_frame_edit": "next_import_fix",
}


@pytest.mark.parametrize("step", list(_AFTER_A_SUCCESSFUL_EDIT))
def test_a_successful_edit_chains_only_where_the_file_is_reread(step):
    resolver = compiled_flow("file_ops")["steps"][step]["resolver"]
    out = resolve_rule(resolver, StubStepOutput({"status": "success"}), {}, {})
    assert out == _AFTER_A_SUCCESSFUL_EDIT[step]


# ── Why the snapshot, and not merely run_patch's file_content ────────

_V0 = '''"""Engine."""

import os


class GameEngine:
    def __init__(self):
        self.hp = 30

    def _do_combat_flee(self, room):
        exits = list(room.connections.keys())
        if exits:
            direction = random.choice(exits)
            return direction
        return None
'''

# What the frame editor produces: the same file with the module line added.
_V1 = _V0.replace("import os\n", "import os\nimport random\n", 1)


class TestWhyTheSnapshotAndNotJustTheContent:
    """Refreshing only run_patch's file_content would be WORSE than the bug.

    The symbol table's line/byte offsets come from the same `target_file`
    value, so a half-refresh splices v0's offsets into v1's bytes. Today the
    two are at least consistently stale, which is a clean revert; a half-fix
    turns that into silent corruption.
    """

    def test_adding_the_module_line_shifts_every_symbol_below_it(self):
        t0 = {s["name"]: s for s in _build_symbol_table("engine.py", _V0)}
        t1 = {s["name"]: s for s in _build_symbol_table("engine.py", _V1)}
        assert t0, "fixture must yield symbols (tree-sitter available)"
        assert set(t0) == set(t1)
        for name, s0 in t0.items():
            assert t1[name]["line"] == s0["line"] + 1, name
            assert t1[name]["end_line"] == s0["end_line"] + 1, name

    def test_stale_offsets_truncate_the_symbol_in_the_new_file(self):
        """The concrete corruption a half-refresh would cause.

        Slicing v1 with v0's line range starts one line early (picking up the
        blank line above the def) and — the part that matters — ends one line
        early, so the symbol's final statement falls outside the range that
        gets replaced. The splice would drop real code.
        """
        name = "GameEngine._do_combat_flee"
        s0 = {s["name"]: s for s in _build_symbol_table("engine.py", _V0)}[name]
        s1 = {s["name"]: s for s in _build_symbol_table("engine.py", _V1)}[name]
        v1_lines = _V1.splitlines(keepends=True)

        # What run_patch would slice given fresh content but a stale table.
        misread = "".join(v1_lines[s0["line"] - 1 : s0["end_line"]])

        assert misread != s1["body"], "the stale range must not match the real body"
        assert "return None" in s1["body"], "fixture sanity: it is the last line"
        assert "return None" not in misread, (
            "off-by-one: the stale range ends a line short, so replacing it "
            "would leave the symbol's last statement orphaned"
        )

    def test_refreshing_the_snapshot_keeps_table_and_bytes_coherent(self):
        """With the re-read, the table is built from the same bytes that get
        spliced — the slice round-trips exactly."""
        s1 = {s["name"]: s for s in _build_symbol_table("engine.py", _V1)}[
            "GameEngine._do_combat_flee"
        ]
        v1_lines = _V1.splitlines(keepends=True)
        assert "".join(v1_lines[s1["line"] - 1 : s1["end_line"]]) == s1["body"]
