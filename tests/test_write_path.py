"""The one write path: every model-authored edit goes through ``write_edit``.

Five writers (a whole generated file; patch's rewritten symbols; add_symbol's
new symbol; patch_module's module frame; data_patch's data ops) hand the new
content, the text the model authored and their kind to one writer, which runs
the kind's guards from one table (EDIT_GUARDS):

  * path policy (the repair-mission guard) on every kind — a data-ops edit of a
    CI YAML in a repair mission is refused like a whole-file rewrite of it;
  * elision on the AUTHORED text only — a splice fragment saying "(rest of file
    unchanged)" is refused, while a marker already in the code around a splice
    does not block it;
  * retention (symbol surface, byte ratio) on whole-file writes only;
  * each kind's own syntax check.

A sixth, remove_module_line, takes lines out and authors nothing: the path
policy and its syntax check apply to it.
"""

from __future__ import annotations

import json

import pytest

from agent.actions.data_ops_actions import (
    action_apply_data_ops,
    action_translate_data_ops_turn,
)
from agent.actions.file_ops_actions import (
    EDIT_DATA_OPS,
    EDIT_FRAME,
    EDIT_INSERT,
    EDIT_LINE_REMOVAL,
    EDIT_SYMBOLS,
    EDIT_WHOLE_FILE,
    ELISION_MARKERS,
    elision_marker,
    guarded_write_file,
    write_edit,
)
from agent.effects.mock import MockEffects
from agent.effects.protocol import WriteResult
from agent.models import FlowMeta, StepInput
from agent.persistence.models import MissionConfig, MissionState

ALL_KINDS = (EDIT_WHOLE_FILE, EDIT_SYMBOLS, EDIT_INSERT, EDIT_FRAME, EDIT_DATA_OPS)

_BIG = "".join(f"def f{i}(x):\n    return x + {i}\n\n\n" for i in range(12))


def _repair_mission() -> MissionState:
    return MissionState(
        objective="fix the bug",
        status="active",
        config=MissionConfig(working_directory="/testbed", task_profile="repair"),
    )


# ── the table ─────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_an_elided_body_that_also_guts_the_file_is_refused_as_elided():
    """Elision runs before retention: the model is told its body is a summary
    (what it must change), not only that definitions went missing."""
    fx = MockEffects(files={"m.py": _BIG})
    body = "def f0(x):\n    return x\n# ... rest of the file unchanged\n"
    out = await write_edit(fx, EDIT_WHOLE_FILE, "m.py", body, body)
    assert (out.written, out.guard) == (False, "elision")
    assert fx._files["m.py"] == _BIG


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ALL_KINDS)
async def test_the_repair_guard_runs_on_every_kind(kind):
    fx = MockEffects(files={".github/workflows/ci.yml": "on: [push]\n"})
    out = await write_edit(
        fx,
        kind,
        ".github/workflows/ci.yml",
        "on: [pull_request]\n",
        "pull_request",
        repair_mode=True,
    )
    assert (out.written, out.guard) == (False, "repair")
    assert "config/CI/docs" in out.error
    assert fx._files[".github/workflows/ci.yml"] == "on: [push]\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ALL_KINDS)
async def test_the_elision_guard_runs_on_every_kind(kind):
    fx = MockEffects(files={"m.py": "x = 0\n"})
    out = await write_edit(
        fx, kind, "m.py", "x = 1\n", "x = 1  # (rest of file unchanged)"
    )
    assert (out.written, out.guard) == (False, "elision")
    assert "rest of file unchanged" in out.error
    assert fx._files["m.py"] == "x = 0\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ALL_KINDS)
async def test_retention_runs_on_whole_file_writes_only(kind):
    """A 12-function file replaced by one line: a gut as a whole-file write,
    an ordinary result for a splice (it keeps what it does not touch)."""
    fx = MockEffects(files={"m.py": _BIG})
    out = await write_edit(fx, kind, "m.py", "x = 1\n", "x = 1\n", repair_mode=False)
    if kind == EDIT_WHOLE_FILE:
        assert (out.written, out.guard) == (False, "retention")
    else:
        assert out.written, out.error


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind, path, bad, existing, said",
    [
        (EDIT_WHOLE_FILE, "pyproject.toml", "[project\n", None, "Scaffold parse floor"),
        (EDIT_DATA_OPS, "ci.yaml", "a: [unclosed\n", "a: 1\n", "would not parse"),
        (EDIT_INSERT, "m.py", "def f(:\n", "x = 1\n", "invalid syntax when spliced"),
        (EDIT_FRAME, "m.py", "def f(:\n", "x = 1\n", "parse error after splice"),
        (EDIT_SYMBOLS, "m.py", "def f(:\n", "x = 1\n", "Python parse floor"),
        (EDIT_LINE_REMOVAL, "m.py", "def f(:\n", "x = 1\n", "Python parse floor"),
    ],
)
async def test_each_kind_runs_its_own_syntax_check(kind, path, bad, existing, said):
    fx = MockEffects(files={path: existing} if existing else {})
    out = await write_edit(fx, kind, path, bad, "", repair_mode=False)
    assert (out.written, out.guard) == (False, "syntax")
    assert said in out.error


@pytest.mark.asyncio
async def test_rewritten_symbols_into_an_already_broken_file_still_write():
    """The symbols kind stands down when the file on disk did not parse either:
    the rewrite turn keeps a splice whose error lies elsewhere in the file."""
    fx = MockEffects(files={"m.py": "def 8_bad(:\n"})
    out = await write_edit(fx, EDIT_SYMBOLS, "m.py", "def 8_bad(:\nx = 1\n", "x = 1")
    assert out.written


@pytest.mark.asyncio
async def test_a_failed_write_is_reported_as_the_write_guard():
    class _Refusing(MockEffects):
        async def write_file(self, path, content):
            return WriteResult(success=False, path=path, error="disk full")

    out = await write_edit(_Refusing(), EDIT_INSERT, "m.py", "x = 1\n", "x = 1")
    assert (out.written, out.guard, out.error) == (False, "write", "disk full")
    # A whole-file writer names the file the effects refused.
    ok, err = await guarded_write_file(_Refusing(), "m.py", "x = 1\n")
    assert (ok, err) == (False, "Write failed for m.py: disk full")


# ── the elision markers ───────────────────────────────────────────────


def test_unchanged_joins_the_markers_and_matching_ignores_case():
    assert "(unchanged)" in ELISION_MARKERS
    assert elision_marker("    # helpers (UNCHANGED)\n", "") == "(unchanged)"
    assert elision_marker("# Rest Of File Unchanged", "") == "rest of file unchanged"


# G1 (audit 2026-12-13): a file whose own code says "(unchanged)" could not be
# rewritten whole: every write was refused as "a SUMMARY of a file" until the
# turn budget ran out. Owner's ruling: a marker counts as elision only if the
# text being replaced does not already hold that same marker line; every other
# file is held as strictly as before.
_CLI = (
    "def render(changed):\n"
    '    return "updated" if changed else "(unchanged)"\n'
    "\n"
    "\n"
    "def main():\n"
    "    print(render(True))\n"
)
_CLI_EDITED = _CLI.replace("render(True)", "render(False)")
_OWN_LINE = '    return "updated" if changed else "(unchanged)"\n'
# The same marker on a line the file does not hold.
_NEW_LINE = "    # helpers (unchanged)\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ALL_KINDS)
async def test_a_marker_line_the_file_already_holds_is_its_code(kind):
    whole = kind == EDIT_WHOLE_FILE
    fx = MockEffects(files={"cli.py": _CLI})
    kept = await write_edit(
        fx, kind, "cli.py", _CLI_EDITED, _CLI_EDITED if whole else _OWN_LINE
    )
    assert kept.written, kept.error
    assert fx._files["cli.py"] == _CLI_EDITED

    fx = MockEffects(files={"cli.py": _CLI})
    added = _CLI_EDITED + _NEW_LINE
    out = await write_edit(fx, kind, "cli.py", added, added if whole else _NEW_LINE)
    assert (out.written, out.guard) == (False, "elision")
    assert "'(unchanged)'" in out.error
    assert fx._files["cli.py"] == _CLI


@pytest.mark.asyncio
async def test_a_new_file_holding_a_marker_is_still_refused():
    fx = MockEffects(files={})
    ok, err = await guarded_write_file(fx, "cli.py", _CLI)
    assert ok is False and err
    assert "cli.py" not in fx._files


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "on_disk, proposal, recorded",
    [
        ({"cli.py": _CLI}, _CLI_EDITED, True),
        ({"cli.py": _CLI}, _CLI_EDITED + _NEW_LINE, False),
        ({}, _CLI_EDITED, False),
    ],
    ids=["the file's own line", "a new marker line", "no file on disk"],
)
async def test_propose_fix_holds_the_same_rule(on_disk, proposal, recorded):
    from agent.actions.escalation_actions import action_escalation_propose

    raw = f"```python\n# === FILE: cli.py ===\n{proposal}```\n"
    si = StepInput(
        context={"inference_response": raw, "escalation_choice_arg": "cli.py"},
        meta=FlowMeta(flow_name="escalate", step_id="do_propose"),
        effects=MockEffects(files=on_disk),
    )
    out = await action_escalation_propose(si)
    assert ("proposed" in out.result) is recorded
    assert ("ABBREVIATED" in str(out.context_updates)) is not recorded


@pytest.mark.asyncio
async def test_escalation_propose_uses_the_shared_check():
    """propose_fix refuses what the write path refuses: "(unchanged)" (which
    escalation's own list had and the write path's lacked) and any case."""
    from agent.actions.escalation_actions import action_escalation_propose

    for marker in ("# setup (unchanged)", "# Rest of the file omitted"):
        fx = MockEffects()
        raw = f"```python\n# === FILE: m.py ===\nx = 1\n{marker}\n```\n"
        si = StepInput(
            context={"inference_response": raw, "escalation_choice_arg": "m.py"},
            meta=FlowMeta(flow_name="escalate", step_id="do_propose"),
            effects=fx,
        )
        out = await action_escalation_propose(si)
        assert "proposed" not in out.result, marker
        assert "ABBREVIATED" in str(out.context_updates), marker


# ── the splice writers through the one path ───────────────────────────


def _data_si(fx, path, text, authored="") -> StepInput:
    return StepInput(
        params={"target_file_path": path},
        context={"data_patched_text": text, "data_ops_authored": authored},
        meta=FlowMeta(flow_name="data_patch", step_id="apply_ops"),
        effects=fx,
    )


@pytest.mark.asyncio
async def test_a_repair_mission_refuses_a_data_ops_edit_of_ci_yaml():
    """The hole the guard had: data_patch edits YAML, and the repair guard's
    config/CI list is mostly YAML (pytest-10081 leaked .github/workflows/ci.yml)."""
    ci = ".github/workflows/ci.yml"
    fx = MockEffects(mission=_repair_mission(), files={ci: "on: [push]\n"})
    out = await action_apply_data_ops(_data_si(fx, ci, "on: [pull_request]\n"))
    assert out.result["status"] == "full_rewrite_requested"
    assert fx._files[ci] == "on: [push]\n"
    assert fx.call_count("write_file") == 0


@pytest.mark.asyncio
async def test_a_data_ops_edit_outside_a_repair_mission_writes():
    ci = ".github/workflows/ci.yml"
    fx = MockEffects(files={ci: "on: [push]\n"})
    out = await action_apply_data_ops(_data_si(fx, ci, "on: [pull_request]\n"))
    assert out.result["status"] == "success"
    assert fx._files[ci] == "on: [pull_request]\n"


@pytest.mark.asyncio
async def test_data_ops_values_are_the_authored_text():
    """translate_ops publishes the values its ops write; apply_ops refuses an
    elided value and ignores a marker already in the file."""
    world = "# rooms (unchanged)\nrooms:\n- id: hall\n"
    ops = {"ops": [{"op": "set", "path": "/rooms/0/id", "value": "foyer"}]}
    fx = MockEffects(inference_responses=[json.dumps(ops)], files={"w.yaml": world})
    si = StepInput(
        params={
            "target_file_path": "w.yaml",
            "file_content": world,
            "change_spec": "",
            "flow_directive": "",
        },
        context={},
        meta=FlowMeta(flow_name="data_patch", step_id="translate_ops"),
        effects=fx,
    )
    tr = await action_translate_data_ops_turn(si)
    assert tr.context_updates["data_ops_authored"] == "foyer"
    patched = tr.context_updates["data_patched_text"]
    out = await action_apply_data_ops(_data_si(fx, "w.yaml", patched, "foyer"))
    assert out.result["status"] == "success", out.observations

    elided = "(rest of the file unchanged)"
    out = await action_apply_data_ops(_data_si(fx, "w.yaml", world + "x: 1\n", elided))
    assert out.result["status"] == "full_rewrite_requested"
    assert "Elision guard: the data values" in out.observations


def _insert_si(fx, file_content, response) -> StepInput:
    return StepInput(
        context={
            "file_path": "m.py",
            "file_content": file_content,
            "symbol_table": [],
            "target_symbol": "added",
            "inference_response": response,
        },
        meta=FlowMeta(flow_name="add_symbol", step_id="insert"),
        effects=fx,
    )


_HOST = "import os\n\n# settings (unchanged)\nLIMIT = 3\n\n\ndef keep():\n    return LIMIT\n"


@pytest.mark.asyncio
async def test_a_splice_fragment_with_a_marker_is_refused():
    from agent.actions.ast_actions import action_insert_new_symbol

    fx = MockEffects(files={"m.py": _HOST})
    elided = (
        "```python\ndef added():\n    # (rest of file unchanged)\n    return 1\n```"
    )
    out = await action_insert_new_symbol(_insert_si(fx, _HOST, elided))
    assert out.result["inserted"] is False
    assert "Elision guard: the new symbol" in out.observations
    assert fx._files["m.py"] == _HOST


@pytest.mark.asyncio
async def test_a_marker_in_the_surrounding_code_does_not_block_a_splice():
    from agent.actions.ast_actions import action_insert_new_symbol

    fx = MockEffects(files={"m.py": _HOST})
    clean = "```python\ndef added():\n    return 1\n```"
    out = await action_insert_new_symbol(_insert_si(fx, _HOST, clean))
    assert out.result["inserted"] is True, out.observations
    assert "def added():" in fx._files["m.py"]
    assert "# settings (unchanged)" in fx._files["m.py"]


@pytest.mark.asyncio
async def test_insert_reports_a_failed_write():
    """The insert used to read `.ok` off the write result, which has
    `.success`: a refused write reported the symbol inserted."""
    from agent.actions.ast_actions import action_insert_new_symbol

    class _Refusing(MockEffects):
        async def write_file(self, path, content):
            return WriteResult(success=False, path=path, error="read-only")

    out = await action_insert_new_symbol(
        _insert_si(_Refusing(), _HOST, "```python\ndef added():\n    return 1\n```")
    )
    assert out.result["inserted"] is False
    assert out.observations == "insert_new_symbol: write_file failed: read-only"


@pytest.mark.asyncio
async def test_rewritten_symbols_are_checked_and_their_file_is_not():
    from agent.actions.ast_actions import action_write_patched_file

    def si(fx, body):
        return StepInput(
            context={
                "file_path": "m.py",
                "file_content_updated": _HOST.replace("return LIMIT", body),
                "already_rewritten": {"m.py:keep": f"def keep():\n    {body}\n"},
            },
            meta=FlowMeta(flow_name="patch", step_id="write_patched_file"),
            effects=fx,
        )

    fx = MockEffects(files={"m.py": _HOST})
    out = await action_write_patched_file(si(fx, "return LIMIT + 1"))
    assert out.result["write_success"] is True

    fx = MockEffects(files={"m.py": _HOST})
    out = await action_write_patched_file(
        si(fx, "pass  # body unchanged from the original")
    )
    assert out.result["write_success"] is False
    assert "Elision guard: the rewritten symbol" in out.observations
    assert fx._files["m.py"] == _HOST


@pytest.mark.asyncio
async def test_a_frame_is_checked_on_the_lines_the_model_wrote():
    from agent.actions.frame_actions import action_splice_frame, build_frame

    frame, preserved, ok, _ = build_frame("m.py", _HOST)
    assert ok

    def si(fx, model_frame):
        return StepInput(
            context={
                "target_file_path": "m.py",
                "model_frame": model_frame,
                "preserved_bodies": preserved,
                "frame_text": frame,
            },
            meta=FlowMeta(flow_name="patch_module", step_id="splice"),
            effects=fx,
        )

    # The shown frame already says "(unchanged)": copying it is not elision.
    fx = MockEffects(files={"m.py": _HOST})
    out = await action_splice_frame(
        si(fx, frame.replace("import os\n", "import os\nimport re\n"))
    )
    assert out.result["status"] == "success", out.observations
    assert "import re" in fx._files["m.py"]

    fx = MockEffects(files={"m.py": _HOST})
    elided = frame.replace("import os\n", "import os\n# ... rest of the imports\n")
    out = await action_splice_frame(si(fx, elided))
    assert out.result["status"] == "full_rewrite_requested"
    assert out.result["splice_failed"] is True
    assert "Elision guard: the module frame" in out.observations
    assert fx._files["m.py"] == _HOST
