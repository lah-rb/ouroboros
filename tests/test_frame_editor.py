"""Module-frame editor: module-fix routing + frame build/splice + actions.

check_module_fix is a pure reader of the diagnosis's structured module_fix
declaration (kind + literal module_statement) — no heuristic extraction from
prose, and any file type (a Python/Go/JS-TS import, a shell shebang/source/set).
The build/splice core is corruption-critical (it preserves real function
bodies), so it's tested hard: round-trip fidelity, and every mismatch path must
signal a safe fallback rather than write a broken file.
"""

import asyncio

from agent.actions.frame_actions import (
    _import_present,
    action_check_module_fix,
    action_splice_frame,
    build_frame,
    splice_frame,
)
from agent.models import StepInput

SRC = '''"""Game entry point."""
import json

CONST = 5


def run_game() -> None:
    world_path = "data/world.yaml"
    if not os.path.exists(world_path):
        raise FileNotFoundError(world_path)
    print("playing")


class Helper:
    def go(self):
        return 1


if __name__ == "__main__":
    run_game()
'''


def test_import_present_idempotency():
    assert _import_present("import os\nimport sys\n", "import os") is True
    assert _import_present("import sys\n", "import os") is False
    assert (
        _import_present("from pathlib import Path\n", "from pathlib import Path")
        is True
    )


# ── build_frame ──────────────────────────────────────────────────────
def test_build_frame_preserves_bodies_and_elides():
    frame, preserved, ok, _ = build_frame("main.py", SRC)
    assert ok
    assert set(preserved) == {"run_game", "Helper"}
    # frame keeps module-level lines, elides bodies
    assert '"""Game entry point."""' in frame
    assert "import json" in frame
    assert "CONST = 5" in frame
    assert 'if __name__ == "__main__":' in frame
    assert "raise FileNotFoundError" not in frame  # body elided
    assert "def go(self)" not in frame  # class body elided
    # preserved bodies are the real source
    assert "raise FileNotFoundError(world_path)" in preserved["run_game"]
    assert "def go(self)" in preserved["Helper"]


def test_build_frame_duplicate_names_bails():
    dup = "def f():\n    return 1\n\n\ndef f():\n    return 2\n"
    _, _, ok, reason = build_frame("d.py", dup)
    assert ok is False and "duplicate" in reason


def test_build_frame_no_symbols_is_passthrough():
    script = '"""doc"""\nimport json\nprint(json.dumps({}))\n'
    frame, preserved, ok, _ = build_frame("s.py", script)
    assert ok and preserved == {} and frame == script


# ── splice_frame ─────────────────────────────────────────────────────
def test_splice_round_trip_with_added_import():
    frame, preserved, _, _ = build_frame("main.py", SRC)
    edited = frame.replace("import json\n", "import json\nimport os\n")
    content, ok, _ = splice_frame(edited, preserved)
    assert ok
    assert "import os" in content
    assert "raise FileNotFoundError(world_path)" in content  # body restored
    assert "def go(self)" in content
    import ast

    ast.parse(content)  # must parse


def test_splice_missing_sentinel_fails():
    frame, preserved, _, _ = build_frame("main.py", SRC)
    # drop the Helper sentinel line entirely
    edited = "\n".join(ln for ln in frame.splitlines() if "Helper" not in ln)
    _, ok, reason = splice_frame(edited, preserved)
    assert ok is False and "missing" in reason


def test_splice_unknown_sentinel_fails():
    frame, preserved, _, _ = build_frame("main.py", SRC)
    edited = frame + "# ⟦OUROBOROS-SYMBOL ghost⟧ def ghost():\n"
    _, ok, reason = splice_frame(edited, preserved)
    assert ok is False and "unknown" in reason


def test_splice_parse_error_fails():
    frame, preserved, _, _ = build_frame("main.py", SRC)
    # break module-level syntax around the sentinels
    edited = frame.replace("CONST = 5", "CONST = (5")
    _, ok, reason = splice_frame(edited, preserved)
    assert ok is False and "parse error" in reason


# ── actions ──────────────────────────────────────────────────────────
class _FakeWrite:
    def __init__(self):
        self.written = {}

    async def write_file(self, path, content):
        self.written[path] = content

        class R:
            success = True
            path = ""
            error = None

        return R()


def _check(kind="", module_statement="", file_content=SRC, target="main.py"):
    si = StepInput(
        params={
            "target_file_path": target,
            "file_content": file_content,
            "diagnosis_kind": kind,
            "module_statement": module_statement,
            "module_operation": "",
            "target_symbol": "",
        }
    )
    return asyncio.run(action_check_module_fix(si))


def test_check_declared_valid_routes_true():
    out = _check(kind="module_fix", module_statement="import os")
    assert out.result["is_module_fix"] is True
    assert out.context_updates["module_statement"] == "import os"
    assert "import os" in out.context_updates["module_directive"]


def test_check_declared_from_import_routes_true():
    out = _check(kind="module_fix", module_statement="from pathlib import Path")
    assert out.result["is_module_fix"] is True
    assert out.context_updates["module_statement"] == "from pathlib import Path"


def test_check_not_declared_is_false_even_with_statement():
    # Only honored when the diagnosis explicitly declared module_fix —
    # a literal statement riding another kind does not trigger routing.
    out = _check(kind="fix", module_statement="import os")
    assert out.result["is_module_fix"] is False
    assert out.context_updates["module_statement"] == ""


def test_check_declared_missing_statement_falls_through():
    out = _check(kind="module_fix", module_statement="")
    assert out.result["is_module_fix"] is False
    assert "unusable" in out.observations


def test_check_declared_prose_statement_falls_through():
    # On a .py target the statement must parse as Python; prose does not.
    out = _check(
        kind="module_fix",
        module_statement="add an import for InventoryCommand at the top",
    )
    assert out.result["is_module_fix"] is False
    assert "unusable" in out.observations


def test_check_declared_multiline_block_routes_true():
    # A multi-line module-level block (e.g. a Go import group) now routes — the
    # old single-statement restriction is gone; splice validates the result.
    block = 'import (\n\t"fmt"\n\t"os"\n)'
    out = _check(
        kind="module_fix",
        module_statement=block,
        file_content="package main\n\nfunc main() {}\n",
        target="main.go",
    )
    assert out.result["is_module_fix"] is True
    assert out.context_updates["module_statement"] == block


def test_check_declared_already_present_is_false():
    out = _check(
        kind="module_fix",
        module_statement="import os",
        file_content="import os\n" + SRC,
    )
    assert out.result["is_module_fix"] is False
    assert "already present" in out.observations


def test_check_declared_shell_target_routes_true():
    # The .py gate is gone: a shell shebang on a .sh script now routes to the
    # frame editor (was a hard non-Python fall-through).
    out = _check(
        kind="module_fix",
        module_statement="#!/usr/bin/env bash",
        file_content="echo hi\n",
        target="setup.sh",
    )
    assert out.result["is_module_fix"] is True
    assert "#!/usr/bin/env bash" in out.context_updates["module_directive"]


def test_action_splice_frame_success_writes():
    frame, preserved, _, _ = build_frame("main.py", SRC)
    edited = frame.replace("import json\n", "import json\nimport os\n")
    fx = _FakeWrite()
    si = StepInput(
        context={
            "target_file_path": "main.py",
            "model_frame": edited,
            "preserved_bodies": preserved,
        },
        effects=fx,
    )
    out = asyncio.run(action_splice_frame(si))
    assert out.result["status"] == "success"
    assert "import os" in fx.written["main.py"]
    assert "raise FileNotFoundError(world_path)" in fx.written["main.py"]


def test_action_splice_frame_failure_falls_back():
    _, preserved, _, _ = build_frame("main.py", SRC)
    fx = _FakeWrite()
    si = StepInput(
        context={
            "target_file_path": "main.py",
            "model_frame": "import os\n# ⟦OUROBOROS-SYMBOL ghost⟧ x\n",
            "preserved_bodies": preserved,
        },
        effects=fx,
    )
    out = asyncio.run(action_splice_frame(si))
    assert out.result.get("splice_failed") is True
    assert out.result["status"] == "full_rewrite_requested"
    assert fx.written == {}  # nothing written on failure


def test_check_guidance_comments_stripped_from_splice():
    # Diagnoses smuggle multi-part instructions into module_statement as
    # comments (2026-07-16 bossgame circular-import loop wrote them into the
    # file verbatim). Only executable lines reach the splice; the guidance
    # rides the directive instead.
    stmt = (
        "ITEMS = {}\n"
        "# Inside GameEngine.__init__, after self._static_items is set:\n"
        "#   global ITEMS\n"
        "#   ITEMS = self._static_items"
    )
    out = _check(kind="module_fix", module_statement=stmt)
    assert out.result["is_module_fix"] is True
    assert out.context_updates["module_statement"] == "ITEMS = {}"
    directive = out.context_updates["module_directive"]
    assert "global ITEMS" in directive


def test_check_comments_only_statement_falls_through():
    out = _check(
        kind="module_fix",
        module_statement="# add ITEMS here, then mutate it inside __init__",
    )
    assert out.result["is_module_fix"] is False
    assert "unusable" in out.observations


def test_check_symbol_continue_flag_set_and_cleared():
    # No symbol named → no continuation.
    out = _check(kind="module_fix", module_statement="import os")
    assert out.context_updates["module_fix_symbol_continue"] is False
    # Symbol named alongside the module line → multi-part continuation.
    si = StepInput(
        params={
            "target_file_path": "main.py",
            "file_content": SRC,
            "diagnosis_kind": "module_fix",
            "module_statement": "import os",
            "module_operation": "",
            "target_symbol": "GameEngine.__init__",
        }
    )
    out2 = asyncio.run(action_check_module_fix(si))
    assert out2.result["is_module_fix"] is True
    assert out2.context_updates["module_fix_symbol_continue"] is True
    # Fall-through paths clear the flag.
    out3 = _check(kind="fix", module_statement="import os")
    assert out3.context_updates["module_fix_symbol_continue"] is False


def test_check_shell_shebang_not_treated_as_guidance():
    # Comment-stripping is Python-only: in shell files a leading-# line can
    # BE the fix (shebang).
    out = _check(
        kind="module_fix",
        module_statement="#!/usr/bin/env bash",
        file_content="echo hi\n",
        target="run.sh",
    )
    assert out.result["is_module_fix"] is True
    assert out.context_updates["module_statement"] == "#!/usr/bin/env bash"


# ── An import that is present but in the wrong place ─────────────────
#
# check_module_fix declined any module_fix whose line was present anywhere,
# so an `import re` below a class (ruff E402) could never reach the one editor
# that can move a module-level line (GLM rerun, tier_20261207-104917, c3-c12).
# Decline now means "bound once, in the import block".

PARSER = '''"""Parse commands."""
import json


class Parser:
    def parse(self, text):
        return re.split(r"\\s+", text)


import re
'''

PARSER_FIXED = '''"""Parse commands."""
import json
import re


class Parser:
    def parse(self, text):
        return re.split(r"\\s+", text)
'''


def test_import_placement_reads_the_import_block():
    from agent.actions.frame_actions import ImportPlacement, import_placement

    assert import_placement("p.py", PARSER, "import re") is ImportPlacement.MISPLACED
    assert import_placement("p.py", PARSER_FIXED, "import re") is (
        ImportPlacement.PLACED
    )
    assert import_placement("p.py", PARSER_FIXED + "import re\n", "import re") is (
        ImportPlacement.DUPLICATED
    )
    assert import_placement("p.py", PARSER, "import os") is ImportPlacement.MISSING
    # The docstring, `from __future__`, dunders and a TYPE_CHECKING block are
    # all part of the block; the first other statement ends it.
    head = (
        '"""Doc."""\nfrom __future__ import annotations\n__all__ = ["X"]\n'
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import os\n"
    )
    assert import_placement("p.py", head + "import re\nX = 1\n", "import re") is (
        ImportPlacement.PLACED
    )
    assert import_placement("p.py", head + "X = 1\nimport re\n", "import re") is (
        ImportPlacement.MISPLACED
    )
    # Not an answer: another language, a statement that is not an import.
    assert import_placement("p.go", PARSER, "import re") is None
    assert import_placement("p.py", PARSER, "X = 1") is None


def test_check_an_import_below_a_class_is_routed_to_be_moved():
    out = _check(kind="module_fix", module_statement="import re", file_content=PARSER)
    assert out.result["is_module_fix"] is True
    directive = out.context_updates["module_directive"]
    assert "`import re`" in directive


def test_check_an_import_bound_twice_is_routed_to_keep_one():
    out = _check(
        kind="module_fix",
        module_statement="import re",
        file_content=PARSER_FIXED + "\nimport re\n",
    )
    assert out.result["is_module_fix"] is True
    assert "`import re`" in out.context_updates["module_directive"]


def test_check_an_import_already_in_the_block_is_declined():
    out = _check(
        kind="module_fix", module_statement="import re", file_content=PARSER_FIXED
    )
    assert out.result["is_module_fix"] is False
    assert "already present in the import block" in out.observations


def _run_patch_module(content, model_frame):
    """The real patch_module flow over one file, the model's frame scripted."""
    from agent.actions.registry import build_action_registry
    from agent.effects.mock import MockEffects
    from agent.runtime import execute_flow
    from tests.conftest import load_compiled_flow

    flow = load_compiled_flow("patch_module")
    check = _check(
        kind="module_fix", module_statement="import re", file_content=content
    )
    fx = MockEffects(
        files={"parser.py": content},
        inference_responses=[f"```python\n{model_frame}```"],
    )
    result = asyncio.run(
        execute_flow(
            flow_def=flow,
            inputs={
                "target_file_path": "parser.py",
                "file_content": content,
                "flow_directive": "fix lint",
                "module_directive": check.context_updates["module_directive"],
                "module_statement": check.context_updates["module_statement"],
                "change_spec": "",
                "root_cause": "",
            },
            action_registry=build_action_registry(),
            effects=fx,
            flow_registry={},
        )
    )
    return result, fx


def test_an_import_below_a_class_is_hoisted_once():
    from agent.actions.frame_actions import ImportPlacement, import_placement

    frame, _, _, _ = build_frame("parser.py", PARSER)
    moved = frame.replace("import json\n", "import json\nimport re\n", 1)
    moved = moved[: moved.rindex("import re")].rstrip("\n") + "\n"
    result, fx = _run_patch_module(PARSER, moved)
    assert result.status == "success"
    written = fx._files["parser.py"]
    assert written.count("import re") == 1
    assert import_placement("parser.py", written, "import re") is (
        ImportPlacement.PLACED
    )
    assert 'return re.split(r"\\s+", text)' in written


def test_a_frame_edit_that_leaves_the_import_twice_is_refused():
    frame, _, _, _ = build_frame("parser.py", PARSER)
    doubled = frame.replace("import json\n", "import json\nimport re\n", 1)
    result, fx = _run_patch_module(PARSER, doubled)
    assert result.status == "full_rewrite_requested"
    assert fx._files["parser.py"] == PARSER  # nothing written


# ── An import a symbol edit needs ────────────────────────────────────
#
# The symbol edits splice one symbol where it goes, so they used to forbid
# imports and offer no way to add one: a change that needed one shipped a
# NameError (GLM placement, tier_20261206-213314, c22). A reply's leading
# import lines are now taken off the symbol and sent through the module-frame
# editor by file_ops (next_import_fix -> run_import_frame_edit).

HELPERS = '''"""Text helpers."""
import json


def dump(x):
    return json.dumps(x)
'''

SLUGIFY_REPLY = """```python
import re


def slugify(text):
    return re.sub(r"\\W+", "-", text).strip("-")
```"""


def test_split_leading_imports_takes_them_off_the_symbol():
    from agent.actions.frame_actions import split_leading_imports

    imports, rest = split_leading_imports(
        "m.py",
        "    import re\n    from x import (a,\n        b)\n\n    def f(self):\n        return 1\n",
    )
    assert imports == ["import re", "from x import (a,\n    b)"]
    assert rest == "def f(self):\n    return 1\n"
    # No leading import, another language, or no parse: unchanged.
    assert split_leading_imports("m.py", "def f():\n    import re\n") == (
        [],
        "def f():\n    import re\n",
    )
    assert split_leading_imports("m.go", "import re\n") == ([], "import re\n")


def test_split_leading_imports_reads_an_import_at_column_0_above_an_indented_method():
    """The rewrite prompts ask for both at once: the method at its indentation
    in the file, and a needed import first, at column 0. Read as one module
    that reply does not parse (the method is an unexpected indent under the
    import), and it used to come back whole: the splice then refused the
    method with "unexpected indent", three times running on one goal
    (2026-12-19, a rewrite of a method that needed `random`)."""
    from agent.actions.frame_actions import split_leading_imports

    method = (
        "    def _flee(self):\n"
        "        if random.random() < 0.5:\n"
        "            return 'away'\n"
        "        return 'blocked'\n"
    )
    dedented = (
        "def _flee(self):\n"
        "    if random.random() < 0.5:\n"
        "        return 'away'\n"
        "    return 'blocked'\n"
    )
    # The two shapes the model sent, with and without a blank line between.
    assert split_leading_imports("m.py", "import random\n" + method) == (
        ["import random"],
        dedented,
    )
    assert split_leading_imports("m.py", "import random\n\n" + method) == (
        ["import random"],
        dedented,
    )
    # An import that runs over several lines, and a comment between the two.
    assert split_leading_imports(
        "m.py",
        "from x import (\n    a,\n    b,\n)\n# for the roll\nimport random\n" + method,
    ) == (["from x import (\n    a,\n    b,\n)", "import random"], dedented)
    # What is under the imports must itself parse, or nothing is taken off.
    broken = "import random\n    def _flee(self):\n        return (\n"
    assert split_leading_imports("m.py", broken) == ([], broken)
    # A line that begins with an import and goes on is not an import to lift.
    mixed = "import random; x = 1\n" + method
    assert split_leading_imports("m.py", mixed) == ([], mixed)


def test_a_patch_reply_with_an_import_rewrites_only_the_symbol():
    from agent.actions.ast_actions import action_rewrite_symbol_turn
    from agent.effects.mock import MockEffects
    from agent.models import FlowMeta

    body = "def f(x):\n    return x\n"
    fx = MockEffects(
        inference_responses=[
            "```python\nimport re\n\ndef f(x):\n    return re.escape(x)\n```"
        ]
    )
    session_id = asyncio.run(fx.start_inference_session())
    out = asyncio.run(
        action_rewrite_symbol_turn(
            StepInput(
                context={
                    "edit_session_id": session_id,
                    "current_symbol": {
                        "name": "f",
                        "kind": "function",
                        "body": body,
                        "line": 1,
                        "end_line": 2,
                    },
                    "file_content": body,
                    "needed_imports": [{"file": "other.py", "statement": "import os"}],
                },
                params={"file_path": "mod.py"},
                meta=FlowMeta(flow_name="patch", step_id="rewrite_symbol"),
                effects=fx,
            )
        )
    )
    assert out.result["rewrite_success"] is True
    assert out.context_updates["file_content_updated"] == (
        "def f(x):\n    return re.escape(x)\n"
    )
    assert out.context_updates["needed_imports"] == [
        {"file": "other.py", "statement": "import os"},
        {"file": "mod.py", "statement": "import re"},
    ]


class _FrameEditingEffects:
    """MockEffects whose second model call edits the frame of the file as
    it stands on disk: it adds `import re` after `import json`."""

    def __new__(cls, files, symbol_reply):
        from agent.effects.mock import MockEffects

        class _Fx(MockEffects):
            async def run_inference(self, prompt, config_overrides=None):
                if not getattr(self, "_answered", False):
                    self._answered = True
                    self._inference_responses = [symbol_reply]
                    return await super().run_inference(prompt, config_overrides)
                frame, _, _, _ = build_frame("helpers.py", self._files["helpers.py"])
                edited = frame.replace("import json\n", "import json\nimport re\n", 1)
                self._inference_responses = [f"```python\n{edited}```"]
                self._inference_index = 0
                return await super().run_inference(prompt, config_overrides)

        return _Fx(files=files)


def test_a_symbol_edit_that_needs_a_new_import_lands_both():
    """file_ops' real run_add_symbol, next_import_fix and run_import_frame_edit
    over the real add_symbol and patch_module flows: the function is inserted
    without its import line, and the import lands once, in the import block."""
    from agent.actions.ast_actions import _build_symbol_table
    from agent.actions.frame_actions import ImportPlacement, import_placement
    from agent.actions.registry import build_action_registry
    from agent.models import FlowDefinition
    from agent.runtime import execute_flow
    from tests.conftest import compiled_flow, entered_with, load_compiled_flow

    fo = compiled_flow("file_ops")
    terminal = {"action": "noop", "description": "end", "terminal": True}
    parent = FlowDefinition.model_validate(
        {
            "flow": "symbol_import_probe",
            "version": 1,
            "description": "file_ops' symbol edit and the import it asks for",
            "input": {
                "required": [],
                "optional": [
                    "target_file_path",
                    "flow_directive",
                    "target_symbol",
                    "file_context",
                    "working_directory",
                    "change_spec",
                ],
            },
            "steps": {
                "run_add_symbol": fo["steps"]["run_add_symbol"],
                "next_import_fix": fo["steps"]["next_import_fix"],
                "run_import_frame_edit": fo["steps"]["run_import_frame_edit"],
                "lookup_env": {**terminal, "status": "validated"},
                "compile_report_failure": {**terminal, "status": "reported_failed"},
            },
            "entry": "run_add_symbol",
        }
    )
    fx = _FrameEditingEffects({"helpers.py": HELPERS}, SLUGIFY_REPLY)
    result = asyncio.run(
        execute_flow(
            flow_def=entered_with(parent, "target_file", "symbol_table"),
            inputs={
                "target_file_path": "helpers.py",
                "target_file": {"content": HELPERS},
                "symbol_table": _build_symbol_table("helpers.py", HELPERS),
                "flow_directive": "add slugify",
                "target_symbol": "slugify",
                "change_spec": "add slugify(text) using re",
                "file_context": {},
                "working_directory": "",
            },
            action_registry=build_action_registry(),
            effects=fx,
            flow_registry={
                name: load_compiled_flow(name)
                for name in ("add_symbol", "patch_module")
            },
        )
    )
    assert result.status == "validated", result.steps_executed
    written = fx._files["helpers.py"]
    assert "def slugify(text):" in written
    assert written.count("import re") == 1
    assert import_placement("helpers.py", written, "import re") is (
        ImportPlacement.PLACED
    )
    assert result.steps_executed == [
        "run_add_symbol",
        "next_import_fix",
        "run_import_frame_edit",
        "next_import_fix",
        "lookup_env",
    ]
