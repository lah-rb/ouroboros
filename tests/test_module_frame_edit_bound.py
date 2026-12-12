"""One file_ops dispatch edits the module frame at most once.

FOUND in the lint-policy probe (2026-12-12, live3, F405-typo). A diagnosis
named the target `util.py:__all__` with kind module_fix and the line
`__all__ = ["label", "join"]`. check_module_fix routed to the frame editor
and, because a target was named, set the continue flag; the frame edit
succeeded; the re-read went to symbol routing, which sent the target (not a
symbol name) to the localization rung; the rung answered "module", the same
line; the frame editor ran again; the flag still said continue. 24 localize
and 25 frame turns in ONE dispatch, until the step guard.

The bound is typed state in the dispatch's context: the splice publishes
module_frame_edited, and after it extract_symbols continues only into a plain
symbol edit (the named symbol patched or added). Everything else goes to
validation with what was written. These tests run file_ops' real steps over
the real patch_module flow with canned replies; the exits of the module-fix
region are terminal stubs.
"""

from __future__ import annotations

import asyncio
import json
import re

import pytest

from agent.effects.mock import MockEffects
from agent.models import FlowDefinition

UTIL = '''"""Formatting helpers."""


def label(name, qty):
    return f"{name}={qty}"


def join(parts):
    return ", ".join(parts)
'''

ALL_LINE = '__all__ = ["label", "join"]'

# Where the module-fix region of file_ops hands over: a terminal stub each,
# whose status names the step.
EXITS = (
    "lookup_env",
    "compile_report_failure",
    "compile_report_bail",
    "run_rewrite",
    "run_patch",
    "run_add_symbol",
    "run_data_patch",
    "run_create",
    "next_import_fix",
)


def _file_ops_region() -> FlowDefinition:
    from tests.conftest import compiled_flow

    fo = compiled_flow("file_ops")
    end = {"action": "noop", "description": "end", "terminal": True}
    steps = dict(fo["steps"])
    for name in EXITS:
        steps[name] = {**end, "status": name}
    steps = {
        name: step
        for name, step in steps.items()
        if name
        in (
            "check_exists",
            "read_target",
            "check_module_fix",
            "run_module_frame_edit",
            "reread_after_module_fix",
            "extract_symbols",
            "run_localize",
            *EXITS,
        )
    }
    return FlowDefinition.model_validate(
        {**fo, "steps": steps, "entry": "check_exists", "returns": {}}
    )


class _Model(MockEffects):
    """Answers the two turns of the region the way the probe's model did: the
    frame editor puts `line` under the docstring (or returns the frame as it
    is when the line is there), the localization rung names the same line."""

    def __init__(self, files, line, localize_scope="module"):
        super().__init__(files=files)
        self.line = line
        self.localize_scope = localize_scope
        self.turns: list[str] = []

    async def run_inference(self, prompt, config_overrides=None, **kw):
        if "FRAME of a file" in prompt:
            self.turns.append("frame")
            frame = re.search(r"Frame:\n```[a-z]*\n(.*)```", prompt, re.S).group(1)
            if self.line not in frame:
                head, _, rest = frame.partition("\n")
                frame = f"{head}\n\n{self.line}\n{rest}"
            text = f"```python\n{frame}```"
        else:
            self.turns.append("localize")
            reply = {
                "target_symbol": "",
                "scope": self.localize_scope,
                "module_statement": self.line,
                "change_spec": "declare the exports",
            }
            text = f"```json\n{json.dumps(reply)}\n```"
        self._inference_responses = [text]
        self._inference_index = 0
        return await super().run_inference(prompt, config_overrides, **kw)


def _dispatch(fx, **inputs):
    from agent.actions.registry import build_action_registry
    from agent.runtime import execute_flow
    from tests.conftest import load_compiled_flow

    return asyncio.run(
        execute_flow(
            flow_def=_file_ops_region(),
            inputs={
                "mission_id": "m",
                "goal_id": "g",
                "target_file_path": "util.py",
                "flow_directive": "Fix the quality issue in util.py",
                **inputs,
            },
            action_registry=build_action_registry(),
            effects=fx,
            flow_registry={"patch_module": load_compiled_flow("patch_module")},
            max_steps=60,
        )
    )


def test_the_probe_cycle_ends_after_one_frame_edit():
    """F405-typo's dispatch: a module fix whose named target is not a symbol
    name. One frame edit, no localization, then validation with the edit."""
    fx = _Model({"util.py": UTIL}, ALL_LINE)
    result = _dispatch(
        fx,
        target_symbol="util.py:__all__",
        diagnosis_kind="module_fix",
        module_statement=ALL_LINE,
        change_spec="Add a module-level __all__ declaring label and join.",
    )
    assert result.status == "lookup_env", result.steps_executed
    assert fx.turns == ["frame"]
    assert result.steps_executed.count("run_module_frame_edit") == 1
    assert "run_localize" not in result.steps_executed
    assert fx._files["util.py"].count(ALL_LINE) == 1
    assert result.context["files_changed"] == ["util.py"]


def test_a_localized_module_line_is_edited_once():
    """The rung's way in: no module fix declared, a target that is not a
    symbol name. The rung runs once, the frame is edited once."""
    fx = _Model({"util.py": UTIL}, ALL_LINE)
    result = _dispatch(
        fx,
        target_symbol="util.py:__all__",
        diagnosis_kind="fix",
        change_spec="Add a module-level __all__ declaring label and join.",
    )
    assert result.status == "lookup_env", result.steps_executed
    assert fx.turns == ["localize", "frame"]


def test_the_second_half_of_a_multi_part_fix_still_lands():
    """A module line and a symbol that is defined once: the pass continues to
    the patch; a symbol the file does not define: to add_symbol."""
    for target, end in (("join", "run_patch"), ("slugify", "run_add_symbol")):
        fx = _Model({"util.py": UTIL}, "import re")
        result = _dispatch(
            fx,
            target_symbol=target,
            diagnosis_kind="module_fix",
            module_statement="import re",
            change_spec=f"use re in {target}",
        )
        assert result.status == end, (target, result.steps_executed)
        assert fx.turns == ["frame"]
        assert result.steps_executed.count("extract_symbols") == 1


UTIL_SEP = UTIL.replace(
    '"""Formatting helpers."""\n', '"""Formatting helpers."""\n\nfrom os import sep\n'
)
UTIL_TWICE = UTIL + (
    "\n\nclass Shelf:\n    def qty(self):\n        return 0\n\n"
    "    def qty(self):\n        return 1\n"
)


@pytest.mark.parametrize(
    "content, target, before",
    [
        # bound by an import, not defined: symbol routing's localization rung
        (UTIL_SEP, "sep", "run_localize"),
        # defined twice: symbol routing's whole-file rewrite
        (UTIL_TWICE, "Shelf.qty", "run_rewrite"),
    ],
    ids=["bound", "redefined"],
)
def test_after_the_frame_edit_a_target_that_is_not_plain_goes_to_validation(
    content, target, before
):
    """After the frame edit, a named target symbol routing would send to the
    rung or the whole-file rewrite goes to validation with what was written
    (before the bound: `before`)."""
    fx = _Model({"util.py": content}, "import re")
    result = _dispatch(
        fx,
        target_symbol=target,
        diagnosis_kind="module_fix",
        module_statement="import re",
        change_spec=f"use re in {target}",
    )
    assert result.status == "lookup_env", (before, result.steps_executed)
    assert fx.turns == ["frame"]
    assert "import re" in fx._files["util.py"]
