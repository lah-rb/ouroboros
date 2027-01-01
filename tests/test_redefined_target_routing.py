"""A diagnosed target defined more than once in its file goes to the
whole-file rewrite, not to the symbol patch.

In the lint-policy probe (2026-12-12) both F811 cases that went through patch
looped for 29 turns (F811-stub-wins, a real defect, and F811-placeholder-first):
patch rewrites one definition and cannot delete the other. The one that was
repaired (F811-second-copy) went through the whole-file rewrite. The route is
decided by a fact about the file (extract_symbols' target_symbol_redefined),
not by the lint code.
"""

from __future__ import annotations

import asyncio

import pytest

from agent.effects.mock import MockEffects
from agent.models import FlowDefinition

STUB_WINS = '''"""Reports over the store."""

from util import join, label


def smoke(store):
    return join(label(n, store.qty(n)) for n in store.names())


def other(store):
    return f"total={store.total()}"


def other(store):
    return "not implemented"
'''

ONE_COPY = STUB_WINS[: STUB_WINS.rindex("\n\ndef other")] + "\n"

CLASS_TWICE = """class Report:
    def title(self):
        return "stock"

    def title(self):
        return "TODO"
"""

ON_PURPOSE = """from typing import overload


class Item:
    @property
    def qty(self):
        return self._qty

    @qty.setter
    def qty(self, value):
        self._qty = value


@overload
def scale(x: int) -> int: ...
@overload
def scale(x: str) -> str: ...
def scale(x):
    return x
"""

CHANGE = "Remove the second definition of `other`; keep the first."
ENDS = (
    "run_add_symbol",
    "run_patch",
    "run_data_patch",
    "run_rewrite",
    "run_module_frame_edit",
    "run_localize",
)


def _routing_flow() -> FlowDefinition:
    """file_ops' real extract_symbols; each writer it can choose ends the
    probe with its own name as the status."""
    from tests.conftest import compiled_flow

    fo = compiled_flow("file_ops")
    end = {"action": "noop", "description": "end", "terminal": True}
    return FlowDefinition.model_validate(
        {
            "flow": "redefined_target_probe",
            "version": 1,
            "description": "file_ops' writer choice for a diagnosed target",
            "input": {
                "required": [],
                "optional": ["target_file_path", "target_symbol", "change_spec"],
            },
            "steps": {
                "extract_symbols": fo["steps"]["extract_symbols"],
                **{name: {**end, "status": name} for name in ENDS},
            },
            "entry": "extract_symbols",
        }
    )


def _route(path: str, content: str, target: str) -> str:
    from agent.actions.registry import build_action_registry
    from agent.runtime import execute_flow
    from tests.conftest import entered_with

    fx = MockEffects(files={path: content})
    result = asyncio.run(
        execute_flow(
            flow_def=entered_with(_routing_flow(), "target_file"),
            inputs={
                "target_file_path": path,
                "target_file": {"path": path, "content": content},
                "target_symbol": target,
                "change_spec": CHANGE,
            },
            action_registry=build_action_registry(),
            effects=fx,
        )
    )
    assert fx.call_count("run_inference") == 0
    return result.status


def test_a_target_defined_twice_goes_to_the_whole_file_rewrite():
    assert _route("feature.py", STUB_WINS, "other") == "run_rewrite"


def test_a_target_defined_once_still_goes_to_patch():
    assert _route("feature.py", ONE_COPY, "other") == "run_patch"
    assert _route("feature.py", STUB_WINS, "smoke") == "run_patch"


def test_a_method_defined_twice_in_its_class_goes_to_the_rewrite():
    assert _route("report.py", CLASS_TWICE, "Report.title") == "run_rewrite"


@pytest.mark.parametrize("target", ["Item.qty", "scale"])
def test_a_name_rebound_on_purpose_is_not_a_second_definition(target):
    """A property setter and overload stubs rebind the name by design; ruff
    does not report them, and patch keeps its target."""
    assert _route("item.py", ON_PURPOSE, target) == "run_patch"


def test_the_rewrite_is_given_the_diagnosis_change():
    """The patch showed the change ("## What must change"); on the way to the
    rewrite it must not be lost."""
    from tests.conftest import compiled_flow

    fo = compiled_flow("file_ops")["steps"]["run_rewrite"]["input_map"]
    assert fo["change_spec"] == {
        "$ref": "context.localized_change_spec",
        "fallback": [{"$ref": "input.change_spec"}, ""],
    }
    from agent.turn_renderer import TurnRenderer
    from tests.conftest import REPO_ROOT, load_compiled_flow

    turn = load_compiled_flow("rewrite").steps["generate_rewrite"].turn
    namespaces = {
        "input": {
            "flow_directive": "Fix the quality issue in feature.py",
            "target_file_path": "feature.py",
            "validation_errors": "feature.py:14: F811 Redefinition of unused `other`",
            "change_spec": CHANGE,
        },
        "context": {
            "target_file_content": STUB_WINS,
            "file_excerpts": "",
            "architecture_spec": "",
            "requested_symbols_block": "",
            "data_contract_block": "",
        },
        "meta": {},
    }
    title = next(
        s.title
        for s in turn.sections
        if s.ref is not None and s.ref.ref == "input.change_spec"
    )
    renderer = TurnRenderer(REPO_ROOT / "prompts")
    assert f"## {title}\n{CHANGE}" in renderer.render(turn, namespaces)
    namespaces["input"]["change_spec"] = ""
    assert f"## {title}" not in renderer.render(turn, namespaces)


def test_the_retention_guard_lets_a_rewrite_remove_the_copy():
    from agent.actions.file_ops_actions import EDIT_WHOLE_FILE, write_edit

    fx = MockEffects(files={"feature.py": STUB_WINS})
    out = asyncio.run(
        write_edit(
            fx, EDIT_WHOLE_FILE, "feature.py", ONE_COPY, ONE_COPY, repair_mode=False
        )
    )
    assert (out.written, out.guard, out.error) == (True, "", None)
