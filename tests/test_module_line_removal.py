"""A module-level line to remove or replace reaches a writer that can do it.

In the lint-policy probe (2026-12-12, F405-typo) the right fix took out a star
import: `from util import *` while `from util import join, label` stood below
it. Nothing on the code-fix path could: the module-frame editor only adds or
moves a line, the patch edits symbols, the import fix after a symbol edit only
adds. A diagnosis that said so in prose was planned as "add a line already
present", declined, and the dispatch patched the symbol it also named.

The diagnosis (diagnose_issue's conclusion, the batch triage) and the
localization rung now say what happens to the line in a typed field,
module_operation: add | remove | replace. remove and replace go to the
whole-file rewrite, which is given the directive naming the line and the
diagnosis's change.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from agent.effects.mock import MockEffects
from agent.models import FlowDefinition, StepInput
from agent.persistence.models import DirectiveReport, module_operation_of
from tests.conftest import dispatch_module_fix

FEATURE = '''"""Reports over the store."""

from util import *
from util import join, label


def smoke(store):
    return join(label(n, store.qty(n)) for n in store.names())


def other(store):
    return labels("total", store.total())
'''

STAR = "from util import *"
CHANGE = "Remove `from util import *` and call label, not labels, in other."


class _Localizer(MockEffects):
    """Answers the localization rung with a module-level line and an
    operation; any other turn is recorded and answered with nothing."""

    def __init__(self, files, reply):
        super().__init__(files=files)
        self.reply = reply
        self.turns: list[str] = []

    async def run_inference(self, prompt, config_overrides=None, **kw):
        self.turns.append("localize" if "## Symbols in" in prompt else "other")
        self._inference_responses = [f"```json\n{json.dumps(self.reply)}\n```"]
        self._inference_index = 0
        return await super().run_inference(prompt, config_overrides, **kw)


def _feature_dispatch(fx=None, **inputs):
    fx = fx or _Localizer({"feature.py": FEATURE}, {})
    result = dispatch_module_fix(
        fx,
        target_file_path="feature.py",
        flow_directive="Fix the quality issue in feature.py",
        **inputs,
    )
    return result, fx


@pytest.mark.parametrize(
    "operation, verb", [("remove", "Remove"), ("replace", "Replace")]
)
def test_a_line_to_take_out_goes_to_the_whole_file_rewrite(operation, verb):
    """The triage's diagnosis for F405-typo, with the operation typed: the
    dispatch goes to the rewrite with a directive naming the line, no model
    turn before it, and no symbol continuation (the rewrite makes the whole
    change). Before: the line was planned as an addition, declined as
    present, and the dispatch went to the patch of `other`."""
    result, fx = _feature_dispatch(
        target_symbol="other",
        diagnosis_kind="module_fix",
        module_statement=STAR,
        module_operation=operation,
        change_spec=CHANGE,
    )
    assert result.status == "run_rewrite", result.steps_executed
    assert fx.turns == []
    assert result.context["module_directive"].startswith(
        f"{verb} the module-level line `{STAR}`"
    )
    assert result.context["module_fix_symbol_continue"] is False


def test_a_line_to_remove_that_the_file_does_not_hold_is_declined():
    """Nothing to take out: the declaration falls through to symbol routing
    like any declined module fix."""
    result, _ = _feature_dispatch(
        target_symbol="other",
        diagnosis_kind="module_fix",
        module_statement="import os",
        module_operation="remove",
        change_spec=CHANGE,
    )
    assert result.status == "run_patch", result.steps_executed


def test_an_addition_still_goes_to_the_frame_editor():
    from agent.actions.frame_actions import action_check_module_fix

    out = asyncio.run(
        action_check_module_fix(
            StepInput(
                params={
                    "target_file_path": "feature.py",
                    "file_content": FEATURE,
                    "diagnosis_kind": "module_fix",
                    "module_statement": "import re",
                    "module_operation": "",
                }
            )
        )
    )
    assert out.result == {"is_module_fix": True, "module_operation": "add"}


def test_the_localization_rung_routes_a_line_to_remove_to_the_rewrite():
    """A target that is not a symbol name, and the rung names the line to
    take out: one localization turn, then the rewrite."""
    fx = _Localizer(
        {"feature.py": FEATURE},
        {
            "target_symbol": "",
            "scope": "module",
            "module_statement": STAR,
            "module_operation": "remove",
            "change_spec": "feature.py imports util's names explicitly",
        },
    )
    result, _ = _feature_dispatch(
        fx, target_symbol="feature.py:<module>", diagnosis_kind="fix"
    )
    assert result.status == "run_rewrite", result.steps_executed
    assert fx.turns == ["localize"]
    assert STAR in result.context["module_directive"]


def test_the_rewrite_is_shown_the_line():
    from agent.turn_renderer import TurnRenderer
    from tests.conftest import REPO_ROOT, compiled_flow, load_compiled_flow

    im = compiled_flow("file_ops")["steps"]["run_rewrite"]["input_map"]
    assert im["module_directive"] == {
        "$ref": "context.module_directive",
        "default": "",
    }
    turn = load_compiled_flow("rewrite").steps["generate_rewrite"].turn
    directive = f"Remove the module-level line `{STAR}` from this file."
    namespaces = {
        "input": {
            "flow_directive": "Fix the quality issue in feature.py",
            "target_file_path": "feature.py",
            "validation_errors": "feature.py:3: F403 `from util import *` used",
            "change_spec": CHANGE,
            "module_directive": directive,
        },
        "context": {"target_file_content": FEATURE},
        "meta": {},
    }
    title = next(
        s.title
        for s in turn.sections
        if s.ref is not None and s.ref.ref == "input.module_directive"
    )
    renderer = TurnRenderer(REPO_ROOT / "prompts")
    assert f"## {title}\n{directive}" in renderer.render(turn, namespaces)
    namespaces["input"]["module_directive"] = ""
    assert f"## {title}" not in renderer.render(turn, namespaces)


# ── The field from the diagnosis to file_ops ─────────────────────────


def test_module_operation_of_takes_the_named_values_only():
    for value in ("add", "remove", "replace"):
        assert module_operation_of(value) == value
    assert module_operation_of(" Remove ") == "remove"
    for value in (None, "", "delete", 3):
        assert module_operation_of(value) == "add"


def test_the_diagnosis_carries_the_operation_to_its_report():
    from agent.actions.diagnosis_session_actions import _conclude_diagnosis
    from agent.actions.diagnostic_actions import action_compile_diagnosis
    from agent.actions.reporting_actions import action_compile_directive_report

    conclusion = {
        "target_file": "feature.py",
        "target_symbol": "other",
        "root_cause": "a star import hides that labels is undefined",
        "change_spec": CHANGE,
        "kind": "module_fix",
        "module_statement": STAR,
        "module_operation": "replace",
        "recommended_flow": "file_ops",
    }
    concluded = asyncio.run(
        _conclude_diagnosis(MockEffects(), "", 0, inline_text=json.dumps(conclusion))
    )
    ctx = dict(concluded.context_updates)
    assert ctx["module_operation"] == "replace"
    compiled = asyncio.run(action_compile_diagnosis(StepInput(context=ctx)))
    diagnosis = compiled.context_updates["diagnosis"]
    assert diagnosis["module_operation"] == "replace"
    out = asyncio.run(
        action_compile_directive_report(
            StepInput(
                params={"flow_name": "diagnose_issue", "status": "success"},
                context={"diagnosis": diagnosis},
            )
        )
    )
    report = out.context_updates["directive_report"]
    report = report if isinstance(report, dict) else report.model_dump()
    assert report["module_operation"] == "replace"
    assert report["module_statement"] == STAR


def test_the_sweep_dispatches_the_operation_to_file_ops():
    from agent.actions.mission_actions import (
        _fileops_dispatch_from_quality_diagnosis,
    )
    from tests.conftest import compiled_flow

    report = DirectiveReport(
        flow="diagnose_batch",
        status="success",
        summary="star import",
        recommended_flow="file_ops",
        target_file="feature.py",
        target_symbol="other",
        change_spec=CHANGE,
        diagnosis_kind="module_fix",
        module_statement=STAR,
        module_operation="remove",
    )
    dispatch = _fileops_dispatch_from_quality_diagnosis(report, goal_id="g")
    assert dispatch["module_operation"] == "remove"
    body = compiled_flow("mission_control")["steps"]
    for step in ("dispatch_structural_fix", "dispatch_functional_fix"):
        im = body[step]["tail_call"]["input_map"]
        assert im["module_operation"] == {
            "$ref": "context.dispatch_config.module_operation",
            "default": "",
        }, step
    assert "module_operation" in compiled_flow("file_ops")["input"]["optional"]


# ── The model's word does not decide ─────────────────────────────────
#
# In the lint-policy probe after the route landed (2026-12-12, live4) the
# triage named module_operation "replace" for ANY line it wanted changed,
# with an indented line inside a function as module_statement, and the flow
# sent twenty 3-turn patches to the 7-turn whole-file rewrite. A remove /
# replace is a module-level operation only when the FILE holds the line at
# the top level (module_line_top_level); otherwise the dispatch takes symbol
# routing exactly as before the field existed.

_HEAD = '"""Reports over the store."""\n\nfrom util import join, label\n\n\n'
_SMOKE = "def smoke(store):\n    return join(label(n, store.qty(n)) for n in store.names())\n"
_OTHER = 'def other(store):\n    return f"total={store.total()}"\n'

# (case, file, the triage's module_statement, its target_symbol)
TRIAGE_SHAPES = [
    (
        "E711-custom-eq",
        _HEAD
        + "class Unknown:\n    def __eq__(self, other):\n"
        + "        return other is None or isinstance(other, Unknown)\n\n"
        + "    __hash__ = object.__hash__\n\n\n"
        + _SMOKE
        + "\n\ndef other(store):\n"
        + '    values = [store.qty("apple"), Unknown()]\n'
        + "    missing = sum(1 for v in values if v == None)\n"
        + '    return f"total={store.total()} missing={missing}"\n',
        "    missing = sum(1 for v in values if v == None)",
        "",
    ),
    (
        "F502-smoke",
        _HEAD
        + "def smoke(store):\n"
        + '    return join("%(n)s=%(q)s" % (n, store.qty(n)) for n in store.names())\n'
        + "\n\n"
        + _OTHER,
        '    return join("%(n)s=%(q)s" % (n, store.qty(n)) for n in store.names())',
        "smoke",
    ),
    (
        "F521-smoke",
        _HEAD
        + "def smoke(store):\n"
        + '    return join("{}={".format(n, store.qty(n)) for n in store.names())\n'
        + "\n\n"
        + _OTHER,
        '    return join("{}={".format(n, store.qty(n)) for n in store.names())',
        "smoke",
    ),
    (
        "F633-other",
        '"""Reports over the store."""\n\nimport sys\n\nfrom util import join, label\n\n\n'
        + _SMOKE
        + "\n\ndef other(store):\n"
        + '    print >> sys.stderr, "totals"\n'
        + '    return f"total={store.total()}"\n',
        '    print >> sys.stderr, "totals"',
        "",
    ),
    (
        "E721-exact-type",
        _HEAD
        + _SMOKE
        + "\n\ndef other(store):\n"
        + '    a, b = store.qty("apple"), store.qty("plum")\n'
        + '    same = "same" if type(a) == type(b) else "mixed"\n'
        + '    return f"total={store.total()} types={same}"\n',
        '    same = "same" if type(a) == type(b) else "mixed"',
        "other",
    ),
]


def _routing(content, **inputs):
    """file_ops from check_exists to the step that writes (each a stub)."""
    from agent.actions.registry import build_action_registry
    from agent.runtime import execute_flow
    from tests.conftest import compiled_flow

    fo = compiled_flow("file_ops")
    end = {"action": "noop", "description": "end", "terminal": True}
    keep = ("check_exists", "read_target", "check_module_fix", "extract_symbols")
    steps = {n: fo["steps"][n] for n in keep}
    for name in fo["steps"]:
        if name not in keep:
            steps[name] = {**end, "status": name}
    flow = FlowDefinition.model_validate(
        {**fo, "steps": steps, "entry": "check_exists", "returns": {}}
    )
    fx = MockEffects(files={"feature.py": content})
    return asyncio.run(
        execute_flow(
            flow_def=flow,
            inputs={
                "mission_id": "m",
                "goal_id": "g",
                "target_file_path": "feature.py",
                "flow_directive": "Fix the quality issue in feature.py",
                **inputs,
            },
            action_registry=build_action_registry(),
            effects=fx,
        )
    )


@pytest.mark.parametrize(
    "case, content, statement, target", TRIAGE_SHAPES, ids=[s[0] for s in TRIAGE_SHAPES]
)
def test_a_line_inside_a_function_named_for_replacement_takes_symbol_routing(
    case, content, statement, target
):
    """The triage's reply as live4 recorded it: the named symbol goes to the
    patch, no named symbol to the localization rung — never the rewrite."""
    result = _routing(
        content,
        target_symbol=target,
        diagnosis_kind="module_fix",
        module_statement=statement,
        module_operation="replace",
        change_spec="fix the line",
    )
    assert result.status == ("run_patch" if target else "run_localize"), (
        case,
        result.steps_executed,
    )


def test_a_top_level_star_import_to_remove_still_goes_to_the_rewrite():
    """F405-typo's triage in live4 (repaired there in 7 turns)."""
    result = _routing(
        FEATURE,
        target_symbol="",
        diagnosis_kind="module_fix",
        module_statement=STAR,
        module_operation="remove",
        change_spec="",
    )
    assert result.status == "run_rewrite", result.steps_executed


def test_a_class_line_is_not_a_top_level_line_either():
    """E742-class-O's triage asked to replace `class O:`: a symbol's own line."""
    content = _HEAD + "class O:\n    @staticmethod\n    def tag(n):\n        return n\n"
    result = _routing(
        content,
        target_symbol="O",
        diagnosis_kind="module_fix",
        module_statement="class O:",
        module_operation="replace",
        change_spec="rename O",
    )
    assert result.status == "run_patch", result.steps_executed


def test_module_line_top_level_reads_the_file():
    from agent.actions.frame_actions import module_line_top_level

    shape = TRIAGE_SHAPES[1]
    assert not module_line_top_level("feature.py", shape[1], shape[2])
    assert module_line_top_level("feature.py", FEATURE, STAR)
    assert module_line_top_level("feature.py", FEATURE, "# guidance\n" + STAR)
    assert not module_line_top_level("feature.py", FEATURE, "import os")
    assert not module_line_top_level("feature.py", FEATURE, "")


def test_the_rung_naming_a_line_inside_a_function_is_not_sent_to_the_rewrite():
    """The localization rung's remove / replace counts only for a top-level
    line; for another its answer is a module-frame edit, as before."""
    _, content, statement, _ = TRIAGE_SHAPES[4]
    fx = _Localizer(
        {"feature.py": content},
        {
            "target_symbol": "",
            "scope": "module",
            "module_statement": statement,
            "module_operation": "replace",
            "change_spec": "compare types with is",
        },
    )
    result = dispatch_module_fix(
        fx,
        target_file_path="feature.py",
        flow_directive="Fix the quality issue in feature.py",
        target_symbol="feature.py:other",
        diagnosis_kind="fix",
    )
    assert fx.turns[0] == "localize"
    steps = result.steps_executed
    assert steps[steps.index("run_localize") + 1] == "run_module_frame_edit", steps
