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
from tests.conftest import bare_mission, dispatch_module_fix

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
        super().__init__(files=files, mission=bare_mission())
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
                    "target_symbol": "",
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
        "context": {
            "target_file_content": FEATURE,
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
        im = body[step]["tail_call"]["targets"]["file_ops"]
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
    fx = MockEffects(files={"feature.py": content}, mission=bare_mission())
    return asyncio.run(
        execute_flow(
            flow_def=flow,
            inputs={
                "mission_id": "m",
                "working_directory": "",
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


@pytest.mark.parametrize(
    "content, route",
    [
        (FEATURE, "run_localize"),
        (FEATURE + "\n\ndef module():\n    pass\n", "run_patch"),
    ],
    ids=["placeholder", "a function of that name"],
)
def test_the_word_module_is_a_target_only_where_the_file_defines_it(content, route):
    """A diagnosis named `module` for a change to no symbol: add_symbol took
    it for one to add and spliced a function in that no longer parsed."""
    assert _routing(content, target_symbol="module").status == route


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


# ── A line that is no code at all ────────────────────────────────────
#
# Tier arm tier_20261223-223111 (2026-12-24): a batch reply left its tool
# markup, `</parameter>`, as the last line of models.py, and the file no
# longer parsed. Three diagnoses in a row named it as the prompt asks (kind
# module_fix, module_operation "remove", module_statement the line itself).
# Each was declined because the line is not an executable statement, and the
# dispatch went to symbol edits, none of which can reach a line outside every
# symbol. The line to take out is matched as text; only a line to put in has
# to be code.

ARTIFACT = "</parameter>"

_LOAD = "from util import join\n\n\ndef load(store):\n    return join(store.names())\n"
_SAVE = "\n\ndef save(store):\n    return store.flush()\n"

# (case, the file, the file after the dispatch)
STRAY_LINES = [
    ("last-line", _LOAD + _SAVE + f"{ARTIFACT}\n", _LOAD + _SAVE),
    ("last-line-no-newline", _LOAD + _SAVE + ARTIFACT, _LOAD + _SAVE),
    ("between-functions", _LOAD + f"{ARTIFACT}\n" + _SAVE, _LOAD + _SAVE),
    (
        # The file still does not parse: it is written as it stands (nothing
        # is worse than before) and the check after the edit finds the rest.
        "first-of-two",
        _LOAD + _SAVE + f"{ARTIFACT}\n</invoke>\n",
        _LOAD + _SAVE + "</invoke>\n",
    ),
]


def _remove(content, statement=ARTIFACT, **inputs):
    """The dispatch the live diagnosis made (its target_symbol was "module")."""
    fx = _Localizer({"feature.py": content}, {})
    result, _ = _feature_dispatch(
        fx,
        **{
            "target_symbol": "module",
            "diagnosis_kind": "module_fix",
            "module_statement": statement,
            "module_operation": "remove",
            "change_spec": f"Remove the stray `{statement}` line.",
            **inputs,
        },
    )
    return result, fx


@pytest.mark.parametrize(
    "case, content, after", STRAY_LINES, ids=[s[0] for s in STRAY_LINES]
)
def test_a_line_that_is_not_code_is_taken_out(case, content, after):
    """Exactly that line goes, without a model turn, and the pass goes on to
    the checks."""
    result, fx = _remove(content)
    assert result.status == "lookup_env", result.steps_executed
    assert fx.written_files["feature.py"] == after
    assert fx.turns == []
    assert result.context["files_changed"] == ["feature.py"]


@pytest.mark.parametrize(
    "content, reason",
    [
        (_LOAD + _SAVE + "</invoke>\n", "does not hold"),
        (
            _LOAD + f"{ARTIFACT}\n" + _SAVE + f"{ARTIFACT}\n",
            "2 top-level places (lines 6, 11)",
        ),
    ],
    ids=["not-in-the-file", "in-two-places"],
)
def test_a_line_that_cannot_be_taken_out_fails_the_dispatch(content, reason):
    """The dispatch fails and says why (the headline rides the failed report
    into the next diagnosis); it is not handed to a symbol edit."""
    result, fx = _remove(content)
    assert result.status == "compile_report_failure", result.steps_executed
    assert reason in result.context["headline"]
    assert ARTIFACT in result.context["headline"]
    assert fx.written_files["feature.py"] == content


def test_the_same_line_twice_in_a_row_is_taken_out_as_one_block():
    """What the refusal of a doubled line asks for: name the lines together."""
    result, fx = _remove(
        _LOAD + _SAVE + f"{ARTIFACT}\n{ARTIFACT}\n", f"{ARTIFACT}\n{ARTIFACT}"
    )
    assert result.status == "lookup_env", result.steps_executed
    assert fx.written_files["feature.py"] == _LOAD + _SAVE


@pytest.mark.parametrize(
    "content, statement, status",
    [
        # Code that only does not stand alone: the head of a block. Taking
        # out that one line would break a file that parses.
        ("import os\n\nif os.sep:\n    X = 1\n\n\n" + _LOAD, "if os.sep:", "run_rewrite"),
        # The parser stops at an earlier line: this one is not known to be
        # what is wrong, and the rewrite sees the whole file.
        (_LOAD + f"{ARTIFACT}\n</invoke>\n", "</invoke>", "run_rewrite"),
        # Held only inside a symbol: a fix to the symbol.
        (_LOAD.replace("    return", f"    {ARTIFACT}\n    return"), ARTIFACT, "run_patch"),
    ],
    ids=["block-head", "not-where-the-parser-stops", "inside-a-function"],
)  # fmt: skip
def test_only_the_line_the_parser_stops_at_is_taken_out(content, statement, status):
    result, fx = _remove(content, statement, target_symbol="load")
    assert result.status == status, result.steps_executed
    assert fx.written_files["feature.py"] == content


def test_a_replaced_line_need_not_be_code_either():
    """The removal half of `replace`: matched as text, then the rewrite."""
    result, _ = _remove(_LOAD + f"{ARTIFACT}\n", module_operation="replace")
    assert result.status == "run_rewrite", result.steps_executed
    assert ARTIFACT in result.context["module_directive"]


def test_a_line_to_add_must_still_be_code():
    result, fx = _remove(_LOAD, module_operation="add", target_symbol="load")
    assert result.status == "run_patch", result.steps_executed
    assert fx.written_files["feature.py"] == _LOAD
