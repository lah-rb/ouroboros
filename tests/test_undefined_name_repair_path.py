"""The framework faults on the undefined-name repair path, found by reading the
lint-policy probe's F821 runs (2026-12-12, ~/tmp/lint_probe/live1).

- F821-smoke: the triage declared `from util import join, label, qty_of` a
  module fix for target qty_of. The line binds the target, yet the pass went
  on to symbol routing, found no definition of qty_of (an import is not a
  symbol) and sent it to add_symbol, which defined qty_of again beside the
  import (F811). Then the seam gate's cadence, run before the walk, replaced
  the diagnosis that had named the right fix with a one-line typecheck
  directive.
- F821-other, F821-dead: the localization rung was shown each symbol's name
  and signature but not its lines; the finding named a line inside one
  function and the rung picked another, three times out of three.
- F401-init-reexport, E741-loop: a name the file binds without defining it
  (an imported VERSION, a loop variable `O`) went to add_symbol, which defined
  it a second time.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

import agent.actions.mission_actions as ma
from agent.actions.frame_actions import (
    action_check_module_fix,
    action_localize_fix_target,
)
from agent.effects.mock import MockEffects
from agent.models import FlowDefinition, FlowMeta, StepInput
from agent.persistence.models import (
    ArchitectureState,
    DirectiveReport,
    GoalRecord,
    MissionConfig,
    MissionState,
    ModuleSpec,
)

F821_SMOKE = '''"""Reports over the store."""

from util import join, label


def smoke(store):
    return join(label(n, qty_of(store, n)) for n in store.names())


def other(store):
    return f"total={store.total()}"
'''

F821_OTHER = '''"""Reports over the store."""

from util import join, label


def smoke(store):
    return join(label(n, store.qty(n)) for n in store.names())


def other(store):
    return f"total={total_of(store)}"
'''

INIT_REEXPORT = '''"""Reports over the store."""

from .core import VERSION, other, smoke

__all__ = ["other", "smoke"]
'''

E741_LOOP = '''"""Reports over the store."""

from util import join, label


def smoke(store):
    parts = []
    for O in store.names():
        parts.append(label(O, store.qty(O)))
    return join(parts)


def other(store):
    return f"total={store.total()}"
'''


# ── A module line that binds the target is the whole fix ─────────────


def _module_fix(target_symbol: str, statement: str) -> dict:
    out = asyncio.run(
        action_check_module_fix(
            StepInput(
                context={},
                params={
                    "target_file_path": "feature.py",
                    "file_content": F821_SMOKE,
                    "diagnosis_kind": "module_fix",
                    "module_statement": statement,
                    "module_operation": "",
                    "target_symbol": target_symbol,
                },
            )
        )
    )
    assert out.result["is_module_fix"] is True
    return out.context_updates


def test_a_module_line_that_binds_the_target_ends_the_pass():
    cu = _module_fix("qty_of", "from util import join, label, qty_of")
    assert cu["module_fix_symbol_continue"] is False


def test_a_module_line_for_another_name_still_continues_to_the_symbol():
    assert _module_fix("smoke", "import re")["module_fix_symbol_continue"] is True
    assert _module_fix("", "import re")["module_fix_symbol_continue"] is False


def test_statement_bindings_reads_what_a_module_line_binds():
    from agent.actions.frame_actions import statement_bindings

    assert statement_bindings("a.py", "from util import join, qty_of as q") == {
        "join",
        "q",
    }
    assert statement_bindings("a.py", "import os.path\nLIMIT: int = 2") == {
        "os",
        "LIMIT",
    }
    assert statement_bindings("a.py", "def f():\n    pass") == {"f"}
    assert statement_bindings("a.py", "from x import (") is None
    assert statement_bindings("a.js", "import x from 'x'") is None


# ── A name the file binds is not a symbol to add ─────────────────────

ENDS = ("run_add_symbol", "run_patch", "run_rewrite", "run_localize", "run_data_patch")


def _route(path: str, content: str, target: str) -> str:
    from agent.actions.registry import build_action_registry
    from agent.runtime import execute_flow
    from tests.conftest import compiled_flow, entered_with

    fo = compiled_flow("file_ops")
    end = {"action": "noop", "description": "end", "terminal": True}
    flow = FlowDefinition.model_validate(
        {
            "flow": "bound_name_probe",
            "version": 1,
            "description": "file_ops' writer choice for a diagnosed target",
            "input": {
                "required": [],
                "optional": ["target_file_path", "target_symbol"],
            },
            "steps": {
                "extract_symbols": fo["steps"]["extract_symbols"],
                **{name: {**end, "status": name} for name in ENDS},
            },
            "entry": "extract_symbols",
        }
    )
    result = asyncio.run(
        execute_flow(
            flow_def=entered_with(flow, "target_file"),
            inputs={
                "target_file_path": path,
                "target_file": {"path": path, "content": content},
                "target_symbol": target,
            },
            action_registry=build_action_registry(),
            effects=MockEffects(files={path: content}),
        )
    )
    return result.status


@pytest.mark.parametrize(
    "path,content,target",
    [
        ("feature/__init__.py", INIT_REEXPORT, "VERSION"),
        ("feature.py", E741_LOOP, "O"),
    ],
    ids=["imported", "loop-variable"],
)
def test_a_name_the_file_binds_goes_to_localization_not_add_symbol(
    path, content, target
):
    assert _route(path, content, target) == "run_localize"


def test_a_name_the_file_only_uses_still_goes_to_add_symbol():
    assert _route("feature.py", F821_SMOKE, "qty_of") == "run_add_symbol"


# ── The localization rung sees where each symbol is ──────────────────


class _PromptsKept(MockEffects):
    prompts: list[str]

    async def run_inference(self, prompt, config_overrides=None, **kw):
        self.prompts = [*getattr(self, "prompts", []), prompt]
        return await super().run_inference(prompt, config_overrides, **kw)


def test_the_localizer_is_shown_the_lines_each_symbol_spans():
    from agent.actions.ast_actions import _build_symbol_table

    fx = _PromptsKept(
        inference_responses=[
            '```json\n{"target_symbol": "other", "scope": "symbol"}\n```'
        ]
    )
    out = asyncio.run(
        action_localize_fix_target(
            StepInput(
                context={"symbol_table": _build_symbol_table("feature.py", F821_OTHER)},
                params={
                    "target_file_path": "feature.py",
                    "error_output": "feature.py:11: F821 Undefined name `total_of`",
                    "flow_directive": "feature.py FAILS LINT (F821)",
                },
                effects=fx,
            )
        )
    )
    prompt = fx.prompts[0]
    assert "  - smoke  (function, lines 6-7)  def smoke(store):" in prompt
    assert "  - other  (function, lines 10-11)  def other(store):" in prompt
    assert out.context_updates["localized_symbol"] == "other"


# ── The seam gate does not replace a diagnosis waiting for its fix ───


@pytest.fixture
def _fresh_memo():
    ma._SEAM_GATE_MEMO.clear()
    yield
    ma._SEAM_GATE_MEMO.clear()


BROKEN_EDIT = F821_SMOKE + """

def qty_of(store):
    return store.qty(store)
"""
MAIN = """import feature
from store import Store


def main():
    print(feature.smoke(Store()))
"""
STORE = """class Store:
    def names(self):
        return []

    def qty(self, name):
        return 0
"""


def _sweep(tmp_path: Path, last_report: DirectiveReport):
    files = {"feature.py": BROKEN_EDIT, "main.py": MAIN, "store.py": STORE}
    for name, text in files.items():
        (tmp_path / name).write_text(text)
    goals = [
        GoalRecord(
            description=f"Write {f}",
            type="structural",
            associated_files=[f],
            status="complete",
        )
        for f in ("main.py", "store.py")
    ]
    feature = GoalRecord(
        description="Write feature.py",
        type="structural",
        associated_files=["feature.py"],
        reports=[last_report],
    )
    mission = MissionState(
        objective="t",
        status="active",
        config=MissionConfig(working_directory=str(tmp_path), structural_mode="batch"),
        architecture=ArchitectureState(
            run_command="python main.py",
            creation_order=["store.py", "feature.py", "main.py"],
            modules=[
                ModuleSpec(file=f, responsibility=f)
                for f in ("store.py", "feature.py", "main.py")
            ],
        ),
        goals=[*goals, feature],
        notes=[],
    )
    out = asyncio.run(
        ma.action_structural_sweep_next(
            StepInput(
                context={"mission": mission},
                effects=MockEffects(mission=mission, files=files),
                meta=FlowMeta(
                    flow_name="mission_control", step_id="structural_sweep_next"
                ),
            )
        )
    )
    return out


DIAGNOSIS = DirectiveReport(
    flow="diagnose_issue",
    status="diagnosed",
    summary="feature.py defines qty_of(store) but smoke calls qty_of(store, n)",
    target_file="feature.py",
    target_symbol="qty_of",
    change_spec="def qty_of(store, name): return store.qty(name)",
    diagnosis_kind="code_fix",
    recommended_flow="file_ops",
)


@pytest.mark.usefixtures("_fresh_memo")
def test_a_diagnosis_waiting_for_its_fix_is_dispatched_before_the_seam_gate(
    tmp_path,
):
    out = _sweep(tmp_path, DIAGNOSIS)
    config = out.context_updates["dispatch_config"]
    assert "from diagnosis" in out.observations, out.observations
    assert (config["flow"], config["target_symbol"]) == ("file_ops", "qty_of")
    assert config["change_spec"] == DIAGNOSIS.change_spec


@pytest.mark.usefixtures("_fresh_memo")
def test_without_a_waiting_diagnosis_the_seam_gate_still_runs(tmp_path):
    """The same tree after a failed write the walk does not map to a fix: the
    cadence gate finds the mismatch the broken edit left."""
    failed_write = DirectiveReport(
        flow="file_ops", status="failed", summary="checks failed"
    )
    out = _sweep(tmp_path, failed_write)
    config = out.context_updates["dispatch_config"]
    assert (config["flow"], config["target_file_path"]) == ("file_ops", "feature.py")
    # The gate's own finding, not a diagnosis's change.
    assert "qty_of() called with 2 positional args" in config["error_output"]
    assert "change_spec" not in config
