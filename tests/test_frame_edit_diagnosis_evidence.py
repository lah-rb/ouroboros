"""The frame editor sees the diagnosis that sent it there: what must change,
and the cause behind it. The cause travels in the diagnosis's report, the
dispatch, file_ops and patch_module. Until 2027-01-01 patch_module had a place
for it and nothing handed it over.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from agent.actions.frame_actions import _frame_evidence
from agent.actions.mission_actions import (
    _fileops_dispatch_from_quality_diagnosis,
    action_functional_sweep_next,
)
from agent.actions.registry import build_action_registry
from agent.actions.reporting_actions import action_compile_directive_report
from agent.effects.mock import MockEffects
from agent.runtime import execute_flow
from agent.loader import load_prompt_text
from agent.models import FlowMeta, StepInput
from agent.persistence.models import (
    DirectiveReport,
    GoalRecord,
    MissionConfig,
    MissionState,
)
from tests.conftest import compiled_flow, load_compiled_flow

ROOT = Path(__file__).resolve().parent.parent


class TestTheEvidenceBlock:
    def test_it_carries_both_fields(self):
        out = _frame_evidence(
            "circular import at module scope", "move the import inside the function"
        )
        assert "circular import at module scope" in out
        assert "move the import inside the function" in out

    def test_either_field_alone_still_renders(self):
        assert "only this" in _frame_evidence("only this", "")
        assert "only that" in _frame_evidence("", "only that")

    def test_no_diagnosis_renders_nothing(self):
        """A fix that carried no diagnosis must get a prompt byte-identical
        to the pre-wiring one — this change must not perturb those runs."""
        assert _frame_evidence("", "") == ""
        assert _frame_evidence("   ", "\n") == ""

    def test_long_fields_are_whole(self):
        """A diagnosis is never cut mid-sentence (2026-09-26)."""
        out = _frame_evidence("r" * 5000, "c" * 5000)
        assert "r" * 5000 in out and "c" * 5000 in out


class TestItReachesTheModel:
    def test_the_prompt_has_an_evidence_slot(self):
        assert "{evidence}" in load_prompt_text("patch_module/frame_instruction")

    def test_the_prompt_still_formats_with_every_placeholder(self):
        """A missing key would raise KeyError at edit time, in the middle of
        a repair — the one failure mode this wiring could introduce."""
        rendered = load_prompt_text("patch_module/frame_instruction").format(
            file="gauge.py",
            directive="Add the missing import.",
            frame="import os",
            evidence=_frame_evidence("circular import", "hoist it"),
        )
        assert "circular import" in rendered and "hoist it" in rendered
        assert "{" not in rendered.replace("{fence}", "")  # no stray placeholders

    def test_the_step_declares_both_inputs(self):
        """Declaring is load-bearing here, not documentation: _build_step_input
        FILTERS the accumulator to declared keys (runtime.py:1719-1723), so an
        undeclared key never reaches the action at all."""
        step = json.loads((ROOT / "flows" / "compiled.json").read_text())[
            "patch_module"
        ]["steps"]["rewrite_frame"]
        declared = step["context"]["optional"] + (step["context"].get("required") or [])
        assert "change_spec" in declared
        assert "root_cause" in declared


#: The whole prompt for the run below. Until 2026-12-31 the step was not told
#: its file and the first line read "the FRAME of a file"; the operator approved
#: naming it. The rest is as it was, byte for byte.
_PROMPT = """\
You are editing the FRAME of `gauges/rain.py` — the top-level code OUTSIDE any function/class body. Add `import math`.

The diagnosis that led here:
  Required change: import math

Rules:
- Edit ONLY top-level code: the file header/shebang, imports or includes, top-level statements, and any entry-point block. Do NOT touch function or class bodies.
- Lines containing the `⟦OUROBOROS-SYMBOL ...⟧` placeholder stand in for function/class bodies that are preserved elsewhere. Keep each such line EXACTLY as-is — do not edit, remove, reorder, or add them.
- Return the COMPLETE edited frame as one code block.

Frame:
```
UNIT = "mm"


# ⟦OUROBOROS-SYMBOL depth⟧ def depth(r):  (body preserved — keep this line)

```"""


def _frame_prompts(**handed) -> list[str]:
    """What the editor is asked when patch_module runs on a gauge."""
    source = 'UNIT = "mm"\n\n\ndef depth(r):\n    return math.pi * r\n'
    sent = []

    class Model(MockEffects):
        async def run_inference(self, prompt, *args, **kw):
            sent.append(prompt)
            return await super().run_inference(prompt, *args, **kw)

    asyncio.run(
        execute_flow(
            flow_def=load_compiled_flow("patch_module"),
            inputs={
                "target_file_path": "gauges/rain.py",
                "file_content": source,
                "flow_directive": "fix the gauge",
                "module_directive": "Add `import math`.",
                "module_statement": "",
                "root_cause": "",
                "change_spec": "import math",
                **handed,
            },
            action_registry=build_action_registry(),
            effects=Model(files={"gauges/rain.py": source}, inference_responses=["-"]),
        )
    )
    return sent


class TestItNamesItsFile:
    def test_the_prompt_names_the_file_and_is_otherwise_what_it_was(self):
        assert _frame_prompts() == [_PROMPT]

    def test_both_callers_hand_the_file_they_edit(self):
        """The two steps that run the editor: the module fix, and the import a
        symbol edit asked for, whose file may be another one."""
        steps = compiled_flow("file_ops")["steps"]
        handed = {
            name: step["input_map"]["target_file_path"]["$ref"]
            for name, step in steps.items()
            if step.get("flow") == "patch_module"
        }
        assert handed == {
            "run_module_frame_edit": "input.target_file_path",
            "run_import_frame_edit": "context.import_fix_file",
        }


CAUSE = "`depth` calls math.pi and nothing imports math"


def _report() -> DirectiveReport:
    return DirectiveReport(
        flow="diagnose_issue",
        status="success",
        summary="The depth is never shown.",
        recommended_flow="file_ops",
        target_file="gauges/rain.py",
        root_cause=CAUSE,
        change_spec="import math",
        diagnosis_kind="module_fix",
        module_statement="import math",
    )


class TestTheCauseArrives:
    def test_the_editor_is_told_the_cause_before_the_change(self):
        change = "  Required change: "
        before, _, after = _PROMPT.partition(change)
        told = f"{before}  Root cause: {CAUSE}\n{change}{after}"
        assert _frame_prompts(root_cause=CAUSE) == [told]

    @pytest.mark.asyncio
    async def test_the_report_of_a_diagnosis_holds_it(self):
        meta = FlowMeta(flow_name="diagnose_issue", step_id="compile_report_done")
        told = {"root_cause": CAUSE, "target_file": "gauges/rain.py"}
        out = await action_compile_directive_report(
            StepInput(context={"diagnosis": told}, params={}, meta=meta)
        )
        assert out.context_updates["directive_report"]["root_cause"] == CAUSE

    def test_a_quality_fix_is_sent_with_it(self):
        sent = _fileops_dispatch_from_quality_diagnosis(_report(), goal_id="g")
        assert sent["root_cause"] == CAUSE

    @pytest.mark.asyncio
    async def test_a_functional_fix_is_sent_with_it(self):
        goal = GoalRecord(
            description="the depth of the rain is shown",
            type="functional",
            associated_files=["gauges/rain.py"],
            reports=[_report()],
        )
        mission = MissionState(
            objective="A weather station",
            goals=[goal],
            config=MissionConfig(working_directory="/tmp/x"),
        )
        out = await action_functional_sweep_next(
            StepInput(
                context={"mission": mission},
                params={},
                meta=FlowMeta(flow_name="mission_control", step_id="functional_sweep"),
                effects=MockEffects(files={"gauges/rain.py": ""}, mission=mission),
            )
        )
        sent = out.context_updates["dispatch_config"]
        assert (sent["flow"], sent["root_cause"]) == ("file_ops", CAUSE)

    @pytest.mark.parametrize(
        "controller",
        [
            "mission_control",
            "mission_control_contracted",
            "mission_control_integrated",
            "mission_control_swarm",
        ],
    )
    def test_every_dispatch_of_an_edit_hands_it_on(self, controller):
        edits = [
            step["tail_call"]["targets"]["file_ops"]
            for step in compiled_flow(controller)["steps"].values()
            if "file_ops" in ((step.get("tail_call") or {}).get("targets") or {})
        ]
        assert edits
        for handed in edits:
            assert handed["root_cause"]["$ref"] == "context.dispatch_config.root_cause"

    def test_file_ops_hands_it_to_both_frame_edits(self):
        handed = {
            step["input_map"]["root_cause"]["$ref"]
            for step in compiled_flow("file_ops")["steps"].values()
            if step.get("flow") == "patch_module"
        }
        assert handed == {"input.root_cause"}
