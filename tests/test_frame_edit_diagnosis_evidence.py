"""The frame editor now sees the diagnosis that sent it there.

file_ops.run_module_frame_edit has always passed `change_spec` and
`root_cause` into patch_module. patch_module read NEITHER: rewrite_frame
declared only frame_text/module_directive/flow_directive, and
action_rewrite_frame_turn built its prompt from `module_directive or
flow_directive` alone. So a module fix knew the literal line to write but
not why — the caller supplied the reasoning and the callee discarded it.

Surfaced as `unused_optional_input` on patch_module, which only became
readable once that check stopped reporting 70 findings (57d9f20).
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from agent.actions.frame_actions import _frame_evidence
from agent.actions.registry import build_action_registry
from agent.effects.mock import MockEffects
from agent.runtime import execute_flow
from agent.loader import load_prompt_text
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


class TestItNamesItsFile:
    def test_the_prompt_names_the_file_and_is_otherwise_what_it_was(self):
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
                    "change_spec": "import math",
                },
                action_registry=build_action_registry(),
                effects=Model(
                    files={"gauges/rain.py": source}, inference_responses=["-"]
                ),
            )
        )
        assert sent == [_PROMPT]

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
