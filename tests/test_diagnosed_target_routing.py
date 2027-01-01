"""Where a diagnosed target goes in file_ops (extract_symbols, run_localize).

add_symbol can only insert, and every named target missing from the file's AST
went there. In December that took `parser.py:module-level \\`import re\\``,
`<module>` and a sentence describing a deletion: 0 of 4 made the change, and one
appended a second copy of the module. Only a name or a dotted name can be a
symbol to add (a typed test on the string, agent/languages.py is_symbol_name);
any other named target is a dispatch with no usable symbol and takes the
localization rung, which routes to patch, the module-frame editor or the
whole-file rewrite.
"""

from __future__ import annotations

import asyncio

import pytest

from agent import languages
from agent.effects.mock import MockEffects
from agent.models import FlowDefinition

PARSER = '''"""Command parser."""

GRAMMAR = {"go": ["north", "south"]}


class Parser:
    def parse(self, line):
        import re

        return re.split(r"\\s+", line.strip())


def tokens(line):
    return Parser().parse(line)
'''

ENDS = (
    "run_add_symbol",
    "run_patch",
    "run_data_patch",
    "run_rewrite",
    "run_module_frame_edit",
)


def _routing_flow() -> FlowDefinition:
    from tests.conftest import compiled_flow

    fo = compiled_flow("file_ops")
    end = {"action": "noop", "description": "end", "terminal": True}
    steps = {
        "extract_symbols": fo["steps"]["extract_symbols"],
        "run_localize": fo["steps"]["run_localize"],
        **{name: {**end, "status": name} for name in ENDS},
    }
    return FlowDefinition.model_validate(
        {
            "flow": "target_routing_probe",
            "version": 1,
            "description": "file_ops' writer choice for a diagnosed target",
            "input": {
                "required": [],
                "optional": [
                    "target_file_path",
                    "target_symbol",
                    "change_spec",
                    "flow_directive",
                    "error_output",
                ],
            },
            "steps": steps,
            "entry": "extract_symbols",
        }
    )


class _PromptsKept(MockEffects):
    """Mock effects that keep every inference prompt whole."""

    prompts: list[str]

    async def run_inference(self, prompt, config_overrides=None, **kw):
        self.prompts = [*getattr(self, "prompts", []), prompt]
        return await super().run_inference(prompt, config_overrides, **kw)


def _route(
    target: str, localize_reply: str = "{}"
) -> tuple[str, list[str], _PromptsKept]:
    from agent.actions.registry import build_action_registry
    from agent.runtime import execute_flow
    from tests.conftest import entered_with

    fx = _PromptsKept(
        files={"parser.py": PARSER},
        inference_responses=[f"```json\n{localize_reply}\n```"] * 2,
    )
    result = asyncio.run(
        execute_flow(
            flow_def=entered_with(_routing_flow(), "target_file"),
            inputs={
                "target_file_path": "parser.py",
                "target_file": {"path": "parser.py", "content": PARSER},
                "target_symbol": target,
                "change_spec": "import re once, at the top of the module",
                "flow_directive": "Fix the quality issue in parser.py",
            },
            action_registry=build_action_registry(),
            effects=fx,
        )
    )
    return result.status, result.steps_executed, fx


DECEMBER_TARGETS = [
    "parser.py:module-level `import re`",
    "<module>",
    "Delete the second copy of the module appended after line 84",
]


@pytest.mark.parametrize("target", DECEMBER_TARGETS)
def test_a_target_that_is_not_a_name_never_reaches_add_symbol(target):
    status, steps, fx = _route(target, '{"scope": "file"}')
    assert "run_localize" in steps
    assert status != "run_add_symbol"
    assert status == "run_rewrite", "the whole-file rewrite is the floor"
    # The named target is the localization's evidence: it ran on it alone.
    assert f"`{target}`" in fx.prompts[0]


def test_a_module_level_target_goes_to_the_module_frame_editor_first():
    status, _, _ = _route(
        DECEMBER_TARGETS[0],
        '{"scope": "module", "module_statement": "import re", '
        '"change_spec": "import re at the top"}',
    )
    assert status == "run_module_frame_edit"


def test_a_name_missing_from_the_file_still_goes_to_add_symbol():
    for target in ("Parser.parse_quoted", "describe_room"):
        status, steps, fx = _route(target)
        assert status == "run_add_symbol", target
        assert "run_localize" not in steps
        assert fx.call_count("run_inference") == 0


def test_a_name_in_the_file_still_goes_to_patch():
    assert _route("Parser.parse")[0] == "run_patch"


def test_is_symbol_name_is_a_test_on_the_string_per_language():
    for name in ("parse", "Parser.parse", "_private", "Outer.Inner.m"):
        assert languages.is_symbol_name("a.py", name), name
    for name in DECEMBER_TARGETS + ["", "a b", "x.", "1abc"]:
        assert not languages.is_symbol_name("a.py", name), name
    assert languages.is_symbol_name("a.js", "$store.get")
    assert not languages.is_symbol_name("a.py", "$store")
