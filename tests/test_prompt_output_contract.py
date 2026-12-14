"""The ✅/❌ convention, and the escape hatch that makes it enforceable.

PROMPTING_CONVENTIONS.md §2 requires ✅ CORRECT and ❌ WRONG examples for
machine-parsed output, and §5 says the opposite for free text:
"constraining the shape of analysis constrains the analysis itself."

check_prompt_conventions cannot tell which is which by reading a prompt.
Left to guess it asked every free-text prompt for examples the doc says
not to add — findings that could never be resolved, which is how a real
signal decays into noise. `output_contract: free_text` lets the prompt
state its own contract; undeclared defaults to parsed, so a new prompt
earns its exemption rather than getting one by omission.

The rule reports a missing example as an ERROR, and
tests/test_flow_lint_dead_channels.py::test_the_repository_lints_with_no_error_and_no_warning
runs it over every template prompt the compiled flows name; this file tests the
rule itself.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.conftest import compiled_flows

ROOT = Path(__file__).resolve().parent.parent
PROMPTS = ROOT / "prompts"


def _template_prompts() -> list[str]:
    """Every prompt a compiled prompt_template step names."""
    named = {
        body["prompt_template"]["template"]
        for flow in compiled_flows().values()
        for body in (flow.get("steps") or {}).values()
        if body.get("prompt_template")
    }
    return sorted(named)


@pytest.mark.parametrize("tid", _template_prompts())
def test_every_template_prompt_renders_and_splits_exactly(tid):
    """The `output_contract` key (and any other edit) must leave the template
    rendering, and its cache split must reconstruct the render exactly: these
    prompts carry cache: true heads, where a mismatch would silently repin a
    stale KV prefix."""
    from agent.loader import PromptRenderer

    renderer = PromptRenderer(PROMPTS)
    namespaces = {"input": {}, "context": {}, "meta": {}}
    full = renderer.render(tid, namespaces)
    assert full.strip()
    static, dynamic = renderer.render_with_cache_split(tid, namespaces)
    assert static + dynamic == full


class TestTheCheckHonoursTheDeclaration:
    def _check(self, tmp_path, body):
        from agent.flow_lint import check_prompt_conventions

        (tmp_path / "t").mkdir(exist_ok=True)
        (tmp_path / "t" / "p.yaml").write_text(body)
        flows = {
            "f": {
                "flow": "f",
                "steps": {
                    "s": {
                        "action": "inference",
                        "prompt_template": {"template": "t/p"},
                    }
                },
            }
        }
        return check_prompt_conventions(flows, tmp_path)

    def test_undeclared_prompts_are_still_asked_for_examples(self):
        """The default must stay strict, or the exemption becomes the rule."""
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            res = self._check(Path(d), "id: t/p\nsections:\n- id: a\n  content: hi\n")
        assert {(r.level, r.check) for r in res} == {
            ("ERROR", "prompt_missing_correct_example"),
            ("ERROR", "prompt_missing_wrong_example"),
        }

    def test_a_declared_prompt_is_exempt(self):
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            res = self._check(
                Path(d),
                "id: t/p\noutput_contract: free_text\nsections:\n- id: a\n  content: hi\n",
            )
        assert res == []
