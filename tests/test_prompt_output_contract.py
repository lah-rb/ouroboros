"""The ✅/❌ convention, and the declaration that makes it enforceable.

PROMPTING_CONVENTIONS.md §2 requires ✅ CORRECT and ❌ WRONG examples for
machine-parsed output, and §5 says the opposite for free text:
"constraining the shape of analysis constrains the analysis itself."

check_prompt_conventions cannot tell which is which by reading a prompt;
whether the output is parsed is decided by the action that reads it. So the
STEP declares it: `prompt_template.output` is "parsed" or "free_text",
required by flows/shared/flow.cue (a step without it does not compile). A
parsed step's prompt without examples is an ERROR, and a prompt two steps
declare differently is an ERROR. (Until 2026-12-14 the prompt file declared
`output_contract: free_text` itself, unchecked against what read the output.)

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
    """Every edit must leave the template rendering, and its cache split
    must reconstruct the render exactly: these
    prompts carry cache: true heads, where a mismatch would silently repin a
    stale KV prefix."""
    from agent.loader import PromptRenderer

    renderer = PromptRenderer(PROMPTS)
    namespaces = {"input": {}, "context": {}, "meta": {}}
    full = renderer.render(tid, namespaces)
    assert full.strip()
    static, dynamic = renderer.render_with_cache_split(tid, namespaces)
    assert static + dynamic == full


EXAMPLES = "  content: |\n    ✅ CORRECT: {}\n    ❌ WRONG: prose\n"
BARE = "id: t/{name}\nsections:\n- id: a\n  content: hi\n"


def _lint(tmp_path, prompts: dict[str, str], steps: dict[str, tuple[str, str]]):
    """check_prompt_conventions over prompt files `prompts` (name -> text,
    under t/) and one flow whose `steps` name them (step -> (prompt name,
    declared output))."""
    from agent.flow_lint import check_prompt_conventions

    (tmp_path / "t").mkdir(exist_ok=True)
    for name, text in prompts.items():
        (tmp_path / "t" / f"{name}.yaml").write_text(text)
    flows = {
        "f": {
            "flow": "f",
            "steps": {
                step: {
                    "action": "inference",
                    "prompt_template": {"template": f"t/{name}", "output": output},
                }
                for step, (name, output) in steps.items()
            },
        }
    }
    return {
        (r.level, r.step, r.check) for r in check_prompt_conventions(flows, tmp_path)
    }


class TestTheCheckReadsTheStepsDeclaration:
    def test_a_parsed_steps_prompt_without_examples_is_an_error(self, tmp_path):
        """The default is strict: parsed asks for both examples."""
        res = _lint(tmp_path, {"p": BARE.format(name="p")}, {"s": ("p", "parsed")})
        assert res == {
            ("ERROR", "s", "prompt_missing_correct_example"),
            ("ERROR", "s", "prompt_missing_wrong_example"),
        }

    def test_a_parsed_steps_prompt_with_its_examples_passes(self, tmp_path):
        text = BARE.format(name="p") + "- id: b\n" + EXAMPLES
        assert _lint(tmp_path, {"p": text}, {"s": ("p", "parsed")}) == set()

    def test_a_free_text_step_is_not_asked_for_examples(self, tmp_path):
        res = _lint(tmp_path, {"p": BARE.format(name="p")}, {"s": ("p", "free_text")})
        assert res == set()

    def test_the_prompt_file_cannot_exempt_a_parsed_step(self, tmp_path):
        """THE LOST CHECK: a prompt whose own file says free text, read as
        parsed by its step, is still asked for its examples."""
        text = (
            "id: t/p\noutput_contract: free_text\nsections:\n- id: a\n  content: hi\n"
        )
        res = _lint(tmp_path, {"p": text}, {"s": ("p", "parsed")})
        assert ("ERROR", "s", "prompt_missing_correct_example") in res

    def test_a_prompt_two_steps_declare_differently_is_an_error_at_both(self, tmp_path):
        text = BARE.format(name="p") + "- id: b\n" + EXAMPLES
        steps = {"reads_json": ("p", "parsed"), "stores_prose": ("p", "free_text")}
        assert _lint(tmp_path, {"p": text}, steps) == {
            ("ERROR", "reads_json", "prompt_output_conflict"),
            ("ERROR", "stores_prose", "prompt_output_conflict"),
        }

    def test_a_prompt_two_steps_declare_alike_is_not_a_conflict(self, tmp_path):
        steps = {"a": ("p", "free_text"), "b": ("p", "free_text")}
        assert _lint(tmp_path, {"p": BARE.format(name="p")}, steps) == set()

    def test_the_conflict_names_the_other_steps(self, tmp_path):
        from agent.flow_lint import check_prompt_conventions

        (tmp_path / "t").mkdir()
        (tmp_path / "t" / "p.yaml").write_text(BARE.format(name="p"))
        flows = {
            "f": {
                "flow": "f",
                "steps": {
                    "a": {
                        "action": "inference",
                        "prompt_template": {"template": "t/p", "output": "free_text"},
                    },
                    "b": {
                        "action": "inference",
                        "prompt_template": {"template": "t/p", "output": "parsed"},
                    },
                },
            }
        }
        (conflict,) = [
            r
            for r in check_prompt_conventions(flows, tmp_path)
            if r.check == "prompt_output_conflict" and r.step == "a"
        ]
        assert conflict.message == (
            "prompt 't/p' is declared output 'free_text' here and 'parsed' at f.b"
        )
