"""A reply that holds no file is never written as one.

A model that answers a write turn with prose (a refusal, a question) or with
an empty code block has written nothing. Bare text used to be taken for the
file: a creation put the sentence on disk and counted as done, a rewrite put
it over a small file that no other guard protects, and a one-word reply that
happens to parse replaced a function.
"""

from __future__ import annotations

import pytest

from agent.actions.ast_actions import _build_symbol_table
from agent.actions.mission_actions import CREATION_ROUNDS
from agent.effects.mock import MockEffects
from agent.effects.protocol import InferenceResult
from agent.markdown_fence import parse_file_blocks
from tests._structural_arm import Arm, _file_ops, _reply
from tests.conftest import bare_mission

PROSE = "I would rather not."
WORD = "No"  # parses as Python
INLINE = "Use ```x``` here."
EMPTY = "```python\n```"
MARKED_EMPTY = "```python\n# === FILE: engine.py ===\n```"

NO_FILE = "the reply held no file"
NO_CODE = "the reply held no code"
EMPTY_BLOCK = "the code block was empty"

TWO = "def a():\n    return 1\n\n\ndef b():\n    return 2\n"


@pytest.mark.parametrize(
    "reply, cause",
    [
        (PROSE, NO_FILE),
        (WORD, NO_FILE),
        (INLINE, NO_FILE),
        (EMPTY, EMPTY_BLOCK),
        (MARKED_EMPTY, EMPTY_BLOCK),
        ("```python\n\n   \n```", EMPTY_BLOCK),
        ("Here is the file:\n\n" + EMPTY, EMPTY_BLOCK),
    ],
)
@pytest.mark.parametrize("path", ["engine.py", "README.md"])
def test_a_creation_with_no_file_in_it_is_a_failed_creation(reply, cause, path):
    reply = reply.replace("engine.py", path)
    report = _file_ops(_reply(reply), target_file_path=path)
    assert (report["status"], report["files_affected"]) == ("failed", [])
    assert cause in report["summary"]


@pytest.mark.parametrize("reply, cause", [(PROSE, NO_FILE), (EMPTY, EMPTY_BLOCK)])
def test_each_one_counts_toward_the_creation_bound(monkeypatch, tmp_path, reply, cause):
    """The mission parks on the file after the bound and the one come-back,
    naming the cause of every round, as for any other failed creation."""
    failed = _file_ops(_reply(reply))

    class Mission(Arm):
        def _create(self, inputs):
            result = super()._create(inputs)
            if inputs["target_file_path"] == "engine.py":
                back = result.tail_call["input_map"]
                back["last_status"] = failed["status"]
                back["last_result"] = {"directive_report": failed}
            return result

    arm = Mission(monkeypatch, tmp_path, {"models.py": 1, "main.py": 1})
    assert arm.sent.count("engine.py") == CREATION_ROUNDS + 1
    assert arm.ended == "paused"
    (note,) = [n for n in arm.mission.notes if "gate_blocked" in n.tags]
    assert note.content.count(cause) == CREATION_ROUNDS + 1


class _Model(MockEffects):
    def __init__(self, reply: str, **kw):
        super().__init__(mission=bare_mission(), **kw)
        self._reply = InferenceResult(text=reply, tokens_generated=9)

    async def run_inference(self, *a, **k):
        return self._reply

    async def session_inference(self, *a, **k):
        return self._reply


def _run(flow: str, reply: str, path: str, content: str, **inputs):
    """The flow over one file: (its final context, the file afterwards)."""
    import asyncio

    from agent.actions.registry import build_action_registry
    from agent.runtime import execute_flow
    from tests.conftest import load_compiled_flow, what_it_takes

    definition = load_compiled_flow(flow)
    fx = _Model(reply, files={path: content})
    result = asyncio.run(
        execute_flow(
            flow_def=definition,
            inputs=what_it_takes(
                definition,
                **{
                    "mission_id": "m",
                    "goal_id": "g",
                    "flow_directive": "d",
                    "change_spec": "c",
                    "root_cause": "",
                    "mode": "fix",
                    "prompt_variant": "",
                    "related_symbols": [],
                    "module_directive": "",
                    "module_statement": "",
                    "working_directory": ".",
                    "validation_errors": "",
                    "file_path": path,
                    "target_file_path": path,
                    "file_content": content,
                    "symbol_table": _build_symbol_table("m.py", TWO),
                    "file_context": {"target_file": path, "objective": "A package."},
                    **inputs,
                },
            ),
            action_registry=build_action_registry(),
            effects=fx,
            flow_registry={
                n: load_compiled_flow(n) for n in ("prepare_context", "escalate")
            },
        )
    )
    return result, fx._files[path]


@pytest.mark.parametrize(
    "path, content",
    [("m.py", TWO), ("c.py", "X = 1\n"), ("run.sh", "echo hi\n"), ("N.md", "# N\n")],
)
@pytest.mark.parametrize(
    "reply, cause",
    [(PROSE, NO_FILE), (WORD, NO_FILE), (INLINE, NO_FILE), (EMPTY, EMPTY_BLOCK)],
)
def test_a_rewrite_never_puts_prose_or_nothing_over_a_file(reply, cause, path, content):
    result, after = _run("rewrite", reply, path, content)
    assert after == content and result.status == "failed"
    assert cause in result.failure.message


def test_a_package_marker_may_be_empty_but_not_prose():
    path = "pkg/__init__.py"
    result, _ = _run("create", EMPTY, path, "")
    assert result.status == "success" and result.context["files_changed"] == [path]
    result, after = _run("create", PROSE, path, "")
    assert after == "" and result.failure.message == NO_FILE


def test_an_empty_block_never_empties_a_file_that_may_be_empty():
    text = "VERSION = 1\n"
    result, after = _run("rewrite", EMPTY, "pkg/__init__.py", text)
    assert after == text and result.status == "failed"


@pytest.mark.parametrize(
    "reply, cause",
    [(PROSE, NO_CODE), (WORD, NO_CODE), (INLINE, NO_CODE), (EMPTY, EMPTY_BLOCK)],
)
@pytest.mark.parametrize(
    "flow, symbol, said",
    [
        ("patch", "a", lambda r: r.context["edit_summary"]),
        ("add_symbol", "c", lambda r: r.failure.message),
    ],
)
def test_a_symbol_edit_never_splices_prose_or_nothing(flow, symbol, said, reply, cause):
    result, after = _run(flow, reply, "m.py", TWO, target_symbol=symbol)
    assert after == TWO
    assert cause in said(result)


def test_a_module_edit_never_puts_prose_or_nothing_in_the_file():
    for reply in (PROSE, WORD, INLINE, EMPTY):
        _, after = _run(
            "patch_module", reply, "m.py", TWO, module_statement="import re"
        )
        assert after == TWO


def test_the_marker_protocol_without_fences_is_still_a_file():
    """The one bare reply that is a file: it says so itself."""
    bare = "# === FILE: engine.py ===\nX = 1\n"
    assert parse_file_blocks(bare, fallback_path="engine.py") == [
        ("engine.py", "X = 1\n")
    ]
