"""Fork 0.4.0 changed Llama.reset(): it now memory_clear(True)s the whole
native context. LLMVP's resets were all written against 0.3.46's meaning
(zero the Python cursor) -- on 0.4.2 the head-pinning loop wiped every band
and, through its KV mirror, the DFlash drafter (2026-10-10)."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from inference.llama_compat import soft_reset

ROOT = Path(__file__).resolve().parent.parent


class _Ctx:
    def __init__(self):
        self.cleared = 0

    def memory_clear(self, data):
        self.cleared += 1


def test_soft_reset_zeroes_the_python_state_and_never_clears_native_memory():
    ctx = _Ctx()
    llama = SimpleNamespace(
        _ctx=ctx,
        n_tokens=1855,
        _last_eval_output_start=3,
        _last_eval_output_count=4,
    )
    # what OuroLlama.reset() does
    llama.reset = lambda: (ctx.memory_clear(True), setattr(llama, "n_tokens", 0))
    soft_reset(llama)
    assert ctx.cleared == 0, "soft_reset must never touch native KV"
    assert llama.n_tokens == 0
    assert llama._last_eval_output_start == 0 and llama._last_eval_output_count == 0


#: The names the server gives a Llama (OuroLlama) instance.
_LLAMA_NAMES = {
    "instance",
    "inst",
    "llm_inst",
    "primary",
    "llm",
    "llama",
    "_llama",
    "_primary_instance",
}


def _receiver_name(node: ast.expr) -> str:
    """The last name of a receiver: ``instance`` for ``instance``,
    ``_primary_instance`` for ``self._primary_instance``."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _llama_resets(tree: ast.AST) -> list:
    """Line numbers where a Llama's reset is called or passed on: ``x.reset()``,
    ``x.reset`` handed to a thread pool or kept, ``getattr(x, "reset")``."""
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "reset":
            receiver = node.value
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and node.args[1].value == "reset"
        ):
            receiver = node.args[0]
        else:
            continue
        if _receiver_name(receiver) in _LLAMA_NAMES:
            lines.append(node.lineno)
    return lines


def test_no_llama_reset_remains_in_the_server():
    """Every Llama reset goes through soft_reset (or an explicit memory_clear
    where a wipe is meant); a raw reset on an instance would silently change
    meaning with the binding version. Read from the syntax tree, so a reset
    passed by reference (``run_in_threadpool(instance.reset)``, the session
    manager's fallback for doubles until 2026-12-13) counts as much as a
    call."""
    hits = []
    for sub in ("inference", "core", "api", "preprocessing"):
        for f in (ROOT / sub).rglob("*.py"):
            for line in _llama_resets(ast.parse(f.read_text())):
                hits.append(f"{f.relative_to(ROOT)}:{line}")
    assert not hits, "raw Llama resets:\n" + "\n".join(hits)


@pytest.mark.parametrize(
    "source,found",
    [
        ("instance.reset()", True),
        ("await run_in_threadpool(instance.reset)", True),
        ("self._primary_instance.reset()", True),
        ("fn = getattr(llama, 'reset')", True),
        ("batch.reset()", False),
        ("soft_reset(instance)", False),
    ],
    ids=["call", "by-reference", "attribute-receiver", "getattr", "batch", "soft"],
)
def test_the_reset_check_reads_calls_and_references(source, found):
    assert bool(_llama_resets(ast.parse(source))) is found
