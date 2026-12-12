"""The context probe's boot check reads health's status field.

`healthy()` was `"ok" in json.dumps(answer)`: any GraphQL error body whose
message held the letters "ok" (every "token ..." message does) read as a
healthy server, and the probe would then generate into a rung that never
came up. llmvp/core/context_probe.py is stdlib-only; it is loaded by path.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "llmvp" / "core" / "context_probe.py"
_spec = importlib.util.spec_from_file_location("_context_probe_healthy", _PATH)
cp = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = cp  # dataclasses resolve the module by name
_spec.loader.exec_module(cp)


@pytest.mark.parametrize(
    "answer, up",
    [
        ({"data": {"health": {"status": "ok"}}}, True),
        ({"data": {"health": {"status": "loading"}}}, False),
        ({"errors": [{"message": "invalid token in the request"}]}, False),
        ({"data": None, "errors": [{"message": "Cannot query field 'ok'"}]}, False),
    ],
)
def test_healthy_reads_the_status_field(monkeypatch, answer, up):
    monkeypatch.setattr(cp, "q", lambda query, timeout: answer)
    assert cp.healthy() is up


def test_an_unreachable_server_is_not_healthy(monkeypatch):
    def down(query, timeout):
        raise OSError("connection refused")

    monkeypatch.setattr(cp, "q", down)
    assert cp.healthy() is False


def test_guard_facts_come_from_health_while_the_server_answers():
    """A log line quoting a code (or the word UNSERVABLE in some other message)
    decides nothing while health can be asked."""
    noisy = "llama_decode failed (code -3): ...\\nUNSERVABLE quoted in a hint"
    assert cp.guard_facts({"decodeFailures": 0, "unservable": False}, noisy) == (
        False,
        False,
    )
    assert cp.guard_facts({"decodeFailures": 2, "unservable": True}, "") == (
        True,
        True,
    )


def test_a_server_that_cannot_be_asked_is_read_from_its_log():
    log = "llama_decode failed (code -3): out of memory\n🛑 UNSERVABLE: 2 fatal decodes"
    assert cp.guard_facts({}, log) == (True, True)
    assert cp.guard_facts({}, "") == (False, False)
