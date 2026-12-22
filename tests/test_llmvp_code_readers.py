"""Every code LLMVP sends is read on purpose by each of its readers (2026-12-21).

LLMVP's refusal codes (llmvp/core/errors.py CODES) are read in two places
outside the server: the agent's FailureKind (agent/effects/protocol.py, every
member's reading stated in _READINGS) and the host tools' llmvp_wire
(tools/pdf_extract/llmvp_wire.py, SERVER_SIDE_CODES and REQUEST_SIDE_CODES).
A code added to LLMVP and to neither read as OTHER (not server-side: a lane
banked it against the paper) and as "not a wire fault". These tests make the
three agree, so a new code is placed in each, never read by a default.
"""

from __future__ import annotations

import importlib.util
import os
import sys

from agent.effects.protocol import FailureKind

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_ROOT, path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


#: LLMVP's errors module (standard library only), loaded by path: llmvp/ on
#: sys.path would shadow the repository's packages.
_ERRORS = _load("_llmvp_errors_codes", "llmvp/core/errors.py")
sys.path.insert(0, os.path.join(_ROOT, "tools", "pdf_extract"))
try:
    import llmvp_wire  # noqa: E402
finally:
    sys.path.pop(0)


def test_every_llmvp_code_is_a_failure_kind_and_every_coded_kind_is_sent():
    codes = set(_ERRORS.CODES)
    for code in codes:
        assert FailureKind.from_code(code).name == code, code
    # from_code answers OTHER for a name LLMVP does not send (OTHER's own too)
    coded = {
        k.name
        for k in FailureKind
        if k is not FailureKind.OTHER and FailureKind.from_code(k.name) is k
    }
    assert coded == codes


def test_the_host_tools_place_every_code_on_one_side():
    server, request = llmvp_wire.SERVER_SIDE_CODES, llmvp_wire.REQUEST_SIDE_CODES
    assert not server & request
    assert server | request == set(_ERRORS.CODES)


def test_the_agent_and_the_host_tools_agree_which_codes_are_the_servers():
    agent_side = {
        code for code in _ERRORS.CODES if FailureKind.from_code(code).server_side
    }
    assert agent_side == llmvp_wire.SERVER_SIDE_CODES


def test_a_deliberate_unload_is_its_own_kind_server_side_and_never_retried():
    kind = FailureKind.from_code("MODEL_UNLOADED")
    assert kind is FailureKind.MODEL_UNLOADED
    assert kind.server_side and not kind.retried
    assert kind is not FailureKind.MODEL_NOT_LOADED
