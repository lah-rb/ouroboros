"""Shared fixtures and fakes for the main test suite.

First installment of the TESTING.md reduce-while-broadening roadmap
(2026-07-21): the fakes and fixtures that existed in per-file copies —
ScriptedInferenceEffects lived in SIX files, the compiled-flow /
turn-renderer / schema-registry fixtures in four — live here once.

Conventions (TESTING.md):
- New shared fixtures go HERE, not in individual files.
- ``load_compiled_flow`` parses flows/compiled.json (cached once per
  session) — add per-flow convenience fixtures below as more files
  migrate onto it.
- ``real_schema_registry`` is deliberately NOT autouse suite-wide;
  modules that need a clean default registry opt in with
  ``pytestmark = pytest.mark.usefixtures("real_schema_registry")``.
"""

from __future__ import annotations

import copy
import functools
import ipaddress
import json
import os
import socket
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from agent.effects.mock import MockEffects
from agent.models import FlowDefinition
from agent.schema_registry import set_default_registry
from agent.turn_renderer import TurnRenderer

REPO_ROOT = Path(__file__).resolve().parent.parent


class ScriptedInferenceEffects:
    """Minimal effects fake: returns scripted InferenceResults in order,
    recording every prompt. The canonical copy (previously duplicated in
    six test files)."""

    def __init__(self, responses):
        self.responses = responses
        self.calls_made = 0
        self.prompts_seen: list[str] = []

    async def run_inference(self, prompt, config_overrides=None):
        self.prompts_seen.append(prompt)
        if self.calls_made >= len(self.responses):
            raise RuntimeError("Scripted responses exhausted")
        r = self.responses[self.calls_made]
        self.calls_made += 1
        return r


class StubStepOutput:
    """One-attribute stand-in for ``StepOutput`` fed to ``resolve_rule``.

    Rule resolution reads only ``.result``, so the tests that exercise routing
    never needed the real model. Previously four byte-identical copies
    (test_data_patch, test_quality_fix_loop, test_quality_gate_ux_gate,
    test_verify_before_harvest_routing).
    """

    def __init__(self, result: dict) -> None:
        self.result = result


class ScriptedCommandEffects(MockEffects):
    """MockEffects that pops scripted results for shell invocations.

    Anything dispatched through ``/bin/sh`` consumes the next queued
    ``CommandResult``; every other command falls through to MockEffects'
    normal handling. Previously three identical copies (test_repair_scope,
    test_repair_test_loop, plus a nested ``_Seq`` inside a test function in
    the file that already defined it).
    """

    def __init__(self, results, **kw) -> None:
        super().__init__(**kw)
        self._seq = list(results)

    async def run_command(self, command, **kw):
        if command and command[0] == "/bin/sh" and self._seq:
            return self._seq.pop(0)
        return await super().run_command(command, **kw)


def quality_gate_result(*tasks) -> dict:
    """A failing quality-gate result carrying ``tasks`` as its fix list."""
    return {"quality_results": {"all_passing": False, "fix_tasks": list(tasks)}}


def papers_bank(records) -> dict:
    """A ``databank/papers.jsonl`` file map from record dicts (JSONL text).

    Shared by the research gate/plan tests ONLY. Other suites define their own
    ``_bank`` with genuinely different shapes — test_flow_set_extractor returns
    the raw JSONL string rather than a file map, and test_curation_actions
    builds different records — so those stay local on purpose.
    """
    return {"databank/papers.jsonl": "\n".join(json.dumps(r) for r in records) + "\n"}


@functools.lru_cache(maxsize=1)
def _compiled_flows() -> dict:
    # REPO_ROOT-anchored, not cwd-relative: ten test files used to do
    # open(os.path.join("flows", "compiled.json")) and passed only because
    # we always invoke pytest from the repo root. `cd tests && pytest
    # test_ingest_workspace.py` failed 6/8 with FileNotFoundError. pytest's
    # rootdir is already correct and does NOT fix this (it never chdirs),
    # so anchoring the path is the only fix — no ini setting substitutes.
    with open(REPO_ROOT / "flows" / "compiled.json") as f:
        return json.load(f)


def load_compiled_flow(name: str) -> FlowDefinition:
    """The real compiled flow by name, VALIDATED (parsed once per run)."""
    return FlowDefinition.model_validate(_compiled_flows()[name])


def compiled_flow(name: str) -> dict:
    """One flow's RAW compiled dict — what the compiler actually emitted.

    Deliberately NOT ``load_compiled_flow``. Validation is not a no-op: it
    DEFAULTS every optional field, so a step dict goes from 8 keys raw to
    18 validated (gaining branches, fit, flow, input_map, max_parallel,
    pre_compute, prompt_template, status, tail_call, turn). Any test asserting on the
    compiler's output — key presence, key sets, ``"tail_call" not in step``,
    rule ordering — must see the raw form, or it silently starts testing
    the model layer's defaults instead of the compiler.

    Use this for compiler-output assertions; use ``load_compiled_flow``
    when you want a real ``FlowDefinition`` to drive. Both exist on
    purpose; collapsing them into one is a behavior change, not a cleanup.

    Returns a fresh deep copy — the underlying parse is ``lru_cache``d and
    handing out the live dict would make it cross-test shared state.
    """
    return copy.deepcopy(_compiled_flows()[name])


def compiled_flows() -> dict:
    """The whole RAW compiled.json (fresh copy). See ``compiled_flow`` for
    why raw. Prefer ``compiled_flow(name)`` unless a test genuinely spans
    flows (e.g. asserting a flow is registered at all)."""
    return copy.deepcopy(_compiled_flows())


@pytest.fixture
def real_schema_registry():
    set_default_registry(None)
    yield
    set_default_registry(None)


@pytest.fixture
def real_turn_renderer() -> TurnRenderer:
    return TurnRenderer(REPO_ROOT / "prompts")


@pytest.fixture
def compiled_create_flow() -> FlowDefinition:
    return load_compiled_flow("create")


@pytest.fixture
def compiled_research_flow() -> FlowDefinition:
    return load_compiled_flow("research")


@pytest.fixture
def compiled_rewrite_flow() -> FlowDefinition:
    return load_compiled_flow("rewrite")


@pytest.fixture
def compiled_set_env_flow() -> FlowDefinition:
    return load_compiled_flow("set_env")


# ── the suite stays inside itself ─────────────────────────────────────
#
# Found by the 2026-12-13 test-suite audit: one download test re-asked its
# URL over the real network (https://x.org/...) with the operator's contact
# address in the User-Agent, 41 tests resolved the operator's real
# ~/.ouroboros_contact and others the real API key files, and one test posted
# a purgeSnapshot to whatever LLMVP was listening on this machine. Each passed
# either way, so nothing noticed. The terminal tests' bash appended every
# command they typed to the operator's ~/.bash_history (1,904 of its 2,000
# lines), and a tier test resolved its arm's workspace under the operator's
# ~/ouroboros-runs, one directory away from signalling the running server.
# The fixtures below close the class: a test sees no credential of the
# operator's, a test that reaches for a host outside this machine or for the
# LLMVP server's default port fails, naming where it went, a shell a test
# starts keeps no history, and the tier arms' workspaces are under the
# session's temporary directory.

#: The operator's home, read once before any test can redirect HOME.
_OPERATOR_HOME = os.path.realpath(os.path.expanduser("~"))


@pytest.fixture(autouse=True)
def _no_operator_credentials(monkeypatch):
    """Every test starts as an unconfigured client: no contact address and no
    API key from the environment or from the operator's home. A test that is
    about a credential sets the knob or points HOME at its own directory
    (tests/test_http_identity.py) and gets what it wrote."""
    from agent import credentials

    real_from_file = credentials._from_file

    def _from_file(key_file: str) -> str:
        path = Path(os.path.realpath(os.path.expanduser(key_file)))
        if path.is_relative_to(_OPERATOR_HOME):
            return ""
        return real_from_file(key_file)

    monkeypatch.setattr(credentials, "_from_file", _from_file)
    for name in (
        "OUROBOROS_CONTACT_EMAIL",
        "SEMANTIC_SCHOLAR_API_KEY",
        "OUROBOROS_CORE_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    resolvers = (credentials.contact_email, credentials.s2_key, credentials.core_key)
    for resolver in resolvers:
        resolver.cache_clear()
    yield
    for resolver in resolvers:
        resolver.cache_clear()


def _llmvp_default_port() -> int:
    from agent.paths import DEFAULT_LLMVP_ENDPOINT

    return urlsplit(DEFAULT_LLMVP_ENDPOINT).port


def _outside_the_suite(host, port) -> str:
    """Why a connection to (host, port) leaves the suite, or ""."""
    if not isinstance(host, str):
        return ""
    name = host.split("%", 1)[0]
    if name not in ("", "localhost"):
        try:
            local = ipaddress.ip_address(name).is_loopback
        except ValueError:
            local = False
        if not local:
            return f"{host}:{port} (not this machine)"
    if port == _llmvp_default_port():
        return f"{host}:{port} (the LLMVP server's default port)"
    return ""


@pytest.fixture(autouse=True)
def _no_reach_outside(monkeypatch):
    """A test that looks up or connects to a host outside this machine, or to
    the LLMVP server's default port on it, is refused with a network error
    (which is what the code under test would see offline) and then FAILS at
    teardown, naming where it went. Production code swallows many network
    errors by design, so the refusal alone would go unnoticed."""
    reached: list[str] = []
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex
    real_getaddrinfo = socket.getaddrinfo

    def _refuse(address) -> bool:
        if isinstance(address, tuple) and len(address) >= 2:
            why = _outside_the_suite(address[0], address[1])
            if why:
                reached.append(why)
                return True
        return False

    def connect(self, address):
        if _refuse(address):
            raise ConnectionRefusedError(f"the test suite does not reach {address}")
        return real_connect(self, address)

    def connect_ex(self, address):
        if _refuse(address):
            raise ConnectionRefusedError(f"the test suite does not reach {address}")
        return real_connect_ex(self, address)

    def getaddrinfo(host, port, *args, **kwargs):
        if isinstance(host, bytes):
            host = host.decode("ascii", "replace")
        if isinstance(host, str) and host not in ("", "localhost"):
            try:
                ipaddress.ip_address(host.split("%", 1)[0])
            except ValueError:
                reached.append(f"{host} (a name lookup)")
                raise socket.gaierror(
                    socket.EAI_NONAME, f"the test suite does not look up {host}"
                ) from None
        return real_getaddrinfo(host, port, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    yield reached
    if reached:
        pytest.fail(
            "the test reached outside the suite: " + "; ".join(sorted(set(reached))),
            pytrace=False,
        )


@pytest.fixture(autouse=True)
def _no_shell_history(monkeypatch):
    """A shell started by a test (the PTY sessions run an interactive bash
    with the parent's environment) writes no history file."""
    monkeypatch.setenv("HISTFILE", "/dev/null")


#: Where the tier arms' workspaces live in production, read before any test
#: moves them (tests/test_tier_work_root.py asserts on the durable default).
def _production_tier_roots():
    from agent.tier import runner

    return runner.TIER_WORK_ROOT, runner._LEGACY_TIER_WORK_ROOT


PRODUCTION_TIER_ROOTS = _production_tier_roots()


@pytest.fixture(autouse=True)
def _tier_workspaces_under_tmp(monkeypatch, tmp_path_factory, request):
    """No test resolves a tier arm's workspace in the operator's runs
    directory: a fresh arm starts by removing its workspace, and a resumed
    one stops the server when the workspace holds another mission. Both roots
    point below the session's temporary directory (not created: a test that
    needs a workspace makes it)."""
    from agent.tier import runner

    root = tmp_path_factory.getbasetemp() / "tier_roots" / request.node.name[:80]
    monkeypatch.setattr(runner, "TIER_WORK_ROOT", root / "tier_work")
    monkeypatch.setattr(runner, "_LEGACY_TIER_WORK_ROOT", root / "legacy_tier")


@pytest.fixture(autouse=True)
def _table_triage_gate_off(monkeypatch):
    """The table-triage pack gate (2026-10-03) is OFF suite-wide: an accepted,
    unpacked paper in a test that predates the gate would otherwise wait for
    a lane the test never runs. tests/test_table_triage_lane.py switches it
    back on for itself."""
    monkeypatch.setenv("OUROBOROS_TABLE_TRIAGE", "0")


@pytest.fixture(autouse=True)
def _forget_the_last_reported_window():
    """agent.context_fit remembers the window LLMVP last reported, for the
    synchronous prompt formatters that cannot ask; one test's 262k server must
    not size the next test's terminal view."""
    import agent.context_fit as cf

    cf._last_window = None
    yield
    cf._last_window = None


@pytest.fixture(autouse=True)
def _reset_curate_fault_backoff():
    """The curate drain's fault backoff is process state: a key one test
    faults must not stay backed off for the next test."""
    from agent.actions import curation_actions as ca

    ca._CURATE_FAULT_BACKOFF.clear()
    yield
    ca._CURATE_FAULT_BACKOFF.clear()
