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


def bare_mission():
    """The least mission a flow that declares a required projection runs on
    (file_ops, diagnose_issue): no goal, no architecture."""
    from agent.persistence.models import MissionConfig, MissionState

    return MissionState(objective="t", config=MissionConfig(working_directory="."))


def load_compiled_flow(name: str) -> FlowDefinition:
    """The real compiled flow by name, VALIDATED (parsed once per run)."""
    return FlowDefinition.model_validate(_compiled_flows()[name])


def reads(step: dict) -> set[str]:
    """The context keys a compiled step lists, required or optional."""
    context = step.get("context") or {}
    return {*(context.get("required") or []), *(context.get("optional") or [])}


def gives(step: dict) -> set[str]:
    """The context keys a compiled step returns, always or not."""
    return {*(step.get("publishes") or []), *(step.get("may_publish") or {})}


def entered_with(flow: FlowDefinition, *held: str) -> FlowDefinition:
    """``flow`` for a test that enters it in its middle: what an earlier step
    would have left in the context is handed in as inputs, so they are
    declared as such."""
    known = flow.input.optional
    opened = flow.input.model_copy(update={"optional": [*known, *held]})
    return flow.model_copy(update={"input": opened})


def what_it_takes(flow: FlowDefinition, **offered) -> dict:
    """Of ``offered``, the inputs ``flow`` declares: one table of sample
    inputs for several flows."""
    refused = flow.input.undeclared(offered)
    return {k: v for k, v in offered.items() if k not in refused}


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


@pytest.fixture
def runtime_prompts_root(tmp_path) -> Path:
    """The runtime's renderers read an empty tmp prompts directory (the
    test writes the templates it needs) through the public seam,
    agent.runtime.init_renderers; the repository's prompts/ and schemas/
    after. A TurnRenderer takes the default schema registry when it is
    built, so the registry is reset first: a test's own registry (a
    `demo` schema) must not stay in the runtime's renderer."""
    from agent.runtime import init_renderers

    init_renderers(tmp_path)
    yield tmp_path
    set_default_registry(None)
    init_renderers()


# ── the databank's two files ──────────────────────────────────────────
#
# papers.jsonl and its extraction sidecar (agent/databank.py). The writers
# split every record between them by EXTRACTION_OWNED_FIELDS, so a test that
# seeds extraction fields into papers.jsonl holds a record production never
# does: the first papers-side booking drops them (the 2026-12-13 audit found
# five curate files doing it). And there is no two-file snapshot: a booking
# that changes both files writes the side whose stale combination is harmless
# FIRST, so a lane reading between the writes, or a crash between them, finds
# no state it trusts wrongly. The audit reversed that order in three writers
# with the whole suite green (tests/test_databank_write_order.py).


def databank_files(records) -> dict[str, str]:
    """papers.jsonl and extraction.jsonl for `records`, each record split by
    EXTRACTION_OWNED_FIELDS as the writers split it (paper_key in both)."""
    from agent.databank import DATABANK_PATH, EXTRACTION_OWNED_FIELDS, EXTRACTION_PATH

    papers = sidecar = ""
    for rec in records:
        own = {k: v for k, v in rec.items() if k in EXTRACTION_OWNED_FIELDS}
        rest = {k: v for k, v in rec.items() if k not in own}
        papers += json.dumps({"paper_key": rec["paper_key"], **rest}) + "\n"
        if len(own) > 1:
            sidecar += json.dumps(own) + "\n"
    return {DATABANK_PATH: papers, EXTRACTION_PATH: sidecar}


class WriteCrash(RuntimeError):
    """The crash RecordingEffects stages at the write it was told to fail."""


class RecordingEffects:
    """Any effects object, its writes recorded in call order, a crash on demand.

    Every attribute is forwarded to ``inner`` (a MockEffects, a LocalEffects
    on tmp_path), so production takes the paths it takes with ``inner`` alone:
    a method ``inner`` lacks is lacking here too. Each call to a method named
    in RECORDED appends ``(method, path)`` to ``writes`` (the call's path
    argument; "" when it names no file). With ``crash_at=n`` the n-th recorded
    call (counting from 1) raises WriteCrash instead of reaching ``inner``, so
    ``inner`` holds exactly what the earlier writes left: the state a crash
    between two writes leaves.

    To record other writes in the same order list (a mission save, an
    event-queue clear), widen RECORDED in a subclass; the methods must be
    coroutines, as every effects write is:

        class MissionRecording(RecordingEffects):
            RECORDED = RecordingEffects.RECORDED + ("save_mission", "ack_events")
    """

    RECORDED: tuple[str, ...] = ("append_file", "write_file")

    def __init__(self, inner, *, crash_at: int | None = None) -> None:
        self.inner = inner
        self.crash_at = crash_at
        self.writes: list[tuple[str, str]] = []

    def __getattr__(self, name):
        if name == "inner":  # an instance built without __init__ (copy, pickle)
            raise AttributeError(name)
        attr = getattr(self.inner, name)
        if name not in self.RECORDED:
            return attr

        async def recorded(*args, **kwargs):
            path = args[0] if args and isinstance(args[0], str) else ""
            self.writes.append((name, kwargs.get("path", path)))
            if len(self.writes) == self.crash_at:
                raise WriteCrash(f"staged crash at write {self.crash_at}: {name}")
            return await attr(*args, **kwargs)

        return recorded


# ── helpers more than one test file uses ──────────────────────────────
#
# A test file that imports a helper from another test file breaks when that
# file renames it (the 2026-12-13 audit found four such imports).


def fleet_domains(mac_model: str, box_profile: str) -> dict:
    """llmvp_domains as the live mission carries them in each fleet state: the
    Mac's curate seat sized by its model, the 3060 box's lanes, and the box's
    OCR domain while it runs the OCR profile."""
    from tools.transition_3060 import BOX, MAC

    d = {
        "curate_remote": {"model": mac_model, "endpoint": MAC,
                          "seat_tokens": 262144 if mac_model.startswith("qwen3-next") else 32768,
                          "seats": 1},
        "table_triage_remote": {"endpoint": MAC, "model": "muse-glimmer-30b-mac", "seat_tokens": 32768},
        "repack_remote": {"endpoint": BOX, "model": "gemma-4-12b-3060", "seat_tokens": 49152},
        "translate_3060": {"endpoint": BOX, "model": "qwen3.5-9b-3060", "seat_tokens": 49152, "seats": 1},
    }  # fmt: skip
    if box_profile == "ocr":
        d["ocr"] = {"endpoint": BOX, "model": "paddle-ocr-vl-3060",
                    "layout_endpoint": "http://192.168.1.76:8010"}  # fmt: skip
    return d


def iter_archive(agent_dir: str, goal_id: str | None = None, kind: str | None = None):
    """The mission archive's records in file order (one goal's file, or every
    goal file then the notes), optionally of one kind."""
    from agent.persistence.archive import ARCHIVE_DIR, GOALS_SUBDIR

    root = os.path.join(agent_dir, ARCHIVE_DIR)
    goals_dir = os.path.join(root, GOALS_SUBDIR)
    if goal_id is not None:
        paths = [os.path.join(goals_dir, f"{goal_id}.jsonl")]
    else:
        listed = sorted(os.listdir(goals_dir)) if os.path.isdir(goals_dir) else []
        paths = [os.path.join(goals_dir, f) for f in listed]
        paths.append(os.path.join(root, "notes.jsonl"))
    for path in paths:
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        if kind is None or rec.get("kind") == kind:
                            yield rec


#: A charter file (charters/v1) for tests that need one: two charters, the
#: first a priority one with an alias, and the priority techniques. The
#: mission's own file (missions/charters/spectra.yaml) is operator data, and
#: an edit to it must not break a test of the code that reads charters.
MINIMAL_CHARTERS = """\
schema: charters/v1
mission: test-spectra
priority_techniques: [libs, raman, ftir]
corpus: Papers that teach a small model to read measured spectra of minerals.
shared_rules: Judge the paper you have read, not its title.
transfer_definition: Transfer material explains the physics behind the spectra.
charters:
  - id: libs
    aspect: LIBS mineral spectra
    priority: true
    aliases: [emission_spectroscopy]
    title: Laser-induced emission spectra
    data_bar: measured
    scope: Emission spectra of minerals and rocks.
    transfer: Plasma physics of the emission.
    out: Anything without a measured spectrum.
  - id: xrd
    aspect: XRD mineral patterns
    title: Diffraction patterns of minerals
    data_bar: measured
    scope: Measured diffraction patterns.
    transfer: Crystallography.
    out: Anything without a measured pattern.
"""


# ── the translation drain's harness ───────────────────────────────────
#
# The drain's tests in several files share one model double and one step
# (the 2026-12-13 audit found them imported from one test module by five
# others, and the drain's module-level claim sets cleared by hand).

#: The engine error TranslatorEffects answers a failing span with.
TRANSLATE_ERR = (
    "GraphQL errors: cycle period 3 x 12 (aborted after 900 generated tokens)"
)


class TranslatorEffects(MockEffects):
    """The translate lane's model: every span comes back as itself (an
    identity "translation" of a Latin-script source passes every gate),
    except a span carrying BAD (always an engine error) or BIG (an error only
    as a whole chunk: its pieces under 8,000 characters translate). Each call
    is recorded as MockEffects records it (``call_count("run_inference")``)."""

    async def run_inference(self, prompt, config=None, **k):  # noqa: D102
        from types import SimpleNamespace

        span = prompt.rsplit("):\n\n", 1)[-1].strip()
        if "BAD" in span or ("BIG" in span and len(span) > 8000):
            result = SimpleNamespace(error=TRANSLATE_ERR, text="")
        else:
            result = SimpleNamespace(error=None, text=span)
        self._record("run_inference", {"config_overrides": config}, result)
        return result


def translate_step(fx):
    """One round of the translate drain over ``fx``'s databank."""
    from agent.models import FlowMeta, StepInput

    meta = FlowMeta(flow_name="translate_drain", step_id="drain")
    return StepInput(context={}, params={}, inputs={}, meta=meta, effects=fx)


@pytest.fixture(autouse=True)
def _translation_claims_clear():
    """The drain's claim, deferral and unreadable sets (module globals)
    start and end every test empty."""
    from agent.actions import translation_actions as ta

    held = (ta._TRANSLATE_CLAIMS, ta._TRANSLATE_DEFERRED, ta._TRANSLATE_UNREADABLE)
    for s in held:
        s.clear()
    yield
    for s in held:
        s.clear()


#: A small paper for the pack's window tests: four sections, so four windows
#: at OUROBOROS_PACK_WINDOW_TOKENS=20 (cap 60), the intro holding no number.
PACK_DOC = (
    "# Paper\n\nIntro text with no numbers.\n\n"
    "## Methods\n\nRaman spectra were collected at 532 nm on quartz with 10 accumulations.\n\n"
    "## Results\n\nPeaks at 465 and 1091 cm-1 were observed for the quartz sample.\n\n"
    "## Discussion\n\nThe 465 band is the A1 mode; the sample count was 3.\n\n"
)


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
def _provenance_reads_no_machines_pointer(monkeypatch, tmp_path_factory):
    """A pack is stamped with the model llmvp/active_config.txt names
    (agent/actions/curate_doc.py). That file is the machine's own, so a test
    starts where there is none (2026-12-29)."""
    from agent.actions import curate_doc

    nowhere = tmp_path_factory.getbasetemp() / "no_llmvp_here"
    monkeypatch.setattr(curate_doc, "_repo_root", lambda: str(nowhere))


@pytest.fixture(autouse=True)
def _tier_workspaces_under_tmp(monkeypatch, tmp_path_factory, request):
    """No test resolves a tier arm's workspace in the operator's runs
    directory: a fresh arm starts by removing its workspace, and a resumed
    one stops the server when the workspace holds another mission. Both roots
    point below the session's temporary directory (not created: a test that
    needs a workspace makes it)."""
    from agent.tier import runner

    root = tmp_path_factory.getbasetemp() / "tier_roots" / request.node.name[:80]
    # nor is anything archived, receipted or looked for there
    monkeypatch.setenv("OUROBOROS_RUNS", str(root / "runs"))
    monkeypatch.setenv("OUROBOROS_FLIGHTS", str(root / "flights"))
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


@pytest.fixture(autouse=True)
def _pacer_never_sleeps(monkeypatch):
    """The process-wide host pacer spaces nothing: at production intervals
    (2 s a made-up host, 3.5 s Semantic Scholar) it slept 45-60 s of every
    run in eight files that are not about spacing, and a test's wait hung on
    which test touched the host last (the 2026-12-13 audit). Each test gets
    a fresh pacer, so request counts start at zero. A file about the spacing
    opts back in by defining a fixture of this name that builds none
    (tests/test_polite_request.py)."""
    from agent.actions import scholarly_actions
    from agent.actions.http_pacer import HostPacer

    pacer = HostPacer(default_interval=0.0, intervals={})
    monkeypatch.setattr(scholarly_actions, "_pacer_singleton", pacer)
    return pacer


@pytest.fixture(autouse=True, scope="session")
def _no_knob_from_the_shell():
    """No test reads a knob from the shell that runs pytest: with
    OURO_HISTORY exported (a mission's setting, or an agent running the suite
    with its run knobs in the environment) 21 history and chat tests failed,
    and 8 fleet tests with OUROBOROS_DISABLE_LANES (the 2026-12-13 audit).
    Every knob in agent/knobs.py is unset for the session; a test about a
    knob sets it with monkeypatch.setenv. Session scope, so this runs before
    every per-test fixture, including those that set a knob for the whole
    suite (_table_triage_gate_off)."""
    from agent.knobs import KNOBS

    with pytest.MonkeyPatch.context() as mp:
        for name in KNOBS:
            mp.delenv(name, raising=False)
        yield


# ── the inference health watchdog's harness ───────────────────────────
#
# InferenceEffect._health_watchdog is the only bound on an inference request
# (its HTTP call runs with timeout=None). tests/test_health_watchdog.py and
# tests/test_watchdog_identity.py drive the real decision loop with scripted
# health payloads through the `_poll_health` seam: no HTTP, no server.


class FakeRequestTask:
    """The request the watchdog guards. The watchdog touches only `.done()`
    and `.cancel()`, so this observes its DECISION. The request finishes on
    its own after `turns` turns of the loop: a case that must not cancel ends
    there, after that many polls, instead of after a wall-clock wait."""

    def __init__(self, turns: int) -> None:
        self.cancels = 0
        self._turns_left = turns

    def done(self) -> bool:
        self._turns_left -= 1
        return self._turns_left < 0

    def cancel(self) -> None:
        self.cancels += 1


def watchdog_effects(payloads, eval_stuck=None):
    """An InferenceEffect whose health polls return `payloads` in order, the
    last one repeating; its timing knobs at zero (stall limit 60 s) and its
    eval-phase limit `eval_stuck`. `fx.polls` counts the polls."""
    from agent.effects.inference import InferenceEffect

    fx = InferenceEffect(endpoint="http://unused")
    fx._watchdog_grace_s = 0
    fx._watchdog_poll_s = 0
    fx._watchdog_stall_s = 60
    fx._watchdog_eval_stuck_s = eval_stuck
    seq = list(payloads)
    fx.polls = 0

    async def _poll(query):
        fx.polls += 1
        return seq[min(fx.polls - 1, len(seq) - 1)]

    fx._poll_health = _poll
    return fx


async def run_watchdog(fx, ceiling=None, request_id="", turns=50) -> bool:
    """Drive the real decision loop until it cancels, returns, or the request
    finishes after `turns` turns. True iff it cancelled. A loop that never
    ends fails the test (10 s) instead of reading as "did not cancel"."""
    import asyncio

    task = FakeRequestTask(turns)
    await asyncio.wait_for(fx._health_watchdog(task, ceiling, request_id), 10)
    return task.cancels > 0


# ── helpers that test files shared by importing one another ───────────
#
# A test module imports nothing from another test module
# (tests/test_code_style.py::test_no_test_module_imports_another): an edit
# made for one file changed what several others ran, and a `tests.`-prefixed
# import loaded a second copy of the module it named. What two files need
# lives here (moved 2026-12-13 from the test files named on each helper).


# The translation drain's papers (from test_translation_bank_and_repair.py,
# test_translate_image_blocks_and_echoed_chunks.py and
# test_translation_rebank.py). The drain's model is TranslatorEffects and its
# step translate_step, above.


def translation_para(i: int, marker: str = "", n: int = 300) -> str:
    """A paragraph of `n` numbered clauses (series `i`); `marker` prefixes
    each, so BAD or BIG makes TranslatorEffects fail it."""
    return " ".join(
        f"{marker}sample{j} of series {i} yields {i * 1000 + j} counts"
        for j in range(n)
    )


#: Russian words cyr_para builds its clauses from.
CYR_WORDS = "спектры комбинационного рассеяния кристалла образца серии дают отсчётов при температуре".split()


def cyr_para(i: int, n: int = 150) -> str:
    """translation_para's Cyrillic sibling: `n` clauses, each with a number."""
    return " ".join(
        f"{CYR_WORDS[j % len(CYR_WORDS)]} {CYR_WORDS[(j + 3) % len(CYR_WORDS)]} {i * 1000 + j} "
        f"{CYR_WORDS[(j + 5) % len(CYR_WORDS)]}"
        for j in range(n)
    )  # fmt: skip


def lingual_paper(**extra) -> dict:
    """Paper p1, accepted, waiting for its Russian markdown's translation."""
    return {
        "paper_key": "p1",
        "extraction_status": "extract_lingual",
        "md_path": "databank/markdown/p1.md",
        "review_status": "accepted",
        "language": "ru",
        **extra,
    }


def translator_fx(src: str, rec: dict, extra_files: dict | None = None):
    """TranslatorEffects over a databank holding `rec` with `src` as p1's
    markdown."""
    files = {
        "databank/papers.jsonl": json.dumps(rec) + "\n",
        "databank/markdown/p1.md": src,
    }
    files.update(extra_files or {})
    return TranslatorEffects(files=files)


def last_extraction_row(fx) -> dict:
    """The last row the drain appended to the extraction sidecar."""
    return json.loads(fx._files["databank/extraction.jsonl"].strip().splitlines()[-1])


def clear_translation_sets() -> None:
    """Empty the drain's claim, deferral and unreadable sets mid-test, as a
    process restart does (the autouse fixture above empties them around
    every test)."""
    from agent.actions import translation_actions as ta

    ta._TRANSLATE_CLAIMS.clear()
    ta._TRANSLATE_DEFERRED.clear()
    ta._TRANSLATE_UNREADABLE.clear()


def rebank_page(i: int, n: int = 40) -> str:
    """A page with its own numbers: every page is ANCHORED."""
    return " ".join(
        f"sample{j} of series {i} yields {i * 1000 + j} counts" for j in range(n)
    )


def rebank_english(text: str) -> str:
    """CapitalisingTranslator's "translation" of `text`."""
    return text.replace("sample", "Sample").replace("method", "Method")


class CapitalisingTranslator(MockEffects):
    """'Translates' by capitalising (rebank_english), and records each span
    it was asked in `asked`; a span carrying BAD fails."""

    asked: list[str]

    async def run_inference(self, prompt, config=None, **k):  # noqa: D102
        from types import SimpleNamespace

        span = prompt.rsplit("):\n\n", 1)[-1].strip()
        self.asked.append(span)
        if "BAD" in span:
            return SimpleNamespace(error="cycle period 3 x 12", text="")
        return SimpleNamespace(error=None, text=rebank_english(span))


def patched_paper(new_page_3: str, *, more: dict | None = None, info=None):
    """A finished translation armed for a patch: page 3 (and the pages in
    `more`) changed, the re-bank's carried chunks banked, `info` as its
    retranslate_info. Returns (effects, the new source, plan_rebank's
    result)."""
    from agent.actions.translation_actions import _parts_path
    from agent.translation_rebank import PAGE_SEP, plan_rebank, units_from_translation

    pages = [rebank_page(i, 110) for i in range(6)]
    old = PAGE_SEP.join(pages)
    en = rebank_english(old)
    new_pages = list(pages)
    new_pages[3] = new_page_3
    for i, page in (more or {}).items():
        new_pages[i] = page
    new = PAGE_SEP.join(new_pages)
    units, _ = units_from_translation(old, en)
    res = plan_rebank(old, new, units)
    bank = [json.dumps({"plan": res["plan"], "src_len": len(new)})] + [
        json.dumps(
            {"idx": i, "n": len(res["plan"]), "src_len": len(new), "attempt": 1,
             "text": t}
        )
        for i, t in res["parts"].items()
    ]  # fmt: skip
    rec = {
        "paper_key": "p1",
        "extraction_status": "extracted",
        "md_path": "databank/markdown/p1.md",
        "md_en_path": "databank/markdown/p1.en.md",
        "translated": True,
        "retranslate": True,
        "translate_epoch": 1,
        "translate_attempts": 0,
        "review_status": "accepted",
        "pack_status": "packed",
        "language": "es",
    }
    if info is not None:
        rec["retranslate_info"] = info
    fx = CapitalisingTranslator(
        files={
            "databank/papers.jsonl": json.dumps(rec) + "\n",
            "databank/markdown/p1.md": new,
            "databank/markdown/p1.en.md": en,
            _parts_path("p1"): "\n".join(bank) + "\n",
        }
    )
    fx.asked = []
    return fx, new, res


# The curate drain's papers (from test_curate_drain.py).


def curate_step(effects):
    """One round of the curate drain over `effects`' databank."""
    from agent.models import FlowMeta, StepInput

    meta = FlowMeta(flow_name="curate_drain", step_id="drain")
    return StepInput(context={}, params={}, inputs={}, meta=meta, effects=effects)


def curate_bank_files(records: list[dict], markdown: dict[str, str]) -> dict[str, str]:
    """databank_files(records) plus each paper's markdown."""
    files = databank_files(records)
    for key, md in markdown.items():
        files[f"databank/markdown/{key}.md"] = md
    return files


def curate_paper(key: str, **extra) -> dict:
    """An extracted, licensed paper owed a review."""
    return {
        "paper_key": key,
        "title": f"Paper {key}",
        "doi": f"10.1/{key}",
        "license": "cc-by",
        "year": 2024,
        "extraction_status": "extracted",
        "figure_count": 0,
        **extra,
    }


def clear_curate_state() -> None:
    """Empty the curate drain's module-level claims, caches and backoff."""
    from agent.actions.curate_doc import CURATE_CLAIMS, DOC_SIZE_CACHE
    from agent.actions.curation_actions import _CURATE_BOOKED, _CURATE_FAULT_BACKOFF

    CURATE_CLAIMS.clear()
    DOC_SIZE_CACHE.clear()
    _CURATE_BOOKED.clear()
    _CURATE_FAULT_BACKOFF.clear()


# A charter-mode review session's model (from test_charters.py).


class SessionScriptEffects(MockEffects):
    """MockEffects with turn ids, a scriptable rewind and a prompt log: each
    session turn answers the next of `responses`."""

    def __init__(self, responses, rewind_ok=True, files=None):
        super().__init__(files=files or {"databank/papers.jsonl": ""})
        self._responses = list(responses)
        self.prompts, self.rewinds, self.ended, self.configs = [], [], [], []
        self._turn, self._rewind_ok = 0, rewind_ok

    async def start_inference_session(self, config=None, **kw):
        return "s1"

    async def session_inference(self, session_id, prompt, config_overrides=None):
        from agent.effects.protocol import InferenceResult

        self._turn += 1
        self.prompts.append(prompt)
        self.configs.append(config_overrides or {})
        return InferenceResult(
            text=self._responses.pop(0), tokens_generated=5, session_turn_id=self._turn
        )

    async def rewind_inference_session_turn(self, session_id, turn_id):
        self.rewinds.append(turn_id)
        return {"ok": self._rewind_ok, "reason": "" if self._rewind_ok else "refused"}

    async def end_inference_session(self, session_id):
        self.ended.append(session_id)
        return True


def json_fence(obj) -> str:
    """`obj` as a fenced JSON reply."""
    return "```json\n" + json.dumps(obj) + "\n```"


# The inference client LocalEffects builds per server (from
# test_history_ingestion.py).


class FakeInferenceClient:
    """Stands in for InferenceEffect: returns a rich InferenceResult and
    records each call in `calls`."""

    def __init__(self, text="the answer", thinking="because"):
        self.text = text
        self.thinking = thinking
        self.calls: list[dict] = []

    async def run_inference(
        self, prompt, config_overrides=None, static_prefix=None, flow_key=None
    ):
        from agent.effects.protocol import InferenceResult

        self.calls.append(
            {"prompt": prompt, "static_prefix": static_prefix, "flow_key": flow_key}
        )
        return InferenceResult(
            text=self.text,
            tokens_generated=3,
            finished=True,
            request_id="ouro-abc123",
            cached_prefix_tokens=100,
            fresh_prefill_tokens=20,
            generated_tokens=3,
            cache_hit=True,
            prefill_ms=10.0,
            decode_ms=30.0,
            end_reason="stop",
        )

    async def session_turn(
        self, session_id, prompt, config_overrides=None, *, session_used=0
    ):
        from agent.effects.protocol import InferenceResult

        self.calls.append({"session": session_id, "prompt": prompt})
        return InferenceResult(
            text=self.text,
            tokens_generated=3,
            finished=True,
            request_id=session_id,
            generated_tokens=3,
            session_turn_id=4,
            end_reason="stop",
        )

    async def fetch_thinking(self, request_id=""):
        return self.thinking

    async def health(self):
        return {}


# fig_review's dispatch (from test_fig_review_backend.py).


def fig_review_argv(fx) -> list[str]:
    """The argv fig_review was dispatched with."""
    runs = [c for c in fx._calls if c.method == "run_command"]
    assert runs, "fig_review was never dispatched"
    return list(runs[-1].args["command"])


def fig_review_bank(*keys) -> dict:
    """A databank of extracted papers with one figure each."""
    return {
        "databank/papers.jsonl": "\n".join(
            json.dumps(
                {
                    "paper_key": k,
                    "access_status": "oa_pdf",
                    "extraction_status": "extracted",
                    "figure_count": 1,
                }
            )
            for k in keys
        )
    }


# A paper with English prose and German table labels (from
# test_foreign_labels.py).

GERMAN_TABLE = (
    "<table><tr><td>Mineral</td><td>Formel</td><td>Raumgruppe</td><td>Elementarzelle</td></tr>"
    + "".join(
        f"<tr><td>Granat {i}</td><td>Ca3Al2[SiO4]3</td><td>Ia3d</td><td>a = 11.85 mit Farbe und Dichte</td></tr>"
        for i in range(6)
    )
    + "</table>"
)  # fmt: skip
ENGLISH_PROSE = (
    "Garnets of the grossular-andradite series were measured by Raman spectroscopy. "
    * 30
)


# file_ops' module-fix region over the real patch_module flow (from
# test_module_frame_edit_bound.py): the region's exits are terminal stubs,
# each with the status that names its step.

FILE_OPS_MODULE_FIX_EXITS = (
    "lookup_env",
    "compile_report_failure",
    "compile_report_bail",
    "run_rewrite",
    "run_patch",
    "run_add_symbol",
    "run_data_patch",
    "run_create",
    "next_import_fix",
)


def file_ops_module_fix_region() -> FlowDefinition:
    """file_ops cut to its module-fix region, entering at check_exists."""
    fo = compiled_flow("file_ops")
    end = {"action": "noop", "description": "end", "terminal": True}
    steps = dict(fo["steps"])
    for name in FILE_OPS_MODULE_FIX_EXITS:
        steps[name] = {**end, "status": name}
    kept = ("check_exists", "read_target", "check_module_fix",
            "remove_module_line", "run_module_frame_edit",
            "reread_after_module_fix", "extract_symbols",
            "run_localize", *FILE_OPS_MODULE_FIX_EXITS)  # fmt: skip
    steps = {name: step for name, step in steps.items() if name in kept}
    return FlowDefinition.model_validate(
        {**fo, "steps": steps, "entry": "check_exists", "returns": {}}
    )


def dispatch_module_fix(fx, **inputs):
    """Run the module-fix region for util.py's quality issue over `fx`."""
    import asyncio

    from agent.actions.registry import build_action_registry
    from agent.runtime import execute_flow

    return asyncio.run(
        execute_flow(
            flow_def=file_ops_module_fix_region(),
            inputs={
                "mission_id": "m",
                "goal_id": "g",
                "target_file_path": "util.py",
                "flow_directive": "Fix the quality issue in util.py",
                "working_directory": "",
                **inputs,
            },
            action_registry=build_action_registry(),
            effects=fx,
            flow_registry={"patch_module": load_compiled_flow("patch_module")},
            max_steps=60,
        )
    )


# ── earned prompt rules: softened to warnings ────────────────────────
#
# The owner's ruling of 2026-12-14: "Only evidenced prompt pins should be
# kept and should be softened to warnings." The kept ones are rows of
# tests/test_earned_prompt_rules.py; this helper is their whole check. It
# never fails: a reword that drops the wording of a rule an incident paid
# for is shown in the warnings summary, with the evidence, for a person to
# judge.


class EarnedPromptRuleWarning(UserWarning):
    """A prompt no longer carries the wording of a rule an incident earned."""


def warn_if_earned_rule_gone(
    text: str | None,
    *,
    where: str,
    rule: str,
    evidence: str,
    anchors: tuple[str, ...] = (),
    absent: tuple[str, ...] = (),
) -> list[str]:
    """Warn, never fail, when `text` lost an anchor of `rule` (or a retired
    wording in `absent` came back). `text` None means the source itself is
    gone. Returns what was found wrong, for the caller's own use."""
    import warnings

    if text is None:
        wrong = [f"the source {where} is gone"]
    else:
        wrong = [f"missing {a!r}" for a in anchors if a not in text]
        wrong += [f"back again {a!r}" for a in absent if a in text]
    if wrong:
        warnings.warn(
            EarnedPromptRuleWarning(
                f"earned prompt rule {rule!r} ({where}): {'; '.join(wrong)}. "
                f"Evidence: {evidence}"
            ),
            stacklevel=2,
        )
    return wrong


class Blanks(dict):
    """A prompt's namespace for a test of some of its text: every value not
    given is an empty one."""

    def get(self, key, default=None):
        value = super().get(key)
        return "" if value is None else value


def blanks(**spaces) -> dict:
    """Namespaces of a render, each with an empty value for what is not given."""
    return {name: Blanks(spaces.get(name, {})) for name in ("input", "context", "meta")}
