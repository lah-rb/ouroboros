"""Tests for the chat server (agent/chat_server.py) — the browser-facing
GraphQL surface of ouroboros.py chat-serve.

Covers the load-bearing seams without a model or a live LLMVP:
  - flow-set registration and the compiled chat_control graph,
  - the mission-config ``port`` field,
  - the search block (what search did on the turn, every hit in full),
  - the step→notice mapping,
  - full turns through chat_control on MockEffects: notices in step order,
    then the final answer chunk; a failed turn names its cause,
  - THE FIRST LIVE RUN'S DEFECTS (2026-12-09, run 20261209T083749-bc74e3,
    found on review): every turn's history is recorded, an abandoned turn
    never overlaps the next, the server refuses other origins,
  - the GraphQL surface itself with a scripted driver: health / ask / chatTurn.
"""

from __future__ import annotations

import asyncio
import os
import threading

import pytest
import yaml as _yaml

from agent.chat_server import (
    WAITING_NOTICE,
    ChatChunk,
    ChatDriver,
    ChatTurnFailed,
    build_app,
    step_notice,
)
from agent.effects.mock import MockEffects
from agent.effects.protocol import InferenceResult
from agent.flow_sets import FLOW_SETS
from tests.conftest import compiled_flows

CHARTER = "You are the middle manager of a programming shop."

# ── Flow-set registration and the compiled graph ────────────────────────


def test_chat_flow_set_registered():
    """chat-serve's driver enters via the registry; a rename here would
    strand every chat turn with 'Flow not found in registry'."""
    spec = FLOW_SETS["chat"]
    assert spec.entry_flow == "chat_control"
    # Stateless turn flow: no goal ladder, a lone terminal rule.
    assert [r.phase for r in spec.phases] == ["complete"]


def test_a_turn_the_model_cannot_answer_ends_failed():
    """The first live run: both model calls failed (LLMVP unreachable), and
    the cycle still ended `success` — compose's only rule went to `done`.
    An answer with no tokens now ends at a failed terminal."""
    steps = compiled_flows()["chat_control"]["steps"]
    assert steps["compose_answer"]["resolver"]["rules"] == [
        {"condition": "result.tokens_generated > 0", "transition": "done"},
        {"condition": "true", "transition": "no_answer"},
    ]
    assert steps["no_answer"]["terminal"] is True
    assert steps["no_answer"]["status"] == "failed"
    assert steps["done"]["status"] == "success"


def test_with_no_search_tool_there_is_no_search_decision():
    flow = compiled_flows()["chat_control"]
    assert flow["entry"] == "route"
    assert flow["steps"]["route"]["resolver"]["rules"][0] == {
        "condition": "input.get('search_available') == false",
        "transition": "compose_answer",
    }


# ── Mission-config port field ───────────────────────────────────────────


@pytest.mark.parametrize(
    ("yaml_text", "expected"),
    [
        pytest.param("port: 9012\nobjective: x\n", 9012, id="explicit"),
        pytest.param("objective: x\n", 8009, id="default"),
    ],
)
def test_mission_config_port(yaml_text, expected):
    from agent.mission_config import MissionYAMLConfig

    cfg = MissionYAMLConfig(**_yaml.safe_load(yaml_text))
    assert cfg.port == expected


@pytest.mark.parametrize("bad", [0, 70000, -1])
def test_mission_config_port_rejects_out_of_range(bad):
    from agent.mission_config import MissionYAMLConfig

    with pytest.raises(ValueError):
        MissionYAMLConfig(objective="x", port=bad)


def test_the_demo_mission_keeps_chat_state_out_of_the_repository():
    """The first live run used working_dir "." and wrote an 80 MB history —
    a snapshot of the whole checkout — into the repository root."""
    from agent.mission_config import load_mission_config

    cfg = load_mission_config("chat_demo")
    assert "working_dir" in cfg.model_fields_set
    assert cfg.working_dir.startswith("~/ouroboros-runs/")


# ── The search block: what search did on this turn ──────────────────────

_HIT = {
    "query": "python latest version",
    "url": "https://example.com/a",
    "title": "A title",
    "content": "Python 3.14 released. " * 200,  # ~4,400 chars
}


@pytest.mark.parametrize(
    ("params", "expect"),
    [
        pytest.param({"choice": "answer_directly"}, "", id="answered-directly"),
        pytest.param({"choice": ""}, "", id="no-decision"),
        pytest.param(
            {"available": False},
            "Web search is unavailable on this server",
            id="no-search-tool",
        ),
        pytest.param(
            {"choice": "web_search", "query": "python latest", "source": []},
            'You searched the web for: "python latest"\n'
            "The search returned no results.",
            id="searched-found-nothing",
        ),
        pytest.param(
            {"choice": "web_search", "query": "q", "source": [{"no_url": True}]},
            "The search returned no results.",
            id="hit-without-url-or-content",
        ),
    ],
)
def test_the_search_block_says_what_search_did(params, expect):
    from agent.formatters import format_chat_search_block

    out = format_chat_search_block(params, {})
    if expect == "":
        assert out == ""
    else:
        assert expect in out


def test_every_hit_reaches_the_answer_in_full():
    """The first version cut each hit to 800 characters and kept five —
    model-facing evidence is never truncated."""
    from agent.formatters import format_chat_search_block

    hits = [dict(_HIT, url=f"https://example.com/{i}") for i in range(7)]
    out = format_chat_search_block(
        {"choice": "web_search", "query": "python latest version", "source": hits},
        {},
    )
    for i in range(7):
        assert f"[{i + 1}] A title\nhttps://example.com/{i}" in out
    assert out.count(_HIT["content"].strip()) == 7


# ── Step → notice mapping ───────────────────────────────────────────────


@pytest.mark.parametrize(
    ("flow", "step", "expected"),
    [
        pytest.param("chat_control", "decide", "Thinking…", id="decide"),
        pytest.param("chat_control", "run_search", "Searching the web…", id="search"),
        pytest.param("chat_control", "compose_answer", "Writing answer…", id="compose"),
        pytest.param("chat_control", "route", None, id="route-silent"),
        pytest.param("chat_control", "done", None, id="terminal-silent"),
        pytest.param("mission_control", "check_phase", None, id="other-sets-silent"),
    ],
)
def test_step_notice(flow, step, expected):
    assert step_notice(flow, step) == expected


# ── Full turns through chat_control on MockEffects ──────────────────────


class _Recording(MockEffects):
    """MockEffects that keeps every prompt whole (the base keeps 100 chars)
    and can answer a call with an inference error."""

    def __init__(self, replies: list, **kw):
        super().__init__(**kw)
        self.replies = list(replies)
        self.prompts: list[str] = []

    async def run_inference(self, prompt, config_overrides=None, **kw):
        self.prompts.append(prompt)
        reply = self.replies.pop(0)
        if isinstance(reply, InferenceResult):
            return reply
        return InferenceResult(text=reply, tokens_generated=len(reply.split()))


def _driver(effects, *, search_available=True, monkeypatch=None) -> ChatDriver:
    if monkeypatch is not None:
        monkeypatch.setattr(
            ChatDriver, "exa_key_present", property(lambda self: search_available)
        )
    driver = ChatDriver(
        working_dir=os.getcwd(),
        llmvp_endpoint="http://localhost:8008/graphql",
        charter=CHARTER,
        effects_factory=lambda: effects,
    )
    driver.start()
    return driver


async def _turn(driver, message="What Python version is current?"):
    return [c async for c in driver.run_turn(message)]


@pytest.mark.asyncio
async def test_run_turn_search_path(monkeypatch):
    """route → decide → web_search → exa (scripted hits) → compose: one
    notice per mapped step, in order, then the final answer chunk. The query
    the model named is the one searched, and compose sees the hit."""
    mock = _Recording(
        [
            '{"choice": "web_search", "query": "python latest version"}',
            "Python 3.14 is the current stable release.",
        ]
    )
    mock._state["mcp_tool_responses"] = {
        "web_search_exa": {
            "results": [
                {
                    "url": "https://docs.python.org/whatsnew",
                    "title": "What's New in Python",
                    "content": "3.14 released.",
                }
            ]
        }
    }
    chunks = await _turn(_driver(mock, monkeypatch=monkeypatch))

    notices = [c.notice for c in chunks if c.notice]
    assert notices == ["Thinking…", "Searching the web…", "Writing answer…"]
    final = chunks[-1]
    assert final.is_complete is True
    assert final.text == "Python 3.14 is the current stable release."
    assert [c for c in chunks if c.text] == [final]
    (search,) = mock.calls_to("mcp_call_tool")
    assert search.args["query"] == "python latest version"
    assert "https://docs.python.org/whatsnew" in mock.prompts[1]
    assert 'You searched the web for: "python latest version"' in mock.prompts[1]


@pytest.mark.asyncio
async def test_run_turn_direct_answer_path(monkeypatch):
    """answer_directly skips run_search: no search notice, no search block."""
    mock = _Recording(['{"choice": "answer_directly"}', "A direct answer."])
    chunks = await _turn(_driver(mock, monkeypatch=monkeypatch), "What is 2+2?")

    assert [c.notice for c in chunks if c.notice] == ["Thinking…", "Writing answer…"]
    assert chunks[-1].text == "A direct answer."
    assert "WEB SEARCH" not in mock.prompts[1]


@pytest.mark.asyncio
async def test_a_server_that_cannot_search_answers_without_deciding(monkeypatch):
    mock = _Recording(["An answer from what I know."])
    chunks = await _turn(_driver(mock, search_available=False, monkeypatch=monkeypatch))

    assert [c.notice for c in chunks if c.notice] == ["Writing answer…"]
    assert len(mock.prompts) == 1
    assert "Web search is unavailable on this server" in mock.prompts[0]


@pytest.mark.asyncio
async def test_the_charter_is_the_only_statement_of_who_the_model_is(monkeypatch):
    """The persona and the compose role used to restate the charter in their
    own words ("Today your one working tool is web search") — so editing the
    charter changed neither. Both prompts now carry the charter, once."""
    mock = _Recording(['{"choice": "answer_directly"}', "Fine."])
    await _turn(_driver(mock, monkeypatch=monkeypatch))

    for prompt in mock.prompts:
        assert prompt.count(CHARTER) == 1
        assert "working tool is web search" not in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("compose_reply", "said"),
    [
        pytest.param(
            InferenceResult(
                text="",
                tokens_generated=0,
                error="Connection error: All connection attempts failed",
            ),
            "The model did not answer: Connection error: All connection attempts failed",
            id="model-unreachable",
        ),
        pytest.param("", "The model returned an empty answer.", id="empty"),
    ],
)
async def test_a_failed_turn_names_its_cause(monkeypatch, compose_reply, said):
    """The first live run's turn: LLMVP was down, and all the page could
    say was "Sorry, something went wrong"."""
    mock = _Recording(['{"choice": "answer_directly"}', compose_reply])

    with pytest.raises(ChatTurnFailed) as caught:
        await _turn(_driver(mock, monkeypatch=monkeypatch))

    assert str(caught.value) == said


# ── Every turn's history is recorded ────────────────────────────────────


@pytest.mark.asyncio
async def test_every_turn_is_recorded_as_a_run_of_its_own(tmp_path, monkeypatch):
    """run_mission_isolated closes the history store when a run ends. The
    first version opened the store once per server, so only the first turn
    of a server's life was ever recorded. Each turn now opens its own run —
    and records turns, not a snapshot of a workspace it never touches."""
    from agent.effects.local import LocalEffects
    from agent.history.reader import load_events

    replies = iter(
        [
            '{"choice": "answer_directly"}',
            "One.",
            '{"choice": "answer_directly"}',
            "Two.",
        ]
    )

    async def canned(self, prompt, config_overrides=None, **kw):
        text = next(replies)
        return InferenceResult(text=text, tokens_generated=1)

    monkeypatch.setattr(LocalEffects, "run_inference", canned)
    monkeypatch.setattr(ChatDriver, "exa_key_present", property(lambda self: True))
    driver = ChatDriver(
        working_dir=str(tmp_path),
        llmvp_endpoint="http://127.0.0.1:9/graphql",
        charter=CHARTER,
    )
    driver.start()

    answers = [(await _turn(driver, q))[-1].text for q in ("first?", "second?")]

    assert answers == ["One.", "Two."]
    history = tmp_path / ".agent" / "history"
    runs = sorted(
        p.name[: -len(".summary.json")]
        for p in (history / "runs").glob("*.summary.json")
    )
    assert len(runs) == 2
    for run in runs:
        events = load_events(str(tmp_path / ".agent"), run)
        assert sum(e.get("event_type") == "cycle_start" for e in events) == 1
    assert not (history / "repo.git").exists()


# ── An abandoned turn never overlaps the next ───────────────────────────


class _Slow(MockEffects):
    """Every inference takes a moment, and the peak overlap is counted."""

    def __init__(self):
        super().__init__()
        self.inflight = 0
        self.peak = 0
        self._count = threading.Lock()

    async def run_inference(self, prompt, config_overrides=None, **kw):
        with self._count:
            self.inflight += 1
            self.peak = max(self.peak, self.inflight)
        await asyncio.sleep(0.5)
        with self._count:
            self.inflight -= 1
        text = (
            '{"choice": "answer_directly"}'
            if "Emit the one JSON action" in prompt
            else "An answer."
        )
        return InferenceResult(text=text, tokens_generated=2)


@pytest.mark.asyncio
async def test_the_re_ask_after_a_dropped_connection_waits_for_the_first_turn(
    monkeypatch,
):
    """Found on review: closing the stream cancelled the task but not its
    thread, and released the lock — so the page's own re-ask ran beside the
    abandoned turn (two inferences at once on the probe). The lock now
    follows the thread, and the re-ask is told it is waiting."""
    slow = _Slow()
    driver = _driver(slow, monkeypatch=monkeypatch)

    first = driver.run_turn("first?")
    assert (await first.__anext__()).notice == "Thinking…"
    await first.aclose()  # the browser's connection dropped
    chunks = await _turn(driver, "second?")

    assert chunks[0].notice == WAITING_NOTICE
    assert chunks[-1].text == "An answer."
    assert slow.peak == 1
    assert not driver._turn_lock.locked()


# ── Same origin only ────────────────────────────────────────────────────


class _ScriptedDriver:
    """Stands in for ChatDriver at the schema boundary: fixed chunks."""

    llmvp_endpoint = "http://localhost:8008/graphql"
    exa_key_present = True

    def __init__(self, answer="The scripted answer."):
        self.answer = answer

    async def run_turn(self, message):  # noqa: ARG002 — the schema contract
        yield ChatChunk(notice="Thinking…")
        yield ChatChunk(text=self.answer, is_complete=True)

    async def shutdown(self):
        pass


_HEALTH = {"query": "query { health { status } }"}


def _ORIGIN_APP():  # noqa: N802 — reads as the app under test
    return build_app(_ScriptedDriver(), port=8123)


@pytest.mark.parametrize(
    ("origin", "status"),
    [
        pytest.param(None, 200, id="no-origin"),
        pytest.param("http://127.0.0.1:8123", 200, id="the-page-itself"),
        pytest.param("http://localhost:8123", 200, id="the-page-by-name"),
        pytest.param("https://some-site.example", 403, id="another-site"),
        pytest.param("null", 403, id="sandboxed-or-file"),
        pytest.param("http://127.0.0.1:9999", 403, id="another-port"),
    ],
)
def test_requests_from_other_origins_are_refused(origin, status):
    """The first version allowed every origin (CORS "*"), so any page open
    in the browser could POST a turn to the local server and read the
    answer."""
    from starlette.testclient import TestClient

    client = TestClient(_ORIGIN_APP(), base_url="http://127.0.0.1:8123")
    headers = {"origin": origin} if origin else {}
    assert client.post("/graphql", json=_HEALTH, headers=headers).status_code == status


def test_a_page_opened_from_disk_can_find_the_server_and_nothing_more():
    """Opened as file://, chat.html cannot use the server (its requests say
    `Origin: null`, refused above), so it reopens itself from the server.
    It finds out whether the server is up with a plain GET of the page —
    which carries no Origin and must be answered. (The operator opened the
    file from disk after the same-origin guard went in, 2026-12-09: Safari
    and Chrome said the server was down.)"""
    from starlette.testclient import TestClient

    client = TestClient(_ORIGIN_APP(), base_url="http://127.0.0.1:8123")
    page = client.get("/")
    assert page.status_code == 200
    assert "Alpine.data('ouroChat'" in page.text
    assert client.get("/", headers={"origin": "null"}).status_code == 403


def test_websockets_from_other_origins_are_refused():
    """The WebSocket path refuses the same origins. (strawberry checks
    WebSocket origins against the Host header on its own; the guard makes
    both paths answer from one list.)"""
    from starlette.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect

    client = TestClient(_ORIGIN_APP(), base_url="http://127.0.0.1:8123")
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(
            "ws://127.0.0.1:8123/graphql",
            subprotocols=["graphql-transport-ws"],
            headers={"origin": "https://some-site.example"},
        ):
            pass
    with client.websocket_connect(
        "ws://127.0.0.1:8123/graphql",
        subprotocols=["graphql-transport-ws"],
        headers={"origin": "http://127.0.0.1:8123"},
    ) as ws:
        ws.send_json({"type": "connection_init"})
        assert ws.receive_json()["type"] == "connection_ack"


# ── The page ────────────────────────────────────────────────────────────


def test_the_page_registers_its_component_before_alpine_starts():
    """The first version inlined the Alpine bundle ABOVE the page's script.
    The bundle starts Alpine in a microtask right after it runs, so the
    page's `alpine:init` listener was added too late: x-data="ouroChat"
    named nothing, and neither Enter nor Send did anything (found by the
    operator on the first try through the page, 2026-12-09)."""
    from agent.paths import repo_root

    page = open(os.path.join(repo_root(), "chat.html"), encoding="utf-8").read()
    assert "queueMicrotask(()=>Z.start())" in page  # the bundle starts itself
    assert page.index("Alpine.data('ouroChat'") < page.index('id="alpine-bundle"')


# ── The GraphQL surface (scripted driver, no live server) ───────────────


def _schema():
    return build_app(_ScriptedDriver()).state.chat_schema


@pytest.mark.asyncio
async def test_graphql_health_query():
    result = await _schema().execute(
        "query { health { status flowSet llmvpEndpoint exaKeyPresent } }"
    )
    assert not result.errors
    h = result.data["health"]
    assert h["status"] == "ok"
    assert h["flowSet"] == "chat"
    assert h["exaKeyPresent"] is True


@pytest.mark.asyncio
async def test_graphql_ask_query_returns_final_text():
    """The HTTP fallback path: the non-streaming ask returns the answer text
    (notices excluded)."""
    result = await _schema().execute('query { ask(message: "hi") { text } }')
    assert not result.errors
    assert result.data["ask"]["text"] == "The scripted answer."


@pytest.mark.asyncio
async def test_graphql_chat_turn_subscription_streams_chunks():
    """The WS path the browser subscribes to: notice chunk first, then the
    completing text chunk — in order."""
    chunks = []
    async for result in await _schema().subscribe(
        'subscription { chatTurn(message: "hi") { text isComplete notice } }'
    ):
        assert not result.errors
        c = result.data["chatTurn"]
        chunks.append((c.get("notice"), c.get("text"), c.get("isComplete")))
    # Unset fields serialize to their own Python defaults — text '' , notice
    # None; the client treats both as absent either way.
    assert chunks == [
        ("Thinking…", "", False),
        (None, "The scripted answer.", True),
    ]
