"""Symmetric lanes, P1 (2026-10-08): the effects a lane uses are the same for
a local and a routed lane (plan: ~/.claude/plans/gentle-herding-kitten.md).

- one route reader (agent/effects/route.py) for every "which server" question;
- host-scoped reads (health, liveness, thinking, capacity, sessions) follow
  the lane's domain through ChildEffects, without changing what a probe for a
  missing method sees;
- sessions stay on the server they were opened on;
- the figure tool is pointed at the lane's host; an unrouted lane's argv is
  byte-identical;
- the serving window is the routed lane's declared seat.
"""

from __future__ import annotations

import json
import os

import pytest

import agent.actions.curation_actions as ca
from agent.actions.drain_lane import server_alive
from agent.effects.child import ChildEffects
from agent.effects.local import LocalEffects
from agent.effects.mock import MockEffects
from agent.effects.route import lane_domain, lane_route, route_argv, route_seat_tokens

MAC = {
    "endpoint": "http://192.168.1.209:8008/graphql",
    "model": "muse-mac",
    "seat_tokens": 32768,
}
ROUTES = {
    "mac": MAC,
    "ocr": {
        "endpoint": "http://box:8008/graphql",
        "layout_endpoint": "http://box:8010/",
    },
}


class _Parent:
    """A parent effects with the routes and one host-scoped method."""

    _llmvp_domains = ROUTES

    def __init__(self):
        self.calls = []

    async def inference_pool_health(self, domain: str = "") -> dict:
        self.calls.append(("inference_pool_health", domain))
        return {"kvPoolTokens": 1} if domain != "mac" else {}

    async def cache_health(self) -> dict:  # an older parent: no domain keyword
        self.calls.append(("cache_health", None))
        return {"nCtxSeq": 4096}


def test_the_route_reader():
    local = ChildEffects(_Parent(), "figtext")
    mac = ChildEffects(_Parent(), "figtext_mac1", inference_domain="mac")
    assert lane_domain(local) == "" and lane_route(local) == {}
    assert lane_domain(ChildEffects(_Parent(), "x", inference_domain="default")) == ""
    assert lane_route(ChildEffects(_Parent(), "x", inference_domain="nope")) == {}
    assert lane_route(mac) == MAC and route_seat_tokens(mac) == 32768
    assert route_argv(MAC) == [
        "--llmvp-url",
        "http://192.168.1.209:8008",
        "--model",
        "muse-mac",
    ]
    assert route_argv(ROUTES["ocr"]) == ["--llmvp-url", "http://box:8008"]
    assert route_argv(ROUTES["ocr"], layout=True)[-2:] == [
        "--layout-url",
        "http://box:8010",
    ]
    assert route_argv({}) == []


@pytest.mark.asyncio
async def test_host_scoped_reads_follow_the_lane_domain():
    parent = _Parent()
    await ChildEffects(
        parent, "figtext_mac1", inference_domain="mac"
    ).inference_pool_health()
    await ChildEffects(parent, "figtext").inference_pool_health()
    await ChildEffects(parent, "x", inference_domain="mac").inference_pool_health(
        domain="ocr"
    )
    assert parent.calls == [
        ("inference_pool_health", "mac"),
        ("inference_pool_health", ""),
        ("inference_pool_health", "ocr"),  # an explicit domain wins
    ]
    # a parent whose method takes no domain is called exactly as before
    assert await ChildEffects(parent, "x", inference_domain="mac").cache_health() == {
        "nCtxSeq": 4096
    }


def test_a_missing_host_scoped_method_stays_missing():
    """server_alive treats an effects without the probe as alive; stamping
    must not invent a method the parent does not have."""

    class _Bare:
        _llmvp_domains = ROUTES

    child = ChildEffects(_Bare(), "x", inference_domain="mac")
    assert getattr(child, "inference_pool_health", None) is None
    assert getattr(child, "fetch_thinking", None) is None


@pytest.mark.asyncio
async def test_liveness_probes_the_lane_host_not_this_one():
    """A routed figtext lane whose host is down must not see THIS host's
    health and book its papers failed (the 2026-08-22 mass-burn shape)."""
    fx = MockEffects(pool_health={"kvPoolTokens": 65536})
    fx._llmvp_domains = ROUTES
    fx._pool_health_by_domain = {"mac": {}}  # the Mac is unreachable
    assert await server_alive(ChildEffects(fx, "figtext")) is True
    assert (
        await server_alive(ChildEffects(fx, "figtext_mac1", inference_domain="mac"))
        is False
    )


class _Client:
    def __init__(self, name):
        self.name, self.calls = name, []

    async def start_session(self, config, **kw):
        self.calls.append("start")
        return f"{self.name}-s1"

    async def session_turn(self, sid, prompt, cfg=None, session_used=0):
        from agent.effects.protocol import InferenceResult

        self.calls.append("turn")
        return InferenceResult(text="ok", tokens_generated=1, finished=True)

    async def end_session(self, sid):
        self.calls.append("end")
        return True

    async def pool_health(self):
        self.calls.append("health")
        return {"kvPoolTokens": 7}


@pytest.mark.asyncio
async def test_a_session_stays_on_the_server_it_was_opened_on(tmp_path):
    (tmp_path / ".agent").mkdir()
    eff = LocalEffects(str(tmp_path), llmvp_domains=ROUTES)
    clients = {"": _Client("local"), "mac": _Client("mac")}
    eff._get_inference = lambda domain="": clients[domain or ""]  # type: ignore[method-assign]
    sid = await ChildEffects(
        eff, "curate_r1", inference_domain="mac"
    ).start_inference_session()
    await eff.session_inference(sid, "p")
    await eff.end_inference_session(sid)
    assert clients["mac"].calls == ["start", "turn", "end"] and clients[""].calls == []
    assert sid not in eff._session_domain
    assert await eff.inference_pool_health(domain="mac") == {"kvPoolTokens": 7}
    assert (
        await eff.capacity_snapshot(domain="mac") is None
    ), "no feed watches the Mac yet (P3)"


@pytest.mark.asyncio
async def test_a_routed_figtext_lane_points_the_tool_at_its_host(monkeypatch):
    from agent.effects.protocol import CommandResult
    from agent.models import StepInput
    from tests.test_fig_review_backend import _bank, _fig_cmd

    monkeypatch.delenv("OUROBOROS_FIG_BACKEND", raising=False)

    async def dispatch(domain):
        fx = MockEffects(files=_bank("a"))
        fx._llmvp_domains = ROUTES
        fx._commands[os.path.join(ca._repo_root(), ca._FIG_TOOL_PY)] = CommandResult(
            return_code=0,
            stdout=json.dumps({"paper_key": "a", "figtext_path": "x", "figs": 1}),
            stderr="",
            command="tool",
        )
        inputs = {"paper_keys": ["a"], "working_directory": "/tmp/x",
                  "mission_id": "m", "goal_id": "g", "flow_directive": "figs"}  # fmt: skip
        child = ChildEffects(fx, "figtext", inference_domain=domain)
        await ca.action_fig_review_batch(
            StepInput(inputs=inputs, context={}, effects=child)
        )
        return _fig_cmd(fx)

    routed = await dispatch("mac")
    assert routed[routed.index("--llmvp-url") + 1] == "http://192.168.1.209:8008"
    assert routed[routed.index("--model") + 1] == "muse-mac"
    local = await dispatch("")
    assert "--llmvp-url" not in local and "--model" not in local
    assert routed[: len(local)] == local, "routing only appends"


@pytest.mark.asyncio
async def test_the_serving_window_is_the_routed_seat():
    import agent.context_fit as cf

    cf._last_window = None
    mac = ChildEffects(_Parent(), "translate_r1", inference_domain="mac")
    assert await cf.serving_window(mac) == (32768, True)
    assert await cf.lane_window(mac) == (32768, "route seat")
    assert await cf.serving_window(ChildEffects(_Parent(), "translate")) == (4096, True)
    assert cf._last_window == 4096
