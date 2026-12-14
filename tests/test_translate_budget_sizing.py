"""Translation output budgets are sized against the span on the LANE'S server.

2026-10-05: the remote translate lane counted chunk tokens with muse's
tokenizer (the default server) while qwen3-next on the Mac generated -- ~10-20 %
more tokens on the same text -- and fell back to len/2 when the count failed,
about a third of what dense CJK's English needs. Budgets now come from the
lane's own server and are bounded by the lane's window (context_fit), and a
truncated span is retried with all the room the window has.
"""

from __future__ import annotations

import types

import pytest

from agent.actions.curate_doc import estimate_doc_tokens
from agent.actions.translation_actions import (
    _MIN_OUT_TOKENS,
    _TRANSLATE_OUT_MARGIN,
    _WINDOW_SAFETY_TOKENS,
    _render_translate_prompt,
    span_budgets,
)
from agent.context_fit import UNKNOWN_WINDOW, lane_window
from agent.effects.child import ChildEffects
from agent.effects.local import LocalEffects

ROUTE = {
    "endpoint": "http://192.168.1.209:8008/graphql",
    "model": "m",
    "seat_tokens": 65536,
}


class _Counting:
    """Parent effects: counts are 10 tokens per span on the routed server,
    7 on the default one -- so a test can tell which tokenizer answered."""

    def __init__(self):
        self._llmvp_domains = {"curate_remote": ROUTE}
        self.asked: list[str] = []

    async def token_count(self, texts, model="", domain=""):
        self.asked.append(domain)
        return [10 if domain == "curate_remote" else 7 for _ in texts]


@pytest.mark.asyncio
async def test_a_routed_lane_counts_on_its_own_server():
    parent = _Counting()
    lane = ChildEffects(parent, "translate_r1", inference_domain="curate_remote")
    assert await lane.token_count(["a", "b"]) == [10, 10]
    assert await ChildEffects(parent, "translate").token_count(["a"]) == [7]
    assert parent.asked == ["curate_remote", ""]


@pytest.mark.asyncio
async def test_local_effects_count_on_the_lanes_server(tmp_path, monkeypatch):
    """The parent effects ask the routed server's client for a routed lane's
    counts, and the default server's for the rest. (The test this replaces
    read a private attribute of the client and passed with the domain dropped
    from LocalEffects.token_count, 2026-12-13 audit.)"""
    asked: list[str] = []

    class _Client:  # the inference client LocalEffects builds per server
        def __init__(self, endpoint, model_default_temperature=None, model=None):
            self.endpoint = endpoint

        async def token_count(self, texts, model=""):
            asked.append(self.endpoint)
            return [len(t) for t in texts]

    monkeypatch.setattr("agent.effects.local.InferenceEffect", _Client)
    fx = LocalEffects(str(tmp_path), llmvp_domains={"curate_remote": ROUTE})
    assert await fx.token_count(["ab"], domain="curate_remote") == [2]
    assert await fx.token_count(["abc"]) == [3]
    assert asked[0] == ROUTE["endpoint"] and asked[1] != ROUTE["endpoint"]


@pytest.mark.asyncio
async def test_lane_window_is_the_route_seat_else_the_server_window():
    lane = types.SimpleNamespace(
        _inference_domain="curate_remote", _llmvp_domains={"curate_remote": ROUTE}
    )
    assert await lane_window(lane) == (65536, "route seat")
    bare = types.SimpleNamespace()
    assert await lane_window(bare) == (UNKNOWN_WINDOW, "assumed")


@pytest.mark.asyncio
async def test_budget_is_margin_times_the_lane_count_and_ceiling_the_seat_room():
    lane = ChildEffects(_Counting(), "translate_r1", inference_domain="curate_remote")
    ((budget, ceiling),) = await span_budgets(lane, ["x" * 40], "German")
    assert budget == max(_MIN_OUT_TOKENS, int(10 * _TRANSLATE_OUT_MARGIN))
    overhead = estimate_doc_tokens(_render_translate_prompt("", "German"))
    assert ceiling == 65536 - 10 - overhead - _WINDOW_SAFETY_TOKENS


@pytest.mark.asyncio
async def test_the_fallback_estimate_is_script_aware():
    class _Silent:
        async def token_count(self, texts, model=""):
            return []

    cjk = "試料は二十五度で測定した。" * 400  # 5,200 chars of dense CJK
    ((budget, _ceiling),) = await span_budgets(_Silent(), [cjk], "Japanese")
    assert budget == int(estimate_doc_tokens(cjk) * _TRANSLATE_OUT_MARGIN)
    assert budget > len(cjk) // 2  # what the old fallback offered
