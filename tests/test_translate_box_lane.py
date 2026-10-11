"""The 3060 box as a second translate engine (operator, 2026-10-05).

qwen3.5-9b-3060 benched on par with the Mac's qwen3-next for translation (91 %
vs 88 % pass, numeric 0.999) at 44 chunks/h single stream. One lane,
translate_b1, on llmvp_domains["translate_3060"]; the box serves ONE stream, so
the route's `seats: 1` makes a round send one chunk at a time.
"""

from __future__ import annotations

import types

from agent.actions.translation_actions import _TRANSLATE_SEATS, _lane_seats
from agent.scheduler import worker_pool as wp

ROUTE = {
    "endpoint": "http://192.168.1.76:8008/graphql",
    "model": "qwen3.5-9b-3060",
    "seat_tokens": 49152,
    "seats": 1,
}


def test_the_box_lane_needs_the_route_and_the_opt_in(monkeypatch):
    monkeypatch.setenv("OUROBOROS_BOX_TRANSLATE_LANES", "1")
    assert wp._translate_box_lanes({}) == []
    lanes = wp._translate_box_lanes({wp.BOX_TRANSLATE_DOMAIN: ROUTE})
    assert [ln.name for ln in lanes] == ["translate_b1"]
    lane = lanes[0]
    assert lane.flow == "translate_drain" and lane.domain == wp.BOX_TRANSLATE_DOMAIN
    assert lane.resource == "box_translate_seat"
    assert wp.DEFAULT_LANE_MAX_INFLIGHT["box_translate_seat"] == 1
    monkeypatch.setenv("OUROBOROS_BOX_TRANSLATE_LANES", "0")
    assert wp._translate_box_lanes({wp.BOX_TRANSLATE_DOMAIN: ROUTE}) == []


def test_a_round_sends_as_many_chunks_as_the_route_has_seats():
    box = types.SimpleNamespace(
        _inference_domain="translate_3060", _llmvp_domains={"translate_3060": ROUTE}
    )
    mac = types.SimpleNamespace(
        _inference_domain="curate_remote",
        _llmvp_domains={"curate_remote": {"endpoint": "http://mac/graphql"}},
    )
    assert _lane_seats(box) == 1
    assert _lane_seats(mac) == _TRANSLATE_SEATS
    assert _lane_seats(types.SimpleNamespace()) == _TRANSLATE_SEATS


def test_only_the_translate_profile_turns_the_box_lane_on():
    from tools.transition_3060 import PROFILES

    # batched since 2026-10-11 (dev/caching/HYBRID.md): 4 seats in one context
    assert PROFILES["translate"]["model"] == "qwen3.5-9b-3060-batched"
    assert PROFILES["translate"]["env"]["OUROBOROS_BOX_TRANSLATE_LANES"] == "1"
    for other in ("ocr", "repack"):
        assert PROFILES[other]["env"]["OUROBOROS_BOX_TRANSLATE_LANES"] == "0"


def test_the_ocr_switch_waits_for_two_quiet_polls(monkeypatch):
    """--wait-translate-drained: the box leaves translation only when the
    drain's own selector finds nothing owed twice running."""
    import tools.transition_3060 as t

    answers = iter(["paper-a", "", "paper-b", "", ""])
    calls = []

    async def owed():
        calls.append(1)
        return next(answers)

    monkeypatch.setattr(t, "translate_owed", owed)
    monkeypatch.setattr(t.time, "sleep", lambda s: None)
    monkeypatch.setattr(t, "log", lambda m: None)
    t.wait_translate_drained(poll_s=0)
    assert len(calls) == 5  # a lone quiet poll between two owed ones resets


def test_remote_table_triage_lanes_need_the_route_and_the_opt_in(monkeypatch):
    monkeypatch.setenv("OUROBOROS_REMOTE_TABLE_TRIAGE_LANES", "1")
    assert wp._table_triage_remote_lanes({}) == []
    route = {"endpoint": "http://192.168.1.209:8008/graphql", "seat_tokens": 32768}
    lanes = wp._table_triage_remote_lanes({wp.TABLE_TRIAGE_REMOTE_DOMAIN: route})
    assert [ln.name for ln in lanes] == ["table_triage_r1"]
    assert lanes[0].flow == "table_triage_drain"
    assert lanes[0].domain == wp.TABLE_TRIAGE_REMOTE_DOMAIN
    assert wp.DEFAULT_LANE_MAX_INFLIGHT["remote_table_triage_seat"] == 1
