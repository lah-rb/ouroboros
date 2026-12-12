"""The 3060 box as a second translate engine (operator, 2026-10-05).

qwen3.5-9b-3060 benched on par with the Mac's qwen3-next for translation (91 %
vs 88 % pass, numeric 0.999) at 44 chunks/h single stream. One lane,
translate_b1, on llmvp_domains["translate_3060"]; the box serves ONE stream, so
the route's `seats: 1` makes a round send one chunk at a time.
"""

from __future__ import annotations

import types

from agent.actions.translation_actions import _TRANSLATE_SEATS, _lane_seats

ROUTE = {
    "endpoint": "http://192.168.1.76:8008/graphql",
    "model": "qwen3.5-9b-3060",
    "seat_tokens": 49152,
    "seats": 1,
}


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


def test_the_translate_profile_serves_the_batched_qwen():
    from tools.transition_3060 import PROFILES

    # batched since 2026-10-11 (dev/caching/HYBRID.md): 4 seats in one context
    assert PROFILES["translate"] == "qwen3.5-9b-3060-batched"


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
