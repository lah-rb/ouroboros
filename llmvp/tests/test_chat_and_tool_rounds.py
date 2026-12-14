"""Every round of the tool loops gets what the plain completion has
(core/inference.py; the chat completion's are in test_text_effort_binding):

- the length clamp: each round's budget is resolved against the prompt its
  seat will hold (resolve_max_tokens(..., prepopulated=...)), so prompt plus
  generation fits the stream's window and an over-ask is an ordinary
  truncation;
- the think-hold, from the one options builder (_gen_options), best-effort as
  on every path.
"""

from __future__ import annotations

import asyncio
import logging

import pytest

from conftest import LAGUNA_THINK_HOLD, FakeTok, ToolSeatEngine, prepare_tool_loop
from core import inference
from core.config import GenerationConfig

#: The budget rule itself (the tool seat's prepare_tool_loop stands it in with 256).
_REAL_RESOLVE = inference.resolve_max_tokens


# ── every round of the tool loops ────────────────────────────────────────


def _rounds(monkeypatch, family, *, n_ctx=10**9, effort=None, whole=True):
    """One tool answer (a call, then the answer) on the tool seat's engine
    double, with the real budget rule and a tokenizer that resolves the think
    tags. Returns each round's (options, max_tokens)."""
    engine = ToolSeatEngine(
        [
            (
                '<tool_call>{"name": "card_lookup", "params": {"query": "L"}}</tool_call>',
                "eog",
            ),
            ("L is a Character.", "eog"),
        ]
    )
    prepare_tool_loop(monkeypatch, engine, family)
    cfg = engine.config
    cfg.generation = GenerationConfig()  # the budget rule reads its default
    cfg.model.n_ctx = n_ctx
    if effort is not None:
        cfg.model.default_effort = effort
    monkeypatch.setattr(inference, "resolve_max_tokens", _REAL_RESOLVE)
    monkeypatch.setattr(inference, "get_cached_tokenizer", lambda: FakeTok())
    seen = []
    whole_gen, stream_gen = engine.generate_async, engine.generate_stream_async

    async def generate_async(**kw):
        seen.append((kw["options"], kw["max_tokens"]))
        return await whole_gen(**kw)

    def generate_stream_async(**kw):
        seen.append((kw["options"], kw["max_tokens"]))
        return stream_gen(**kw)

    engine.generate_async, engine.generate_stream_async = (
        generate_async,
        generate_stream_async,
    )

    async def collect():
        if whole:
            return (await inference.run_tool_completion("question", 4096)).text
        return "".join(
            [p async for p, _ in inference.stream_tool_completion("question", 4096)]
        )

    asyncio.run(collect())
    return seen


@pytest.mark.parametrize("whole", [True, False])
def test_every_tool_round_is_clamped_to_the_room_its_seat_has(monkeypatch, whole):
    """A window of 300 tokens and a 4096-token ask: each round's budget is
    what is left beside the prompt the seat will hold (the second round's is
    smaller: it holds the first round and the tool's result)."""
    seen = _rounds(monkeypatch, "chatml", n_ctx=300, whole=whole)
    budgets = [b for _, b in seen]
    assert len(budgets) == 2
    assert all(b < 300 - inference._GENERATION_SLACK for b in budgets)
    assert budgets[1] < budgets[0]


@pytest.mark.parametrize("whole", [True, False])
def test_a_tool_round_within_the_window_keeps_its_budget(monkeypatch, whole):
    seen = _rounds(monkeypatch, "chatml", whole=whole)
    assert [b for _, b in seen] == [4096, 4096]


@pytest.mark.parametrize("whole", [True, False])
def test_every_tool_round_holds_the_think_close_on_a_forced_open_family(
    monkeypatch, whole
):
    seen = _rounds(monkeypatch, "laguna", effort=100, whole=whole)
    assert [o.think_hold for o, _ in seen] == [LAGUNA_THINK_HOLD, LAGUNA_THINK_HOLD]


@pytest.mark.parametrize("whole", [True, False])
def test_a_tool_round_on_a_family_without_one_holds_nothing(monkeypatch, whole):
    seen = _rounds(monkeypatch, "chatml", whole=whole)
    assert [o.think_hold for o, _ in seen] == [None, None]


def test_a_hold_that_cannot_be_resolved_leaves_the_round_served(monkeypatch, caplog):
    """Best-effort, as on every path: logged, and served without it."""
    import inference.think_hold as th

    def _unresolvable(*a, **k):
        raise RuntimeError("no tokenizer")

    monkeypatch.setattr(th, "resolve_think_hold_kwargs", _unresolvable)
    with caplog.at_level(logging.WARNING, logger="llm-mvp"):
        seen = _rounds(monkeypatch, "laguna", effort=100)
    assert [o.think_hold for o, _ in seen] == [None, None]
    assert "think_hold resolution failed" in caplog.text
