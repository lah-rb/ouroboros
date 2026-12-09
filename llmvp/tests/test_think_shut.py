"""Think-shut: the close tag cannot be sampled while no thought is open.

Qwen 3.8 27B with its thinking off (the think prefilled closed) still wrote
``</think>`` in five or six answers of 175, after its answer or its tool call,
and then answered again (2026-11-27). A config's ``logit_bias`` can ban the
token, but a thinking variant that inherits such a config can then never end
its thoughts. So the ban is conditional: it engages only when the request's
own generation prompt opens no thought, and lifts within a stream when the
model opens one itself. These tests pin the rule, the renderer gate, the
payload resolution and the two sampling paths.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from inference.think_shut import (  # noqa: E402
    ThinkShut,
    ThinkShutSampler,
    logits_processor,
    resolve_think_shut_kwargs,
)

CLOSE, OPEN, WORD = 19, 18, 7


class _Cand:
    def __init__(self, tid: int, logit: float):
        self.id = tid
        self.logit = logit


class _Array:
    def __init__(self, cands):
        self.data = cands
        self.size = len(cands)


def _close_logit(sampler) -> float:
    arr = _Array([_Cand(WORD, 1.0), _Cand(CLOSE, 10.0), _Cand(OPEN, 2.0)])
    sampler._apply(arr)
    assert arr.data[0].logit == 1.0 and arr.data[2].logit == 2.0  # others untouched
    return arr.data[1].logit


# ── the rule ──────────────────────────────────────────────────────────


def test_the_close_tag_is_banned_while_no_thought_is_open():
    s = ThinkShutSampler(CLOSE, OPEN)
    for _ in range(50):  # not a window: for as long as nothing is open
        assert _close_logit(s) <= -1e29
        s._accept(WORD)


def test_a_thought_the_model_opens_itself_can_be_closed():
    s = ThinkShutSampler(CLOSE, OPEN)
    s._accept(WORD)
    s._accept(OPEN)
    assert _close_logit(s) == 10.0
    s._accept(WORD)
    assert _close_logit(s) == 10.0  # still open
    s._accept(CLOSE)
    assert _close_logit(s) <= -1e29  # and shut again once it is closed
    s._accept(OPEN)
    assert _close_logit(s) == 10.0


def test_reset_shuts_it_again():
    s = ThinkShutSampler(CLOSE, OPEN)
    s._accept(OPEN)
    s._reset()
    assert _close_logit(s) <= -1e29


def test_candidates_in_vocabulary_order_are_not_walked():
    """It runs at every step of every stream of a thinking-off config: the
    token is found at its own index, as llama.cpp's logit bias finds it."""

    class _Counting(list):
        reads = 0

        def __getitem__(self, i):
            _Counting.reads += 1
            return super().__getitem__(i)

    cands = _Counting(_Cand(i, 1.0) for i in range(5000))
    s = ThinkShutSampler(CLOSE, OPEN)
    s._apply(_Array(cands))
    assert cands[CLOSE].logit <= -1e29
    assert _Counting.reads <= 4
    assert sum(1 for c in cands if c.logit <= -1e29) == 1


def test_no_close_tag_among_the_candidates_is_harmless():
    s = ThinkShutSampler(CLOSE, OPEN)
    arr = _Array([_Cand(1, 1.0), _Cand(2, 2.0)])
    s._apply(arr)
    assert [c.logit for c in arr.data] == [1.0, 2.0]


def test_the_pool_paths_processor_follows_the_same_rule():
    """A logits processor is handed the ids so far, not the accepted token."""
    process = logits_processor(CLOSE, OPEN)

    def close_score(ids):
        scores = {CLOSE: 10.0, WORD: 1.0}
        return process(ids, scores)[CLOSE]

    prompt = [1, 2, 3]
    assert close_score(prompt) <= -1e29
    assert close_score(prompt + [WORD]) <= -1e29
    assert close_score(prompt + [WORD, OPEN]) == 10.0
    assert close_score(prompt + [WORD, OPEN, WORD]) == 10.0
    assert close_score(prompt + [WORD, OPEN, WORD, CLOSE]) <= -1e29
    # A prompt that ends on the closer of a think it closed itself: still shut.
    assert logits_processor(CLOSE, OPEN)([1, OPEN, CLOSE], {CLOSE: 5.0})[CLOSE] <= -1e29


def test_the_state_alone():
    state = ThinkShut(CLOSE, OPEN)
    assert state.banned()
    state.accept(OPEN)
    assert not state.banned()
    state.accept(CLOSE)
    assert state.banned()


# ── renderer gate: only when the prompt opens no thought ──────────────


def _renderer(family: str, thinking_policy: str):
    from formats.registry import clear_cache, get_renderer

    cfg = SimpleNamespace(
        model=SimpleNamespace(
            thinking=thinking_policy, thinking_available=True, family=family
        )
    )
    import core.config as ccfg

    patcher = patch.object(ccfg, "get_config", lambda: cfg)
    patcher.start()
    clear_cache()
    return get_renderer(family), patcher


def test_qwen38_with_its_thinking_off_is_shut():
    """The no-think variant: every request takes the think prefilled closed."""
    r, p = _renderer("qwen38", "off")
    try:
        for level in (None, "low", "medium", "high", "xhigh"):
            assert r.think_shut(reasoning=level) == ("</think>", "<think>"), level
            assert not r.prefills_think_opener(level)
    finally:
        p.stop()


def test_qwen38_with_its_thinking_on_is_never_shut():
    """What a config's logit_bias cannot promise: a thinking config, whatever
    it inherits, keeps the token it ends its thoughts with."""
    r, p = _renderer("qwen38", "on")
    try:
        for level in (None, "low", "medium", "high", "xhigh"):
            assert r.prefills_think_opener(level), level
            assert r.think_shut(reasoning=level) is None, level
    finally:
        p.stop()


@pytest.mark.parametrize("policy", ["off", "on", "per_request"])
def test_shut_and_hold_never_both_engage(policy):
    from formats.registry import available_families, clear_cache, get_renderer

    import core.config as ccfg

    for family in available_families():
        cfg = SimpleNamespace(
            model=SimpleNamespace(
                thinking=policy, thinking_available=True, family=family
            )
        )
        with patch.object(ccfg, "get_config", lambda cfg=cfg: cfg):
            clear_cache()
            r = get_renderer(family)
            for level in (None, "low", "medium", "high"):
                shut, hold = r.think_shut(level), r.think_hold(level)
                assert not (shut and hold), (family, policy, level)
                if shut:
                    assert not r.prefills_think_opener(level)


def test_a_family_that_does_not_declare_it_is_never_shut():
    for family in ("chatml", "laguna", "flint", "inkling", "harmony"):
        r, p = _renderer(family, "off")
        try:
            assert r.think_shut(reasoning=None) is None, family
        finally:
            p.stop()


def test_only_the_families_it_was_seen_on_declare_it():
    """Giving it to a family is a claim about that model: that what it writes
    before a closer, with its thinking off, is its answer and not a thought."""
    from formats.registry import available_families, clear_cache, get_renderer

    clear_cache()
    declared = {
        f for f in available_families() if get_renderer(f).s.thinking.ban_unopened_close
    }
    assert declared == {"qwen38"}


# ── payload resolution ────────────────────────────────────────────────


class _Tok:
    def __init__(self, table):
        self.table = table

    def tokenize(self, text, add_bos=False, special=False):
        if isinstance(text, bytes):
            text = text.decode()
        return list(self.table[text])


def test_the_payload_is_the_two_tags_single_tokens():
    r, p = _renderer("qwen38", "off")
    try:
        tok = _Tok({"</think>": [248069], "<think>": [248068]})
        assert resolve_think_shut_kwargs(r, tok, None) == {
            "close_id": 248069,
            "open_id": 248068,
        }
    finally:
        p.stop()


def test_no_payload_when_the_prompt_opens_the_thought():
    r, p = _renderer("qwen38", "on")
    try:
        tok = _Tok({"</think>": [248069], "<think>": [248068]})
        assert resolve_think_shut_kwargs(r, tok, None) is None
    finally:
        p.stop()


@pytest.mark.parametrize(
    "table",
    [
        {"</think>": [532, 1437], "<think>": [248068]},  # a closer of two tokens
        {"</think>": [248069], "<think>": [60, 61]},  # an opener that cannot be seen
        {"</think>": [5], "<think>": [5]},  # one token for both
    ],
)
def test_tags_that_are_not_two_single_tokens_are_refused(table):
    r, p = _renderer("qwen38", "off")
    try:
        assert resolve_think_shut_kwargs(r, _Tok(table), None) is None
    finally:
        p.stop()


def test_a_tokenizer_that_fails_breaks_nothing():
    r, p = _renderer("qwen38", "off")
    try:
        assert resolve_think_shut_kwargs(r, None, None) is None
    finally:
        p.stop()


# ── the sampling paths ────────────────────────────────────────────────


def test_batched_params_builder_arms_custom_sampler():
    from inference.batched_engine import build_sampling_params
    from llama_cpp._internals import CommonSamplerType

    params = build_sampling_params(
        {"think_shut": {"close_id": CLOSE, "open_id": OPEN}}, seed=1, fallback_seed=1
    )
    assert len(params.custom_samplers) == 1
    assert CommonSamplerType.CUSTOM in params.samplers
    # without the kwarg: untouched chain
    params2 = build_sampling_params({}, seed=1, fallback_seed=1)
    assert params2.custom_samplers == []
    assert CommonSamplerType.CUSTOM not in params2.samplers


# ── the request paths hand it over ────────────────────────────────────


class _Backend:
    capabilities = SimpleNamespace(manual_pooling=False)

    def __init__(self):
        self.kwargs = []

    def generate_stream_async(self, **kw):
        self.kwargs.append(kw)

        async def gen():
            yield "It moves 1."

        return gen()

    async def generate_async(self, **kw):
        self.kwargs.append(kw)
        return "It moves 1."


@pytest.mark.parametrize("payload", [{"close_id": CLOSE, "open_id": OPEN}, None])
@pytest.mark.parametrize("whole", [False, True])
def test_the_tool_loops_send_it_when_the_request_has_one(monkeypatch, payload, whole):
    from core import inference

    backend = _Backend()
    cfg = SimpleNamespace(
        tools=SimpleNamespace(enabled=True, max_iterations=3, call_format="markup"),
        model=SimpleNamespace(family="qwen38", stream_context_limit=10**9),
    )
    monkeypatch.setattr(inference, "config", cfg)
    monkeypatch.setattr(
        inference, "_prefills_think", lambda effort, renderer=None: False
    )
    monkeypatch.setattr(
        inference, "_resolve_think_shut", lambda effort, renderer=None: payload
    )
    monkeypatch.setattr(inference, "resolve_max_tokens", lambda m: 256)
    monkeypatch.setattr(inference, "resolve_temperature", lambda t: 1.0)
    monkeypatch.setattr(
        inference.static_tokens_manager, "get_static_tokens", lambda: [1]
    )
    monkeypatch.setattr(inference, "get_cached_tokenizer", lambda: None)
    monkeypatch.setattr(
        inference,
        "_build_messages_tokens",
        lambda messages, tok, renderer=None: list(messages),
    )
    monkeypatch.setattr(inference, "log_interaction", lambda **kw: None)

    async def get_backend(model=None):
        return backend

    monkeypatch.setattr(inference, "_get_backend", get_backend)

    async def collect():
        if whole:
            return (await inference.run_tool_completion("question")).text
        return "".join(
            [p async for p, _ in inference.stream_tool_completion("question")]
        )

    assert asyncio.run(collect()) == "It moves 1."
    (sent,) = backend.kwargs
    if payload:
        assert sent["think_shut"] == payload
    else:
        # Not sent at all: a backend is not handed a key it need not read.
        assert "think_shut" not in sent
