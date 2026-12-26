"""The text path resolves an effort against the SERVING backend's config.

dev/effort_line/EXPLAINED.md D14 (operator, 2026-12-04: the targeted fix,
not the full de-globalization, which stays parked with MULTI_MODEL_PLAN
Phase 2b). The static heads and vision already resolved against the serving
model's own config; the text renderer resolved against the ACTIVE config.
That was right only while the primary served every text request: a
co-resident text model with its own default_effort, policy or effort_points
would have got its own head but the primary's gate and think-hold.

Pinned here, each with a backend config that DIFFERS from the active one:
  * ``FormatRenderer.for_config`` binds every resolving method, and the
    unbound (cached) renderer still reads the active config;
  * the session turn's gate, ``last_think``, ``last_prefilled_think`` and
    think-hold follow the backend's config (default_effort, policy,
    effort_points);
  * core/inference's raw, completion and chat paths do too, and so do the
    FSM hint and the served-point report;
  * the GraphQL raw resolver reports the serving backend's point.

laguna is the probe family: binary (0 off, 100 thinks), its enabled gate
prefills ``<think>`` and engages the think-hold, its disabled gate prefills
``</think>`` alone, so the rendered prompt shows which config decided.
"""

from __future__ import annotations

import asyncio

import pytest

from conftest import LAGUNA_THINK_HOLD, FakeTok, make_config
from core.config import get_config, set_config
from formats.effort import resolve_effort
from formats.registry import clear_cache, get_renderer

OPEN = "<assistant><think>"  # laguna's enabled gate
CLOSED = "<assistant></think>"  # laguna's disabled gate (close-only prefill)


def _laguna(**model):
    return make_config(model_extra={"family": "laguna", **model})


@pytest.fixture
def active():
    """Install an ACTIVE config whose effort settings disagree with every
    backend config below: laguna, default_effort 0 (no thinking)."""
    prev = getattr(get_config, "_config", None)
    clear_cache()
    cfg = _laguna(default_effort=0)
    set_config(cfg)
    yield cfg
    clear_cache()
    if prev is not None:
        set_config(prev)
    else:
        get_config._config = None


# ── the renderer ───────────────────────────────────────────────────────


def test_unbound_renderer_reads_the_active_config(active):
    r = get_renderer("laguna")
    assert r.bound_config is None
    assert r.resolve(None).think is False
    assert r.render_generation_prompt() == CLOSED
    assert r.think_hold() is None


def test_bound_view_follows_its_config_and_leaves_the_cached_one_alone(active):
    backend_cfg = _laguna(default_effort=100)
    cached = get_renderer("laguna")
    bound = cached.for_config(backend_cfg.model)
    assert bound is not cached and bound.s is cached.s
    assert bound.bound_config is backend_cfg.model
    # every resolving method follows the binding
    assert bound.resolve(None).think is True
    assert bound.render_generation_prompt() == OPEN
    assert bound.render_generation_prompt_segments() == [(OPEN, True)]
    assert bound.prefills_think_opener() is True
    assert bound.think_hold() == ("</think>", 10)
    # the registry's cached renderer still reads the active config
    assert get_renderer("laguna") is cached and cached.bound_config is None
    assert cached.render_generation_prompt() == CLOSED
    # an explicit effort still wins over either default
    assert bound.render_generation_prompt(0) == CLOSED


def test_bound_head_follows_its_config(active):
    """render_system resolves through the binding too (harmony's head line)."""
    r = get_renderer("harmony")
    hi = r.for_config(make_config(model_extra={"default_effort": 100}).model)
    lo = r.for_config(make_config(model_extra={"default_effort": 10}).model)
    assert "Reasoning: high" in hi.render_system(persona="P")
    assert "Reasoning: low" in lo.render_system(persona="P")


def test_binding_none_whole_config_and_preresolved_points(active):
    backend_cfg = _laguna(default_effort=100)
    r = get_renderer("laguna")
    # None: a backend with no config has nothing to bind -> the active config
    assert r.for_config(None).bound_config is None
    assert r.for_config(None).render_generation_prompt() == CLOSED
    # a whole Config is unwrapped to its model block
    assert r.for_config(backend_cfg).bound_config is backend_cfg.model
    # a pre-resolved point passes through a bound view unchanged
    pinned = resolve_effort(r.s, 0, model_cfg=backend_cfg.model)
    bound = r.for_config(backend_cfg.model)
    assert bound.resolve(pinned) is pinned
    assert bound.render_generation_prompt(pinned) == CLOSED


def test_bound_policy_and_effort_points(active):
    r = get_renderer("laguna")
    off = r.for_config(_laguna(thinking="off").model)
    assert off.render_generation_prompt(100) == CLOSED
    assert off.think_hold(100) is None
    # the active config (family points) keeps 0 off; the override thinks at 0
    pts = [{"at": 0, "think": True, "line": ""}, {"at": 100, "think": True, "line": ""}]
    over = r.for_config(_laguna(effort_points=pts).model)
    assert r.render_generation_prompt(0) == CLOSED
    assert over.render_generation_prompt(0) == OPEN
    assert over.think_hold(0) == ("</think>", 10)


# ── the session manager ────────────────────────────────────────────────


class _Instance:
    cells_lost = None  # no context rebuild under it


def _session_turn(monkeypatch, backend_cfg, effort=None):
    """One session turn through the REAL renderer on a backend carrying
    ``backend_cfg``. Returns (session, the turn's rendered segments, the
    generate kwargs)."""
    import core.session_manager as sm
    from core.session_manager import SessionManager, SessionState

    rendered: list = []

    def _tokenize(tok, segs, *a, **k):
        rendered.append(list(segs))
        return [1, 2, 3]

    monkeypatch.setattr(sm, "get_cached_tokenizer", lambda: FakeTok())
    monkeypatch.setattr(sm, "tokenize_segments", _tokenize)
    calls: list = []

    class _Backend:
        def __init__(self):
            self.config = backend_cfg

        def restore_session_static(self, instance):
            pass  # turn 0 restores the seat's head; nothing to hold here

        def generate_stream_async(self, **kwargs):
            calls.append(kwargs["options"])

            async def gen():
                yield "ok"

            return gen()

    mgr = SessionManager(_Backend())
    sess = SessionState(instance=_Instance())
    mgr._sessions["s1"] = sess

    async def drive():
        return [
            c
            async for c in mgr.session_turn(
                "s1", "hi", max_tokens=16, temperature=0.7, effort=effort
            )
        ]

    assert asyncio.run(drive()) == ["ok"]
    return sess, rendered[0], calls[0]


def test_a_session_turn_submits_itself_as_one(active, monkeypatch):
    """The session turn alone sets ``session`` (the backend arms the format's
    final-channel stop on it), with its own stops, its appended prompt, the
    guard it already holds and its id; no effort: its head is swapped above."""
    _sess, _segs, kw = _session_turn(monkeypatch, _laguna(default_effort=100))
    assert kw.session is True
    assert kw.stop_texts == tuple(get_renderer("laguna").stop_tokens(mode="session"))
    assert (kw.static_in_prompt, kw.nested_guard, kw.request_id) == (False, True, "s1")
    assert kw.effort is None and kw.sampling_overrides is None


def test_session_gate_and_hold_follow_the_backends_default_effort(active, monkeypatch):
    sess, segs, kw = _session_turn(monkeypatch, _laguna(default_effort=100))
    assert segs[-1] == (OPEN, True)  # the active config's 0 would close it
    assert sess.last_think is True and sess.last_prefilled_think is True
    assert kw.think_hold == LAGUNA_THINK_HOLD


def test_session_follows_a_backend_that_thinks_less_than_the_active(monkeypatch):
    prev = getattr(get_config, "_config", None)
    clear_cache()
    set_config(_laguna(default_effort=100))  # the active config thinks
    try:
        sess, segs, kw = _session_turn(monkeypatch, _laguna(default_effort=0))
    finally:
        clear_cache()
        if prev is not None:
            set_config(prev)
        else:
            get_config._config = None
    assert segs[-1] == (CLOSED, True)
    assert sess.last_think is False and sess.last_prefilled_think is False
    assert kw.think_hold is None


def test_session_follows_the_backends_policy(active, monkeypatch):
    sess, segs, kw = _session_turn(
        monkeypatch, _laguna(thinking="off", default_effort=0), effort=100
    )
    assert segs[-1] == (CLOSED, True)  # per_request (active) would open it
    assert sess.last_think is False and kw.think_hold is None


def test_session_follows_the_backends_effort_points(active, monkeypatch):
    pts = [{"at": 0, "think": True, "line": ""}, {"at": 100, "think": True, "line": ""}]
    sess, segs, kw = _session_turn(monkeypatch, _laguna(effort_points=pts), effort=0)
    assert segs[-1] == (OPEN, True)  # the family's 0 point is off
    assert sess.last_think is True and kw.think_hold == LAGUNA_THINK_HOLD


def test_a_ban_that_cannot_be_resolved_never_fails_a_session_turn(
    active, monkeypatch, caplog
):
    """One rule on every path (core/inference.py _gen_options): a think-hold
    that cannot be resolved is logged and the turn is served without it. A
    session turn resolved it on its own and failed instead."""
    import logging

    import inference.think_hold as th

    def _unresolvable(*a, **k):
        raise RuntimeError("no tokenizer")

    monkeypatch.setattr(th, "resolve_think_hold_kwargs", _unresolvable)
    with caplog.at_level(logging.WARNING, logger="llm-mvp"):
        _sess, _segs, kw = _session_turn(monkeypatch, _laguna(default_effort=100))
    assert kw.think_hold is None
    assert "think_hold resolution failed" in caplog.text


# ── core/inference ─────────────────────────────────────────────────────


class _RecordingBackend:
    async def acquire_instance(self, persona=None):
        return self  # the double is its own seat

    async def release_instance(self, instance):
        pass

    def __init__(self, config):
        self.config = config
        self.calls: list = []

    async def generate_async(self, **kwargs):
        self.calls.append(kwargs["options"])
        return "</think>answer"


@pytest.fixture
def text_path(active, monkeypatch):
    """core/inference wired to a backend whose config thinks by default
    (laguna, default_effort 100) under an active config that does not.
    Rendered segments are captured where the real prompt builders tokenize."""
    import core.inference as ci
    import inference.tokenizer as itok

    backend = _RecordingBackend(_laguna(default_effort=100))
    rendered: list = []
    hints: list = []

    def _tokenize(tok, segs, *a, **k):
        rendered.append(list(segs))
        return [4, 5, 6]

    async def _get_backend(model=None):
        return backend

    def _strip(text, prefilled_think=None, effort=None):
        hints.append(prefilled_think)
        return text

    monkeypatch.setattr(ci, "_get_backend", _get_backend)
    monkeypatch.setattr(ci, "get_cached_tokenizer", lambda: FakeTok())
    monkeypatch.setattr(itok, "get_cached_tokenizer", lambda: FakeTok())
    monkeypatch.setattr(itok, "tokenize_segments", _tokenize)  # build_full_prompt
    monkeypatch.setattr(ci, "tokenize_segments", _tokenize)  # the chat builder
    monkeypatch.setattr(ci, "_strip_delimiter", _strip)
    monkeypatch.setattr(
        ci.static_tokens_manager, "get_static_tokens", lambda: [1, 2, 3]
    )
    backend.rendered, backend.hints = rendered, hints
    return backend


@pytest.mark.asyncio
async def test_raw_completion_gate_and_hold_follow_the_backend(text_path):
    import core.inference as ci

    await ci.run_raw_completion(prompt="hi")
    assert text_path.rendered[0][-1] == (OPEN, True)
    assert text_path.calls[0].think_hold == LAGUNA_THINK_HOLD
    assert text_path.calls[0].effort is None  # no effort: the default head


@pytest.mark.asyncio
async def test_completion_hint_and_report_follow_the_backend(text_path):
    import core.inference as ci

    out = await ci.run_completion(prompt="hi")
    assert text_path.rendered[0][-1] == (OPEN, True)
    assert text_path.calls[0].think_hold == LAGUNA_THINK_HOLD
    assert text_path.hints == [True]  # the FSM's prefilled-think hint
    assert (out.requested_effort, out.effort_point) == (None, 100)
    # an explicit effort still wins
    out = await ci.run_completion(prompt="hi", effort=0)
    assert text_path.rendered[-1][-1] == (CLOSED, True)
    assert text_path.calls[-1].think_hold is None
    assert (out.requested_effort, out.effort_point) == (0, 0)


@pytest.mark.asyncio
async def test_chat_completion_gate_follows_the_backend(text_path):
    import core.inference as ci

    await ci.run_chat_completion([{"role": "user", "content": "hi"}])
    assert text_path.rendered[0][-1] == (OPEN, True)
    assert text_path.hints == [True]


# ── the GraphQL raw resolver ───────────────────────────────────────────


@pytest.mark.asyncio
async def test_raw_resolver_reports_the_serving_backends_point(active, monkeypatch):
    import api.graphql_api as gql
    import core.inference as ci

    async def fake_raw(**kwargs):
        return "x", 1, None, None

    backend = _RecordingBackend(_laguna(default_effort=100))
    monkeypatch.setattr(gql, "run_raw_completion", fake_raw)
    monkeypatch.setattr(ci, "get_backend", lambda: backend)
    resp = await gql.Query().raw_completion(request=gql.CompletionRequest(prompt="p"))
    assert (resp.requested_effort, resp.effort_point) == (None, 100)


@pytest.fixture
def chat(text_path):
    """text_path's backend (laguna, default effort 100), also recording each
    generation's budget."""
    inner = text_path.generate_async
    text_path.budgets = []

    async def generate_async(**kw):
        text_path.budgets.append(kw["max_tokens"])
        return await inner(**kw)

    text_path.generate_async = generate_async
    return text_path


# ── the chat completion: the length clamp and the think-hold ──────────────


@pytest.mark.asyncio
async def test_a_chat_request_that_would_overrun_the_window_is_clamped(chat):
    """The prompt is 3 + 3 tokens (head + rendered turn: the fixture's
    tokenizer); the stream's window is the active config's n_ctx. The chat
    path asked for its budget whatever the prompt left."""
    import core.inference as ci

    window = ci.config.model.stream_context_limit
    await ci.run_chat_completion(
        [{"role": "user", "content": "hi"}], max_tokens=10 * window
    )
    (call,) = chat.budgets
    assert call == window - 6 - ci._GENERATION_SLACK


@pytest.mark.asyncio
async def test_a_chat_request_within_the_window_keeps_its_budget(chat):
    import core.inference as ci

    await ci.run_chat_completion([{"role": "user", "content": "hi"}], max_tokens=100)
    assert chat.budgets == [100]


@pytest.mark.asyncio
async def test_the_chat_path_holds_the_think_close_on_a_forced_open_family(
    text_path,
):
    """laguna's generation prompt opens the think block (the backend's
    default effort 100): the close tag is banned for its first tokens, as on
    the plain completion. The chat path applied no hold."""
    import core.inference as ci

    await ci.run_chat_completion([{"role": "user", "content": "hi"}])
    assert text_path.calls[0].think_hold == LAGUNA_THINK_HOLD


@pytest.mark.asyncio
async def test_the_chat_path_holds_nothing_where_the_prompt_opens_no_think(
    text_path,
):
    import core.inference as ci

    text_path.config = _laguna(default_effort=0)  # the gate closed
    await ci.run_chat_completion([{"role": "user", "content": "hi"}])
    assert text_path.calls[0].think_hold is None


# ── the raw and chat completions take their seat as the others do ────────


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["raw", "chat"])
async def test_the_raw_and_chat_paths_count_their_seat_wait(text_path, caplog, path):
    """They take their seat through _take_instance, as every other path does
    (the stage asked, the wait counted), and write their pair's line. They
    called backend.acquire_instance() and wrote none."""
    import logging

    import core.inference as ci
    from core.pair_times import parse_line

    asked = []
    text_path.seat_outlook = lambda persona=None: asked.append(True) or "full"
    with caplog.at_level(logging.INFO, logger="llm-mvp"):
        if path == "raw":
            await ci.run_raw_completion(prompt="hi")
        else:
            await ci.run_chat_completion([{"role": "user", "content": "hi"}])
    assert asked == [True]  # the stage was told why the seat might wait
    lines = [parse_line(r.getMessage()) for r in caplog.records]
    (line,) = [x for x in lines if x is not None]
    assert line["mode"] == path and line["outcome"] == "answered"
    assert line["seat_wait"] is not None
