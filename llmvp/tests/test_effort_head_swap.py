"""Effort-driven head selection on batched seats (the effort line, 2026-12-04;
dev/effort_line/HEAD_SWAP.md).

Which pinned head a request's effort puts under a seat: a session's turn-0
install and mid-session splice (also through the real SessionManager), and a
stateless completion's swap. The decisions are the backend's (_resolve_head,
_install_reasoning_head, _splice_reasoning_head, _batched_stream); the engine
double below runs the REAL BatchedEngine head ops (install_head_sync,
splice_head_sync) inline on a recording context, so a seat's tokens and seq
ops are what the decode thread would leave.

Ported 2026-12-11 from test_pool_scaling.py, where the same decisions ran on
pool instances (the fork-drop plan's stage 2e; stage 3 removes pool). Each
test asserts the decision its pool original asserts: the seat's tokens and
the context's seq ops stand where the pool instance's input_ids and ctx ops
stood. Heads are fakes as there: the default persona head is [1, 2, 3, 4] on
seq 1, each reasoning pin [9, at, at, at] on 100, 101, ... in point order.
"""

from __future__ import annotations

import asyncio
import logging
from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from conftest import RecordingCtx, schema_config, session_turn_stubs
from core.config import GenerationConfig
from inference.backends.llama_cpp_backend import LlamaCppBackend
from inference.generate_options import GenerateOptions
from inference.batched_engine import (
    BatchedEngine,
    CacheProfile,
    EngineOptions,
    PersonaHead,
    SeqSlot,
)

STATIC = [1, 2, 3, 4]
SEAT = 7

# Mirrors GenerationConfig: _build_generate_kwargs reads these by attribute.
_GENERATION = GenerationConfig.model_construct()  # the schema's defaults


class HeadEngine:
    """The batched engine's head surface: the pinned heads, the REAL install
    and splice ops run inline (``control``) on a RecordingCtx, and a submit
    that records what a completion's stream starts from (the seat's tokens
    and the tail it prefills) and ends the stream at once."""

    install_head_sync = BatchedEngine.install_head_sync
    _install_head = BatchedEngine._install_head
    _head_onto = BatchedEngine._head_onto
    h_head_reads = 0
    splice_head_sync = BatchedEngine.splice_head_sync
    _seat_rm = BatchedEngine._seat_rm
    _drop_checkpoint = BatchedEngine._drop_checkpoint
    _fork_debt = BatchedEngine._fork_debt
    _refuse = BatchedEngine._refuse
    options = EngineOptions(
        family="", count_shared_head_once=False, long_cycle_guard=True, model_name=""
    )

    def __init__(self, backend, head_len=None) -> None:
        self._llama = SimpleNamespace(_ctx=RecordingCtx())
        self.profile = CacheProfile()
        self._seats: list = []
        self._copied_seqs: set = set()
        self._ring_cut_seqs: set = set()
        self.h_hybrid_refusals = 0
        self._persona_heads = {
            "default": PersonaHead(name="default", seq=1, tokens=list(STATIC))
        }
        self._reasoning_heads = {}
        for i, (line, at) in enumerate(backend._reasoning_pins.items()):
            n = (head_len or {}).get(line, 4)
            self._reasoning_heads[line] = PersonaHead(
                name=line, seq=100 + i, tokens=[9] + [at] * (n - 1)
            )
        self.submitted: list = []
        self.cancelled: list = []

    @property
    def ops(self) -> list:
        return self._llama._ctx.ops

    def control(self, fn):
        fut: Future = Future()
        try:
            fut.set_result(fn())
        except BaseException as exc:  # noqa: BLE001 — surfaced via the Future
            fut.set_exception(exc)
        return fut

    def submit(self, req):
        self.submitted.append((list(req.slot.input_ids), list(req.prompt_tokens)))
        req.out.finish()
        return f"stream-{len(self.submitted)}"

    def cancel(self, stream_id) -> None:
        self.cancelled.append(stream_id)


def _backend(
    family,
    default_effort=50,
    *,
    head_len=None,
    head_swap=True,
    resident=True,
    thinking="per_request",
    effort_points=None,
):
    """A real LlamaCppBackend over a HeadEngine (no model)."""
    from formats.registry import clear_cache

    clear_cache()
    config = SimpleNamespace(
        cache_strategy="batched" if resident else "hybrid_batched",
        resources=SimpleNamespace(
            cpu_threads=1,
            max_concurrent_requests=1,
        ),
        app=SimpleNamespace(backend_timeout=0.2),
        model=SimpleNamespace(
            family=family,
            reasoning_head_swap=head_swap,
            default_effort=default_effort,
            effort_points=effort_points,
            thinking=thinking,
            thinking_available=True,
            # tekken's [MODEL_SETTINGS] line is per model; these doubles are
            # a model that writes it (Mistral-Medium-3.5)
            post_system_line=True if family == "tekken" else None,
        ),
        generation=_GENERATION,
    )
    b = LlamaCppBackend(schema_config(config))
    b._engine = HeadEngine(b, head_len)
    b._ready_event.set()
    return b


def _seat(b, n_tokens=len(STATIC)):
    """A seat as acquire leaves it, the default persona head installed; a
    session body (50, 51, ...) above it when n_tokens is past the head."""
    seat = SeqSlot(
        seq=SEAT,
        persona="default",
        static_len=len(STATIC),
        n_tokens=n_tokens,
        input_ids=STATIC + list(range(50, 50 + n_tokens - len(STATIC))),
    )
    b._engine._seats.append(seat)
    return seat


def _line(b, seat) -> str:
    """The line of the head the seat holds (None on a fresh seat = the
    default point's), as the backend reads it."""
    return b._current_reasoning_line(seat)


def _head(b, line):
    return b._engine._reasoning_heads[line]


def _complete(b, seat, prompt, effort):
    """One stateless completion through generate_async (_batched_stream):
    the seat's tokens when its stream was submitted + the tail it prefills."""

    async def run():
        return await b.generate_async(
            seat,
            list(prompt),
            max_tokens=8,
            temperature=0.0,
            options=GenerateOptions(effort=effort),
        )

    assert asyncio.run(run()) == ""
    head, tail = b._engine.submitted[-1]
    return head + tail


# ── install and splice ────────────────────────────────────────────────


def test_install_forks_the_head_the_resolved_point_renders():
    b = _backend("harmony", default_effort=50)
    seat = _seat(b)
    assert b._install_reasoning_head(seat, 100) is True
    assert _line(b, seat) == "high"
    assert seat.input_ids[:4] == [9, 100, 100, 100]
    assert b._engine.ops == [
        ("rm", SEAT, 0, -1),
        ("cp", _head(b, "high").seq, SEAT, -1, -1),
    ]
    # the legacy alias and a nearby effort resolve to the same pinned head
    assert b._install_reasoning_head(seat, "low") is True
    assert _line(b, seat) == "low"
    assert b._install_reasoning_head(seat, 20) is True  # nearest: 10 = low
    assert _line(b, seat) == "low"
    assert seat.input_ids[:4] == [9, 10, 10, 10]


def test_splice_keys_on_the_line_and_skips_the_installed_one():
    b = _backend("harmony", default_effort=50)
    seat = _seat(b, n_tokens=10)
    assert b._splice_reasoning_head(seat, 50) is False  # already installed
    assert b._splice_reasoning_head(seat, 75) is True  # tie -> high
    assert _line(b, seat) == "high"
    assert b._splice_reasoning_head(seat, 100) is False  # same line
    # one splice reached the seat: the head span only, the body intact
    assert b._engine.ops == [
        ("rm", SEAT, 0, 4),
        ("cp", _head(b, "high").seq, SEAT, -1, -1),
    ]
    assert seat.input_ids == [9, 100, 100, 100, 50, 51, 52, 53, 54, 55]


@pytest.mark.parametrize("body", [6, 0], ids=["a body", "its head alone"])
def test_a_splice_says_what_it_found_above_the_head(body, caplog):
    """A session whose context waits to be replayed (its seat's cells were lost,
    in a rebuild or under a cut) swaps heads on a seat that holds its head alone:
    the log said "body intact" of a body that was not there (2027-01-01)."""
    b = _backend("harmony", default_effort=50)
    seat = _seat(b, n_tokens=len(STATIC) + body)
    with caplog.at_level(logging.INFO):
        assert b._splice_reasoning_head(seat, 100) is True
    assert _line(b, seat) == "high" and seat.input_ids[:4] == [9, 100, 100, 100]
    assert ("body intact" in caplog.text) is bool(body)
    assert ("held no body" in caplog.text) is not bool(body)
    assert (b._h_reasoning_splices, b._h_reasoning_installs) == (
        (1, 0) if body else (0, 1)
    )


def test_a_hybrid_never_takes_llama_cpps_splice_but_still_installs_at_turn_0():
    """dev/effort_line/HYBRID_CHECK.md: llama.cpp's mid-session splice (front
    seq_rm + whole seq_cp) on a recurrent model loses the body's state
    (§25(d): logits off by 4.8-8.3), so it never reaches a restricted seat:
    since 2026-12-15 the mid-session swap there is the engine's stale-body
    splice (test_hybrid_head_swap.py runs it on a cell-level cache). The
    turn-0 whole-sequence install is exact and stays allowed."""
    from inference.batched_engine import HeadSplice

    b = _backend("harmony", default_effort=50)
    b._is_hybrid = True
    b._engine.profile = CacheProfile(restricted=True, recurrent=True)
    stale: list = []

    def splice_stale_body_sync(slot, head):
        stale.append((slot.seq, head.seq))
        return HeadSplice.SPLICED

    b._engine.splice_stale_body_sync = splice_stale_body_sync
    seat = _seat(b, n_tokens=10)
    assert b._splice_reasoning_head(seat, 100) is True
    assert _line(b, seat) == "high"
    assert stale == [(SEAT, _head(b, "high").seq)]
    assert b._engine.ops == []  # no front seq_rm, no seq_cp from this path
    assert b._install_reasoning_head(seat, 10) is True  # turn 0: whole-seq fork
    assert _line(b, seat) == "low"


# ── option (b): a gated family never installs a non-thinking head in a
# session (2026-12-04, dev/effort_line/HEAD_SWAP.md; it replaced the
# stand-down, under which gate families never swapped session heads at all).


@pytest.mark.parametrize(
    "family, default_effort, think_effort, think_line",
    [
        # gemma resting at 100: the only thinking head IS the default; a 100
        # turn re-forks it. The off head never reaches a session.
        ("gemma", 100, 100, "<|think|>"),
        # chatml (step-3.7) resting at 50 ("medium"): its 0 point reuses the
        # "low" line, a head that thinks — still not installed for a 0 turn
        # (the gate closes it on the current head); 10 installs "low".
        ("chatml", 50, 10, "low"),
        # hy3 resting at 50 (nearest point 10, "low"): no_think never installs.
        ("hunyuan3", 50, 100, "high"),
    ],
)
def test_gated_session_keeps_its_head_on_a_zero_turn(
    family, default_effort, think_effort, think_line
):
    b = _backend(family, default_effort=default_effort)
    assert b._reasoning_head_swap is True and b._reasoning_gated is True
    default = b._reasoning_default_line
    # turn 0 at 0: nothing installed, the default head stays
    seat = _seat(b)
    assert b._install_reasoning_head(seat, 0) is False
    assert _line(b, seat) == default
    assert b._engine.ops == []  # no KV surgery at all
    # a thinking turn swaps to its head
    assert b._install_reasoning_head(seat, think_effort) is True
    assert _line(b, seat) == think_line
    # mid-session at 0: the splice keeps the thinking head
    seat.n_tokens = 10
    ops_before = len(b._engine.ops)
    assert b._splice_reasoning_head(seat, 0) is False
    assert _line(b, seat) == think_line
    assert len(b._engine.ops) == ops_before


def test_gated_session_splices_between_thinking_heads():
    """hy3 swaps between its thinking heads like any family (per-turn depth,
    which the stand-down used to block), and a turn without an effort
    follows the default point back (option (e))."""
    b = _backend("hunyuan3", default_effort=50)
    seat = _seat(b, n_tokens=10)
    assert b._splice_reasoning_head(seat, 100) is True
    assert _line(b, seat) == "high"
    assert b._splice_reasoning_head(seat, 0) is False  # (b): high stays
    assert _line(b, seat) == "high"
    assert b._splice_reasoning_head(seat, None) is True  # (e): back to low
    assert _line(b, seat) == "low"
    assert b._splice_reasoning_head(seat, None) is False  # already there
    assert seat.input_ids[:4] == STATIC  # the default point's head: the persona's


def test_gemma_resting_off_splices_to_think_and_never_back():
    """A config whose default_effort rests on gemma's OFF point: the default
    head is the off head. A thinking turn splices <|think|> in (the padded
    heads are equal length); after that neither a 0 turn nor a turn without
    an effort (which resolves to the default, 0) puts the off head back —
    the gate closes those turns on the thinking head."""
    b = _backend("gemma", default_effort=0)
    assert b._reasoning_default_line == "  "
    seat = _seat(b, n_tokens=10)
    assert b._splice_reasoning_head(seat, 0) is False
    assert b._splice_reasoning_head(seat, None) is False
    assert _line(b, seat) == "  "
    assert b._splice_reasoning_head(seat, 100) is True
    assert _line(b, seat) == "<|think|>"
    assert b._splice_reasoning_head(seat, 0) is False
    assert b._splice_reasoning_head(seat, None) is False
    assert _line(b, seat) == "<|think|>"


def test_tekken_still_installs_none():
    """tekken declares think True at "none" (it has no gate: the head is its
    whole switch), so it is not gated and (b) never applies — a 0 request
    installs "none" on a config resting at high, and a turn without an
    effort splices back to the default "high" (option (e) stops a head from
    sticking)."""
    b = _backend("tekken", default_effort=100)
    assert b._reasoning_gated is False
    assert b._reasoning_pins == {"none": 0}
    seat = _seat(b)
    assert b._install_reasoning_head(seat, 0) is True
    assert _line(b, seat) == "none"
    assert seat.input_ids[:4] == [9, 0, 0, 0]
    seat.n_tokens = 10
    assert b._splice_reasoning_head(seat, None) is True
    assert _line(b, seat) == "high"
    assert b._splice_reasoning_head(seat, 0) is True
    assert _line(b, seat) == "none"


def test_a_refused_splice_onto_a_quiet_head_warns_the_thinking_is_lost(caplog):
    """The edge (b) leaves: the head rests on a non-thinking point's head
    (gemma resting at 0), a thinking turn needs a splice, and the splice is
    refused (unequal head lengths). The turn is not failed; a WARNING names
    the lost thinking."""
    b = _backend("gemma", default_effort=0, head_len={"<|think|>": 5})
    seat = _seat(b, n_tokens=10)  # unpadded: 5 vs the off head's 4
    with caplog.at_level(logging.WARNING):
        assert b._splice_reasoning_head(seat, 100) is False
    assert _line(b, seat) == "  "
    lost = [r for r in caplog.records if "THINKING LOST" in r.getMessage()]
    assert len(lost) == 1 and lost[0].levelno == logging.WARNING
    assert "5-token head vs its 4-token static" in lost[0].getMessage()
    assert b._engine.ops == []


def test_a_refused_splice_between_thinking_heads_loses_no_thinking(caplog):
    """A refused splice from one thinking head to another (hy3 low -> high,
    unequal lengths) keeps a head that can think: only the mismatch warning,
    never the lost-thinking one."""
    b = _backend("hunyuan3", default_effort=50, head_len={"high": 5})
    seat = _seat(b, n_tokens=10)
    with caplog.at_level(logging.WARNING):
        assert b._splice_reasoning_head(seat, 100) is False
    msgs = [r.getMessage() for r in caplog.records]
    assert any("seat head-splice refused: head 5 vs static 4" in m for m in msgs)
    assert not any("THINKING LOST" in m for m in msgs)
    assert _line(b, seat) == "low"


# ── stateless completions ─────────────────────────────────────────────


def test_effort_zero_is_a_request_on_the_completion_path():
    """0 must swap to the 0 point's head — a falsy check served the default."""
    b = _backend("harmony", default_effort=50)
    seat = _seat(b)
    out = _complete(b, seat, [1, 2, 3, 4, 77], 0)
    assert out == [9, 10, 10, 10, 77]  # the low head + the dynamic tail
    assert seat.input_ids == STATIC  # the persona head is back for the next request
    # the default point's line needs no swap
    ops = len(b._engine.ops)
    assert _complete(b, seat, [1, 2, 3, 4, 77], 50) == [1, 2, 3, 4, 77]
    assert _complete(b, seat, [1, 2, 3, 4, 77], None) == [1, 2, 3, 4, 77]
    assert len(b._engine.ops) == ops


def test_a_completion_on_a_gated_family_still_installs_the_off_head():
    """(b) is a SESSION rule. A stateless completion installs the requested
    point's head, off heads included, so its head and gate agree as in the
    official template (until 2026-12-04 the pool path returned before the
    install on gate families; the batched path never did)."""
    b = _backend("gemma", default_effort=100)
    assert b._reasoning_gated is True
    seat = _seat(b)
    out = _complete(b, seat, [1, 2, 3, 4, 77], 0)
    assert out == [9, 0, 0, 0, 77]  # the off head + the dynamic tail
    assert b._engine.ops[:2] == [
        ("rm", SEAT, 0, -1),
        ("cp", _head(b, "  ").seq, SEAT, -1, -1),
    ]


def test_a_completion_takes_its_levels_pinned_head_whatever_its_length():
    """A stateless request's install is a whole-sequence fork in the persona
    head's place, so the level's head need not have the persona head's length.
    Kimi K3.1's head with thinking off carries no effort message (1,842 tokens
    with its persona, 1,910 at low). Until 2026-12-29 a pinned head was taken
    at the seat's own length only; any other left the request on the default
    head with no line and no count, and the served shape with low and max
    pinned answered efforts 10 to 100 alike (111 to 123 reasoning tokens)."""
    b = _backend("kimi3", default_effort=0)
    low = next(line for line, at in b._reasoning_pins.items() if at == 10)
    b._engine._reasoning_heads[low] = PersonaHead(
        name=low, seq=100, tokens=[9, 10, 10, 10, 10, 10]
    )
    seat = _seat(b)
    out = _complete(b, seat, [1, 2, 3, 4, 77], 10)
    # the stream started on the level's head and prefilled the request's tail
    assert b._engine.submitted[-1] == ([9, 10, 10, 10, 10, 10], [77])
    assert out == [9, 10, 10, 10, 10, 10, 77]
    assert b._h_reasoning_installs == 1
    # the persona head is back, at its own length, for the next request
    assert seat.input_ids == STATIC and seat.static_len == len(STATIC)
    assert _line(b, seat) == b._reasoning_default_line


def test_a_completion_whose_level_cannot_be_served_says_so(caplog):
    """A request that asks for a level the model serves and does not get its
    head must not pass in silence: it runs on the head the seat holds, and a
    WARNING names the level and what stood in the way (here a seat that is
    not at its head). Until 2026-12-29 this was a debug line."""
    b = _backend("kimi3", default_effort=0)
    seat = _seat(b, n_tokens=len(STATIC) + 2)
    with caplog.at_level(logging.WARNING):
        out = _complete(b, seat, [1, 2, 3, 4, 77], 10)
    assert out == STATIC + [50, 51, 77]  # the seat as it was, the request's tail
    assert b._h_reasoning_installs == 0 and b._engine.ops == []
    warned = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warned) == 1
    assert "effort 10" in warned[0] and "NOT served" in warned[0]
    assert "the seat holds 6 tokens, its head is 4" in warned[0]


def test_a_completion_without_the_swap_keeps_its_head_in_silence(caplog):
    """A config that does not set the head swap asked for no level heads: its
    requests run on the default head by design, and nothing is warned."""
    b = _backend("kimi3", default_effort=0, head_swap=False)
    seat = _seat(b)
    with caplog.at_level(logging.WARNING):
        assert _complete(b, seat, [1, 2, 3, 4, 77], 10) == [1, 2, 3, 4, 77]
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert b._h_reasoning_installs == 0 and b._engine.ops == []


def _range_backend(monkeypatch, **kw):
    """deepseek41 as its own cache serves it: a native range, the swap on, no
    band (no head pinned). ``read``: every head the backend had read."""
    b = _backend("deepseek41", default_effort=75, **kw)
    b._engine._reasoning_heads.clear()
    read: list = []
    monkeypatch.setattr(
        b,
        "_level_head_tokens",
        lambda at, persona: read.append((at, persona)) or [8, at, at],
    )
    return b, read


def test_a_native_range_value_reads_its_head_where_none_is_pinned(monkeypatch, caplog):
    """deepseek41's levels are a native range, which no band could pin. With
    the head swap on, a stateless request at a value inside the range empties
    the seat (it holds no body), reads the head at that level with its own
    tokens, and gets the persona head back afterwards. Until 2026-12-18 the
    family was answered "nothing to swap" and every thinking turn ran at the
    head's level (DeepSeek-V4.1-Flash-1214's arm of that day: six levels
    asked over ten turns, every thinking one served at 75)."""
    b, read = _range_backend(monkeypatch)
    assert b._reasoning_head_swap is True  # the range's lines differ
    assert b._reasoning_default_line.startswith("Reasoning Effort: 75 (")
    assert b._reasoning_pins == {"": 0} and b._reasoning_gated is True
    seat = _seat(b)
    with caplog.at_level(logging.WARNING):
        out = _complete(b, seat, [1, 2, 3, 4, 5], 37)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert read == [(37, "default")]
    # the stream started on an EMPTY seat and prefilled the level's head, then
    # the request's own tail
    assert b._engine.submitted[-1] == ([], [8, 37, 37, 5])
    assert out == [8, 37, 37, 5]
    # the seat cleared for the read, the persona head forked back afterwards
    assert b._engine.ops == [
        ("rm", SEAT, 0, -1),
        ("rm", SEAT, 0, -1),
        ("cp", 1, SEAT, -1, -1),
    ]
    assert seat.input_ids == STATIC and seat.static_len == len(STATIC)
    assert _line(b, seat) == b._reasoning_default_line
    assert b._h_reasoning_head_reads == 1 and b._h_reasoning_installs == 0


def test_only_a_thinking_level_other_than_the_heads_is_read(monkeypatch):
    """The default level and a request with no effort run on the persona head
    as it is. A point that does not think keeps that head too, its gate
    closed, as it does without the swap: reading the chat-mode head would
    cost what the turn is meant to save."""
    b, read = _range_backend(monkeypatch)
    seat = _seat(b)
    for effort in (75, None, 0):
        assert _complete(b, seat, [1, 2, 3, 4, 5], effort) == [1, 2, 3, 4, 5]
    assert read == [] and b._engine.ops == []
    assert b._h_reasoning_head_reads == 0


def test_a_seat_with_a_body_reads_no_head(monkeypatch):
    b, read = _range_backend(monkeypatch)
    seat = _seat(b, n_tokens=7)
    out = _complete(b, seat, [1, 2, 3, 4, 5], 37)
    assert out == STATIC + [50, 51, 52] + [5]
    assert read == [] and b._engine.ops == []


def test_a_native_range_value_stays_on_the_default_head_without_the_swap(
    monkeypatch,
):
    b, read = _range_backend(monkeypatch, head_swap=False)
    assert b._reasoning_head_swap is False
    seat = _seat(b)
    assert _complete(b, seat, [1, 2, 3, 4, 5], 37) == [1, 2, 3, 4, 5]
    assert read == [] and b._engine.ops == []


def test_a_session_keeps_its_head_on_a_model_that_pins_no_level(monkeypatch, caplog):
    """A session's turn 0 and a later turn at a value inside the range: the
    head stays, counted under its own reason (the design, at INFO), not as a
    pin that failed."""
    from inference.backends.llama_cpp_backend import HeadKept

    b, read = _range_backend(monkeypatch)
    with caplog.at_level(logging.INFO):
        assert b._install_reasoning_head(_seat(b), 37) is False
        assert b._splice_reasoning_head(_seat(b, n_tokens=10), 90) is False
    assert b._h_reasoning_kept[HeadKept.NO_BAND] == 2
    assert b._h_reasoning_kept[HeadKept.NO_PIN] == 0
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert read == [] and b._engine.ops == []


def test_a_band_line_whose_head_is_missing_is_still_a_failed_pin(caplog):
    from inference.backends.llama_cpp_backend import HeadKept

    b = _backend("harmony", default_effort=50)
    del b._engine._reasoning_heads["high"]
    with caplog.at_level(logging.WARNING):
        assert b._install_reasoning_head(_seat(b), 100) is False
    assert b._h_reasoning_kept[HeadKept.NO_PIN] == 1
    assert b._h_reasoning_kept[HeadKept.NO_BAND] == 0
    assert [r for r in caplog.records if r.levelno >= logging.WARNING]


# ── option (e): the head follows the turn, through the real SessionManager ──


def _drive_session(monkeypatch, backend, seat, efforts):
    """Run ``efforts`` as consecutive turns of one resident session through
    SessionManager.session_turn. The manager's backend is a thin double
    whose head-swap actuators are ``backend``'s REAL methods (recorded); the
    renderer, tokenizer and generation are stubbed (conftest's
    session_turn_stubs). Returns [(op, effort, returned, head after)]."""
    from core.session_manager import SessionManager, SessionState

    session_turn_stubs(monkeypatch, [1, 2, 3])
    calls = []

    class _Backend:
        _resident_active = True
        _resident_static_len = len(STATIC)
        _reasoning_head_swap = True
        config = schema_config(
            model=SimpleNamespace(family="test"),
            generation=SimpleNamespace(),
        )

        def _install_reasoning_head(self, i, effort):
            got = backend._install_reasoning_head(i, effort)
            calls.append(("install", effort, got, backend._current_reasoning_line(i)))
            return got

        def _splice_reasoning_head(self, i, effort):
            got = backend._splice_reasoning_head(i, effort)
            calls.append(("splice", effort, got, backend._current_reasoning_line(i)))
            return got

        def _window_resident_seq(self, i, n_keep):
            raise AssertionError("no turn here should window")

        def generate_stream_async(self, **kw):
            async def _gen():
                i = kw["instance"]
                i.n_tokens += len(kw["prompt_tokens"]) + 2  # the turn decodes
                yield "ok"

            return _gen()

    mgr = SessionManager(_Backend())
    mgr._sessions["s1"] = SessionState(instance=seat)

    async def drive():
        for effort in efforts:
            async for _ in mgr.session_turn(
                "s1", "q", max_tokens=16, temperature=0.7, effort=effort
            ):
                pass

    asyncio.run(drive())
    return calls


def test_session_turn_without_effort_splices_back_to_the_default_head(monkeypatch):
    """tekken resting at high: turn 0 asks 0 and installs "none"; the next
    turn carries no effort, so its gate renders at default_effort — and its
    head now follows (option (e)): a splice back to "high". Before
    2026-12-04 no actuator ran on that turn and "none" stuck."""
    b = _backend("tekken", default_effort=100)
    seat = _seat(b)
    calls = _drive_session(monkeypatch, b, seat, [0, None, None])
    assert calls == [
        ("install", 0, True, "none"),
        ("splice", None, True, "high"),
        ("splice", None, False, "high"),  # already the default: a no-op
    ]
    assert _line(b, seat) == "high"


def test_session_turn_zero_without_effort_installs_nothing(monkeypatch):
    """At turn 0 acquire's fork already holds the default head: an effort-less
    first turn calls no actuator at all."""
    b = _backend("tekken", default_effort=100)
    seat = _seat(b)
    calls = _drive_session(monkeypatch, b, seat, [None, 0, None])
    assert calls == [
        ("splice", 0, True, "none"),
        ("splice", None, True, "high"),
    ]


def test_session_gemma_zero_then_none_thinks_on_the_default_head(monkeypatch):
    """The 08-21 shape (probe arm B: 0, then no effort) on gemma resting at
    100: turn 0 installs nothing ((b): the gate closes it on <|think|>), and
    the effort-less turn finds <|think|> under its open gate. Arm C (100, 0,
    none) likewise never leaves <|think|>."""
    b = _backend("gemma", default_effort=100)
    seat = _seat(b)
    calls = _drive_session(monkeypatch, b, seat, [0, None])
    assert calls == [
        ("install", 0, False, "<|think|>"),
        ("splice", None, False, "<|think|>"),
    ]
    seat = _seat(b)
    calls = _drive_session(monkeypatch, b, seat, [100, 0, None])
    assert [c[3] for c in calls] == ["<|think|>"] * 3
