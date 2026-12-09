"""A tool-using answer keeps its seat from its first generation to its last.

Every round of a tool loop used to be a request of its own: the seat went
back when a call was read, and the next round took a seat again and read the
question, the call and the result from the head up (core/inference.py,
_ToolSeat). These tests drive both loops against a seat that keeps the
engine's books the way the batched engine does: a token is in the cache once
the NEXT one has been sampled, and the token that stops a stream never is.

What is pinned: the seat is taken once and returned once; a round whose turn
ended cleanly is built on (only the turn's close, the result and the
generation prompt are read); a round that did not end cleanly puts the seat
back to its head and reads everything, as before; nothing is ever cut.
"""

from __future__ import annotations

import asyncio
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from core import inference  # noqa: E402
from core.pair_times import parse_line  # noqa: E402

_HEAD = 4  # tokens of the pinned head
_EOG = "eog"  # the stream ends on an end-of-generation token
_ONE = "one-token stop"  # ... on a stop string that is one token
_TWO = "two-token stop"  # ... on a stop string of two: its first is fed
_STOP_ONE, _STOP_TWO = 901, (902, 903)
_CALL = '<tool_call>{"name": "card_lookup", "params": {"query": "Liliel"}}</tool_call>'
_RESULT = 'Tool result for card_lookup: {"dice": "D8"}'


def _pieces(text: str) -> list:
    """The chunks a scripted generation comes in: a marker whole, the rest in
    pieces of up to five characters. One chunk stands for one token."""
    return re.findall(r"<[^<>]*>|[^<]{1,5}", text)


class _Seat:
    """What the tool loop reads of a batched seat (SeqSlot)."""

    def __init__(self):
        self.static_len = _HEAD
        self.n_tokens = _HEAD
        self.input_ids = list(range(_HEAD))
        self.dead = False
        self._needs_context_refresh = False
        self._last_completion_tokens = None
        self._last_gen_start_pos = None
        self._last_end_reason = ""
        self.purges = []
        self.refuse_purge = False

    def purge_to(self, pos):
        self.purges.append(pos)
        if self.refuse_purge:
            self._needs_context_refresh = True
            self.n_tokens = 0
            self.input_ids = []
            return
        del self.input_ids[pos:]
        self.n_tokens = pos


class _Engine:
    """Scripted generations on seats, with the engine's bookkeeping."""

    capabilities = SimpleNamespace(manual_pooling=True)

    def __init__(self, generations, seat_type=_Seat):
        self.generations = list(generations)
        self.seat_type = seat_type
        self.seats = []
        self.released = []
        self.open_at_release = []  # a stream was still open on the seat
        self.rounds = []

    async def acquire_instance(self):
        self.seats.append(self.seat_type())
        return self.seats[-1]

    async def release_instance(self, instance):
        self.released.append(instance)
        self.open_at_release.append(getattr(instance, "stream_open", False))

    def tokenize(self, text, special=False):
        # One token: chatml's end of turn, and the opener of a tool's reply
        # that Inkling stops on. Every other stop is two.
        one = ("<|im_end|>", "<|message_tool|>")
        return [_STOP_ONE] if text in one else list(_STOP_TWO)

    def _begin(self, seat, prompt_tokens, static_in_prompt):
        text, ending = self.generations.pop(0)
        if static_in_prompt:
            # A full prompt is only ever given to a seat that holds its head.
            assert seat.n_tokens == seat.static_len, "full prompt on a used seat"
            dynamic = list(prompt_tokens[seat.static_len :])
        else:
            dynamic = list(prompt_tokens)
        self.rounds.append(
            {
                "static_in_prompt": static_in_prompt,
                "prompt": list(prompt_tokens),
                "read": len(dynamic),
                "cache_before": seat.n_tokens,
            }
        )
        seat.input_ids += dynamic
        seat.n_tokens += len(dynamic)
        pieces = _pieces(text)
        return pieces, ending, seat.n_tokens

    @staticmethod
    def _close(seat, start, written, fed, reason):
        seat.input_ids += written[:fed]
        seat.n_tokens = start + fed
        seat._last_gen_start_pos = start
        seat._last_completion_tokens = list(written)
        seat._last_end_reason = reason

    def generate_stream_async(
        self, *, instance, prompt_tokens, max_tokens, temperature, **kw
    ):
        seat = instance
        pieces, ending, start = self._begin(
            seat, prompt_tokens, kw.get("static_in_prompt", True)
        )
        close = self._close

        async def gen():
            delivered = 0
            ended = False
            seat.stream_open = True
            try:
                for piece in pieces:
                    delivered += 1  # sampled; in the cache once the next is
                    yield piece
                ended = True
            finally:
                seat.stream_open = False
                written = [1000 + n for n in range(delivered)]
                if not ended:
                    # Cut by the consumer: the last token it saw was never fed.
                    close(seat, start, written, max(delivered - 1, 0), "abandoned")
                elif ending == _EOG:
                    close(seat, start, written, delivered, "completed")
                elif ending == _ONE:
                    close(seat, start, written + [_STOP_ONE], delivered, "completed")
                else:
                    close(
                        seat,
                        start,
                        written + list(_STOP_TWO),
                        delivered + 1,
                        "completed",
                    )

        return gen()

    async def generate_async(
        self, *, instance, prompt_tokens, max_tokens, temperature, **kw
    ):
        seat = instance
        pieces, ending, start = self._begin(
            seat, prompt_tokens, kw.get("static_in_prompt", True)
        )
        written = [1000 + n for n in range(len(pieces))]
        if ending == _EOG:
            self._close(seat, start, written, len(written), "completed")
        elif ending == _ONE:
            self._close(seat, start, written + [_STOP_ONE], len(written), "completed")
        else:
            self._close(
                seat, start, written + list(_STOP_TWO), len(written) + 1, "completed"
            )
        return "".join(pieces)


def _run(
    monkeypatch, generations, whole=False, family="chatml", engine=None, **engine_kw
):
    engine = engine or _Engine(generations, **engine_kw)
    calls = _prepare(monkeypatch, engine, family)

    async def collect():
        if whole:
            return (await inference.run_tool_completion("question")).text
        out = []
        async for text, done in inference.stream_tool_completion("question"):
            out.append(text)
        return "".join(out)

    return asyncio.run(collect()), calls, engine


def _prepare(monkeypatch, engine, family="chatml"):
    """Stand-ins for everything around the loops; returns the list the tool
    calls are recorded in."""
    cfg = SimpleNamespace(
        tools=SimpleNamespace(enabled=True, max_iterations=3),
        model=SimpleNamespace(family=family, stream_context_limit=10**9),
    )
    monkeypatch.setattr(inference, "config", cfg)
    monkeypatch.setattr(
        inference, "_prefills_think", lambda effort, renderer=None: False
    )
    monkeypatch.setattr(inference, "resolve_max_tokens", lambda m: 256)
    monkeypatch.setattr(inference, "resolve_temperature", lambda t: 1.0)
    monkeypatch.setattr(
        inference.static_tokens_manager,
        "get_static_tokens",
        lambda: list(range(_HEAD)),
    )
    monkeypatch.setattr(inference, "get_cached_tokenizer", lambda: None)
    monkeypatch.setattr(
        inference,
        "_build_messages_tokens",
        lambda messages, tok, renderer=None: list(messages),
    )
    monkeypatch.setattr(
        inference,
        "_tool_result_turn_tokens",
        lambda text, tok, renderer=None: [("turn", text)],
    )
    monkeypatch.setattr(inference, "log_interaction", lambda **kw: None)

    async def get_backend(model=None):
        return engine

    monkeypatch.setattr(inference, "_get_backend", get_backend)
    calls = []

    class _Registry:
        def execute(self, name, params):
            calls.append((name, params))
            return '{"dice": "D8"}'

    import tools.registry as registry

    monkeypatch.setattr(registry, "get_registry", lambda: _Registry())
    return calls


def _one_seat_taken_and_returned_once(engine):
    assert len(engine.seats) == 1
    assert engine.released == [engine.seats[0]]
    return engine.seats[0]


# ── A clean turn is built on ─────────────────────────────────────────────


@pytest.mark.parametrize("whole", [False, True])
@pytest.mark.parametrize("ending", [_EOG, _ONE])
def test_the_next_round_reads_only_the_result(monkeypatch, whole, ending):
    text, calls, engine = _run(
        monkeypatch,
        [("Let me look.\n" + _CALL, ending), ("Liliel is a Character.", _EOG)],
        whole=whole,
    )
    assert calls == [("card_lookup", {"query": "Liliel"})]
    seat = _one_seat_taken_and_returned_once(engine)
    first, second = engine.rounds
    assert first["static_in_prompt"] is True and first["cache_before"] == _HEAD
    # The second round is appended to what the seat holds: the head, the
    # question and the model's own turn stay where they are, unread.
    assert second["static_in_prompt"] is False
    assert second["prompt"] == [("turn", _RESULT)]
    assert second["cache_before"] > _HEAD + first["read"]
    assert seat.purges == []
    assert text == (
        "Liliel is a Character." if whole else "Let me look.\nLiliel is a Character."
    )


def test_two_lookups_are_two_appends_on_the_one_seat(monkeypatch):
    text, calls, engine = _run(
        monkeypatch, [(_CALL, _EOG), (_CALL, _EOG), ("Both looked up.", _EOG)]
    )
    assert len(calls) == 2
    seat = _one_seat_taken_and_returned_once(engine)
    assert [r["static_in_prompt"] for r in engine.rounds] == [True, False, False]
    assert engine.rounds[2]["cache_before"] > engine.rounds[1]["cache_before"]
    assert seat.purges == []
    assert text == "Both looked up."


def test_markers_after_the_closer_are_waited_for(monkeypatch):
    """A model writes its end-of-turn after the closer (Inkling: the message's
    closer, then the stop). The stream is read to its own end, so the seat
    ends on the turn, and none of it is shown."""
    first = (
        "<|content_thinking|>Look it up.<|end_message|><|message_model|>"
        f"<|content_text|>{_CALL}<|end_message|>"
    )
    answer = "<|content_text|>Liliel is a Character.<|end_message|>"
    text, calls, engine = _run(
        monkeypatch, [(first, _EOG), (answer, _EOG)], family="inkling"
    )
    assert len(calls) == 1
    _one_seat_taken_and_returned_once(engine)
    assert engine.rounds[1]["static_in_prompt"] is False
    assert text == "Liliel is a Character."


# ── Anything less than a clean turn starts the seat over ─────────────────


def _reread(engine):
    """The second round read everything from the head, on the same seat."""
    seat = _one_seat_taken_and_returned_once(engine)
    second = engine.rounds[1]
    assert seat.purges == [_HEAD]
    assert second["static_in_prompt"] is True and second["cache_before"] == _HEAD
    assert second["prompt"][:_HEAD] == list(range(_HEAD))
    assert [m["role"] for m in second["prompt"][_HEAD:]] == [
        "user",
        "assistant",
        "user",
    ]
    assert second["prompt"][-1]["content"] == _RESULT


@pytest.mark.parametrize("whole", [False, True])
def test_a_stop_of_two_tokens_leaves_one_behind_so_the_seat_starts_over(
    monkeypatch, whole
):
    text, calls, engine = _run(
        monkeypatch, [(_CALL, _TWO), ("Liliel is a Character.", _EOG)], whole=whole
    )
    assert len(calls) == 1
    _reread(engine)
    assert text == "Liliel is a Character."


def test_a_call_written_past_is_cut_and_the_seat_starts_over(monkeypatch):
    made_up = "\n\nBased on the search results, here are the cards: Emberwing." * 3
    text, calls, engine = _run(
        monkeypatch,
        [(_CALL + made_up, _EOG), ("Liliel is a Character.", _EOG)],
    )
    assert len(calls) == 1
    _reread(engine)
    assert engine.seats[0]._last_end_reason == "completed"  # of the LAST round
    assert "Emberwing" not in text and text == "Liliel is a Character."


@pytest.mark.parametrize("whole", [False, True])
def test_words_after_the_call_mean_the_seat_starts_over(monkeypatch, whole):
    """The turn ended by itself, but not on its call: what follows the call in
    the cache was never the tool's."""
    text, calls, engine = _run(
        monkeypatch,
        [(_CALL + "\nDone.", _EOG), ("Liliel is a Character.", _EOG)],
        whole=whole,
    )
    assert len(calls) == 1
    _reread(engine)
    assert "Done." not in text


def test_a_call_left_open_and_written_past_starts_the_seat_over(monkeypatch):
    open_call = _CALL[: -len("</tool_call>")]
    text, calls, engine = _run(
        monkeypatch,
        [
            (open_call + "\n\nBased on the results: Emberwing.", _EOG),
            ("Liliel is a Character.", _EOG),
        ],
    )
    assert len(calls) == 1
    _reread(engine)
    assert "Emberwing" not in text


def test_a_native_tool_message_ends_its_turn_and_is_built_on(monkeypatch):
    """Inkling's own tool message has no closer of ours: the call is whole
    when its JSON is, and the turn's end comes a token later. That end is
    waited for, so the seat ends on the turn (26 of 36 rounds started over
    on the first live run, where such a call was cut the moment it was
    whole)."""
    first = (
        "<|content_thinking|>Look it up.<|end_message|><|message_model|>"
        'card_lookup<|content_invoke_tool_json|>{"name": "card_lookup", '
        '"params": {"query": "Liliel"}}<|end_message|>'
    )
    answer = "<|content_text|>Liliel is a Character.<|end_message|>"
    text, calls, engine = _run(
        monkeypatch, [(first, _ONE), (answer, _EOG)], family="inkling"
    )
    assert calls == [("card_lookup", {"query": "Liliel"})]
    seat = _one_seat_taken_and_returned_once(engine)
    assert engine.rounds[1]["static_in_prompt"] is False and seat.purges == []
    assert text == "Liliel is a Character."


def test_the_seat_goes_back_before_the_last_piece_is_handed_over(monkeypatch):
    """A consumer that has its answer may never come back for more: the seat
    must not wait on it."""
    engine = _Engine([("It moves 1 space.", _EOG)])
    returned_when = []

    async def collect():
        stream = inference.stream_tool_completion("question")
        async for _text, done in stream:
            if done:
                returned_when.append(len(engine.released))
                # ... and the generator is left where it is, never closed.
                return

    _prepare(monkeypatch, engine)
    asyncio.run(collect())
    assert returned_when == [1]


def test_a_call_left_open_at_the_turns_end_is_built_on(monkeypatch):
    """The model ended its turn on the call and left the closer off: the turn
    is whole in the cache all the same."""
    open_call = _CALL[: -len("</tool_call>")]
    text, calls, engine = _run(
        monkeypatch, [(open_call, _EOG), ("Liliel is a Character.", _EOG)]
    )
    assert len(calls) == 1
    seat = _one_seat_taken_and_returned_once(engine)
    assert engine.rounds[1]["static_in_prompt"] is False and seat.purges == []
    assert text == "Liliel is a Character."


# ── The seat's own lifecycle ─────────────────────────────────────────────


def test_a_seat_that_cannot_start_over_is_returned_and_another_taken(monkeypatch):
    class _Stuck(_Seat):
        def __init__(self):
            super().__init__()
            self.refuse_purge = True

    text, calls, engine = _run(
        monkeypatch,
        [(_CALL, _TWO), ("Liliel is a Character.", _EOG)],
        seat_type=_Stuck,
    )
    assert len(calls) == 1 and text == "Liliel is a Character."
    assert len(engine.seats) == 2
    assert engine.released == engine.seats  # each returned once, in order
    assert engine.rounds[1]["static_in_prompt"] is True


@pytest.mark.parametrize("whole", [False, True])
def test_the_seat_is_returned_once_whatever_ends_the_answer(monkeypatch, whole):
    # An answer with no call.
    _, _, engine = _run(monkeypatch, [("It moves 1.", _EOG)], whole=whole)
    _one_seat_taken_and_returned_once(engine)
    # A call in the last round (three rounds: two tools run, the third's
    # call has no round left to read its result).
    _, calls, engine = _run(
        monkeypatch, [(_CALL, _EOG), (_CALL, _EOG), (_CALL, _EOG)], whole=whole
    )
    assert len(calls) == 2
    _one_seat_taken_and_returned_once(engine)
    # An unreadable call.
    _, calls, engine = _run(
        monkeypatch,
        [("I will look.\n<tool_call>look it up</tool_call>", _EOG)],
        whole=whole,
    )
    assert calls == []
    _one_seat_taken_and_returned_once(engine)


def test_the_seat_is_returned_when_a_round_fails(monkeypatch):
    class _Failing(_Engine):
        def generate_stream_async(self, **kw):
            if len(self.rounds) == 1:
                raise RuntimeError("the engine failed")
            return super().generate_stream_async(**kw)

    engine = _Failing([(_CALL, _EOG), ("never read", _EOG)])
    with pytest.raises(RuntimeError, match="the engine failed"):
        _run(monkeypatch, [], engine=engine)
    assert engine.released == [engine.seats[0]]


def test_the_asker_hanging_up_returns_the_seat(monkeypatch):
    """A consumer that stops listening mid-answer closes the generator; the
    seat goes back then, not when the generator happens to be collected."""
    engine = _Engine([("A long answer that is never finished.", _EOG)])
    cfg = SimpleNamespace(
        tools=SimpleNamespace(enabled=True, max_iterations=3),
        model=SimpleNamespace(family="chatml", stream_context_limit=10**9),
    )
    monkeypatch.setattr(inference, "config", cfg)
    monkeypatch.setattr(
        inference, "_prefills_think", lambda effort, renderer=None: False
    )
    monkeypatch.setattr(inference, "resolve_max_tokens", lambda m: 256)
    monkeypatch.setattr(inference, "resolve_temperature", lambda t: 1.0)
    monkeypatch.setattr(
        inference.static_tokens_manager,
        "get_static_tokens",
        lambda: list(range(_HEAD)),
    )
    monkeypatch.setattr(inference, "get_cached_tokenizer", lambda: None)
    monkeypatch.setattr(
        inference,
        "_build_messages_tokens",
        lambda messages, tok, renderer=None: list(messages),
    )
    monkeypatch.setattr(inference, "log_interaction", lambda **kw: None)

    async def get_backend(model=None):
        return engine

    monkeypatch.setattr(inference, "_get_backend", get_backend)

    async def hang_up():
        stream = inference.stream_tool_completion("question")
        async for _text, _done in stream:
            break
        await stream.aclose()

    asyncio.run(hang_up())
    assert engine.released == [engine.seats[0]]
    # The generation was closed BEFORE its seat went back, not left for the
    # collector to close on a seat that may have been issued again.
    assert engine.open_at_release == [False]
    assert engine.seats[0]._last_end_reason == "abandoned"


def test_a_pool_instance_is_taken_and_returned_each_round_as_before(monkeypatch):
    """Only a seat that can be put back to its head is kept."""

    class _PoolInstance:
        static_len = _HEAD

        def __init__(self):
            self.n_tokens = _HEAD
            self.input_ids = list(range(_HEAD))
            self._last_completion_tokens = None
            self._last_gen_start_pos = None
            self._last_end_reason = ""

    text, calls, engine = _run(
        monkeypatch,
        [(_CALL, _EOG), ("Liliel is a Character.", _EOG)],
        seat_type=_PoolInstance,
    )
    assert len(calls) == 1 and text == "Liliel is a Character."
    assert len(engine.seats) == 2 and engine.released == engine.seats
    assert [r["static_in_prompt"] for r in engine.rounds] == [True, True]


# ── The pieces ───────────────────────────────────────────────────────────


def test_the_appended_turn_is_what_a_sessions_next_turn_is(monkeypatch):
    """The close of the model's turn, the result as a user turn, the
    generation prompt: in that order, framing marked as framing."""
    monkeypatch.setattr(
        inference,
        "config",
        SimpleNamespace(model=SimpleNamespace(family="chatml")),
    )
    monkeypatch.setattr(inference, "tokenize_segments", lambda tok, segments: segments)
    segments = inference._tool_result_turn_tokens(_RESULT, None)
    text = "".join(piece for piece, _framing in segments)
    assert text.startswith("<|im_end|>")
    assert text.index("<|im_end|>") < text.index(_RESULT) < text.rindex("assistant")
    assert (_RESULT, False) in segments  # the result is content, never framing


def test_what_counts_as_ending_on_the_turn():
    engine = _Engine([])
    seat = _Seat()
    seat._last_gen_start_pos = 10
    seat._last_end_reason = "completed"

    def ends(written, fed, **changes):
        seat._last_completion_tokens = written
        seat.n_tokens = 10 + fed
        for key, value in changes.items():
            setattr(seat, key, value)
        return inference._seat_ends_on_the_turn(seat, engine)

    cfg = SimpleNamespace(model=SimpleNamespace(family="chatml"))
    inference_config, inference.config = inference.config, cfg
    try:
        assert ends([1, 2, 3], 3)  # an end-of-generation token: all fed
        assert ends([1, 2, _STOP_ONE], 2)  # a one-token stop, not fed
        assert not ends([1, 2, 903], 2)  # the tail of a longer stop
        assert not ends([1, 2, 3], 2)  # cut: the last token never fed
        assert not ends([1, 2, 3], 1)
        assert not ends([], 0)
        assert not ends([1, 2, 3], 3, _last_end_reason="abandoned")
        assert not ends([1, 2, 3], 3, _last_end_reason="length")
        seat._last_end_reason = "completed"
        assert not ends([1, 2, 3], 3, _needs_context_refresh=True)
    finally:
        inference.config = inference_config


def test_nothing_after_the_call():
    assert inference._nothing_after_call("")
    assert inference._nothing_after_call("\n  \n")
    assert inference._nothing_after_call("\n```\n")  # the fence it was written in
    assert not inference._nothing_after_call("\nDone.")


# ── The line the pair leaves in the log (core/pair_times.py) ─────────────


def _pair_lines(caplog) -> list:
    return [f for f in map(parse_line, caplog.messages) if f]


_ANSWER = "Liliel is a Character."
# Both rounds' tokens: the call's ends on a stop of one token, which the seat
# counts as written; the answer's ends on an end-of-generation token.
_BOTH_ROUNDS = len(_pieces(_CALL)) + 1 + len(_pieces(_ANSWER))


@pytest.mark.parametrize("whole", [False, True])
def test_a_tool_answer_leaves_one_line_that_counts_every_round(
    monkeypatch, caplog, whole
):
    caplog.set_level("INFO", logger="llm-mvp")
    engine = _Engine([(_CALL, _ONE), (_ANSWER, _EOG)])
    engine.seats_in_use = lambda: (len(engine.seats) - len(engine.released), 4)
    text, calls, engine = _run(monkeypatch, None, whole=whole, engine=engine)
    assert text == _ANSWER and len(calls) == 1
    (line,) = _pair_lines(caplog)
    assert line["mode"] == ("tool" if whole else "stream-tool")
    assert line["outcome"] == "answered" and line["tries"] == 1
    assert line["generations"] == 2
    assert line["tokens"] == _BOTH_ROUNDS and not line["tokens_estimated"]
    assert line["first_token"] is not None and line["first_text"] is not None
    # Its own seat, held from the first round to the last, of the four.
    assert (line["seats_busy"], line["seats_total"]) == (1, 4)
    assert (line["seats_low"], line["seats_high"]) == (1, 1)


def test_a_round_that_left_no_count_is_estimated_not_counted_twice(monkeypatch, caplog):
    """A kept seat still shows its previous round's count when a round leaves
    none of its own."""
    caplog.set_level("INFO", logger="llm-mvp")
    engine = _Engine([(_CALL, _ONE), (_ANSWER, _EOG)])
    close = engine._close

    def close_first_only(seat, start, written, fed, reason):
        kept = seat._last_completion_tokens
        close(seat, start, written, fed, reason)
        if kept is not None:
            seat._last_completion_tokens = kept  # the second round leaves none

    engine._close = close_first_only
    text, _calls, engine = _run(monkeypatch, None, engine=engine)
    assert text == _ANSWER
    (line,) = _pair_lines(caplog)
    assert line["generations"] == 2 and line["tokens_estimated"]
    assert line["tokens"] == (
        len(_pieces(_CALL)) + 1 + inference._approximate_token_count(_ANSWER)
    )


def test_the_line_is_written_before_the_last_piece_is_handed_over(monkeypatch, caplog):
    caplog.set_level("INFO", logger="llm-mvp")
    engine = _Engine([("It moves 1 space.", _EOG)])
    written_when = []

    async def collect():
        stream = inference.stream_tool_completion("question")
        async for _text, done in stream:
            if done:
                written_when.append(len(_pair_lines(caplog)))
                # ... and the generator is left where it is, never closed.
                return

    _prepare(monkeypatch, engine)
    asyncio.run(collect())
    assert written_when == [1]


def test_an_asker_who_hangs_up_leaves_a_line_that_says_so(monkeypatch, caplog):
    caplog.set_level("INFO", logger="llm-mvp")
    engine = _Engine([("It moves 1 space, and then some more.", _EOG)])

    async def hang_up():
        stream = inference.stream_tool_completion("question")
        async for _text, _done in stream:
            break
        await stream.aclose()

    _prepare(monkeypatch, engine)
    asyncio.run(hang_up())
    (line,) = _pair_lines(caplog)
    assert line["outcome"] == "asker left" and line["generations"] == 1
    assert engine.released == [engine.seats[0]]
