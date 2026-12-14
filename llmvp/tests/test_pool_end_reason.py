"""The private generation loop (generate_stream_sync, the vision path's; the
pool's until 2026-12-11) reports WHY and WHERE it stopped.

A turn cut at the context ceiling stops far below the caller's max_tokens, so
the old `generated >= max_tokens` derivation read it as a clean finish — the
2026-09-22 qwen4exp engine.py turn stopped at 78,120 of a 262,144 request,
inside unfinished thinking, and was logged `truncated: False`. The loop now
stashes `_last_end_reason` ("length" on a budget stop), the budget it
enforced, and which bound hit; the session layer derives `truncated` from it.
"""

from __future__ import annotations

import pytest

from conftest import FakeGenLlama, make_generate_backend
from inference.generate_options import GenerateOptions
from inference.runaway_capture import CHECK_INTERVAL


@pytest.fixture
def eog(ouro_test_binding):
    """Token 0 is end-of-generation; everything else is ordinary."""
    ouro_test_binding.eog = lambda t: t == 0


def _run(backend, inst, *, max_tokens, prompt=(5, 6)):
    return list(
        backend.generate_stream_sync(
            inst,
            list(prompt),
            max_tokens,
            0.7,
            GenerateOptions(static_in_prompt=False),
        )
    )


def test_eog_stop_is_completed(eog):
    backend = make_generate_backend()
    inst = FakeGenLlama([7, 8, 0, 9])
    _run(backend, inst, max_tokens=100)
    assert inst._last_end_reason == "completed"
    assert inst._last_completion_tokens == [7, 8]
    assert inst._last_length_cause == ""
    assert inst._last_effective_max == 100


def test_budget_stop_is_length_from_max_tokens(eog):
    backend = make_generate_backend()
    inst = FakeGenLlama([7] * 50)
    _run(backend, inst, max_tokens=5)
    assert inst._last_end_reason == "length"
    assert inst._last_length_cause == "max_tokens"
    assert len(inst._last_completion_tokens) == 5


def test_context_ceiling_is_length_with_context_cause(eog):
    # n_ctx 32, 20 already in KV + 2 prompt tokens -> 10 left of a 1000 ask.
    backend = make_generate_backend()
    inst = FakeGenLlama([7] * 50, n_tokens=20, n_ctx=32)
    _run(backend, inst, max_tokens=1000)
    assert inst._last_end_reason == "length"
    assert inst._last_length_cause == "context"
    assert inst._last_effective_max == 10
    assert len(inst._last_completion_tokens) == 10


def test_context_guard_leaves_no_stale_stash(eog):
    backend = make_generate_backend()
    inst = FakeGenLlama([7, 0])
    _run(backend, inst, max_tokens=100)
    assert inst._last_completion_tokens == [7]
    # Now a request that dies at the context-window guard: the previous
    # request's outcome must not survive to be read as this one's.
    inst.n_tokens = inst._n_ctx
    with pytest.raises(ValueError, match="exceeds context"):
        _run(backend, inst, max_tokens=100)
    assert inst._last_completion_tokens is None
    assert inst._last_gen_start_pos is None
    assert inst._last_end_reason == ""


# ── the loop's other exits ────────────────────────────────────────────


class _Pieces:
    """A vocabulary that spells each token's own piece: ``pieces[t]``, else
    ``<t>`` (distinct text, so no text-cycle guard fires on its own)."""

    def __init__(self, pieces=None):
        self.pieces = pieces or {}

    def detokenize(self, tokens, special=False, remove_special=False):
        return b"".join(self.pieces.get(t, f"<{t}>".encode()) for t in tokens)


@pytest.fixture
def captures(monkeypatch):
    """The runaway captures the loop writes (reasons), kept off the disk."""
    import inference.runaway_capture as runaway_capture

    reasons = []
    monkeypatch.setattr(
        runaway_capture,
        "dump_capture",
        lambda d, reason, *a, **k: reasons.append(reason),
    )
    return reasons


def test_a_degenerate_generation_is_captured_and_raised(eog, captures):
    """The repetition guard's verdict ends the generation as an error the
    caller can tell apart, with its text captured first."""
    from inference.repetition import DegenerateGenerationError

    backend = make_generate_backend()
    inst = FakeGenLlama([7] * 3000)
    with pytest.raises(DegenerateGenerationError) as err:
        _run(backend, inst, max_tokens=4000)
    assert 0 < err.value.tokens_generated < 3000
    assert len(captures) == 1 and backend._h_runaway_captures == 1


def test_a_closed_final_message_ends_a_session_turn(eog):
    """Harmony's history-form close: a session turn ends when a non-empty
    final message closes (inference/final_channel_stop.py), and says so."""
    pieces = {1: b"<|channel|>", 2: b"final", 3: b"<|message|>", 4: b"Hi"}
    pieces[5] = b"<|end|>"
    backend = make_generate_backend()  # harmony
    inst = FakeGenLlama([1, 2, 3, 4, 5, 6, 6, 6])
    inst._model = _Pieces(pieces)
    list(
        backend.generate_stream_sync(
            inst, [9], 100, 0.7, GenerateOptions(static_in_prompt=False, session=True)
        )
    )
    assert inst._last_end_reason == "final_channel_close"
    assert inst._last_completion_tokens == [1, 2, 3, 4, 5]
    assert backend._h_final_channel_stops == 1


@pytest.mark.parametrize(
    "rc,marked", [(-3, True), (-2, True), (-1, True), (None, False)]
)
def test_a_fatal_decode_marks_the_context_and_reaches_the_caller(eog, rc, marked):
    """-3/-2/-1 leave the context unusable (the Metal latch): it is flagged
    and counted; any decode error still reaches the caller."""
    from ouro_llama.core import DecodeError

    error = DecodeError("llama_decode failed", rc) if rc else RuntimeError("other")

    class _Failing(FakeGenLlama):
        def generate(self, tokens, params):
            yield 7
            raise error

    backend = make_generate_backend()
    inst = _Failing([])
    with pytest.raises(RuntimeError) as err:
        _run(backend, inst, max_tokens=100)
    assert err.value is error
    assert getattr(inst, "_needs_context_refresh", False) is marked
    assert backend._h_decode_failures == int(marked)


@pytest.mark.parametrize(
    "read", [CHECK_INTERVAL, CHECK_INTERVAL - 1], ids=["on-the-floor", "below-it"]
)
def test_a_stream_its_reader_abandons_is_captured_past_the_floor(eog, captures, read):
    """The reader hanging up (a watchdog's cancel) leaves no end reason; a
    stream that wrote CHECK_INTERVAL tokens or more is captured as it goes."""
    backend = make_generate_backend()
    inst = FakeGenLlama(list(range(1, 3 * CHECK_INTERVAL)))
    inst._model = _Pieces()
    gen = backend.generate_stream_sync(
        inst, [9], 10 * CHECK_INTERVAL, 0.7, GenerateOptions(static_in_prompt=False)
    )
    for _ in range(read):
        next(gen)
    gen.close()
    expected = ["abandoned by consumer (watchdog cancel or disconnect)"]
    assert captures == (expected if read >= CHECK_INTERVAL else [])
