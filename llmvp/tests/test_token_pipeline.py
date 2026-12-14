"""Unit tests for the shared per-token decode state machine.

TokenPipeline is driven by BOTH token loops (the private vision loop,
generate_stream_sync, and the batched engine), so these tests pin the exact
semantics the two rely on: UTF-8 boundary emission, buffer_mode, bounded stop
scan, guard/long-cycle/detok verdicts, and lazy capture meta.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent.parent))

from inference.token_pipeline import (  # noqa: E402
    TokenPipeline,
    Verdict,
    build_capture_meta,
)


class FakeVocab:
    """ouro's Model as the pipeline reads it: token id -> its own UTF-8 byte
    via a supplied mapping."""

    def __init__(self, pieces: dict[int, bytes]):
        self.pieces = pieces
        self.detok_calls: list[list[int]] = []

    def detokenize(self, tokens, special=False, remove_special=False):
        # The pipeline MUST request special rendering: the binding default
        # (False) deleted mistral's emitted [THINK]/[/THINK] from every pool
        # stream (2026-08-03). A fake that tolerates special=False would let
        # that regress silently.
        assert special is True, "pipeline must detokenize with special=True"
        self.detok_calls.append(list(tokens))
        return b"".join(self.pieces[t] for t in tokens)


class FakeLlama:
    """A Llama as the pipeline holds it: the vocab is its ``_model``."""

    def __init__(self, pieces: dict[int, bytes]):
        self._model = FakeVocab(pieces)


def _pipe(llama, stop_texts=(), **kw):
    kw.setdefault("long_cycle_on", True)
    kw.setdefault("capture_dir", "./logs")
    return TokenPipeline(llama, list(stop_texts), **kw)


def test_streams_text_and_flushes_nothing_when_fully_emitted():
    llama = FakeLlama({1: b"he", 2: b"llo"})
    p = _pipe(llama)
    assert p.feed(1) == Verdict()
    assert p.pop_text() == "he"
    assert p.feed(2) == Verdict()
    assert p.pop_text() == "llo"
    assert p.flush() is None


def test_holds_incomplete_multibyte_char_until_complete():
    snowman = "☃".encode("utf-8")  # 3 bytes
    llama = FakeLlama({1: snowman[:1], 2: snowman[1:2], 3: snowman[2:]})
    p = _pipe(llama)
    p.feed(1)
    assert p.pop_text() is None  # incomplete
    p.feed(2)
    assert p.pop_text() is None  # still incomplete
    p.feed(3)
    assert p.pop_text() == "☃"


def test_flush_replaces_trailing_partial_char():
    snowman = "☃".encode("utf-8")
    llama = FakeLlama({1: b"ok", 2: snowman[:2]})
    p = _pipe(llama)
    p.feed(1)
    assert p.pop_text() == "ok"
    p.feed(2)
    assert p.pop_text() is None
    assert p.flush() == "�"  # errors="replace" collapses the partial char


def test_buffer_mode_emits_only_on_flush():
    llama = FakeLlama({1: b"a", 2: b"b"})
    p = _pipe(llama, buffer_mode=True)
    p.feed(1)
    p.feed(2)
    assert p.pop_text() is None
    assert p.flush() == "ab"


def test_stop_text_detected_and_kept_in_output():
    llama = FakeLlama({1: b"answer", 2: b"<|im_", 3: b"end|>"})
    p = _pipe(llama, stop_texts=["<|im_end|>"])
    assert p.feed(1).stop is False
    assert p.feed(2).stop is False
    v = p.feed(3)
    assert v.stop is True and v.end_reason is None
    # stop text is NOT stripped — downstream consumers see the full output
    assert p.pop_text() == "answer<|im_end|>"


def test_guard_verdict_short_circuits_before_detok():
    class TrippingGuard:
        def observe(self, token):
            return "run of 48"

    llama = FakeLlama({1: b"x"})
    p = _pipe(llama, guard=TrippingGuard())
    v = p.feed(1)
    assert v.degenerate == "run of 48"
    assert llama._model.detok_calls == []  # never reached detok


def test_detok_failure_becomes_degenerate_verdict():
    class BrokenVocab:
        def detokenize(self, tokens, special=False, remove_special=False):
            assert special is True
            raise ValueError("Negative size passed")

    p = _pipe(SimpleNamespace(_model=BrokenVocab()))
    v = p.feed(1)
    assert v.degenerate is not None and "detokenization failed" in v.degenerate


def _looping(n, **kw):
    """A pipeline fed ``n`` tokens of one repeating paragraph; the verdicts."""
    para = b"The same paragraph again, word for word, round and round.\n"
    p = _pipe(FakeLlama({1: para}), **kw)
    return [p.feed(1) for _ in range(n)]


def test_a_paragraph_loop_ends_in_a_long_cycle_verdict():
    """The loop the 8-token repetition guard cannot see (130k tokens of the
    qwen menu, 43 watchdog cancels): checked every CHECK_INTERVAL tokens on
    the text so far, and the first check past a full window says so."""
    from inference.runaway_capture import CHECK_INTERVAL

    verdicts = _looping(4 * CHECK_INTERVAL)
    hits = [i for i, v in enumerate(verdicts, 1) if v.degenerate]
    assert hits and hits[0] % CHECK_INTERVAL == 0
    assert verdicts[hits[0] - 1].degenerate.startswith("long-cycle: ")


def test_the_long_cycle_check_is_off_when_the_config_says_so():
    from inference.runaway_capture import CHECK_INTERVAL

    assert not any(
        v.degenerate for v in _looping(4 * CHECK_INTERVAL, long_cycle_on=False)
    )


def test_the_final_channel_closing_stops_the_stream_with_its_reason():
    """Harmony's final channel closing ends the turn (FinalChannelStop sees
    the whole accumulator, the channel state spans the turn)."""

    class _CloseAt:
        def __init__(self, marker):
            self.marker = marker

        def update(self, acc):
            return self.marker in acc

    p = _pipe(FakeLlama({1: b"answer", 2: b"<|end|>"}), final_stop=_CloseAt(b"<|end|>"))
    assert p.feed(1) == Verdict()
    assert p.feed(2) == Verdict(stop=True, end_reason="final_channel_close")


def test_capture_meta_thunk_resolved_lazily(tmp_path, monkeypatch):
    calls = {"n": 0}

    def meta_thunk():
        calls["n"] += 1
        return {"request_id": "r1"}

    llama = FakeLlama({1: b"x"})
    p = _pipe(llama, capture_dir=str(tmp_path), capture_meta=meta_thunk)
    p.feed(1)
    assert calls["n"] == 0  # not resolved per token

    dumped = {}

    def fake_dump(directory, reason, acc, n, meta=None):
        dumped.update(meta=meta, reason=reason)

    from inference import runaway_capture

    monkeypatch.setattr(runaway_capture, "dump_capture", fake_dump)
    p.dump_capture("test-reason")
    assert calls["n"] == 1
    assert dumped["meta"] == {"request_id": "r1"}


def test_build_capture_meta_prompt_tail():
    llama = FakeLlama({i: bytes([65 + (i % 26)]) for i in range(1000)})
    meta = build_capture_meta(llama, "req9", 0.35, list(range(900)))
    assert meta["request_id"] == "req9"
    assert meta["prompt_tokens"] == 900
    assert len(meta["prompt_tail"]) == 768  # tail-only detok


# ── refresh-drain seams (session expiry hook) ──────────────────────────


def test_session_manager_registers_expirer_and_expires_all():
    import asyncio

    from core.session_manager import SessionManager, SessionState

    class FakeBackend:
        pass

    be = FakeBackend()
    sm = SessionManager(be)
    # construction registers the straggler hook on the backend
    assert be._session_expirer == sm.expire_all_sessions

    ended = []

    async def fake_end(sid):
        ended.append(sid)
        sm._sessions.pop(sid, None)
        return True

    sm.end_session = fake_end
    sm._sessions["s1"] = SessionState(instance=object())
    sm._sessions["s2"] = SessionState(instance=object())
    n = asyncio.run(sm.expire_all_sessions("drain deadline test"))
    assert n == 2 and sorted(ended) == ["s1", "s2"]
    assert sm._sessions == {}
