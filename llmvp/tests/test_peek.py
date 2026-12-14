"""Peek: the live text of in-flight generations (core/peek.py, 2026-12-02).

Pins the registry's lifecycle, the split (the completion path's own FSM, on
partial text), the query rows, the ``thinking`` query's move onto the
registry, and that BOTH decode paths register: the batched relay
(``_batched_stream``, real backend over a fake engine) and the private
vision path's generator (``generate_stream_sync`` around its body; it was the
pool generator until pool mode went on 2026-12-11).
"""

import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from conftest import SeatEngine, seat_backend, wire_seats  # noqa: E402
from core import peek as peek_mod  # noqa: E402
from core.peek import PeekRegistry, split, view  # noqa: E402
from inference.generate_options import GenerateOptions  # noqa: E402

HARMONY_THINK = "<|channel|>analysis<|message|>Let me think about rooms"
HARMONY_DONE = (
    "<|channel|>analysis<|message|>Think.<|end|>"
    "<|start|>assistant<|channel|>final<|message|>The answer"
)


@pytest.fixture(autouse=True)
def _fresh_registry():
    peek_mod.get_registry().clear()
    yield
    peek_mod.get_registry().clear()


# ── registry ──────────────────────────────────────────────────────────


def test_open_append_close_moves_an_entry_to_recent():
    reg = PeekRegistry()
    live = reg.open("ouro-1", family="harmony")
    reg.append(live, "<|channel|>analysis")
    reg.append(live, "<|message|>hi")
    (e, text, state, _s), = reg.snapshot()  # fmt: skip
    assert (e.key, text, state) == (
        "ouro-1",
        "<|channel|>analysis<|message|>hi",
        "generating",
    )
    reg.close(live, "completed")
    assert reg.snapshot() == []
    (e, text, state, _s), = reg.snapshot(include_recent=True)  # fmt: skip
    assert (text, state) == ("<|channel|>analysis<|message|>hi", "completed")
    reg.close(live, "failed")  # a second close is a no-op
    assert reg.snapshot(include_recent=True)[0][2] == "completed"


def test_anonymous_and_duplicate_ids_stay_distinct():
    reg = PeekRegistry()
    a, b = reg.open(""), reg.open("")
    assert a.key != b.key and a.key.startswith("anon-")
    c, d = reg.open("ouro-x"), reg.open("ouro-x")
    assert c.key == "ouro-x" and d.key.startswith("ouro-x#")
    assert len(reg.snapshot("ouro-x")) == 2


def test_recent_is_bounded_and_newest_first():
    reg = PeekRegistry(recent=3)
    for i in range(5):
        reg.close(reg.open(f"r{i}"), "completed")
    assert [e.key for e, *_ in reg.snapshot(include_recent=True)] == ["r4", "r3", "r2"]


def test_lookup_by_id_reaches_finished_entries_without_recent_flag():
    reg = PeekRegistry()
    reg.close(reg.open("done-1"), "completed")
    assert [e.key for e, *_ in reg.snapshot("done-1")] == ["done-1"]
    assert reg.snapshot() == []


# ── split ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "family, prefilled, text, expected",
    [
        ("harmony", None, HARMONY_THINK, ("Let me think about rooms", "", "thinking")),
        ("harmony", None, HARMONY_DONE, ("Think.", "The answer", "answer")),
        ("mimo2", False, "<think>\nThe parser needs verbs", ("The parser needs verbs", "", "thinking")),
        ("mimo2", False, "<think>\nverbs\n</think>\n\nengine.py", ("verbs", "engine.py", "answer")),
        # the prompt prefilled <think>: an unterminated think is thinking, not answer
        ("qwen", True, "Reasoning so far", ("Reasoning so far", "", "thinking")),
        ("qwen", True, "Reasoning</think>\n\nFinal", ("Reasoning", "Final", "answer")),
        ("tekken", None, "Plain answer", ("", "Plain answer", "answer")),
        ("", None, "no family", ("", "no family", "answer")),
        ("harmony", None, "", ("", "", "none")),
    ],
)  # fmt: skip
def test_split_partial_and_finished_text(family, prefilled, text, expected):
    assert split(text, family, prefilled) == expected


def test_a_failing_labeller_returns_the_raw_text_unsplit(monkeypatch):
    def boom(*_a, **_k):
        raise ValueError("labeller broke")

    monkeypatch.setattr("core.fsm_labeller.label_atoms", boom)
    assert split(HARMONY_THINK, "harmony") == ("", HARMONY_THINK, "unsplit")


# ── view (the query rows) ─────────────────────────────────────────────


def test_view_rows_with_tail_keep_full_lengths():
    reg = peek_mod.get_registry()
    live = reg.open("ouro-v", family="harmony")
    reg.append(live, HARMONY_THINK)
    (row,) = view(tail=5)
    assert row["request_id"] == "ouro-v" and row["state"] == "generating"
    assert row["now"] == "thinking"
    assert row["thinking"] == "rooms"
    assert row["thinking_chars"] == len("Let me think about rooms")
    assert row["raw_chars"] == len(HARMONY_THINK)
    assert view(tail=0)[0]["thinking"] == ""
    assert view()[0]["thinking"] == "Let me think about rooms"


# ── the GraphQL fields ────────────────────────────────────────────────


def test_peek_and_thinking_queries_read_the_registry():
    import api.graphql_api as gql

    reg = peek_mod.get_registry()
    old = reg.open("ouro-old", family="harmony")
    reg.append(old, HARMONY_DONE)
    reg.close(old, "completed")
    live = reg.open("ouro-live", family="harmony")
    reg.append(live, HARMONY_THINK)

    q = gql.Query()
    rows = q.peek()
    assert [r.request_id for r in rows] == ["ouro-live"]
    assert [r.request_id for r in q.peek(recent=True)] == ["ouro-live", "ouro-old"]
    assert q.peek(request_id="ouro-old")[0].answer == "The answer"

    t = q.thinking()  # the newest in flight
    assert (t.request_id, t.content, t.active, t.complete) == (
        "ouro-live",
        "Let me think about rooms",
        True,
        False,
    )
    t = q.thinking(request_id="ouro-old")
    assert (t.content, t.active, t.complete) == ("Think.", False, True)


# ── the batched relay registers ───────────────────────────────────────


def _run_batched(feed, *, cancel=False):
    """generate_async through the real _batched_stream over a fake engine;
    ``feed(bridge)`` drives the stream once it is submitted."""
    be = seat_backend()  # family harmony
    engine = SeatEngine()
    seen = {}

    async def scenario():
        wire_seats(be, engine)
        seat = await be.acquire_instance()
        task = asyncio.create_task(
            be.generate_async(
                seat,
                [1, 2, 3],
                max_tokens=8,
                temperature=0.7,
                options=GenerateOptions(request_id="ouro-b"),
            )
        )
        for _ in range(50):
            await asyncio.sleep(0)
            if engine.submitted:
                break
        bridge = engine.submitted[0].out
        bridge.emit("<|channel|>analysis<|message|>")
        bridge.emit("Let me think")
        for _ in range(5):
            await asyncio.sleep(0)
        seen["mid"] = view("ouro-b")
        if cancel:
            task.cancel()
        else:
            feed(bridge)
        try:
            seen["result"] = await task
        except BaseException as exc:  # noqa: BLE001
            seen["error"] = exc
        await be.release_instance(seat)

    asyncio.run(scenario())
    return seen


def test_batched_stream_is_visible_mid_turn_and_completes():
    def feed(bridge):
        bridge.emit("<|end|><|start|>assistant<|channel|>final<|message|>Done")
        bridge.finish()

    seen = _run_batched(feed)
    (mid,) = seen["mid"]
    assert (mid["state"], mid["now"], mid["thinking"]) == (
        "generating",
        "thinking",
        "Let me think",
    )
    (row,) = view("ouro-b")
    assert (row["state"], row["thinking"], row["answer"]) == (
        "completed",
        "Let me think",
        "Done",
    )


def test_batched_stream_cancel_and_failure_are_recorded():
    _run_batched(None, cancel=True)
    assert view("ouro-b")[0]["state"] == "cancelled"

    peek_mod.get_registry().clear()
    seen = _run_batched(lambda bridge: bridge.finish(RuntimeError("decode failed")))
    assert isinstance(seen["error"], RuntimeError)
    (row,) = view("ouro-b")
    assert (row["state"], row["thinking"]) == ("failed", "Let me think")


# ── the private generator registers ──────────────────────────────────────


def _private_backend(body):
    be = seat_backend()
    be._generate_stream_sync_body = body
    return be


def test_the_private_generator_registers_and_completes():
    calls = {}

    def body(instance, prompt_tokens, max_tokens, temperature, options):
        calls["options"] = options
        yield "<|channel|>analysis<|message|>Plan"
        assert view("ouro-p")[0]["thinking"] == "Plan"  # visible mid-stream
        yield "<|end|><|start|>assistant<|channel|>final<|message|>Out"

    be = _private_backend(body)
    out = be.generate_sync(None, [1], 8, 0.7, GenerateOptions(request_id="ouro-p"))
    assert out.endswith("Out") and calls["options"].request_id == "ouro-p"
    (row,) = view("ouro-p")
    assert (row["state"], row["thinking"], row["answer"]) == (
        "completed",
        "Plan",
        "Out",
    )


def test_the_private_generator_closes_its_body_on_abandon_and_records_failure():
    closed = []

    def body(*_a, **_k):
        try:
            yield "<|channel|>analysis<|message|>a"
            yield "b"
        finally:
            closed.append(True)

    gen = _private_backend(body).generate_stream_sync(
        None, [1], 8, 0.7, GenerateOptions(request_id="ouro-c")
    )
    assert next(gen).endswith("a")
    gen.close()
    assert closed == [True]
    assert view("ouro-c")[0]["state"] == "cancelled"

    def broken(*_a, **_k):
        yield "<|channel|>analysis<|message|>x"
        raise RuntimeError("context guard")

    with pytest.raises(RuntimeError):
        _private_backend(broken).generate_sync(
            None, [1], 8, 0.7, GenerateOptions(request_id="ouro-f")
        )
    assert view("ouro-f")[0]["state"] == "failed"


def test_session_turns_leave_the_split_hint_to_the_fsm():
    def body(*_a, **_k):
        yield "x"

    be = _private_backend(body)
    session = GenerateOptions(session=True, stop_texts=("<|end|>",), request_id="s")
    list(be.generate_stream_sync(None, [1], 8, 0.7, session))
    list(be.generate_stream_sync(None, [1], 8, 0.7, GenerateOptions(request_id="c")))
    entries = {
        e.key: e for e, *_ in peek_mod.get_registry().snapshot(include_recent=True)
    }
    assert entries["s"].prefilled_think is None  # session: the session layer holds it
    assert (
        entries["c"].prefilled_think is False
    )  # harmony never prefills a think opener
