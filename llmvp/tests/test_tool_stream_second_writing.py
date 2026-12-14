"""A thought closed that was never opened: what came before the mark was the
model's answer, or its tool call, and the streaming loop treats it so.

Qwen 3.8 with its thinking prefilled closed sometimes writes its answer, then
the mark that closes a thought, then an answer again (6 of Kippa's 175
answers, raw text read 2026-11-27):

    {answer}\\n</think>\\n\\n{answer}                    four times, word for word
    {answer}\\n</think>\\n\\n{the answer in other words}  once
    {a card lookup}\\n</think>\\n\\n{"I couldn't find that card"}  once

By the format's grammar a closer with no opener in the stream makes all that
came before it thought, and that is still what a whole completion returns.
The streaming loop has sent the first writing by then. Until 2026-11-27 it
went on to send, of the second, whatever lay beyond the length already sent:
one answer and as long a wait again where the two were the same, the two
spliced where they were not ("What would you l.cards/using_the_binder#kippa)"),
the answer eleven characters short where the second was the shorter
("...game_rules/index.h"). And the lookup was never made: it was thought.

Now, when the prompt opened no thought:

  - a call written before the mark is made, and what follows the mark (an
    answer to a result the model was never given) is not read;
  - text already sent stands: the reader is sent the rest of it when the
    mark comes, and the second writing is read against it. It may go on from
    the first; if it says something else it is cut;
  - text of which nothing was sent is thought, as the grammar has it, unless
    nothing follows the mark: then it is the answer.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from conftest import (  # noqa: E402
    TOOL_EOG,
    TOOL_HEAD,
    ToolStreamBackend,
    run_tool_seat,
    run_tool_stream,
    tool_pieces,
)
from core import inference  # noqa: E402

ANSWER = (
    "I'm **Kippa**, the chatbot included with Kipukas!\n\n"
    "I'm an alpha feature, so I can occasionally hallucinate. For the full "
    "list of my limitations, see [Using the Binder]"
    "(https://www.kipukas.cards/using_the_binder#kippa).\n\n"
    "What would you like to know?"
)
FIRST_LINE = "I'm **Kippa**, the chatbot included with Kipukas!"
MARK = "\n</think>\n\n"
LONGER = ANSWER.replace(
    "hallucinate.", "hallucinate: the rules text is the canonical source."
)
SHORTER = ANSWER.replace(
    "\n\nI'm an alpha feature, so I can occasionally hallucinate.", ""
)
# Long enough for some of it to have been sent before the mark comes: the
# loop reads the phases every few chunks and holds the last characters back.
SAID = "That card's own wording decides it, so I need to look the card up first."
CALL = '<tool_call>{"name": "card_lookup", "params": {"query": "Liliel"}}</tool_call>'
NOT_FOUND = "I looked up **Liliel** but couldn't find a card by that exact name."


def _stream(monkeypatch, generations, prefilled=False, on_piece=None):
    """The streaming loop over ``generations`` with a backend the test keeps
    hold of; ``on_piece(text so far, backend)`` is called as the reader reads."""
    run_tool_stream(monkeypatch, "qwen38", ["x"])  # installs the config and the doubles
    backend = ToolStreamBackend(generations)
    backend.config = inference.config

    async def get_backend(model=None):
        return backend

    monkeypatch.setattr(inference, "_get_backend", get_backend)
    monkeypatch.setattr(
        inference, "_prefills_think", lambda effort, renderer=None: prefilled
    )

    async def collect():
        out = ""
        async for piece, _done in inference.stream_tool_completion("question"):
            out += piece
            if on_piece:
                on_piece(out, backend)
        return out

    return asyncio.run(collect()), backend


# ── Text before the mark, already sent ───────────────────────────────


@pytest.mark.parametrize(
    "second",
    [ANSWER, LONGER, SHORTER, "", ANSWER[:120]],
    ids=["the same", "longer", "shorter", "nothing", "cut off"],
)
def test_the_first_writing_is_what_the_reader_gets(monkeypatch, second):
    text, calls, _ = run_tool_stream(monkeypatch, "qwen38", [ANSWER + MARK + second])
    assert text == ANSWER
    assert calls == []


def test_a_second_writing_that_goes_on_from_the_first_is_sent(monkeypatch):
    text, _, _ = run_tool_stream(monkeypatch, "qwen38", [FIRST_LINE + MARK + ANSWER])
    assert text == ANSWER


def test_a_second_writing_that_says_something_else_is_cut(monkeypatch):
    whole = ANSWER + MARK + LONGER
    text, _, backend = run_tool_stream(monkeypatch, "qwen38", [whole])
    assert text == ANSWER
    # The generation was closed where the two parted, not read to its end.
    assert backend.read < len(tool_pieces(whole)) - 20


def test_a_second_writing_that_is_the_same_is_read_to_its_end(monkeypatch):
    """It cannot be told from one that will go on from the first until it
    ends, so it is not cut; the reader has the whole answer meanwhile."""
    whole = ANSWER + MARK + ANSWER
    _, _, backend = run_tool_stream(monkeypatch, "qwen38", [whole])
    assert backend.read == len(tool_pieces(whole))


def test_the_reader_has_the_whole_first_writing_when_the_mark_comes(monkeypatch):
    """Not eleven characters short of it until the second has caught up."""
    whole_at = []

    def on_piece(out, backend):
        if out == ANSWER and not whole_at:
            whole_at.append(backend.read)

    text, _ = _stream(monkeypatch, [ANSWER + MARK + ANSWER], on_piece=on_piece)
    assert text == ANSWER
    # The last of the answer was sent on the chunk that carried the mark.
    assert whole_at == [len(tool_pieces(ANSWER + "\n</think>"))]


def test_a_call_made_after_the_mark_runs(monkeypatch):
    """A line said aloud, the mark, then the lookup: the call is made, and
    the line is not sent a second time."""
    for second, between in (
        (CALL, ""),
        ("Let me look.\n" + CALL, ""),
        # Said again and then the call: the line break between them is new.
        (SAID + "\n" + CALL, "\n"),
    ):
        text, calls, backend = run_tool_stream(
            monkeypatch, "qwen38", [SAID + MARK + second, "She heals 2."]
        )
        assert calls == [("card_lookup", {"query": "Liliel"})], second
        assert text == SAID + between + "She heals 2.", second
        assert len(backend.prompts) == 2


def test_words_that_go_on_from_the_first_before_a_call_are_sent(monkeypatch):
    text, calls, _ = run_tool_stream(
        monkeypatch,
        "qwen38",
        [SAID + MARK + SAID + " One moment.\n" + CALL, "She heals 2."],
    )
    assert len(calls) == 1
    assert text == SAID + " One moment.\nShe heals 2."


# ── A call before the mark ───────────────────────────────────────────


@pytest.mark.parametrize("before", ["", SAID + "\n"], ids=["alone", "after words"])
def test_a_call_written_before_the_mark_is_made(monkeypatch, before):
    """Kippa's C010: the lookup, the mark, then "I couldn't find that card".
    The lookup was read as thought and never ran."""
    whole = before + CALL + MARK + NOT_FOUND
    # Whole, the answer is the final generation alone, as it always was.
    text, calls, _ = run_tool_stream(
        monkeypatch, "qwen38", [whole, "She heals 2."], whole=True
    )
    assert calls == [("card_lookup", {"query": "Liliel"})]
    assert text == "She heals 2."
    text, calls, backend = run_tool_stream(
        monkeypatch, "qwen38", [whole, "She heals 2."]
    )
    assert calls == [("card_lookup", {"query": "Liliel"})]
    assert text == before + "She heals 2."
    # Past the call only the wait for the turn's own end was read
    # (inference._AFTER_CALL_CHUNKS), and none of it was sent (above).
    assert backend.read <= len(tool_pieces(before + CALL)) + (
        inference._AFTER_CALL_CHUNKS + 1
    ) + len(tool_pieces("She heals 2."))


def test_a_fenced_json_call_written_before_the_mark_is_made(monkeypatch):
    """As the model wrote it, under the JSON call format: the fence closed a
    chunk or two before the mark, between two readings of the phases."""
    from tools.registry import Tool, get_registry

    schema = {"type": "object", "properties": {"cards": {}}, "required": ["cards"]}
    get_registry().register(Tool("probe_cards", "", schema, lambda p: ""))
    try:
        fenced = (
            '```json\n{"name": "probe_cards", "params": '
            '{"cards": ["Suspended Animation"]}}\n```'
        )
        text, calls, backend = run_tool_stream(
            monkeypatch,
            "qwen38",
            [fenced + MARK + NOT_FOUND, "It freezes the territory."],
            call_format="json",
        )
    finally:
        get_registry().unregister("probe_cards")
    assert calls == [("probe_cards", {"cards": ["Suspended Animation"]})]
    assert text == "It freezes the territory."
    assert len(backend.prompts) == 2
    # The round was closed on the mark: what followed it was never read.
    assert backend.read == len(tool_pieces(fenced + "\n</think>")) + len(
        tool_pieces("It freezes the territory.")
    )


# ── On a seat that is kept for the whole answer ──────────────────────


@pytest.mark.parametrize("whole", [False, True])
@pytest.mark.parametrize(
    "after",
    ["\n</think>", MARK + NOT_FOUND, MARK + NOT_FOUND * 4],
    ids=["the turn ends on the mark", "a made-up result", "a long one"],
)
def test_a_call_before_the_mark_is_made_and_the_seat_starts_over(
    monkeypatch, whole, after
):
    """The mark, and whatever followed it, stays out of what the next round
    reads: the seat is put back to its head, not built on."""
    text, calls, engine = run_tool_seat(
        monkeypatch,
        [(CALL + after, TOOL_EOG), ("She heals 2.", TOOL_EOG)],
        whole=whole,
        family="qwen38",
    )
    assert calls == [("card_lookup", {"query": "Liliel"})]
    assert text == "She heals 2."
    assert len(engine.seats) == 1 and engine.released == [engine.seats[0]]
    assert engine.seats[0].purges == [TOOL_HEAD]
    assert engine.rounds[1]["static_in_prompt"] is True
    assert [m["role"] for m in engine.rounds[1]["prompt"][TOOL_HEAD:]] == [
        "user",
        "assistant",
        "user",
    ]
    assert "think" not in engine.rounds[1]["prompt"][TOOL_HEAD + 1]["content"]
    assert not any(engine.open_at_release)


@pytest.mark.parametrize("second", [ANSWER, LONGER, SHORTER, ""])
def test_the_first_writing_stands_on_a_kept_seat_which_goes_back_once(
    monkeypatch, second
):
    text, calls, engine = run_tool_seat(
        monkeypatch, [(ANSWER + MARK + second, TOOL_EOG)], family="qwen38"
    )
    assert text == ANSWER and calls == []
    assert len(engine.seats) == 1 and engine.released == [engine.seats[0]]
    # A second writing that was cut had its generation closed first.
    assert not any(engine.open_at_release)


# ── Text before the mark, none of it sent ────────────────────────────


@pytest.mark.parametrize("whole", [False, True])
def test_a_few_words_before_the_mark_are_thought_when_an_answer_follows(
    monkeypatch, whole
):
    """Nothing of them had been sent, so nothing is taken back: the grammar's
    reading stands, as it does for a model that thinks."""
    text, _, _ = run_tool_stream(
        monkeypatch, "qwen38", ["Check the table." + MARK + ANSWER], whole=whole
    )
    assert text == ANSWER


def test_whole_the_second_writing_is_the_answer(monkeypatch):
    """Nothing was sent before the round ended, so nothing has to stand."""
    for second in (ANSWER, LONGER, SHORTER):
        text, _, _ = run_tool_stream(
            monkeypatch, "qwen38", [ANSWER + MARK + second], whole=True
        )
        assert text == second


@pytest.mark.parametrize("whole", [False, True])
def test_text_before_a_mark_that_nothing_follows_is_the_answer(monkeypatch, whole):
    """Until 2026-11-27 such an answer came back empty: all of it thought."""
    for first in ("It moves 1.", ANSWER):
        for tail in ("", "\n\n"):
            text, _, _ = run_tool_stream(
                monkeypatch, "qwen38", [first + "\n</think>" + tail], whole=whole
            )
            assert text == first


# ── What is left alone ───────────────────────────────────────────────


def test_a_prompt_that_opened_the_thought_is_read_as_before(monkeypatch):
    """A thinking config: the opener is in the prompt, the closer is the
    model's, and a call named in the thought is not a call."""
    thought = (
        "The types decide this. I could send "
        + CALL
        + " but the rules already answer it, so no lookup is needed here."
    )
    text, backend = _stream(monkeypatch, [thought + MARK + ANSWER], prefilled=True)
    assert text == ANSWER
    assert len(backend.prompts) == 1
    assert inference._unopened_think_close(thought + MARK, True) == -1


@pytest.mark.parametrize(
    "family, raw, expected",
    [
        ("qwen38", "An answer.\n</think>\n\nAgain.", 11),
        ("qwen38", "<think>A thought.</think>An answer.", -1),
        ("qwen38", "An answer. </think> <think>x</think>", 11),
        ("qwen38", "An answer with no mark.", -1),
        ("flint", "An answer.\n</think>", 11),
        # No tag-shaped thought in these families.
        ("inkling", "An answer.\n</think>", -1),
        ("harmony", "An answer.\n</think>", -1),
    ],
)
def test_where_a_thought_never_opened_is_closed(monkeypatch, family, raw, expected):
    cfg = SimpleNamespace(model=SimpleNamespace(family=family))
    monkeypatch.setattr(inference, "config", cfg)
    assert inference._unopened_think_close(raw, False) == expected
    assert inference._unopened_think_close(raw, True) == -1


@pytest.mark.parametrize(
    "shown, text, firm, call_at, expected",
    [
        # It goes on from what was sent.
        ("One. Two.", "One. Two. Three.", 16, -1, 9),
        # The same again so far, or nothing yet: wait.
        ("One. Two.", "One.", 4, -1, -1),
        ("One. Two.", "", 0, -1, -1),
        # Only its firm part is read: the held-back tail may still change.
        ("One. Two.", "One. Two. Thr", 1, -1, -1),
        # Something else.
        ("One. Two.", "One. Three.", 11, -1, None),
        ("One. Two.", "Uno.", 4, -1, None),
        # A call: after the words that were sent, or in place of other words.
        ("One.", "One. Two.\n<tool_call>", 0, 10, 4),
        ("One.", "<tool_call>", 0, 0, 0),
        ("One.", "Uno.\n<tool_call>", 0, 5, 5),
    ],
)
def test_where_the_reader_stands_in_a_second_writing(
    shown, text, firm, call_at, expected
):
    assert inference._second_writing_from(shown, text, firm, call_at) == expected
