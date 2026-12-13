"""The streaming tool loop sends the reader CONTENT, and reads a tool call in
whatever form the model was trained to write it.

Until 2026-11-22 the loop streamed the model's raw text. That was right for
the one model it had ever served (no reasoning) and wrong for every thinking
model tried in its place: the whole deliberation, and markers such as
``<|end_message|>``, reached the reader, and Flint's native tool call was
refused as bad JSON so no answer came at all.

The first run of 100 questions on Flint (same day) then showed what was still
unread, in both loops: a call the model left open at the end of its turn, a
value without its ``<arg_value>`` opener, a bare tool name, and a call made in
the last round. Each of those came back to the asker as raw ``<tool_call>``
text. The second half of this file pins that a call in any of those forms is
run, and that markup is never what a reader is given.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from conftest import schema_config  # noqa: E402
from core import inference  # noqa: E402
from core.pair_times import PairTimes  # noqa: E402
from tools.protocol import has_tool_call, parse_tool_call  # noqa: E402


class _Backend:
    """Yields scripted generations, one per call, a few characters a chunk."""

    async def acquire_instance(self, persona=None):
        return self  # the double is its own seat

    async def release_instance(self, instance):
        pass

    def __init__(self, generations):
        self.generations = list(generations)
        self.prompts = []
        self.read = 0  # chunks the caller took, over all generations

    def generate_stream_async(
        self, *, instance, prompt_tokens, max_tokens, temperature, options
    ):
        text = self.generations.pop(0)
        self.prompts.append(prompt_tokens)

        async def gen():
            # Markers arrive whole, as one token does; text in small pieces.
            import re

            for piece in re.findall(r"<[^<>]*>|[^<]{1,5}", text):
                self.read += 1
                yield piece

        return gen()

    async def generate_async(
        self, *, instance, prompt_tokens, max_tokens, temperature, **kw
    ):
        self.prompts.append(prompt_tokens)
        return self.generations.pop(0)


def _run(
    monkeypatch,
    family,
    generations,
    tool_result='{"dice": "D8"}',
    whole=False,
    call_format="markup",
    heard=None,
    pieces=None,
    serving=None,
):
    """Ask one question through the streaming loop, or — ``whole`` — through
    the loop behind the ``completion`` field. Returns the reader's text, the
    tool calls that ran, and the backend. ``heard``: a list the stages of the
    streamed pair are told to (core/pair_times.py). ``serving``: the config
    the backend serves under (default: the one installed as active)."""
    backend = _Backend(generations)
    cfg = schema_config(
        tools=SimpleNamespace(enabled=True, max_iterations=3, call_format=call_format),
        model=SimpleNamespace(family=family, n_ctx=10**9),
    )
    backend.config = serving or cfg
    monkeypatch.setattr(inference, "config", cfg)
    monkeypatch.setattr(
        inference, "_prefills_think", lambda effort, renderer=None: False
    )
    monkeypatch.setattr(inference, "resolve_max_tokens", lambda m, prepopulated=0: 256)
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
    calls = []

    class _Registry:
        def execute(self, name, params):
            calls.append((name, params))
            return tool_result

        def notice_for(self, name, params):
            return f"Running {name}..."

    import tools.registry as registry

    monkeypatch.setattr(registry, "get_registry", lambda: _Registry())

    async def collect():
        if whole:
            return (await inference.run_tool_completion("question")).text
        out = []
        times = None
        if heard is not None:
            times = PairTimes("question", "test")
            times.listen(lambda name, **detail: heard.append((name, detail)))
        async for text, done in inference.stream_tool_completion(
            "question", times=times
        ):
            out.append(text)
            if pieces is not None and text:
                pieces.append(text)
        return "".join(out)

    return asyncio.run(collect()), calls, backend


def test_reasoning_never_reaches_the_reader_flint(monkeypatch):
    text, calls, _ = _run(
        monkeypatch,
        "flint",
        ["<think>Halved, rounded down: 3 becomes 1.</think>It can move **1** space."],
    )
    assert text == "It can move **1** space."
    assert calls == []


def test_reasoning_and_markers_never_reach_the_reader_inkling(monkeypatch):
    text, _, _ = _run(
        monkeypatch,
        "inkling",
        [
            "<|content_thinking|>Check the table.<|end_message|>"
            "<|message_model|><|content_text|>It moves 1.<|end_message|>"
            "<|content_model_end_sampling|>"
        ],
    )
    assert text == "It moves 1."


def test_slow_text_reaches_the_reader_as_it_comes_not_eight_chunks_at_a_time(
    monkeypatch,
):
    """Kippa under load, 2026-12-02: ten tokens a second, the phases read
    every eight chunks, and the answer reached the reader in bursts 800 ms
    apart. Once the answer's text has begun it is read again whenever
    _PHASE_EVERY_SECONDS has passed; while the model reasons it is not."""
    answer = "One two three four five six seven eight nine ten eleven twelve."
    script = ["<think>" + "pondering " * 12 + "</think>" + answer]

    now = [0.0]

    def slow_clock():  # every look at the clock is a quarter of a second on
        now[0] += 0.25
        return now[0]

    def run(clock):
        monkeypatch.setattr(inference, "_phase_clock", clock)
        got = []
        text, _, _ = _run(monkeypatch, "flint", list(script), pieces=got)
        assert text == answer
        return got

    batched = run(lambda: 0.0)  # a clock that never moves: eight at a time
    flowing = run(slow_clock)
    assert len(flowing) > 2 * len(batched)
    assert "".join(flowing) == answer


def test_a_model_without_reasoning_streams_as_before(monkeypatch):
    text, _, _ = _run(monkeypatch, "chatml", ["Its movement is halved: 1 space."])
    assert text == "Its movement is halved: 1 space."


def test_a_turn_that_never_leaves_its_reasoning_sends_nothing(monkeypatch):
    text, _, _ = _run(monkeypatch, "flint", ["<think>Let me read the table again"])
    assert text == ""


def test_a_tool_call_named_in_the_reasoning_is_not_a_call(monkeypatch):
    text, calls, _ = _run(
        monkeypatch,
        "flint",
        [
            '<think>I could send <tool_call>{"name": "card_lookup"}</tool_call> '
            "but the rules answer this.</think>No lookup needed: it moves 1."
        ],
    )
    assert calls == []
    assert text == "No lookup needed: it moves 1."


def test_flints_native_tool_call_runs_and_the_answer_follows(monkeypatch):
    text, calls, backend = _run(
        monkeypatch,
        "flint",
        [
            "<think>A card question: look it up.</think>"
            '<tool_call>card_lookup<arg_key>params</arg_key><arg_value>{"query": "Liliel"}</tool_call>',
            "<think>The tool says D8.</think>Liliel rolls a **D8**.",
        ],
    )
    assert calls == [("card_lookup", {"query": "Liliel"})]
    assert text == "Liliel rolls a **D8**."
    # The second generation was given the question, the call and its result
    # (after the one static token).
    assert len(backend.prompts) == 2
    assert [m["role"] for m in backend.prompts[1][1:]] == ["user", "assistant", "user"]


def test_a_tool_call_is_told_to_whoever_listens_before_it_runs(monkeypatch):
    heard = []
    text, calls, _ = _run(
        monkeypatch,
        "flint",
        [
            "<think>Look it up.</think>"
            '<tool_call>card_lookup<arg_key>params</arg_key><arg_value>{"query": "Liliel"}</tool_call>',
            "Liliel rolls a **D8**.",
        ],
        heard=heard,
    )
    assert calls == [("card_lookup", {"query": "Liliel"})]
    assert (
        "tool",
        {"tool": "card_lookup", "notice": "Running card_lookup..."},
    ) in heard


@pytest.mark.parametrize(
    "body,expected",
    [
        ('{"name": "card_lookup", "params": {"query": "Brox"}}', {"query": "Brox"}),
        ('{"name": "card_lookup", "arguments": {"query": "Brox"}}', {"query": "Brox"}),
        ('{"name": "card_lookup", "args": {"query": "Brox"}}', {"query": "Brox"}),
        (
            "card_lookup<arg_key>query</arg_key><arg_value>Brox</arg_value>",
            {"query": "Brox"},
        ),
        (
            'card_lookup<arg_key>params</arg_key><arg_value>{"query": "Brox"}',
            {"query": "Brox"},
        ),
        (
            "keal_means_check<arg_key>attacker</arg_key><arg_value>Avian</arg_value>"
            "<arg_key>defender</arg_key><arg_value>Angelic</arg_value>",
            {"attacker": "Avian", "defender": "Angelic"},
        ),
        # The value without its <arg_value> opener.
        ('card_lookup<arg_key>params</arg_key>{"query": "Brox"}', {"query": "Brox"}),
        # The bare name: a call with no parameters.
        ("keal_means_check", {}),
    ],
)
def test_tool_call_forms(body, expected):
    call = parse_tool_call(f"<tool_call>{body}</tool_call>")
    assert call is not None
    assert call.name in ("card_lookup", "keal_means_check")
    assert call.params == expected


def test_a_body_that_is_neither_form_is_still_refused():
    assert parse_tool_call("<tool_call>look up Brox please</tool_call>") is None
    assert parse_tool_call('<tool_call>["card_lookup"]</tool_call>') is None


# ── What the first 100 questions on Flint showed was still unread ────────

_CALL = '{"name": "card_lookup", "params": {"query": "Liliel"}}'
_OPEN_CALL = (
    "<tool_call>keal_means_check<arg_key>params</arg_key>"
    '{"attacker_types": ["Avian"], "defender_types": ["Angelic"]}'
)
_MARKUP = ("<tool_call", "</tool_call", "<arg_key", "<arg_value")


def _no_markup(text):
    return not any(m in text for m in _MARKUP)


def test_a_call_left_open_at_the_end_of_the_turn_is_a_call():
    text = f"Let me look.\n\n<tool_call>{_CALL}"
    assert has_tool_call(text)
    call = parse_tool_call(text)
    assert (call.name, call.params) == ("card_lookup", {"query": "Liliel"})
    # ... and one cut off inside its body is not.
    assert parse_tool_call('<tool_call>{"name": "card_lookup", "params": {"qu') is None


def test_a_lone_scalar_argument_goes_to_a_one_parameter_tool():
    from tools.registry import Tool, get_registry

    registry = get_registry()
    schema = {"type": "object", "properties": {"query": {"type": "string"}}}
    two = {"type": "object", "properties": {"a": {}, "b": {}}}
    registry.register(Tool("probe_one", "", schema, lambda p: ""))
    registry.register(Tool("probe_two", "", two, lambda p: ""))
    try:
        body = "<arg_key>params</arg_key><arg_value>boat</arg_value>"
        one = parse_tool_call(f"<tool_call>probe_one{body}</tool_call>")
        assert one.params == {"query": "boat"}
        # Two parameters: which one is meant is a guess, so it is not made.
        other = parse_tool_call(f"<tool_call>probe_two{body}</tool_call>")
        assert other.params == {"params": "boat"}
        # An unknown tool is left for the registry to refuse.
        unknown = parse_tool_call(f"<tool_call>probe_none{body}</tool_call>")
        assert unknown.params == {"params": "boat"}
    finally:
        registry.unregister("probe_one")
        registry.unregister("probe_two")


@pytest.mark.parametrize("whole", [False, True])
def test_a_call_left_open_runs_and_the_answer_follows(monkeypatch, whole):
    text, calls, backend = _run(
        monkeypatch,
        "flint",
        ["<think>Types: look it up.</think>" + _OPEN_CALL, "The modifier is -1."],
        whole=whole,
    )
    assert calls == [
        (
            "keal_means_check",
            {"attacker_types": ["Avian"], "defender_types": ["Angelic"]},
        )
    ]
    assert text == "The modifier is -1."
    assert len(backend.prompts) == 2


@pytest.mark.parametrize("whole", [False, True])
def test_words_before_an_open_call_reach_the_reader_once(monkeypatch, whole):
    text, calls, _ = _run(
        monkeypatch,
        "chatml",
        ["Let me check.\n\n" + _OPEN_CALL, "It is -1."],
        whole=whole,
    )
    assert len(calls) == 1
    assert _no_markup(text)
    # The streaming reader saw the words before the call as they came; the
    # whole answer is the final generation alone, as it always was.
    assert text == ("It is -1." if whole else "Let me check.\n\nIt is -1.")


@pytest.mark.parametrize("whole", [False, True])
def test_an_unreadable_call_is_never_what_the_reader_gets(monkeypatch, whole):
    text, calls, _ = _run(
        monkeypatch,
        "chatml",
        ["I will look.\n<tool_call>look up Brox please</tool_call>"],
        whole=whole,
    )
    assert calls == []
    assert _no_markup(text)
    assert text.strip() == "I will look."


@pytest.mark.parametrize("whole", [False, True])
def test_a_call_in_the_last_round_is_not_run_and_not_shown(monkeypatch, whole):
    # max_iterations is 3 in _run: two rounds run a tool, the third generation
    # is the last, and a call in it has no generation left to read its result.
    call = f"<tool_call>{_CALL}</tool_call>"
    text, calls, backend = _run(
        monkeypatch, "chatml", [call, call, "Still looking. " + call], whole=whole
    )
    assert len(calls) == 2
    assert len(backend.prompts) == 3
    assert _no_markup(text)
    assert text.strip() == "Still looking."


@pytest.mark.parametrize("whole", [False, True])
def test_the_last_round_is_told_that_no_call_is_left(monkeypatch, whole):
    # Kippa, 2026-12-02: both calls spent on cards, a third written in the
    # last round, and nothing before it: the answer was empty on both tries.
    # The result the last round reads says that no other call will be run;
    # an earlier result does not.
    from tools.protocol import LAST_CALL_NOTE

    call = f"<tool_call>{_CALL}</tool_call>"
    text, calls, backend = _run(
        monkeypatch, "chatml", [call, call, "Brox it is."], whole=whole
    )
    assert len(calls) == 2
    assert text.strip() == "Brox it is."
    results = [m["content"] for m in backend.prompts[2] if isinstance(m, dict)]
    results = [r for r in results if r.startswith("Tool result for")]
    assert len(results) == 2
    assert LAST_CALL_NOTE not in results[0]
    assert results[1].endswith("\n\n" + LAST_CALL_NOTE)


# ── A call inside a Markdown code fence (Qwen 3.8 27B, 2026-11-24) ───────
# The tool instructions show the call's format inside a ``` fence, and the
# model copied the fence: on Kippa's gold Q036, 3 tries in 10 wrote the form
# below and ended the turn on it. The call was refused as bad JSON ("Extra
# data": the closing fence was read as part of its body) and the reader got
# the opening fence alone, "```".

_DUTY = '{"name": "card_lookup", "params": {"query": "duty"}}'
_FENCED_OPEN = f"```\n<tool_call>\n{_DUTY}\n```"


@pytest.mark.parametrize(
    "text",
    [
        _FENCED_OPEN,  # the form seen: the closer left off, the fence closed
        f"```\n<tool_call>\n{_DUTY}\n</tool_call>\n```",
        f"<tool_call>\n```json\n{_DUTY}\n```\n</tool_call>",
        f"<tool_call>```{_DUTY}```</tool_call>",
    ],
)
def test_a_call_inside_a_code_fence_is_read(text):
    call = parse_tool_call(text)
    assert call is not None
    assert (call.name, call.params) == ("card_lookup", {"query": "duty"})


def test_a_fence_opened_for_the_call_is_not_words_for_the_reader():
    from tools.protocol import open_fence_start, strip_tool_calls

    assert open_fence_start("```\n") == 0
    assert open_fence_start("```") == 0
    assert open_fence_start("Let me look.\n```json\n") == len("Let me look.\n")
    # A block of the model's own, closed before the call, is the model's.
    own = "Example:\n```\nD8\n```\n"
    assert open_fence_start(own) == len(own)
    assert open_fence_start("No fence here.\n") == len("No fence here.\n")
    assert strip_tool_calls("I will look.\n```\n<tool_call>look up") == "I will look."
    assert strip_tool_calls(_FENCED_OPEN) == ""


@pytest.mark.parametrize("whole", [False, True])
def test_a_fenced_call_runs_and_the_reader_never_sees_the_fence(monkeypatch, whole):
    text, calls, backend = _run(
        monkeypatch,
        "chatml",
        [_FENCED_OPEN, "The rules do not list Duty's arrows."],
        whole=whole,
    )
    assert calls == [("card_lookup", {"query": "duty"})]
    assert len(backend.prompts) == 2
    assert text == "The rules do not list Duty's arrows."


@pytest.mark.parametrize("whole", [False, True])
def test_words_before_a_fenced_call_reach_the_reader_without_the_fence(
    monkeypatch, whole
):
    text, calls, _ = _run(
        monkeypatch,
        "chatml",
        ["Let me look.\n" + _FENCED_OPEN, "It is a Society motive."],
        whole=whole,
    )
    assert len(calls) == 1
    assert "```" not in text
    assert text == (
        "It is a Society motive." if whole else "Let me look.\nIt is a Society motive."
    )


@pytest.mark.parametrize("whole", [False, True])
def test_an_unreadable_fenced_call_leaves_no_fence_behind(monkeypatch, whole):
    text, calls, _ = _run(
        monkeypatch,
        "chatml",
        ["I will look.\n```\n<tool_call>look up Duty please\n```"],
        whole=whole,
    )
    assert calls == []
    assert _no_markup(text)
    assert text.strip() == "I will look."


# ── Several calls in one turn, the opener twice (Qwen 3.8 27B, 2026-11-25) ──
# Kippa's expanded run, thinking off: 5 generations wrote one call after
# another with no closer between them, or the opener twice over. The first
# call's body was read to the end of the text, so it held the next call too
# ("Extra data") or began with a tag ("Expecting value"); the call was dropped
# and the player got nothing, twice running in two conversations.

_LILIEL = '{"name": "card_lookup", "params": {"query": "liliel"}}'
_KEAL = (
    '{"name": "keal_means_check", "params": '
    '{"attacker_types": ["cenozoic"], "defender_types": ["angelic"]}}'
)


@pytest.mark.parametrize(
    "text",
    [
        # The forms seen, as the server logged them.
        f"<tool_call>\n{_LILIEL}\n<tool_call>\n{_KEAL}",
        f"<tool_call>\n{_LILIEL}\n<tool_call>\n{_LILIEL}\n<tool_call>\n{_KEAL}",
        f"<tool_call>\n{_LILIEL}\n<tool_call>",
        f"<tool_call><tool_call>{_LILIEL}",
        f"<tool_call>\n<tool_call>\n{_LILIEL}",
        # And with closers, where a model writes them.
        f"<tool_call>\n<tool_call>\n{_LILIEL}\n</tool_call>",
        f"<tool_call>{_LILIEL}</tool_call>\n<tool_call>{_KEAL}</tool_call>",
    ],
)
def test_the_first_call_with_a_body_is_the_call(text):
    call = parse_tool_call(text)
    assert call is not None
    assert (call.name, call.params) == ("card_lookup", {"query": "liliel"})
    # A stray opener belongs to the call's markup, not to the words before it.
    assert text.index(call.raw_match) == 0
    assert _KEAL not in call.raw_match


def test_an_opener_with_nothing_after_it_is_not_a_call():
    assert parse_tool_call("Let me look.\n<tool_call>") is None
    assert parse_tool_call("<tool_call>\n<tool_call>\n") is None


@pytest.mark.parametrize("whole", [False, True])
@pytest.mark.parametrize(
    "first",
    [
        f"<tool_call>\n{_LILIEL}\n<tool_call>\n{_KEAL}",
        f"<tool_call>\n<tool_call>\n{_LILIEL}",
        f"<tool_call>\n{_LILIEL}\n<tool_call>",
    ],
)
def test_one_of_several_calls_runs_and_the_answer_follows(monkeypatch, whole, first):
    text, calls, backend = _run(
        monkeypatch,
        "chatml",
        ["Let me check.\n" + first, "Liliel is a Character."],
        whole=whole,
    )
    assert calls == [("card_lookup", {"query": "liliel"})]
    assert len(backend.prompts) == 2
    assert _no_markup(text)
    assert text == (
        "Liliel is a Character." if whole else "Let me check.\nLiliel is a Character."
    )
    # What the model is shown of its own turn: its words and the one call that
    # ran, without the call that was not read.
    # (prompts[1] is the head, the question, the model's turn, the result.)
    own_turn = backend.prompts[1][2]["content"]
    assert own_turn.startswith("Let me check.\n<tool_call>")
    assert _LILIEL in own_turn and _KEAL not in own_turn


# ── A tool call in a message of its own (Inkling 2 Mini, 2026-11-25) ─────
# Kippa's expanded run asked six questions about cards the rules do not name.
# At effort none Inkling answered five of them with nothing, twice running;
# with its reasoning prefilled empty, all six with a line of intent ("I need
# to check the card") and no more. The raw streams, read afterwards, held the
# call every time it was made: in the model's native tool message, in the
# protocol's tags with no answer header (once with the '<' left off), or, with
# the answer message prefilled, in a second answer message after the first
# had closed. The fixtures below are those streams as the model wrote them.

_R = "<|message_model|>"
_E = "<|end_message|>"
_THOUGHT = f"<|content_thinking|>Need card lookup.{_E}"
_WONDERER = '{"name": "card_lookup", "params": {"query": "Arctechnic Wonderer"}}'
_INKLING_ANSWER = (
    f"<|content_thinking|>The card says so.{_E}"
    f"{_R}<|content_text|>It takes no damage.{_E}<|content_model_end_sampling|>"
)
_INKLING_CALLS = {
    "no header, the opener's '<' left off": f"{_R}tool_call>{_WONDERER}</tool_call>{_E}",
    "no header": f"{_R}<tool_call>{_WONDERER}</tool_call>{_E}",
    "no header, no closer": f"{_R}tool_call>{_WONDERER}{_E}",
    "native, our body": f"{_R}card_lookup<|content_invoke_tool_json|>{_WONDERER}{_E}",
    "native header, the tag's name": (
        f"{_R}tool_call<|content_invoke_tool_json|>{_WONDERER}{_E}"
    ),
    # Not seen, but what the model's template writes: the arguments alone.
    "native, arguments alone": (
        f"{_R}card_lookup<|content_invoke_tool_json|>"
        f'{{"query": "Arctechnic Wonderer"}}{_E}'
    ),
    # Seen: a second call after the first, with a thought between.
    "two calls, a thought between": (
        f"{_R}tool_call>{_WONDERER}</tool_call>{_E}{_R}<|content_thinking|>One "
        f"tool at a time.{_E}{_R}tool_call>{_WONDERER}</tool_call>{_E}"
    ),
}


@pytest.mark.parametrize("whole", [False, True])
@pytest.mark.parametrize("form", sorted(_INKLING_CALLS))
def test_a_call_in_a_message_of_its_own_runs_inkling(monkeypatch, whole, form):
    text, calls, backend = _run(
        monkeypatch,
        "inkling",
        [_THOUGHT + _INKLING_CALLS[form], _INKLING_ANSWER],
        whole=whole,
    )
    assert calls == [("card_lookup", {"query": "Arctechnic Wonderer"})]
    assert len(backend.prompts) == 2
    assert text == "It takes no damage."


@pytest.mark.parametrize("whole", [False, True])
def test_a_call_after_a_closed_answer_message_runs_inkling_off(monkeypatch, whole):
    """Thinking "off" prefills the answer's header, so the stream starts
    inside the answer: a line of intent, the message closed, and the call in
    a second answer message, which the single-turn seal used to leave unread."""
    from unittest.mock import patch

    off = schema_config(
        model=SimpleNamespace(
            family="inkling",
            thinking="off",
            thinking_available=True,
            thinking_mode="none",
        )
    )
    first = (
        f"I need to check that card first.{_E}"
        f"{_R}<|content_text|><tool_call>{_WONDERER}</tool_call>{_E}"
    )
    with patch("core.config.get_config", return_value=off):
        text, calls, backend = _run(
            monkeypatch,
            "inkling",
            [first, f"It takes no damage.{_E}<|content_model_end_sampling|>"],
            whole=whole,
            serving=off,
        )
    assert calls == [("card_lookup", {"query": "Arctechnic Wonderer"})]
    assert len(backend.prompts) == 2
    assert _no_markup(text)
    assert text == (
        "It takes no damage."
        if whole
        else "I need to check that card first.\nIt takes no damage."
    )


def test_the_words_before_a_call_never_change_as_the_stream_grows(monkeypatch):
    """The streaming loop sends what it has read and counts it: a rewrite
    may add to the content, never alter what came before the call."""
    import re

    cfg = schema_config(model=SimpleNamespace(family="inkling"))
    monkeypatch.setattr(inference, "config", cfg)
    for form in _INKLING_CALLS.values():
        stream = f"<|content_text|>Let me check.{_E}" + form
        seen = ""
        raw = ""
        for piece in re.findall(r"<[^<>]*>|[^<]{1,5}", stream):
            raw += piece
            content = inference._content_so_far(raw)
            before = content.split("<tool_call>")[0]
            assert before.startswith(seen.rstrip("\n")), (raw, content)
            seen = before
        assert seen == "Let me check.\n"
        assert parse_tool_call(inference._content_so_far(stream)).params == {
            "query": "Arctechnic Wonderer"
        }


def test_only_the_tool_loops_read_a_call_in_a_message_of_its_own(monkeypatch):
    """A plain completion runs no tool: there the message is left out of the
    content, as it always was, and no markup is shown in its place."""
    cfg = schema_config(model=SimpleNamespace(family="inkling"))
    monkeypatch.setattr(inference, "config", cfg)
    stream = _THOUGHT + _INKLING_CALLS["native, our body"]
    assert inference._strip_delimiter(stream) == ""
    assert has_tool_call(inference._strip_delimiter(stream, tool_calls=True))


def test_a_family_without_a_native_tool_message_is_not_rewritten():
    from formats.registry import get_renderer

    text = "<think>x</think>Let me look.\n<tool_call>" + _CALL + "</tool_call>"
    for family in ("chatml", "flint", "harmony", "qwen38"):
        assert get_renderer(family).tool_messages_as_text(text) == text
    # ... and an answer after the reasoning is left where it is for inkling.
    answer = _INKLING_ANSWER
    assert get_renderer("inkling").tool_messages_as_text(answer) == answer


@pytest.mark.parametrize("whole", [False, True])
def test_reasoning_between_the_answer_and_the_call_is_dropped_inkling(
    monkeypatch, whole
):
    """A line of intent, a thought, then the call in a message of its own
    (seen behind answers that were nothing but "I'll look up that card
    first.", 2026-11-25). The call is the answer's; the thought between is
    not the reader's."""
    first = (
        _THOUGHT
        + f"{_R}<|content_text|>I'll look up that card first.{_E}"
        + f"{_R}<|content_thinking|>Now the call.{_E}"
        + f"{_R}<|content_thinking|>One tool.{_E}"
        + _INKLING_CALLS["native, our body"]
    )
    text, calls, backend = _run(
        monkeypatch, "inkling", [first, _INKLING_ANSWER], whole=whole
    )
    assert calls == [("card_lookup", {"query": "Arctechnic Wonderer"})]
    assert len(backend.prompts) == 2
    assert "Now the call" not in text and _no_markup(text)
    assert text == (
        "It takes no damage."
        if whole
        else "I'll look up that card first.\nIt takes no damage."
    )


# ── A turn of many reasoning messages (Inkling, 2026-11-29) ──────────────
# With its reasoning prefilled empty, Inkling answered one question of a
# probe with reasoning message after reasoning message and no call. The join
# above was then one pattern, `end (?:\s* role think .*? end)* \s* opened`,
# and with no call to end on it tried every way of grouping the messages:
# twice the time for each message more. The server's one thread stood in that
# search for a quarter of an hour, with every other reader waiting behind it,
# until the server was killed. It is two plain searches now.

_HEADER = "<|content_text|>"
_THINK = "<|content_thinking|>"


def _joined_by_the_one_pattern(text):
    """The join as it was written until 2026-11-29: what the searches that
    took its place must still find."""
    import re

    opened = _R + _HEADER + "<tool_call>"
    seam = re.compile(
        re.escape(_E)
        + r"(?:\s*"
        + re.escape(_R + _THINK)
        + r".*?"
        + re.escape(_E)
        + r")*\s*"
        + re.escape(opened),
        re.DOTALL,
    )
    at = 0
    while True:
        m = seam.search(text, at)
        if m is None:
            return text
        if text.rfind(_HEADER, 0, m.start()) > text.rfind(_THINK, 0, m.start()):
            text = text[: m.start()] + "\n<tool_call>" + text[m.end() :]
            at = m.start()
        else:
            at = m.start() + len(_E)


def test_the_join_finds_what_the_one_pattern_found():
    import random

    from formats.registry import get_renderer

    inkling = get_renderer("inkling")
    rng = random.Random(20261129)
    pieces = [
        f"{_R}{_HEADER}I'll look that up.{_E}",
        f"{_R}{_HEADER}It takes no damage.{_E}",
        f"{_R}{_THINK}Need the card.{_E}",
        f"{_R}{_THINK}One tool.\nThen answer.{_E}",
        f"{_R}{_HEADER}<tool_call>{_WONDERER}</tool_call>{_E}",
        f"{_R}{_HEADER}<tool_call>{_WONDERER}",  # a call left open
        "\n",
        " \n\n",
    ]
    starts = ["", f"{_THINK}Need card lookup.{_E}", f"{_HEADER}Let me check.{_E}"]
    joined = 0
    for _ in range(4000):
        text = rng.choice(starts) + "".join(
            rng.choice(pieces) for _ in range(rng.randint(0, 8))
        )
        want = _joined_by_the_one_pattern(text)
        assert inkling.tool_messages_as_text(text) == want, text
        joined += want != text
    assert joined > 400  # the generator does write turns that are joined


def test_many_reasoning_messages_and_no_call_are_read_at_once():
    import time

    from formats.registry import get_renderer

    inkling = get_renderer("inkling")
    turn = f"{_HEADER}I'll check the card.{_E}" + "".join(
        f"{_R}{_THINK}Thought {n}: still deciding.{_E}\n" for n in range(400)
    )
    t0 = time.perf_counter()
    for cut in range(len(turn) - 2000, len(turn), 40):  # as a stream grows
        assert inkling.tool_messages_as_text(turn[:cut]) == turn[:cut]
    # ... and with a call at the end of them all it is the answer's.
    called = turn + f"{_R}{_HEADER}<tool_call>{_WONDERER}</tool_call>{_E}"
    assert inkling.tool_messages_as_text(called) == (
        f"{_HEADER}I'll check the card.\n<tool_call>{_WONDERER}</tool_call>{_E}"
    )
    # Thirty such messages took the one pattern minutes; these take
    # milliseconds, and the bound leaves room for a slow machine.
    assert time.perf_counter() - t0 < 5


def test_a_long_run_of_blanks_after_the_role_is_read_at_once():
    import time

    from formats.registry import get_renderer

    inkling = get_renderer("inkling")
    turn = f"{_THINK}Need card lookup.{_E}{_R}" + " \n" * 20000
    t0 = time.perf_counter()
    assert inkling.tool_messages_as_text(turn) == turn
    assert time.perf_counter() - t0 < 5
    # The native header still reads with blanks around the tool's name.
    native = f"{_R} \n card_lookup \n <|content_invoke_tool_json|>{_WONDERER}{_E}"
    assert inkling.tool_messages_as_text(native) == (
        f"{_R}{_HEADER}<tool_call>{_WONDERER}</tool_call>{_E}"
    )


def test_a_turn_of_reasoning_messages_ends_and_the_reader_has_its_words(monkeypatch):
    """The stream as the server met it: thinking "off", a line of intent,
    then reasoning messages to the end of the turn."""
    import time
    from unittest.mock import patch

    off = schema_config(
        model=SimpleNamespace(
            family="inkling",
            thinking="off",
            thinking_available=True,
            thinking_mode="none",
        )
    )
    turn = f"I'll check the card.{_E}" + "".join(
        f"{_R}{_THINK}Thought {n}: still deciding.{_E}" for n in range(120)
    )
    t0 = time.perf_counter()
    with patch("core.config.get_config", return_value=off):
        text, calls, backend = _run(monkeypatch, "inkling", [turn], serving=off)
    assert time.perf_counter() - t0 < 20
    assert calls == [] and len(backend.prompts) == 1
    assert text == "I'll check the card."


def test_a_placeholder_name_is_read_as_the_tool_its_parameters_fit():
    from tools.registry import Tool, get_registry

    # Parameter names of the probes' own: other tests register the real tools.
    registry = get_registry()
    one = {
        "type": "object",
        "properties": {"probe_cards": {}, "probe_fields": {}},
        "required": ["probe_cards"],
    }
    two = {
        "type": "object",
        "properties": {"probe_query": {}},
        "required": ["probe_query"],
    }
    both = {
        "type": "object",
        "properties": {"probe_cards": {}, "probe_query": {}},
        "required": [],
    }
    registry.register(Tool("probe_lookup", "", one, lambda p: ""))
    registry.register(Tool("probe_search", "", two, lambda p: ""))

    def name_of(name, params):
        import json

        body = json.dumps({"name": name, "params": params})
        return parse_tool_call(f"<tool_call>{body}</tool_call>").name

    try:
        assert name_of("tool_call", {"probe_cards": ["x"]}) == "probe_lookup"
        assert name_of("tool_name", {"probe_query": "x"}) == "probe_search"
        # Parameters that fit no tool, a name that is not a placeholder, or
        # no parameters at all: left as written, for the registry to refuse.
        assert name_of("tool_call", {"colour": "x"}) == "tool_call"
        assert name_of("card_find", {"probe_query": "x"}) == "card_find"
        assert name_of("tool_call", {}) == "tool_call"
        # ... and so are parameters that fit two tools.
        registry.register(Tool("probe_either", "", both, lambda p: ""))
        assert name_of("tool_call", {"probe_query": "x"}) == "tool_call"
    finally:
        for name in ("probe_lookup", "probe_search", "probe_either"):
            if registry.get(name) is not None:
                registry.unregister(name)


# ── A call left open and written past (Qwen 3.8 27B, 2026-11-25) ─────────
# The call, no closer, then the result the model expected, made up, and an
# answer built on it. Read to the end of the text, the body was the call plus
# all of that ("Extra data"); the call was dropped and the player was left
# with "Let me look up the details for you."

_MADE_UP = "\n\n\nBased on the search results, here are the dragon cards: Emberwing."


def test_a_call_written_past_is_read_and_what_follows_is_not_kept():
    text = "Let me look.\n<tool_call>" + _CALL + _MADE_UP
    call = parse_tool_call(text)
    assert (call.name, call.params) == ("card_lookup", {"query": "Liliel"})
    assert call.raw_match == "<tool_call>" + _CALL
    # Inside a fence, and after a line break, as models write it.
    fenced = "```\n<tool_call>\n" + _CALL + "\n```" + _MADE_UP
    assert parse_tool_call(fenced).params == {"query": "Liliel"}
    # What the body opens with must be a whole call that names a tool.
    assert parse_tool_call('<tool_call>{"query": "x"}\nand more') is None
    assert parse_tool_call("<tool_call>look it up\n" + _CALL) is None


@pytest.mark.parametrize("whole", [False, True])
def test_a_call_written_past_runs_and_the_made_up_result_reaches_nobody(
    monkeypatch, whole
):
    text, calls, backend = _run(
        monkeypatch,
        "chatml",
        ["Let me look.\n<tool_call>" + _CALL + _MADE_UP, "Liliel is a Character."],
        whole=whole,
    )
    assert calls == [("card_lookup", {"query": "Liliel"})]
    assert "Emberwing" not in text and _no_markup(text)
    assert text == (
        "Liliel is a Character." if whole else "Let me look.\nLiliel is a Character."
    )
    # ... nor the model itself, in the next round.
    own_turn = backend.prompts[1][2]["content"]
    assert own_turn == "Let me look.\n<tool_call>" + _CALL


# ── A call with no tags at all (Qwen 3.8 27B, 2026-11-25) ────────────────
# The whole answer was the call's JSON in a ```json fence: no <tool_call>, so
# no call, and the asker was shown the JSON.


@pytest.fixture
def probe_bare():
    from tools.registry import Tool, get_registry

    schema = {"type": "object", "properties": {"query": {}}, "required": ["query"]}
    get_registry().register(Tool("probe_bare", "", schema, lambda p: ""))
    yield '{"name": "probe_bare", "params": {"query": "Liliel"}}'
    get_registry().unregister("probe_bare")


def test_a_call_with_no_tags_is_put_inside_them(probe_bare):
    from tools.protocol import bare_call_as_tagged

    for text in (
        f"```json\n{probe_bare}\n```",
        f"```\n{probe_bare}\n```\n",
        probe_bare,
        f"\n{probe_bare}\n",
        f"```json\n{probe_bare}",  # the fence left open
    ):
        tagged = bare_call_as_tagged(text)
        call = parse_tool_call(tagged)
        assert (call.name, call.params) == ("probe_bare", {"query": "Liliel"}), text
        assert tagged[tagged.index("</tool_call>") :].strip() == "</tool_call>"
    # What a model wrote after it stays after it (and is never shown).
    past = bare_call_as_tagged(f"```json\n{probe_bare}\n```\nBased on the result")
    assert past.endswith("</tool_call>\nBased on the result")


def test_json_that_is_not_a_call_is_left_as_written(probe_bare):
    from tools.protocol import bare_call_as_tagged

    for text in (
        '```json\n{"dice": "D8"}\n```',  # no name
        '{"name": "no_such_tool", "params": {"query": "x"}}',  # not a tool
        '{"name": "probe_bare"}',  # no parameters: a mention, not a call
        f"The call would be:\n```json\n{probe_bare}\n```",  # not the first thing
        f"<tool_call>{probe_bare}</tool_call>",  # tagged already
    ):
        assert bare_call_as_tagged(text) == text


def test_a_tool_that_requires_nothing_is_called_by_its_name_alone(probe_bare):
    """{"name": "tool"} with no parameters is a mention for a tool that
    requires one (above). For a tool that requires none it is the call: a
    model asked a calculator for everything it has this way, and the asker
    was shown the JSON."""
    from tools.protocol import bare_call_as_tagged
    from tools.registry import Tool, get_registry

    schema = {"type": "object", "properties": {"motive": {}}, "required": []}
    get_registry().register(Tool("probe_all", "", schema, lambda p: ""))
    try:
        for text in (
            '```json\n{"name": "probe_all"}\n```',
            '{"name": "probe_all"}',
            '```json\n{"name": "probe_all", "params": {}}\n```',
        ):
            call = parse_tool_call(bare_call_as_tagged(text))
            assert (call.name, call.params) == ("probe_all", {}), text
        # Other keys beside the name: some JSON, not a call.
        other = '{"name": "probe_all", "note": "an example"}'
        assert bare_call_as_tagged(other) == other
    finally:
        get_registry().unregister("probe_all")


def test_parameters_written_as_a_bare_value_mean_the_one_required_parameter():
    """Qwen 3.8 27B, thinking off, 2026-11-28, twice in 75 answers: the whole
    answer was the call with the card's name AS its params, a list where the
    object belongs. It was no call, and the asker was shown the JSON."""
    from tools.protocol import bare_call_as_tagged
    from tools.registry import Tool, get_registry

    registry = get_registry()
    lookup = {
        "type": "object",
        "properties": {"cards": {}, "fields": {}},
        "required": ["cards"],
    }
    either = {"type": "object", "properties": {"a": {}, "b": {}}, "required": []}
    registry.register(Tool("probe_lookup", "", lookup, lambda p: ""))
    registry.register(Tool("probe_either", "", either, lambda p: ""))
    try:
        for text, value in (
            (
                '```json\n{"name": "probe_lookup", "params": ["A", "B"]}\n```',
                ["A", "B"],
            ),
            ('{"name": "probe_lookup", "params": "A"}', "A"),
            ('```json\n{"name": "probe_lookup", "arguments": ["A"]}\n```\n', ["A"]),
        ):
            tagged = bare_call_as_tagged(text)
            call = parse_tool_call(tagged)
            assert (call.name, call.params) == ("probe_lookup", {"cards": value}), text
            assert tagged[tagged.index("</tool_call>") :].strip() == "</tool_call>"
        # Inside the tags it is read the same way.
        tagged = '<tool_call>{"name": "probe_lookup", "params": ["A"]}</tool_call>'
        assert parse_tool_call(tagged).params == {"cards": ["A"]}
        # Which of two parameters is meant, when none is required, is a guess:
        # it is not made, and the JSON is left as some JSON.
        guess = '{"name": "probe_either", "params": ["A"]}'
        assert bare_call_as_tagged(guess) == guess
        assert parse_tool_call(f"<tool_call>{guess}</tool_call>").params == {}
        # Nothing given is still nothing: a mention, not a call.
        for empty in ("[]", '""', "null"):
            mention = '{"name": "probe_lookup", "params": %s}' % empty
            assert bare_call_as_tagged(mention) == mention
    finally:
        registry.unregister("probe_lookup")
        registry.unregister("probe_either")


def test_what_may_still_be_a_bare_call_is_held_back(probe_bare):
    from tools.protocol import may_open_bare_call

    whole = f"```json\n{probe_bare}"
    # Every prefix short of the whole object may still be one ...
    for n in range(1, len(whole)):
        assert may_open_bare_call(whole[:n]), whole[:n]
    for n in range(1, len(probe_bare)):
        assert may_open_bare_call(probe_bare[:n]), probe_bare[:n]
    # ... and none of these may.
    for text in (
        "",
        "Yes.",
        "```python\nprint(1)",
        '```json\n{"dice": "D8"',
        '{"name": "no_such',
        '{"name": "probe_bare", "params": {"query": "x"}} and so on ' * 20,
        "`keal_means_check` is the tool for that.",
    ):
        assert not may_open_bare_call(text), text


@pytest.mark.parametrize("whole", [False, True])
@pytest.mark.parametrize("fenced", [True, False])
def test_a_bare_call_runs_and_its_json_is_never_shown(
    monkeypatch, probe_bare, whole, fenced
):
    first = f"```json\n{probe_bare}\n```" if fenced else probe_bare
    text, calls, backend = _run(
        monkeypatch, "chatml", [first, "Liliel is a Character."], whole=whole
    )
    assert calls == [("probe_bare", {"query": "Liliel"})]
    assert len(backend.prompts) == 2
    assert text == "Liliel is a Character."


def test_an_answer_that_opens_with_other_json_is_shown_whole(monkeypatch, probe_bare):
    answer = '```json\n{"dice": "D8"}\n```\nThat is how a result looks.'
    text, calls, _ = _run(monkeypatch, "chatml", [answer])
    assert calls == [] and text == answer


# ── The JSON call format (tools.call_format: "json") ─────────────────────
# A call is the object as fenced JSON and nothing else, the form Ouroboros's
# own prompts ask for. It is then read wherever it starts a line: words a
# model puts before it are its own to say, and the JSON is never shown.


def _run_json(monkeypatch, generations, whole=False):
    """_run, under tools.call_format "json"."""
    return _run(monkeypatch, "chatml", generations, whole=whole, call_format="json")


@pytest.mark.parametrize("whole", [False, True])
def test_json_format_the_fenced_call_alone(monkeypatch, probe_bare, whole):
    text, calls, backend = _run_json(
        monkeypatch,
        [f"```json\n{probe_bare}\n```", "Liliel is a Character."],
        whole=whole,
    )
    assert calls == [("probe_bare", {"query": "Liliel"})]
    assert len(backend.prompts) == 2
    assert text == "Liliel is a Character."


@pytest.mark.parametrize("whole", [False, True])
def test_json_format_a_call_with_bare_value_params_runs_and_is_never_shown(
    monkeypatch, probe_bare, whole
):
    """The whole of two answers seen from Qwen 3.8 27B, 2026-11-28: the value
    given as the params themselves, once as the first thing written and once
    after a lookup's result."""
    bare = '```json\n{"name": "probe_bare", "params": ["Liliel"]}\n```'
    text, calls, backend = _run_json(
        monkeypatch,
        [f"```json\n{probe_bare}\n```", bare, "Liliel is a Character."],
        whole=whole,
    )
    assert calls == [
        ("probe_bare", {"query": "Liliel"}),
        ("probe_bare", {"query": ["Liliel"]}),
    ]
    assert len(backend.prompts) == 3
    assert text == "Liliel is a Character."


@pytest.mark.parametrize("whole", [False, True])
def test_json_format_a_call_by_name_alone_runs_and_is_never_shown(monkeypatch, whole):
    """The whole of an answer seen from Qwen 3.8 27B, 2026-11-26: the name of a
    tool that requires no parameter, in its fence, and no "params"."""
    from tools.registry import Tool, get_registry

    schema = {"type": "object", "properties": {"motive": {}}, "required": []}
    get_registry().register(Tool("probe_all", "", schema, lambda p: ""))
    try:
        text, calls, backend = _run_json(
            monkeypatch,
            ['```json\n{"name": "probe_all"}\n```', "Here are all nine."],
            whole=whole,
        )
    finally:
        get_registry().unregister("probe_all")
    assert calls == [("probe_all", {})]
    assert len(backend.prompts) == 2
    assert text == "Here are all nine."


@pytest.mark.parametrize("whole", [False, True])
def test_json_format_words_before_the_call_are_said_and_the_json_is_not(
    monkeypatch, probe_bare, whole
):
    text, calls, _ = _run_json(
        monkeypatch,
        [f"Let me look that up.\n```json\n{probe_bare}\n```", "She is a Character."],
        whole=whole,
    )
    assert calls == [("probe_bare", {"query": "Liliel"})]
    assert "probe_bare" not in text and "```" not in text
    assert text == (
        "She is a Character." if whole else "Let me look that up.\nShe is a Character."
    )


def test_json_format_a_pretty_printed_call_is_read(monkeypatch, probe_bare):
    pretty = '```json\n{\n  "name": "probe_bare",\n  "params": {\n    "query": "Liliel"\n  }\n}\n```'
    text, calls, _ = _run_json(monkeypatch, [pretty, "Liliel is a Character."])
    assert calls == [("probe_bare", {"query": "Liliel"})]
    assert text == "Liliel is a Character."


def test_json_format_still_reads_a_tagged_call(monkeypatch, probe_bare):
    text, calls, _ = _run_json(
        monkeypatch,
        [f"<tool_call>{probe_bare}</tool_call>", "Liliel is a Character."],
    )
    assert calls == [("probe_bare", {"query": "Liliel"})]
    assert text == "Liliel is a Character."


def test_json_format_other_json_in_an_answer_is_shown(monkeypatch, probe_bare):
    answer = 'A result looks like this:\n```json\n{"dice": "D8"}\n```\nThat is all.'
    text, calls, _ = _run_json(monkeypatch, [answer])
    assert calls == [] and text == answer


def test_markup_format_reads_a_bare_call_only_where_the_answer_opens(probe_bare):
    from tools.protocol import bare_call_as_tagged, bare_call_hold_from

    after_words = f"The call would be:\n```json\n{probe_bare}\n```"
    assert bare_call_as_tagged(after_words) == after_words
    assert "<tool_call>" in bare_call_as_tagged(after_words, anywhere=True)
    assert bare_call_as_tagged(after_words, anywhere=True).startswith(
        "The call would be:\n<tool_call>"
    )
    # What a streaming reader is shown meanwhile: the words, not the block.
    partial = f"The call would be:\n```json\n{probe_bare[:20]}"
    assert bare_call_hold_from(partial) == len(partial)
    assert bare_call_hold_from(partial, anywhere=True) == len("The call would be:\n")
    assert bare_call_hold_from("Plain words.\nMore words", anywhere=True) == len(
        "Plain words.\nMore words"
    )


def test_the_generic_instructions_in_either_format(probe_bare):
    from tools.protocol import format_tool_instructions

    markup = format_tool_instructions()
    assert '<tool_call>{"name": "tool_name"' in markup and "fenced" not in markup
    as_json = format_tool_instructions("json")
    assert "<tool_call>" not in as_json
    assert '```json\n{"name": "tool_name", "params": {"key": "value"}}\n```' in as_json
    assert as_json.rstrip().splitlines()[0] == "## Tool Use"
    assert "return ONLY the fenced JSON." in as_json
    # The tools themselves are described the same way in both.
    assert (
        markup.split("## Available Tools")[1] == as_json.split("## Available Tools")[1]
    )


def test_the_call_format_is_one_of_two():
    from core.config import ToolsConfig

    assert ToolsConfig().call_format == "markup"
    assert ToolsConfig(call_format="json").call_format == "json"
    with pytest.raises(ValueError, match="markup.*json"):
        ToolsConfig(call_format="xml")


# ── A call that cannot be read is never the answer (2026-11-28) ──────────
# Qwen 3.8 27B, thinking off, three answers in some hundred: the whole
# answer was a call with no tags that the reader could not take for one,
# and the asker was shown its JSON.


def test_an_object_opened_as_a_list_is_read_as_the_call_it_was_meant_to_be(
    probe_bare,
):
    """{"name": "card_lookup", "params": ["cards": ["Self Care"]}}: a list's
    bracket where the brace of the parameters belongs."""
    from tools.protocol import bare_call_as_tagged

    slip = '{"name": "probe_bare", "params": ["query": "Liliel"}}'
    for text in (f"```json\n{slip}\n```", slip, f"<tool_call>{slip}</tool_call>"):
        call = parse_tool_call(bare_call_as_tagged(text, anywhere=True))
        assert (call.name, call.params) == ("probe_bare", {"query": "Liliel"}), text
    # A list that is one stays one.
    listed = '<tool_call>{"name": "probe_bare", "params": ["Liliel"]}</tool_call>'
    assert parse_tool_call(listed).params == {"query": ["Liliel"]}


@pytest.fixture
def probe_cards():
    """A tool like card_lookup: cards required, fields optional."""
    from tools.registry import Tool, get_registry

    schema = {
        "type": "object",
        "properties": {"cards": {}, "fields": {}},
        "required": ["cards"],
    }
    get_registry().register(Tool("probe_cards", "", schema, lambda p: ""))
    yield
    get_registry().unregister("probe_cards")


def test_the_forms_gold_c011_wrote_are_read_as_the_calls_they_mean(probe_cards):
    """Qwen 3.8 27B on Kippa's gold C011, 2026-12-02: the lookup's parameters
    opened AND closed with a list's bracket (once with one to spare), the
    parameter's name as a list's first item, and a parameter written beside
    the parameters. Each is read as the call it was meant to be, and nothing
    of it is left for the reader."""
    from tools.protocol import bare_call_as_tagged

    card = "To Catch a Spirit"
    seen = {
        '{"name": "probe_cards", "params": ["cards": ["%s"]]}'
        % card: {"cards": [card]},
        '{"name": "probe_cards", "params": ["cards": ["%s"]]]}'
        % card: {"cards": [card]},
        '{"name": "probe_cards", "params": ["cards", "%s"]}' % card: {"cards": [card]},
        '{"name": "probe_cards", "params": ["%s"], "fields": ["game_effects"]}'
        % card: {"cards": [card], "fields": ["game_effects"]},
    }
    for slip, meant in seen.items():
        for text in (f"```json\n{slip}\n```", slip, f"<tool_call>{slip}</tool_call>"):
            tagged = bare_call_as_tagged(text, anywhere=True)
            call = parse_tool_call(tagged)
            assert call is not None, text
            assert (call.name, call.params) == ("probe_cards", meant), text
            after = tagged[tagged.index("</tool_call>") + len("</tool_call>") :]
            assert after.strip() == "", (text, after)
    # A parameter given in the parameters is not taken from beside them, and
    # a key the tool does not declare is left out.
    both = (
        '<tool_call>{"name": "probe_cards", "params": {"cards": ["A"], '
        '"fields": ["die"]}, "fields": ["history"], "mood": "x"}</tool_call>'
    )
    assert parse_tool_call(both).params == {"cards": ["A"], "fields": ["die"]}
    # A list whose first item is not the parameter's name stays as it is.
    two = '<tool_call>{"name": "probe_cards", "params": ["Ash Wolf", "Sticks"]}</tool_call>'
    assert parse_tool_call(two).params == {"cards": ["Ash Wolf", "Sticks"]}


def test_where_an_unreadable_call_without_tags_begins(probe_bare):
    from tools.protocol import unreadable_bare_call_from

    broken = '```json\n{"name": "probe_bare", "params": {"query": }\n```'
    assert unreadable_bare_call_from(broken) == 0
    assert unreadable_bare_call_from('{"name": "probe_bare"}') == 0
    after = "Let me check.\n" + broken
    assert unreadable_bare_call_from(after) == -1  # not the first thing
    assert unreadable_bare_call_from(after, anywhere=True) == len("Let me check.\n")
    for text in (
        "Yes.",
        f"```json\n{probe_bare}\n```",  # a call that reads
        'Here:\n```json\n{"dice": "D8"}\n```',  # other JSON
        "An answer.\n```",  # a fence of the model's own
        '{"name": "no_such_tool", "params": {"query": }',  # not a tool
        f"<tool_call>{probe_bare}",  # tagged: read elsewhere
    ):
        assert unreadable_bare_call_from(text, anywhere=True) == -1, text


@pytest.mark.parametrize("whole", [False, True])
@pytest.mark.parametrize("json_calls", [False, True])
def test_an_unreadable_call_without_tags_is_never_shown(
    monkeypatch, probe_bare, whole, json_calls
):
    broken = '```json\n{"name": "probe_bare", "params": {"query": }\n```'
    run = (
        _run_json
        if json_calls
        else (lambda m, g, whole=False: _run(m, "chatml", g, whole=whole))
    )
    text, calls, backend = run(monkeypatch, [broken], whole=whole)
    assert calls == [] and text == "" and len(backend.prompts) == 1
    # Under the JSON format a call may follow words, and the words are kept.
    if json_calls:
        text, calls, _ = run(monkeypatch, ["Let me check.\n" + broken], whole=whole)
        # (A stream has sent the words' line break by then, as before a call
        # it runs.)
        assert calls == [] and text.rstrip() == "Let me check."


@pytest.mark.parametrize("whole", [False, True])
def test_json_format_the_bracket_slip_runs_as_a_call(monkeypatch, probe_bare, whole):
    slip = '```json\n{"name": "probe_bare", "params": ["query": "Liliel"}}\n```'
    text, calls, backend = _run_json(
        monkeypatch, [slip, "Liliel is a Character."], whole=whole
    )
    assert calls == [("probe_bare", {"query": "Liliel"})]
    assert len(backend.prompts) == 2 and text == "Liliel is a Character."
