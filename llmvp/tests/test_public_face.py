"""The public face (app.public) offers three operations and nothing else.

A server anyone can reach must not carry the full schema: that one swaps and
unloads models, opens sessions, and lets a request choose its own budget,
grammar, static prefix and model. The public face leaves all of it out of the
schema, so these tests pin what is IN it and that the rest is refused when the
request is parsed, before a resolver runs.

Pinned:
  - the operations: health, completion, streamCompletion; no mutation type.
  - the request: `prompt` alone reaches the inference functions.
  - introspection is refused whatever graphql.introspection_enabled says.
  - a prompt over app.public_prompt_chars is refused before inference.
    (A document over app.public_query_tokens: test_graphql_limits.py.)
  - what fails inside is told to the caller in one fixed sentence; a prompt
    the model's window cannot hold is told it is too long.
  - an answer with nothing in it is asked for once more here, with a notice
    to a streaming caller meanwhile, and is one fixed sentence if still empty.
  - a stream the caller stops listening to is closed at once.
  - a streaming caller is told where the answer has got to while no text
    comes (a seat awaited, warming up, thinking, a tool's own words), at
    once, and the stream is read no further ahead than the caller.
  - each question and its answer leave ONE line in the log, a second try
    included, and the line does not hold the question.
  - app.public cannot be combined with app.openai_shim.
"""

from __future__ import annotations

import asyncio

import pytest

from strawberry.types.execution import PreExecutionError

import core.inference as inference
from api import public_face
from core.config import AppConfig
from core.inference import CompletionOutcome
from core.pair_times import PairTimes, pair_id, parse_line


async def _subscribe(schema, operation: str) -> list:
    """The results of a subscription, read the way strawberry's web socket
    handler reads them (graphql_transport_ws run_operation): a FIRST result
    that is a refusal ends it. The schema's own generator does not stop there
    (strawberry 0.314 goes on to execute a document that failed validation if
    it is read further), so reading on would test something no caller can
    reach."""
    source = await schema.subscribe(operation)
    if not hasattr(source, "__aiter__"):
        return [source]
    results = []
    try:
        async for result in source:
            results.append(result)
            if len(results) == 1 and isinstance(result, PreExecutionError):
                break
    finally:
        await source.aclose()
    return results


@pytest.fixture
def schema(installed_config):
    # Introspection ON in the config: the public face must refuse it anyway.
    installed_config.graphql.introspection_enabled = True
    return public_face.build_schema(installed_config.graphql)


@pytest.fixture
def calls(monkeypatch):
    """Stand-ins for the four inference functions; records what reached them.

    ``times`` is the server's own (the pair's log line, core/pair_times.py)
    and never the caller's to send: it is checked for what it is and left out
    of the record, which then holds what the CALLER had a say in."""
    seen: list[tuple[str, dict]] = []

    def run(name):
        async def fn(**kwargs):
            assert isinstance(kwargs.pop("times"), PairTimes)
            seen.append((name, kwargs))
            return CompletionOutcome(
                text=f"{name}: {kwargs['prompt']}", tokens_generated=3
            )

        return fn

    def stream(name):
        async def fn(**kwargs):
            assert isinstance(kwargs.pop("times"), PairTimes)
            seen.append((name, kwargs))
            yield ("a", False)
            yield ("b", False)
            yield ("", True)

        return fn

    monkeypatch.setattr(inference, "run_completion", run("run"))
    monkeypatch.setattr(inference, "run_tool_completion", run("run_tool"))
    monkeypatch.setattr(inference, "stream_completion", stream("stream"))
    monkeypatch.setattr(inference, "stream_tool_completion", stream("stream_tool"))
    return seen


# ── what is offered ───────────────────────────────────────────────────


def test_the_schema_holds_three_operations_and_no_mutation(schema):
    sdl = schema.as_str()
    query = sdl.split("type Query {")[1].split("}")[0]
    subscription = sdl.split("type Subscription {")[1].split("}")[0]
    assert sorted(
        line.split("(")[0].split(":")[0].strip() for line in query.strip().splitlines()
    ) == [
        "completion",
        "health",
    ]
    assert [
        line.split("(")[0].strip() for line in subscription.strip().splitlines()
    ] == ["streamCompletion"]
    assert "type Mutation" not in sdl
    # The request is a prompt and nothing else.
    request = sdl.split("input CompletionRequest {")[1].split("}")[0]
    assert request.strip() == "prompt: String!"


@pytest.mark.asyncio
async def test_the_site_s_query_is_answered_with_the_prompt_alone(schema, calls):
    result = await schema.execute(
        'query { completion(request: { prompt: "How do I win?" }, useTools: true)'
        " { text tokensGenerated } }"
    )
    assert result.errors is None
    assert result.data["completion"] == {
        "text": "run_tool: How do I win?",
        "tokensGenerated": 3,
    }
    assert calls == [("run_tool", {"prompt": "How do I win?"})]


@pytest.mark.asyncio
async def test_without_tools_the_plain_completion_runs(schema, calls):
    result = await schema.execute(
        'query { completion(request: { prompt: "p" }) { text } }'
    )
    assert result.errors is None
    assert calls == [("run", {"prompt": "p"})]


@pytest.mark.asyncio
async def test_the_site_s_subscription_streams_with_the_prompt_alone(schema, calls):
    results = await _subscribe(
        schema,
        'subscription { streamCompletion(request: { prompt: "q" }, useTools: true)'
        " { text isComplete } }",
    )
    chunks = [r.data["streamCompletion"] for r in results]
    assert chunks == [
        {"text": "a", "isComplete": False},
        {"text": "b", "isComplete": False},
        {"text": "", "isComplete": True},
    ]
    assert calls == [("stream_tool", {"prompt": "q"})]


@pytest.mark.asyncio
async def test_health_carries_the_fields_the_launcher_waits_on(schema, monkeypatch):
    monkeypatch.setattr(
        inference,
        "get_health_status",
        lambda: {
            "status": "ok",
            "pool_size": 6,
            "available_instances": 5,
            "in_flight": 1,
        },
    )
    # Every field the public health carries.
    result = await schema.execute(
        "{ health { status poolSize availableInstances inFlight } }"
    )
    assert result.errors is None
    assert result.data["health"] == {
        "status": "ok",
        "poolSize": 6,
        "availableInstances": 5,
        "inFlight": 1,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["activeInstances", "jitEnabled"])
async def test_health_refuses_the_fields_that_never_varied(schema, field):
    """activeInstances (always 1) and jitEnabled (always false) are not in
    the schema: a client that still names one is refused by validation."""
    result = await schema.execute(f"{{ health {{ status {field} }} }}")
    assert result.data is None
    refusal = f"Cannot query field '{field}' on type 'HealthStatus'."
    assert any(e.message.startswith(refusal) for e in result.errors or ())


# ── what is refused, before anything runs ─────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "operation",
    [
        # the full schema's operations
        'mutation { swapModel(name: "x") { ok } }',
        'mutation { unloadModel(name: "x") { ok } }',
        'mutation { loadModel(name: "x") { ok } }',
        "mutation { refreshContext { ok } }",
        "mutation { startSession { sessionId } }",
        'mutation { createCompletion(request: { prompt: "p" }) { text } }',
        'query { rawCompletion(request: { prompt: "p" }) { text } }',
        "query { models { name } }",
        "query { tools { name } }",
        'query { toolResult(name: "card_lookup", params: "{}") { result } }',
        'query { tokenCount(texts: ["a"]) { counts } }',
        "query { thinking { text } }",
        "subscription { capacity { poolSize } }",
        # the full request's fields
        'query { completion(request: { prompt: "p", maxTokens: 100000 }) { text } }',
        'query { completion(request: { prompt: "p", temperature: 2.0 }) { text } }',
        'query { completion(request: { prompt: "p", model: "boss-opus" }) { text } }',
        'query { completion(request: { prompt: "p", grammar: "root ::= [a]" }) { text } }',
        'query { completion(request: { prompt: "p", staticPrefix: "s" }) { text } }',
        'subscription { streamCompletion(request: { prompt: "p", maxTokens: 9 }) { text } }',
        # the full response's fields
        'query { completion(request: { prompt: "p" }) { text flowKey } }',
        # introspection
        "query { __schema { types { name } } }",
        'query { __type(name: "Query") { fields { name } } }',
    ],
)
async def test_everything_else_is_refused_before_inference(schema, calls, operation):
    if operation.startswith("subscription"):
        results = await _subscribe(schema, operation)
        assert len(results) == 1 and isinstance(
            results[0], PreExecutionError
        ), operation
        errors = results[0].errors
    else:
        errors = (await schema.execute(operation)).errors
    assert errors, operation
    assert calls == [], operation


@pytest.mark.asyncio
async def test_a_prompt_over_the_limit_is_refused_before_inference(
    schema, calls, installed_config
):
    installed_config.app.public_prompt_chars = 10
    result = await schema.execute(
        'query { completion(request: { prompt: "12345678901" }) { text } }'
    )
    assert [e.message for e in result.errors] == [
        "The prompt is longer than 10 characters."
    ]
    assert calls == []

    results = await _subscribe(
        schema,
        'subscription { streamCompletion(request: { prompt: "12345678901" }) { text } }',
    )
    assert [e.message for r in results for e in (r.errors or [])] == [
        "The prompt is longer than 10 characters."
    ]
    assert calls == []

    # At the limit it is read.
    result = await schema.execute(
        'query { completion(request: { prompt: "1234567890" }) { text } }'
    )
    assert result.errors is None


# ── what a caller is told when it goes wrong inside ───────────────────


@pytest.mark.asyncio
async def test_an_inner_failure_is_told_in_one_fixed_sentence(schema, monkeypatch):
    async def broken(**kwargs):
        raise RuntimeError("/Users/someone/models/secret.gguf: seat 4 on fire")

    async def broken_stream(**kwargs):
        yield ("a", False)
        raise RuntimeError("/Users/someone/models/secret.gguf: seat 4 on fire")

    monkeypatch.setattr(inference, "run_completion", broken)
    monkeypatch.setattr(inference, "stream_completion", broken_stream)

    result = await schema.execute(
        'query { completion(request: { prompt: "p" }) { text } }'
    )
    assert [e.message for e in result.errors] == [public_face.COULD_NOT_ANSWER]

    results = await _subscribe(
        schema, 'subscription { streamCompletion(request: { prompt: "p" }) { text } }'
    )
    assert results[0].data == {"streamCompletion": {"text": "a"}}
    assert [e.message for r in results for e in (r.errors or [])] == [
        public_face.COULD_NOT_ANSWER
    ]


@pytest.mark.asyncio
async def test_a_prompt_too_large_for_the_window_is_told_it_is_too_long(
    schema, monkeypatch, caplog
):
    """The engine refuses a prompt its window cannot hold (PromptTooLarge,
    OVERSIZE). A second try cannot fit it either, so the caller is told it
    is too long, not to try again, and the log holds no traceback: it is the
    caller's prompt that was refused, not the server that failed."""
    import logging

    from core.errors import PromptTooLarge

    def too_large():
        return PromptTooLarge(
            "Combined prompt length (60000) exceeds the model's per-stream "
            "context limit of 57344 tokens.",
            scope="stream",
            prompt_tokens=60000,
            limit=57344,
        )

    async def run(**kwargs):
        raise too_large()

    async def stream(**kwargs):
        # as a tool round may: the refusal as the cause of another error
        raise RuntimeError("the tool round could not go on") from too_large()
        yield  # pragma: no cover — makes this a generator

    monkeypatch.setattr(inference, "run_completion", run)
    monkeypatch.setattr(inference, "stream_completion", stream)
    with caplog.at_level(logging.DEBUG):
        result = await schema.execute(
            'query { completion(request: { prompt: "p" }) { text } }'
        )
        results = await _subscribe(
            schema,
            'subscription { streamCompletion(request: { prompt: "p" }) { text } }',
        )
    assert "too long" in public_face.TOO_LONG
    assert [e.message for e in result.errors] == [public_face.TOO_LONG]
    assert [e.message for r in results for e in (r.errors or [])] == [
        public_face.TOO_LONG
    ]
    assert all(r.exc_info is None for r in caplog.records)


@pytest.mark.asyncio
async def test_a_refusal_is_one_line_in_the_log_and_no_traceback(schema, calls, caplog):
    import logging

    with caplog.at_level(logging.DEBUG):
        await schema.execute('mutation { swapModel(name: "x") { ok } }')
        await schema.execute(
            'query { completion(request: { prompt: "p", model: "m" }) { text } }'
        )
    assert [r.levelname for r in caplog.records] == ["INFO", "INFO"]
    assert all(r.exc_info is None for r in caplog.records)


# ── an answer with nothing in it ──────────────────────────────────────

_STREAM = (
    'subscription { streamCompletion(request: { prompt: "p" }) '
    "{ text isComplete notice } }"
)


def _chunks(results):
    assert all(r.errors is None for r in results), results
    return [r.data["streamCompletion"] for r in results]


def _scripted_stream(monkeypatch, *tries):
    """Each try is a list of (text, is_complete) chunks; returns the list
    that records each try as it starts and as it is closed."""
    seen: list = []
    left = [list(t) for t in tries]

    async def fn(**kwargs):
        chunks = left.pop(0)
        seen.append("started")
        try:
            for chunk in chunks:
                yield chunk
        finally:
            seen.append("closed")

    monkeypatch.setattr(inference, "stream_completion", fn)
    return seen


@pytest.mark.asyncio
async def test_an_empty_streamed_answer_is_asked_for_again_with_a_notice(
    schema, monkeypatch
):
    seen = _scripted_stream(
        monkeypatch,
        [("", True)],
        [("It moves ", False), ("1.", False), ("", True)],
    )
    chunks = _chunks(await _subscribe(schema, _STREAM))
    assert chunks == [
        # The empty answer's completion is NOT sent; this is, in its place.
        {"text": "", "isComplete": False, "notice": public_face.TAKING_LONGER},
        {"text": "It moves ", "isComplete": False, "notice": ""},
        {"text": "1.", "isComplete": False, "notice": ""},
        {"text": "", "isComplete": True, "notice": ""},
    ]
    # The first try was closed before the second began.
    assert seen == ["started", "closed", "started", "closed"]


@pytest.mark.asyncio
async def test_white_space_alone_is_an_empty_answer(schema, monkeypatch):
    _scripted_stream(
        monkeypatch, [("\n", False), (" ", True)], [("Yes.", False), ("", True)]
    )
    chunks = _chunks(await _subscribe(schema, _STREAM))
    assert [c["notice"] for c in chunks if c["notice"]] == [public_face.TAKING_LONGER]
    assert "".join(c["text"] for c in chunks).strip() == "Yes."
    assert chunks[-1]["isComplete"] is True


@pytest.mark.asyncio
async def test_two_empty_tries_end_in_one_fixed_sentence(schema, monkeypatch):
    seen = _scripted_stream(monkeypatch, [("", True)], [("", True)])
    chunks = _chunks(await _subscribe(schema, _STREAM))
    assert chunks == [
        {"text": "", "isComplete": False, "notice": public_face.TAKING_LONGER},
        {"text": public_face.NO_ANSWER, "isComplete": True, "notice": ""},
    ]
    assert seen.count("started") == public_face.EMPTY_TRIES == 2


@pytest.mark.asyncio
async def test_an_answer_with_text_is_never_asked_for_twice(schema, calls):
    chunks = _chunks(await _subscribe(schema, _STREAM))
    assert [c["text"] for c in chunks] == ["a", "b", ""]
    assert all(c["notice"] == "" for c in chunks)
    assert [name for name, _ in calls] == ["stream"]


_PACED = (
    'subscription { streamCompletion(request: { prompt: "p" }) '
    "{ text isComplete tokens tokensPerSecond } }"
)


@pytest.mark.asyncio
async def test_the_last_chunk_carries_the_pace_for_a_caller_that_asks(
    schema, monkeypatch
):
    """The site shows how fast an answer was written when its player has
    turned that on: the pair's tokens over its time spent writing, each
    generation from its first token, as the log line has them."""

    async def model(**kwargs):
        times = kwargs["times"]
        yield ("It moves ", False)
        times.generation(120, 4.0)  # a round that called a tool
        yield ("1.", False)
        times.generation(30, 2.0)
        yield ("", True)

    monkeypatch.setattr(inference, "stream_completion", model)
    chunks = _chunks(await _subscribe(schema, _PACED))
    assert [(c["tokens"], c["tokensPerSecond"]) for c in chunks] == [
        (None, None),
        (None, None),
        (150, 25.0),
    ]


@pytest.mark.asyncio
async def test_the_pace_counts_both_tries_and_is_left_out_when_nothing_was_counted(
    schema, monkeypatch
):
    async def empty(**kwargs):
        kwargs["times"].generation(300, 10.0)
        yield ("", True)

    monkeypatch.setattr(inference, "stream_completion", empty)
    chunks = _chunks(await _subscribe(schema, _PACED))
    assert chunks[-1]["text"] == public_face.NO_ANSWER
    assert (chunks[-1]["tokens"], chunks[-1]["tokensPerSecond"]) == (600, 30.0)

    _scripted_stream(monkeypatch, [("Yes.", False), ("", True)])
    chunks = _chunks(await _subscribe(schema, _PACED))
    assert (chunks[-1]["tokens"], chunks[-1]["tokensPerSecond"]) == (None, None)


@pytest.mark.asyncio
async def test_a_caller_that_does_not_ask_for_the_notice_is_served_as_before(
    schema, monkeypatch
):
    """The site as it was written: `{ text isComplete }`. The notice chunk
    reaches it as an empty piece of text, and the answer after it."""
    _scripted_stream(monkeypatch, [("", True)], [("Yes.", False), ("", True)])
    results = await _subscribe(
        schema,
        'subscription { streamCompletion(request: { prompt: "p" }) '
        "{ text isComplete } }",
    )
    assert _chunks(results) == [
        {"text": "", "isComplete": False},
        {"text": "Yes.", "isComplete": False},
        {"text": "", "isComplete": True},
    ]


@pytest.mark.asyncio
async def test_a_failure_in_the_second_try_is_the_one_fixed_sentence(
    schema, monkeypatch
):
    tries = []

    async def fn(**kwargs):
        tries.append(1)
        if len(tries) == 2:
            raise RuntimeError("seat 4 on fire")
        yield ("", True)

    monkeypatch.setattr(inference, "stream_completion", fn)
    results = await _subscribe(schema, _STREAM)
    assert results[0].data["streamCompletion"]["notice"] == public_face.TAKING_LONGER
    assert [e.message for r in results for e in (r.errors or [])] == [
        public_face.COULD_NOT_ANSWER
    ]


@pytest.mark.asyncio
async def test_an_empty_whole_answer_is_asked_for_again(schema, monkeypatch):
    texts = ["", "It moves 1."]
    asked = []

    async def run(**kwargs):
        asked.append(kwargs)
        return CompletionOutcome(text=texts.pop(0), tokens_generated=4)

    monkeypatch.setattr(inference, "run_completion", run)
    result = await schema.execute(
        'query { completion(request: { prompt: "p" }) { text tokensGenerated } }'
    )
    assert result.errors is None
    assert result.data["completion"] == {"text": "It moves 1.", "tokensGenerated": 4}
    assert len(asked) == 2

    # Empty twice: the fixed sentence, and no third try.
    texts[:] = ["", " ", "never asked for"]
    asked.clear()
    result = await schema.execute(
        'query { completion(request: { prompt: "p" }) { text } }'
    )
    assert result.data["completion"]["text"] == public_face.NO_ANSWER
    assert len(asked) == 2


# ── the line a question and its answer leave in the log ──────────────


def _pair_lines(caplog) -> list:
    return [f for f in map(parse_line, caplog.messages) if f]


@pytest.mark.asyncio
async def test_a_question_asked_twice_leaves_one_line_for_the_pair(
    schema, monkeypatch, caplog
):
    caplog.set_level("INFO", logger="llm-mvp")
    _scripted_stream(monkeypatch, [("", True)], [("Yes.", False), ("", True)])
    _chunks(await _subscribe(schema, _STREAM))
    (line,) = _pair_lines(caplog)
    assert line["id"] == pair_id("p") and line["mode"] == "public stream"
    assert line["outcome"] == "answered" and line["tries"] == 2
    assert line["first_text"] is not None


@pytest.mark.asyncio
async def test_the_line_is_written_before_the_last_chunk_is_handed_over(
    installed_config, monkeypatch, caplog
):
    """A caller that has its answer need not come back for more: its line
    must not wait on it."""
    caplog.set_level("INFO", logger="llm-mvp")
    _scripted_stream(monkeypatch, [("Yes.", False), ("", True)])
    resolver = public_face.Subscription().stream_completion(
        request=public_face.PublicRequest(prompt="p")
    )
    assert (await resolver.__anext__()).text == "Yes."
    assert _pair_lines(caplog) == []
    assert (await resolver.__anext__()).is_complete
    # ... and the generator is left where it is, never closed.
    assert [line["outcome"] for line in _pair_lines(caplog)] == ["answered"]


@pytest.mark.asyncio
async def test_the_line_tells_an_empty_a_failed_and_a_left_pair_apart(
    schema, installed_config, monkeypatch, caplog
):
    caplog.set_level("INFO", logger="llm-mvp")
    _scripted_stream(monkeypatch, [("", True)], [(" ", True)])
    _chunks(await _subscribe(schema, _STREAM))

    async def broken(**kwargs):
        raise RuntimeError("seat 4 on fire")
        yield  # pragma: no cover

    monkeypatch.setattr(inference, "stream_completion", broken)
    await _subscribe(schema, _STREAM)

    _scripted_stream(monkeypatch, [("x", False), ("y", False), ("", True)])
    resolver = public_face.Subscription().stream_completion(
        request=public_face.PublicRequest(prompt="p")
    )
    await resolver.__anext__()
    await resolver.aclose()

    lines = _pair_lines(caplog)
    assert [line["outcome"] for line in lines] == ["empty", "failed", "asker left"]
    assert lines[0]["tries"] == 2 and lines[0]["first_text"] is None


@pytest.mark.asyncio
async def test_a_whole_answer_leaves_one_line_and_not_the_question(
    schema, monkeypatch, caplog
):
    caplog.set_level("INFO", logger="llm-mvp")
    texts = ["", "It moves 1."]

    async def run(**kwargs):
        return CompletionOutcome(text=texts.pop(0), tokens_generated=4)

    monkeypatch.setattr(inference, "run_completion", run)
    question = "Where does the Frost Otter live?"
    result = await schema.execute(
        "query { completion(request: { prompt: %s }) { text } }" % f'"{question}"'
    )
    assert result.errors is None
    (line,) = _pair_lines(caplog)
    assert line["mode"] == "public" and line["tries"] == 2
    assert line["outcome"] == "answered" and line["id"] == pair_id(question)
    assert not any("Otter" in m for m in caplog.messages if "Chat pair" in m)


# ── a caller that stops listening ─────────────────────────────────────


@pytest.mark.asyncio
async def test_a_stream_no_longer_listened_to_is_closed_at_once(
    installed_config, monkeypatch
):
    """The resolver's generator is closed by the server when a caller sends
    `complete` mid-answer. The inference stream beneath it must be closed in
    that same step: left to be finalized later, its seat is given back late
    and out of order (the tool loop's lost seat, 2026-11-21)."""
    closed = []

    async def endless(**kwargs):
        try:
            while True:
                yield ("x", False)
        finally:
            closed.append(True)

    monkeypatch.setattr(inference, "stream_completion", endless)

    resolver = public_face.Subscription().stream_completion(
        request=public_face.PublicRequest(prompt="p")
    )
    assert (await resolver.__anext__()).text == "x"
    assert closed == []
    await resolver.aclose()
    assert closed == [True]


# ── where the answer has got to, while no text comes ─────────────────


def _staged_stream(monkeypatch, *script):
    """A stream that reaches the stages and yields the pieces in ``script``
    in order: ("stage", name, detail) or (text, is_complete)."""

    async def fn(**kwargs):
        times = kwargs["times"]
        for step in script:
            if step[0] == "stage":
                if step[1] == "seated":
                    times.seat_taken(object(), 0.0)
                else:
                    times.stage(step[1], **step[2])
                continue
            yield step

    monkeypatch.setattr(inference, "stream_completion", fn)


def _said(chunks):
    """The chunks as the asker sees them: notices and text, in order."""
    return [("notice", c["notice"]) if c["notice"] else c["text"] for c in chunks]


@pytest.mark.asyncio
async def test_a_wait_for_a_seat_and_the_thinking_are_told(schema, monkeypatch):
    _staged_stream(
        monkeypatch,
        ("stage", "asking", {"outlook": "full"}),
        ("stage", "seated"),
        ("It moves ", False),
        ("1.", False),
        ("", True),
    )
    chunks = _chunks(await _subscribe(schema, _STREAM))
    assert _said(chunks) == [
        ("notice", public_face.WAITING),
        ("notice", public_face.THINKING),
        "It moves ",
        "1.",
        "",
    ]
    assert all(c["text"] == "" for c in chunks if c["notice"])


@pytest.mark.asyncio
async def test_a_free_seat_goes_straight_to_thinking_and_warming_is_told(
    schema, monkeypatch
):
    _staged_stream(
        monkeypatch,
        ("stage", "asking", {"outlook": None}),
        ("stage", "seated"),
        ("Yes.", False),
        ("", True),
    )
    chunks = _chunks(await _subscribe(schema, _STREAM))
    assert _said(chunks)[:2] == [("notice", public_face.THINKING), "Yes."]

    _staged_stream(
        monkeypatch,
        ("stage", "asking", {"outlook": "warming"}),
        ("stage", "seated"),
        ("Yes.", False),
        ("", True),
    )
    chunks = _chunks(await _subscribe(schema, _STREAM))
    assert _said(chunks)[:2] == [
        ("notice", public_face.WARMING),
        ("notice", public_face.THINKING),
    ]


@pytest.mark.asyncio
async def test_a_tool_says_what_it_does_even_after_text_has_come(schema, monkeypatch):
    _staged_stream(
        monkeypatch,
        ("stage", "asking", {"outlook": None}),
        ("stage", "seated"),
        ("Let me check. ", False),
        ("stage", "tool", {"tool": "card_lookup", "notice": "Looking up Raven..."}),
        # a seat that is not kept is taken again for the next round: the
        # tool's words stand, not "Thinking..."
        ("stage", "asking", {"outlook": None}),
        ("stage", "seated"),
        ("stage", "tool", {"tool": "card_lookup", "notice": "Looking up Raven..."}),
        ("stage", "tool", {"tool": "mystery", "notice": ""}),
        ("The Raven flies 3.", False),
        ("", True),
    )
    chunks = _chunks(await _subscribe(schema, _STREAM))
    assert _said(chunks) == [
        ("notice", public_face.THINKING),
        "Let me check. ",
        ("notice", "Looking up Raven..."),  # once: the same is not said twice
        ("notice", public_face.LOOKING),  # a tool with no words of its own
        "The Raven flies 3.",
        "",
    ]


@pytest.mark.asyncio
async def test_the_second_try_keeps_its_taking_longer_notice(schema, monkeypatch):
    tries = []

    async def fn(**kwargs):
        tries.append(1)
        kwargs["times"].seat_taken(object(), 0.0)
        if len(tries) == 1:
            yield ("", True)
            return
        yield ("Yes.", False)
        yield ("", True)

    monkeypatch.setattr(inference, "stream_completion", fn)
    chunks = _chunks(await _subscribe(schema, _STREAM))
    assert _said(chunks) == [
        ("notice", public_face.THINKING),
        ("notice", public_face.TAKING_LONGER),
        "Yes.",
        "",
    ]


@pytest.mark.asyncio
async def test_a_stage_reached_while_the_stream_is_silent_is_told_at_once(
    installed_config, monkeypatch
):
    """The point of it all: the model thinks for a long time before its first
    text, and the asker hears of it while it does, not after."""
    go_on = asyncio.Event()

    async def fn(**kwargs):
        kwargs["times"].seat_taken(object(), 0.0)
        await go_on.wait()  # thinking, with nothing to show
        yield ("Yes.", False)
        yield ("", True)

    monkeypatch.setattr(inference, "stream_completion", fn)
    resolver = public_face.Subscription().stream_completion(
        request=public_face.PublicRequest(prompt="p")
    )
    first = await asyncio.wait_for(resolver.__anext__(), timeout=2)
    assert first.notice == public_face.THINKING and not go_on.is_set()
    go_on.set()
    assert (await resolver.__anext__()).text == "Yes."
    assert (await resolver.__anext__()).is_complete
    await resolver.aclose()


@pytest.mark.asyncio
async def test_an_asker_who_leaves_while_the_model_is_silent_closes_the_stream(
    installed_config, monkeypatch
):
    closed = []
    never = asyncio.Event()

    async def fn(**kwargs):
        try:
            kwargs["times"].seat_taken(object(), 0.0)
            await never.wait()
            yield ("never", False)
        finally:
            closed.append(True)

    monkeypatch.setattr(inference, "stream_completion", fn)
    resolver = public_face.Subscription().stream_completion(
        request=public_face.PublicRequest(prompt="p")
    )
    assert (await resolver.__anext__()).notice == public_face.THINKING
    await resolver.aclose()
    assert closed == [True]
    assert [t for t in asyncio.all_tasks() if t is not asyncio.current_task()] == []


@pytest.mark.asyncio
async def test_the_stream_is_read_no_further_than_the_asker_has_come(
    installed_config, monkeypatch
):
    made = []

    async def fn(**kwargs):
        for piece in ("a", "b", "c"):
            made.append(piece)
            yield (piece, False)
        yield ("", True)

    monkeypatch.setattr(inference, "stream_completion", fn)
    resolver = public_face.Subscription().stream_completion(
        request=public_face.PublicRequest(prompt="p")
    )
    assert (await resolver.__anext__()).text == "a"
    await asyncio.sleep(0.05)  # time for a reader that runs ahead to do so
    assert made == ["a"]
    assert (await resolver.__anext__()).text == "b"
    await resolver.aclose()


# ── the switch ────────────────────────────────────────────────────────


def test_public_and_the_openai_shim_cannot_be_combined():
    base = {"host": "0.0.0.0", "port": 1, "log_level": "info"}
    assert AppConfig(**base).public is False
    assert AppConfig(**base, public=True).public is True
    with pytest.raises(ValueError, match="cannot both be true"):
        AppConfig(**base, public=True, openai_shim=True)


def test_the_public_limits_must_each_be_at_least_one():
    base = {"host": "0.0.0.0", "port": 1, "log_level": "info"}
    assert AppConfig(**base).public_query_tokens == 200
    assert AppConfig(**base, public_query_tokens=1).public_query_tokens == 1
    for field in ("public_prompt_chars", "public_query_tokens"):
        with pytest.raises(ValueError, match=rf"app\.{field} must be at least 1"):
            AppConfig(**base, **{field: 0})


# ── a try the engine gave up on (2026-12-04) ──────────────────────────


@pytest.mark.asyncio
async def test_a_try_the_engine_gave_up_on_is_asked_again_with_a_notice(
    schema, monkeypatch
):
    from inference.batched_engine import RetriableEngineError

    seen = []
    tries = ["give up", [("Yes.", False), ("", True)]]

    async def fn(**kwargs):
        t = tries.pop(0)
        seen.append("started")
        try:
            if t == "give up":
                raise RetriableEngineError(
                    "seq 15 KV ends at 39010, stream starts at 64: the seat "
                    "disagreed with the cache; retry lands on a clean seat"
                )
            for chunk in t:
                yield chunk
        finally:
            seen.append("closed")

    monkeypatch.setattr(inference, "stream_completion", fn)
    chunks = _chunks(await _subscribe(schema, _STREAM))
    assert chunks[0] == {
        "text": "",
        "isComplete": False,
        "notice": public_face.TAKING_LONGER,
    }
    assert "".join(c["text"] for c in chunks) == "Yes."
    assert chunks[-1]["isComplete"] is True
    assert seen == ["started", "closed", "started", "closed"]


@pytest.mark.asyncio
async def test_after_text_an_engine_give_up_is_the_one_fixed_sentence(
    schema, monkeypatch
):
    from inference.batched_engine import RetriableEngineError

    tries = []

    async def fn(**kwargs):
        tries.append(1)
        yield ("Half an ans", False)
        raise RetriableEngineError("the seat disagreed with the cache")

    monkeypatch.setattr(inference, "stream_completion", fn)
    results = await _subscribe(schema, _STREAM)
    assert [e.message for r in results for e in (r.errors or [])] == [
        public_face.COULD_NOT_ANSWER
    ]
    assert len(tries) == 1  # text was sent: never asked again


@pytest.mark.asyncio
async def test_twice_given_up_is_the_one_fixed_sentence(schema, monkeypatch):
    from inference.batched_engine import RetriableEngineError

    tries = []

    async def fn(**kwargs):
        tries.append(1)
        raise RetriableEngineError("the seat disagreed with the cache")
        yield ("", True)  # pragma: no cover — makes this a generator

    monkeypatch.setattr(inference, "stream_completion", fn)
    results = await _subscribe(schema, _STREAM)
    assert [e.message for r in results for e in (r.errors or [])] == [
        public_face.COULD_NOT_ANSWER
    ]
    assert len(tries) == public_face.EMPTY_TRIES


@pytest.mark.asyncio
async def test_a_whole_answer_the_engine_gave_up_on_is_asked_again(schema, monkeypatch):
    from inference.batched_engine import RetriableEngineError

    asked = []

    async def run(**kwargs):
        asked.append(1)
        if len(asked) == 1:
            raise RetriableEngineError("the seat disagreed with the cache")
        return CompletionOutcome(text="It moves 1.", tokens_generated=4)

    monkeypatch.setattr(inference, "run_completion", run)
    result = await schema.execute(
        'query { completion(request: { prompt: "p" }) { text tokensGenerated } }'
    )
    assert result.errors is None
    assert result.data["completion"] == {"text": "It moves 1.", "tokensGenerated": 4}
    assert len(asked) == 2
