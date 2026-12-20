#!/usr/bin/env python3
"""
The public face (app.public: true)

What the server offers when it stands on the open internet, where anyone can
reach it: a health check, a completion and a streamed completion. Each of the
two completions takes a prompt and nothing else.

Why it exists. The full schema (api/graphql_api.py) is written for callers the
operator trusts: it swaps, loads and unloads models, opens sessions, reads
images from disk, and a request there may choose its own token budget,
grammar, static prefix and model, a remote one included. None of that may be
within a stranger's reach. Rather than guard each of those operations, the
public face leaves them out of the schema, so a request for one is refused
when it is parsed, before any of it runs.

What is fixed for a public caller:
  - the operations: health, completion, streamCompletion. No mutations.
  - the request: `prompt` alone. Token budget and temperature are the
    config's defaults (generation.max_tokens_default, temperature_default).
  - the prompt's length: app.public_prompt_chars, checked before a token is
    read.
  - the query's length: app.public_query_tokens GraphQL tokens, counted
    while the document is parsed, so that a longer one is refused before it
    is validated (validation's cost grows with the square of a document's
    fields). Refused as a pre-execution error, never raised, over HTTP and
    the web socket alike (_QueryTokens).
  - introspection: off, whatever graphql.introspection_enabled says.
  - errors: what goes wrong inside is logged here and told to the caller in
    one fixed sentence. A prompt the model's window cannot hold is not
    something going wrong inside: the caller is told it is too long
    (TOO_LONG), not to try again.
  - an answer with nothing in it: asked for once more HERE, so that a caller
    never has to. A model can spend its whole budget reasoning and write
    nothing; the site used to see the empty answer and ask again itself.
    While the second try runs, a streaming caller is sent a NOTICE (a field
    of its own on the chunk, not part of the answer's text) that this is
    taking longer; if the second try is empty too, the answer is one fixed
    sentence saying so.
  - a try the engine gave up on before any text was sent (a seat that
    disagreed with the cache: the engine fails that stream alone and puts
    the seat right): asked again HERE as well, with the same notice. Until
    2026-12-04 the caller was told the server could not answer, though the
    engine's own error said a retry would land on a clean seat.
  - the wait: a streaming caller is not left in silence while nothing of the
    answer can be shown. It is sent a notice at each stage the pair reaches
    with no text to show for it (core/pair_times.py, the stages): waiting for
    a seat, warming up, thinking, and what a tool is doing while it runs
    ("Looking up Hilbert...", the tool's own words, tools/registry.py). A
    notice stands until text comes or the next notice replaces it, so the
    same one is not sent twice in a row.
  - the log: one line for each question and its answer, with how long it
    waited for a seat, when its first token and its first text came, how
    fast it was written and how many seats were busy (core/pair_times.py).
    The line is for the pair, so a second try is counted into the same line.
  - the pace: the last chunk carries the line's tokens and tokens a second,
    for a caller that asks for them (the site shows them when its player
    has turned that on).

The GraphQL names (HealthStatus, CompletionRequest, CompletionResponse,
CompletionChunk) and the six health fields are those the first LLMvp server
offered, which is what its callers were written against.
"""

import asyncio
import logging
from typing import Any, AsyncGenerator, Iterator, Optional, Tuple

import strawberry
from graphql import GraphQLError, parse
from strawberry.extensions import (
    DisableIntrospection,
    MaxAliasesLimiter,
    QueryDepthLimiter,
    SchemaExtension,
)

from core import inference
from core.config import get_config
from core.errors import PromptTooLarge
from core.pair_times import PairTimes

log = logging.getLogger("llm-mvp")

# The one thing a caller is told when the server could not answer.
COULD_NOT_ANSWER = "The server could not answer just now. Please try again."
# What a caller is told when the model's window cannot hold its prompt
# (PromptTooLarge): another try would not fit it either.
TOO_LONG = "The prompt is too long to answer. Please send a shorter one."
# How many times a question is put to the model before an empty answer is
# accepted as its answer. A try the engine gave up on before any text was
# sent counts as one of them.
EMPTY_TRIES = 2
# What the answer is when every try came back with nothing.
NO_ANSWER = (
    "Sorry, I couldn't come up with an answer that time. Please try asking again."
)
# What a streaming caller is told, beside the answer, when a try came back
# with nothing and the question is being asked again.
TAKING_LONGER = "This is taking longer than expected. Still working on it."
# What a streaming caller is told at the stages that pass with no text
# (_Notices). A tool says for itself what it is doing (Tool.notice); LOOKING
# is for one that does not.
WAITING = "Waiting for a seat..."
WARMING = "Warming up..."
THINKING = "Thinking..."
LOOKING = "Looking something up..."


class PublicError(Exception):
    """An error whose message is written for the caller."""


def _raised(exc: BaseException, kind: type) -> Optional[BaseException]:
    """``exc`` when it is a ``kind``, else the ``kind`` it was raised from or
    while handling; None when there is none."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, kind):
            return exc
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return None


def _engine_gave_up(exc: BaseException) -> bool:
    """Whether the engine failed this try in a way that a new try fixes (its
    RetriableEngineError, raised as itself or as the cause of another)."""
    from inference.batched_engine import RetriableEngineError

    return _raised(exc, RetriableEngineError) is not None


def _failed(exc: BaseException, what: str) -> PublicError:
    """What the caller is told of a try that raised ``exc``, logged here: the
    prompt is too long (PromptTooLarge: one line, the engine's numbers), or
    the server could not answer (with the traceback)."""
    refusal = _raised(exc, PromptTooLarge)
    if refusal is not None:
        log.info("🌐 the prompt is too long: %s", refusal)
        return PublicError(TOO_LONG)
    log.error("🌐 %s failed", what, exc_info=exc)
    return PublicError(COULD_NOT_ANSWER)


@strawberry.type(name="HealthStatus")
class PublicHealth:
    """Whether the server is ready, and how busy it is."""

    status: str
    pool_size: int
    available_instances: int
    in_flight: int


@strawberry.input(name="CompletionRequest")
class PublicRequest:
    """A question. Nothing else can be asked for."""

    prompt: str


@strawberry.type(name="CompletionResponse")
class PublicCompletion:
    """A whole answer."""

    text: str
    tokens_generated: int
    finished: bool = True
    truncated: bool = False


@strawberry.type(name="CompletionChunk")
class PublicChunk:
    """A piece of an answer as it is written."""

    text: str
    is_complete: bool
    # Word from the server about the answer, never part of it: where it has
    # got to while no text comes (WAITING, THINKING, a tool's own words), or
    # TAKING_LONGER. A chunk with a notice has no text; every other chunk has
    # an empty notice. A caller that does not ask for the field sees such a
    # chunk as an empty piece of text.
    notice: str = ""
    # How the answer was written, on its last chunk only (None on every
    # other): the tokens the model wrote for it, its reasoning and every
    # round of a tool loop included, and those tokens over the time spent
    # writing them, each generation counted from its first token (the pace
    # of the pair's log line, core/pair_times.py). A caller that does not
    # ask for the fields never sees them.
    tokens: Optional[int] = None
    tokens_per_second: Optional[float] = None


def _pace(times: PairTimes) -> dict:
    """The last chunk's tokens and tokens a second (PublicChunk), or nothing
    when no generation was counted."""
    if times.writing <= 0:
        return {}
    return {"tokens": times.tokens, "tokens_per_second": round(times.speed, 1)}


class _Notices:
    """What one streaming caller is told of the pair's stages (see the top
    of core/pair_times.py), one answer at a time. A notice stands until text
    comes or another replaces it: the same one is not said twice in a row."""

    def __init__(self) -> None:
        self.last = ""  # the notice standing, "" once text has come

    def text_came(self) -> None:
        self.last = ""

    def say(self, notice: str) -> str:
        """``notice``, or "" when it is the one standing already."""
        if not notice or notice == self.last:
            return ""
        self.last = notice
        return notice

    def at(self, stage: str, detail: dict) -> str:
        """The notice for ``stage``, or "" when it calls for none."""
        if stage == "asking":
            outlook = detail.get("outlook")
            if outlook == "warming":
                return self.say(WARMING)
            if outlook == "full":
                return self.say(WAITING)
            return ""  # a seat is free: "seated" follows at once
        if stage == "seated":
            # Thinking, unless what stands says more: what a tool is doing
            # (a seat not kept is taken again for the round that reads the
            # result) or that the question is being asked again.
            if self.last in ("", WAITING, WARMING):
                return self.say(THINKING)
            return ""
        if stage == "tool":
            return self.say(detail.get("notice") or LOOKING)
        return ""


async def _pieces_and_stages(
    stream: AsyncGenerator[Tuple[str, bool], None], times: PairTimes
) -> AsyncGenerator[Tuple[str, Any, Any], None]:
    """``stream``'s pieces as ("text", text, is_complete), and the stages the
    pair reaches meanwhile as ("stage", name, detail).

    A stage is mostly reached while the stream is silent (waiting for a
    seat, thinking, a tool running), so the stream is read in a task of its
    own and both are handed on as they come. The task reads a piece only when
    the caller is back for more, as a caller reading the stream itself would:
    the stream is never further ahead of the caller than that. When this
    generator is closed, the task is cancelled and waited for; the stream
    itself is the caller's to close."""
    queue: asyncio.Queue = asyncio.Queue()
    wanted = asyncio.Event()  # the caller is back for more

    def heard(name: str, /, **detail: Any) -> None:
        queue.put_nowait(("stage", name, detail))

    async def read() -> None:
        try:
            async for text, is_complete in stream:
                wanted.clear()
                queue.put_nowait(("text", text, is_complete))
                await wanted.wait()
        except Exception as exc:  # noqa: BLE001 — handed on to the caller
            queue.put_nowait(("error", exc, None))
        else:
            queue.put_nowait(("end", None, None))

    times.listen(heard)
    reader = asyncio.create_task(read())
    try:
        while True:
            wanted.set()
            kind, first, second = await queue.get()
            if kind == "end":
                return
            if kind == "error":
                raise first
            yield kind, first, second
    finally:
        times.listen(None)
        if not reader.done():
            reader.cancel()
        # Waited for, so that the stream is not running when its owner
        # closes it; asyncio.wait never raises what the task raised.
        await asyncio.wait({reader})


def _prompt(request: PublicRequest) -> str:
    """The request's prompt, refused when it is longer than a public caller
    may send."""
    limit = get_config().app.public_prompt_chars
    if len(request.prompt) > limit:
        raise PublicError(f"The prompt is longer than {limit:,} characters.")
    return request.prompt


@strawberry.type
class Query:
    """The public queries."""

    @strawberry.field
    def health(self) -> PublicHealth:
        """Health check. The launcher's --backend waits on these fields."""
        status = inference.get_health_status()
        return PublicHealth(
            status=status["status"],
            pool_size=status["pool_size"],
            available_instances=status["available_instances"],
            in_flight=status.get("in_flight", 0),
        )

    @strawberry.field
    async def completion(
        self,
        request: PublicRequest,
        use_tools: bool = False,
        # Injected by strawberry (a BARE annotation, as in graphql_api.py);
        # None when a test calls this directly.
        info: strawberry.Info = None,
    ) -> PublicCompletion:
        """A whole answer to one prompt."""
        # Imported here, not above: graphql_api imports this module while it
        # is itself being imported.
        from . import graphql_api

        prompt = _prompt(request)
        run = inference.run_tool_completion if use_tools else inference.run_completion
        times = PairTimes(prompt, "public")
        try:
            for attempt in range(1, EMPTY_TRIES + 1):
                times.tries = attempt
                try:
                    outcome = await graphql_api._run_retiring_on_disconnect(
                        info, lambda: run(prompt=prompt, times=times)
                    )
                except Exception as exc:
                    if attempt < EMPTY_TRIES and _engine_gave_up(exc):
                        log.warning(
                            "🌐 the engine gave up on try %d of %d (%s): asking again",
                            attempt,
                            EMPTY_TRIES,
                            exc,
                        )
                        continue
                    raise
                if outcome.text.strip():
                    times.text()
                    break
                log.info("🌐 empty answer (try %d of %d)", attempt, EMPTY_TRIES)
            times.log()
        except Exception as exc:
            times.log("failed")
            raise _failed(exc, "public completion") from None
        finally:
            times.log("asker left")  # written already unless the caller went
        return PublicCompletion(
            text=outcome.text if outcome.text.strip() else NO_ANSWER,
            tokens_generated=outcome.tokens_generated,
            truncated=inference.is_truncated(
                outcome.tokens_generated,
                inference.resolve_max_tokens(None),
                outcome.end_reason,
            ),
        )


@strawberry.type
class Subscription:
    """The public subscription."""

    @strawberry.subscription
    async def stream_completion(
        self,
        request: PublicRequest,
        use_tools: bool = False,
    ) -> AsyncGenerator[PublicChunk, None]:
        """An answer to one prompt, piece by piece."""
        prompt = _prompt(request)
        stream_fn = (
            inference.stream_tool_completion
            if use_tools
            else inference.stream_completion
        )
        times = PairTimes(prompt, "public stream")
        notices = _Notices()
        try:
            for attempt in range(1, EMPTY_TRIES + 1):
                times.tries = attempt
                stream = stream_fn(prompt=prompt, times=times)
                pieces = _pieces_and_stages(stream, times)
                said = False  # this try has sent the caller some text
                again = False  # the engine gave up on this try: ask again
                try:
                    async for kind, first, second in pieces:
                        if kind == "stage":
                            notice = notices.at(first, second)
                            if notice:
                                yield PublicChunk(
                                    text="", is_complete=False, notice=notice
                                )
                            continue
                        text, is_complete = first, second
                        if text.strip():
                            said = True
                            times.text()
                            notices.text_came()
                        if is_complete and not said:
                            break  # an answer with nothing in it is not sent
                        if is_complete:
                            # The pair's line, BEFORE the last chunk: a caller
                            # that has its answer need not come back for more.
                            times.log()
                            yield PublicChunk(
                                text=text, is_complete=True, **_pace(times)
                            )
                            return
                        yield PublicChunk(text=text, is_complete=False)
                except Exception as exc:
                    if not said and attempt < EMPTY_TRIES and _engine_gave_up(exc):
                        log.warning(
                            "🌐 the engine gave up on try %d of %d before any "
                            "text (%s): asking again",
                            attempt,
                            EMPTY_TRIES,
                            exc,
                        )
                        again = True
                    else:
                        times.log("failed")
                        raise _failed(exc, "public stream") from None
                finally:
                    # A caller may stop listening mid-answer (the site does
                    # after two minutes). Close the stream here, so that its
                    # seat is given back now and in order, not whenever the
                    # abandoned generator happens to be finalized. Its reader
                    # first: the stream must not be running when it is closed.
                    await pieces.aclose()
                    await stream.aclose()
                if again:
                    notices.say(TAKING_LONGER)
                    yield PublicChunk(text="", is_complete=False, notice=TAKING_LONGER)
                    continue
                if said:
                    # text was sent and the stream ended without its last chunk
                    times.log()
                    return
                log.info("🌐 empty answer (try %d of %d)", attempt, EMPTY_TRIES)
                if attempt < EMPTY_TRIES:
                    notices.say(TAKING_LONGER)
                    yield PublicChunk(text="", is_complete=False, notice=TAKING_LONGER)
            times.log()  # every try came back with nothing
            yield PublicChunk(text=NO_ANSWER, is_complete=True, **_pace(times))
        finally:
            times.log("asker left")  # written already unless the caller went


class PublicSchema(strawberry.Schema):
    """The public schema, with a quieter log.

    strawberry logs every error of a request at ERROR with a traceback and
    the query's text. On a server anyone can reach, most errors are a
    stranger's request being refused, which is this face working: one line
    each, so that they cannot bury what does go wrong. What fails INSIDE is
    logged where it is caught, with its traceback (log.exception above)."""

    def process_errors(self, errors, execution_context=None) -> None:
        for error in errors:
            log.info("🌐 refused: %s", str(error.message)[:200])


class _QueryTokens(SchemaExtension):
    """app.public_query_tokens: a document of more GraphQL tokens than that
    is refused before it is validated.

    strawberry 0.314's async path (HTTP and the web socket both) parses a
    document without its parse options, so its MaxTokensLimiter never bit
    (graphql.max_tokens, removed 2026-12-20). Here the document is parsed
    with graphql-core's own token limit, which stops reading at the first
    token past it. A refusal is RECORDED as the request's pre-execution
    error, not raised: strawberry then parses the document itself (in time
    linear in its length), skips validation and answers with the error. A
    refusal raised from this hook reached a web socket caller as a bare
    `complete`, with a traceback in the log.

    Given to the schema as a class, so that each request has an instance of
    its own: strawberry shares an instance between requests."""

    def on_parse(self) -> Iterator[None]:
        context = self.execution_context
        if context.graphql_document is None and context.query:
            try:
                context.graphql_document = parse(
                    context.query, max_tokens=get_config().app.public_query_tokens
                )
            except GraphQLError as error:
                context.pre_execution_errors = [error]
        yield


def build_schema(limits) -> strawberry.Schema:
    """The public schema. ``limits`` is config.graphql: its depth and alias
    limits; its introspection_enabled is not consulted. The document's length
    is app.public_query_tokens, read at each request (_QueryTokens)."""
    return PublicSchema(
        query=Query,
        subscription=Subscription,
        extensions=[
            QueryDepthLimiter(max_depth=limits.max_query_depth),
            MaxAliasesLimiter(max_alias_count=limits.max_aliases),
            DisableIntrospection(),
            _QueryTokens,
        ],
    )
