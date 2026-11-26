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
  - introspection: off, whatever graphql.introspection_enabled says.
  - errors: what goes wrong inside is logged here and told to the caller in
    one fixed sentence.
  - an answer with nothing in it: asked for once more HERE, so that a caller
    never has to. A model can spend its whole budget reasoning and write
    nothing; the site used to see the empty answer and ask again itself.
    While the second try runs, a streaming caller is sent a NOTICE (a field
    of its own on the chunk, not part of the answer's text) that this is
    taking longer; if the second try is empty too, the answer is one fixed
    sentence saying so.
  - the log: one line for each question and its answer, with how long it
    waited for a seat, when its first token and its first text came, how
    fast it was written and how many seats were busy (core/pair_times.py).
    The line is for the pair, so a second try is counted into the same line.

The GraphQL names (HealthStatus, CompletionRequest, CompletionResponse,
CompletionChunk) and the six health fields are those the first LLMvp server
offered, which is what its callers were written against.
"""

import logging
from typing import AsyncGenerator

import strawberry
from strawberry.extensions import (
    DisableIntrospection,
    MaxAliasesLimiter,
    MaxTokensLimiter,
    QueryDepthLimiter,
)

from core import inference
from core.config import get_config
from core.pair_times import PairTimes

log = logging.getLogger("llm-mvp")

# The one thing a caller is told when the server could not answer.
COULD_NOT_ANSWER = "The server could not answer just now. Please try again."
# How many times a question is put to the model before an empty answer is
# accepted as its answer.
EMPTY_TRIES = 2
# What the answer is when every try came back with nothing.
NO_ANSWER = (
    "Sorry, I couldn't come up with an answer that time. Please try asking again."
)
# What a streaming caller is told, beside the answer, when a try came back
# with nothing and the question is being asked again.
TAKING_LONGER = "This is taking longer than expected. Still working on it."


class PublicError(Exception):
    """An error whose message is written for the caller."""


@strawberry.type(name="HealthStatus")
class PublicHealth:
    """Whether the server is ready, and how busy it is."""

    status: str
    pool_size: int
    available_instances: int
    active_instances: int
    in_flight: int
    jit_enabled: bool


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
    # Word from the server about the answer, never part of it (TAKING_LONGER).
    # Empty on every other chunk. A caller that does not ask for the field
    # sees such a chunk as an empty piece of text.
    notice: str = ""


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
            active_instances=status.get("active_instances", status["pool_size"]),
            in_flight=status.get("in_flight", 0),
            jit_enabled=status.get("jit_enabled", False),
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
                outcome = await graphql_api._run_retiring_on_disconnect(
                    info, lambda: run(prompt=prompt, times=times)
                )
                if outcome.text.strip():
                    times.text()
                    break
                log.info("🌐 empty answer (try %d of %d)", attempt, EMPTY_TRIES)
            times.log()
        except Exception:
            times.log("failed")
            log.exception("🌐 public completion failed")
            raise PublicError(COULD_NOT_ANSWER) from None
        finally:
            times.log("asker left")  # written already unless the caller went
        budget = inference.resolve_max_tokens(None)
        return PublicCompletion(
            text=outcome.text if outcome.text.strip() else NO_ANSWER,
            tokens_generated=outcome.tokens_generated,
            truncated=(
                outcome.tokens_generated >= budget
                or getattr(outcome, "truncated_by_engine", False)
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
        try:
            for attempt in range(1, EMPTY_TRIES + 1):
                times.tries = attempt
                stream = stream_fn(prompt=prompt, times=times)
                said = False  # this try has sent the caller some text
                try:
                    async for text, is_complete in stream:
                        if text.strip():
                            said = True
                            times.text()
                        if is_complete and not said:
                            break  # an answer with nothing in it is not sent
                        if is_complete:
                            # The pair's line, BEFORE the last chunk: a caller
                            # that has its answer need not come back for more.
                            times.log()
                        yield PublicChunk(text=text, is_complete=is_complete)
                        if is_complete:
                            return
                except Exception:
                    times.log("failed")
                    log.exception("🌐 public stream failed")
                    raise PublicError(COULD_NOT_ANSWER) from None
                finally:
                    # A caller may stop listening mid-answer (the site does
                    # after two minutes). Close the stream here, so that its
                    # seat is given back now and in order, not whenever the
                    # abandoned generator happens to be finalized.
                    await stream.aclose()
                if said:
                    # text was sent and the stream ended without its last chunk
                    times.log()
                    return
                log.info("🌐 empty answer (try %d of %d)", attempt, EMPTY_TRIES)
                if attempt < EMPTY_TRIES:
                    yield PublicChunk(text="", is_complete=False, notice=TAKING_LONGER)
            times.log()  # every try came back with nothing
            yield PublicChunk(text=NO_ANSWER, is_complete=True)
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


def build_schema(limits) -> strawberry.Schema:
    """The public schema. ``limits`` is config.graphql; its
    introspection_enabled is not consulted."""
    return PublicSchema(
        query=Query,
        subscription=Subscription,
        extensions=[
            QueryDepthLimiter(max_depth=limits.max_query_depth),
            MaxTokensLimiter(max_token_count=limits.max_tokens),
            MaxAliasesLimiter(max_alias_count=limits.max_aliases),
            DisableIntrospection(),
        ],
    )
