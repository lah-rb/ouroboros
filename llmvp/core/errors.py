"""The refusals a client branches on, each with a machine-readable code.

A GraphQL error carries ``extensions`` beside its ``message``: graphql-core copies
the ``extensions`` dict of the exception a resolver raised into the error it sends.
Every refusal below therefore reaches the client as

    {"message": "<written for people>", "extensions": {"code": "<CODE>", ...}}

and a client decides on ``extensions.code`` (and the numbers beside it), never on
the message, which stays free to change. The agent's ``FailureKind``
(agent/effects/protocol.py) names its members after these codes, and the host
tools read them through tools/pdf_extract/llmvp_wire.py.

The codes and what travels with them:

  BUSY              every seat stayed taken for the backend timeout
  OVERSIZE          the prompt cannot be served at this size; ``scope`` says
                    against what, ``prompt_tokens`` the prompt's measured size,
                    ``limit`` the bound it met (see PromptTooLarge)
  DEGENERATE        a guard aborted the generation as degenerate; ``reason`` is
                    the guard's verdict, ``tokens_generated`` what it produced
  RETRIABLE         the server could not serve the request now (an engine stall,
                    eviction or rebuild, a model swap, a server not yet up); the
                    same request may succeed on a retry
  MODEL_NOT_LOADED  the request names a model this server does not serve now,
                    or one unloaded while the request was in flight
                    (ModelUnloaded; ``model`` names it): a retry cannot reach
                    it until something loads it again
  SESSION_GONE      the request names a session this server does not hold
  IMAGE_REFUSED     the server refused an image of the request
"""

from __future__ import annotations

from typing import Any

BUSY = "BUSY"
OVERSIZE = "OVERSIZE"
DEGENERATE = "DEGENERATE"
RETRIABLE = "RETRIABLE"
MODEL_NOT_LOADED = "MODEL_NOT_LOADED"
SESSION_GONE = "SESSION_GONE"
IMAGE_REFUSED = "IMAGE_REFUSED"

CODES = (
    BUSY,
    OVERSIZE,
    DEGENERATE,
    RETRIABLE,
    MODEL_NOT_LOADED,
    SESSION_GONE,
    IMAGE_REFUSED,
)


class CodedError(Exception):
    """Base of every refusal that carries a code. A subclass sets ``code``; the
    keyword arguments of the constructor are the numbers sent beside it."""

    code: str = ""

    def __init__(self, *args: object, **data: Any) -> None:
        super().__init__(*args)
        self.data = data

    @property
    def extensions(self) -> dict:
        """What graphql-core sends as the error's ``extensions``."""
        return {"code": self.code, **self.data}


class SeatBusy(CodedError, RuntimeError):
    """No seat came free within the backend timeout."""

    code = BUSY


class PromptTooLarge(CodedError, ValueError):
    """The prompt cannot be served at its size.

    ``scope`` names the bound:
      "room"    it fits the per-stream window but leaves too little to generate
      "stream"  it exceeds the per-stream context limit
      "window"  with what the seat already holds it exceeds the seat's window
      "pool"    with the minimum generation it exceeds the KV pool even with every
                evictable stream gone; ``min_generation`` and ``pinned`` (the
                cells resident and pinned seats hold) come with it
    """

    code = OVERSIZE

    def __init__(
        self, message: str, *, scope: str, prompt_tokens: int, limit: int, **more: Any
    ) -> None:
        super().__init__(
            message,
            scope=scope,
            prompt_tokens=int(prompt_tokens),
            limit=int(limit),
            **more,
        )


class RetryShortly(CodedError, RuntimeError):
    """The server cannot serve the request now; a retry may."""

    code = RETRIABLE


class ModelNotServed(CodedError, KeyError):
    """The request names a model no configuration of this server knows."""

    code = MODEL_NOT_LOADED


class ModelUnloaded(CodedError, RuntimeError):
    """The model this request runs on was unloaded while it was in flight (a
    hot secondary's unloadModel, or the server stopping): its engine answers
    the work it still holds with this. Until 2026-12-21 it was RETRIABLE
    ("engine shut down"), and the retry could only fail: the model was gone,
    and the next request naming it got MODEL_NOT_LOADED (rig, 2026-12-21: a
    page in flight on ovis when it was unloaded)."""

    code = MODEL_NOT_LOADED

    def __init__(self, model: str) -> None:
        super().__init__(
            f"model {model!r} was unloaded while this request was in flight; "
            "it is not served now (loadModel serves it again)",
            model=model,
        )


class SessionGone(CodedError, ValueError):
    """The request names a session this server does not hold."""

    code = SESSION_GONE
