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
  MODEL_NOT_LOADED  the request names a model this server does not serve now
                    (not loaded since the server started, or a secondary that
                    stopped with the server while the request was in flight:
                    ModelStopped); a client may load it (loadModel) and retry
  MODEL_UNLOADED    the request names a model a deliberate unloadModel took down
                    in this process (in flight then, or since), and no loadModel
                    has named it since (ModelUnloaded; ``model`` names it): it
                    stays unloaded, and a client must not load it back on its
                    own (2026-12-21)
  SESSION_GONE      the request names a session this server does not hold
  IMAGE_REFUSED     the server refused an image of the request
  LEAN_REFUSED      the request states a routing lean this server does not serve
                    (core/routing_lean.py); the same request can only fail again
"""

from __future__ import annotations

from typing import Any

BUSY = "BUSY"
OVERSIZE = "OVERSIZE"
DEGENERATE = "DEGENERATE"
RETRIABLE = "RETRIABLE"
MODEL_NOT_LOADED = "MODEL_NOT_LOADED"
MODEL_UNLOADED = "MODEL_UNLOADED"
SESSION_GONE = "SESSION_GONE"
IMAGE_REFUSED = "IMAGE_REFUSED"
LEAN_REFUSED = "LEAN_REFUSED"

CODES = (
    BUSY,
    OVERSIZE,
    DEGENERATE,
    RETRIABLE,
    MODEL_NOT_LOADED,
    MODEL_UNLOADED,
    SESSION_GONE,
    IMAGE_REFUSED,
    LEAN_REFUSED,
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
    """A deliberate unloadModel took this request's model down in this
    process, while the request was in flight or before it came, and no
    loadModel has named it since (core/resident_models.py, _Registry.unloaded).
    Code MODEL_UNLOADED, not MODEL_NOT_LOADED: the OCR recognizer reads that
    one as "cold after a restart" and loads the model back, which undid the
    unload (operator, 2026-12-21). (Until 2026-12-21 the work in flight was
    RETRIABLE "engine shut down", and a retry could only fail.)"""

    code = MODEL_UNLOADED

    def __init__(self, model: str) -> None:
        super().__init__(
            f"model {model!r} was unloaded (unloadModel) and stays unloaded until "
            "a loadModel names it",
            model=model,
        )


class ModelStopped(CodedError, RuntimeError):
    """A hot secondary's engine stopped under this request for a reason other
    than unloadModel: the server stopping (resident_models.shutdown_all). The
    model is cold after the restart, so a client may load it back:
    MODEL_NOT_LOADED."""

    code = MODEL_NOT_LOADED

    def __init__(self, model: str) -> None:
        super().__init__(
            f"model {model!r} stopped serving while this request was in flight "
            "(the server is stopping); it is not served now",
            model=model,
        )


class SessionGone(CodedError, ValueError):
    """The request names a session this server does not hold."""

    code = SESSION_GONE


class LeanRefused(CodedError, ValueError):
    """The request states a routing lean this server does not serve
    (core/routing_lean.py RoutingLean.resolve)."""

    code = LEAN_REFUSED
