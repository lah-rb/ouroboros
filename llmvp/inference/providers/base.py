"""Shared provider types: the completion result and the error taxonomy."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional


class RemoteProviderError(RuntimeError):
    """A remote provider call failed (process error, HTTP error, timeout,
    unparseable response). Message carries the provider's own diagnostics;
    callers surface it as a normal inference error (clients retry)."""


@dataclass
class RemoteCompletion:
    """One remote chat/completion result, normalized across providers.

    Token counts feed the SAME trace fields local inference uses, so
    mission token accounting stays comparable across arms/models. Counts
    are 0 when a provider doesn't report them.

    ``effort_point``: the point on the effort line the call was SERVED at
    (the resolved point's ``at``, as a local response reports it); None when
    no setting was sent (nothing requested and no ``default_effort``, an
    openai_compat entry with ``reasoning_efforts: []``, or a server that
    refused the field). ``native_effort``: the provider's own value that was
    sent (claude_cli: the ``--effort`` level; openai_compat: the
    ``reasoning_effort`` level), "" = none.
    """

    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""
    raw: Dict[str, Any] = field(default_factory=dict)
    effort_point: Optional[int] = None
    native_effort: str = ""
