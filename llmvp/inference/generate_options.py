"""What a caller asks of one generation, beside its prompt tokens, budget and
temperature: the one vocabulary between core/ and the backend's generate
methods (``LlamaCppBackend.generate_async`` / ``generate_stream_async`` on the
batched engine, ``generate_sync`` / ``generate_stream_sync`` on a context of
their own: the private generation loop, the private vision path's until it went
on 2026-12-21).

Each entry path builds one (core/inference.py's text, tool and vision paths,
core/session_manager.py's session turn); the backend reads it by attribute.
An option the dataclass does not name is a TypeError where it is built.

The engine's own request type, ``inference.batched_engine.StreamRequest``, is
what the backend submits to the decode thread: it is built from these options
plus what only the backend knows (the prompt's split after the seat's head,
the merged sampler settings, the output bridge, the seat, the KV base and the
flow build), so a caller cannot build one, and the private generation loop
never does.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Dict, List, Optional, Tuple

from inference.token_record import AskedBy


@dataclass(frozen=True)
class GenerateOptions:
    """The options of one generation request. Every field's default is the
    plain stateless completion's.

    ``session``: this is a session turn. Set by the session turn
    (core/session_manager.py) and by nothing else. A session turn arms the
    format's final-channel stop (inference/final_channel_stop.py, Harmony) and
    gets no peek split hint (the session layer keeps its own).

    ``static_in_prompt``: the prompt starts with the seat's static head, which
    the seat already holds: the backend skips that head and counts the KV from
    it. False: the prompt is appended after what the seat or context holds
    (session turns, kept tool seats, vision after its media install).

    ``stop_texts``: the stop strings; None = the family's completion stops
    (``renderer.stop_tokens()``).

    ``effort``: a stateless completion's reasoning effort (formats/effort.py):
    the engine stream swaps in that point's pinned head; None = the default
    head. Also the effort peek's split hint is read at.

    ``grammar``: GBNF text that constrains sampling.

    ``think_hold`` / ``think_shut``: the close-tag ban payloads
    (inference/think_hold.py, inference/think_shut.py).

    ``sampling_overrides``: sampler settings, in SamplingParams' field names,
    merged over the config's (the session turn's degeneration retry).

    ``flow_key`` / ``flow_prefix_len``: the stateless flow cache: the key of
    the per-flow head and how many prompt tokens it covers.

    ``request_id``: the caller's id, published on health and in peek.

    ``nested_guard``: the caller already holds ``generation_guard`` (a session
    turn); the generate wrapper then only balances its counter.

    ``checkpoint_at``: the turn boundary, as an offset into the prompt tokens
    passed (from the end of the seat's head it skips, when
    ``static_in_prompt``, to the prompt's end): the engine takes the seat's
    turn checkpoint once the seat holds the prompt up to there
    (``StreamRequest.checkpoint_at``; inference/batched_engine.py, TURN
    CHECKPOINTS). None = no checkpoint. The batched engine's only: the private
    generation loop refuses it.

    ``asked_by``: whose generation it is (token_record.AskedBy: the agent's
    mission and turn), for its token record; nothing decides on it.

    ``lean``: the routing lean the request states (core/routing_lean.py, parsed),
    None for the config's. The batched engine's only.
    """

    session: bool = False
    static_in_prompt: bool = True
    stop_texts: Optional[Tuple[str, ...]] = None
    effort: Optional[int] = None
    grammar: Optional[str] = None
    think_hold: Optional[Dict[str, Any]] = None
    think_shut: Optional[Dict[str, Any]] = None
    sampling_overrides: Optional[Dict[str, Any]] = None
    flow_key: Optional[str] = None
    flow_prefix_len: int = 0
    request_id: str = ""
    nested_guard: bool = False
    checkpoint_at: Optional[int] = None
    asked_by: Optional[AskedBy] = None
    lean: Optional[float] = None

    def __post_init__(self) -> None:
        if self.stop_texts is not None and not isinstance(self.stop_texts, tuple):
            raise TypeError(
                f"stop_texts must be a tuple of strings, not "
                f"{type(self.stop_texts).__name__}"
            )

    def set_fields(self) -> List[str]:
        """The names of the fields this request sets away from their
        defaults."""
        return [f.name for f in fields(self) if getattr(self, f.name) != f.default]


#: The fields the private generation loop (``generate_stream_sync``) acts on. It
#: has no head swap, grammar, ban samplers, sampler overrides or flow cache;
#: ``nested_guard`` concerns the engine wrappers' guard, which this loop does
#: not take, so a caller holding the guard is served as any other.
PRIVATE_LOOP_FIELDS = frozenset(
    {"session", "static_in_prompt", "stop_texts", "request_id", "nested_guard"}
)
