"""Heads of one length: how many fillers an effort point's head takes (2026-12-28).

THE PROBLEM. A thinking level that lives in the cached head is changed inside a session by putting another head under its
body (llama_cpp_backend._splice_reasoning_head). The body's positions stay right only if both heads have as many tokens; where
they have not, the session keeps the head it has (HeadKept.UNEQUAL_LENGTH) and the level it was asked for is not served.

TWO FAMILIES DECLARE ONE. Kimi K3.1, whose cache takes no other head under a body, so its configs leave the padding off; and
Qwen 3.8 (2026-12-31), whose sentences are 26 and 38 tokens and whose 27B's cache does take one: there it is on, by the
operator's word ("I would just pad them to equal lengths"). Its fillers stand inside the system message, where the sentence does.

THE STRATEGY. A family declares ``system_block.head_filler``: one control token its model has and never writes (Kimi K3.1's
vocabulary reserves some 240). A config turns it on (``model.reasoning_head_padding``, off by default). Each head then takes
fillers right after its effort message, or in that message's place where the point has none, up to the length of the family's
longest: every head is one length by construction, whatever the persona, and the longest is the template's own bytes. The
others are NOT the template's: what a filler does to a model is a measurement
(dev/effort_line/head_padding_arms.py), which is why this is off until one was read.

WHO PADS OTHERWISE. gemma ("  " for <|think|>) and muse-glimmer ("low  ") carry their padding in the effort points' lines, in
every config, head swap or not. They stay as they are: their padding is part of a line of text, this one is control tokens
beside it; and moved here it would be off by default, which changes what those models are served.
"""

from __future__ import annotations

from typing import Any, Callable

from .effort import ResolvedEffort, effective_spec, resolve_effort


class PaddingRefused(ValueError):
    """The heads cannot be made one length with this family's filler."""


def fillers(
    schema: Any,
    model_cfg: Any,
    point: ResolvedEffort,
    length_of: Callable[[ResolvedEffort, int], int],
) -> int:
    """How many fillers ``point``'s head takes. ``length_of(point, n)``: the tokens of a point's head with ``n`` of them, in the
    model's own vocabulary."""
    heads = {}  # one a text: points may share a line
    for p in effective_spec(schema, model_cfg).points:
        resolved = resolve_effort(schema, p.at, model_cfg=model_cfg)
        heads.setdefault(resolved.line, resolved)
    longest = max(length_of(p, 0) for p in heads.values())
    n = longest - length_of(point, 0)
    made = length_of(point, n)
    if made != longest:
        raise PaddingRefused(
            f"{schema.family}: system_block.head_filler {schema.system_block.head_filler!r} is not one token in this "
            f"vocabulary: {n} of them make a head of {made} tokens, not {longest}"
        )
    return n
