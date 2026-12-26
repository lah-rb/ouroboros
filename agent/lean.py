"""The routing lean a call asks for, on a streamed mixture-of-experts model (2026-12-25).

Such a model keeps some of its experts on the cards and loads the rest; under a lean of d its router favours those at
hand by d logits: faster, and further from the model's own routing (llmvp/core/routing_lean.py). The operator: "I don't
see a reason for code core to set it, but I can see certain critical steps stepping back a lean for confidence over
speed." So a step states it as it states its effort (``lean:`` in the step's config, or in ``turn.config``), the request
carries it, and the reply says the one served. Unstated: the serving config's. LLMVP refuses one above its config's
range (FailureKind.LEAN_REFUSED); a model that is not streamed routes exactly whatever is asked, and says none.

No shipped flow states one yet.
"""

from __future__ import annotations

from typing import Any

#: The end of the range: no expert is loaded that is not at hand.
RESIDENT = "resident"


def coerce_lean(value: Any) -> float | str | None:
    """``value`` as the wire takes it: a number of logits, 0 (exact) or more, or "resident"; None for "nothing asked".
    Anything else is a bug at the call site: ValueError."""
    if value is None or value == RESIDENT:
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"a lean is a number of logits or {RESIDENT!r}, got {value!r}")
    if not 0 <= value < float("inf"):
        raise ValueError(f"a lean must be 0 or more, got {value!r}")
    return float(value)


def lean_text(value: float | str | None) -> str | None:
    """A lean as a history row holds it: "0", "0.5", "resident"."""
    return value if value is None or isinstance(value, str) else f"{value:g}"


def read_lean(text: str) -> float | str:
    """The inverse of lean_text."""
    return text if text == RESIDENT else float(text)
