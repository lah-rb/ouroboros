"""The effort line: how much reasoning a call asks for, as one integer 0-100.

WHY (2026-12-04, dev/effort_line/DESIGN.md). Ouroboros used to request named
levels (low / medium / high / xhigh) and LLMVP's format families each mapped
the names to their own dial. "low" meant two things: thinking OFF on the gate
families (mimo2, deepseek4/41, gemma, qwen, glm4, laguna, hunyuan3) and
SHALLOW thinking on step-3.7, harmony, muse-glimmer and qwen38, and nothing
could ask for "no thinking" explicitly. The operator: "No matter what a model
uses it can always be fit to a number line ... Ouroboros ... submits the
integer it wants". So a step now says how much it wants; each format family
says where its own settings sit on the line, and LLMVP picks the nearest.

What the numbers mean as INTENT (what each one changes is the serving model's
format's business, never the caller's):

    0    no thinking, wherever the model can switch it off
    10   the shallowest thinking the model offers
    50   moderate deliberation
    75   deep deliberation
    100  the model's most

``LEGACY_NAMES`` mirrors the ONE fixed table LLMVP parses its deprecated
``reasoning`` names through (Ouroboros imports nothing from LLMVP, so the
table is restated here, not shared). It serves two directions:

* names -> effort: a history row or a caller that still carries a name;
* effort -> name: an LLMVP that predates ``effort`` (the Mac runs its own
  checkout, a fleet server may not be restarted yet) still takes the old
  ``reasoning`` name, and the agent derives it from the effort by this same
  table (``legacy_reasoning_name``) instead of guessing a model's vocabulary.
  On the VISION path "none" is never sent (``legacy_vision_reasoning_name``):
  an old server's absent effort is its no-thinking shape, and any name opens
  thinking there.

Standard library only.
"""

from __future__ import annotations

import os
from typing import Any

EFFORT_MIN = 0
EFFORT_MAX = 100

#: LLMVP's fixed table for the deprecated ``reasoning`` names (DESIGN.md, LLMVP
#: API). ``max`` parses to 100 but is never SENT: an LLMVP old enough to need a
#: name ranks only none < low < medium < high < xhigh, and an unranked name
#: falls to its membership test, which closes every thinking gate.
LEGACY_NAMES: dict[str, int] = {
    "none": 0,
    "low": 10,
    "medium": 50,
    "high": 75,
    "xhigh": 100,
    "max": 100,
}

# The names an old server can rank, lowest first (no "max", see above).
_SENDABLE_NAMES: tuple[tuple[str, int], ...] = (
    ("none", 0),
    ("low", 10),
    ("medium", 50),
    ("high", 75),
    ("xhigh", 100),
)


def coerce_effort(value: Any) -> int | None:
    """``value`` as an effort on the line, or None for "nothing requested".

    Accepts an int in [0, 100], a digit string ("75"), or a legacy name
    ("high" -> 75, by ``LEGACY_NAMES``). None and "" mean nothing requested:
    LLMVP then applies the serving config's ``default_effort``. Anything else
    raises ValueError — an effort that is out of range or unreadable is a bug
    at the call site, and silently serving the default would hide it (the
    head-swap era lost levels that way more than once).
    """
    if value is None:
        return None
    if isinstance(value, bool):  # bool is an int subclass; True is not 1 here
        raise ValueError(f"effort must be an integer 0-100, got {value!r}")
    if isinstance(value, int):
        effort = value
    elif isinstance(value, float) and value.is_integer():
        effort = int(value)
    elif isinstance(value, str):
        text = value.strip().lower()
        if not text:
            return None
        if text.isdigit():
            effort = int(text)
        elif text in LEGACY_NAMES:
            return LEGACY_NAMES[text]
        else:
            raise ValueError(
                f"effort must be an integer 0-100 or one of "
                f"{sorted(LEGACY_NAMES)}, got {value!r}"
            )
    else:
        raise ValueError(f"effort must be an integer 0-100, got {value!r}")
    if not EFFORT_MIN <= effort <= EFFORT_MAX:
        raise ValueError(
            f"effort must lie on the line {EFFORT_MIN}-{EFFORT_MAX}, got {effort}"
        )
    return effort


def legacy_reasoning_name(effort: int) -> str:
    """The deprecated ``reasoning`` name for ``effort``, for an LLMVP that
    predates the ``effort`` field.

    The nearest name of the fixed table by |effort - value|; ties go to the
    HIGHER name, the same tie rule the new LLMVP applies to a family's points
    (the caller asked for at least that much). Every value the flows use
    today maps back to the name it replaced: 10 low, 50 medium, 75 high,
    100 xhigh, 0 none.
    """
    effort = coerce_effort(effort)
    if effort is None:
        raise ValueError("legacy_reasoning_name needs an effort, got None")
    best_name, best_at = _SENDABLE_NAMES[0]
    for name, at in _SENDABLE_NAMES[1:]:
        if abs(effort - at) <= abs(effort - best_at):
            best_name, best_at = name, at
    return best_name


def legacy_vision_reasoning_name(effort: int) -> str | None:
    """The deprecated ``reasoning`` name for a VISION request to an LLMVP that
    predates ``effort``, or None: send NO reasoning field at all.

    THE OLD-SERVER TRAP (2026-12-04, D1). On an old server's vision path ANY
    name -- "none" included -- counts as "an effort was asked for": it renders
    the family's reasoning head and stops forcing muse's content channel, so
    muse thinks at its lowest level (low) inside a figure or OCR budget. That
    server's ABSENT effort is its no-thinking shape (the content channel
    forced, a gate family's cheapest point). So every effort that maps to
    "none" (0-4) goes out as nothing; the others map as on text. The new
    LLMVP needs no such care: it takes ``effort`` 0 and forces the channel
    itself.
    """
    name = legacy_reasoning_name(effort)
    return None if name == "none" else name


def reasoning_off() -> bool:
    """The global kill switch: OURO_REASONING_OFF=1 sends no effort anywhere
    (the router resolves none and the effect layer drops any it is handed),
    the baseline arm of A/B runs."""
    return os.environ.get("OURO_REASONING_OFF", "") == "1"
