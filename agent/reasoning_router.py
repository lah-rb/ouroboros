"""Per-turn reasoning-effort routing (adaptive_thinking).

┌─ THE EFFORT LINE (2026-12-04, dev/effort_line/DESIGN.md) ──────────────────┐
│ Everything below that says "level" now resolves to an EFFORT: one integer  │
│ 0-100 that the step asks for, which LLMVP fits to the serving format's own │
│ settings (nearest point; ties go higher). Cue-authored steps declare       │
│ ``effort: <int>``; the high-steps list asks 75, "high" in LLMVP's fixed    │
│ table. The level names survive only in that table (agent/effort.py) and in │
│ the history below. 0 means "no thinking where the model can switch it off" │
│ — a real request, so every check here is ``is not None``, never truth.     │
└────────────────────────────────────────────────────────────────────────────┘

RULE 3 RETIRED 2026-12-10 (owner: "fundamentally flawed"). Rule 3 was a
learned low/medium classifier (TF-IDF + logistic regression over the
plan_interaction turn prompt, loaded from a joblib artifact). Its artifact had
no "high" class, so it could never escalate; it went inert around 2026-07-17
(0-3% activation; 199 low / 1 medium in a live run); and the -42% decode/turn
that justified shipping it cannot be told apart from a fixed low policy. Its
code, scripts and label data are gone; the story is in
dev/ADAPTIVE_THINKING_STATUS.md. Rules 1-2 never depended on it: they RAISE
thinking at known-hard steps on independent evidence (fibonacci 5/6->6/6; a
judge deliberating 807 tok vs a 24-tok rubber stamp).

Chooses the reasoning effort per inference step. The server applies it via
the validated reasoning head-swap (``config.model.reasoning_head_swap``):
sessions install at turn 0 and SPLICE mid-session; stateless completions get
the level head installed per request. Both rules steer both paths.

Resolution order (first hit wins):

1. Explicit ``effort`` in the step's config (cue-authored, e.g. a charter
   step declaring ``effort: 75``; the CUE schema refuses the retired
   ``reasoning`` names).
2. Step name listed in ``OURO_REASONING_HIGH_STEPS`` — the structural "high
   sprinkle" for important planning steps (comma-separated); asks 75.
3. Otherwise None -> no effort is attached and the server's RESTING setting
   applies (config.model.thinking_mode, ``default_effort`` since 2026-12-04 —
   an empirical per-model fit, e.g. low on gpt-oss and muse today). None
   means "nothing requested", not "no-think" (that is effort 0); medium is a
   first-class level (operator clarification 2026-08-16 — the earlier
   never-medium note was a misunderstanding).

Rule 1 is static step config, honored always. Rule 2 is INERT unless
``OURO_ADAPTIVE_REASONING=1`` (the dormant-flag pattern). ``OURO_REASONING_OFF=1``
switches both off (the kill switch).
"""

import logging
import os
from typing import Any, Optional

from agent.effort import LEGACY_NAMES, coerce_effort, reasoning_off

logger = logging.getLogger(__name__)

# What the high-steps list asks: "high" in LLMVP's fixed table.
HIGH_STEPS_EFFORT = LEGACY_NAMES["high"]  # 75


def _enabled() -> bool:
    return os.environ.get("OURO_ADAPTIVE_REASONING", "") == "1"


def _csv_env(name: str, default: str = "") -> set[str]:
    return {s.strip() for s in os.environ.get(name, default).split(",") if s.strip()}


def _explicit_effort(step_name: str, step_config: dict[str, Any]) -> Optional[int]:
    """The step's cue-authored effort, or None when it declares none. An
    unreadable value is ignored LOUDLY — the router must never sink a
    mission.
    """
    raw = step_config.get("effort")
    if raw is None:
        return None
    try:
        return coerce_effort(raw)
    except ValueError as exc:
        logger.warning(
            "reasoning_router: step=%s has an unreadable effort %r (%s) — ignored",
            step_name,
            raw,
            exc,
        )
        return None


def resolve_effort(
    step_name: str,
    step_config: Optional[dict[str, Any]],
    prompt: str,
    session: bool,
) -> Optional[int]:
    """Return the reasoning effort (0-100) for this turn, or None for the
    server default. 0 is a real answer ("no thinking"): test with
    ``is not None``.

    ``prompt`` and ``session`` fed rule 3 (retired 2026-12-10) and are no
    longer read; the call sites still pass them.
    """
    # Global kill-switch (every rung, including cue-authored highs) — the
    # baseline arm of A/B runs, and the operational escape hatch.
    if reasoning_off():
        return None

    # Explicit cue-authored ``effort`` is static step
    # config — honored like temperature, NOT gated behind the adaptive flag
    # (the flag gates the high-steps list below, not flow-author intent).
    # Works on BOTH paths: sessions swap/splice the head; stateless
    # completions carry the field too.
    explicit = _explicit_effort(step_name, step_config or {})
    if explicit is not None:
        logger.info("reasoning_router: step=%s explicit -> %d", step_name, explicit)
        return explicit

    if not _enabled():
        return None

    if step_name in _csv_env("OURO_REASONING_HIGH_STEPS"):
        logger.info(
            "reasoning_router: step=%s high-steps list -> %d",
            step_name,
            HIGH_STEPS_EFFORT,
        )
        return HIGH_STEPS_EFFORT

    return None
