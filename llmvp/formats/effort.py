"""The effort line: reasoning requested as one integer, 0–100 (2026-12-04).

The operator (dev/effort_line/DESIGN.md): "No matter what a model uses it can
always be fit to a number line ... Instead of having Ouroboros trying to guess
what a random model thinks 'low' means it submits the integer it wants."

A request carries ``effort`` (0 = no thinking wherever the model can switch it
off, 100 = the model's most). Each format family declares where its native
settings sit on the line (``FormatSchema.effort``: points, plus an optional
native range). ``resolve_effort`` below is THE ONE resolution function: the
static head, the per-request heads and head-swap pins, the generation-prompt
gate, vision, the session strip decision and telemetry all call it, so no two
sites can disagree about what a request means — and no site looks a level up
by NAME any more, which is what let an unmapped name ("xhigh" on a map that
stopped at high) land in a system block as literal text.

THE POLICY (model.thinking). "per_request" honours the request's effort
(none: default_effort, unset -> 0). "off" serves the family's lowest point
and closes the gate. "on" serves the CONFIG's default_effort point to every
request — the config states its own "on" (operator, 2026-12-04, QUESTIONS.md
D4: "off looks correct, on would be best set in the config itself"); with
default_effort unset it serves the family's highest point, as before. The
point "on" serves must think: core/config.py refuses a config whose "on"
point does not, at load. thinking_available false suppresses every surface.

What it replaced (history the reviewer may want):
  * ``renderer.resolve_thinking`` — the 2026-08-03 routing rule (availability
    + the ternary policy). Its policy half survived here unchanged until
    2026-12-04: "on" served the family's highest point (now: default_effort's,
    D4), "off" its lowest (and closes the gate, as "policy off beats the
    gate" always did), thinking_available false suppresses every surface.
  * the gate's RANK map {none:0, low:1, medium:2, high:3, xhigh:4} against
    thinking.gate_levels (renderer) — now each point's ``think``.
  * ``llama_cpp_backend._clamp_reasoning_level`` — walked the canonical ladder
    DOWN to the first pinned head so xhigh on a family that stops at high
    served high (2026-08-16, operator: "give the highest ceiling that
    exists"). Nearest-point resolution does that for every site at once.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

# THE legacy-name table, defined ONCE (design: "the old names map through ONE
# fixed table"). Used by the deprecated API alias `reasoning: str` and the
# deprecated config alias `model.thinking_mode` — nowhere else.
LEGACY_NAMES = {
    "none": 0,
    "low": 10,
    "medium": 50,
    "high": 75,
    "xhigh": 100,
    "max": 100,
}

_ACTIVE = object()  # sentinel: read the active (global) config's model block


def parse_effort(value: Any) -> Optional[int]:
    """A request's effort as an int 0–100, or None when absent.

    Accepts an int, a digit string ("37"), or — DEPRECATED, transition only —
    a legacy level name through LEGACY_NAMES ("high" -> 75). Anything else
    raises ValueError: an unknown name must fail loudly at the boundary, never
    render as text."""
    if value is None:
        return None
    if isinstance(value, bool):  # bool is an int subclass: True is not "1"
        raise ValueError(f"effort must be an integer 0-100, got {value!r}")
    if isinstance(value, int):
        n = value
    elif isinstance(value, str):
        s = value.strip().lower()
        if s == "":
            return None
        if s.lstrip("+-").isdigit():
            n = int(s)
        elif s in LEGACY_NAMES:
            n = LEGACY_NAMES[s]
        else:
            raise ValueError(
                f"effort must be an integer 0-100 (or a legacy name "
                f"{sorted(LEGACY_NAMES)}), got {value!r}"
            )
    else:
        raise ValueError(f"effort must be an integer 0-100, got {value!r}")
    if not 0 <= n <= 100:
        raise ValueError(f"effort must be within 0-100, got {n}")
    return n


def request_effort(effort: Any = None, reasoning: Any = None) -> Optional[int]:
    """Merge a request's ``effort`` with the DEPRECATED ``reasoning`` alias.

    ``effort`` wins when both are given (the design's rule). ``reasoning`` is
    the old named level: a digit string parses as an effort, a legacy name
    maps through LEGACY_NAMES. Raises ValueError on an invalid value of
    either — the API surfaces it as the request's error."""
    e = parse_effort(effort)
    if e is not None:
        return e
    return parse_effort(reasoning)


def config_default_effort(model_cfg: Any) -> Optional[int]:
    """``model.default_effort``, or None when unset.

    DEPRECATED ALIAS (transition): a config object built without validation
    (ModelConfig.model_construct) that still says ``thinking_mode`` maps it
    through LEGACY_NAMES. A validated ModelConfig maps the alias at
    validation (core/config.py), so its ``default_effort`` is already set."""
    if model_cfg is None:
        return None
    de = model_cfg.default_effort
    if de is not None:
        return parse_effort(de)
    tm = model_cfg.thinking_mode
    if isinstance(tm, str) and tm.strip():
        return parse_effort(tm)
    return None


@dataclass(frozen=True)
class ResolvedEffort:
    """What a request resolved to. Every render site consumes one of these.

    ``requested``: the request's own effort (None when it carried none).
    ``effort``: the effort the policy settled on (default applied; "on" ->
    default_effort, else the family's top; "off" -> its bottom). None when
    thinking is unavailable. ``at``: the resolved point's ``at``, or the native value
    inside a range — what responses and telemetry report as the served
    point. ``think``: whether the generation prompt opens thinking.
    ``line``: the text for the family's reasoning slot ("" = nothing)."""

    available: bool
    mode: str
    requested: Optional[int]
    effort: Optional[int]
    at: Optional[int]
    think: bool
    line: str
    native: bool = False

    def describe(self) -> str:
        """Compact telemetry label: 'effort 37 -> 37 (native)'."""
        if not self.available:
            return f"effort {self.requested} -> none (thinking unavailable)"
        how = "native" if self.native else "point"
        asked = "default" if self.requested is None else self.requested
        pol = "" if self.mode == "per_request" else f", policy {self.mode}"
        return (
            f"effort {asked} -> {self.at} ({how}, think "
            f"{'on' if self.think else 'off'}{pol})"
        )


def _model_policy(model_cfg: Any) -> tuple:
    """(available, mode) from a model config block; config-less = per_request."""
    if model_cfg is None:
        return True, "per_request"
    available = bool(model_cfg.thinking_available)
    mode = model_cfg.thinking
    if isinstance(mode, bool):  # config objects predating the ternary
        mode = "on" if mode else "off"
    if mode not in ("on", "off", "per_request"):
        mode = "per_request"
    return available, mode


def _active_model_cfg() -> Any:
    try:
        from core.config import get_config

        cfg = get_config()
        return cfg.model if cfg and cfg.model else None
    except Exception:  # noqa: BLE001 — config not initialized (tests, tooling)
        return None


def effective_spec(schema: Any, model_cfg: Any = None):
    """The family's EffortSpec with the config's ``model.effort_points``
    override applied (it replaces the POINTS; the family's range stays)."""
    spec = schema.effort
    override = model_cfg.effort_points if model_cfg else None
    if override:
        from formats.schema import EffortPoint, EffortSpec

        pts = [p if isinstance(p, EffortPoint) else EffortPoint(**p) for p in override]
        spec = EffortSpec(points=pts, range=spec.range)
    return spec


def resolve_effort(
    schema: Any, effort: Any = None, *, model_cfg: Any = _ACTIVE
) -> ResolvedEffort:
    """THE resolution (design steps 1–5). ``schema`` is the family's
    FormatSchema; ``model_cfg`` the serving model's config block (default:
    the active config's — pass the secondary's own for a hot secondary).

    1. The request's effort; with none, ``model.default_effort``; unset -> 0.
       (An unrouted request still costs nothing on a config that sets no
       default — the 2026-08-03 "None -> low, a cheap request" rule, now
       configurable per model.)
    2. The policy: "on" serves ``model.default_effort`` to EVERY request
       (the config states its own "on", D4 2026-12-04; unset -> the family's
       highest point, the old rule; the load refuses an "on" point that does
       not think), "off" the lowest point with the gate CLOSED (it always
       beat the gate: step-3.7 lists its shallow low IN the gate),
       "per_request" the request's effort. thinking_available false
       suppresses every surface.
    3. Inside the family's range, the effort is native: the range's line with
       {effort} filled in, and the range's think.
    4. Otherwise the NEAREST point by |effort - at|; a tie goes to the HIGHER
       point (the caller asked for at least that much).
    5. ``model.effort_points`` overrides the family's points.
    """
    requested = parse_effort(effort)
    mcfg = _active_model_cfg() if model_cfg is _ACTIVE else model_cfg
    available, mode = _model_policy(mcfg)
    if not available:
        return ResolvedEffort(
            available=False,
            mode="off",
            requested=requested,
            effort=None,
            at=None,
            think=False,
            line="",
        )
    spec = effective_spec(schema, mcfg)
    if mode == "on":
        default = config_default_effort(mcfg)
        value = spec.top if default is None else default
    elif mode == "off":
        value = spec.bottom
    elif requested is not None:
        value = requested
    else:
        default = config_default_effort(mcfg)
        value = 0 if default is None else default
    if spec.range is not None and spec.range.contains(value):
        at, think, line, native = (
            value,
            spec.range.think,
            spec.range.render(value),
            True,
        )
    else:
        p = min(spec.points, key=lambda pt: (abs(pt.at - value), -pt.at))
        at, think, line, native = p.at, p.think, p.line, False
    if mode == "off":
        think = False
    # A remote provider's spec (inference/providers/native_effort.py) carries
    # its effort points alone, no system block.
    block = getattr(schema, "system_block", None)
    if (
        block is not None
        and block.post_system_per_model
        and getattr(mcfg, "post_system_line", None) is not True
    ):
        # The family's line is written only by a model whose own template
        # writes it, and that config says so (model.post_system_line; tekken:
        # Mistral-Medium-3.5 yes, Devstral-Small-2 no). The line is the
        # family's only effort slot (FormatSchema refuses another beside a
        # per-model line), so a model without it has no text for the slot.
        # A loaded config always states the switch; an unbound render with no
        # config writes no line.
        line = ""
    return ResolvedEffort(
        available=True,
        mode=mode,
        requested=requested,
        effort=value,
        at=at,
        think=think,
        line=line,
        native=native,
    )


def head_carries_level(schema: Any, model_cfg: Any) -> bool:
    """Whether this model's thinking level lives in its cached system head:
    the family has a slot the line renders into (FormatSchema.effort_slot)
    and its effort POINTS resolve to two or more distinct lines for this
    model (its policy and effort_points applied). Where it does not, every
    point renders the same head and the level lives in each turn's
    generation prompt (the gate: the GDN qwens, dev/caching/HYBRID.md §6), so
    a reasoning head swap has nothing to swap. A native range counts by its
    two ends (deepseek41: every integer of 1-100 writes its own line into the
    head). A value inside it is not a point and is never pinned: its head is
    READ, on a seat that holds no body, when a request asks for it
    (llama_cpp_backend._batched_stream, 2026-12-18; until then a range family
    was answered False here and every thinking turn ran at the head's level).
    The one answer the backend's head swap (llama_cpp_backend) and the
    config's load check (core/config.py) both read."""
    if not getattr(schema, "effort", None) or not schema.effort_slot:
        return False
    spec = effective_spec(schema, model_cfg)
    ats = [p.at for p in spec.points]
    if spec.range is not None:
        ats += [spec.range.lo, spec.range.hi]
    lines = {resolve_effort(schema, at, model_cfg=model_cfg).line for at in ats}
    return len(lines) > 1
