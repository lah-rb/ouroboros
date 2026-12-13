"""A remote provider's native effort settings, placed on the effort line.

The operator (2026-12-04, dev/effort_line/QUESTIONS.md A7): "We should take the
Alt here and map claude 5.5's levels on to the 0-100 line." Until then a boss
never received a request's effort: the agent dropped it on every model-override
step, and claude_cli sent one FIXED ``--effort`` name from its config entry.

A provider declares its native settings the way a local format family does
(formats/*.yaml ``effort:``): an ``EffortSpec`` of points ``{at, think, line}``,
where ``line`` is the provider's own value for the setting (claude_cli: the
``--effort`` level). A request resolves through THE resolver,
formats/effort.resolve_effort (nearest point; a tie goes to the higher point),
not through a second one. This module only adapts a provider to the resolver's
inputs: a schema-like object carrying the spec, and a config-like object
carrying the entry's ``default_effort``. The active LOCAL config is never
consulted, so its thinking policy cannot leak onto a boss.

One rule differs from a local model, on purpose. A remote call that asks for
nothing, on an entry that sets no ``default_effort``, sends NO setting, and the
vendor's own default applies (the CLI's, or the model's API default: Opus 5.5
medium, Sonnet 5.5 high, Haiku 5.5 medium). Locally "unset" means 0, the
family's cheapest point. For a boss that rule would move every unrouted call
(escalate's consult_boss path, a cloud synth unit without an effort) to "low"
without anyone asking for it.

The settings fields are documented in configs/boss/boss_reference.yaml.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any, Optional

from formats.effort import LEGACY_NAMES, ResolvedEffort, parse_effort, resolve_effort

log = logging.getLogger("llm-mvp")

# (entry name, legacy value) pairs already warned about: the adapter is rebuilt
# whenever the entry's file changes, and one warning per value is enough.
_legacy_warned: set[tuple[str, str]] = set()


def resolve_remote_effort(
    spec: Any, effort: Any = None, *, default_effort: Optional[int] = None
) -> Optional[ResolvedEffort]:
    """Resolve a remote request's effort against a provider's points.

    ``spec``: the provider's ``formats.schema.EffortSpec``. ``effort``: the
    request's effort (0-100, or None when it sent none). ``default_effort``:
    the entry's effort for a request that sends none.

    Returns None when there is nothing to send: no effort requested and no
    default, so the vendor's default applies. Otherwise the ResolvedEffort:
    ``.line`` is the native value to send, ``.at`` the point served.
    """
    requested = parse_effort(effort)
    if requested is None and default_effort is None:
        return None
    from core.config import ModelConfig

    # the entry's default_effort; every other effort setting the schema's
    # default (thinking per_request and available, the spec's own points)
    return resolve_effort(
        SimpleNamespace(effort=spec),
        requested,
        model_cfg=ModelConfig.model_construct(default_effort=default_effort),
    )


def boss_default_effort(cfg: Any, name: str = "") -> Optional[int]:
    """A boss entry's effort for requests that send none, or None (the vendor's default).

    ``default_effort`` (an int 0-100) is the field. The DEPRECATED fixed
    ``effort: <name>`` string (the CLI's level, before 2026-12-04) is still
    read for one transition, through the ONE legacy table (formats/effort.py
    LEGACY_NAMES: none 0, low 10, medium 50, high 75, xhigh 100, max 100), with
    a warning. When both are set, ``default_effort`` wins and the string is
    ignored, also with a warning. An unknown legacy name raises ValueError:
    the entry fails to load, rather than quietly serving the default.
    """
    default = cfg.default_effort
    legacy = cfg.effort
    if isinstance(legacy, str) and not legacy.strip():
        legacy = None
    if legacy is None:
        return parse_effort(default)
    key = (name, str(legacy))
    if default is not None:
        if key not in _legacy_warned:
            _legacy_warned.add(key)
            log.warning(
                "boss entry %r sets both default_effort %s and the deprecated "
                "effort %r; the deprecated field is ignored, remove it "
                "(configs/boss/boss_reference.yaml)",
                name,
                default,
                legacy,
            )
        return parse_effort(default)
    value = parse_effort(legacy)
    if key not in _legacy_warned:
        _legacy_warned.add(key)
        log.warning(
            "boss entry %r: `effort: %s` is DEPRECATED, read as default_effort "
            "%s by the legacy table %s; write `default_effort: <0-100>` "
            "(configs/boss/boss_reference.yaml)",
            name,
            legacy,
            value,
            LEGACY_NAMES,
        )
    return value
