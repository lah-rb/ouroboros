"""Which model (and which host) serves each corpus role that is not a lane.

The fleet block (mission.json config.fleet, agent/scheduler/fleet.py) is the
lane truth: the hosts, the models each can serve and the lanes they run. A
ROLE is work the corpus mission hands a named model outside those lanes: the
cloud judge and reader, the OCR-loop backup reader on a fleet host, the OCR
tool's and the figure reader's vision engines. Each role's settings are
ROLE_DEFAULTS[role] with the fleet's `roles.<role>` mapping over them:

    roles:
      ocr_loop_reader: {host: box, model: ovis-ocr2-3060}
      ocr_restore: {model: boss-opus, daily_cap: 150}

The cloud models are LLMVP boss entries (llmvp/configs/boss/); the local ones
are LLMVP config names on the host that serves them. A running mission
changes one with `ouroboros.py mission fleet set-role ROLE KEY VALUE` (a
fleet event, applied at the controller's next cycle).

Standard library only: the host tools read the defaults.
"""

from __future__ import annotations

from typing import Any, Mapping

#: Every role and its settings when the fleet names none. Keys whose default
#: is an int take an int.
ROLE_DEFAULTS: dict[str, dict[str, Any]] = {
    # one stateless cloud call: the long-document screen, the pre-OCR slice
    "corpus_judge": {"model": "boss-sonnet"},
    # the read-only cloud agent: oversize cut, the OCR-loop judge, the
    # quarantine judge and denial check, translation gap fill, CJK vision
    "reader": {"model": "boss-sonnet-reader"},
    # the OCR-loop quarantine's restorer and arbiter, and their daily caps
    "ocr_restore": {"model": "boss-opus", "daily_cap": 150},
    "ocr_arbiter": {"model": "boss-opus", "daily_cap": 60},
    # the OCR-loop backup reader: a model on a fleet host; `endpoint` (a
    # GraphQL URL) is used when set, else the host's
    "ocr_loop_reader": {"host": "box", "model": "ovis-ocr2-3060", "endpoint": ""},
    # the OCR tool's VL engine: llmvp (the fleet server) | llamacpp | mlx, and
    # the model it asks LLMVP for
    "vl_ocr": {"backend": "llmvp", "model": "paddle-ocr-vl"},
    # the figure reader: llmvp | mlx, and the MLX model the mlx backend needs
    "figure_reader": {"backend": "llmvp", "mlx_model": ""},
}

#: The values a backend key accepts, per role.
BACKENDS = {"vl_ocr": ("llmvp", "llamacpp", "mlx"), "figure_reader": ("llmvp", "mlx")}


def _fleet_of(source: Any) -> Mapping:
    """The fleet block of `source`: effects (their `_fleet`), a mission or
    its config (`fleet`), the block itself, or None (no fleet)."""
    if source is None:
        return {}
    if isinstance(source, Mapping):
        return source
    fleet = getattr(source, "_fleet", None)
    if fleet is None:
        config = getattr(source, "config", source)
        fleet = getattr(config, "fleet", None)
    return fleet if isinstance(fleet, Mapping) else {}


def role(name: str, source: Any = None) -> dict[str, Any]:
    """The settings of role `name`: its defaults with the fleet's
    `roles.<name>` over them."""
    out = dict(ROLE_DEFAULTS[name])
    block = (_fleet_of(source).get("roles") or {}).get(name)
    if isinstance(block, Mapping):
        out.update(block)
    return out


def validate(block: Any, hosts: Mapping | None = None) -> list[str]:
    """Every problem with a fleet's `roles` block (empty list = valid)."""
    if not isinstance(block, Mapping):
        return ["roles is not a mapping"]
    errs: list[str] = []
    for name, settings in block.items():
        if name not in ROLE_DEFAULTS:
            errs.append(
                f"roles: unknown role {name!r} (one of {sorted(ROLE_DEFAULTS)})"
            )
            continue
        if not isinstance(settings, Mapping):
            errs.append(f"roles.{name} is not a mapping")
            continue
        defaults = ROLE_DEFAULTS[name]
        for key, value in settings.items():
            if key not in defaults:
                errs.append(
                    f"roles.{name}: unknown key {key!r} (one of {sorted(defaults)})"
                )
            elif isinstance(defaults[key], int) and not (
                isinstance(value, int) and not isinstance(value, bool) and value >= 0
            ):
                errs.append(f"roles.{name}.{key} must be a whole number >= 0")
            elif isinstance(defaults[key], str) and not isinstance(value, str):
                errs.append(f"roles.{name}.{key} must be a string")
            elif key == "backend" and value not in BACKENDS[name]:
                errs.append(f"roles.{name}.backend must be one of {BACKENDS[name]}")
            elif key == "host" and hosts is not None and value not in hosts:
                errs.append(f"roles.{name}.host: unknown host {value!r}")
    return errs
