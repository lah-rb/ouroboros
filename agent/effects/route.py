"""A lane's route: its stamped inference domain resolved against the mission's
`llmvp_domains` (symmetric lanes P1, 2026-10-08).

ONE READER. Before this, eight call sites read `effects._inference_domain` and
`effects._llmvp_domains` by hand (seat sizes, provenance, translate fan-out,
the OCR tool's argv, the serving window); each re-derived "which server does
this lane run on" slightly differently. Every consumer now asks here, so a
lane assigned to another host is the same lane everywhere.

Standard library only: imported by agent/context_fit.py and the actions alike.
"""

from __future__ import annotations

from typing import Any

#: Names the mission's DEFAULT endpoint explicitly (see child.DEFAULT_DOMAIN).
DEFAULT_DOMAIN = "default"


def lane_domain(effects: Any) -> str:
    """The domain stamped on this effects' lane, "" for the default server."""
    domain = str(getattr(effects, "_inference_domain", "") or "")
    return "" if domain == DEFAULT_DOMAIN else domain


def lane_route(effects: Any, domain: str | None = None) -> dict:
    """The route dict of `domain` (default: the lane's own), or {} when the
    work runs on the mission's default server (no domain, "default", or a
    domain the mission does not route)."""
    domain = lane_domain(effects) if domain is None else domain
    routes = getattr(effects, "_llmvp_domains", None) or {}
    if not domain or domain == DEFAULT_DOMAIN or not isinstance(routes, dict):
        return {}
    route = routes.get(domain) or {}
    return route if isinstance(route, dict) else {}


def route_seat_tokens(effects: Any) -> int:
    """The lane's declared per-stream seat (route `seat_tokens`), 0 if none."""
    try:
        return int(lane_route(effects).get("seat_tokens") or 0)
    except (TypeError, ValueError):
        return 0


def route_argv(route: dict, *, layout: bool = False) -> list[str]:
    """Tool argv that points a subprocess at a route's server.

    The tool gets the BASE url (LLMVP's GraphQL lives at /graphql on it) and
    the route's registry name, passed EXPLICITLY rather than via inherited
    env: a subprocess that reads OUROBOROS_LLMVP_URL from the agent's
    environment cannot be routed per lane. No route (or no endpoint) -> []
    and the tool's argv is byte-identical to an unrouted one.
    """
    endpoint = str((route or {}).get("endpoint") or "").strip()
    if not endpoint:
        return []
    out = ["--llmvp-url", endpoint.removesuffix("/graphql").rstrip("/")]
    model = str(route.get("model") or "").strip()
    if model:
        out += ["--model", model]
    lay = str(route.get("layout_endpoint") or "").strip()
    if layout and lay:
        out += ["--layout-url", lay.rstrip("/")]
    return out
