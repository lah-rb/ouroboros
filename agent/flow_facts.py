"""Facts the compiled flows declare, read with the standard library.

flows/compiled.json (the CUE export, agent/flow_compile.py) carries, besides
each flow's steps, what the rest of the agent needs to know ABOUT a flow: its
role, its step ceiling, its lane shape when it is a drain; and the flow sets,
the phase ladder and the retired set names (agent/flow_sets.py). The CUE
under flows/ is where these are written; this module only reads them.

Standard library + agent.paths only, so agent/flow_sets.py and the scheduler
can import it without a cycle.
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

from agent.paths import compiled_flows_path

#: The default step ceiling (flows/shared/flow.cue #FlowDefinition.max_steps).
DEFAULT_MAX_STEPS = 200

#: The return a balanced drain's flow declares for what one round moved, in
#: the balancer's unit for the drain (flows/shared/flow.cue #Lane.balanced).
WORK_UNITS = "work_units"


class FlowFactsError(RuntimeError):
    """flows/compiled.json is missing, unreadable, or lacks a declared fact."""


@lru_cache(maxsize=1)
def compiled() -> dict[str, Any]:
    """flows/compiled.json as loaded (read once per process)."""
    path = compiled_flows_path()
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        raise FlowFactsError(
            f"{path} is unreadable ({e}) — run 'ouroboros.py cue-compile'"
        ) from e
    if not isinstance(data, dict):
        raise FlowFactsError(f"{path} is not an object of flow name → definition")
    return data


def _flow(name: str) -> dict[str, Any]:
    value = compiled().get(str(name or ""))
    return value if isinstance(value, dict) and "flow" in value else {}


def flow_role(name: str) -> str:
    """The role flow ``name`` declares (edit, environment, play_test,
    diagnose, build), or "" for a flow without one or a name that is not a
    compiled flow (a report label such as fix_target_resolution, an old
    history row)."""
    return str(_flow(name).get("role", "") or "")


def attempt_edited(flow: str) -> bool:
    """Whether an attempt booked on a goal by ``flow`` changed anything. A
    rejected diagnosis and a play session of no turns are booked so that they
    count towards the stuck-goal escalation; neither edited a file."""
    return flow_role(flow) not in ("diagnose", "play_test")


def flow_max_steps(name: str) -> int:
    """Flow ``name``'s step ceiling as a sub-flow or parallel branch."""
    return int(_flow(name).get("max_steps") or DEFAULT_MAX_STEPS)


def drain_lanes() -> dict[str, tuple[str, dict[str, Any]]]:
    """``{drain: (flow name, lane shape)}`` for every flow that declares a
    lane, in compiled order. Two flows naming one drain is an error."""
    out: dict[str, tuple[str, dict[str, Any]]] = {}
    for name, value in compiled().items():
        lane = value.get("lane") if isinstance(value, dict) else None
        if not isinstance(lane, dict):
            continue
        drain = str(lane["drain"])
        if drain in out:
            raise FlowFactsError(
                f"drain {drain!r} is declared by both {out[drain][0]!r} and {name!r}"
            )
        out[drain] = (name, lane)
    return out


def drain_queues() -> dict[str, tuple[str, ...]]:
    """``{drain: its queues}`` for every balanced drain (lane.balance,
    flows/shared/flow.cue #LaneBalance), in the balancer's declared order
    (balance.order, 1 first). A balanced lane without its balance, or two
    drains declaring one place, is an error."""
    ranked: list[tuple[int, str, tuple[str, ...]]] = []
    for drain, (name, lane) in drain_lanes().items():
        if not lane.get("balanced"):
            continue
        balance = lane.get("balance")
        if not isinstance(balance, dict):
            raise FlowFactsError(
                f"{name!r}: its lane is balanced but declares no balance "
                "(queues, order) — run 'ouroboros.py cue-compile'"
            )
        ranked.append(
            (int(balance["order"]), drain, tuple(str(q) for q in balance["queues"]))
        )
    places: dict[int, list[str]] = {}
    for order, drain, _ in ranked:
        places.setdefault(order, []).append(drain)
    shared = {o: ds for o, ds in places.items() if len(ds) > 1}
    if shared:
        raise FlowFactsError(
            "balanced drains share a place in the balancer's order "
            f"(lane.balance.order): {shared}"
        )
    return {drain: queues for _, drain, queues in sorted(ranked)}


def balanced_drains() -> tuple[str, ...]:
    """The drains whose lane is balanced (the balancer staffs them and their
    flows return WORK_UNITS), in the balancer's declared order."""
    return tuple(drain_queues())


def registry(key: str) -> Any:
    """A top-level non-flow entry of compiled.json (flow_sets, phase_ladder,
    retired_flow_sets)."""
    data = compiled()
    if key not in data:
        raise FlowFactsError(
            f"{compiled_flows_path()} has no {key!r} — run 'ouroboros.py cue-compile'"
        )
    return data[key]
