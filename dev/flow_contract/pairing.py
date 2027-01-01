"""What is there when a step starts and when a flow ends, counted.

The linter holds every step to it (agent/flow_presence.py); these are the
numbers behind the plan: how many declared inputs are there on every path, and
which returns a flow can promise for each of its endings.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from agent.flow_lint import _iter_flows
from agent.flow_presence import load_presence
from agent.models import AMBIENT_CONTEXT_KEYS


@dataclass(frozen=True)
class Reading:
    flow: str
    step: str
    key: str
    declared: str  # required | optional
    present: str  # every path | every path without a failure | some paths | no path


def readings(flows: dict) -> list[Reading]:
    out = []
    presence = load_presence(flows)
    for name, flow in presence.flows.items():
        reach = presence.flow(name)
        for step, held in reach.any.items():
            clean = reach.clean.get(step, held)
            context = flow["steps"][step].get("context") or {}
            for declared in ("required", "optional"):
                for key in context.get(declared) or []:
                    if key in AMBIENT_CONTEXT_KEYS:
                        continue
                    where = "some paths" if key in held.some else "no path"
                    if key in clean.sure:
                        where = "every path without a failure"
                    if key in held.sure:
                        where = "every path"
                    out.append(Reading(name, step, key, declared, where))
    return out


def summary(found: list[Reading]) -> Counter:
    return Counter((r.declared, r.present) for r in found)


def promised_returns(flows: dict) -> dict[tuple[str, str], dict[str, bool]]:
    """(flow, return) -> for each status whose ending lists the value, whether
    it is always there (flow.cue #Ending)."""
    out: dict[tuple[str, str], dict[str, bool]] = {}
    for name, flow in _iter_flows(flows):
        for status, ending in (flow.get("ends") or {}).items():
            always = ending.get("returns") or []
            for ret in (*always, *(ending.get("may_return") or {})):
                out.setdefault((name, ret), {})[status] = ret in always
    return out
