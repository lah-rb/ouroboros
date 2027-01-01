"""What each flow can end with, and what its callers do with it."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from agent.flow_lint import _iter_flows, subflow_statuses
from agent.flow_presence import declared_outputs, load_presence
from agent.models import SUBFLOW_ERROR

_ROUTED = re.compile(r"""result\.status\s*[!=]=\s*['"]([^'"]+)['"]""")


@dataclass(frozen=True)
class Ending:
    step: str
    status: str
    to: str = ""  # the flow a tail call hands over to


@dataclass
class Call:
    """One step that runs a sub-flow."""

    flow: str
    step: str
    child: str
    can_end: set[str]
    routed: set[str]
    crash_reads_as: str
    published: set[str] = field(default_factory=set)
    returned: set[str] = field(default_factory=set)

    @property
    def catch_all_only(self) -> bool:
        return not self.routed

    @property
    def past_the_returns(self) -> set[str]:
        """Keys taken out of the child's context that it does not return."""
        return self.published - self.returned


def endings(flows: dict) -> dict[str, list[Ending]]:
    """A tail call's status is the ``last_status`` it hands over, else the
    step's own."""
    out: dict[str, list[Ending]] = {}
    for name, flow in _iter_flows(flows):
        ends = out.setdefault(name, [])
        for step_name, step in flow["steps"].items():
            tail = step.get("tail_call")
            if step.get("terminal"):
                ends.append(Ending(step_name, step["status"]))
            elif tail:
                said = (tail.get("input_map") or {}).get("last_status")
                status = said or step.get("status") or ""
                target = tail["flow"] if isinstance(tail["flow"], str) else "(computed)"
                ends.append(Ending(step_name, status, target))
    return out


def calls(flows: dict) -> list[Call]:
    out = []
    for name, flow in _iter_flows(flows):
        for step_name, step in flow["steps"].items():
            if step["action"] != "flow":
                continue
            child = flows[step["flow"]]
            rules = (step.get("resolver") or {}).get("rules") or []
            routed = {s for r in rules for s in _ROUTED.findall(r["condition"])}
            can_end = subflow_statuses(child)
            ends = {
                s.get("status")
                for s in child["steps"].values()
                if s.get("terminal") or s.get("tail_call")
            }
            # subflow_statuses adds "failed" for a child that raised; where the
            # child also ends so itself, the caller cannot tell the two apart.
            shared = "failed" if "failed" in ends else ""
            fields = child.get("returns") or {}
            out.append(
                Call(
                    name,
                    step_name,
                    step["flow"],
                    can_end,
                    routed,
                    shared,
                    set(declared_outputs(step)) - {SUBFLOW_ERROR},
                    set(fields)
                    | {
                        f["from"].partition(".")[2].split(".")[0]
                        for f in fields.values()
                    },
                )
            )
    return out


def unmet_returns(flows: dict) -> dict[str, dict[str, list[str]]]:
    """flow -> required return -> the endings some path reaches without it."""
    out: dict[str, dict[str, list[str]]] = {}
    presence = load_presence(flows)
    for name in presence.flows:
        for end, ret in sorted(set(presence.lost_returns(name))):
            out.setdefault(name, {}).setdefault(ret, []).append(end)
    return out
