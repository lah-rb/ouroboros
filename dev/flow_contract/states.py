"""What makes a mission field sure to be there when a step reads it.

`proof.py` asks only whether a write lies on every path. This adds what the
records and the controller already know, or would if it were declared:

- the field's TYPE: a required field, or one whose default is itself a value
  (False, 0, an empty list, a named state), is there on every record;
- the MISSION STATE: past the phase rule `requires_planning`, the flow set's
  plan object exists (`architecture` for the code sets);
- INVARIANTS of the plan and of the records, checked once when they are made
  (INVARIANTS below; `check_records` holds them against finished missions).

What is left is a field whose absence is an answer.
"""

from __future__ import annotations

import functools
import re
from collections import Counter
from typing import Any, Callable, Iterable

from agent.flow_sets import FLOW_SETS
from dev.flow_contract.fields import record_paths
from dev.flow_contract.proof import Facts, Node, certain
from dev.flow_contract.table import Step, field_table

_PHASE = re.compile(r"result\.phase == '(\w+)'")

GOAL, REPORT = "mission.goals[]", "mission.goals[].reports[]"
WARNING, LEDGER = "mission.pending_warnings[]", "mission.workspace_ledger[]"
DESIGN = "mission.architecture"
_PLAY = ("interact", "survey")

# What the code sets' computed tail calls name (dispatch_config["flow"]): the
# constants agent/actions/mission_actions.py puts there, and all that 12
# finished missions dispatched.
CODE_DISPATCHES = ("file_ops", "diagnose_issue", "project_ops")

# (who, the record's path, which records, the fields each such record has).
Invariant = tuple[str, str, Callable[[dict], bool], tuple[str, ...]]
INVARIANTS: tuple[Invariant, ...] = (
    ("every design", DESIGN, lambda r: True, ("run_command", "smoke_command")),
    ("every module", f"{DESIGN}.modules[]", lambda r: True, ("responsibility",)),
    ("every interface", f"{DESIGN}.interfaces[]", lambda r: True, ("signature",)),
    (
        "every data shape",
        f"{DESIGN}.data_shapes[]",
        lambda r: True,
        ("file", "structure", "example", "consumed_by", "content_brief"),
    ),
    (
        "every state shape",
        f"{DESIGN}.state_shapes[]",
        lambda r: True,
        ("name", "owner", "structure", "consumed_by"),
    ),
    (
        "every warning",
        WARNING,
        lambda r: True,
        ("subject", "evidence", "prescribed_fix"),
    ),
    ("every ledger entry", LEDGER, lambda r: True, ("kind", "description", "status")),
    (
        "a functional goal",
        GOAL,
        lambda r: r["type"] == "functional",
        ("interaction_mode",),
    ),
    (
        "a goal a finding made",
        GOAL,
        lambda r: r.get("origin") == "quality_gate",
        ("finding_signature",),
    ),
    (
        "a play test's report",
        REPORT,
        lambda r: r["flow"] in _PLAY,
        ("headline", "terminal_output"),
    ),
    (
        "a diagnosis",
        REPORT,
        lambda r: r["status"] == "diagnosed",
        ("change_spec", "target_file", "diagnosis_kind", "recommended_flow"),
    ),
    ("an edit's report", REPORT, lambda r: r["flow"] == "file_ops", ("target_file",)),
)


@functools.cache
def _defaults() -> dict[str, bool]:
    """Path -> whether the field can be absent: None, "" or {} by default."""
    out = {}
    for cls, base in record_paths().items():
        for name, spec in cls.model_fields.items():
            if spec.is_required():
                absent = False
            else:
                value = spec.get_default(call_default_factory=True)
                absent = value is None or value == "" or value == {}
            out[f"{base}.{name}"] = absent
    return out


def can_be_absent(path: str) -> bool:
    return _defaults()[path]


def plan_of(path: str) -> str:
    """The plan object (None until planning) a path goes through, or ""."""
    for plan in ("architecture", "research_plan", "task_definition"):
        if path.startswith(f"mission.{plan}."):
            return f"mission.{plan}"
    return ""


def phases_with_plan(flow_set: str) -> set[str]:
    """The phases a rule after `requires_planning` leads to."""
    rules = FLOW_SETS[flow_set].phases
    at = next((i for i, r in enumerate(rules) if r.kind == "requires_planning"), None)
    return set() if at is None else {r.phase for r in rules[at + 1 :]}


def _facts(flows: dict, flow_set: str) -> Facts:
    """What the controller's phase step proves on each edge out of it."""
    spec = FLOW_SETS[flow_set]
    planned = phases_with_plan(flow_set)
    plan = next((r.attr for r in spec.phases if r.kind == "requires_planning"), "")
    out = {}
    controller = spec.entry_flow
    for name, step in flows[controller]["steps"].items():
        for rule in (step.get("resolver") or {}).get("rules") or []:
            phase = _PHASE.search(rule["condition"])
            if phase and phase[1] in planned:
                edge = (controller, name), (controller, rule["transition"])
                out[edge] = {f"mission.{plan}", "mission.goals"}
    return out


def sure_at(
    flows, steps, flow_set: str, facts: bool, dispatches: tuple[str, ...] = ()
) -> dict[Node, set[str]]:
    """Step -> the fields certain there, with or without the phase's facts."""
    controller = FLOW_SETS[flow_set].entry_flow
    known = _facts(flows, flow_set) if facts else None
    return certain(flows, steps, controller, dispatches, known)


def _invariant_fields(conditional: bool) -> set[str]:
    return {
        f"{base}.{name}"
        for who, base, _, names in INVARIANTS
        for name in names
        if who.startswith("every ") != conditional
    }


def reasons(
    flows: dict,
    steps: dict[Node, Step],
    flow_set: str,
    dispatches: tuple[str, ...] = (),
) -> Counter:
    """Every (step, field) read `proof.proved` counts -> why it is sure.
    With ``dispatches``, only the steps this flow set can really run."""
    rows = field_table(steps)
    built = {w.path for s in steps.values() for w in s.access.writes if w.fresh}
    fields = {p for p, r in rows.items() if r.writers} | built
    plain = sure_at(flows, steps, flow_set, False, dispatches)
    stated = sure_at(flows, steps, flow_set, True, dispatches)
    always, some = _invariant_fields(False), _invariant_fields(True)
    out: Counter = Counter()
    for at in plain:
        for path in (steps[at].reads if at in steps else set()) & fields:
            plan, absent = plan_of(path), can_be_absent(path)
            has_plan = not plan or plan in stated[at]
            if path in plain[at]:
                why = "a write on every path"
            elif not plan and not absent:
                why = "its type"
            elif has_plan and (not absent or path in stated[at]):
                why = "mission state"
            elif has_plan and path in always:
                why = "invariant of every record"
            elif plan and not has_plan:
                why = "left: the plan may not exist here"
            elif path in some:
                why = "invariant of a kind of record"
            else:
                why = "left: absence is an answer"
            out[why] += 1
    return out


def left_fields(
    flows, steps, flow_set: str, dispatches: tuple[str, ...] = ()
) -> Counter:
    """The fields behind "absence is an answer", with their reads."""
    stated = sure_at(flows, steps, flow_set, True, dispatches)
    known = _invariant_fields(False) | _invariant_fields(True)
    out: Counter = Counter()
    for at, sure in stated.items():
        for path in steps[at].reads if at in steps else ():
            if path.endswith("*") or not can_be_absent(path) or path in sure | known:
                continue
            if not plan_of(path) or plan_of(path) in sure:
                out[path] += 1
    return out


def _records(mission: dict, path: str) -> Iterable[dict]:
    found: list[Any] = [mission]
    for part in path.split(".")[1:]:
        name = part.removesuffix("[]")
        found = [r.get(name) for r in found if r]
        if part.endswith("[]"):
            found = [r for each in found for r in each or []]
    return [r for r in found if r]


def check_records(
    missions: Iterable[tuple[dict, list[dict]]],
) -> dict[tuple[str, str], tuple[int, int]]:
    """(who, field) -> (records that have it, records it should be on), over
    saved missions, each with the reports its archive holds."""
    out: dict[tuple[str, str], list[int]] = {}
    for mission, archived in missions:
        for who, base, applies, names in INVARIANTS:
            records = list(_records(mission, base))
            if base == REPORT:
                records += archived
            for record in records:
                if not applies(record):
                    continue
                for name in names:
                    count = out.setdefault((who, f"{base}.{name}"), [0, 0])
                    count[0] += bool(record.get(name))
                    count[1] += 1
    return {k: (a, b) for k, (a, b) in out.items()}
