"""Flow context linter — static analysis of compiled CUE flow definitions.

Operates on flows/compiled.json, the prompt files and the action sources.
This docstring is the list of rules; each is one ``check_*`` function, run
by ``lint()`` and as the last step of `cue-compile`, which writes nothing on an
ERROR:

  1. Undeclared reads: an action asks for a context key its step does not
     list, an input its flow does not declare, or a param the step does not
     state and the code does not default (ERROR).
  2. Cycle guards: step-graph cycles (resolver and turn edges) with no
     meta.attempt guard, action-level counter, or exit (WARNING).
  3. Publish/consume chains: a required context key nothing in the flow
     publishes (ERROR); parallel branches that are missing, tail-call, or use
     mission-mutating actions (ERROR / WARNING).
  3a. Declared context: a pre_compute $ref to an undeclared context key
     (ERROR); a prompt_template context_key the step neither declares nor
     computes, so it renders empty (WARNING).
  3b. Path reachability: a required context key not published on every path
     reaching the step (ERROR); a required `returns` field whose key is not
     published on every path to a step that ends the flow (ERROR).
  3c. Dead publishes: a key published and consumed by nothing — no step
     context, $ref, prompt key, resolver condition, flow return or Python
     read (WARNING); consumed only by Python (INFO, context_key_python_only).
  5. Unused optional inputs (INFO).
  6. Prompt conventions: a parsed-output prompt missing ✅/❌ examples (ERROR,
     PROMPTING_CONVENTIONS §2 requires them), a missing template file (WARNING).
  7. Resolver conventions: string matching on result.text, a catch-all rule
     not last, result conditions on a noop (WARNING).
  8. Model load: a compiled flow FlowDefinition rejects (ERROR).
  9. Prompt text in Python: prompt literals outside prompts/ (WARNING).
  10. Duplicate classes: a top-level class name defined in two files under
      agent/, where an `except` or isinstance on one misses the other
      (WARNING).
  11. Flow-set phases: a phase a set's controller routes on
      (``result.phase == '<name>'`` after its check-phase action) that the
      set's phase rules never return (ERROR).
  12. Sub-flow statuses: a route on a status the child flow never returns
      (ERROR).
  13. Menu reply limits: a menu turn that states no ``config.max_tokens``
      (ERROR).
  14. Projections: one with no materializer, one whose params read an input
      its flow does not declare, or one a caller hands over (ERROR).
  14a. Flow inputs: a call (sub-flow, parallel branch, tail call) that hands a
      flow an input it does not declare, a computed tail call that does not
      list its targets, or a flow that reads an input it does not declare
      (ERROR).
  15. Absent sections: a turn section that declares neither ``required`` nor
      ``absent_means``, or both (ERROR); one whose ``absent_means`` begins
      UNDECIDED: (WARNING), so an open question is not forgotten.

Usage:
    python -m agent.flow_lint [--verbose] [--compiled PATH]
"""

from __future__ import annotations

import ast
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from agent.paths import agent_dir as _agent_dir
from agent.paths import compiled_flows_path, prompts_dir as _prompts_dir
from agent.models import (
    AMBIENT_CONTEXT_KEYS,
    MENU_SHAPES,
    RUNTIME_ACTIONS,
    TURN_RUNTIME_KEYS,
    UNDECIDED_ABSENCE,
    FlowDefinition,
    is_flow,
    section_absence_fault,
    section_label,
    step_output_keys,
)

# ── Result dataclass ─────────────────────────────────────────────────


@dataclass
class LintResult:
    level: str  # "ERROR" | "WARNING" | "INFO"
    flow: str
    step: str | None
    check: str
    message: str

    def __str__(self) -> str:
        loc = f"{self.flow}.{self.step}" if self.step else self.flow
        return f"  {self.level}: {loc} — {self.message}"


# ── Source introspection helpers ─────────────────────────────────────


def _find_enclosing_action(source: str, pos: int) -> str | None:
    """Find the action_* function that encloses a given source position."""
    best = None
    for fm in re.finditer(r"async def (action_\w+)", source[:pos]):
        best = fm.group(1)
    return best


# What the action scanners look for. Each captures one key name per match.
#   a context-based loop counter used as a guard:
#     selection_turn = int(step_input.context.get("selection_turn", 0)) + 1
_ACTION_COUNTER = re.compile(r'context\.get\(["\'](\w+)["\'].*\)\s*\+\s*1')
#   a flow input read straight off the step input (escalation_actions'
#   `inputs.get("target_file_path")`), with nothing in the .cue to show for it
_ACTION_INPUT_GET = re.compile(r"""(?:step_input\.)?inputs\.get\(\s*["'](\w+)["']""")


def _reads_by_action(action_dir: Path, pattern: re.Pattern) -> dict[str, set[str]]:
    """action function name -> the keys ``pattern`` captures in its body.

    Scans action_dir/*.py except __init__ and registry. A match belongs to
    the enclosing ``async def action_*``; a module-level helper defined after
    an action is attributed to that action — an over-attribution, which can
    only silence a finding, never invent one.
    """
    reads: dict[str, set[str]] = {}
    if not action_dir.exists():
        return reads
    for f in sorted(action_dir.glob("*.py")):
        if f.name in ("__init__.py", "registry.py"):
            continue
        try:
            source = f.read_text()
        except OSError:
            continue
        for m in pattern.finditer(source):
            func = _find_enclosing_action(source, m.start())
            if func:
                reads.setdefault(func, set()).add(next(g for g in m.groups() if g))
    return reads


def _action_name_map() -> dict[str, str]:
    """Registered action name -> the name of the function that runs it.

    Read from the live registry, so a registration black split over lines or
    an alias (``action_x = action_y``) maps to the function the source
    scanners attribute reads to.
    """
    from agent.actions.registry import build_action_registry

    return build_action_registry().name_map()


# ── Check 1: what an action asks its step for ────────────────────────


def check_step_reads(flows: dict) -> list[LintResult]:
    """An action asks only for what its step lists: a context key in the step's
    ``context`` (or made by its pre_compute), a param the step states or the
    code defaults, an input the flow declares.

    Any other raises when the line runs (agent/step_view.py); this finds
    the line in the source, in every step that uses the action
    (agent/step_reads.py)."""
    from agent.actions.registry import build_action_registry
    from agent.step_reads import CONTEXT, INPUT, PARAM, reads_of

    registry = build_action_registry()
    missing = {
        CONTEXT: "asks for context key {!r}, which the step does not list "
        "(list it, or ask step_input.declares({!r}) where only some flows have it)",
        PARAM: "needs param {!r}, which the step does not state and the code "
        "does not default",
        INPUT: "asks for input {!r}, which the flow does not declare (declare "
        "it, or ask step_input.takes({!r}) where only some flows have it)",
    }
    results = []
    for flow_name, flow_def in _iter_flows(flows):
        inputs = _flow_input_keys(flow_def) | set(flow_def.get("projections") or {})
        for step_name, step_def in flow_def["steps"].items():
            action = step_def.get("action", "")
            if action in RUNTIME_ACTIONS or not registry.has(action):
                continue
            params = step_def.get("params") or {}
            listed = {
                CONTEXT: _declared_context(step_def)
                | AMBIENT_CONTEXT_KEYS
                | {p["output_key"] for p in step_def.get("pre_compute") or []},
                PARAM: set(params),
                INPUT: inputs,
            }
            for read in sorted(
                reads_of(registry.get(action), params),
                key=lambda r: (r.kind, r.key, r.where),
            ):
                if read.key in listed[read.kind]:
                    continue
                results.append(
                    LintResult(
                        level="ERROR",
                        flow=flow_name,
                        step=step_name,
                        check="undeclared_read",
                        message=f"action '{action}' ({read.where}) "
                        + missing[read.kind].format(read.key, read.key),
                    )
                )
    return results


# ── Check 2: Unguarded graph cycles ─────────────────────────────────


def check_unguarded_cycles(
    flows: dict,
    action_name_map: dict[str, str],
    internal_guards: dict[str, set[str]],
) -> list[LintResult]:
    """Detect cycles in step graphs that lack loop guards.

    A cycle is considered guarded if any of the following hold:
      - At least one step has a resolver condition referencing meta.attempt, OR
      - At least one step's action has an internal context-based counter guard
        (e.g., selection_turn in action_select_symbol_turn), OR
      - EVERY step in the cycle has at least one transition target OUTSIDE
        the cycle — meaning the cycle can always be exited from any member.
        This matches the common pattern where an LLM menu or rule-based
        resolver keeps looping until a "done"/"abandon" option is chosen.

    Unguarded cycles are WARNING; they may still be safe if bounded
    by LLM behavior, but deserve scrutiny.
    """
    results = []

    # Build set of function names that have internal guards
    guarded_funcs: set[str] = {
        func for func, counters in internal_guards.items() if counters
    }

    for flow_name, flow_def in _iter_flows(flows):
        steps = flow_def["steps"]
        adj = _build_adjacency(steps)
        cycles = _find_cycles(adj)

        for cycle in cycles:
            cycle_set = set(cycle)
            guarded = False

            for step_name in cycle:
                step_def = steps.get(step_name, {})

                # Check meta.attempt in resolver conditions
                for rule in step_def.get("resolver", {}).get("rules", []):
                    if "meta.attempt" in rule.get("condition", ""):
                        guarded = True
                        break

                # Check action-level internal guards
                if not guarded:
                    action = step_def.get("action", "")
                    func = action_name_map.get(action, "")
                    if func in guarded_funcs:
                        guarded = True

                if guarded:
                    break

            # Non-cyclic-exit check: if every cycle member can eventually
            # reach a step outside the cycle (via any path), the loop is
            # bounded — the flow can always escape. A cycle is unguarded
            # only when it's a terminal strongly-connected component with
            # no exit path at all.
            if not guarded:

                def _reaches_outside(start: str, cycle_set: set[str]) -> bool:
                    """True if any path from start leaves cycle_set."""
                    seen: set[str] = set()
                    stack = [start]
                    while stack:
                        node = stack.pop()
                        if node in seen:
                            continue
                        seen.add(node)
                        for t in adj.get(node, []):
                            if t not in cycle_set:
                                return True
                            stack.append(t)
                    return False

                if all(_reaches_outside(m, cycle_set) for m in cycle):
                    guarded = True

            if not guarded:
                cycle_str = " \u2192 ".join(cycle + [cycle[0]])
                results.append(
                    LintResult(
                        level="WARNING",
                        flow=flow_name,
                        step=cycle[0],
                        check="unguarded_cycle",
                        message=(
                            f"cycle {cycle_str} has no meta.attempt or "
                            f"action-level guard \u2014 potential infinite loop"
                        ),
                    )
                )

    return results


def _build_adjacency(steps: dict) -> dict[str, list[str]]:
    """Step adjacency list over every transition (resolver and turn)."""
    return {name: step_successors(step_def) for name, step_def in steps.items()}


def _find_cycles(adj: dict[str, list[str]]) -> list[list[str]]:
    """Find all simple cycles in a directed graph. Returns deduplicated cycles."""
    cycles: list[list[str]] = []
    visited: set[str] = set()

    def dfs(node: str, path: list[str], on_stack: set[str]) -> None:
        visited.add(node)
        on_stack.add(node)
        path.append(node)

        for neighbor in adj.get(node, []):
            if neighbor not in visited:
                dfs(neighbor, path, on_stack)
            elif neighbor in on_stack:
                cycle_start = path.index(neighbor)
                cycles.append(path[cycle_start:])

        path.pop()
        on_stack.discard(node)

    for node in adj:
        if node not in visited:
            dfs(node, [], set())

    # Deduplicate: normalize each cycle to start with its smallest element
    seen: set[tuple[str, ...]] = set()
    unique: list[list[str]] = []
    for cycle in cycles:
        min_idx = cycle.index(min(cycle))
        normalized = tuple(cycle[min_idx:] + cycle[:min_idx])
        if normalized not in seen:
            seen.add(normalized)
            unique.append(list(normalized))

    return unique


# ── Check 3: Publish/consume chain validation ────────────────────────


# Published by machinery (the runtime after inference steps; `events` by
# the mission loader) and read back by it, never by a flow declaration: a
# step that also lists one in `publishes` is not a dead channel.
_RUNTIME_KEYS = TURN_RUNTIME_KEYS | {"events"}


def _publish_selection(step_def: dict) -> str | None:
    """A menu turn's `publish_selection` key, if it declares one."""
    return ((step_def.get("turn") or {}).get("response") or {}).get("publish_selection")


def _step_publishes(step_def: dict, implicit: bool = True) -> set[str]:
    """Context keys a step publishes: its `publishes` and its menu turn's
    `publish_selection`; with ``implicit``, also what the runtime adds on its
    own (the inference keys, and `<selection>_arg` on a menu_compound turn).
    """
    turn = step_def.get("turn") or {}
    selection = _publish_selection(step_def)
    published = step_def.get("publishes") or []
    if not implicit:
        return {*published, *([selection] if selection else [])}
    return set(
        step_output_keys(
            published,
            step_def.get("action", ""),
            has_turn=bool(turn),
            selection=selection,
            compound=turn.get("response_shape") == "menu_compound",
        )
    )


# `context.get("x")` / `context["x"]` anywhere under agent/. Deliberately
# broad (an action's reads of its own context carry the `step_input.`
# prefix): for the dead-publish question we only need to know SOMETHING
# reads the key.
_PY_CONTEXT_READ_RE = re.compile(
    r"""context\.get\(\s*["'](\w+)["']|context\[\s*["'](\w+)["']"""
)


def _python_context_reads(agent_dir: Path) -> dict[str, set[str]]:
    """key -> set of agent/** files that read it out of a context dict."""
    reads: dict[str, set[str]] = {}
    if not agent_dir.exists():
        return reads
    for f in sorted(agent_dir.rglob("*.py")):
        if "__pycache__" in str(f):
            continue
        try:
            source = f.read_text()
        except OSError:
            continue
        for m in _PY_CONTEXT_READ_RE.finditer(source):
            key = m.group(1) or m.group(2)
            reads.setdefault(key, set()).add(f.as_posix())
    return reads


def _flow_reader_keys(
    flow_def: dict,
    name_map: dict[str, str],
    reads_by_func: dict[str, set[str]],
) -> set[str]:
    """Keys read by Python actions BOUND TO A STEP IN THIS FLOW.

    Scoping matters because sub-flows do not inherit the parent
    accumulator — execute_flow seeds every flow with `dict(inputs)`
    (runtime.py:279), and inputs come only from the calling step's
    input_map (runtime.py:757-775). So a reader in another flow can NEVER
    see this flow's key, and counting it as a consumer masks a real dead
    publish. That is how `file_ops.symbol_menu_options` hid: its reader
    action_select_symbol_turn is registered but bound to zero steps.
    """
    keys: set[str] = set()
    for step_def in (flow_def.get("steps") or {}).values():
        if not isinstance(step_def, dict):
            continue
        func = name_map.get(step_def.get("action", ""))
        if func:
            keys.update(reads_by_func.get(func, set()))
    return keys


def _condition_keys(condition: str, namespace: str) -> set[str]:
    """Keys of ``namespace`` (context / input) a resolver condition reads,
    in BOTH spellings.

    `context.foo` and `context.get('foo')` are both live in the tree, and a
    bare `context\\.(\\w+)` scan captures the literal word `get` from the
    second — so `project_ops.all_passed` linted as dead while its own
    resolver consumed it (project_ops.cue:322). Conditions route on flow
    inputs the same way (interact.cue: `input.get('charter_mode', '')`).
    """
    keys = set(re.findall(rf"{namespace}\.get\(\s*[\"'](\w+)[\"']", condition))
    keys.update(k for k in re.findall(rf"{namespace}\.(\w+)", condition) if k != "get")
    return keys


def _declared_consumers(flow_def: dict) -> set[str]:
    """Every context key this flow consumes through a DECLARED path.

    Declared means auditable from the flow definition alone: step context
    blocks, $refs, prompt template keys, resolver rule conditions, and the
    flow's own `returns` (which its caller consumes). This is the set a
    reader of the .cue can see; anything outside it is invisible to the
    flow layer, which is the whole point of the check.
    """
    consumed: set[str] = set()

    for spec in (flow_def.get("returns") or {}).values():
        src = spec.get("from", "") if isinstance(spec, dict) else ""
        if src.startswith("context."):
            # ROOT segment only. A returns entry may reach into the value —
            # research_gate exports `context.gate_results.verdict` — and
            # taking everything after the first dot yielded the dotted
            # sub-path, so the root key never matched a publisher and
            # `gate_results` linted as dead while being fully wired
            # (research_gate.cue:24-26, lifted at research_control_v3.cue:147).
            consumed.add(src.split(".")[1])

    for step_def in (flow_def.get("steps") or {}).values():
        if not isinstance(step_def, dict):
            continue
        consumed.update(_declared_context(step_def))
        consumed.update(_walk_refs(step_def, "context"))

        tpl = step_def.get("prompt_template") or {}
        consumed.update(tpl.get("context_keys") or [])
        consumed.update(tpl.get("input_keys") or [])

        for rule in (step_def.get("resolver") or {}).get("rules") or []:
            consumed.update(_condition_keys(str(rule.get("condition", "")), "context"))

    return consumed


# Actions that write the mission DOCUMENT wholesale (save_mission /
# push_event callers, curated from the census). A parallel branch runs
# behind ChildEffects where these RAISE at runtime; lint is the early
# signal. mission_apply / push_note (op-rewritten) are branch-safe and
# deliberately absent. Update when a new action gains a save_mission call.
MISSION_MUTATING_ACTIONS = frozenset(
    {
        "derive_research_goals",
        "parse_and_store_research_plan",
        "harvest_research_findings",
        "derive_extraction_goals",
        "pdf_extract_sweep_next",
        "reopen_extraction_goal",
    }
)


def check_parallel_branches(flows: dict) -> list[LintResult]:
    """Parallel steps: branch flows must exist; branch flows containing
    mission-mutating actions get a WARNING (the ChildEffects proxy is the
    runtime enforcement — this is the compile-time early signal)."""
    results: list[LintResult] = []
    for flow_name, flow_def in _iter_flows(flows):
        for step_name, step_def in (flow_def.get("steps") or {}).items():
            if step_def.get("action") != "parallel":
                continue
            for branch in step_def.get("branches") or []:
                target = branch.get("flow", "")
                target_def = flows.get(target)
                if target_def is None:
                    results.append(
                        LintResult(
                            level="ERROR",
                            flow=flow_name,
                            step=step_name,
                            check="parallel_branches",
                            message=f"parallel branch flow {target!r} not found",
                        )
                    )
                    continue
                for b_step, b_def in (target_def.get("steps") or {}).items():
                    if b_def.get("action") in MISSION_MUTATING_ACTIONS:
                        results.append(
                            LintResult(
                                level="WARNING",
                                flow=flow_name,
                                step=step_name,
                                check="parallel_branches",
                                message=(
                                    f"branch {target!r} step {b_step!r} uses "
                                    f"mission-mutating action "
                                    f"{b_def.get('action')!r} — it will RAISE "
                                    f"under ChildEffects at runtime"
                                ),
                            )
                        )
                    if b_def.get("tail_call"):
                        results.append(
                            LintResult(
                                level="ERROR",
                                flow=flow_name,
                                step=step_name,
                                check="parallel_branches",
                                message=(
                                    f"branch {target!r} step {b_step!r} "
                                    f"tail-calls — branches must end terminal; "
                                    f"the parent owns the return"
                                ),
                            )
                        )
    return results


def check_publish_consume_chains(flows: dict) -> list[LintResult]:
    """Verify required context keys have an upstream publisher (a step of the
    flow, the runtime after an inference step, or a flow input). Keys
    published and never consumed are check_dead_publishes' question.
    """
    results = []

    for flow_name, flow_def in _iter_flows(flows):
        steps = flow_def["steps"]
        available = _flow_input_keys(flow_def)
        for step_def in steps.values():
            available |= _step_publishes(step_def)

        # Required keys with no publisher
        for step_name, step_def in steps.items():
            for key in step_def.get("context", {}).get("required", []):
                if key not in available:
                    results.append(
                        LintResult(
                            level="ERROR",
                            flow=flow_name,
                            step=step_name,
                            check="required_key_no_publisher",
                            message=(
                                f"requires context key '{key}' but no step "
                                f"or input in this flow publishes it"
                            ),
                        )
                    )

    return results


# ── Check 3c: Dead publishes, with every legitimate path resolved ────
#
# This supersedes the INFO-level half of check_publish_consume_chains,
# which hedged every finding with "may be consumed by parent flow" and so
# emitted 108 unactionable notes that the CLI dropped below its
# ERROR/WARNING threshold. The signal was real and 100% invisible: it
# included `design_gate_feedback`, where the coherence gate named a
# specific defect and design_reconcile was never shown it, so every
# reconcile attempt ran blind and models DNF'd at the design gate on what
# looked like their own incapacity (fixed 2026-08-05).
#
# The fix is to resolve the paths that made it hedge — flow `returns`,
# prompt template keys, resolver conditions, runtime machinery, and reads
# from Python — so that what remains is genuinely unconsumed and can be
# stated plainly.


def check_dead_publishes(
    flows: dict, agent_dir: Path, name_map: dict[str, str] | None = None
) -> list[LintResult]:
    """Published context keys that nothing consumes.

    Two verdicts, because they call for different responses:

      dead_publish (WARNING)
          No consumer anywhere — not the flow layer, not Python. Either
          the key is vestigial and should go, or a consumer was meant to
          exist and does not. The second case is a silent data loss.

      context_key_python_only (INFO)
          The flow layer declares nothing, but Python reads it. It works,
          yet the wiring is invisible to anyone auditing the .cue, which
          is where the flow's data contract is supposed to be legible.
    """
    results: list[LintResult] = []
    py_reads = _python_context_reads(agent_dir)
    if name_map is None:
        name_map = _action_name_map()
    reads_by_func = _reads_by_action(agent_dir / "actions", _PY_CONTEXT_READ_RE)

    for flow_name, flow_def in _iter_flows(flows):
        consumed = _declared_consumers(flow_def)
        flow_inputs = _flow_input_keys(flow_def)
        in_flow_reads = _flow_reader_keys(flow_def, name_map, reads_by_func)

        published: dict[str, list[str]] = {}
        for step_name, step_def in (flow_def.get("steps") or {}).items():
            if not isinstance(step_def, dict):
                continue
            keys = _step_publishes(step_def, implicit=False)
            selection = _publish_selection(step_def)
            # `publish_selection: k` makes the runtime emit BOTH `k` (the
            # chosen option) and `k_arg` (that option's argument). When the
            # arg is consumed, the declaration is load-bearing and the bare
            # `k` is an unavoidable by-product, not a dead channel. Flagging
            # it would be pure noise: five of the six menu steps in the tree
            # are this shape (router/search/investigation/escalation/
            # context_request), each with a consumed `_arg`.
            if (
                selection
                and f"{selection}_arg" in consumed
                and selection not in (step_def.get("publishes") or [])
            ):
                keys.discard(selection)
            for key in keys:
                published.setdefault(key, []).append(step_name)

        for key, publishers in sorted(published.items()):
            if key in consumed or key in flow_inputs or key in _RUNTIME_KEYS:
                continue
            # Only a reader BOUND TO THIS FLOW counts. A reader elsewhere
            # cannot see the key at all (sub-flows get a fresh accumulator),
            # so treating it as a consumer would mask a dead publish.
            if key in in_flow_reads:
                where = ", ".join(sorted(py_reads.get(key, ()))[:2])
                results.append(
                    LintResult(
                        level="INFO",
                        flow=flow_name,
                        step=publishers[0],
                        check="context_key_python_only",
                        message=(
                            f"publishes '{key}'; no declaration in this flow "
                            f"consumes it, only Python does ({where}) — the "
                            f"wiring is invisible to a reader of the .cue"
                        ),
                    )
                )
            else:
                results.append(
                    LintResult(
                        level="WARNING",
                        flow=flow_name,
                        step=publishers[0],
                        check="dead_publish",
                        message=(
                            f"publishes '{key}' and NOTHING consumes it — no "
                            f"step context, $ref, prompt key, resolver "
                            f"condition, flow return, or Python read. Either "
                            f"drop it or wire the consumer that was intended"
                        ),
                    )
                )

    return results


# ── Check 3a: Pre-compute context refs must be declared ──────────────


def check_precompute_context_declared(flows: dict) -> list[LintResult]:
    """Flag pre_compute $refs to context.<key> the step doesn't declare.

    _build_step_input filters the accumulator to each step's declared context
    (required + optional) before pre_compute runs. A pre_compute that references
    context.<key> without declaring it therefore sees None — the formatter
    renders empty and the step runs on missing data, silently, with no error.

    Regression guard: ops_task.run_checks referenced
    context.mission.task_definition.completion_criteria in a pre_compute but
    declared only validation_strategy, so it rendered an empty
    definition-of-done and bypassed the completion gate entirely.
    """
    results = []
    for flow_name, flow_def in _iter_flows(flows):
        for step_name, step_def in flow_def["steps"].items():
            declared = _declared_context(step_def) | AMBIENT_CONTEXT_KEYS
            # Pre-compute params only (input_map refs resolve against the
            # tail-call/sub-flow namespace, not this step's filtered context).
            for pc in step_def.get("pre_compute", []):
                for v in (pc.get("params", {}) or {}).values():
                    if not (isinstance(v, dict) and "$ref" in v):
                        continue
                    ref = v["$ref"]
                    if not (isinstance(ref, str) and ref.startswith("context.")):
                        continue
                    key = ref.split(".")[1]
                    if key not in declared:
                        results.append(
                            LintResult(
                                level="ERROR",
                                flow=flow_name,
                                step=step_name,
                                check="precompute_context_undeclared",
                                message=(
                                    f"pre_compute references 'context.{key}' but "
                                    f"the step declares only "
                                    f"{sorted(declared - AMBIENT_CONTEXT_KEYS) or '(none)'}; "
                                    f"the context filter hides it and the $ref "
                                    f"resolves to None"
                                ),
                            )
                        )
    return results


def check_prompt_context_keys_declared(flows: dict) -> list[LintResult]:
    """Flag prompt_template.context_keys the step's context does not deliver.

    The legacy prompt renders from the step's filtered context: declared
    keys (required + optional), its own pre_compute outputs, and the
    ambient keys. A context key the template names outside that set renders
    empty on every run, whatever the accumulator holds — the shape of the
    discover loops' `prior_queries`, which load_history published and
    refine_queries never saw.

    Reported as ERROR.
    """
    results = []
    for flow_name, flow_def in _iter_flows(flows):
        for step_name, step_def in flow_def["steps"].items():
            keys = (step_def.get("prompt_template") or {}).get("context_keys") or []
            delivered = _declared_context(step_def) | AMBIENT_CONTEXT_KEYS
            delivered |= {
                pc.get("output_key") for pc in step_def.get("pre_compute") or []
            }
            for key in keys:
                if key in delivered:
                    continue
                results.append(
                    LintResult(
                        level="ERROR",
                        flow=flow_name,
                        step=step_name,
                        check="prompt_context_key_undeclared",
                        message=(
                            f"prompt_template.context_keys names '{key}' but "
                            f"the step neither declares it in context nor "
                            f"computes it in pre_compute; the context filter "
                            f"hides it and the prompt renders it empty"
                        ),
                    )
                )
    return results


# ── Check 3b: Path-reachability of required context ──────────────────


# Short-circuit evaluation states for resolver rule conditions.
# TRUE: this rule fires on the current path — subsequent rules don't.
# FALSE: this rule can't fire — skip, continue to next rule.
# UNKNOWN: could fire or not — the rule's target is possible, and so
#   are subsequent rules (because if UNKNOWN doesn't fire at runtime,
#   the next rule gets evaluated).
_COND_TRUE = "TRUE"
_COND_FALSE = "FALSE"
_COND_UNKNOWN = "UNKNOWN"

# Condition shapes we can evaluate statically. All others are UNKNOWN.
_COND_CONTEXT_GET = re.compile(r"""^\s*context\.get\(\s*['"]([^'"]+)['"]\s*\)\s*$""")
_COND_NOT_CONTEXT_GET = re.compile(
    r"""^\s*not\s+context\.get\(\s*['"]([^'"]+)['"]\s*\)\s*$"""
)


def _evaluate_condition(cond: str, published: frozenset[str]) -> str:
    """Evaluate a resolver rule condition against the known-published set.

    Returns one of ``_COND_TRUE`` / ``_COND_FALSE`` / ``_COND_UNKNOWN``.

    Supported shapes:
      * ``true`` — always fires.
      * ``context.get('X')`` — fires iff X is in ``published``. When X
        is not published along the path being walked, the branch is
        statically unreachable and the walker can skip it.
      * ``not context.get('X')`` — inverse.

    Any other shape (conditions involving step result fields,
    comparisons, boolean composition) is reported as UNKNOWN. The
    walker treats UNKNOWN as "might fire" — the target is explored,
    and subsequent rules are also explored (since at runtime the
    condition may evaluate false and the next rule gets its chance).
    This preserves soundness: real paths are never pruned, only
    provably-unreachable ones are.
    """
    cond = (cond or "").strip()
    if cond == "true":
        return _COND_TRUE

    m = _COND_CONTEXT_GET.match(cond)
    if m:
        key = m.group(1)
        return _COND_TRUE if key in published else _COND_FALSE

    m = _COND_NOT_CONTEXT_GET.match(cond)
    if m:
        key = m.group(1)
        return _COND_FALSE if key in published else _COND_TRUE

    return _COND_UNKNOWN


def _resolver_possible_targets(resolver: dict, published: frozenset[str]) -> list[str]:
    """Return transition targets reachable from a rule resolver given
    the currently published context, honoring rule order and short-
    circuit semantics (first TRUE rule wins, subsequent rules skipped).
    """
    targets: list[str] = []
    for rule in (resolver or {}).get("rules", []) or []:
        cond = rule.get("condition", "")
        t = rule.get("transition")
        if not t:
            continue
        state = _evaluate_condition(cond, published)
        if state == _COND_TRUE:
            targets.append(t)
            break  # short-circuit: subsequent rules don't run
        elif state == _COND_FALSE:
            continue
        else:
            # UNKNOWN: might fire at runtime, or might fall through.
            # Explore this target AND keep walking the remaining rules
            # because they're both possible.
            targets.append(t)
    return targets


def check_path_reachability(flows: dict) -> list[LintResult]:
    """Verify that on *every* execution path reaching step X, all of
    X's required context keys are produced by some earlier step — and,
    at every step that ends the flow, the keys its required `returns`
    resolve from (assemble_returns raises on a missing one).

    This is stronger than check_publish_consume_chains, which only
    verifies "some step in the flow publishes this key." That's
    insufficient: the post-a85 diagnose_issue trace showed pick_action
    routing __conclude__ → end_session → compile_diagnosis, where
    compile_diagnosis needs `hypotheses`, which only force_conclude
    publishes — but force_conclude wasn't on that path. The flow
    compiled clean, per-step existence passed, but the execution
    crashed at runtime with MissingContextError.

    Algorithm: DFS from flow.entry, tracking the accumulated set of
    keys published by steps visited so far. When we arrive at a step,
    any of its required keys not in the accumulated set is a gap.
    The (step, frozen-published-set) tuple is memoized to keep the
    walk tractable on flows with cycles — once we've certified a
    state, we don't re-explore it.

    Flow inputs are seeded into the initial published set, since
    they're available throughout the flow. Ambient context keys
    (session_injections, inference_session_id) are also seeded
    because the runtime treats them as flow-wide regardless of
    whether any step publishes them.

    Rule-resolver branches are evaluated via _evaluate_condition so
    branches guarded on ``context.get('X')`` are only considered
    reachable when X has actually been published along the current
    path. This is the difference between "publisher exists somewhere
    in the flow" and "publisher has run by the time we get here."
    """
    results: list[LintResult] = []

    for flow_name, flow_def in _iter_flows(flows):
        steps = flow_def["steps"]
        entry = flow_def.get("entry")
        if not entry or entry not in steps:
            continue

        seed = set(_flow_input_keys(flow_def)) | AMBIENT_CONTEXT_KEYS

        def publishes_of(step_name: str) -> set[str]:
            return _step_publishes(steps.get(step_name, {}))

        def required_of(step_name: str) -> set[str]:
            step = steps.get(step_name, {})
            return set((step.get("context") or {}).get("required", []) or [])

        # A required return's context key -> the return fields it feeds.
        return_keys: dict[str, list[str]] = {}
        for name, spec in (flow_def.get("returns") or {}).items():
            namespace, _, path = spec["from"].partition(".")
            if namespace == "context" and not spec.get("optional"):
                return_keys.setdefault(path.split(".")[0], []).append(name)

        def successors_of(step_name: str, published: frozenset[str]) -> list[str]:
            # Rule targets go through condition evaluation; every other
            # edge (menu resolver, turn transitions) is always possible.
            step = steps.get(step_name, {})
            targets = _resolver_possible_targets(step.get("resolver") or {}, published)
            targets.extend(
                target
                for field, target in step_transitions(step)
                if not field.startswith("resolver.rules")
            )
            return targets

        # Per-flow gap set: (step, missing_keys_tuple) → sample_path.
        # Deduplicated so a cycle doesn't produce thousands of identical
        # findings.
        gaps: dict[tuple[str, tuple[str, ...]], tuple[str, ...]] = {}
        return_gaps: dict[tuple[str, tuple[str, ...]], tuple[str, ...]] = {}
        visited: set[tuple[str, frozenset]] = set()

        def walk(step_name: str, published: frozenset, path: tuple[str, ...]) -> None:
            key = (step_name, published)
            if key in visited:
                return
            visited.add(key)

            if step_name not in steps:
                # Transition target to a step that doesn't exist — a
                # separate check flags this; skip to avoid noise here.
                return

            req = required_of(step_name)
            missing = tuple(sorted(req - published))
            if missing:
                gap_key = (step_name, missing)
                if gap_key not in gaps:
                    gaps[gap_key] = path + (step_name,)

            new_published = published | publishes_of(step_name)
            if steps[step_name].get("terminal") or steps[step_name].get("tail_call"):
                lost = tuple(
                    sorted(
                        field
                        for key, fields in return_keys.items()
                        if key not in new_published
                        for field in fields
                    )
                )
                if lost:
                    return_gaps.setdefault((step_name, lost), path + (step_name,))
            for succ in successors_of(step_name, new_published):
                walk(succ, new_published, path + (step_name,))

        walk(entry, frozenset(seed), ())

        for (step_name, missing), sample_path in gaps.items():
            results.append(
                LintResult(
                    level="ERROR",
                    flow=flow_name,
                    step=step_name,
                    check="required_key_not_reachable",
                    message=(
                        f"required context {list(missing)} not published on "
                        f"every path reaching this step. Example gap path: "
                        f"{' -> '.join(sample_path)}"
                    ),
                )
            )
        for (step_name, lost), sample_path in return_gaps.items():
            results.append(
                LintResult(
                    level="ERROR",
                    flow=flow_name,
                    step=step_name,
                    check="required_return_not_reachable",
                    message=(
                        f"required returns {list(lost)} have no value on every "
                        f"path ending here, so the flow would fail at its end. "
                        f"Example gap path: {' -> '.join(sample_path)}"
                    ),
                )
            )

    return results


# ── Check 5: Unused optional inputs ──────────────────────────────────


_TEMPLATE_REF_RE = re.compile(r"\{input\.(\w+)")


def _step_template_ids(step_def: dict) -> set[str]:
    """Prompt ids this step renders: the legacy template plus every turn
    section template."""
    ids: set[str] = set()
    tpl = (step_def.get("prompt_template") or {}).get("template")
    if isinstance(tpl, str) and tpl:
        ids.add(tpl)
    for section in (step_def.get("turn") or {}).get("sections") or []:
        if isinstance(section, dict):
            t = section.get("template")
            if isinstance(t, str) and t:
                ids.add(t)
    return ids


def _template_input_refs(step_def: dict, prompts_dir: Path) -> set[str]:
    """input.* keys a step's PROMPT FILES interpolate.

    The third consumption path, and the one that made this check
    unreadable: prompts/patch/change_spec.yaml is literally
    `{input.change_spec}`, so `patch` reads that input on every rewrite
    turn while the flow definition mentions it nowhere. Judging a flow
    input by the .cue alone declares live data dead.
    """
    refs: set[str] = set()
    for tid in _step_template_ids(step_def):
        path = prompts_dir / f"{tid}.yaml"
        try:
            refs.update(_TEMPLATE_REF_RE.findall(path.read_text()))
        except OSError:
            continue
    return refs


def check_unused_optional_inputs(
    flows: dict,
    prompts_dir: Path | None = None,
    action_dir: Path | None = None,
    name_map: dict[str, str] | None = None,
) -> list[LintResult]:
    """Warn about flow optional inputs that no step references.

    An optional input that nothing reads is dead weight in the flow
    definition and a signal that something was renamed or removed
    without updating the input declaration.
    """
    results = []
    prompts_dir = Path(prompts_dir or _prompts_dir())
    action_dir = Path(action_dir or Path(_agent_dir()) / "actions")
    if name_map is None:
        name_map = _action_name_map()
    input_reads = _reads_by_action(action_dir, _ACTION_INPUT_GET)

    for flow_name, flow_def in _iter_flows(flows):
        optional_inputs = set(flow_def.get("input", {}).get("optional", []))
        if not optional_inputs:
            continue

        referenced: set[str] = set()
        for step_name, step_def in flow_def["steps"].items():
            referenced.update(_extract_input_refs(step_def))
            referenced.update(_template_input_refs(step_def, prompts_dir))
            # A flow's inputs SEED the accumulator — execute_flow starts with
            # `accumulator=dict(inputs)` (runtime.py:279) — so an input is
            # also readable as a context key of the same name, and a step
            # declaring it in context.required/optional consumes it just as
            # surely as an `input.` $ref. Missing this called `patch.mode`
            # unused while patch.cue:154 declares it.
            referenced.update(_declared_context(step_def))
            func = name_map.get(step_def.get("action", ""))
            if func:
                referenced.update(input_reads.get(func, set()))

        unused = optional_inputs - referenced
        for inp in sorted(unused):
            results.append(
                LintResult(
                    level="INFO",
                    flow=flow_name,
                    step=None,
                    check="unused_optional_input",
                    message=(
                        f"accepts optional input '{inp}' " f"but no step references it"
                    ),
                )
            )

    return results


# ── Check 6: Prompt conventions ──────────────────────────────────────


def check_prompt_conventions(flows: dict, prompts_dir: Path) -> list[LintResult]:
    """Refuse a parsed step's prompt without its ✅/❌ output examples, and a
    prompt that two steps declare differently.

    Whether a step's output is parsed is the step's own declaration,
    ``prompt_template.output`` (flows/shared/flow.cue #PromptTemplate).
    PROMPTING_CONVENTIONS.md §2 requires a ✅ CORRECT and a ❌ WRONG example
    in every prompt whose output a parser reads (ERROR); free text is exempt
    (§5), since examples would shape the analysis itself. A prompt named by
    steps that declare different outputs is an ERROR at each of them: one
    prompt cannot be both. A missing template file is a WARNING.
    """
    results = []
    # template -> output -> the (flow, step)s that declare it
    declared: dict[str, dict[str, list[tuple[str, str]]]] = {}

    for flow_name, flow_def in _iter_flows(flows):
        for step_name, step_def in flow_def["steps"].items():
            if step_def.get("action") != "inference":
                continue

            pt = step_def.get("prompt_template", {})
            template_path = pt.get("template", "")
            if not template_path:
                continue
            output = pt["output"]
            declared.setdefault(template_path, {}).setdefault(output, []).append(
                (flow_name, step_name)
            )

            prompt_file = prompts_dir / f"{template_path}.yaml"
            if not prompt_file.exists():
                results.append(
                    LintResult(
                        level="WARNING",
                        flow=flow_name,
                        step=step_name,
                        check="prompt_template_missing",
                        message=(
                            f"references prompt template "
                            f"'{template_path}' but file not found"
                        ),
                    )
                )
                continue

            if output == "free_text":
                continue

            prompt_text = prompt_file.read_text()
            has_correct = "\u2705" in prompt_text or "CORRECT" in prompt_text
            has_wrong = "\u274c" in prompt_text or "WRONG" in prompt_text

            if not has_correct:
                results.append(
                    LintResult(
                        level="ERROR",
                        flow=flow_name,
                        step=step_name,
                        check="prompt_missing_correct_example",
                        message=(
                            f"prompt '{template_path}' missing "
                            f"\u2705 CORRECT output example"
                        ),
                    )
                )

            if not has_wrong:
                results.append(
                    LintResult(
                        level="ERROR",
                        flow=flow_name,
                        step=step_name,
                        check="prompt_missing_wrong_example",
                        message=(
                            f"prompt '{template_path}' missing "
                            f"\u274c WRONG output example"
                        ),
                    )
                )

    for template_path, by_output in declared.items():
        if len(by_output) < 2:
            continue
        for output, places in by_output.items():
            others = "; ".join(
                f"'{o}' at " + ", ".join(f"{f}.{s}" for f, s in where)
                for o, where in by_output.items()
                if o != output
            )
            for flow_name, step_name in places:
                results.append(
                    LintResult(
                        level="ERROR",
                        flow=flow_name,
                        step=step_name,
                        check="prompt_output_conflict",
                        message=(
                            f"prompt '{template_path}' is declared output "
                            f"'{output}' here and {others}"
                        ),
                    )
                )

    return results


# ── Check 7: Resolver conventions ────────────────────────────────────


def check_resolver_conventions(flows: dict) -> list[LintResult]:
    """Warn about resolver anti-patterns.

    - Rule conditions doing string-match on result.text (should use a menu turn)
    - Fallthrough catch-all rule that isn't last
    - Conditions referencing result keys from a noop action
    """
    results = []

    for flow_name, flow_def in _iter_flows(flows):
        for step_name, step_def in flow_def["steps"].items():
            resolver = step_def.get("resolver", {})
            rules = resolver.get("rules", [])
            if not rules:
                continue

            action = step_def.get("action", "")

            for i, rule in enumerate(rules):
                cond = rule.get("condition", "")

                # Anti-pattern: string match on result.text
                if "result.text" in cond:
                    results.append(
                        LintResult(
                            level="WARNING",
                            flow=flow_name,
                            step=step_name,
                            check="string_match_in_result_text",
                            message=(
                                f"rule condition uses string match on "
                                f"result.text ({cond[:60]}) \u2014 "
                                f"use a menu turn instead"
                            ),
                        )
                    )

                # Anti-pattern: catch-all "true" not in last position
                if cond == "true" and i < len(rules) - 1:
                    results.append(
                        LintResult(
                            level="WARNING",
                            flow=flow_name,
                            step=step_name,
                            check="catch_all_not_last",
                            message=(
                                f"catch-all condition 'true' is rule "
                                f"{i + 1}/{len(rules)} \u2014 rules after "
                                f"it are unreachable"
                            ),
                        )
                    )

                # Anti-pattern: noop action with result.X conditions
                if action == "noop" and "result." in cond:
                    results.append(
                        LintResult(
                            level="WARNING",
                            flow=flow_name,
                            step=step_name,
                            check="noop_result_condition",
                            message=(
                                f"noop action but condition references "
                                f"result ({cond[:60]}) \u2014 noop result "
                                f"is always empty"
                            ),
                        )
                    )

    return results


# The controller step that evaluates a flow set's phase rules, and the
# condition its resolver routes on.
_CHECK_PHASE_ACTION = "check_pipeline_phase"
_PHASE_ROUTE = re.compile(r"""result\.phase\s*[!=]=\s*['"]([a-z][a-z0-9_]*)['"]""")


def check_flow_set_phases(flows: dict) -> list[LintResult]:
    """Every phase a flow set's controller routes on is a phase its rules
    return (flows/<set>/set.cue): a routed name that no rule returns is a
    route that never fires, and a renamed phase leaves the controller
    routing on the old name."""
    results = []
    for set_name, spec in sorted((flows.get("flow_sets") or {}).items()):
        entry = spec.get("entry_flow", "")
        controller = flows.get(entry)
        if not is_flow(controller):
            continue  # cue-compile refuses an entry flow that is not a flow
        declared = {rule.get("phase") for rule in spec.get("phases") or []}
        for step_name, step_def in controller["steps"].items():
            if step_def.get("action") != _CHECK_PHASE_ACTION:
                continue
            for rule in (step_def.get("resolver") or {}).get("rules") or []:
                for phase in _PHASE_ROUTE.findall(rule.get("condition", "")):
                    if phase not in declared:
                        results.append(
                            LintResult(
                                level="ERROR",
                                flow=entry,
                                step=step_name,
                                check="flow_set_phase",
                                message=(
                                    f"routes on phase '{phase}', which flow set "
                                    f"'{set_name}' never returns (its phases: "
                                    f"{', '.join(sorted(declared))})"
                                ),
                            )
                        )
    return results


def check_flow_set_phases_routed(flows: dict) -> list[LintResult]:
    """Every phase a flow set's rules return (flows/<set>/set.cue) is routed
    by its controller's check-phase step: an unrouted phase falls to the
    step's catch-all, and the mission loops on whatever that is (removing
    the `test_suite` or `polish` route from all four code_core controllers
    once failed no test)."""
    results = []
    for set_name, spec in sorted((flows.get("flow_sets") or {}).items()):
        entry = spec.get("entry_flow", "")
        controller = flows.get(entry)
        if not is_flow(controller):
            continue  # cue-compile refuses an entry flow that is not a flow
        declared = {rule.get("phase") for rule in spec.get("phases") or []}
        for step_name, step_def in controller["steps"].items():
            if step_def.get("action") != _CHECK_PHASE_ACTION:
                continue
            routed = {
                phase
                for rule in (step_def.get("resolver") or {}).get("rules") or []
                for phase in _PHASE_ROUTE.findall(rule.get("condition", ""))
            }
            for phase in sorted(declared - routed - {None}):
                results.append(
                    LintResult(
                        level="ERROR",
                        flow=entry,
                        step=step_name,
                        check="flow_set_phase_unrouted",
                        message=(
                            f"flow set '{set_name}' returns phase '{phase}', which "
                            f"this step does not route: it falls to the catch-all"
                        ),
                    )
                )
    return results


# A parent's resolver condition on its sub-flow's status.
_STATUS_ROUTE = re.compile(r"""result\.status\s*[!=]=\s*['"]([^'"]+)['"]""")


def subflow_statuses(child: dict) -> set[str]:
    """Every ``result.status`` a parent can see from ``child`` run as a
    sub-flow (runtime._execute_sub_flow): a terminal's declared status, a
    tail-call step's declared status or ``"tail_call"``, a terminal action's
    ``params.return_status`` (the action's result status wins the merge), and
    ``"failed"``, which the runtime returns when the child raises."""
    found = {"failed"}
    for step_def in child["steps"].values():
        if step_def.get("terminal"):
            found.add(step_def.get("status") or "completed")
        elif step_def.get("tail_call"):
            found.add(step_def.get("status") or "tail_call")
        else:
            continue
        returned = (step_def.get("params") or {}).get("return_status")
        if isinstance(returned, str):
            found.add(returned)
    return found


def check_subflow_status_routes(flows: dict) -> list[LintResult]:
    """Every status an ``action: "flow"`` step routes on is one its child can
    return: a route on a status the child never ends with never fires, and
    the step's catch-all takes the case instead (file_ops reported every
    completed nested diagnosis as a failure that way)."""
    results = []
    for flow_name, flow_def in _iter_flows(flows):
        for step_name, step_def in flow_def["steps"].items():
            child = (
                flows.get(step_def.get("flow"))
                if step_def.get("action") == "flow"
                else None
            )
            if not is_flow(child):
                continue
            returned = subflow_statuses(child)
            for rule in (step_def.get("resolver") or {}).get("rules") or []:
                for status in _STATUS_ROUTE.findall(rule.get("condition", "")):
                    if status not in returned:
                        results.append(
                            LintResult(
                                level="ERROR",
                                flow=flow_name,
                                step=step_name,
                                check="subflow_status_route",
                                message=(
                                    f"routes on status '{status}', which sub-flow "
                                    f"'{step_def['flow']}' never returns (it returns: "
                                    f"{', '.join(sorted(returned))})"
                                ),
                            )
                        )
    return results


def check_menu_reply_limits(flows: dict) -> list[LintResult]:
    """Every menu turn states its reply's limit, ``config.max_tokens``
    (operator, 2026-12-14). A menu reply is a pick with at most a short
    argument: a file's text comes from a following code turn, never from the
    menu (flows/shared/turn.cue #MenuResponse). A menu that stated no limit
    ran at the server's default, the whole window (113k to 393k tokens), so
    one runaway reply cost that much per attempt. No limit is an ERROR."""
    results = []
    for flow_name, flow_def in _iter_flows(flows):
        for step_name, step_def in flow_def["steps"].items():
            turn = step_def.get("turn")
            if not turn or turn.get("response_shape") not in MENU_SHAPES:
                continue
            if "max_tokens" in (turn.get("config") or {}):
                continue
            results.append(
                LintResult(
                    level="ERROR",
                    flow=flow_name,
                    step=step_name,
                    check="menu_reply_limit",
                    message=(
                        "menu turn states no reply limit: set config.max_tokens "
                        "well above its longest reply (flows/shared/turn.cue "
                        "#MenuResponse)"
                    ),
                )
            )
    return results


def check_projections(flows: dict) -> list[LintResult]:
    """Every declared projection can be built wherever its flow is entered.

    execute_flow builds them on every route (agent/projections.py
    build_projections), so what is left to prove is the declaration: its
    materializer exists, its params read inputs the flow declares, and no
    call site hands the flow a value under the projection's name, which
    would be replaced."""
    from agent.projections import MATERIALIZER_REGISTRY

    results = []

    def refuse(flow: str, step: str | None, message: str) -> None:
        results.append(
            LintResult(
                level="ERROR", flow=flow, step=step, check="projection", message=message
            )
        )

    declared: dict[str, set[str]] = {}
    for flow_name, flow_def in _iter_flows(flows):
        views = flow_def.get("projections") or {}
        declared[flow_name] = set(views)
        inputs = flow_def.get("input") or {}
        accepted = {*(inputs.get("required") or []), *(inputs.get("optional") or [])}
        for name, spec in views.items():
            if spec["materializer"] not in MATERIALIZER_REGISTRY:
                refuse(
                    flow_name,
                    None,
                    f"projection '{name}': no materializer named "
                    f"'{spec['materializer']}' (agent/projections.py)",
                )
            for ref in (spec.get("params") or {}).values():
                path = ref.get("$ref", "") if isinstance(ref, dict) else ""
                if path.startswith("input.") and path.split(".")[1] not in accepted:
                    refuse(
                        flow_name,
                        None,
                        f"projection '{name}' reads {path}, which the flow does "
                        "not declare as an input",
                    )

    for flow_name, flow_def in _iter_flows(flows):
        for step_name, step_def in flow_def["steps"].items():
            for target, handed in _handed(step_def):
                for name in sorted(declared.get(target, set()) & handed):
                    refuse(
                        flow_name,
                        step_name,
                        f"hands it '{name}', a projection '{target}' builds itself: "
                        "drop it from the input_map",
                    )
    return results


def _handed(step_def: dict) -> list[tuple[str, set[str]]]:
    """(flow, the input names it is handed) for every call the step makes. A
    sub-flow step's params are inputs too; a computed tail call is one call to
    each of its ``targets``."""
    calls = []
    if step_def.get("action") == "flow":
        handed = {**(step_def.get("input_map") or {}), **(step_def.get("params") or {})}
        calls.append((step_def.get("flow"), set(handed)))
    for branch in step_def.get("branches") or []:
        calls.append((branch["flow"], set(branch.get("input_map") or {})))
    if tail := step_def.get("tail_call"):
        common = set(tail.get("input_map") or {})
        if isinstance(tail["flow"], str):
            calls.append((tail["flow"], common))
        for target, more in (tail.get("targets") or {}).items():
            calls.append((target, common | set(more)))
    return calls


def check_flow_inputs(flows: dict, prompts_dir: Path | None = None) -> list[LintResult]:
    """Every call hands a flow only inputs the flow declares (execute_flow
    refuses any other), and a flow reads only its own."""
    results = []
    prompts_dir = Path(prompts_dir or _prompts_dir())
    declared = {n: _flow_input_keys(d) for n, d in _iter_flows(flows)}

    def refuse(flow: str, step: str | None, message: str) -> None:
        results.append(LintResult("ERROR", flow, step, "undeclared_input", message))

    for flow_name, flow_def in _iter_flows(flows):
        readable = declared[flow_name] | set(flow_def.get("projections") or {})
        for step_name, step_def in flow_def["steps"].items():
            for target, handed in _handed(step_def):
                if target not in declared:
                    refuse(flow_name, step_name, f"calls '{target}', which is no flow")
                elif extra := sorted(handed - declared[target]):
                    refuse(
                        flow_name,
                        step_name,
                        f"hands '{target}' {extra}, which it does not declare as "
                        "inputs",
                    )
            tail = step_def.get("tail_call") or {}
            if tail and not isinstance(tail["flow"], str) and not tail.get("targets"):
                refuse(
                    flow_name,
                    step_name,
                    "computes its tail call's flow and lists no targets "
                    "(flows/shared/flow.cue #TailCall)",
                )
            # A tail call's refs resolve against what the flow holds when it
            # ends (agent/loop.py _resolve_tail_call), an input among it.
            body = {k: v for k, v in step_def.items() if k != "tail_call"}
            read = _extract_input_refs(body) | _template_input_refs(body, prompts_dir)
            read |= _walk_refs(tail, "input")
            for key in sorted(read - readable):
                refuse(
                    flow_name,
                    step_name,
                    f"reads input '{key}', which the flow does not declare",
                )
    return results


def _section_source(section: dict) -> str:
    """What a compiled section shows, for a finding: its ref's path, its
    template's id, its literal's opening, or "" for what the renderer makes."""
    source = section.get("ref") or section.get("template") or section.get("literal")
    if isinstance(source, dict):
        source = source.get("$ref")
    return str(source or "")[:60]


def check_section_absence(flows: dict) -> list[LintResult]:
    """Every turn section says what an empty value is: ``required`` (the step
    fails) or ``absent_means`` (it is left out, for the stated reason).
    Neither, or both, is an ERROR (agent/models.py section_absence_fault); a
    statement that begins UNDECIDED: is a WARNING until someone settles it."""
    results = []
    for flow_name, flow_def in _iter_flows(flows):
        for step_name, step_def in flow_def["steps"].items():
            for section in (step_def.get("turn") or {}).get("sections") or []:
                absent = section.get("absent_means")
                source = _section_source(section)
                name = section_label(section.get("type", ""), section.get("title"))
                name += f" from {source!r}" if source else ""
                fault = section_absence_fault(section.get("required"), absent)
                if fault:
                    level, check = "ERROR", "section_absence"
                    message = f"section {name} {fault}"
                elif absent and absent.startswith(UNDECIDED_ABSENCE):
                    level, check = "WARNING", "section_absence_undecided"
                    message = f"section {name} is not settled: {absent}"
                else:
                    continue
                results.append(
                    LintResult(
                        level=level,
                        flow=flow_name,
                        step=step_name,
                        check=check,
                        message=message,
                    )
                )
    return results


# ── Shared helpers ───────────────────────────────────────────────────


def _iter_flows(flows: dict):
    """Yield (flow_name, flow_def) for the flow definitions in ``flows``."""
    for flow_name, flow_def in sorted(flows.items()):
        if is_flow(flow_def):
            yield flow_name, flow_def


def step_transitions(step_def: dict) -> list[tuple[str, str]]:
    """Every statically known transition target of one compiled step, as
    ``(field, target)`` pairs, the field naming where the target is written.

    Covers rule-resolver transitions and a turn's ``transitions``
    (default, no_answer, options). Flow names (sub-flow, tail call, branches) are not
    step targets. `cue-compile` checks every target exists; the lint graph
    checks walk the same edges.
    """
    found: list[tuple[str, str]] = []
    resolver = step_def.get("resolver") or {}
    for i, rule in enumerate(resolver.get("rules") or []):
        if rule.get("transition"):
            found.append((f"resolver.rules[{i}].transition", rule["transition"]))
    transitions = (step_def.get("turn") or {}).get("transitions") or {}
    for field in ("default", "no_answer"):
        if transitions.get(field):
            found.append((f"turn.transitions.{field}", transitions[field]))
    for key, target in (transitions.get("options") or {}).items():
        if target:
            found.append((f"turn.transitions.options.{key}", target))
    return found


def step_successors(step_def: dict) -> list[str]:
    """The step names a compiled step can transition to (see step_transitions)."""
    return [target for _, target in step_transitions(step_def)]


def _declared_context(step_def: dict) -> set[str]:
    """The context keys a step declares (required + optional)."""
    ctx = step_def.get("context") or {}
    return set(ctx.get("required") or []) | set(ctx.get("optional") or [])


def _flow_input_keys(flow_def: dict) -> set[str]:
    """Get all input key names (required + optional) for a flow."""
    inp = flow_def.get("input", {})
    return set(inp.get("required", []) + inp.get("optional", []))


def _walk_refs(node: Any, namespace: str) -> set[str]:
    """Every `{"$ref": "<namespace>.KEY"}` anywhere under ``node``.

    Recursive on purpose. The hand-rolled extractors this replaces only
    looked at TOP-LEVEL dict values in params / input_map /
    pre_compute.params, so any $ref nested one level deeper was invisible:
      - inside a list — `commands: [{$ref: "input.run_command"}]`
        (interact.cue:97), which made a plainly-used input lint as unused
      - inside a `turn` block, where refs live under sections/response
      - inside a `fallback` chain on another $ref
    Reads the whole subtree instead of enumerating the shapes we
    remembered.
    """
    found: set[str] = set()
    prefix = f"{namespace}."
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith(prefix):
            # Root segment only: `context.mission.architecture` is a read
            # OF `mission`.
            found.add(ref[len(prefix) :].split(".")[0])
        for value in node.values():
            found |= _walk_refs(value, namespace)
    elif isinstance(node, list):
        for item in node:
            found |= _walk_refs(item, namespace)
    return found


def _extract_input_refs(step_def: dict) -> set[str]:
    """Every input.* this step reads, plus declared prompt input_keys."""
    refs = _walk_refs(step_def, "input")
    pt = step_def.get("prompt_template", {})
    for key in pt.get("input_keys", []):
        refs.add(key)
    for rule in (step_def.get("resolver") or {}).get("rules") or []:
        refs |= _condition_keys(str(rule.get("condition", "")), "input")
    return refs


# ── Strategy 8: every compiled flow loads into the Pydantic models ──


def check_pydantic_model_drift(flows: dict) -> list[LintResult]:
    """ERROR for each compiled flow that ``FlowDefinition`` rejects.

    The models are ``extra="forbid"`` at every depth, so a flow CUE accepts
    but Python does not (a field the models lack, a shape they type
    differently) fails here, as it would fail to load at agent start.
    """
    results: list[LintResult] = []
    for flow_name, flow_def in _iter_flows(flows):
        try:
            FlowDefinition.model_validate(flow_def)
        except ValidationError as e:
            results.append(
                LintResult(
                    level="ERROR",
                    flow=flow_name,
                    step=None,
                    check="pydantic_drift",
                    message=f"compiled flow does not load into FlowDefinition: {e}",
                )
            )
    return results


# ── Main ─────────────────────────────────────────────────────────────


# ── Check 9: Prompt text living in Python instead of the store ──────
#
# prompts/ is the auditable surface: a reviewer can diff it and a lint check
# can parse it. A prompt built from
# a string literal inside an action gets none of that, and the drift is
# gradual — each individual literal looks like a reasonable local choice.
#
# Two signals, both narrow enough to keep false positives near zero:
#   A. a literal bound to a prompt-ish NAME (*_prompt, *_instruction, ...)
#   B. a literal using the prompt-store interpolation syntax ({context.x})
# Docstrings are excluded structurally via AST rather than by heuristic.

_PROMPT_NAME_HINTS = (
    "prompt",
    "instruction",
    "template",
    "directive",
    "rubric",
    "brief",
    # Missing until 2026-08-05, which is exactly why
    # interactive_actions.OPERATOR_PERSONA — 1,511 chars, md5-keyed as a
    # static prefix like the rest — escaped the first sweep of this check.
    "persona",
)
_PROMPT_MIN_CHARS = 200
_INTERPOLATION_MIN_CHARS = 60


def _docstring_node_ids(tree: ast.AST) -> set[int]:
    """ids of Constant nodes that are docstrings, so they can be skipped."""
    out: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(
            node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            continue
        body = getattr(node, "body", None)
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            out.add(id(body[0].value))
    return out


def check_prompt_text_in_python(agent_dir: Path) -> list[LintResult]:
    """Flag prompt text embedded in Python rather than the prompts/ store."""
    results: list[LintResult] = []
    if not agent_dir.exists():
        return results

    for path in sorted(agent_dir.rglob("*.py")):
        # This module is tooling, not agent behaviour, and it necessarily
        # quotes the interpolation syntax it detects — it would flag itself.
        if "__pycache__" in str(path) or path.name == "flow_lint.py":
            continue
        try:
            source = path.read_text()
            tree = ast.parse(source)
        except (OSError, SyntaxError):
            continue

        docstrings = _docstring_node_ids(tree)
        flagged: set[int] = set()
        rel = path.relative_to(agent_dir.parent).as_posix()

        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Assign)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                continue
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if not any(h in n.lower() for n in names for h in _PROMPT_NAME_HINTS):
                continue
            text = node.value.value
            if len(text) < _PROMPT_MIN_CHARS:
                continue
            flagged.add(id(node.value))
            results.append(
                LintResult(
                    level="WARNING",
                    flow=rel,
                    step=f"line {node.lineno}",
                    check="prompt_text_in_python",
                    message=(
                        f"`{names[0]}` is {len(text)} chars of prompt text in "
                        f"Python — prompts/ is the auditable store, and text "
                        f"here is invisible to review and to the linter"
                    ),
                )
            )

        for node in ast.walk(tree):
            if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
                continue
            if id(node) in docstrings or id(node) in flagged:
                continue
            text = node.value
            if len(text) < _INTERPOLATION_MIN_CHARS:
                continue
            if "{context." not in text and "{input." not in text:
                continue
            results.append(
                LintResult(
                    level="WARNING",
                    flow=rel,
                    step=f"line {getattr(node, 'lineno', 0)}",
                    check="prompt_text_in_python",
                    message=(
                        "string literal uses prompt-store interpolation "
                        "syntax ({context.*}/{input.*}) outside prompts/ — "
                        "this is a prompt fragment in Python"
                    ),
                )
            )

    return results


_CLASS_DEF = re.compile(r"^class (\w+)\b", re.MULTILINE)


def check_duplicate_class_defs(agent_dir: Path) -> list[LintResult]:
    """Flag top-level class names defined in more than one file under agent/.

    Two modules each defining, say, FlowRuntimeError make an `except` or
    isinstance on one import silently miss instances of the other. Only
    top-level classes count (the `^class` anchor skips nested ones).
    """
    occurrences: dict[str, list[str]] = {}
    for path in sorted(agent_dir.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        try:
            source = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        rel = path.relative_to(agent_dir).as_posix()
        for m in _CLASS_DEF.finditer(source):
            occurrences.setdefault(m.group(1), []).append(rel)

    return [
        LintResult(
            level="WARNING",
            flow="(agent)",
            step=None,
            check="duplicate_class_def",
            message=(
                f"class '{name}' defined in {len(paths)} files: "
                f"{', '.join(sorted(paths))} — "
                "caller using one import will not catch instances from the other"
            ),
        )
        for name, paths in sorted(occurrences.items())
        if len(paths) > 1
    ]


def lint(
    compiled_path: str | None = None,
    action_dir: str | None = None,
    prompts_dir: str | None = None,
    verbose: bool = False,
) -> list[LintResult]:
    """Run all lint checks and return findings. The paths default to this
    repository's flows/compiled.json, agent/actions and prompts/."""
    compiled = Path(compiled_path or compiled_flows_path())
    if not compiled.exists():
        print(f"ERROR: {compiled} not found")
        sys.exit(1)

    with open(compiled) as f:
        flows = json.load(f)
    return lint_flows(flows, action_dir, prompts_dir, verbose)


def lint_flows(
    flows: dict,
    action_dir: str | None = None,
    prompts_dir: str | None = None,
    verbose: bool = False,
) -> list[LintResult]:
    """``lint`` over flows already read: the last step of `cue-compile`
    (agent/flow_compile.py) runs it on what it is about to write."""
    actions = Path(action_dir or Path(_agent_dir()) / "actions")
    prompts = Path(prompts_dir or _prompts_dir())

    # Build introspection data
    action_name_map = _action_name_map()
    internal_guards = _reads_by_action(actions, _ACTION_COUNTER)

    results: list[LintResult] = []

    # Strategy 1: an action asks only for what its step lists
    results.extend(check_step_reads(flows))

    # Strategy 2: Unguarded cycles
    results.extend(check_unguarded_cycles(flows, action_name_map, internal_guards))

    # Strategy 3: Publish/consume chains
    results.extend(check_publish_consume_chains(flows))
    # Parallel-branch ownership contract (branch flows exist, end terminal,
    # avoid mission-mutating actions)
    results.extend(check_parallel_branches(flows))
    results.extend(check_precompute_context_declared(flows))
    results.extend(check_prompt_context_keys_declared(flows))

    # Strategy 3c: Dead publishes (the design_gate_feedback class), and
    # keys the flow layer declares nothing about but Python reads.
    results.extend(check_dead_publishes(flows, actions.parent, action_name_map))

    # Strategy 3b: Path reachability of required context (stronger —
    # catches gaps where the publisher exists but isn't on the taken path)
    results.extend(check_path_reachability(flows))

    # Strategy 5: Unused optional inputs
    results.extend(
        check_unused_optional_inputs(flows, prompts, actions, action_name_map)
    )

    # Strategy 6: Prompt conventions
    results.extend(check_prompt_conventions(flows, prompts))

    # Strategy 7: Resolver conventions
    results.extend(check_resolver_conventions(flows))

    # Strategy 8: every flow loads into the Pydantic models
    results.extend(check_pydantic_model_drift(flows))

    # Strategy 9: Prompt text that has drifted out of the prompts/ store
    results.extend(check_prompt_text_in_python(actions.parent))

    # Strategy 10: one class name defined in two agent/ modules
    results.extend(check_duplicate_class_defs(actions.parent))

    # Strategy 11: controllers route only on phases their set declares,
    # and route every phase it declares
    results.extend(check_flow_set_phases(flows))
    results.extend(check_flow_set_phases_routed(flows))

    # Strategy 12: a sub-flow step routes only on statuses its child returns
    results.extend(check_subflow_status_routes(flows))

    # Strategy 13: every menu turn states its reply limit, or that a long
    # reply is expected
    results.extend(check_menu_reply_limits(flows))

    # Strategy 14: every declared projection can be built, and is built by
    # the flow that declares it
    results.extend(check_projections(flows))

    # Strategy 14a: a flow is handed, and reads, only the inputs it declares
    results.extend(check_flow_inputs(flows, prompts))

    # Strategy 15: every turn section says what an empty value is
    results.extend(check_section_absence(flows))

    if not verbose:
        results = [r for r in results if r.level != "INFO"]

    # Sort: ERROR first, then WARNING, then INFO; then by flow/step
    severity_order = {"ERROR": 0, "WARNING": 1, "INFO": 2}
    results.sort(
        key=lambda r: (
            severity_order.get(r.level, 3),
            r.flow,
            r.step or "",
        )
    )

    return results


def main() -> None:
    verbose = "--verbose" in sys.argv
    compiled = None
    for i, arg in enumerate(sys.argv):
        if arg == "--compiled" and i + 1 < len(sys.argv):
            compiled = sys.argv[i + 1]

    results = lint(compiled_path=compiled, verbose=verbose)

    errors = [r for r in results if r.level == "ERROR"]
    warnings = [r for r in results if r.level == "WARNING"]
    infos = [r for r in results if r.level == "INFO"]

    for r in results:
        print(r)

    print()
    print(f"{'=' * 60}")
    print(
        f"Lint: {len(errors)} errors, {len(warnings)} warnings"
        + (f", {len(infos)} info" if verbose else "")
    )

    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
