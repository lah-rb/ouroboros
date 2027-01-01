#!/usr/bin/env python3
"""Escalate probe: a real model through escalate's work → propose_fix →
draft_proposal → do_propose, entered the way a mission enters it today.

Why a seeded workspace. Every escalation on record (2026-12-05 to 12-12) was
started by file_ops' self_correct, and that hop was removed on 2026-12-12
(70110211; flows/code_core/file_ops.cue "Phase 3"). Escalate's callers now are
diagnose_issue's stuck-goal gate (a goal with two failed fix attempts),
project_ops' failed dependency install, and the regression sweep's common
cause; no recorded run since reached any of them (the lint-policy probe's
reruns live3/live4/live5 ran diagnose_issue 30 times and its gate never
fired). So this probe seeds the state the first of them escalates from:

- a three-file program with one real defect (restock() overwrites a stock
  count instead of adding to it) and the goal's check, check_restock.py, which
  fails on it with a real AssertionError;
- a code_core mission whose functional goal has two failed fix attempts on
  record (the gate's condition: agent/actions/diagnosis_session_actions.py
  action_goal_search_gate, "attempts >= 2"); web_research off, so the run is
  hermetic. No threshold is lowered and no knob is set: the gate is met by the
  goal's own record.

Then it runs the REAL compiled diagnose_issue flow from its entry, with the
inputs mission_control dispatches it with: search_gate (fires) → do_escalate
(the escalate sub-flow, every turn of it served by the model) →
store_search_findings. The run stops where the diagnosis would begin
(execute_flow's max_steps of 3 stops before diagnose_issue's start_session; its
sessions are released): what follows is not under test and would cost a dozen
turns. Whether the model picks propose_fix is the model's choice; --repeat
gives it several fresh tries.

    uv run python dev/escalate_probe/probe.py --check      # seeding + plumbing, no model
    uv run python dev/escalate_probe/probe.py --endpoint http://localhost:8008/graphql \\
        --work-dir ~/tmp/escalate_probe --run live1 [--repeat 3]

Per attempt it writes one JSONL row (<work-dir>/<run>/results.jsonl): the
escalate steps in order, each work pick (the step the menu routed to), whether
draft_proposal ran, what do_propose did (recorded, or the correction), every
model turn of the escalation (step, tokens, the max_tokens it was sent, cut or
not), the conclusion, and whether the program file was left as it was. The
workspace stays (<work-dir>/<run>/attempt-N) for `ouroboros.py history ls
--working-dir <it>`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from agent.effects.local import LocalEffects  # noqa: E402
from agent.effects.protocol import InferenceResult  # noqa: E402

# ── the seeded program ────────────────────────────────────────────────

INVENTORY = '''"""Stock levels for a small shop: item name -> units on hand."""


def restock(stock: dict[str, int], item: str, amount: int) -> dict[str, int]:
    """A new table with `amount` more units of `item` (a new item starts at 0)."""
    updated = dict(stock)
    updated[item] = amount
    return updated


def sell(stock: dict[str, int], item: str, amount: int) -> dict[str, int]:
    """A new table with `amount` fewer units of `item`, never below zero."""
    updated = dict(stock)
    updated[item] = max(0, updated.get(item, 0) - amount)
    return updated
'''
# The one-line fix (--check proves the case is solvable as stated).
DEFECT = "    updated[item] = amount\n"
FIX = "    updated[item] = updated.get(item, 0) + amount\n"

CHECK = '''"""The goal's check: restocking adds to the units on hand."""
from inventory import restock

stock = restock({"apple": 3}, "apple", 2)
assert stock["apple"] == 5, f"restock added nothing: apple is {stock['apple']}, expected 5"
stock = restock({}, "pear", 4)
assert stock["pear"] == 4, f"a new item starts at 0: pear is {stock['pear']}, expected 4"
print("ok")
'''

MAIN = """from inventory import restock, sell

stock = restock({"apple": 3}, "apple", 2)
stock = sell(stock, "apple", 1)
print(f"apple: {stock['apple']}")
"""

PROGRAM = {"inventory.py": INVENTORY, "check_restock.py": CHECK, "main.py": MAIN}
CHECK_CMD = "python check_restock.py"
OBJECTIVE = (
    "A small shop's stock tool: `python main.py` prints the stock after a "
    "restock and a sale."
)
GOAL = (
    "Restocking an item adds the amount to the units already on hand (a new "
    f"item starts at 0): `{CHECK_CMD}` prints ok."
)
# The two fix attempts the goal's record holds: what the gate counts.
ATTEMPT = {
    "target_file": "inventory.py",
    "target_symbol": "restock",
    "flow": "file_ops",
    "reason": f"the fix did not hold: `{CHECK_CMD}` still fails",
    "diagnosis_summary": "restock() returns the wrong count for an item already in stock",
}
NO_SERVER = "http://127.0.0.1:9"  # --check: nothing listens; nothing is sent


def run_check(root: Path) -> tuple[bool, str]:
    """The goal's check, run as the model would run it (this interpreter
    stands for `python`): (passed, its last line of output)."""
    p = subprocess.run(
        [sys.executable, "check_restock.py"],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=30,
    )
    lines = (p.stdout + p.stderr).strip().splitlines()
    return p.returncode == 0, lines[-1] if lines else ""


def seed(root: Path, endpoint: str) -> dict[str, Any]:
    """Write the program and the mission into ``root`` (created empty).
    Returns the mission id, the goal id and the check's real failure line."""
    from agent.mission_runner import build_and_save_mission
    from agent.persistence.manager import PersistenceManager
    from agent.persistence.models import FailedAttempt, GoalRecord

    for rel, text in PROGRAM.items():
        (root / rel).write_text(text, encoding="utf-8")
    passed, headline = run_check(root)
    if passed:
        raise RuntimeError("the seeded program passes its check: no defect")
    mission = build_and_save_mission(
        str(root),
        OBJECTIVE,
        flow_set="code_core",
        llmvp_endpoint=endpoint,
        web_research=False,
    )
    goal = GoalRecord(
        description=GOAL,
        type="functional",
        status="incomplete",
        associated_files=["inventory.py"],
        failed_attempts=[FailedAttempt(**ATTEMPT), FailedAttempt(**ATTEMPT)],
    )
    mission.goals = [goal]
    PersistenceManager(str(root)).save_mission(mission)
    return {
        "mission_id": mission.id,
        "goal_id": goal.id,
        "headline": headline,
        "working_directory": str(root),
    }


def dispatch_inputs(seeded: dict[str, Any]) -> dict[str, Any]:
    """diagnose_issue's inputs, as mission_control dispatches a failing goal."""
    return {
        "mission_id": seeded["mission_id"],
        "goal_id": seeded["goal_id"],
        "working_directory": seeded["working_directory"],
        "flow_directive": f"{GOAL} It fails: {seeded['headline']}",
        "goal_description": GOAL,
        "target_file_path": "inventory.py",
        "error_headline": seeded["headline"],
    }


# ── effects: the real ones, recording the escalation ──────────────────


class ScriptedServer:
    """--check only: stands where the LLMVP client stands and answers every
    turn from a script, in order. Nothing reaches a network."""

    def __init__(self, replies: list[str]):
        self.replies = list(replies)
        self.sessions = 0
        self.on_backstop = None

    def _next(self) -> InferenceResult:
        text = self.replies.pop(0) if self.replies else ""
        return InferenceResult(text=text, tokens_generated=len(text.split()))

    async def run_inference(self, prompt, config_overrides=None, **_kw):
        return self._next()

    async def session_turn(self, session_id, prompt, config_overrides=None, **_kw):
        return self._next()

    async def start_session(self, config=None, from_snapshot=None):
        self.sessions += 1
        return f"scripted-{self.sessions}"

    async def end_session(self, session_id):
        return True

    async def rewind_session_turn(self, session_id, turn_id):
        return {"ok": True, "reason": "rolled_back"}

    async def session_snapshot(self, session_id, key):
        return {"ok": True, "tokens": 0}

    async def purge_snapshot(self, key):
        return True

    async def cache_health(self):
        return {}

    async def pool_health(self):
        return {}

    async def token_count(self, texts, model="", timeout=15.0):
        return []

    async def fetch_thinking(self, request_id=""):
        return ""

    async def fetch_runaway_capture(self, request_id):
        return None

    async def raw_graphql(self, *a, **kw):
        raise RuntimeError("--check: there is no server")


class ProbeEffects(LocalEffects):
    """LocalEffects that also keeps the escalation's trace in memory."""

    def __init__(self, root: Path, endpoint: str, scripted: ScriptedServer | None):
        super().__init__(
            str(root),
            llmvp_endpoint=endpoint,
            inference_factory=(lambda **_: scripted) if scripted else None,
        )
        self.steps: list[str] = []  # diagnose_issue and escalate steps, in order
        self.picks: list[str] = []  # where each work turn routed
        self.propose: list[str] = []  # do_propose's observation, per visit
        self.conclusion = ""
        self.turns: list[dict] = []

    async def emit_trace(self, event) -> None:
        kind = getattr(event, "event_type", "")
        flow = getattr(event, "flow", "")
        step = getattr(event, "step", "")
        if kind == "step_start" and flow in ("diagnose_issue", "escalate"):
            self.steps.append(f"{flow}.{step}")
        elif kind == "step_end" and flow == "escalate":
            if step == "work":
                self.picks.append(event.resolver_decision)
            elif step == "do_propose":
                self.propose.append(event.observations_preview)
            elif step == "conclude":
                self.conclusion = event.observations_preview
        elif kind == "inference_call" and flow == "escalate":
            self.turns.append(
                {
                    "step": step,
                    "call_attempt": int(event.call_attempt or 1),
                    "tokens_out": int(event.tokens_out or 0),
                    "max_tokens": int(event.max_tokens or 0),
                    "truncated": bool(event.truncated),
                }
            )
        await super().emit_trace(event)


async def run_attempt(root: Path, endpoint: str, scripted=None) -> dict[str, Any]:
    """Seed ``root`` and run diagnose_issue from its entry until the diagnosis
    would begin. Returns the attempt's row."""
    from agent.actions.registry import build_action_registry
    from agent.effects.teardown import drain_effects
    from agent.errors import MaxStepsExceeded
    from agent.loader import load_compiled
    from agent.paths import flows_dir
    from agent.persistence.manager import PersistenceManager
    from agent.runtime import execute_flow

    seeded = seed(root, endpoint)
    flows = load_compiled(flows_dir())
    fx = ProbeEffects(root, endpoint, scripted)
    stop = ""
    try:
        await execute_flow(
            flow_def=flows["diagnose_issue"],
            inputs=dispatch_inputs(seeded),
            action_registry=build_action_registry(),
            max_steps=3,  # search_gate, do_escalate, store_search_findings
            effects=fx,
            flow_registry=flows,
        )
        stop = "diagnose_issue ended before its diagnosis"
    except MaxStepsExceeded:
        stop = "stopped where the diagnosis begins"
    finally:
        await drain_effects(fx)
    goal = PersistenceManager(str(root)).load_mission().goals[0]
    reached = "escalate.draft_proposal" in fx.steps
    recorded = any(p.startswith("escalation turn") for p in fx.propose)
    return {
        "workspace": str(root),
        "headline": seeded["headline"],
        "stop": stop,
        "escalated": "diagnose_issue.do_escalate" in fx.steps,
        "steps": fx.steps,
        "work_picks": fx.picks,
        "draft_proposal_reached": reached,
        "do_propose": fx.propose,
        "proposal_recorded": recorded,
        "conclusion": fx.conclusion,
        "turns": fx.turns,
        "program_unchanged": (root / "inventory.py").read_text() == INVENTORY,
        "search_findings": goal.search_findings,
        "verdict": (
            "PASS: propose_fix -> draft_proposal -> do_propose recorded"
            if recorded
            else (
                "REACHED: draft_proposal ran, do_propose made a correction"
                if reached
                else "NOT REACHED: the model did not pick propose_fix"
            )
        ),
    }


# ── --check: the seeding and the plumbing, no model ───────────────────


def _fixed_program() -> str:
    if INVENTORY.count(DEFECT) != 1:
        raise RuntimeError("the seeded defect is not in inventory.py once")
    return INVENTORY.replace(DEFECT, FIX)


def script() -> list[str]:
    """The scripted model of --check: read the file, pick propose_fix, give
    the fixed file, conclude deferred."""
    return [
        '{"choice": "read_file", "path": "inventory.py"}',
        '{"choice": "propose_fix", "path": "inventory.py"}',
        f"```python\n# === FILE: inventory.py ===\n{_fixed_program()}```\n",
        '{"choice": "conclude"}',
        '```json\n{"outcome": "deferred", "summary": "restock overwrote the count; '
        'proposed adding to it", "key_change": "inventory.py:restock"}\n```',
    ]


def check() -> list[str]:
    """What is wrong with the probe (empty = sound), checked without a model:
    the seeded defect and its fix, the gate firing on the seeded goal, the
    compiled route to draft_proposal, and a scripted run through it."""
    from agent.actions.diagnosis_session_actions import action_goal_search_gate
    from agent.models import FlowMeta, StepInput

    from agent.persistence.manager import PersistenceManager

    problems: list[str] = []
    with tempfile.TemporaryDirectory(prefix="escalate-probe-") as tmp:
        root = Path(tmp) / "seeded"
        root.mkdir()
        try:
            seeded = seed(root, NO_SERVER)
            fixed_text = _fixed_program()
        except RuntimeError as exc:
            return [f"seeding: {exc}"]
        if PersistenceManager(str(root)).load_mission().config.web_research:
            problems.append("the mission may search the web: the run is not hermetic")
        if "restock added nothing" not in seeded["headline"]:
            problems.append(f"the check fails otherwise: {seeded['headline']!r}")
        fixed = Path(tmp) / "fixed"
        shutil.copytree(root, fixed, ignore=shutil.ignore_patterns(".agent"))
        (fixed / "inventory.py").write_text(fixed_text)
        passed, last = run_check(fixed)
        if not (passed and last == "ok"):
            problems.append(f"the fix does not pass the check: {last!r}")

        fx = LocalEffects(str(root), llmvp_endpoint=NO_SERVER)
        gate = asyncio.run(
            action_goal_search_gate(
                StepInput(
                    inputs=dispatch_inputs(seeded),
                    context={"error_headline": seeded["headline"]},
                    meta=FlowMeta(flow_name="diagnose_issue", step_id="search_gate"),
                    effects=fx,
                )
            )
        )
        brief = str(gate.context_updates.get("search_brief", ""))
        if gate.result.get("should_search") is not True:
            problems.append(f"the stuck-goal gate does not fire: {gate.observations}")
        elif seeded["headline"] not in brief or gate.context_updates.get(
            "force_consult"
        ):
            problems.append("the gate's brief lacks the failure, or forces the consult")

    with open(REPO / "flows" / "compiled.json") as fh:
        compiled = json.load(fh)
    diag, esc = compiled["diagnose_issue"], compiled["escalate"]
    route = [
        (diag["entry"], "search_gate"),
        (
            diag["steps"]["search_gate"]["resolver"]["rules"][0]["transition"],
            "do_escalate",
        ),
        (diag["steps"]["do_escalate"]["flow"], "escalate"),
        (
            esc["steps"]["work"]["turn"]["transitions"]["options"]["propose_fix"],
            "draft_proposal",
        ),
        (
            esc["steps"]["draft_proposal"]["turn"]["transitions"]["default"],
            "do_propose",
        ),
    ]
    for got, want in route:
        if got != want:
            problems.append(f"the compiled route has {got!r} where it had {want!r}")

    with tempfile.TemporaryDirectory(prefix="escalate-probe-") as tmp:
        row = asyncio.run(run_attempt(Path(tmp), NO_SERVER, ScriptedServer(script())))
    expect = {
        "escalated": True,
        "draft_proposal_reached": True,
        "proposal_recorded": True,
        "program_unchanged": True,
        "work_picks": ["do_read", "draft_proposal", "conclude"],
        "stop": "stopped where the diagnosis begins",
    }
    for key, want in expect.items():
        if row[key] != want:
            problems.append(f"scripted run: {key} is {row[key]!r}, expected {want!r}")
    caps = {t["step"]: t["max_tokens"] for t in row["turns"]}
    if caps.get("work") != 32768 or caps.get("draft_proposal") != 0:
        problems.append(f"scripted run: the turns' max_tokens are {caps}")
    return problems


# ── live ──────────────────────────────────────────────────────────────


def _require_live_server(endpoint: str) -> None:
    """Stop unless the endpoint answers a GraphQL health query."""
    import urllib.request

    body = json.dumps({"query": "{ health { status } }"}).encode()
    req = urllib.request.Request(
        endpoint, data=body, headers={"content-type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            status = json.loads(resp.read())["data"]["health"]["status"]
    except Exception as exc:  # noqa: BLE001 -- any failure is the same refusal
        sys.exit(f"{endpoint} does not answer a GraphQL health query ({exc})")
    if status != "ok":
        sys.exit(f"{endpoint}: health status is {status!r}, not ok")


def print_row(n: int, row: dict[str, Any]) -> None:
    print(f"── attempt {n}: {row['verdict']}")
    print(f"   work picks → {row['work_picks']}")
    for p in row["do_propose"]:
        print(f"   do_propose: {p}")
    for t in row["turns"]:
        cut = " CUT" if t["truncated"] else ""
        print(
            f"   turn {t['step']} (attempt {t['call_attempt']}): {t['tokens_out']} "
            f"tokens, max_tokens {t['max_tokens'] or 'none'}{cut}"
        )
    print(f"   conclusion: {row['conclusion']}")
    print(f"   program unchanged: {row['program_unchanged']}; {row['stop']}")
    print(f"   workspace: {row['workspace']}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="seeding + plumbing, no model")
    ap.add_argument("--endpoint", help="the LLMVP server's GraphQL URL")
    ap.add_argument("--work-dir", help="scratch root for the workspaces")
    ap.add_argument("--run", default="escalate_probe", help="run name under --work-dir")
    ap.add_argument("--repeat", type=int, default=1, help="fresh attempts to run")
    args = ap.parse_args()

    if args.check:
        problems = check()
        for p in problems:
            print(f"BAD {p}")
        print("probe sound" if not problems else f"{len(problems)} problem(s)")
        return 1 if problems else 0

    if not (args.endpoint and args.work_dir):
        sys.exit("--endpoint and --work-dir are required (or --check)")
    work = Path(args.work_dir).expanduser().resolve()
    if work == REPO or REPO in work.parents:
        sys.exit(f"--work-dir must be outside the repository ({REPO})")
    _require_live_server(args.endpoint)
    out = work / args.run
    out.mkdir(parents=True, exist_ok=True)
    passed = 0
    for n in range(1, args.repeat + 1):
        root = out / f"attempt-{n}"
        if root.exists():  # an earlier run's mission: never removed here
            sys.exit(f"{root} exists: give this run another --run")
        root.mkdir()
        row = asyncio.run(run_attempt(root, args.endpoint))
        with (out / "results.jsonl").open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print_row(n, row)
        passed += row["proposal_recorded"]
    print(
        f"\n{passed}/{args.repeat} attempts reached do_propose with a recorded proposal"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
