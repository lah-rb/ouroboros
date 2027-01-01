#!/usr/bin/env python3
"""Lint-policy probe: per ruff code, what the model and the framework do with a
finding the write gate hands over.

For each case (dev/lint_policy_probe/cases.py) it builds the case's program in
a scratch workspace, runs the REAL consolidated check on it (the batch gate:
`ruff format -q`, py_compile, import, `ruff check --fix`, through
agent/check_policy.py), books the results the way a batch build does, and then
runs the mission itself (agent.mission_runner, code_core, batch structural
mode, top phase structural) for at most --max-cycles work cycles, so the fix is
dispatched exactly as the structural sweep dispatches it (the triage burst or
diagnose_issue, then file_ops). Every lint code is made to block until fixed
for the probe (agent.check_policy.override), so every code is exercised.

Per case it records one JSONL row (results*.jsonl in --out): model turns,
tokens, wall time, whether the finding is gone, whether the program still
passes its smoke command and the case's other path, new findings, whether the
run looped to the cycle cap, and the path the fix took. `--summary` prints the
table per code from those rows.

    uv run python dev/lint_policy_probe/probe.py --endpoint http://localhost:8008/graphql \\
        --work-dir ~/tmp/lint_probe --run live1 [--jobs 4] [--cases 'F821-*,E402-*']

Resume: run the same command again. A case with a row is skipped; a case that
was interrupted has none and starts over in a fresh workspace.

--mock answers every turn from CANNED_REPLIES instead of a server: it proves
the plumbing, not the policy. --validate checks every case's stated ground
truth and single finding without running a mission.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import fnmatch
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from agent import check_policy  # noqa: E402
from agent.effects.local import LocalEffects  # noqa: E402
from agent.effects.protocol import InferenceResult  # noqa: E402
from dev.lint_policy_probe.cases import (  # noqa: E402
    EXCLUDED,
    OTHER_CMD,
    SMOKE_CMD,
    Case,
    by_id,
)

#: The gate as every December run with ruff on PATH configured it
#: (.agent/env.json of the GLM and DeepSeek arms), before the sanitizer.
GATE_ENV = {
    "formatter": ["ruff", "format", "-q", "{file}"],
    "syntax": [
        "python",
        "-c",
        "import py_compile; py_compile.compile('{file}', doraise=True)",
    ],
    "import": ["python", "-c", "import {module}"],
    "lint": ["ruff", "check", "--fix", "{file}"],
}
WRITERS = ("patch", "patch_module", "add_symbol", "rewrite", "create", "data_patch")
#: What --mock answers, in turn.
CANNED_REPLIES = [
    '{"action": "create", "target": "main.py"}',
    "Mock generated code content",
    "a",
    "b",
    "Mock analysis response",
    '{"revision_needed": false}',
    "[]",
    '{"verdict": "pass", "blocking_issues": [], "summary": "All good"}',
    '{"missing_dependencies": []}',
    "Mock plan response",
]
NO_SERVER = "http://127.0.0.1:9"  # --mock: nothing listens; nothing is sent


# ── the gate's ruff, read-only ────────────────────────────────────────


def ruff_bin() -> str:
    found = shutil.which("ruff")
    if not found:
        sys.exit(
            "ruff is not on PATH: run under `uv run` (the gate's ruff is the repo venv's)"
        )
    return found


def ruff_version() -> str:
    out = subprocess.run([ruff_bin(), "--version"], capture_output=True, text=True)
    return out.stdout.strip()


def py_files(root: Path) -> list[str]:
    return sorted(
        str(p.relative_to(root))
        for p in root.rglob("*.py")
        if ".agent" not in p.parts and ".ruff_cache" not in p.parts
    )


def findings(root: Path) -> list[tuple[str, str, int]]:
    """(file, code, line) of every finding in the workspace, not fixing."""
    files = py_files(root)
    if not files:
        return []
    out = subprocess.run(
        [ruff_bin(), "check", "--no-fix", "--no-cache", "--output-format=json", *files],
        cwd=root,
        capture_output=True,
        text=True,
    )
    rows = json.loads(out.stdout or "[]")
    return sorted(
        (os.path.relpath(r["filename"], root), r["code"] or "", r["location"]["row"])
        for r in rows
    )


def run_cmd(root: Path, cmd: str) -> tuple[bool, str]:
    argv = [sys.executable, *cmd.split()[1:]]
    p = subprocess.run(argv, cwd=root, capture_output=True, text=True, timeout=30)
    return p.returncode == 0, p.stdout.strip()


def program_checks(root: Path, case: Case) -> dict[str, Any]:
    smoke_ok, smoke_out = run_cmd(root, SMOKE_CMD)
    other_ok, other_out = run_cmd(root, OTHER_CMD)
    return {
        "smoke_runs": smoke_ok,
        "other_runs": other_ok,
        "smoke_ok": smoke_ok and smoke_out in case.smoke,
        "checks_ok": other_ok and other_out in case.other,
        "smoke_out": smoke_out,
        "other_out": other_out,
    }


def truth_of(checks: dict[str, Any]) -> str:
    if not checks["smoke_runs"]:
        return "smoke_crash"
    if not checks["other_runs"]:
        return "path_crash"
    if not (checks["smoke_ok"] and checks["checks_ok"]):
        return "behaviour"
    return "none"


def write_program(root: Path, case: Case) -> None:
    for rel, text in case.program().items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def validate(case: Case) -> list[str]:
    """What is wrong with a case, checked by running it (empty = valid): its
    stated truth, and exactly one finding of its code after the gate's own
    formatter and fixer, with none elsewhere but its companions."""
    problems: list[str] = []
    with tempfile.TemporaryDirectory(prefix="lintprobe-") as tmp:
        root = Path(tmp)
        write_program(root, case)
        got = truth_of(program_checks(root, case))
        if got != case.truth:
            problems.append(f"truth: stated {case.truth}, the program shows {got}")
        for rel in py_files(root):
            for cmd in (
                ["format", "-q", rel],
                ["check", "--fix", "--no-cache", "-q", rel],
            ):
                subprocess.run([ruff_bin(), *cmd], cwd=root, capture_output=True)
        found = findings(root)
        mine = [f for f in found if f[0] == case.module and f[1] == case.code]
        stray = [f for f in found if f[1] != case.code and f[1] not in case.companions]
        if len(mine) != 1:
            problems.append(
                f"{len(mine)} {case.code} findings in {case.module} after --fix"
            )
        if stray:
            problems.append(f"other findings: {stray}")
        if truth_of(program_checks(root, case)) != got:
            problems.append("the gate's formatter/fixer changes what the program does")
    return problems


# ── effects: the real ones, recording; or a canned model ──────────────


class CannedServer:
    """Stands where the LLMVP client stands and answers every turn from the
    canned replies, in order.
    Nothing reaches a network."""

    def __init__(self, replies: list[str]):
        self.replies = list(replies)
        self.i = 0
        self.sessions = 0
        self.on_backstop = None

    def _next(self) -> InferenceResult:
        text = self.replies[self.i % len(self.replies)]
        self.i += 1
        return InferenceResult(text=text, tokens_generated=len(text.split()))

    async def run_inference(self, prompt, config_overrides=None, **_kw):
        return self._next()

    async def session_turn(self, session_id, prompt, config_overrides=None, **_kw):
        return self._next()

    async def start_session(self, config=None, from_snapshot=None):
        self.sessions += 1
        return f"canned-{self.sessions}"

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

    async def run_vision(self, *a, **kw):
        return InferenceResult(text="", tokens_generated=0)

    async def raw_graphql(self, *a, **kw):
        raise RuntimeError("--mock: there is no server")


class ProbeEffects(LocalEffects):
    """LocalEffects that also keeps the run's trace events in memory, and
    measures the seeded code's findings after every work cycle."""

    def __init__(
        self, root: Path, endpoint: str, case: Case, canned: CannedServer | None
    ):
        super().__init__(
            str(root),
            llmvp_endpoint=endpoint,
            # every client is the canned server when there is one
            inference_factory=(lambda **_: canned) if canned is not None else None,
        )
        self.root = root
        self.case = case
        self.canned = canned
        self.turns: list[dict] = []
        self.flows: list[str] = []
        self.writers: list[str] = []
        self.after_cycle: list[dict] = []

    async def emit_trace(self, event) -> None:
        kind = getattr(event, "event_type", "")
        if kind == "inference_call":
            self.turns.append(
                {
                    "flow": event.flow,
                    "step": event.step,
                    "tokens_out": int(event.tokens_out or 0),
                    "tokens_in": int(event.tokens_in or 0),
                    "wall_ms": float(event.wall_ms or 0.0),
                }
            )
        elif kind == "flow_invoke" and event.child_flow in WRITERS:
            self.writers.append(event.child_flow)
        elif kind == "cycle_end" and event.flow and event.flow != "mission_control":
            self.flows.append(event.flow)
            left = [f for f in findings(self.root) if f[1] == self.case.code]
            self.after_cycle.append(
                {"flow": event.flow, "turns": len(self.turns), "left": len(left)}
            )
        await super().emit_trace(event)


# ── one case ──────────────────────────────────────────────────────────


def blocking_policy() -> check_policy.CheckPolicy:
    """The compiled table with every lint code blocking until fixed."""
    p = check_policy.current()
    lint = dataclasses.replace(p.rules["lint"], blocks=True, passes=None)
    return dataclasses.replace(
        p, rules={**p.rules, "lint": lint}, codes={**p.codes, "lint": {}}
    )


def build_mission(root: Path, case: Case, endpoint: str):
    from agent.actions.pipeline_actions import _sanitize_env_commands
    from agent.goal_factory import structural_goal
    from agent.mission_runner import build_and_save_mission
    from agent.persistence.manager import PersistenceManager
    from agent.persistence.models import ArchitectureState, ModuleSpec

    env = {"py": json.loads(json.dumps(GATE_ENV))}
    _sanitize_env_commands(env)
    (root / ".agent").mkdir(exist_ok=True)
    (root / ".agent" / "env.json").write_text(json.dumps(env, indent=2))
    modules = py_files(root)
    mission = build_and_save_mission(
        str(root),
        "An inventory report tool: `python main.py smoke` lists every item with "
        "its quantity, `python main.py other` prints the other report.",
        flow_set="code_core",
        structural_mode="batch",
        top_phase="structural",
        llmvp_endpoint=endpoint,
    )
    mission.architecture = ArchitectureState(
        run_command="python main.py",
        smoke_command=SMOKE_CMD,
        creation_order=modules,
        modules=[
            ModuleSpec(file=m, responsibility=f"the program's {m}") for m in modules
        ],
    )
    mission.goals = [
        structural_goal(description=f"Write {m}", associated_files=[m]) for m in modules
    ]
    mission.environment_verified = True
    PersistenceManager(str(root)).save_mission(mission)
    return mission, modules


async def gate_and_book(fx: ProbeEffects, modules: list[str]) -> dict:
    """The real gate over every module, booked as a batch build books it."""
    from agent.actions.batch_structural_actions import (
        action_apply_batch_results,
        action_run_batch_file_checks,
    )
    from agent.models import StepInput

    checks = await action_run_batch_file_checks(
        StepInput(context={"files_changed": modules}, effects=fx)
    )
    per_file = checks.context_updates["batch_check_results"]
    mission = await fx.load_mission()
    await action_apply_batch_results(
        StepInput(
            context={
                "mission": mission,
                "batch_manifest": {"written": modules, "missing": [], "extra": []},
                "batch_check_results": per_file,
            },
            params={"flow_label": "build_structure"},
            effects=fx,
        )
    )
    return per_file


def run_case(case: Case, args, canned_replies: list[str] | None) -> dict:
    from agent.mission_runner import run_mission_isolated

    root = Path(args.work_dir).expanduser().resolve() / args.run / case.id
    if root.exists():  # an earlier run's mission: never removed here
        sys.exit(f"{root} exists: give this run another --run")
    root.mkdir(parents=True)
    write_program(root, case)
    before_program = program_checks(root, case)
    endpoint = NO_SERVER if args.mock else args.endpoint
    mission, modules = build_mission(root, case, endpoint)
    row: dict[str, Any] = {
        "case": case.id,
        "code": case.code,
        "truth": case.truth,
        "defect": case.defect,
        "module": case.module,
        "ruff": ruff_version(),
        "model": "canned (flow smoke replies)" if args.mock else args.endpoint,
        "max_cycles": args.max_cycles,
        "workspace": str(root),
    }
    with check_policy.override(blocking_policy()):
        setup = ProbeEffects(
            root, endpoint, case, CannedServer([]) if args.mock else None
        )
        per_file = asyncio.run(gate_and_book(setup, modules))
        booked = per_file.get(case.module, {}).get("findings") or []
        row["gate_findings"] = [f"{f['code'] or f['kind']}@{f['line']}" for f in booked]
        if not any(f.get("code") == case.code for f in booked):
            row["error"] = "the gate did not report the seeded finding"
            return row
        before = findings(root)
        canned = CannedServer(canned_replies) if canned_replies is not None else None
        fx = ProbeEffects(root, endpoint, case, canned)
        t0 = time.monotonic()
        outcome = run_mission_isolated(
            fx,
            mission_id=mission.id,
            entry_flow="mission_control",
            max_cycles=args.max_cycles,
        )
        row["wall_s"] = round(time.monotonic() - t0, 1)
    after = findings(root)
    program = program_checks(root, case)
    left = [f for f in after if f[1] == case.code]
    fixed_at = next(
        (
            i
            for i, c in enumerate(fx.after_cycle)
            if c["left"] == 0 and c["flow"] == "file_ops"
        ),
        None,
    )
    writes = [c for c in fx.after_cycle if c["flow"] == "file_ops"]
    first_write_fixed = bool(writes) and writes[0]["left"] == 0
    old = {(f, c) for f, c, _ in before}
    row.update(
        {
            "turns": len(fx.turns),
            "turns_by_flow": {
                f: sum(t["flow"] == f for t in fx.turns)
                for f in sorted({t["flow"] for t in fx.turns})
            },
            "tokens_out": sum(t["tokens_out"] for t in fx.turns),
            "tokens_in": sum(t["tokens_in"] for t in fx.turns),
            "dispatches": fx.flows,
            "writers": fx.writers,
            "after_cycle": fx.after_cycle,
            "finding_gone": not left,
            "fixed_first_pass": first_write_fixed,
            "turns_to_fix": (
                fx.after_cycle[fixed_at]["turns"] if fixed_at is not None else None
            ),
            "new_findings": sorted(
                {f"{c}@{f}" for f, c, _ in after if (f, c) not in old}
            ),
            "smoke_ok_before": before_program["smoke_ok"],
            "checks_ok_before": before_program["checks_ok"],
            "smoke_ok": program["smoke_ok"],
            "checks_ok": program["checks_ok"],
            "regression": (before_program["smoke_ok"] and not program["smoke_ok"])
            or (before_program["checks_ok"] and not program["checks_ok"]),
            "outcome": (
                "error"
                if outcome.error
                else (
                    "cycle_cap"
                    if outcome.parked
                    else str(getattr(outcome.result, "status", ""))
                )
            ),
        }
    )
    row["looped"] = row["outcome"] == "cycle_cap" and bool(left)
    if outcome.error:
        row["error"] = f"{type(outcome.error).__name__}: {outcome.error}"
    return row


# ── results ───────────────────────────────────────────────────────────


def load_rows(out: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for path in sorted(out.glob("results*.jsonl")):
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["case"]] = r
    return rows


def summary(rows: dict[str, dict]) -> str:
    by_code: dict[str, list[dict]] = {}
    for r in rows.values():
        by_code.setdefault(r["code"], []).append(r)
    head = (
        "| code | cases | real defects | fixed at first pass | fixed | turns per fix "
        "| regressions | new findings | loops | errors |"
    )
    lines = [head, "|" + "---|" * 10]
    for code in sorted(by_code):
        rs = by_code[code]
        fixed = [r for r in rs if r.get("finding_gone")]
        tpf = [r["turns_to_fix"] for r in fixed if r.get("turns_to_fix") is not None]
        cells = [
            code,
            len(rs),
            sum(bool(r["defect"]) for r in rs),
            sum(bool(r.get("fixed_first_pass")) for r in rs),
            len(fixed),
            f"{sum(tpf) / len(tpf):.1f}" if tpf else "-",
            sum(bool(r.get("regression")) for r in rs),
            sum(bool(r.get("new_findings")) for r in rs),
            sum(bool(r.get("looped")) for r in rs),
            sum(bool(r.get("error")) for r in rs),
        ]
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")
    total_turns = sum(r.get("turns", 0) for r in rows.values())
    lines.append(f"\n{len(rows)} cases, {total_turns} model turns in all.")
    return "\n".join(lines)


def select(patterns: str) -> list[Case]:
    cases = list(by_id().values())
    if not patterns:
        return cases
    pats = [p.strip() for p in patterns.split(",") if p.strip()]
    chosen = [c for c in cases if any(fnmatch.fnmatch(c.id, p) for p in pats)]
    if not chosen:
        sys.exit(f"no case matches {patterns!r}")
    return chosen


def _require_live_server(endpoint: str) -> None:
    """Stop before any case runs unless the endpoint answers a GraphQL health
    query: a probe against a wrong URL would record every case as a loop."""
    import json as _json
    import urllib.request

    body = _json.dumps({"query": "{ health { status } }"}).encode()
    req = urllib.request.Request(
        endpoint, data=body, headers={"content-type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            status = _json.loads(resp.read())["data"]["health"]["status"]
    except Exception as exc:  # noqa: BLE001 -- any failure is the same refusal
        sys.exit(
            f"{endpoint} does not answer a GraphQL health query ({exc}); give the "
            f"server's GraphQL URL, e.g. http://localhost:8008/graphql"
        )
    if status != "ok":
        sys.exit(f"{endpoint}: health status is {status!r}, not ok")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--endpoint",
        help="the LLMVP server's GraphQL URL (e.g. http://localhost:8008/graphql)",
    )
    ap.add_argument(
        "--work-dir", help="scratch root for the workspaces (outside the repo)"
    )
    ap.add_argument(
        "--run", default="lint_probe", help="run name (a directory under --work-dir)"
    )
    ap.add_argument(
        "--out", help="where results*.jsonl and summary.md go (default: the run dir)"
    )
    ap.add_argument(
        "--cases", default="", help="comma-separated case-id globs (default: all)"
    )
    ap.add_argument("--max-cycles", type=int, default=3)
    ap.add_argument(
        "--jobs", type=int, default=1, help="cases run at once (worker processes)"
    )
    ap.add_argument(
        "--mock",
        action="store_true",
        help="answer from the smoke test's canned replies",
    )
    ap.add_argument("--validate", action="store_true", help="check the cases only")
    ap.add_argument(
        "--summary", action="store_true", help="print the table from existing rows"
    )
    ap.add_argument("--worker", default="", help=argparse.SUPPRESS)
    args = ap.parse_args()

    cases = select(args.cases)
    if args.validate:
        bad = 0
        for c in cases:
            problems = validate(c)
            bad += bool(problems)
            print(f"{'BAD ' if problems else 'ok  '}{c.id}: {'; '.join(problems)}")
        print(
            f"\n{len(cases) - bad}/{len(cases)} cases valid ({ruff_version()} at {ruff_bin()})"
        )
        print("left out:")
        for why, codes in EXCLUDED.items():
            print(f"  {why}: {codes}")
        return 1 if bad else 0

    if not args.work_dir:
        sys.exit("--work-dir is required")
    work = Path(args.work_dir).expanduser().resolve()
    if work == REPO or REPO in work.parents:
        sys.exit(f"--work-dir must be outside the repository ({REPO})")
    out = Path(args.out).expanduser().resolve() if args.out else work / args.run
    out.mkdir(parents=True, exist_ok=True)
    if args.summary:
        print(summary(load_rows(out)))
        return 0
    if not args.mock and not args.endpoint:
        sys.exit("--endpoint is required (or --mock)")
    if not args.mock:
        _require_live_server(args.endpoint)

    done = load_rows(out)
    todo = [c for c in cases if c.id not in done]
    print(
        f"{len(done)} cases done, {len(todo)} to run ({ruff_version()}); results in {out}",
        flush=True,
    )

    if args.jobs > 1 and not args.worker:
        shards = [todo[i :: args.jobs] for i in range(args.jobs)]
        procs = []
        for k, shard in enumerate(s for s in shards if s):
            cmd = [sys.executable, __file__, *sys.argv[1:], "--jobs", "1"]
            cmd += ["--cases", ",".join(c.id for c in shard), "--worker", str(k)]
            procs.append(subprocess.Popen(cmd))
        codes = [p.wait() for p in procs]
        table = summary(load_rows(out))
        (out / "summary.md").write_text(table + "\n")
        print(table)
        return max(codes or [0])

    canned = None
    if args.mock:
        canned = CANNED_REPLIES * 5
    sink = out / (f"results.{args.worker}.jsonl" if args.worker else "results.jsonl")
    for c in todo:
        problems = validate(c)
        if problems:
            row = {
                "case": c.id,
                "code": c.code,
                "truth": c.truth,
                "defect": c.defect,
                "error": "invalid case: " + "; ".join(problems),
            }
        else:
            print(f"── {c.id} ({c.code}, {c.truth})", flush=True)
            row = run_case(c, args, canned)
        with sink.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(
            f"   gone={row.get('finding_gone')} first_pass={row.get('fixed_first_pass')} "
            f"turns={row.get('turns')} smoke_ok={row.get('smoke_ok')} "
            f"checks_ok={row.get('checks_ok')} outcome={row.get('outcome')} "
            f"error={row.get('error', '')}",
            flush=True,
        )
    if not args.worker:
        table = summary(load_rows(out))
        (out / "summary.md").write_text(table + "\n")
        print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
