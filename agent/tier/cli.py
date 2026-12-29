"""`ouroboros.py tier` — start, watch and steer a tier batch.

    tier run --models glm-4.7-flash,gemma-4-26b-a4b,laguna-xs-2.1
    tier status
    tier judge continue | stop      # answer an inspection of an arm past its wall
    tier skip | stop | force-stop
    tier flight prepare | fly | panel | show    # a blind flight: agent/tier/flight/cli.py

`run` DETACHES by default. A tier batch outlives the session that started it —
the 2026-07-29 batch ran eleven hours — and a background job started from an
interactive session dies with that session. `subprocess` with
`start_new_session=True` is the portable form of what `setsid` would do;
the `setsid` BINARY DOES NOT EXIST ON MACOS and a shell script calling it fails
silently, leaving the job in the session's process group to die exactly as
described. `--foreground` opts out for testing.

The control verbs write a single word into the run's CONTROL file, which the
runner consumes on its next poll (within POLL_S). They are not signals: a
sentinel survives a runner that is mid-arm and busy, and it can be issued from
any shell without knowing a pid. `judge` writes the run's JUDGEMENT file the
same way, with who answered which inspection.
"""

from __future__ import annotations

import getpass
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

from agent.fsio import atomic_write_json
from agent.paths import repo_root
from agent.tier import runner as tier_runner
from agent.tier.inspection import stamp
from agent.tier.runner import (
    JUDGEMENT_FILE,
    RUNS,
    STATE_FILE,
    TierRun,
    pid_alive,
    read_state,
)

CONTROL_HELP = {
    "pause": "park the current arm cleanly and free the machine (resumable)",
    "skip": "abandon the current arm, stage whatever exists, continue to the next",
    "stop": "let the current arm finish, then end the chain",
    "force-stop": "abandon the current arm AND end the chain",
}

#: The two answers to an inspection (inspection.JUDGEMENTS), as `tier judge`
#: explains them.
JUDGEMENT_HELP = {
    "continue": "the arm runs on to its next inspection",
    "stop": "the arm stops now: mission pause, then terminate if it has not "
    f"parked within {tier_runner.STOP_GRACE_S // 60} min",
}


def _run_dirs() -> list[Path]:
    """Run DIRECTORIES, newest first. The is_dir filter is load-bearing:
    `tier_*` also matches sidecar logs like `tier_driver_<stamp>.log`, and
    without it `status` reported a log file as the most recent run."""
    return sorted((p for p in RUNS.glob("tier_*") if p.is_dir()), reverse=True)


def _active_run() -> Optional[Path]:
    """Newest run whose worker is still alive. Finished runs are skipped so a
    control verb can never land on yesterday's directory."""
    for base in _run_dirs():
        data = read_state(base)
        if data is None or data.get("finished"):
            continue
        if pid_alive(data.get("pid")):
            return base
    return None


def _paused_runs() -> list[tuple[Path, dict]]:
    """Runs parked by `tier pause`, newest first.

    A paused run is neither active (its worker exited) nor finished, which is
    exactly how it stays findable without taking control verbs meant for a live
    batch."""
    out = []
    for base in _run_dirs():
        data = read_state(base)
        if data and data.get("paused") and not data.get("finished"):
            out.append((base, data))
    return out


def _worker_argv(
    base: Path, arms: list[str], *, mission: str, wall: str, extra: list[str] = ()
) -> list[str]:
    """The detached worker's command line: `ouroboros.py tier run --_worker`
    over ``arms`` in ``base``, then ``extra`` flags."""
    return [
        sys.executable,
        "ouroboros.py",
        "tier",
        "run",
        "--_worker",
        "--models",
        ",".join(arms),
        "--base",
        str(base),
        "--mission",
        mission,
        "--wall",
        wall,
        *extra,
    ]


def _spawn_worker(cmd: list[str], base: Path, mode: str) -> subprocess.Popen:
    """Start the worker in its own session (it outlives this shell), its
    output to the run's driver.log (``mode`` "w" for a new run, "a" to
    continue one)."""
    with open(base / "driver.log", mode) as fh:
        return subprocess.Popen(
            cmd,
            cwd=repo_root(),
            stdout=fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )


def _refuse_batch(verb: str, refusals: list) -> None:
    """Exit 1 naming every refused arm's config and why (batch_refusals);
    nothing has been started. Returns when there are none."""
    if not refusals:
        return
    print(f"REFUSED: {verb} — {len(refusals)} config(s) cannot run an arm:")
    for why in refusals:
        print(f"  {why.config}: {why.reason}")
    print("nothing was started")
    raise SystemExit(1)


def _held_workspaces(arms: list[str]) -> list[str]:
    """What keeps a fresh arm of each label from starting, as lines: its last
    workspace holds a mission `mission clean` refuses to archive. The worker
    asks again at the arm's turn, which may be a night away; this asks while
    the operator is here to answer."""
    from agent.cleanup.aside import Held, reasons

    lines = []
    for arm in arms:
        work = tier_runner.tier_work_dir(arm, for_create=True)
        if why := reasons(work, arm=arm):
            lines += [f"  {arm}: {work} holds an earlier mission:"]
            lines += [f"     {line}" for line in why]
            lines += [f"     settle it first: {Held(str(work), why).command}"]
    return lines


def _contemplator_flags(cycles, wall) -> list[str]:
    """The per-run contemplator overrides as worker flags (none when unset)."""
    return (["--contemplator-cycles", str(cycles)] if cycles else []) + (
        ["--contemplator-wall", str(wall)] if wall else []
    )


def _survey_flags(survey) -> list[str]:
    """The batch's functional-survey override as a worker flag (none when it
    names none: its arms' missions take the mission default)."""
    return ["--functional-survey", survey] if survey else []


def cmd_tier(args) -> None:
    if args.tier_command == "run":
        _run(args)
    elif args.tier_command == "status":
        _status()
    elif args.tier_command == "resume":
        _resume(args)
    elif args.tier_command == "list":
        _list()
    elif args.tier_command == "extend":
        _extend(args)
    elif args.tier_command == "judge":
        _judge(args.answer)
    elif args.tier_command in CONTROL_HELP:
        _control(args.tier_command)
    else:
        print(
            "usage: ouroboros.py tier "
            "{run,status,list,judge,extend,pause,resume,skip,stop,force-stop,flight}"
        )


def _list() -> None:
    dirs = _run_dirs()
    if not dirs:
        print("no tier runs found")
        return
    active = _active_run()
    print(f"{'run':<28}{'state':<12}{'detail'}")
    for base in dirs[:15]:
        if not (base / STATE_FILE).exists():
            print(f"{base.name:<28}{'legacy':<12}(pre-STATE.json; shell runner)")
            continue
        data = read_state(base)
        if data is None:
            print(f"{base.name:<28}{'corrupt':<12}STATE.json unreadable")
            continue
        if base == active:
            what = f"arm {data.get('index')} — {data.get('current_arm')}"
            print(f"{base.name:<28}{'RUNNING':<12}{what}")
        elif data.get("paused"):
            arm = (data.get("paused_arm") or {}).get("config", "?")
            queue = data.get("remaining_arms") or []
            print(
                f"{base.name:<28}{'PAUSED':<12}{arm} + {len(queue)-1 if queue else 0} queued"
                f"  -> ouroboros.py tier resume"
            )
        else:
            done = sum(1 for r in data.get("results", []) if r.get("staged"))
            short = sum(
                1
                for c in tier_runner.extend_candidates(base)
                if c["verdict"] == "eligible"
            )
            hint = (
                f", {short} extendable  -> ouroboros.py tier extend "
                f"--run {base.name}"
                if short
                else ""
            )
            print(f"{base.name:<28}{'finished':<12}{done} staged{hint}")


def _resume(args) -> None:
    paused = _paused_runs()
    if not paused:
        print("no paused tier batch to resume")
        raise SystemExit(1)
    if (existing := _active_run()) is not None:
        print(f"a tier batch is already running: {existing}")
        raise SystemExit(1)

    base, data = paused[0]
    arm = data["paused_arm"]
    queue = data.get("remaining_arms") or [arm["config"]]
    # The queue's configs may have changed since the batch was paused: each
    # must still resolve and state a league before the worker starts. The
    # batch stays paused, so it resumes once they do.
    _refuse_batch(f"tier resume {base.name}", tier_runner.batch_refusals(queue))
    consumed_min = int(arm["consumed_s"] / 60)
    serve = getattr(args, "serve", None)
    if serve and (why := tier_runner.serve_refusal(arm["config"], serve)):
        print(f"cannot serve {arm['config']} from {serve}: {why}")
        raise SystemExit(1)
    # The batch's own top phase, unless this resume names another. Never a
    # default: resuming a structural batch at the default phase would run its
    # arm on into phases it was never set to reach.
    top_phase = getattr(args, "top_phase", None) or data.get("top_phase")
    if not top_phase:
        print(
            f"{base.name} does not record its top phase (it was paused by a "
            f"build from before 2026-12-18): pass --top-phase; the first line "
            f"of its batch.log names the one it ran with"
        )
        raise SystemExit(1)
    # The same for the survey override, which the batch may not have named
    # (None: the mission default).
    survey = getattr(args, "functional_survey", None) or data.get("functional_survey")
    print(f"resuming {base.name}")
    print(f"  arm    : {arm['config']} ({consumed_min}min already spent)")
    print(f"  phase  : up to {top_phase}")
    print(f"  survey : {survey or 'mission default (on)'} (for the arms it creates)")
    if serve:
        print(f"  served : by {serve} from here on (its earlier legs keep theirs)")
    print(f"  queue  : {', '.join(queue)}")
    if held := _held_workspaces(queue[1:]):
        # the paused arm goes on whatever stands in a later one's way
        print("  WARNING: these will not start until it is settled:")
        print("\n".join(held))

    # Continue INTO THE SAME run directory: one batch, one record, so the
    # manifest and logs stay contiguous across the interruption.
    cmd = _worker_argv(
        base,
        queue,
        mission=data.get("mission", "game_challenge_tier"),
        wall=data.get("wall", "2h"),
        extra=[
            "--top-phase",
            top_phase,
            "--budget-h",
            str(getattr(args, "budget_h", None) or 11.0),
            *_contemplator_flags(
                data.get("contemplator_cycles"), data.get("contemplator_wall")
            ),
            *_survey_flags(survey),
            "--resume-consumed-s",
            str(arm["consumed_s"]),
            "--resume-prior-elapsed-s",
            str(arm.get("prior_elapsed_s", 0.0) or 0.0),
            *(["--resume-serve", serve] if serve else []),
        ],
    )
    proc = _spawn_worker(cmd, base, "a")
    print(f"\nresumed (pid {proc.pid}, detached) — ouroboros.py tier status")


def _tier_run(
    args, arms: list[str], base: Path, resume: Optional[dict] = None
) -> TierRun:
    """The TierRun a `tier run` invocation describes."""
    return TierRun(
        arms=arms,
        mission=args.mission,
        wall=args.wall,
        top_phase=args.top_phase,
        budget_h=args.budget_h,
        leave_server_up=args.leave_server_up,
        contemplator_cycles=getattr(args, "contemplator_cycles", None),
        contemplator_wall=getattr(args, "contemplator_wall", None),
        functional_survey=getattr(args, "functional_survey", None),
        base=base,
        resume_from=resume,
    )


def _run(args) -> None:
    arms = [m.strip() for m in args.models.split(",") if m.strip()]
    if not arms:
        print("no models given — use --models a,b,c")
        raise SystemExit(2)

    if not getattr(args, "worker", False):
        # Every model's league is read before anything starts: a config that
        # does not resolve, or whose chain states no league or one outside
        # LEAGUES, refuses the whole batch here, all of them at once, before
        # a run directory exists or a server boots.
        _refuse_batch("tier run", tier_runner.batch_refusals(arms))
        if args.leave_server_up and tier_runner.served_here() is None:
            print(f"REFUSED: tier run — {tier_runner.LEAVE_UP_REFUSAL}")
            print("nothing was started")
            raise SystemExit(1)
        # League:both models (hy3) run in BOTH leagues — expand to two
        # labeled arms here, in the NON-worker branch, so STATE.json's arm
        # list, the resume queue, workspaces and logs all carry the labels
        # natively (the worker and `tier resume` re-emit them verbatim).
        expanded: list[str] = []
        for m in arms:
            if m.endswith(("[c]", "[g]")):
                expanded.append(m)
            elif tier_runner.config_league(m) == "both":
                expanded.extend([f"{m}[c]", f"{m}[g]"])
            else:
                expanded.append(m)
        arms = expanded

    if getattr(args, "worker", False):
        consumed = float(getattr(args, "resume_consumed_s", 0) or 0)
        resume = None
        if consumed > 0:
            # The head of the queue is the arm that was paused; its workspace is
            # keyed by config name, the same as when it started.
            resume = {
                "config": arms[0],
                "consumed_s": consumed,
                "prior_elapsed_s": float(
                    getattr(args, "resume_prior_elapsed_s", 0.0) or 0.0
                ),
            }
            if serve := getattr(args, "resume_serve", None):
                resume["serve"] = serve
        elif getattr(args, "extend", False):
            # Extending a short arm: same re-entry mechanics as a resume, but
            # consumed_s is 0 ON PURPOSE. An arm that parked short was ended
            # past its wall, so carrying elapsed would put the resumed arm at
            # an inspection the moment it boots. The cycle cap is the real
            # budget; the fresh wall is its first inspection point. Prior
            # elapsed rides separately so ArmResult.minutes (and therefore
            # cyc/h) stays honest.
            label = arms[0]
            base_dir = Path(args.base)
            prior = next(
                (
                    c
                    for c in tier_runner.extend_candidates(base_dir)
                    if c["arm"] == label
                ),
                {},
            )
            resume = {
                "config": label,
                "consumed_s": 0.0,
                "prior_elapsed_s": float(prior.get("minutes", 0) or 0) * 60.0,
                "mission_id": tier_runner.snapshot_mission_id(base_dir, label),
            }
        raise SystemExit(_tier_run(args, arms, Path(args.base), resume).execute())

    if (existing := _active_run()) is not None:
        print(f"a tier batch is already running: {existing}")
        print("  end it first:  ouroboros.py tier stop")
        raise SystemExit(1)

    if held := _held_workspaces(arms):
        print("REFUSED: tier run — an arm's last workspace cannot be archived:")
        print("\n".join(held))
        print("nothing was started")
        raise SystemExit(1)

    base = RUNS / f"tier_{time.strftime('%Y%m%d-%H%M%S')}"
    base.mkdir(parents=True, exist_ok=True)
    if args.foreground:
        raise SystemExit(_tier_run(args, arms, base).execute())

    cmd = _worker_argv(
        base,
        arms,
        mission=args.mission,
        wall=args.wall,
        extra=[
            "--top-phase",
            args.top_phase,
            "--budget-h",
            str(args.budget_h),
            *_contemplator_flags(
                getattr(args, "contemplator_cycles", None),
                getattr(args, "contemplator_wall", None),
            ),
            *_survey_flags(getattr(args, "functional_survey", None)),
            *(["--leave-server-up"] if args.leave_server_up else []),
        ],
    )
    proc = _spawn_worker(cmd, base, "w")

    print(f"tier batch started (pid {proc.pid}, detached)")
    print(f"  arms   : {len(arms)} — {', '.join(arms)}")
    print(
        f"  wall   : {args.wall} (contemplators "
        f"{getattr(args, 'contemplator_wall', None) or tier_runner.CONTEMPLATOR_WALL})"
        f" — the first inspection, not the end   budget: {args.budget_h}h"
    )
    print(f"  base   : {base}")
    print(
        f"  survey : "
        f"{getattr(args, 'functional_survey', None) or 'mission default (on)'}"
    )
    print(
        f"  server : {'left UP after the chain' if args.leave_server_up else 'DOWN after the chain'}"
    )
    print("\n  ouroboros.py tier status        # progress")
    for answer, why in JUDGEMENT_HELP.items():
        print(f"  ouroboros.py tier judge {answer:<8}# past the wall: {why}")
    for verb, why in CONTROL_HELP.items():
        print(f"  ouroboros.py tier {verb:<11} # {why}")


def _status() -> None:
    base = _active_run()
    if base is None:
        finished = _run_dirs()
        if not finished:
            print("no tier runs found")
            return
        print(f"no tier batch running. most recent: {finished[0]}")
        man = finished[0] / "MANIFEST.txt"
        if man.exists():
            print("\n" + man.read_text().rstrip())
        return
    print(f"tier batch running: {base}\n")
    hb = base / "HEARTBEAT.txt"
    print(hb.read_text().rstrip() if hb.exists() else "(no heartbeat yet)")
    latest = (read_state(base) or {}).get("inspection")
    if latest:
        print(
            f"\n--- latest inspection: {latest.get('n')} at arm minute "
            f"{latest.get('arm_min')} ({latest.get('at')}) ---"
        )
        print(latest.get("headline", ""))
        print(f"  report : {latest.get('report')}")
        if not latest.get("jammed"):
            print(
                "  answer : ouroboros.py tier judge continue | stop   (no answer: "
                f"it runs on; next inspection {latest.get('next_at')})"
            )
    man = base / "MANIFEST.txt"
    if man.exists() and man.read_text().strip():
        print("\n--- staged so far ---\n" + man.read_text().rstrip())


def _judge(answer: str) -> None:
    """Answer the latest inspection of the arm being run.

    Refused, loudly, when there is nothing to answer: no batch running, or
    the current arm has not reached its wall. An arm can be ended before its
    wall with `tier skip`; a judgement is the answer to a report."""
    base = _active_run()
    if base is None:
        print("no tier batch running")
        raise SystemExit(1)
    state = read_state(base) or {}
    arm, latest = state.get("current_arm"), state.get("inspection")
    if not arm or not latest:
        print(
            f"no inspection to answer: {arm or 'no arm'} has not reached its wall "
            f"(first inspection at arm minute {state.get('next_inspection_min')}, "
            f"~{state.get('next_inspection_at')})"
        )
        print("  to end the arm before its wall: ouroboros.py tier skip")
        raise SystemExit(1)
    if latest.get("jammed"):
        print(f"{arm} is jammed and already being stopped by the runner")
        raise SystemExit(1)
    atomic_write_json(
        str(base / JUDGEMENT_FILE),
        {
            "answer": answer,
            "arm": arm,
            "inspection": latest.get("n"),
            "by": getpass.getuser(),
            "at": stamp(),
        },
    )
    print(
        f"{answer} recorded for {arm}, inspection {latest.get('n')} — "
        f"{JUDGEMENT_HELP[answer]}"
    )
    print(f"  the runner picks this up within ~30s ({base})")


def _control(word: str) -> None:
    base = _active_run()
    if base is None:
        print("no tier batch running")
        raise SystemExit(1)
    (base / "CONTROL").write_text(word)
    print(f"{word} requested — {CONTROL_HELP[word]}")
    print(f"  the runner picks this up within ~30s ({base})")
    if word in ("skip", "force-stop"):
        print(
            "  note: the server may need to finish an abandoned generation "
            "before it releases; the runner escalates to SIGKILL if it stalls."
        )


def _resolve_extend_run(args) -> Optional[Path]:
    """The run to extend: --run, else the newest finished one with a candidate."""
    if getattr(args, "run", None):
        base = Path(args.run)
        if not base.is_dir():
            base = RUNS / args.run
        if not base.is_dir():
            print(f"no such run: {args.run}")
            return None
        return base
    for base in _run_dirs():
        data = read_state(base)
        if data is None or not data.get("finished"):
            continue
        if any(c["verdict"] == "eligible" for c in tier_runner.extend_candidates(base)):
            print(f"(newest finished run with an extendable arm: {base.name})")
            return base
    print("no finished run has an extendable arm — `tier extend --list` for why")
    return None


def _print_candidates(base: Path) -> list[dict]:
    rows = tier_runner.extend_candidates(base)
    print(f"\n{base.name}")
    if not rows:
        print("  (no arms recorded — STATE.json unreadable or pre-dates the field)")
        return rows
    for c in rows:
        mark = "ELIGIBLE" if c["verdict"] == "eligible" else c["verdict"]
        # A config refusal carries its own reason (extend_candidates).
        detail = c.get("reason") or tier_runner.VERDICT_HELP.get(c["verdict"], "")
        if c["verdict"] == "eligible":
            detail = (
                f"{c['cycles']}/{tier_runner.CONTEMPLATOR_CYCLES} cycles, "
                f"slot arm{c['slot']:02d}"
                if c["slot"]
                else f"{c['cycles']} cycles"
            )
        print(f"  {c['arm']:<30} {mark:<18} {detail}")
    return rows


def _extend(args) -> None:
    """Give a short contemplator arm the cycle budget it never spent.

    The counterpart to `tier resume`, which only finds a batch parked by the
    explicit `pause` verb. An arm whose mission parked short inside a
    FINISHED batch (a `judge stop` drains through the mission's pause; under
    the hard wall before 2026-12-12 the wall parked it) is in exactly the same
    resumable state — `status: paused` with `cycles_consumed` on disk — but
    had no way back.
    """
    if getattr(args, "list", False):
        dirs = _run_dirs()[:15]
        if not dirs:
            print("no tier runs found")
            return
        for base in dirs:
            _print_candidates(base)
        return

    if (existing := _active_run()) is not None:
        # Global on purpose: the inference server is single-tenant, so a live
        # batch anywhere blocks, not just one in this directory.
        print(f"a tier batch is already running: {existing}")
        raise SystemExit(1)

    base = _resolve_extend_run(args)
    if base is None:
        raise SystemExit(1)

    state = read_state(base)
    if state is None:
        print(f"{base.name}: STATE.json unreadable")
        raise SystemExit(1)
    if not state.get("finished"):
        verb = "resume" if state.get("paused") else "wait for it"
        print(f"{base.name} is not finished — {verb}")
        raise SystemExit(1)

    rows = tier_runner.extend_candidates(base)
    by_arm = {c["arm"]: c for c in rows}
    eligible = [c for c in rows if c["verdict"] == "eligible"]

    if getattr(args, "arm", None):
        cand = by_arm.get(args.arm)
        if cand is None:
            print(f"{base.name} has no arm {args.arm!r}. Arms:")
            _print_candidates(base)
            raise SystemExit(1)
        if cand["verdict"] != "eligible":
            _refuse(base, cand)
            raise SystemExit(1)
    elif len(eligible) == 1:
        cand = eligible[0]
    elif not eligible:
        print(f"{base.name}: no extendable arm.")
        _print_candidates(base)
        raise SystemExit(1)
    else:
        # Never guess which model gets four hours of the machine.
        print(f"{base.name} has {len(eligible)} extendable arms — name one with --arm:")
        _print_candidates(base)
        raise SystemExit(2)

    slot = cand["slot"]
    if slot is not None and not getattr(args, "replace_judged", False):
        cite = f"{base.name}/staged/arm{slot:02d}"
        ladder = tier_runner.ROOT / "dev/blind_panel/LADDER.md"
        try:
            if cite in ladder.read_text():
                print(
                    f"REFUSED: staged/arm{slot:02d} is cited in LADDER.md as {cite}.\n"
                    f"  Extending REPLACES that artifact, and it has already been "
                    f"judged and ranked.\n"
                    f"  Pass --replace-judged if that is what you want."
                )
                raise SystemExit(1)
        except OSError:
            pass

    target = (
        f"REPLACES staged/arm{slot:02d}" if slot is not None else "stages a new slot"
    )
    print(f"extending {base.name}")
    print(f"  arm    : {cand['arm']}   ({cand['league']})")
    print(
        f"  cycles : {cand['cycles']}/{tier_runner.CONTEMPLATOR_CYCLES} "
        f"-> {tier_runner.CONTEMPLATOR_CYCLES - cand['cycles']} more, "
        f"first inspection at the {tier_runner.CONTEMPLATOR_WALL} wall"
    )
    print(f"  prior  : {cand['minutes']}min (carried into the record; wall is fresh)")
    print(f"  stages : {target}")

    cmd = _worker_argv(
        base,
        [cand["arm"]],
        mission=state.get("mission", "game_challenge_tier"),
        wall=state.get("wall", "2h"),
        # The survey override rides along only to keep the batch's record:
        # the extended arm resumes its mission, which keeps what it was
        # created with.
        extra=["--_extend", *_survey_flags(state.get("functional_survey"))],
    )
    if getattr(args, "foreground", False):
        raise SystemExit(subprocess.run(cmd, cwd=repo_root()).returncode)
    proc = _spawn_worker(cmd, base, "a")
    print(f"\nextending (pid {proc.pid}, detached) — ouroboros.py tier status")


def _refuse(base: Path, cand: dict) -> None:
    """Say why, and name the remedy that actually applies."""
    v = cand["verdict"]
    if v == "grinder":
        cfg = cand["config"]
        # The config's own file: the nearest file in its extends chain that
        # states tier.league decides, so a league stated here wins.
        own = tier_runner.llmvp_config_file(cfg)
        own = own.relative_to(tier_runner.ROOT.resolve()) if own else cfg
        print(
            f"REFUSED: {cand['arm']} ran GRINDER (the tier.league {cfg}'s "
            f"extends chain states).\n"
            f"  A grinder has no cycle budget: its run ends on its own or on the\n"
            f"  operator's judgement, so there is nothing unspent to extend into.\n\n"
            f"  If the cycle budget is the right instrument for this model, re-league it:\n"
            f"      {own}:  tier.league: contemplator\n"
            f"  then `tier extend` becomes available on this run (it re-reads the\n"
            f"  config), or re-run clean for a single-session artifact."
        )
    elif v == "workspace_reused":
        print(
            f"REFUSED: {cand['arm']}'s workspace now holds a DIFFERENT mission.\n"
            f"    this run staged : {cand.get('snapshot_id')}\n"
            f"    /tmp/tier holds : {cand.get('live_id')}\n"
            f"  /tmp/tier/<label> is keyed by model name alone, so a later batch\n"
            f"  running the same model overwrote it. Extending would resume that\n"
            f"  stranger's mission and stage it over this run's artifact.\n"
            f"  Nothing to do — re-run the model fresh if you want more cycles."
        )
    elif v.startswith("mission_"):
        status = v.removeprefix("mission_")
        extra = {
            "completed": "it finished inside its budget; there is nothing to extend",
            "active": "it never parked, so its cycle count is stale and "
            "30-N would be arithmetic on a number that is not true",
        }.get(status, "only a paused mission can be extended")
        print(f"REFUSED: {cand['arm']} mission is {status!r} — {extra}.")
    else:
        why = cand.get("reason") or tier_runner.VERDICT_HELP.get(v, v)
        print(f"REFUSED: {cand['arm']} — {why}.")
