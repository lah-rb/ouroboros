#!/usr/bin/env python3
"""Runs the member server (the streaming tree's split-member) under launchd on the member's Mac.

    member_agent.py start --run-dir DIR -- <split-member> --model ... --placement ... --rig ... --address ...
    member_agent.py stop | status

WHY LAUNCHD. A process that an SSH session started loses the local network when that session ends (macOS's Local
Network privacy; every connect then fails with "No route to host"), so a detached member would lose the rig. A job
of the user's launchd belongs to no session. ``start`` writes the job's plist into DIR and loads it into the logged-in
user's domain for this login only: nothing goes into ~/Library/LaunchAgents, nothing starts at the next login, and
no administrator is needed. The member only dials out, so the firewall never asks about it.

IT NEEDS ONE GRANT, by the person at the Mac: System Settings > Privacy & Security > Local Network > split-member.
Measured 2026-12-22 without it: the job loads its experts and every dial is "No route to host". A rebuilt member may
have to be granted again (it is signed ad hoc). Until it is granted, run the member in an SSH session that the rig
holds open for the length of the run (rung 2b did); a session needs no grant.

``ProcessType`` Interactive keeps launchd from running the member as background work (on the efficiency cores, its
I/O throttled). It is not restarted when it exits: a member that refused to start says why in its log and stays down.

``stop`` sends SIGTERM and waits; the member tells an attached rig it is stopping.

Standard library only: the system's own /usr/bin/python3 runs it.
"""

import argparse
import os
import plistlib
import subprocess
import sys
import time
from pathlib import Path

LABEL = "ouroboros.split-member"
DOMAIN = f"gui/{os.getuid()}"
TARGET = f"{DOMAIN}/{LABEL}"
STOP_S = (
    30  # the member's own work on SIGTERM is under a second; freeing 96 GiB takes a few
)


def launchctl(*args):
    return subprocess.run(["launchctl", *args], capture_output=True, text=True)


def loaded():
    return launchctl("print", TARGET).returncode == 0


def start(run_dir, command):
    if loaded():
        sys.exit(f"{LABEL} is loaded already: stop it first")
    run_dir = run_dir.expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    program = Path(command[0]).expanduser().resolve()
    if not os.access(program, os.X_OK):
        sys.exit(f"{program} is not a program")
    log = run_dir / "member.log"
    plist = run_dir / f"{LABEL}.plist"
    with plist.open("wb") as f:
        plistlib.dump(
            {
                "Label": LABEL,
                "ProgramArguments": [str(program), *command[1:]],
                "WorkingDirectory": str(run_dir),
                "StandardOutPath": str(log),
                "StandardErrorPath": str(log),
                "RunAtLoad": True,
                "ProcessType": "Interactive",
                "ExitTimeOut": STOP_S,
            },
            f,
        )
    done = launchctl("bootstrap", DOMAIN, str(plist))
    if done.returncode != 0:
        sys.exit(
            f"launchctl bootstrap {DOMAIN}: {(done.stderr or done.stdout).strip()}"
        )
    print(f"started {TARGET}; log {log}")


def stop():
    if not loaded():
        print(f"{LABEL} is not loaded")
        return
    launchctl("bootout", TARGET)
    end = time.time() + STOP_S + 5
    while loaded():
        if time.time() > end:
            sys.exit(f"{LABEL} is still loaded")
        time.sleep(0.2)
    print("stopped")


def status():
    done = launchctl("print", TARGET)
    if done.returncode != 0:
        print(f"{LABEL} is not loaded")
        return
    keep = ("state =", "pid =", "last exit code =", "runs =")
    for line in done.stdout.splitlines():
        if line.startswith("\t") and not line.startswith("\t\t"):
            if line.strip().startswith(keep):
                print(line.strip())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="what", required=True)
    s = sub.add_parser("start")
    s.add_argument("--run-dir", type=Path, required=True)
    s.add_argument("command", nargs=argparse.REMAINDER)
    sub.add_parser("stop")
    sub.add_parser("status")
    a = ap.parse_args()
    if a.what == "start":
        command = a.command[1:] if a.command[:1] == ["--"] else a.command
        if not command:
            ap.error("start needs the member's command line after --")
        start(a.run_dir, command)
    elif a.what == "stop":
        stop()
    else:
        status()


if __name__ == "__main__":
    main()
