"""Pieces the command-line parsers share (ouroboros.py, agent/history/cli.py,
agent/trace_cli.py)."""

from __future__ import annotations

import argparse
import os
import sys


def working_dir_parser(default: str | None = None) -> argparse.ArgumentParser:
    """A parent parser (``parents=[...]``) carrying ``--working-dir``.

    A sub-command whose parent parser declares ``--working-dir`` too passes
    ``default=argparse.SUPPRESS``: argparse copies every value a sub-command
    parses, defaults included, over its parent's, so a ``None`` default
    there would erase ``parent --working-dir X sub``.
    """
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--working-dir", default=default, help="Working directory (default: cwd)"
    )
    return parser


def resolve_working_dir(raw: str | None) -> str:
    """Absolute working directory from a CLI flag or YAML value, `~` and all.

    `~` is expanded HERE because os.path.realpath does not do it, and a
    mission YAML is the one place the tilde reaches Python unexpanded — an
    interactive shell expands `--working-dir ~/corpora/x` before argv, but
    a quoted `working_dir: "~/corpora/x"` in YAML arrives literally and
    would resolve to a directory named `~` under the repo.

    That tilde is the point: it is what lets a COMMITTED mission file name
    a corpus without naming a machine. The alternative is the absolute path
    that shipped `/Users/lah-rb/corpora/ouroboros-spectra` to a Linux box
    and cost 99 papers (see manager._rebind_working_directory).
    """
    return os.path.realpath(os.path.expanduser(raw or os.getcwd()))


def load_mission_or_exit(args: argparse.Namespace, hint: str = ""):
    """Open the mission at --working-dir (or cwd); exit 1 when none exists,
    printing ``hint`` under the message when given.

    The shared front door for `start` and every mission-management
    subcommand. Returns (PersistenceManager, MissionState).
    """
    from agent.persistence.manager import PersistenceManager

    pm = PersistenceManager(resolve_working_dir(args.working_dir))
    mission = pm.load_mission()
    if mission is None:
        print("No active mission found.")
        print(f"  (looked in {pm.agent_dir}/)")
        if hint:
            print(f"  {hint}")
        sys.exit(1)
    return pm, mission
