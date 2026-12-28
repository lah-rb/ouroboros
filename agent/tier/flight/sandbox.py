"""The bubblewrap sandbox one blind judge runs in: what it shows, and nothing else.

Modelled on dev/blind_panel/frontier_cc/run_one.sh, with two differences that a judge needs and a builder did not:

  * The masks are the rule and the binds are the list. Every directory where this machine keeps the user's work
    (`HIDDEN`) is replaced by an empty one, and what the judge needs is bound back by name. In Claude Code's own
    state directory everything but the sign-in is masked, so a directory a later version adds is hidden too.
  * `/run` and `/var` are hidden whole. A read-only bind does not stop a process connecting to a socket, and
    `/run/docker.sock` answers this user: through it a judge could mount and read the entire disk.

The judge's interpreter is a virtual environment inside the repository, on top of a Homebrew Python. Only the
environment, the base Python and the shared libraries they load are bound, found by asking the interpreter and
`ldd`, so no path of this machine is written here.
"""

from __future__ import annotations

import json
import pwd
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

BWRAP = "/usr/bin/bwrap"

#: Replaced by empty directories. /run covers /run/user, /var covers /var/tmp and the logs.
HIDDEN = ("/tmp", "/home", "/mnt", "/media", "/run", "/var")

#: /etc/resolv.conf points here; without it the API's name does not resolve.
RESOLVER = Path("/run/systemd/resolve")

#: The one entry of ~/.claude a judge's process keeps.
SIGN_IN = ".credentials.json"

_INTERPRETER_LINE = re.compile(r"Interpreter: use (.+?) to RUN the games")


class FlightRefused(Exception):
    """The run cannot start as asked. Nothing was run and nothing was written."""


@dataclass(frozen=True)
class Interpreter:
    path: Path
    binds: tuple[Path, ...]  # every path under HIDDEN it needs in order to run


def interpreter_named_in(prompt: str) -> Path:
    """The interpreter a filled FLIGHT_PROMPT.txt allows its judge."""
    named = set(_INTERPRETER_LINE.findall(prompt))
    if len(named) != 1:
        raise FlightRefused(
            "FLIGHT_PROMPT.txt must name one interpreter in a line "
            f'"Interpreter: use <path> to RUN the games"; it names {sorted(named) or "none"}'
        )
    path = Path(named.pop())
    if not path.is_absolute():
        raise FlightRefused(
            f"the interpreter FLIGHT_PROMPT.txt names is not an absolute path: {path}"
        )
    return path


def is_hidden(path: Path) -> bool:
    return any(path.is_relative_to(top) for top in HIDDEN)


def resolve_interpreter(path: Path) -> Interpreter:
    """Ask the interpreter itself what it is made of.

    Paths are bound as the interpreter spells them (a virtual environment names its base through a symlink), and
    bubblewrap follows the link on the outside.
    """
    ask = (
        "import json, sys, sysconfig;"
        "print(json.dumps([sys.prefix, sys.base_prefix, sysconfig.get_config_var('DESTSHARED')]))"
    )
    try:
        out = subprocess.run(
            [str(path), "-I", "-c", ask], capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError) as e:
        raise FlightRefused(f"the packet's interpreter does not run: {e}") from e
    prefix, base, extensions = json.loads(out)
    objects = [str(path), *map(str, sorted(Path(extensions or base).glob("*.so")))]
    # ldd exits non-zero when one object of many is static; the paths it prints are what counts, and the probe
    # proves the interpreter runs.
    listing = subprocess.run(["ldd", *objects], capture_output=True, text=True).stdout
    libraries = {
        Path(word)
        for line in listing.splitlines()
        if line.startswith("\t")
        for word in line.split()
        if word.startswith("/")
    }
    roots = {Path(prefix), Path(base)}
    loose = {
        p for p in libraries | {path} if not any(p.is_relative_to(r) for r in roots)
    }
    return Interpreter(path, tuple(sorted(p for p in roots | loose if is_hidden(p))))


def claude_binary(home: Path) -> Path:
    """The installed CLI's versioned path: the installer's link names the version in use."""
    link = home / ".local" / "bin" / "claude"
    if not link.exists():
        raise FlightRefused(f"Claude Code is not installed at {link}")
    return link.resolve()


def _claude_state(home: Path) -> list[str]:
    """~/.claude read-only, everything in it but the sign-in masked.

    The directory is bound, not the sign-in file alone: Claude Code on the outside renews the sign-in by replacing
    the file, and a bind of the file would keep showing the old one.
    """
    state = home / ".claude"
    if not (state / SIGN_IN).exists():
        raise FlightRefused(f"Claude Code is not signed in: no {SIGN_IN} in {state}")
    argv = ["--ro-bind", str(state), str(state)]
    for entry in sorted(state.iterdir()):
        if entry.name == SIGN_IN:
            continue
        if entry.is_dir():
            argv += ["--tmpfs", str(entry)]
        else:
            argv += ["--ro-bind", "/dev/null", str(entry)]
    return argv


def _walls(interpreter: Interpreter, home: Path) -> list[str]:
    """What every sandbox here has: nothing of the user's but the interpreter, and an environment of its own."""
    argv = [BWRAP, "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc"]
    for top in HIDDEN:
        argv += ["--tmpfs", top]
    argv += ["--dir", "/var/tmp", "--dir", str(home)]
    for path in interpreter.binds:
        argv += ["--ro-bind", str(path), str(path)]
    argv += ["--unshare-pid", "--unshare-ipc", "--unshare-uts"]
    argv += ["--die-with-parent", "--new-session", "--clearenv"]
    user = pwd.getpwuid(os.getuid()).pw_name
    for name, value in {
        "HOME": str(home),
        "USER": user,
        "LOGNAME": user,
        "LANG": "C.UTF-8",
        "SHELL": "/bin/bash",
        "TERM": "dumb",
        "PATH": "/usr/local/bin:/usr/bin:/bin",
    }.items():
        argv += ["--setenv", name, value]
    return argv


def sandbox_argv(
    packet: Path, interpreter: Interpreter, claude: Path, home: Path
) -> list[str]:
    """The judge's sandbox, up to the program it runs. `packet` is the only writable bind."""
    argv = _walls(interpreter, home)
    argv += ["--ro-bind-try", str(RESOLVER), str(RESOLVER)]
    argv += _claude_state(home)
    argv += ["--ro-bind", str(claude), str(claude)]
    argv += ["--bind", str(packet), str(packet)]
    argv += ["--setenv", "DISABLE_AUTOUPDATER", "1"]
    argv += ["--setenv", "CLAUDE_CODE_DISABLE_AUTO_MEMORY", "1"]
    return [*argv, "--chdir", str(packet)]


#: Where a launched artifact's copy stands. Its parent is read-only; the rest of the private /tmp is not.
LAUNCH_DIR = "/tmp/launch/artifact"


def launch_argv(artifact: Path, interpreter: Interpreter, home: Path) -> list[str]:
    """The sandbox one artifact is started in, up to the program: the judge's walls, less what only Claude Code
    needs. No sign-in, no network, and the packet's side read-only; the working directory is an empty LAUNCH_DIR.
    """
    parent = str(Path(LAUNCH_DIR).parent)
    argv = _walls(interpreter, home)
    argv += ["--unshare-net", "--ro-bind", str(artifact), str(artifact)]
    argv += ["--tmpfs", parent, "--tmpfs", LAUNCH_DIR, "--remount-ro", parent]
    return [*argv, "--chdir", LAUNCH_DIR]
