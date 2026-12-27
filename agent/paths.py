"""Shared filesystem anchors for the agent package.

The one place the repository root and the directories under it are
derived (stdlib only, so tools and adapters can import it too).
"""

import glob
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The LLMVP GraphQL endpoint a local server listens on by default.
DEFAULT_LLMVP_ENDPOINT = "http://localhost:8008/graphql"


def runs_root() -> Path:
    """Where run artefacts live (the machine knob OUROBOROS_RUNS,
    ~/ouroboros-runs by default): never /tmp, which is tmpfs and cleaned."""
    from agent.knobs import knob

    return Path(os.path.expanduser(knob("OUROBOROS_RUNS")))


def mission_archive_root() -> Path:
    """Where `mission clean --archive` puts a mission when no place is named, and
    where the tier runner puts an arm's old workspace (the machine knob
    OUROBOROS_MISSION_ARCHIVE, <runs root>/mission_archive by default: beside the
    receipts that name what is in it)."""
    from agent.knobs import knob

    named = knob("OUROBOROS_MISSION_ARCHIVE")
    return Path(os.path.expanduser(named)) if named else runs_root() / "mission_archive"


def flights_root() -> Path:
    """Where the blind flights' packets and their keys/ live (the machine knob
    OUROBOROS_FLIGHTS, ~/tier_flights by default)."""
    from agent.knobs import knob

    return Path(os.path.expanduser(knob("OUROBOROS_FLIGHTS")))


def repo_root() -> str:
    """Absolute path of the repository root (the dir containing agent/)."""
    return _REPO_ROOT


def agent_dir() -> str:
    """Absolute path of the agent package."""
    return os.path.join(_REPO_ROOT, "agent")


def flows_dir() -> str:
    """Absolute path of the CUE flow sources (flows/)."""
    return os.path.join(_REPO_ROOT, "flows")


def compiled_flows_path() -> str:
    """Absolute path of the compiled flow definitions (flows/compiled.json)."""
    return os.path.join(_REPO_ROOT, "flows", "compiled.json")


def prompts_dir() -> str:
    """Absolute path of the prompt templates (prompts/)."""
    return os.path.join(_REPO_ROOT, "prompts")


def pdf_extract_lib(name: str):
    """tools/pdf_extract/<name>.py, loaded by path (once per process, under
    `name` in sys.modules). Those stdlib-only modules are shared with the OCR
    tool, which runs in its own venv and cannot import the agent package, so
    the agent reads the tool's definitions rather than keeping copies."""
    if name in sys.modules:
        return sys.modules[name]
    return _load_by_path(
        name, os.path.join(_REPO_ROOT, "tools", "pdf_extract", f"{name}.py")
    )


def llmvp_lib(module: str):
    """llmvp/<module>.py ("inference/token_record"), loaded by path, once per
    process. LLMVP runs in its own venv and its packages do not import here, so
    this is only for a module that imports nothing of LLMVP's and says so: one
    whose file format both sides hold in common (2026-12-25)."""
    name = "llmvp_lib_" + module.replace("/", "_")
    if name in sys.modules:
        return sys.modules[name]
    return _load_by_path(name, os.path.join(_REPO_ROOT, "llmvp", f"{module}.py"))


def blind_panel_lib(name: str):
    """dev/blind_panel/<name>.py, loaded by path: a script there that also runs
    under a bare python3, with no package around it."""
    return _load_by_path(
        name, os.path.join(_REPO_ROOT, "dev", "blind_panel", f"{name}.py")
    )


def _load_by_path(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def code_stamp() -> tuple[str, bool | None]:
    """The repository's short HEAD sha and whether the tree is dirty.

    The sha is "" when git cannot name HEAD; dirty is None when git cannot
    tell (each call times out after 5 s).
    """

    def git(*argv: str) -> str:
        return subprocess.run(
            ["git", "-C", _REPO_ROOT, *argv],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()

    try:
        sha = git("rev-parse", "--short", "HEAD")
    except Exception:
        return "", None
    try:
        dirty = bool(git("status", "--porcelain"))
    except Exception:
        return sha, None
    return sha, dirty


def glob_in(directory, pattern: str, *, recursive: bool = False) -> list[str]:
    """The paths under *directory* that match *pattern*. Only the pattern is a
    glob: the directory is taken literally, so a workspace named ``arm[c]`` is
    a directory and not a character class."""
    return glob.glob(
        os.path.join(glob.escape(str(directory)), pattern), recursive=recursive
    )
