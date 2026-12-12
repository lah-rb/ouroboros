"""Shared filesystem anchors for the agent package.

The one place the repository root and the directories under it are
derived (stdlib only, so tools and adapters can import it too).
"""

import glob
import os
import subprocess
from pathlib import Path

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The LLMVP GraphQL endpoint a local server listens on by default.
DEFAULT_LLMVP_ENDPOINT = "http://localhost:8008/graphql"


def runs_root() -> Path:
    """Where run artefacts live (the machine knob OUROBOROS_RUNS,
    ~/ouroboros-runs by default): never /tmp, which is tmpfs and cleaned."""
    from agent.knobs import knob

    return Path(os.path.expanduser(knob("OUROBOROS_RUNS")))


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
    import importlib.util
    import sys

    if name in sys.modules:
        return sys.modules[name]
    path = os.path.join(_REPO_ROOT, "tools", "pdf_extract", f"{name}.py")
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
