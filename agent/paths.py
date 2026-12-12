"""Shared filesystem anchors for the agent package.

The one place the repository root and the directories under it are
derived (stdlib only, so tools and adapters can import it too).
"""

import os
import subprocess

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The LLMVP GraphQL endpoint a local server listens on by default.
DEFAULT_LLMVP_ENDPOINT = "http://localhost:8008/graphql"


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
