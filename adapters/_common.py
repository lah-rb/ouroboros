"""Shared seams for the benchmark adapters.

The adapters were built sequentially (tb → swe → gaia → tau) and each
re-implemented these; one copy each now. Domain logic stays per-adapter.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import tempfile
from typing import Optional

from agent.knobs import knob
from agent.paths import DEFAULT_LLMVP_ENDPOINT, runs_root

log = logging.getLogger(__name__)


def llmvp_endpoint() -> str:
    """The LLMVP GraphQL endpoint: the OURO_LLMVP knob, else the default.

    Previously three adapters hardcoded the literal with no env fallback, so
    their runs could not be repointed at a non-default server.
    """
    return knob("OURO_LLMVP") or DEFAULT_LLMVP_ENDPOINT


def _say_what_records_stay(agent_dir: str) -> None:
    """The mission's workspace is about to be removed, and its token records are
    files of the server's: say what is left there and what lists and removes it.
    Nothing here deletes one (the operator, 2026-12-25)."""
    from agent.history.records import summary

    try:
        left = summary(agent_dir)
    except Exception:  # noqa: BLE001 — the preserving itself went well
        log.warning("the mission's token records could not be read", exc_info=True)
        return
    if left:
        log.info(
            "%s; list, archive or delete them: ouroboros.py mission clean --agent-dir %s",
            left,
            agent_dir,
        )


def preserve_agent_dir(host_dir: str, dst: str) -> bool:
    """Copy the mission's .agent dir (mission.json + traces) to dst, best-effort.

    Returns True when something was preserved. Never raises — preservation
    must not mask the run's own outcome.
    """
    src = os.path.join(host_dir, ".agent")
    try:
        if os.path.isdir(src):
            shutil.copytree(src, dst, dirs_exist_ok=True)
            _say_what_records_stay(dst)
            return True
    except Exception:
        pass
    return False


def benchmark_workspace(name: str) -> str:
    """A new directory for one benchmark mission: under the runs root, not /tmp
    (a tmpfs), because one whose mission cannot be archived stays there."""
    root = runs_root() / name
    root.mkdir(parents=True, exist_ok=True)
    return tempfile.mkdtemp(prefix=f"ouro-{name}-", dir=root)


def archive_workspace(workspace: str, archive: Optional[str] = None) -> str:
    """The mission in a benchmark_workspace is over: archive it whole, through
    `mission clean` (the operator, 2026-12-25: no runner removes a mission's
    state by itself). ``archive``: under which directory; None: the default. The
    archive's path, "" when it stays where it is, which is logged with why.
    Never raises: the run's own outcome is already there."""
    from agent.cleanup.aside import Held, set_aside

    try:
        kept = set_aside(workspace, archive=archive)
        os.rmdir(workspace)
        return kept
    except Held as held:
        log.warning(
            "%s stays: %s; settle it: %s", workspace, "; ".join(held.why), held.command
        )
    except Exception:  # noqa: BLE001 — see above
        log.warning("%s stays: it could not be archived", workspace, exc_info=True)
    return ""


def seed_workspace_venv(workspace: str, timeout: int = 120) -> None:
    """Create an isolated .venv inside the workspace.

    Keeps mission pip installs OUT of the repo venv (the httpx 0.28→0.13
    downgrade poisoning). Raises on failure — an unisolated workspace is
    worse than a failed setup.
    """
    subprocess.run(
        [sys.executable, "-m", "venv", os.path.join(workspace, ".venv")],
        check=True,
        capture_output=True,
        timeout=timeout,
    )


def prune_mode(env_var: str, default: str = "run_end") -> str:
    """Parse an image-prune policy env var: off | run_end | per_instance.

    One parser for the SWE and TB prune policies (same three modes, different
    container-lifecycle owners — see each module's docstring).
    """
    mode = os.environ.get(env_var, default).strip().lower()
    return mode if mode in ("off", "run_end", "per_instance") else default


def remove_image(client, image: str, label: str = "") -> None:
    """Best-effort Docker image removal (frees the layer cache the VM holds
    resident). A missing/in-use image must never break the run."""
    if not client or not image:
        return
    import logging

    log = logging.getLogger(__name__)
    prefix = f"{label}: " if label else ""
    try:
        client.images.remove(image, force=True)
        log.info("%spruned image %s", prefix, image)
    except Exception as e:  # noqa: BLE001
        log.warning("%simage prune failed for %s: %s", prefix, image, e)


class IncrementalPredictions:
    """Resume-able predictions JSONL: load done ids, append one row per
    finish. The shared contract behind the SWE and GAIA runners' resume
    (previously two hand-rolled implementations with drift — one tolerated
    malformed lines, the other crashed on them; this one tolerates)."""

    def __init__(self, path: str, id_key: str, load: bool = True):
        import json
        import os

        self.path = path
        self.id_key = id_key
        self.rows: list[dict] = []
        self.done: set[str] = set()
        if load and os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except Exception:
                        continue
                    rid = str(row.get(id_key, "") or "")
                    if rid and rid not in self.done:
                        self.done.add(rid)
                        self.rows.append(row)

    def append(self, row: dict) -> None:
        import json

        self.rows.append(row)
        rid = str(row.get(self.id_key, "") or "")
        if rid:
            self.done.add(rid)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
