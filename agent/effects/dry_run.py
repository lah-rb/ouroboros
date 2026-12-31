"""The ``dry_run`` effects profile: a mission's run in a copy of its working
directory, up to the first act outside that copy.

A COPY, not an overlay in memory: the flows read back what they wrote, and not
only through the effects (the structural sweep asks the disk whether a file
exists; projections open files). In a copy every such read is right, and
nothing a flow writes, the mission's own state and history included, can reach
the directory it was made from.

A COMMAND ENDS THE RUN. Its output decides what the next step does (is the
program broken? did the install work?), and a dry run has none. Any answer made
up for it would send the flows after a fault that is not there, so the run
stops there and says what it would have run (``DryRunEnded``).

The model is really asked, and the web is really read (GET): neither changes
the project.
"""

from __future__ import annotations

import os
import shlex
import shutil
import tempfile
from typing import Any

from agent.effects.local import LocalEffects
from agent.effects.protocol import (
    CommandResult,
    DownloadResult,
    HttpResult,
    WriteResult,
)
from agent.persistence.manager import agent_dir_path

#: The connection and the session a terminal gets. Opening one tells a flow
#: nothing; the first text sent to it is the act that ends the run.
_TERMINAL = "dry-run-terminal"


class DryRunEnded(BaseException):
    """The run reached an act a dry run does not do. Not an ``Exception``:
    dozens of actions catch those and go on as if the act had failed."""


def copy_for_dry_run(working_dir: str) -> str:
    """A copy of ``working_dir``, its mission included, for a dry run to work
    in; kept afterwards, for the reader to compare. The mission's recorded
    history stays behind: the dry run records its own."""
    from agent.history.store import HISTORY_DIR

    agent_dir = agent_dir_path(working_dir)

    def left_behind(directory: str, names: list[str]) -> list[str]:
        return [HISTORY_DIR] if directory == agent_dir and HISTORY_DIR in names else []

    parent = tempfile.mkdtemp(prefix="ouroboros-dry-run-")
    copy = os.path.join(parent, os.path.basename(working_dir))
    # Links stay links: one that leads out of the copy is refused by the path
    # check every effect makes, never followed back to the original.
    shutil.copytree(working_dir, copy, symlinks=True, ignore=left_behind)
    return copy


class DryRunEffects(LocalEffects):
    """LocalEffects on a copy of the working directory (copy_for_dry_run),
    which writes there and ends the run at any other act. ``intended`` lists,
    in order, what the mission would have done."""

    def __init__(self, working_directory: str, **kw: Any) -> None:
        super().__init__(working_directory, **kw)
        self.intended: list[str] = []

    def _end(self, act: str) -> DryRunEnded:
        self.intended.append(act)
        return DryRunEnded(act)

    def _written(self, verb: str, result: WriteResult) -> WriteResult:
        if result.success:
            self.intended.append(f"{verb} {result.path} ({result.bytes_written} bytes)")
        return result

    async def write_file(self, path: str, content: str) -> WriteResult:
        return self._written("write", await super().write_file(path, content))

    async def append_file(self, path: str, content: str) -> WriteResult:
        return self._written("append to", await super().append_file(path, content))

    async def http_download(self, url: str, path: str, **kw: Any) -> DownloadResult:
        result = await super().http_download(url, path, **kw)
        if result.success:
            self.intended.append(f"download {url} to {path}")
        return result

    async def http_request(self, method: str, url: str, **kw: Any) -> HttpResult:
        if method.upper() not in ("GET", "HEAD"):
            raise self._end(f"send {method.upper()} {url}")
        return await super().http_request(method, url, **kw)

    async def run_command(
        self, command: list[str], working_dir: str | None = None, timeout: int = 30
    ) -> CommandResult:
        raise self._end(f"run: {shlex.join(command)}")

    async def mcp_connect(
        self, server_name: str, server_command: list[str] | None = None
    ) -> str:
        if server_name == "terminal":
            return _TERMINAL
        return await super().mcp_connect(server_name, server_command)

    async def mcp_call_tool(
        self, connection_id: str, tool_name: str, arguments: dict, **kw: Any
    ) -> dict:
        if connection_id != _TERMINAL:
            return await super().mcp_call_tool(
                connection_id, tool_name, arguments, **kw
            )
        if tool_name == "create_session":
            return {"session_id": _TERMINAL}
        text = str(arguments.get("text") or tool_name).strip()
        raise self._end(f"run in a terminal: {text}")

    async def mcp_disconnect(self, connection_id: str) -> None:
        if connection_id != _TERMINAL:
            await super().mcp_disconnect(connection_id)

    def report(self, ended: bool) -> str:
        """What the run would have done, for the person who started it."""
        lines = [f"Dry run: {len(self.intended)} act(s) the mission would have done"]
        lines += [f"  {n}. {act}" for n, act in enumerate(self.intended, 1)]
        if ended:
            lines.append(
                "  The dry run ended there: what follows depends on a result it "
                "does not have."
            )
        lines.append(f"  Its files and its mission are in {self.working_directory}")
        return "\n".join(lines)
