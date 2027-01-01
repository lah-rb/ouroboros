"""LocalEffects — real filesystem, real subprocess, path-scoped.

All file paths are resolved relative to a working directory. Path traversal
above the working directory is blocked. Every operation is automatically
logged with method name, arguments (content truncated), result summary,
timestamp, and duration.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import signal
import sys
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from agent.credentials import EXA_KEY_FILE, user_agent
from agent.knobs import knob
from agent.effects.capacity import CapacityFeed
from agent.effects.inference import InferenceEffect
from agent.effects.route import DEFAULT_DOMAIN, lane_route
from agent.paths import DEFAULT_LLMVP_ENDPOINT, glob_in
from agent.persistence.manager import AGENT_DIR, mission_path
from agent.history.excludes import is_excluded_dir
from agent.history.store import HISTORY_MODES, HistoryStore
from agent.trace import (
    build_inference_call,
    get_current_branch,
    HealthSample,
    CommandRun,
    McpToolCall,
    NotePushed,
    PromptBackstop,
    RunSummary,
    SessionEnd,
    SessionSnapshot,
    SessionStart,
    TraceEvent,
    _NOTE_PREVIEW_CHARS,
    _truncate_preview,
    fold_event,
    finalize_ledger,
    get_step_context,
    ledger_add_ms,
    new_ledger,
    step_fields,
)
from agent.effects.protocol import (
    CommandResult,
    DirEntry,
    DirListing,
    DownloadRefusal,
    DownloadResult,
    EffectsLogEntry,
    FileContent,
    HttpResult,
    InferenceResult,
    SearchMatch,
    SearchResults,
    WriteResult,
)

if TYPE_CHECKING:
    from agent.mcp_client import MCPClient

logger = logging.getLogger(__name__)

# How often to sample the server's cache/feature register. The counters are
# monotonic so first-and-last is enough for a delta; the interval only bounds
# how much of the tail a crashed run loses. 20 keeps the cost near zero on a
# structural phase of a few hundred inferences.
# Every 5th call, not every 20th. The delta needs TWO samples, and a single
# empty return (busy server, transport blip) used to cost the whole register:
# a 37-inference run sampled at call 1, missed at call 20, and reported
# samples=1 / delta=None — the flow question unanswered on a run that had
# every chance to answer it. One small GraphQL read per five inferences.
_HEALTH_SAMPLE_EVERY = 5


class PathTraversalError(Exception):
    """Raised when a path attempts to escape the working directory."""

    pass


def workspace_history_mode(working_dir: str) -> str:
    """The history mode of the mission that owns ``working_dir``:
    OURO_HISTORY > its .agent/mission.json config.history > "full" (no
    mission, or none chosen)."""
    from agent.mission_config import resolve_history_mode

    configured = None
    try:
        with open(mission_path(working_dir)) as fh:
            configured = (json.load(fh).get("config") or {}).get("history")
    except (OSError, ValueError, AttributeError):
        configured = None
    return resolve_history_mode(None, configured)


class LocalEffects:
    """Real effects implementation — hits actual filesystem and subprocesses.

    All file paths are resolved relative to `working_directory`.
    Path traversal above the working directory is blocked.
    Every method call is automatically logged.
    """

    # Files live on the real filesystem under working_directory (resolved by
    # _resolve_path): readers that keep an incremental index of an append-only
    # file (agent.databank._read_jsonl_records) may read the disk directly.
    disk_backed = True

    # Host-tool capability: run_command executes on the HOST here, so actions
    # may invoke host-venv tools (vl_inspect, audio_transcribe, pdf_extract).
    # ContainerEffects overrides to False — its run_command executes INSIDE
    # the task container, where those tools don't exist.
    supports_host_tools: bool = True

    def __init__(
        self,
        working_directory: str,
        llmvp_endpoint: str | None = None,
        model_default_temperature: float = 0.7,
        http_transport=None,
        llmvp_domains: dict | None = None,
        fleet: dict | None = None,
        history_mode: str | None = None,
        history_meta: dict | None = None,
        history_snapshotter: Any = None,
        history_snapshot: bool = True,
        inference_factory: Callable[..., InferenceEffect] | None = None,
    ) -> None:
        self._working_dir = os.path.realpath(working_directory)
        if not os.path.isdir(self._working_dir):
            raise ValueError(f"Working directory does not exist: {self._working_dir}")
        # Bounded: appended on EVERY effect call; an unbounded list was
        # the agent process's one true leak on 24/7 missions (memory
        # audit — nothing ever read or cleared it). Recent tail only.
        self._log: deque[EffectsLogEntry] = deque(maxlen=2000)
        # Inference client — lazy-initialized only when run_inference is called
        self._inference: InferenceEffect | None = None
        # What builds the inference client of an endpoint (_get_inference),
        # called as inference_factory(endpoint=, model_default_temperature=,
        # model=) once per endpoint and model: InferenceEffect, unless the
        # caller (a test, a tool with a canned server) hands in its own.
        self._inference_factory = inference_factory or InferenceEffect
        # Persistence manager — lazy-initialized only when persistence methods are called
        self._persistence = None
        self._llmvp_endpoint = llmvp_endpoint or DEFAULT_LLMVP_ENDPOINT
        # Per-DOMAIN inference routing: {"curate": {"endpoint": ..., "model": ...}}.
        #
        # One mission is one PROCESS (drain_lane.ClaimSet is in-process only, so
        # a second agent would double-claim the same papers). Routing a lane's
        # inference to another host keeps that invariant — the claims, the
        # booking and the gates all stay here — while moving only the tokens.
        # Both endpoint and model are per-domain because a registry name is
        # host-local: the same weights are "muse-glimmer-30b-cuda" here and
        # "muse-glimmer-30b-swarm" on the mac.
        self._llmvp_domains: dict = dict(llmvp_domains or {})
        # The mission's fleet block (agent/scheduler/fleet.py); {} = no fleet
        # lanes. The worker pool reads it at start and merges its routes in.
        self._fleet: dict = dict(fleet or {})
        # One client per endpoint, not per domain: two domains pointed at the
        # same host must share a client or they double the watchdog polling.
        self._inference_by_endpoint: dict[str, InferenceEffect] = {}
        self._model_default_temperature = model_default_temperature
        # session_id -> tokens the session holds after its last turn.
        self._session_tokens: dict[str, int] = {}
        # HTTP client — lazy; http_transport lets tests inject
        # httpx.MockTransport without monkeypatching.
        self._http_client = None
        self._http_transport = http_transport
        # Per-path append locks: append_file serializes concurrent appenders
        # to the same file so interleaved coroutines (overlap lanes, future
        # parallel flow branches) can never tear or drop lines.
        self._append_locks: dict[str, asyncio.Lock] = {}
        # run_command's drain after a timeout's group kill, in seconds: a
        # descendant that left the process group (setsid, a daemonising
        # server) can hold the pipes open past the kill. An instance attribute
        # so a test can shrink it (TESTING.md: drain and settle timings).
        self._kill_drain_s: float = 5
        # THE HISTORY STORE (agent/history): every trace event becomes a
        # parquet row under .agent/history/ — the full prompt, response and
        # thinking of every turn by default. Opened on the first event that
        # names the mission (the id is not known at construction); "metrics"
        # keeps the rows but blanks the content; "off" keeps only the
        # in-memory ledger. Two processes on one workspace is an error the
        # store's LOCK makes loud rather than a corruption it hides.
        #
        # THE WORKSPACE'S MISSION DECIDES when the caller does not (2026-10-04).
        # `ouroboros.py start` resolves the mode and passes it, but forty-odd
        # helpers (booking scripts, benches, repair and re-bank tools) build
        # LocalEffects on a mission's workspace directly; with a hard "full"
        # default each one opened the store lazily — snapshotting the
        # workspace and taking its lock — whatever the mission had chosen. The
        # scraper's corpus is the case this exists for (history "off": see
        # missions/spectra_scrape.yaml). OURO_HISTORY still outranks it.
        if history_mode is None:
            history_mode = workspace_history_mode(self._working_dir)
        if history_mode not in HISTORY_MODES:
            raise ValueError(
                f"history_mode must be one of {HISTORY_MODES}, got {history_mode!r}"
            )
        self.history_mode: str = history_mode
        self._history_meta: dict = dict(history_meta or {})
        self._history_snapshotter = history_snapshotter
        # Workspace tree snapshots (agent/history/snapshot.py) ride along by
        # default; ContainerEffects turns them off (its workspace is in a
        # container, the host dir holds only .agent).
        self._history_snapshot = bool(history_snapshot)
        self._history: HistoryStore | None = None
        self._history_closed = False
        self._history_run_start_pending = False
        self._health_sample_calls = 0
        self._health_sample_warned = False
        # Finite time + token ledger (the "head"): folded incrementally in
        # emit_trace, serialized to <trace>.summary.json each flush. Run span
        # starts at the first emitted event. _traced_mission_id captures the
        # first non-empty mission_id so the trace file isn't named unknown_*
        # if a bootstrap event lacks it. _session_started_at backs SessionEnd
        # span timing (the close-RPC wall_ms alone misses the session lifetime).
        self._ledger: dict = new_ledger()
        self._run_start_monotonic: float | None = None
        self._traced_mission_id: str = ""
        self._session_started_at: dict[str, float] = {}
        # session id -> the routed domain it was opened on (absent = default)
        self._session_domain: dict[str, str] = {}
        # The capacity feed on the default server (_get_capacity) and one per
        # routed host (capacity_host_feed), both started lazily.
        self._capacity: CapacityFeed | None = None
        self._host_feeds: dict[str, CapacityFeed] = {}
        # Unrouted domains already warned about (_get_inference).
        self._unknown_domains_warned: set[str] = set()

    # ── History store ─────────────────────────────────────────────

    @property
    def capture_thinking(self) -> bool:
        """Fetch chain-of-thought per call (one extra RPC) — full mode only."""
        return self.history_mode == "full"

    @property
    def history(self) -> HistoryStore | None:
        return self._history

    def history_open(self, mission_id: str, **meta: Any) -> HistoryStore | None:
        """Open the run's store explicitly (cmd_start does this once the
        mission is loaded); emit_trace opens it lazily otherwise."""
        if self.history_mode == "off" or self._history_closed:
            return None
        if self._history is None:
            snapshotter = self._history_snapshotter
            if snapshotter is None and self._history_snapshot:
                from agent.history.snapshot import WorkspaceSnapshotter
                from agent.history.store import REPO_DIR, history_dir

                snapshotter = WorkspaceSnapshotter(
                    self._working_dir,
                    os.path.join(history_dir(self._working_dir), REPO_DIR),
                    extra_excludes=tuple(
                        self._history_meta.get("snapshot_excludes") or ()
                    ),
                )
                self._history_snapshotter = snapshotter
            self._history = HistoryStore.open_for_run(
                self._working_dir,
                mission_id or "unknown",
                self.history_mode,
                snapshotter=snapshotter,
                meta={"endpoint": self._llmvp_endpoint, **self._history_meta, **meta},
            )
            # The first tree snapshot lands on the first awaited event.
            self._history_run_start_pending = snapshotter is not None
        return self._history

    async def history_checkpoint(
        self, source: str, trigger: str = "", ctx: dict | None = None
    ) -> str | None:
        """Snapshot the workspace tree into the history (a commits row when
        it changed). None when history is off or no snapshotter is wired.
        ``ctx`` names the step when the caller is outside its step_context
        (the runtime's StepEnd sites); otherwise the bound context is used."""
        if self._history is None:
            return None
        ctx = dict(ctx or get_step_context() or {})
        ctx.setdefault("branch", get_current_branch())
        return await self._history.checkpoint(source, trigger, ctx)

    async def history_restore(self, commit_sha: str, trigger: str = "") -> bool:
        """Restore the workspace tree to a recorded commit through the store
        (see HistoryStore.restore_tree). False when history is off or has no
        snapshotter — the caller then reports that the edit stayed."""
        if self._history is None:
            return False
        ctx = dict(get_step_context() or {})
        ctx.setdefault("branch", get_current_branch())
        return await self._history.restore_tree(commit_sha, trigger=trigger, ctx=ctx)

    async def workspace_log(self) -> list[dict] | None:
        """See the protocol. None without a store that keeps the trees."""
        if self._history is None or self._history_snapshotter is None:
            return None
        from agent.history.reader import workspace_log

        await self._history.flush("workspace_log")
        agent_dir = os.path.join(self._working_dir, AGENT_DIR)
        return await asyncio.to_thread(workspace_log, agent_dir)

    async def history_close(self, final_status: str = "ended") -> None:
        """Finalize the ledger into the run's summary and close the store.
        Called by drain_effects at teardown; events after this only fold
        the in-memory ledger."""
        self._history_closed = True
        store, self._history = self._history, None
        if store is None:
            return
        summary = None
        if self._run_start_monotonic is not None:
            total = (time.monotonic() - self._run_start_monotonic) * 1000
            summary = finalize_ledger(self._ledger, total)
        await store.close(final_status, summary)

    async def _record_turn(
        self,
        result: Any,
        *,
        prompt: str,
        wall_ms: float,
        config_overrides: dict | None,
        purpose: str,
        session_id: str = "",
        endpoint: str = "",
        domain: str = "",
        static_prefix: str | None = None,
        flow_key: str | None = None,
    ) -> None:
        """Every inference call made from inside a flow becomes one turn row.

        Emitted HERE, in the effect, so the 13 action modules that call
        run_inference directly are recorded too — the runtime no longer emits
        for the calls it originates. Outside a bound step context (tests,
        tooling) nothing is recorded, as before. Best-effort: a telemetry
        failure must never fail the inference that already succeeded.
        """
        if get_step_context() is None:
            return
        try:
            thinking = ""
            # Whenever the call generated anything, its answer empty or not.
            # A turn that ended inside its reasoning answers "" and its
            # thinking is the whole of what it did: the summary of loop 2 of
            # qwen3.8's open polish arm (2026-12-21) was recorded as 603
            # tokens and nothing, while the server held 2,798 characters of
            # its plan and the start of a draft, inside an unclosed think.
            generated = int(
                getattr(result, "generated_tokens", 0)
                or getattr(result, "tokens_generated", 0)
                or 0
            )
            # A vision call carries no id to ask by (_request_identity), and the
            # server's most recent generation may be another request's.
            asked_by_id = purpose != "vision_inference"
            if self.capture_thinking and generated > 0 and asked_by_id:
                # Correlate on the session id for session turns and the
                # client-minted request id for stateless calls; fall back to
                # "the most recent generation" only when the id yields nothing.
                # From the host that SERVED the turn: a routed turn asked the
                # local server, got nothing for its id, then took the local
                # server's most recent generation -- another request's thinking.
                key = session_id or str(getattr(result, "request_id", "") or "")
                routed = bool(domain) and domain != DEFAULT_DOMAIN
                thinking = await self.fetch_thinking(key, domain=domain) if key else ""
                if not thinking and not session_id and not routed:
                    thinking = await self.fetch_thinking()
            await self.emit_trace(
                build_inference_call(
                    result,
                    prompt=prompt,
                    response_text=getattr(result, "text", "") or "",
                    thinking=thinking,
                    wall_ms=wall_ms,
                    config_overrides=config_overrides,
                    purpose=purpose,
                    session_id=session_id,
                    endpoint=endpoint,
                    domain=domain,
                    static_prefix=static_prefix,
                    flow_key=flow_key,
                )
            )
        except Exception:  # noqa: BLE001
            logger.warning("history: turn record failed", exc_info=True)

    @property
    def working_directory(self) -> str:
        return self._working_dir

    # ── Project interpreter pinning ───────────────────────────────

    def venv_env_overrides(self) -> dict[str, str]:
        """Env overrides that activate the project's uv venv when one exists at
        ``<working_dir>/.venv``.

        Returns ``VIRTUAL_ENV`` plus a ``PATH`` with the venv's ``bin`` prepended,
        so bare ``python`` and installed console scripts resolve to the
        per-project interpreter — not whatever ``python`` happens to sit first on
        the ambient PATH. Empty dict when there is no project venv (callers then
        keep the inherited environment unchanged). Used by both ``run_command``
        and the interactive PTY so validation and execution share one interpreter.
        """
        venv = os.path.join(self._working_dir, ".venv")
        bindir = os.path.join(venv, "bin")
        if not (
            os.path.isfile(os.path.join(bindir, "python"))
            or os.path.isfile(os.path.join(bindir, "python3"))
        ):
            return {}
        # An EMPTY venv must not shadow a working interpreter. `bin/python`
        # existing was the whole test, and an empty `uv venv` passes it — so a
        # venv created with nothing installed hid a system Python that had the
        # project's dependencies, and every command and PTY for the rest of the
        # mission ran under the empty one (dev/POOLSIDE_TRAP_ROOTCAUSE.md).
        #
        # Activating a venv with zero installed distributions can never help:
        # it is neutral for a stdlib-only project and actively harmful when the
        # dependencies live in the ambient interpreter. So decline it.
        if not self._venv_has_distributions(venv):
            logger.warning(
                "ignoring %s — it has no installed distributions; using the "
                "ambient interpreter so a bare venv cannot shadow it",
                venv,
            )
            return {}
        return {
            "VIRTUAL_ENV": venv,
            "PATH": bindir + os.pathsep + os.environ.get("PATH", ""),
        }

    @staticmethod
    def _venv_has_distributions(venv: str) -> bool:
        """True when the venv's site-packages holds at least one installed
        distribution. Scans for a ``*.dist-info`` marker and short-circuits on
        the first hit, so this stays cheap enough to run per command. Not cached:
        an install lands mid-mission and the answer must change with it."""
        for libdir in glob_in(venv, os.path.join("lib", "python*", "site-packages")):
            try:
                with os.scandir(libdir) as entries:
                    for e in entries:
                        if e.name.endswith(".dist-info"):
                            return True
            except OSError:
                continue
        return False

    def _command_env(self) -> dict[str, str]:
        """Subprocess env for project commands: the inherited environment plus
        the mission's run knobs (the host tools read them as environment
        variables), with the project venv activated when present (PYTHONHOME
        cleared so the venv's interpreter is authoritative)."""
        from agent.knobs import env_overlay

        env = {**os.environ, **env_overlay()}
        overrides = self.venv_env_overrides()
        if overrides:
            env.update(overrides)
            env.pop("PYTHONHOME", None)
        return env

    # ── Path scoping ──────────────────────────────────────────────

    def _resolve_path(self, path: str) -> str:
        """Resolve a path relative to working_directory, blocking traversal.

        Args:
            path: Relative or absolute path.

        Returns:
            Absolute resolved path within the working directory.

        Raises:
            PathTraversalError: If the resolved path escapes the working directory.
        """
        # Join with working dir if relative
        if not os.path.isabs(path):
            resolved = os.path.realpath(os.path.join(self._working_dir, path))
        else:
            resolved = os.path.realpath(path)

        # Verify it's within the working directory
        if (
            not resolved.startswith(self._working_dir + os.sep)
            and resolved != self._working_dir
        ):
            raise PathTraversalError(
                f"Path {path!r} resolves to {resolved!r} which is outside "
                f"working directory {self._working_dir!r}"
            )
        return resolved

    # ── Logging ───────────────────────────────────────────────────

    def _log_entry(
        self,
        method: str,
        args_summary: str,
        result_summary: str,
        start_time: float,
    ) -> None:
        """Record an effects log entry."""
        duration_ms = (time.monotonic() - start_time) * 1000
        entry = EffectsLogEntry(
            method=method,
            args_summary=args_summary,
            result_summary=result_summary,
            timestamp=datetime.now(timezone.utc).isoformat(),
            duration_ms=round(duration_ms, 2),
        )
        self._log.append(entry)
        logger.debug(
            "Effects: %s(%s) → %s [%.1fms]",
            method,
            args_summary,
            result_summary,
            duration_ms,
        )

    def get_log(self) -> list[EffectsLogEntry]:
        """Return the accumulated effects log entries."""
        return list(self._log)

    def clear_log(self) -> None:
        """Clear the effects log."""
        self._log.clear()

    # ── File operations ───────────────────────────────────────────

    async def read_file(self, path: str) -> FileContent:
        """Read a file relative to the working directory."""
        start = time.monotonic()
        try:
            resolved = self._resolve_path(path)
            if not os.path.isfile(resolved):
                self._log_entry("read_file", f"path={path!r}", "not found", start)
                return FileContent(path=path, content="", size=0, exists=False)

            with open(resolved, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()

            self._log_entry(
                "read_file", f"path={path!r}", f"{len(content)} chars", start
            )
            return FileContent(
                path=path, content=content, size=len(content), exists=True
            )

        except PathTraversalError:
            self._log_entry(
                "read_file", f"path={path!r}", "BLOCKED: path traversal", start
            )
            return FileContent(path=path, content="", size=0, exists=False)
        except Exception as e:
            self._log_entry("read_file", f"path={path!r}", f"error: {e}", start)
            return FileContent(path=path, content="", size=0, exists=False)

    async def write_file(self, path: str, content: str) -> WriteResult:
        """Write content to a file, creating directories as needed."""
        start = time.monotonic()
        try:
            resolved = self._resolve_path(path)

            # Create parent directories if needed
            os.makedirs(os.path.dirname(resolved), exist_ok=True)

            with open(resolved, "w", encoding="utf-8") as f:
                f.write(content)

            bytes_written = len(content.encode("utf-8"))
            self._log_entry(
                "write_file",
                f"path={path!r}, {bytes_written} bytes",
                "success",
                start,
            )
            await self.history_checkpoint("effects_write", trigger=path)
            return WriteResult(success=True, path=path, bytes_written=bytes_written)

        except PathTraversalError as e:
            self._log_entry("write_file", f"path={path!r}", f"BLOCKED: {e}", start)
            return WriteResult(success=False, path=path, error=str(e))
        except Exception as e:
            self._log_entry("write_file", f"path={path!r}", f"error: {e}", start)
            return WriteResult(success=False, path=path, error=str(e))

    async def append_file(self, path: str, content: str) -> WriteResult:
        """Append content to a file — true O_APPEND, serialized per path.

        Replaces the read-whole-file-then-write_file idiom, whose
        read-modify-write window dropped concurrent appenders' lines (the
        databank JSONLs were only safe because booking happened to be
        serial). The lock closes the asyncio interleave; append mode makes
        the write itself atomic for this process's single-writer model. If
        the existing file doesn't end in a newline, one is inserted so a
        line-oriented record can never concatenate onto a partial last line.
        """
        start = time.monotonic()
        try:
            resolved = self._resolve_path(path)
            lock = self._append_locks.setdefault(resolved, asyncio.Lock())
            async with lock:
                os.makedirs(os.path.dirname(resolved), exist_ok=True)
                needs_newline = False
                try:
                    with open(resolved, "rb") as f:
                        f.seek(-1, os.SEEK_END)
                        needs_newline = f.read(1) != b"\n"
                except (OSError, ValueError):
                    # Missing or empty file — nothing to heal.
                    pass
                payload = ("\n" if needs_newline else "") + content
                with open(resolved, "a", encoding="utf-8") as f:
                    f.write(payload)

            bytes_written = len(payload.encode("utf-8"))
            self._log_entry(
                "append_file",
                f"path={path!r}, {bytes_written} bytes",
                "success",
                start,
            )
            await self.history_checkpoint("effects_write", trigger=path)
            return WriteResult(success=True, path=path, bytes_written=bytes_written)

        except PathTraversalError as e:
            self._log_entry("append_file", f"path={path!r}", f"BLOCKED: {e}", start)
            return WriteResult(success=False, path=path, error=str(e))
        except Exception as e:
            self._log_entry("append_file", f"path={path!r}", f"error: {e}", start)
            return WriteResult(success=False, path=path, error=str(e))

    async def list_directory(
        self, path: str = ".", recursive: bool = False
    ) -> DirListing:
        """List files and directories."""
        start = time.monotonic()
        try:
            resolved = self._resolve_path(path)
            if not os.path.isdir(resolved):
                self._log_entry("list_directory", f"path={path!r}", "not found", start)
                return DirListing(path=path, entries=[], exists=False)

            entries: list[DirEntry] = []

            if recursive:
                for root, dirs, files in os.walk(resolved):
                    # Prune excluded directories in-place so os.walk
                    # doesn't descend into them at all: virtual environments,
                    # caches, build output, version control and .agent are
                    # never project source (agent/history/excludes.py, the
                    # list the history snapshotter shares)
                    dirs[:] = [d for d in dirs if not is_excluded_dir(d)]
                    for name in dirs + files:
                        full = os.path.join(root, name)
                        rel = os.path.relpath(full, self._working_dir)
                        entries.append(
                            DirEntry(
                                name=name,
                                path=rel,
                                is_file=os.path.isfile(full),
                                is_dir=os.path.isdir(full),
                                size=(
                                    os.path.getsize(full) if os.path.isfile(full) else 0
                                ),
                            )
                        )
            else:
                for name in sorted(os.listdir(resolved)):
                    full = os.path.join(resolved, name)
                    rel = os.path.relpath(full, self._working_dir)
                    entries.append(
                        DirEntry(
                            name=name,
                            path=rel,
                            is_file=os.path.isfile(full),
                            is_dir=os.path.isdir(full),
                            size=os.path.getsize(full) if os.path.isfile(full) else 0,
                        )
                    )

            self._log_entry(
                "list_directory",
                f"path={path!r}, recursive={recursive}",
                f"{len(entries)} entries",
                start,
            )
            return DirListing(path=path, entries=entries, exists=True)

        except PathTraversalError:
            self._log_entry(
                "list_directory", f"path={path!r}", "BLOCKED: path traversal", start
            )
            return DirListing(path=path, entries=[], exists=False)
        except Exception as e:
            self._log_entry("list_directory", f"path={path!r}", f"error: {e}", start)
            return DirListing(path=path, entries=[], exists=False)

    async def search_files(
        self, pattern: str, content_pattern: str | None = None
    ) -> SearchResults:
        """Search for files matching a glob pattern, optionally filtering by content."""
        start = time.monotonic()
        try:
            matching_files = glob_in(self._working_dir, pattern, recursive=True)

            matches: list[SearchMatch] = []
            files_searched = 0

            for file_path in matching_files:
                # Verify within working directory
                real_path = os.path.realpath(file_path)
                if not real_path.startswith(self._working_dir + os.sep):
                    continue
                if not os.path.isfile(real_path):
                    continue

                files_searched += 1

                if content_pattern:
                    try:
                        with open(
                            real_path, "r", encoding="utf-8", errors="replace"
                        ) as f:
                            lines = f.readlines()
                        regex = re.compile(content_pattern)
                        for i, line in enumerate(lines):
                            if regex.search(line):
                                rel = os.path.relpath(real_path, self._working_dir)
                                matches.append(
                                    SearchMatch(
                                        file_path=rel,
                                        line_number=i + 1,
                                        line=line.rstrip("\n"),
                                        context_before=[
                                            ln.rstrip("\n")
                                            for ln in lines[max(0, i - 2) : i]
                                        ],
                                        context_after=[
                                            ln.rstrip("\n")
                                            for ln in lines[
                                                i + 1 : min(len(lines), i + 3)
                                            ]
                                        ],
                                    )
                                )
                    except (UnicodeDecodeError, OSError):
                        continue
                else:
                    rel = os.path.relpath(real_path, self._working_dir)
                    matches.append(SearchMatch(file_path=rel, line_number=0, line=""))

            self._log_entry(
                "search_files",
                f"pattern={pattern!r}, content={content_pattern!r}",
                f"{len(matches)} matches in {files_searched} files",
                start,
            )
            return SearchResults(
                pattern=pattern, matches=matches, files_searched=files_searched
            )

        except Exception as e:
            self._log_entry(
                "search_files", f"pattern={pattern!r}", f"error: {e}", start
            )
            return SearchResults(pattern=pattern, matches=[], files_searched=0)

    async def makedirs(self, path: str, exist_ok: bool = True) -> None:
        """Create directory and all parent directories within working directory."""
        start = time.monotonic()
        try:
            resolved = self._resolve_path(path)
            os.makedirs(resolved, exist_ok=exist_ok)
            self._log_entry("makedirs", f"path={path!r}", "success", start)
        except PathTraversalError:
            self._log_entry(
                "makedirs", f"path={path!r}", "BLOCKED: path traversal", start
            )
        except Exception as e:
            self._log_entry("makedirs", f"path={path!r}", f"error: {e}", start)

    async def file_exists(self, path: str) -> bool:
        """Check whether a file exists within the working directory."""
        start = time.monotonic()
        try:
            resolved = self._resolve_path(path)
            exists = os.path.exists(resolved)
            self._log_entry("file_exists", f"path={path!r}", str(exists), start)
            return exists
        except PathTraversalError:
            self._log_entry(
                "file_exists", f"path={path!r}", "BLOCKED: path traversal", start
            )
            return False

    # ── Process execution ─────────────────────────────────────────

    async def run_command(
        self,
        command: list[str],
        working_dir: str | None = None,
        timeout: int = 30,
    ) -> CommandResult:
        """Run a subprocess command (no shell).

        Emits a :class:`CommandRun` trace event when called inside a
        bound step context. Output previews are truncated per
        :data:`agent.trace._OUTPUT_PREVIEW_CHARS` to avoid flooding the
        trace when a command is chatty; the full output still flows
        through the return value unchanged.
        """
        start = time.monotonic()
        cmd_str = " ".join(command)
        st_out = ""
        err_out = ""
        rc_out = -1
        to_out = False

        try:
            if working_dir:
                cwd = self._resolve_path(working_dir)
            else:
                cwd = self._working_dir

            proc = await asyncio.create_subprocess_exec(
                *command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=cwd,
                env=self._command_env(),
                # Own process group: on timeout the WHOLE tree must die, not
                # just the direct child. `/bin/sh -c` forks for heredoc
                # commands, so killing sh alone orphans the real work with the
                # stdout/stderr pipes still open — and the post-kill drain
                # below then waits for a pipe EOF that never comes (the
                # 72-minute adventure/baseline wedge: an LLM-derived
                # acceptance check deadlocked against the game it spawned).
                start_new_session=True,
            )

            try:
                stdout_bytes, stderr_bytes = await asyncio.wait_for(
                    proc.communicate(), timeout=timeout
                )
                st_out = stdout_bytes.decode("utf-8", errors="replace")
                err_out = stderr_bytes.decode("utf-8", errors="replace")
                rc_out = proc.returncode or 0
                to_out = False
            except asyncio.TimeoutError:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    proc.kill()
                try:
                    # Bounded drain: a descendant that escaped the group kill
                    # (double-fork into a new session) can still hold the
                    # pipes open; never let the drain block the mission.
                    await asyncio.wait_for(
                        proc.communicate(), timeout=self._kill_drain_s
                    )
                except (asyncio.TimeoutError, ProcessLookupError):
                    if proc._transport is not None:  # abandon the pipes
                        proc._transport.close()
                st_out = ""
                err_out = f"Command timed out after {timeout}s"
                rc_out = -1
                to_out = True

            self._log_entry(
                "run_command",
                f"cmd={cmd_str!r}",
                f"rc={rc_out}, timed_out={to_out}",
                start,
            )
            result = CommandResult(
                return_code=rc_out,
                stdout=st_out,
                stderr=err_out,
                command=cmd_str,
                timed_out=to_out,
            )
            await self._maybe_emit_command_trace(
                cmd_str, rc_out, to_out, st_out, err_out, start
            )
            return result

        except PathTraversalError as e:
            self._log_entry("run_command", f"cmd={cmd_str!r}", f"BLOCKED: {e}", start)
            await self._maybe_emit_command_trace(cmd_str, -1, False, "", str(e), start)
            return CommandResult(
                return_code=-1,
                stdout="",
                stderr=str(e),
                command=cmd_str,
            )
        except Exception as e:
            self._log_entry("run_command", f"cmd={cmd_str!r}", f"error: {e}", start)
            await self._maybe_emit_command_trace(cmd_str, -1, False, "", str(e), start)
            return CommandResult(
                return_code=-1,
                stdout="",
                stderr=str(e),
                command=cmd_str,
            )

    # ── HTTP ──────────────────────────────────────────────────────

    def _get_http_client(self):
        """Lazy shared httpx.AsyncClient (follows redirects — OA PDF
        links routinely bounce through resolvers).

        Every request it makes (API calls, pages, downloads) sends the one
        User-Agent, agent.credentials.user_agent(): the project and its
        contact address. Measured 2026-12-12 on 100 open-access PDF links
        (70 hosts), it was served a PDF as often as a browser string was
        (63 vs 58), and hosts that challenge browser-looking clients (HAL)
        serve it directly.
        """
        if self._http_client is None:
            import httpx

            self._http_client = httpx.AsyncClient(
                follow_redirects=True,
                transport=self._http_transport,
                headers={
                    "User-Agent": user_agent(),
                    "Accept": "application/pdf,text/html;q=0.9,*/*;q=0.8",
                },
            )
        return self._http_client

    async def http_request(
        self,
        method: str,
        url: str,
        *,
        params: dict | None = None,
        headers: dict | None = None,
        json_body=None,
        timeout: float = 30.0,
    ) -> HttpResult:
        start = time.monotonic()
        try:
            client = self._get_http_client()
            response = await client.request(
                method.upper(),
                url,
                params=params,
                headers=headers,
                json=json_body,
                timeout=timeout,
            )
            json_data = None
            content_type = response.headers.get("content-type", "")
            if "json" in content_type:
                try:
                    json_data = response.json()
                except ValueError:
                    json_data = None
            result = HttpResult(
                status=response.status_code,
                url=str(response.url),
                text=response.text,
                json_data=json_data,
                headers=dict(response.headers),
                elapsed_ms=(time.monotonic() - start) * 1000,
            )
            self._log_entry(
                "http_request",
                f"{method.upper()} {url}",
                f"status={result.status}, {len(result.text)}b",
                start,
            )
            return result
        except Exception as e:
            self._log_entry(
                "http_request", f"{method.upper()} {url}", f"error: {e}", start
            )
            return HttpResult(
                status=0,
                url=url,
                error=str(e),
                elapsed_ms=(time.monotonic() - start) * 1000,
            )

    async def _retry_download_stdlib(
        self,
        url: str,
        resolved: str,
        path: str,
        timeout: float,
        max_bytes: int,
        start: float,
    ) -> "DownloadResult | None":
        """Re-request a document that came back as HTML, over urllib.

        WHY A SECOND TRANSPORT AT ALL. Measured 2026-08-13, same URL, same
        headers, five Springer OA PDFs: urllib returned the PDF on 5/5, httpx
        returned a 3,036-byte interstitial on 5/5. Across a mixed sample of
        failed records, 6/14 (43%) were recoverable purely by changing client
        — roughly 78 of 183 `landing_page` records, all Springer. It is not
        the headers: HTTP/2 off, ALPN stripped, `Accept-Encoding: identity`
        and `Connection: close` all still return HTML. The discriminator is
        the TLS handshake, below anything httpx exposes.

        THIS IS NOT EVASION AND MUST NOT BECOME IT. It sends the shared
        client's headers (the same User-Agent and contact address) and makes
        one extra request: no challenge solving, no IP rotation, no retry
        storm, on content the publisher has designated open access and intends
        us to read. If this ever needs a spoofed fingerprint to keep working,
        that is the point to stop, not to escalate.

        Returns a DownloadResult only on SUCCESS; None means "fall through to
        the original rejection", so a failure here can never mask the real
        answer httpx already gave.
        """
        if not knob("OUROBOROS_DOWNLOAD_FALLBACK"):
            return None
        import asyncio
        import urllib.error
        import urllib.request

        # The identity headers live on the shared client, not on the call.
        hdrs = dict(self._get_http_client().headers)

        def _fetch() -> tuple[int, str, bytes]:
            req = urllib.request.Request(url, headers=hdrs)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return (
                    r.status,
                    r.headers.get("content-type", ""),
                    r.read(max_bytes + 1),
                )

        try:
            status, ctype, body = await asyncio.to_thread(_fetch)
        except (urllib.error.URLError, OSError, ValueError) as exc:
            self._log_entry("http_download", url, f"stdlib retry failed: {exc}", start)
            return None

        if status != 200 or "text/html" in ctype or len(body) > max_bytes:
            return None
        if path.lower().endswith(".pdf") and not body.startswith(b"%PDF"):
            return None  # same magic rule as the primary path
        if path.lower().endswith(".pdf") and b"%%EOF" not in body[-4096:]:
            return None  # same truncation rule as the primary path

        os.makedirs(os.path.dirname(resolved) or ".", exist_ok=True)
        with open(resolved, "wb") as f:
            f.write(body)
        self._log_entry(
            "http_download", url, f"stdlib retry RECOVERED {len(body)}B", start
        )
        logger.info(
            "download: httpx got HTML, stdlib got %d bytes — recovered %s",
            len(body),
            url[:120],
        )
        return DownloadResult(
            success=True,
            url=url,
            path=path,
            bytes_written=len(body),
            status=status,
            content_type=ctype,
        )

    async def http_download(
        self,
        url: str,
        path: str,
        *,
        headers: dict | None = None,
        timeout: float = 120.0,
        max_bytes: int = 50_000_000,
    ) -> DownloadResult:
        start = time.monotonic()
        try:
            resolved = self._resolve_path(path)
        except PathTraversalError as e:
            self._log_entry("http_download", url, f"BLOCKED: {e}", start)
            return DownloadResult(success=False, url=url, path=path, error=str(e))

        try:
            client = self._get_http_client()
            async with client.stream(
                "GET", url, headers=headers, timeout=timeout
            ) as response:
                content_type = response.headers.get("content-type", "")
                if response.status_code != 200:
                    self._log_entry(
                        "http_download", url, f"status={response.status_code}", start
                    )
                    return DownloadResult(
                        success=False,
                        url=url,
                        path=path,
                        status=response.status_code,
                        content_type=content_type,
                        error=f"HTTP {response.status_code}",
                    )
                if "text/html" in content_type:
                    # Paywall/login redirect pages masquerade as the PDF —
                    # but so does a WAF that simply dislikes this client, and
                    # the two are indistinguishable from here. Ask again on a
                    # different transport before believing it.
                    alt = await self._retry_download_stdlib(
                        url, resolved, path, timeout, max_bytes, start
                    )
                    if alt is not None:
                        return alt
                    self._log_entry("http_download", url, "rejected text/html", start)
                    return DownloadResult(
                        success=False,
                        url=url,
                        path=path,
                        status=response.status_code,
                        content_type=content_type,
                        error="response is text/html, not a document",
                        refused=DownloadRefusal.HTML,
                    )
                os.makedirs(os.path.dirname(resolved) or ".", exist_ok=True)
                written = 0
                head = b""
                # Rolling tail for the %%EOF check below. A PDF's trailer is
                # the last few hundred bytes; 4 KiB is generous and costs one
                # small slice per chunk.
                tail = b""
                with open(resolved, "wb") as f:
                    async for chunk in response.aiter_bytes():
                        if len(head) < 8:
                            head += chunk[: 8 - len(head)]
                        tail = (tail + chunk)[-4096:]
                        written += len(chunk)
                        if written > max_bytes:
                            f.close()
                            os.unlink(resolved)
                            self._log_entry(
                                "http_download",
                                url,
                                f"over max_bytes ({written})",
                                start,
                            )
                            return DownloadResult(
                                success=False,
                                url=url,
                                path=path,
                                status=response.status_code,
                                content_type=content_type,
                                error=f"body exceeded max_bytes={max_bytes}",
                                refused=DownloadRefusal.OVERSIZE,
                            )
                        f.write(chunk)
            if path.lower().endswith(".pdf") and not head.startswith(b"%PDF"):
                # Content-type lies happen: an OA "PDF" URL that serves a
                # JPEG figure asset passed every prior check (live: a
                # 393KB JPEG became a vacuously-verified 1-page paper).
                # The declared destination is the intent — enforce magic.
                os.unlink(resolved)
                self._log_entry(
                    "http_download", url, f"rejected non-PDF magic {head[:8]!r}", start
                )
                return DownloadResult(
                    success=False,
                    url=url,
                    path=path,
                    status=200,
                    content_type=content_type,
                    error=f"response is not a PDF (magic {head[:8]!r})",
                    refused=DownloadRefusal.NOT_PDF,
                )
            if path.lower().endswith(".pdf") and b"%%EOF" not in tail:
                # A SEVERED TAIL IS INVISIBLE WITHOUT THIS. httpx's
                # aiter_bytes() ending early — a CDN or WAF closing the
                # connection mid-stream — is indistinguishable from a
                # complete body: the loop simply ends and every prior check
                # passes, because they all look at the HEAD. 27 of 3,134
                # PDFs were booked this way (22 at exactly 1 MiB, 3 at
                # exactly 5 MiB), each one then permanently frozen because
                # action_download_papers skips any record that already has a
                # pdf_path. Truncation is server-side and cannot be
                # prevented here — it can only be detected and re-fetched.
                os.unlink(resolved)
                self._log_entry(
                    "http_download", url, f"truncated: no %%EOF in {written}b", start
                )
                return DownloadResult(
                    success=False,
                    url=url,
                    path=path,
                    status=200,
                    content_type=content_type,
                    error=f"PDF is truncated (no %%EOF trailer in {written} bytes)",
                    refused=DownloadRefusal.TRUNCATED,
                )
            self._log_entry("http_download", url, f"{written}b -> {path}", start)
            await self.history_checkpoint("effects_write", trigger=path)
            return DownloadResult(
                success=True,
                url=url,
                path=path,
                bytes_written=written,
                status=200,
                content_type=content_type,
            )
        except Exception as e:
            # Remove whatever landed before the failure. The over-max_bytes
            # and bad-magic paths both unlink; this one did not, so a
            # mid-stream ReadTimeout left a partial PDF on disk that later
            # os.path.exists-style logic could silently adopt.
            try:
                if os.path.exists(resolved):
                    os.unlink(resolved)
            except OSError:
                pass
            self._log_entry("http_download", url, f"error: {e}", start)
            return DownloadResult(success=False, url=url, path=path, error=str(e))

    async def _maybe_emit_command_trace(
        self,
        cmd_str: str,
        return_code: int,
        timed_out: bool,
        stdout: str,
        stderr: str,
        start_time: float,
    ) -> None:
        """Emit a CommandRun trace event when a step context is bound.

        Factored out so the three return paths in run_command (success,
        path traversal block, generic exception) all route through the
        same truncation + emission logic without duplication.
        """
        fields = step_fields()
        if fields is None:
            return
        await self.emit_trace(
            CommandRun(
                **fields,
                command=cmd_str,
                return_code=return_code,
                timed_out=timed_out,
                stdout_preview=_truncate_preview(stdout),
                stderr_preview=_truncate_preview(stderr),
                wall_ms=(time.monotonic() - start_time) * 1000,
            )
        )

    # ── MCP server interaction ─────────────────────────────────────

    _mcp_client: "MCPClient | None" = None

    def _get_mcp_client(self) -> "MCPClient":
        """Lazy-initialize the MCP client."""
        if self._mcp_client is None:
            from agent.mcp_client import MCPClient

            self._mcp_client = MCPClient()
        return self._mcp_client

    # Well-known MCP servers and their configurations.
    #
    # Each entry maps a server name to a dict with:
    #   - "command": argv list for launching the server subprocess
    #   - "env_from_file" (optional): {ENV_VAR: path} — each file's contents
    #     become the value of that env var in the server subprocess. Paths
    #     may use `~` for the user home directory. Whitespace is stripped.
    #     Missing or empty files cause mcp_connect to raise with a clear
    #     message naming the key — callers' flows should handle this
    #     structurally (research falls through to the no_results branch).
    _MCP_SERVERS: dict[str, dict] = {
        "terminal": {
            "command": [sys.executable, "-m", "mcp_servers.terminal"],
        },
        "exa": {
            "command": [
                "npx",
                "-y",
                "exa-mcp-server",
                "--tools=web_search_exa,get_code_context_exa",
            ],
            "env_from_file": {"EXA_API_KEY": EXA_KEY_FILE},
        },
    }

    # Cache of server_name → connection_id for long-lived connections
    _mcp_connections: dict[str, str] = {}

    @staticmethod
    def _load_env_from_files(
        spec: dict[str, str] | None, server_name: str
    ) -> dict[str, str]:
        """Read env values from files on disk.

        Args:
            spec: Mapping of env var name → path (may use ~). If None or
                empty, returns {}.
            server_name: For diagnostic messages.

        Returns:
            Mapping of env var name → file contents (stripped).

        Raises:
            FileNotFoundError: If any declared path does not exist.
            ValueError: If any declared file is empty.
        """
        if not spec:
            return {}
        resolved: dict[str, str] = {}
        for var_name, path_str in spec.items():
            path = Path(path_str).expanduser()
            if not path.is_file():
                raise FileNotFoundError(
                    f"MCP server {server_name!r} requires env var "
                    f"{var_name} loaded from {path_str!r}, but the file "
                    f"does not exist (expanded: {path})."
                )
            value = path.read_text().strip()
            if not value:
                raise ValueError(
                    f"MCP server {server_name!r} requires env var "
                    f"{var_name} loaded from {path_str!r}, but the file "
                    f"is empty."
                )
            resolved[var_name] = value
        return resolved

    async def mcp_connect(
        self,
        server_name: str,
        server_command: list[str] | None = None,
    ) -> str:
        """Connect to an MCP server, launching it if needed.

        Resolves the server command and any file-backed environment
        variables from the _MCP_SERVERS registry. Raises immediately if
        a required key file is missing — callers should treat that as a
        structural signal that the service is unavailable, not retry.
        """
        start = time.monotonic()

        # Check for existing connection
        if (
            not hasattr(self, "_mcp_connections")
            or self._mcp_connections is LocalEffects._mcp_connections
        ):
            self._mcp_connections = {}

        if server_name in self._mcp_connections:
            conn_id = self._mcp_connections[server_name]
            client = self._get_mcp_client()
            if client.is_connected(conn_id):
                self._log_entry(
                    "mcp_connect",
                    f"server={server_name!r}",
                    f"reused {conn_id}",
                    start,
                )
                return conn_id

        # Resolve server command + env.
        #
        # Precedence: explicit server_command arg wins (no registry env is
        # loaded in that case — caller takes full control). Otherwise,
        # look up in the registry.
        if server_command is not None:
            command = server_command
            env_additions: dict[str, str] = {}
        else:
            entry = self._MCP_SERVERS.get(server_name)
            if not entry:
                raise ValueError(
                    f"Unknown MCP server {server_name!r} and no command "
                    f"provided. Known servers: {list(self._MCP_SERVERS.keys())}"
                )
            command = entry["command"]
            env_additions = self._load_env_from_files(
                entry.get("env_from_file"), server_name
            )

        # Build the subprocess env. When we have additions, we must merge
        # them into a safe base (PATH, HOME, etc.) — passing a bare dict
        # would replace the parent env entirely and likely break the
        # launch (npx, python, etc. rely on PATH).
        env: dict[str, str] | None = None
        if env_additions:
            try:
                from mcp.client.stdio import get_default_environment

                env = {**get_default_environment(), **env_additions}
            except ImportError:
                # Defensive: SDK version without get_default_environment.
                # Fall back to merging with os.environ directly.
                env = {**os.environ, **env_additions}

        client = self._get_mcp_client()
        try:
            conn_id = await client.connect(
                server_command=command,
                server_name=server_name,
                env=env,
            )
            self._mcp_connections[server_name] = conn_id
            self._log_entry(
                "mcp_connect",
                f"server={server_name!r}",
                f"connected {conn_id}",
                start,
            )
            return conn_id
        except Exception as e:
            self._log_entry(
                "mcp_connect",
                f"server={server_name!r}",
                f"error: {e}",
                start,
            )
            raise

    async def mcp_call_tool(
        self,
        connection_id: str,
        tool_name: str,
        arguments: dict | None = None,
        timeout: float = 60.0,
    ) -> dict:
        """Call a tool on a connected MCP server.

        Emits :class:`McpToolCall` when called inside a bound step
        context. ``server`` is resolved from ``_mcp_connections`` by
        reverse-lookup so the trace reads naturally (``server='exa'``
        rather than an opaque connection UUID); falls back to the
        connection id when no mapping is found.
        """
        start = time.monotonic()
        # Resolve friendly server name — read-only reverse lookup.
        server_name = ""
        if hasattr(self, "_mcp_connections"):
            for name, cid in self._mcp_connections.items():
                if cid == connection_id:
                    server_name = name
                    break
        if not server_name:
            server_name = connection_id

        client = self._get_mcp_client()
        try:
            result = await client.call_tool(
                connection_id=connection_id,
                tool_name=tool_name,
                arguments=arguments or {},
                timeout=timeout,
            )
            self._log_entry(
                "mcp_call_tool",
                f"tool={tool_name!r}, args_keys={list((arguments or {}).keys())}",
                f"result_keys={list(result.keys()) if isinstance(result, dict) else 'non-dict'}",
                start,
            )
            await self._maybe_emit_mcp_trace(
                server_name, tool_name, arguments, result, "", start
            )
            return result
        except Exception as e:
            self._log_entry(
                "mcp_call_tool",
                f"tool={tool_name!r}",
                f"error: {e}",
                start,
            )
            await self._maybe_emit_mcp_trace(
                server_name, tool_name, arguments, None, str(e), start
            )
            raise

    async def _maybe_emit_mcp_trace(
        self,
        server: str,
        tool: str,
        arguments: dict | None,
        result: object,
        error: str,
        start_time: float,
    ) -> None:
        """Emit an McpToolCall trace event when a step context is bound.

        Tool results can be arbitrary shapes; we stringify with ``repr``
        and truncate for a bounded preview. When an error occurred,
        ``result`` is ignored and ``error`` is used instead.
        """
        fields = step_fields()
        if fields is None:
            return
        if error:
            result_preview = ""
        else:
            try:
                result_preview = _truncate_preview(repr(result))
            except Exception:  # defensive — odd __repr__ shouldn't abort tracing
                result_preview = "<unreprable result>"
        await self.emit_trace(
            McpToolCall(
                **fields,
                server=server,
                tool=tool,
                arg_keys=list((arguments or {}).keys()),
                error=error,
                result_preview=result_preview,
                wall_ms=(time.monotonic() - start_time) * 1000,
            )
        )

    async def mcp_disconnect_all(self) -> None:
        """Disconnect EVERY MCP connection this effects opened — the mission-
        teardown sweep. Kills the terminal-server subprocess tree; paired with
        the container force-remove (which kills the in-container `bash -i` the
        `docker exec -i` PTY relay targets), this stops PTY/server processes
        orphaning on the park/exit path (where the per-flow close never ran).
        Best-effort; safe to call when nothing is open.
        """
        client = getattr(self, "_mcp_client", None)
        if client is not None:
            try:
                await client.disconnect_all()
            except Exception:  # noqa: BLE001 — best-effort teardown
                pass
        if hasattr(self, "_mcp_connections"):
            self._mcp_connections = {}

    async def mcp_disconnect(self, connection_id: str) -> None:
        """Disconnect from an MCP server."""
        start = time.monotonic()
        client = self._get_mcp_client()
        await client.disconnect(connection_id)

        # Remove from cache
        if hasattr(self, "_mcp_connections"):
            self._mcp_connections = {
                k: v for k, v in self._mcp_connections.items() if v != connection_id
            }

        self._log_entry(
            "mcp_disconnect",
            f"connection={connection_id!r}",
            "disconnected",
            start,
        )

    # ── Inference (via LLMVP GraphQL API) ─────────────────────────

    def _route(self, domain: str) -> dict:
        """`domain`'s route, or {} for the default server (no domain,
        DEFAULT_DOMAIN, or a domain the mission does not route)."""
        return lane_route(self, domain)

    def _endpoint_for(self, domain: str) -> str:
        """The endpoint `domain`'s calls go to."""
        return str(self._route(domain).get("endpoint") or self._llmvp_endpoint)

    def _get_inference(self, domain: str = "") -> InferenceEffect:
        """Lazy-initialize the inference client for a domain.

        An unknown or absent domain resolves to the mission's default
        endpoint, so a lane that never declares one is unaffected and a
        typo'd domain degrades to local rather than failing the round.
        """
        route = self._route(domain)
        if not route and domain and domain != DEFAULT_DOMAIN:
            # The fallback stays (a typo must not fail a round), but it is a
            # lane meant for another host running HERE, so say so once.
            warned = self._unknown_domains_warned
            if domain not in warned:
                warned.add(domain)
                logger.warning(
                    "inference domain %r is not routed (llmvp_domains has %s) -- "
                    "its calls go to the default server %s",
                    domain, sorted(self._llmvp_domains), self._llmvp_endpoint,
                )  # fmt: skip
        if not route:
            if self._inference is None:
                self._inference = self._inference_factory(
                    endpoint=self._llmvp_endpoint,
                    model_default_temperature=self._model_default_temperature,
                    model=None,
                )
                self._inference.on_backstop = self._record_backstop
            return self._inference

        endpoint = str(route.get("endpoint") or self._llmvp_endpoint)
        model = str(route.get("model") or "")
        if f"{endpoint}|{model}" not in self._inference_by_endpoint:
            logger.info(
                "inference domain %r -> %s (model=%s)", domain, endpoint, model or None
            )
        return self.inference_client(endpoint, model)

    def inference_client(self, endpoint: str = "", model: str = "") -> InferenceEffect:
        """The inference client of an LLMVP endpoint ("": the mission's
        default endpoint) asking for ``model`` ("": the one it serves),
        built once and shared by every domain routed to the same endpoint
        and model. For a caller that reaches a host itself, not through an
        inference domain: the fleet supervisor's model check and swap."""
        endpoint = endpoint or self._llmvp_endpoint
        key = f"{endpoint}|{model}"
        client = self._inference_by_endpoint.get(key)
        if client is None:
            client = self._inference_factory(
                endpoint=endpoint,
                model_default_temperature=self._model_default_temperature,
                model=model or None,
            )
            client.on_backstop = self._record_backstop
            self._inference_by_endpoint[key] = client
        return client

    async def _record_backstop(self, fields: dict) -> None:
        """A PromptBackstop row: the last-resort prompt guard fired, so an
        upstream fit missed. Attributed to the step it fired in."""
        ctx = get_step_context() or {}
        await self.emit_trace(
            PromptBackstop(
                mission_id=ctx.get("mission_id") or self._traced_mission_id,
                cycle=int(ctx.get("cycle") or 0),
                flow=str(ctx.get("flow") or ""),
                step=str(ctx.get("step") or ""),
                **fields,
            )
        )

    def session_tokens(self, session_id: str) -> int:
        """What a memoryful session holds after its last turn (prompt +
        generated, as the server counted them); 0 before its first turn.
        The "used" side of the whole-if-it-fits rule (agent/context_fit.py)
        for reads that land in a session."""
        return int(self._session_tokens.get(session_id, 0) or 0)

    async def cache_health(self, domain: str = "") -> dict:
        """The serving model's cache/feature register (``health``: nCtxSeq,
        sessionStrategy, …), or {} when the server will not say.

        interact's evaluation-mode probe asked the effects for this from
        2026-08-07, but only InferenceEffect had it: the probe read "unknown"
        on every run, so every evaluation took the small-window branch — on
        a 262k window (tier_20260924-191710, 45 of 45).
        """
        try:
            return await self._get_inference(domain).cache_health()
        except Exception as e:  # noqa: BLE001 — a health read never fails a step
            logger.debug("cache_health failed: %s", e)
            return {}

    async def token_count(
        self, texts: list[str], model: str = "", domain: str = ""
    ) -> list[int]:
        """Exact token counts from the serving model's own tokenizer.

        [] means "the server would not say" — callers fall back to their
        character estimate rather than blocking on a sizing hint.

        ``domain`` counts on THAT lane's server (2026-10-05): the remote
        translate lane sized qwen3-next's output with muse's tokenizer
        (~10-20 % fewer tokens on the same text). Leave ``model`` empty for
        a routed server -- it counts with its primary.
        """
        try:
            return await self._get_inference(domain).token_count(texts, model)
        except Exception as e:  # noqa: BLE001
            logger.debug("token_count failed: %s", e)
            return []

    def _get_capacity(self):
        """Lazy-initialize the capacity feed.

        A SIBLING of the inference client, not a method on it: that client
        is request-scoped machinery (one watchdog per call), while the feed
        is a process-lifetime subscription. Callers reach it through
        `capacity_snapshot()` so no action ever imports the client.
        """
        if self._capacity is None:
            self._capacity = CapacityFeed(
                self._llmvp_endpoint, post_fn=self._get_inference().raw_graphql
            )
        return self._capacity

    async def capacity_snapshot(self, domain: str = ""):
        """Freshest serving capacity, or None when there is no usable
        signal (unreachable, too old, or never started). None means "use
        your conservative default" — never "the server is full".

        A ROUTED domain answers None: the one feed watches the default server,
        and its numbers say nothing about another host (per-host feeds are
        symmetric-lanes P3)."""
        route = self._route(domain)
        if route:
            # a routed domain reads its HOST's feed when per-host admission
            # started one (P3); else there is no signal for it
            feed = self._host_feeds.get(str(route.get("endpoint") or ""))
            return feed.snapshot() if feed is not None else None
        try:
            return self._get_capacity().snapshot()
        except Exception as e:  # noqa: BLE001 — capacity never breaks a caller
            logger.debug("capacity_snapshot failed: %s", e)
            return None

    async def run_vision(
        self,
        prompt: str,
        image_path: str,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        domain: str = "",
        effort: int | None = None,
    ):
        """Vision completion over the LLMVP GraphQL API.

        `domain` picks the server exactly as it does for run_inference (a lane
        stamps its own; DEFAULT_DOMAIN or an unknown name means the default).

        `image_path` must resolve under the server's model.vision_image_roots
        or the server refuses to read it — that is deliberate, and it is why
        callers render into the workspace rather than /tmp.
        """
        start = time.monotonic()
        result = await self._get_inference(domain).run_vision(
            prompt,
            image_path,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            effort=effort,
        )
        self._log_entry(
            "run_vision",
            f"{os.path.basename(image_path)} model={model or 'primary'}",
            (
                f"error: {result.error}"
                if result.error
                else f"{len(result.text or '')} chars"
            ),
            start,
        )
        await self._record_turn(
            result,
            prompt=prompt,
            wall_ms=(time.monotonic() - start) * 1000,
            config_overrides={
                k: v
                for k, v in (
                    ("model", model),
                    ("max_tokens", max_tokens),
                    ("temperature", temperature),
                    ("effort", effort),
                )
                if v is not None
            },
            purpose="vision_inference",
            endpoint=self._endpoint_for(domain),
            domain=domain,
        )
        return result

    def capacity_start(self) -> None:
        """Begin the subscription. Idempotent; safe without a server."""
        try:
            self._get_capacity().start()
        except Exception as e:  # noqa: BLE001
            logger.warning("capacity feed did not start: %s", e)

    def capacity_host_feed(self, domain: str):
        """A started capacity feed on `domain`'s server (symmetric lanes P3):
        one per endpoint, built on that route's own client, so per-host
        admission reads THAT host. None for an unrouted domain."""
        if not self._route(domain):
            return None
        endpoint = self._endpoint_for(domain)
        feed = self._host_feeds.get(endpoint)
        if feed is None:
            feed = CapacityFeed(
                endpoint, post_fn=self._get_inference(domain).raw_graphql
            )
            self._host_feeds[endpoint] = feed
            try:
                feed.start()
            except Exception as e:  # noqa: BLE001 -- a feed never fails a start
                logger.warning("capacity feed for %s did not start: %s", endpoint, e)
        return feed

    async def capacity_stop(self) -> None:
        if self._capacity is not None:
            await self._capacity.stop()
        for host_feed in self._host_feeds.values():
            await host_feed.stop()

    async def run_inference(
        self,
        prompt: str,
        config_overrides: dict | None = None,
        static_prefix: str | None = None,
        flow_key: str | None = None,
    ) -> InferenceResult:
        """Run an inference call via the LLMVP GraphQL API.

        ``static_prefix`` + ``flow_key`` opt into the per-flow KV cache (the
        backend pins the prefix's KV per flow_key). Inert unless the server has
        ``flow_kv_cache`` on.
        """
        start = time.monotonic()
        prompt_preview = prompt[:80] + "..." if len(prompt) > 80 else prompt

        # `domain` selects the server; it is consumed HERE and never sent.
        # InferenceEffect reads config_overrides key-by-key, so an unknown key
        # is already inert — popping it keeps that true if that ever changes.
        domain = ""
        if config_overrides and "domain" in config_overrides:
            config_overrides = dict(config_overrides)
            domain = str(config_overrides.pop("domain") or "")

        inference = self._get_inference(domain)
        result = await inference.run_inference(
            prompt, config_overrides, static_prefix=static_prefix, flow_key=flow_key
        )
        wall_ms = (time.monotonic() - start) * 1000

        if result.error:
            self._log_entry(
                "run_inference",
                f"prompt={prompt_preview!r}",
                f"error: {result.error}",
                start,
            )
        else:
            self._log_entry(
                "run_inference",
                f"prompt={prompt_preview!r}",
                f"{result.tokens_generated} tokens",
                start,
            )

        if domain in ("", DEFAULT_DOMAIN):
            # the register sampled is the DEFAULT server's: a call on another
            # domain says nothing about it
            await self._maybe_sample_server_health()
        await self._record_turn(
            result,
            prompt=prompt,
            wall_ms=wall_ms,
            config_overrides=config_overrides,
            purpose="action_inference",
            endpoint=self._endpoint_for(domain),
            domain=domain,
            static_prefix=static_prefix,
            flow_key=flow_key,
        )
        return result

    async def _maybe_sample_server_health(self) -> None:
        """Fold the server's cache/feature register into the run's trace.

        Sampled on the FIRST inference and every _HEALTH_SAMPLE_EVERY after,
        so the ledger holds a first and a last and the difference is THIS
        run's delta — `flowHits` is cumulative over the server's lifetime, so
        its absolute value says nothing about one run. Without this the
        register lived only in health and evaporated when the run ended, which
        is why no run could answer whether the flow cache ever actually fired.

        Best-effort throughout: an unreported register records nothing rather
        than a zero, because a zero is indistinguishable from "never fired".
        """
        self._health_sample_calls += 1
        n = self._health_sample_calls
        if n != 1 and n % _HEALTH_SAMPLE_EVERY:
            return
        try:
            snap = await self._get_inference().cache_health()
            if snap:
                await self.emit_trace(
                    HealthSample(mission_id=self._traced_mission_id, health=snap)
                )
            elif not self._health_sample_warned:
                # An EMPTY return is not an exception and was therefore
                # silently skipped — indistinguishable from "never attempted",
                # and it is how a run ends with one sample and no delta.
                self._health_sample_warned = True
                logger.warning(
                    "server health register came back EMPTY — this run may end "
                    "with too few samples to compute a delta"
                )
        except Exception:  # noqa: BLE001 — telemetry never breaks a run
            # WARNING, not debug, and only on the FIRST failure: the previous
            # version logged at debug and a TypeError in the event
            # construction was therefore invisible for a whole sweep. A
            # telemetry read must not break a run, but it must not fail
            # quietly either — silence here is indistinguishable from a
            # server that does not report the fields.
            if not self._health_sample_warned:
                self._health_sample_warned = True
                logger.warning(
                    "server health sampling FAILED — the run's cache/feature "
                    "register will be absent from its trace",
                    exc_info=True,
                )

    async def inference_pool_health(self, domain: str = "") -> dict:
        """Pool-sizing facts from the LLMVP health endpoint of `domain`'s
        server (default: the mission's) -- {} when the server is unreachable
        or will not say."""
        start = time.monotonic()
        health = await self._get_inference(domain).pool_health()
        self._log_entry(
            "inference_pool_health",
            f"domain={domain}" if domain else "",
            (f"kvPoolTokens={health.get('kvPoolTokens')}" if health else "unavailable"),
            start,
        )
        return health

    async def fetch_thinking(self, request_id: str = "", domain: str = "") -> str:
        """Fetch chain-of-thought content from the last inference call.

        Delegates to the thinking endpoint of the domain's server (default:
        the mission's). Returns empty string if thinking is unavailable or
        the fetch fails.
        """
        try:
            inference = self._get_inference(domain)
            return await inference.fetch_thinking(request_id)
        except Exception as e:
            logger.debug("fetch_thinking failed: %s", e)
            return ""

    async def fetch_runaway_capture(
        self, request_id: str, domain: str = ""
    ) -> dict | None:
        """Partial text of an aborted generation, by correlation id.

        Delegates to the LLMVP runawayCapture endpoint; the batch slicer
        uses it to salvage FILE blocks from the RESPONSE of a
        degenerate-aborted turn (the record's "response"; never its
        reasoning). None when nothing matched or the fetch failed. Never
        raises.
        """
        try:
            inference = self._get_inference(domain)
            return await inference.fetch_runaway_capture(request_id)
        except Exception as e:  # noqa: BLE001 — salvage is best-effort
            logger.debug("fetch_runaway_capture failed: %s", e)
            return None

    # ── Memoryful inference sessions ──────────────────────────────

    async def start_inference_session(
        self,
        config: dict | None = None,
        from_snapshot: str | None = None,
        domain: str = "",
    ) -> str:
        """Start a memoryful session via LLMVP GraphQL.

        ``domain`` opens it on that lane's server; every later call on the
        session follows it (a session lives on ONE server).

        ``from_snapshot`` forks from a pinned semi-permanent snapshot.

        Emits :class:`SessionStart` when called inside a bound step
        context, pairing with :class:`SessionEnd` at close time. The
        pair answers "does this session persist across cycles?" at a
        glance in the rendered trace.
        """
        start = time.monotonic()
        inference = self._get_inference(domain)
        session_id = await inference.start_session(config, from_snapshot=from_snapshot)
        # Record the span start so SessionEnd can report the session lifetime
        # (its wall_ms is only the close RPC — see SessionEnd.span_ms).
        self._session_started_at[session_id] = time.monotonic()
        if domain and domain != DEFAULT_DOMAIN:
            self._session_domain[session_id] = domain
        self._log_entry(
            "start_inference_session",
            f"config={config!r} from_snapshot={from_snapshot!r}",
            f"session={session_id}",
            start,
        )
        fields = step_fields()
        if fields is not None:
            await self.emit_trace(
                SessionStart(
                    **fields,
                    session_id=session_id,
                    config=dict(config) if config else {},
                    from_snapshot=from_snapshot or "",
                )
            )
        return session_id

    async def session_inference(
        self,
        session_id: str,
        prompt: str,
        config_overrides: dict | None = None,
    ) -> InferenceResult:
        """Run inference within a memoryful session.

        Emits an :class:`InferenceCall` trace event when called from
        inside a bound step context (see :func:`agent.trace.step_context`).
        This makes session turns fired from inside regular actions — the
        bulk of diagnosis reasoning and all AST-edit session inferences
        — visible to the trace with correct flow/step attribution, same
        as inference steps handled directly by the runtime.

        When no step context is bound (e.g. called from a test harness
        or outside a flow), only the effects log is written.
        """
        start = time.monotonic()
        prompt_preview = prompt[:80] + "..." if len(prompt) > 80 else prompt
        domain = self._session_domain.get(session_id, "")
        inference = self._get_inference(domain)
        result = await inference.session_turn(
            session_id,
            prompt,
            config_overrides,
            session_used=self.session_tokens(session_id),
        )
        if not result.error:
            self._session_tokens[session_id] = int(result.prompt_tokens or 0) + int(
                result.generated_tokens or 0
            )

        if result.error:
            self._log_entry(
                "session_inference",
                f"session={session_id}, prompt={prompt_preview!r}",
                f"error: {result.error}",
                start,
            )
        else:
            self._log_entry(
                "session_inference",
                f"session={session_id}, prompt={prompt_preview!r}",
                f"{result.tokens_generated} tokens",
                start,
            )

        await self._record_turn(
            result,
            prompt=prompt,
            wall_ms=(time.monotonic() - start) * 1000,
            config_overrides=config_overrides,
            purpose="session_inference",
            session_id=session_id,
            endpoint=self._endpoint_for(domain),
            domain=domain,
        )
        return result

    async def rewind_inference_session_turn(
        self, session_id: str, turn_id: int
    ) -> dict:
        """Take back the session's last turn (see the protocol). Same client
        as session_inference — the server that holds the session."""
        start = time.monotonic()
        inference = self._get_inference(self._session_domain.get(session_id, ""))
        result = await inference.rewind_session_turn(session_id, turn_id)
        self._log_entry(
            "rewind_inference_session_turn",
            f"session={session_id}, turn={turn_id}",
            f"{result.get('ok')} ({result.get('reason')})",
            start,
        )
        return result

    async def end_inference_session(self, session_id: str) -> bool:
        """End a memoryful session via LLMVP GraphQL.

        Emits :class:`SessionEnd` when called inside a bound step
        context. Paired with :class:`SessionStart`, this lets the
        rendered trace show the span each session actually occupied —
        making diagnosis-resets-per-cycle vs. edit-sessions-span-patch
        visible at a glance.
        """
        start = time.monotonic()
        # the route is dropped only once the end call returns: a cancelled end
        # leaves the session to the teardown sweep, which must reach its host
        inference = self._get_inference(self._session_domain.get(session_id, ""))
        success = await inference.end_session(session_id)
        self._session_domain.pop(session_id, None)
        self._session_tokens.pop(session_id, None)
        self._log_entry(
            "end_inference_session",
            f"session={session_id}",
            str(success),
            start,
        )
        # Full session span (start → end), vs wall_ms which is only this close
        # RPC. Pop so the dict doesn't grow across a long run.
        started = self._session_started_at.pop(session_id, None)
        span_ms = (time.monotonic() - started) * 1000 if started is not None else 0.0
        fields = step_fields()
        if fields is not None:
            await self.emit_trace(
                SessionEnd(
                    **fields,
                    session_id=session_id,
                    success=success,
                    wall_ms=(time.monotonic() - start) * 1000,
                    span_ms=span_ms,
                )
            )
        return success

    async def end_open_inference_sessions(self) -> int:
        """End every inference session this effects instance opened but never
        closed — the mission-teardown drain.

        `_session_started_at` holds exactly the still-open sessions (added on
        start, popped on end). A wall-clock park or a hard cancel can leave a
        session holding an LLMVP seat; the next mission's first session open
        then waits backend_timeout (180s) and raises "busy".
        Called best-effort from every run_agent call site (the CLI + the tb/swe
        adapters) so a mission never strands a session for the next one.
        Returns the count closed.
        """
        closed = 0
        for sid in list(self._session_started_at.keys()):
            try:
                if await self.end_inference_session(sid):
                    closed += 1
            except Exception:  # noqa: BLE001 — best-effort teardown
                self._session_started_at.pop(sid, None)  # don't strand a broken close
        if closed:
            logger.info(
                "Drained %d open inference session(s) at mission teardown", closed
            )
        return closed

    async def session_snapshot(self, session_id: str, key: str) -> dict:
        """Pin the session's context as a semi-permanent snapshot.

        Survives end_inference_session/TTL; freed only by
        purge_inference_snapshot. Emits :class:`SessionSnapshot` inside a
        bound step context. Server rejections (capacity/budget/duplicate)
        raise — the caller must never fork from a phantom.
        """
        start = time.monotonic()
        inference = self._get_inference(self._session_domain.get(session_id, ""))
        info = await inference.session_snapshot(session_id, key)
        self._log_entry(
            "session_snapshot",
            f"session={session_id} key={key!r}",
            f"tokens={info.get('tokens')} resident={info.get('resident')}",
            start,
        )
        fields = step_fields()
        if fields is not None:
            await self.emit_trace(
                SessionSnapshot(
                    **fields,
                    session_id=session_id,
                    key=key,
                    tokens=int(info.get("tokens") or 0),
                    resident=bool(info.get("resident", True)),
                )
            )
        return info

    async def purge_inference_snapshot(self, key: str, domain: str = "") -> bool:
        """Free a pinned semi-permanent snapshot on `domain`'s server."""
        start = time.monotonic()
        inference = self._get_inference(domain)
        found = await inference.purge_snapshot(key)
        self._log_entry("purge_inference_snapshot", f"key={key!r}", str(found), start)
        return found

    # ── Persistence ───────────────────────────────────────────────

    def _get_persistence(self):
        """Lazy-initialize the persistence manager."""
        if self._persistence is None:
            from agent.persistence.manager import PersistenceManager

            self._persistence = PersistenceManager(self._working_dir)
        return self._persistence

    async def load_mission(self):
        start = time.monotonic()
        pm = self._get_persistence()
        result = pm.load_mission()
        self._log_entry(
            "load_mission",
            "",
            f"found={result is not None}",
            start,
        )
        return result

    async def save_mission(self, state) -> bool:
        start = time.monotonic()
        pm = self._get_persistence()
        success = pm.save_mission(state)
        self._log_entry("save_mission", f"id={state.id}", str(success), start)
        ledger_add_ms(self._ledger, "persistence", (time.monotonic() - start) * 1000)
        return success

    async def mission_apply(self, ops: list):
        start = time.monotonic()
        pm = self._get_persistence()
        state = pm.apply_ops(list(ops))
        self._log_entry(
            "mission_apply",
            f"{len(ops)} op(s): {','.join(o.op for o in ops)[:80]}",
            "ok" if state is not None else "no mission",
            start,
        )
        ledger_add_ms(self._ledger, "persistence", (time.monotonic() - start) * 1000)
        return state

    async def read_events(self) -> list:
        start = time.monotonic()
        pm = self._get_persistence()
        events = pm.read_events()
        self._log_entry("read_events", "", f"{len(events)} events", start)
        return events

    async def push_event(self, event) -> bool:
        start = time.monotonic()
        pm = self._get_persistence()
        success = pm.push_event(event)
        self._log_entry("push_event", f"type={event.type}", str(success), start)
        ledger_add_ms(self._ledger, "persistence", (time.monotonic() - start) * 1000)
        return success

    async def ack_events(self, ids) -> bool:
        start = time.monotonic()
        pm = self._get_persistence()
        success = pm.drop_events_by_id(set(ids)) is not None
        self._log_entry("ack_events", f"n={len(ids)}", str(success), start)
        return success

    async def archive_overflow(self, mission: Any) -> None:
        """Archive mission-state overflow to sidecar files, best-effort.

        Never raises: an archive failure means records stay in mission.json,
        which is safe (just larger).
        """
        try:
            from agent.persistence.archive import archive_mission_overflow

            archive_mission_overflow(self._get_persistence().agent_dir, mission)
        except Exception:
            logger.exception("archive sweep failed — records stay in mission.json")

    async def push_note(
        self,
        content: str,
        category: str = "general",
        tags: list[str] | None = None,
        source_flow: str = "unknown",
    ) -> bool:
        """Append a note to the mission's notes list and persist.

        Emits :class:`NotePushed` when called inside a bound step
        context. Content is truncated per
        :data:`agent.trace._NOTE_PREVIEW_CHARS` — most notes are short
        prose so the cap rarely bites, but a runaway summarization step
        can't swamp the trace.
        """
        start = time.monotonic()
        from agent.persistence.models import NoteRecord

        mission = await self.load_mission()
        if not mission:
            self._log_entry(
                "push_note", f"category={category}", "no mission loaded", start
            )
            success = False
        else:
            mission.notes.append(
                NoteRecord(
                    content=content,
                    category=category,
                    tags=tags or [],
                    source_flow=source_flow,
                )
            )
            success = await self.save_mission(mission)
            self._log_entry(
                "push_note",
                f"category={category}, tags={tags}",
                f"saved={success}, notes={len(mission.notes)}",
                start,
            )
        fields = step_fields()
        if fields is not None:
            await self.emit_trace(
                NotePushed(
                    **fields,
                    category=category,
                    tags=list(tags or []),
                    source_flow=source_flow,
                    content_preview=_truncate_preview(content, _NOTE_PREVIEW_CHARS),
                    success=success,
                )
            )
        return success

    async def read_state(self, key: str):
        start = time.monotonic()
        pm = self._get_persistence()
        result = pm.read_state(key)
        self._log_entry(
            "read_state", f"key={key!r}", f"found={result is not None}", start
        )
        return result

    async def write_state(self, key: str, value) -> bool:
        start = time.monotonic()
        pm = self._get_persistence()
        success = pm.write_state(key, value)
        self._log_entry("write_state", f"key={key!r}", str(success), start)
        return success

    # ── Tracing ───────────────────────────────────────────────────

    async def emit_trace(self, event: TraceEvent) -> None:
        """Record a trace event: a row in the history store and a fold into
        the ledger — from the SAME dict, so the two can never disagree.

        The store opens on the first event (it needs a mission id). Turn rows
        are flushed the moment they are recorded; events at unit-of-work
        boundaries (step_end, cycle_end, flow_return). The run span starts at
        the first event."""
        if self._run_start_monotonic is None:
            self._run_start_monotonic = time.monotonic()
        if not self._traced_mission_id and getattr(event, "mission_id", ""):
            self._traced_mission_id = event.mission_id
        store = self.history_open(
            self._traced_mission_id or getattr(event, "mission_id", "")
        )
        row: dict | None = None
        if store is not None:
            try:
                row = store.ingest(event)
            except Exception:  # noqa: BLE001
                # Loud, not fatal: the ledger still gets the event.
                logger.warning(
                    "history: ingest failed for %r",
                    getattr(event, "event_type", "?"),
                    exc_info=True,
                )
                row = None
        if row is None:
            row = event.to_dict()
        try:
            fold_event(self._ledger, row)
        except Exception:
            # Telemetry must never break a run — a malformed event just
            # doesn't contribute to the ledger.
            logger.debug(
                "ledger fold skipped for %r", getattr(event, "event_type", "?")
            )
        if store is not None and self._history_run_start_pending:
            self._history_run_start_pending = False
            # Attribute the run's first tree to the event that opened the
            # store (the loop's first cycle_start): checkpointed with no ctx,
            # the run_start commit carried no cycle, flow or step at all.
            await store.checkpoint(
                "run_start",
                ctx={
                    "cycle": getattr(event, "cycle", None),
                    "flow": getattr(event, "flow", "") or "",
                    "step": getattr(event, "step", "") or "",
                    "branch": getattr(event, "branch", "") or "",
                },
            )
        if store is not None and store.wants_flush(event):
            await store.flush(str(getattr(event, "event_type", "")))

    def _write_summary(self) -> None:
        """Atomically (re)write the run's summary head
        (``.agent/history/runs/<run_id>.summary.json``) — the canonical
        machine-readable finite breakdown, rewritten each flush so the last
        one is the final summary; trace_cli renders the markdown from it."""
        if self._history is None or self._run_start_monotonic is None:
            return
        total_wall_ms = (time.monotonic() - self._run_start_monotonic) * 1000
        summary = finalize_ledger(self._ledger, total_wall_ms)
        record = RunSummary(
            mission_id=self._traced_mission_id,
            total_wall_ms=round(total_wall_ms, 1),
            summary=summary,
        )
        self._history.write_summary(
            {**record.to_dict(), "run_id": self._history.run_id}
        )

    async def flush_traces(self) -> None:
        """Cycle-boundary flush: write buffered rows, fold this cycle's part
        files into one, refresh the summary head. Flush time is attributed
        to the ledger so it never lands in the residual."""
        if self._history is None:
            return
        flush_start = time.monotonic()
        await self._history.flush("cycle_end")
        await self._history.compact("cycle")
        ledger_add_ms(self._ledger, "flush", (time.monotonic() - flush_start) * 1000)
        self._write_summary()
