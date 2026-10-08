"""MockEffects — canned responses for testing.

Returns preconfigured data from dictionaries. Records all calls for assertions.
No real filesystem or subprocess access.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from agent.effects.protocol import (
    CommandResult,
    DirEntry,
    DirListing,
    DownloadResult,
    EffectsLogEntry,
    FileContent,
    HttpResult,
    InferenceResult,
    SearchMatch,
    SearchResults,
    WriteResult,
)


class CallRecord:
    """Records a single method call for test assertions."""

    def __init__(self, method: str, args: dict[str, Any], result: Any) -> None:
        self.method = method
        self.args = args
        self.result = result
        self.timestamp = datetime.now(timezone.utc).isoformat()

    def __repr__(self) -> str:
        return f"CallRecord({self.method!r}, args={self.args!r})"


class MockEffects:
    """Mock effects implementation for testing.

    Preconfigure with dictionaries of files, commands, etc.
    All calls are recorded for assertions.

    Usage:
        effects = MockEffects(
            files={"src/main.py": "print('hello')"},
            commands={"pytest": CommandResult(return_code=0, stdout="OK", stderr="", command="pytest")},
        )
    """

    def __init__(
        self,
        files: dict[str, str] | None = None,
        commands: dict[str, CommandResult] | None = None,
        inference_responses: list[str] | None = None,
        mission: Any = None,
        http_responses: dict[str, Any] | None = None,
        http_downloads: dict[str, Any] | None = None,
        supports_host_tools: bool = True,
        pool_health: dict[str, Any] | None = None,
    ) -> None:
        # Host-tool capability flag (mirrors LocalEffects/ContainerEffects) —
        # tests flip it to False to exercise the container-skip path.
        self.supports_host_tools = supports_host_tools
        self._files: dict[str, str] = dict(files or {})
        self._commands: dict[str, CommandResult] = dict(commands or {})
        # Inference responses — popped in order; if exhausted, returns a default
        self._inference_responses: list[str] = list(inference_responses or [])
        self._inference_index: int = 0
        # Canned pool-health facts ({} = "server doesn't report", the
        # old-server downgrade the pool-fit gate falls back on).
        self._pool_health: dict[str, Any] = dict(pool_health or {})
        # Canned HTTP: URL -> HttpResult or list[HttpResult] (lists pop in
        # order). Lookup: exact URL, else longest registered prefix match.
        self._http_responses: dict[str, Any] = dict(http_responses or {})
        # Canned downloads: URL -> DownloadResult; unmatched URLs succeed,
        # writing a mock PDF body into the in-memory file store.
        self._http_downloads: dict[str, Any] = dict(http_downloads or {})
        self._calls: list[CallRecord] = []
        self._log: list[EffectsLogEntry] = []
        self._state: dict[str, Any] = {}  # In-memory persistence store
        # Trace events — public for test assertions
        self.trace_events: list[Any] = []
        # Pre-load mission state for projection materialization
        if mission is not None:
            self._state["mission"] = mission

    # ── Call recording ────────────────────────────────────────────

    @property
    def calls(self) -> list[CallRecord]:
        """All recorded method calls."""
        return list(self._calls)

    def calls_to(self, method: str) -> list[CallRecord]:
        """Filter calls to a specific method."""
        return [c for c in self._calls if c.method == method]

    def call_count(self, method: str) -> int:
        """Count calls to a specific method."""
        return len(self.calls_to(method))

    def _record(self, method: str, args: dict[str, Any], result: Any) -> None:
        """Record a call and log it."""
        self._calls.append(CallRecord(method=method, args=args, result=result))
        self._log.append(
            EffectsLogEntry(
                method=method,
                args_summary=str(args),
                result_summary=str(result)[:100],
                timestamp=datetime.now(timezone.utc).isoformat(),
                duration_ms=0.0,
            )
        )

    # ── Effects log ───────────────────────────────────────────────

    def get_log(self) -> list[EffectsLogEntry]:
        """Return the accumulated effects log entries."""
        return list(self._log)

    def clear_log(self) -> None:
        """Clear the effects log."""
        self._log.clear()

    # ── File state access (for test assertions) ───────────────────

    @property
    def written_files(self) -> dict[str, str]:
        """Access the current state of all files (including written ones)."""
        return dict(self._files)

    # ── File operations ───────────────────────────────────────────

    async def read_file(self, path: str) -> FileContent:
        """Return canned file content or not-found."""
        if path in self._files:
            content = self._files[path]
            result = FileContent(
                path=path, content=content, size=len(content), exists=True
            )
        else:
            result = FileContent(path=path, content="", size=0, exists=False)
        self._record("read_file", {"path": path}, result)
        return result

    async def write_file(self, path: str, content: str) -> WriteResult:
        """Store content in the mock filesystem."""
        self._files[path] = content
        result = WriteResult(
            success=True, path=path, bytes_written=len(content.encode("utf-8"))
        )
        self._record(
            "write_file", {"path": path, "content_length": len(content)}, result
        )
        return result

    async def append_file(self, path: str, content: str) -> WriteResult:
        """Append to the mock filesystem (newline-healing like LocalEffects)."""
        existing = self._files.get(path, "")
        if existing and not existing.endswith("\n"):
            existing += "\n"
        self._files[path] = existing + content
        result = WriteResult(
            success=True, path=path, bytes_written=len(content.encode("utf-8"))
        )
        self._record(
            "append_file", {"path": path, "content_length": len(content)}, result
        )
        return result

    async def list_directory(
        self, path: str = ".", recursive: bool = False
    ) -> DirListing:
        """List files from the mock filesystem that match the given path prefix."""
        prefix = path.rstrip("/") + "/" if path != "." else ""
        entries: list[DirEntry] = []

        for file_path in sorted(self._files.keys()):
            if prefix and not file_path.startswith(prefix):
                continue
            if not recursive and prefix:
                # Only direct children
                relative = file_path[len(prefix) :]
                if "/" in relative:
                    continue

            entries.append(
                DirEntry(
                    name=file_path.split("/")[-1],
                    path=file_path,
                    is_file=True,
                    is_dir=False,
                    size=len(self._files[file_path]),
                )
            )

        result = DirListing(path=path, entries=entries, exists=True)
        self._record("list_directory", {"path": path, "recursive": recursive}, result)
        return result

    async def search_files(
        self, pattern: str, content_pattern: str | None = None
    ) -> SearchResults:
        """Search mock files by glob pattern and optional content regex."""
        import fnmatch
        import re

        matches: list[SearchMatch] = []
        files_searched = 0

        for file_path, content in self._files.items():
            if not fnmatch.fnmatch(file_path, pattern):
                continue
            files_searched += 1

            if content_pattern:
                regex = re.compile(content_pattern)
                for i, line in enumerate(content.splitlines()):
                    if regex.search(line):
                        matches.append(
                            SearchMatch(
                                file_path=file_path,
                                line_number=i + 1,
                                line=line,
                            )
                        )
            else:
                matches.append(SearchMatch(file_path=file_path, line_number=0, line=""))

        result = SearchResults(
            pattern=pattern, matches=matches, files_searched=files_searched
        )
        self._record(
            "search_files",
            {"pattern": pattern, "content_pattern": content_pattern},
            result,
        )
        return result

    async def makedirs(self, path: str, exist_ok: bool = True) -> None:
        """Record a makedirs call (no-op in mock filesystem)."""
        self._record("makedirs", {"path": path, "exist_ok": exist_ok}, None)

    async def file_exists(self, path: str) -> bool:
        """Check if a path exists in the mock filesystem."""
        exists = path in self._files
        self._record("file_exists", {"path": path}, exists)
        return exists

    # ── HTTP ──────────────────────────────────────────────────────

    def _lookup_http(self, url: str) -> Any:
        """Exact URL match, else longest registered prefix; lists pop."""
        canned = self._http_responses.get(url)
        if canned is None:
            prefixes = sorted(
                (k for k in self._http_responses if url.startswith(k)),
                key=len,
                reverse=True,
            )
            if prefixes:
                canned = self._http_responses[prefixes[0]]
        if isinstance(canned, list):
            return canned.pop(0) if canned else None
        return canned

    async def http_request(
        self,
        method: str,
        url: str,
        *,
        params: dict | None = None,
        headers: dict | None = None,
        json_body: Any = None,
        timeout: float = 30.0,
    ) -> HttpResult:
        result = self._lookup_http(url)
        if result is None:
            # Fail-soft default, matching LocalEffects transport errors.
            result = HttpResult(
                status=0, url=url, error=f"Mock: no canned response for {url!r}"
            )
        self._record(
            "http_request", {"method": method, "url": url, "params": params}, result
        )
        return result

    async def http_download(
        self,
        url: str,
        path: str,
        *,
        headers: dict | None = None,
        timeout: float = 120.0,
        max_bytes: int = 50_000_000,
    ) -> DownloadResult:
        canned = self._http_downloads.get(url)
        if canned is None:
            body = f"%PDF-1.4 mock {url}"
            self._files[path] = body
            canned = DownloadResult(
                success=True,
                url=url,
                path=path,
                bytes_written=len(body),
                status=200,
                content_type="application/pdf",
            )
        elif getattr(canned, "success", False):
            self._files[path] = f"%PDF-1.4 mock {url}"
        self._record("http_download", {"url": url, "path": path}, canned)
        return canned

    # ── Process execution ─────────────────────────────────────────

    async def run_command(
        self,
        command: list[str],
        working_dir: str | None = None,
        timeout: int = 30,
    ) -> CommandResult:
        """Return canned command result or a default failure.

        Emits :class:`CommandRun` when inside a step context, for test
        parity with LocalEffects. See that class's run_command for the
        rationale on step-context-gated emission.
        """
        cmd_str = " ".join(command)

        # Look up by full command string or first arg
        result = self._commands.get(cmd_str) or self._commands.get(command[0])

        if result is None:
            result = CommandResult(
                return_code=127,
                stdout="",
                stderr=f"Mock: command {cmd_str!r} not configured",
                command=cmd_str,
            )

        self._record(
            "run_command",
            {"command": command, "working_dir": working_dir, "timeout": timeout},
            result,
        )

        from agent.trace import CommandRun, _truncate_preview, get_step_context

        ctx = get_step_context()
        if ctx is not None:
            await self.emit_trace(
                CommandRun(
                    mission_id=ctx.get("mission_id", ""),
                    cycle=ctx.get("cycle", 0),
                    flow=ctx.get("flow", ""),
                    step=ctx.get("step", ""),
                    command=cmd_str,
                    return_code=result.return_code,
                    timed_out=getattr(result, "timed_out", False),
                    stdout_preview=_truncate_preview(result.stdout or ""),
                    stderr_preview=_truncate_preview(result.stderr or ""),
                )
            )
        return result

    # ── Inference ─────────────────────────────────────────────────

    async def run_inference(
        self,
        prompt: str,
        config_overrides: dict | None = None,
        static_prefix: str | None = None,
        flow_key: str | None = None,
    ) -> InferenceResult:
        """Return next canned inference response, or a default.

        Responses are consumed in order from the inference_responses list.
        If exhausted, returns a generic default response.
        """
        if self._inference_index < len(self._inference_responses):
            text = self._inference_responses[self._inference_index]
            self._inference_index += 1
        else:
            text = "Mock inference response"

        result = InferenceResult(
            text=text,
            tokens_generated=len(text.split()),
            finished=True,
        )
        self._record(
            "run_inference",
            {
                "prompt": prompt[:100],
                "config_overrides": config_overrides,
            },
            result,
        )
        await self._record_turn(
            result,
            prompt=prompt,
            config_overrides=config_overrides,
            purpose="action_inference",
            static_prefix=static_prefix,
            flow_key=flow_key,
        )
        return result

    async def _record_turn(
        self,
        result: InferenceResult,
        *,
        prompt: str,
        config_overrides: dict | None,
        purpose: str,
        session_id: str = "",
        static_prefix: str | None = None,
        flow_key: str | None = None,
    ) -> None:
        """Emit the InferenceCall a real effects object would — through the
        same builder, inside a bound step context only (parity with
        LocalEffects; callers outside a flow don't pollute the trace).
        Best-effort: a broken sink never fails the mocked inference."""
        from agent.trace import build_inference_call, get_step_context

        if get_step_context() is None:
            return
        try:
            await self.emit_trace(
                build_inference_call(
                    result,
                    prompt=prompt,
                    response_text=result.text or "",
                    thinking="",
                    wall_ms=0.0,
                    config_overrides=config_overrides,
                    purpose=purpose,
                    session_id=session_id,
                    static_prefix=static_prefix,
                    flow_key=flow_key,
                )
            )
        except Exception:  # noqa: BLE001
            pass

    async def inference_pool_health(self, domain: str = "") -> dict:
        """Return the canned pool-health facts ({} by default); a test sets
        `_pool_health_by_domain` to answer per routed server."""
        by_domain = getattr(self, "_pool_health_by_domain", None) or {}
        health = (
            dict(by_domain[domain]) if domain in by_domain else dict(self._pool_health)
        )
        self._record(
            "inference_pool_health", {"domain": domain} if domain else {}, health
        )
        return health

    async def token_count(self, texts: list[str], model: str = "") -> list[int]:
        """Canned exact token counts, or [] meaning "the server would not
        say" — which is the branch callers must degrade through, so it is
        the DEFAULT here rather than a fabricated number."""
        counts = getattr(self, "_token_counts", None)
        result = list(counts) if counts else []
        self._record("token_count", {"n": len(texts), "model": model}, result)
        return result

    # ── Memoryful inference sessions ──────────────────────────────

    _session_counter: int = 0
    _session_turns: dict[str, list[dict]] = {}
    _active_sessions: set[str] = set()

    def _next_inference_response(self) -> str:
        """Get the next canned inference response."""
        if self._inference_index < len(self._inference_responses):
            text = self._inference_responses[self._inference_index]
            self._inference_index += 1
        else:
            text = "Mock inference response"
        return text

    async def start_inference_session(
        self,
        config: dict | None = None,
        static_prefix: str | None = None,
        flow_key: str | None = None,
        from_snapshot: str | None = None,
        domain: str = "",
    ) -> str:
        """Start a mock session — returns a sequential session ID.

        Accepts (and records) the optional ``static_prefix``/``flow_key``
        cross-session-cache opt-in for test parity with LocalEffects; mock
        behavior is unchanged. ``from_snapshot`` seeds the new session's
        turn list from the snapshot's (deterministic fork parity) and
        raises KeyError on unknown keys like the server does.

        Emits :class:`SessionStart` when inside a step context for test
        parity with LocalEffects.
        """
        self._last_session_flow_key = flow_key
        self._last_session_static_prefix = static_prefix
        self._last_session_domain = domain
        # Ensure instance-level state
        if not hasattr(self, "_mock_sessions"):
            self._mock_sessions: dict[str, list[dict]] = {}
            self._mock_active_sessions: set[str] = set()
            self._mock_session_counter = 0
        if not hasattr(self, "_mock_snapshots"):
            self._mock_snapshots: dict[str, dict] = {}

        seed_turns: list[dict] = []
        if from_snapshot:
            snap = self._mock_snapshots[from_snapshot]  # KeyError = unknown key
            seed_turns = list(snap["turns"])

        self._mock_session_counter += 1
        session_id = f"mock-session-{self._mock_session_counter}"
        self._mock_sessions[session_id] = seed_turns
        self._mock_active_sessions.add(session_id)
        self._record(
            "start_inference_session",
            {"config": config, "from_snapshot": from_snapshot},
            session_id,
        )

        from agent.trace import SessionStart, get_step_context

        ctx = get_step_context()
        if ctx is not None:
            await self.emit_trace(
                SessionStart(
                    mission_id=ctx.get("mission_id", ""),
                    cycle=ctx.get("cycle", 0),
                    flow=ctx.get("flow", ""),
                    step=ctx.get("step", ""),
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
        """Mock session inference — returns canned response, records the turn.

        Emits a trace event when called from inside a bound step context
        so tests exercising the §4.7 contextvars plumbing see the same
        event flow as production.
        """
        if not hasattr(self, "_mock_sessions"):
            self._mock_sessions = {}
            self._mock_active_sessions = set()

        # Record the turn
        if session_id in self._mock_sessions:
            self._mock_sessions[session_id].append(
                {"prompt": prompt, "config": config_overrides}
            )

        text = self._next_inference_response()
        result = InferenceResult(
            text=text,
            tokens_generated=max(1, len(text.split())),
            finished=True,
        )
        self._record(
            "session_inference",
            {
                "session_id": session_id,
                "prompt": prompt[:100],
                "config_overrides": config_overrides,
            },
            result,
        )

        await self._record_turn(
            result,
            prompt=prompt,
            config_overrides=config_overrides,
            purpose="session_inference",
            session_id=session_id,
        )
        return result

    async def rewind_inference_session_turn(
        self, session_id: str, turn_id: int
    ) -> dict:
        """Record the rewind; succeed for a session this mock opened."""
        found = session_id in getattr(self, "_mock_active_sessions", set())
        result = {
            "ok": found,
            "reason": "rolled_back" if found else "not_found",
        }
        self._record(
            "rewind_inference_session_turn",
            {"session_id": session_id, "turn_id": turn_id},
            result,
        )
        return result

    async def end_inference_session(self, session_id: str) -> bool:
        """End a mock session.

        Emits :class:`SessionEnd` when inside a step context for test
        parity with LocalEffects.
        """
        if not hasattr(self, "_mock_active_sessions"):
            self._mock_active_sessions = set()

        found = session_id in getattr(self, "_mock_active_sessions", set())
        if found:
            self._mock_active_sessions.discard(session_id)
        self._record("end_inference_session", {"session_id": session_id}, found)

        from agent.trace import SessionEnd, get_step_context

        ctx = get_step_context()
        if ctx is not None:
            await self.emit_trace(
                SessionEnd(
                    mission_id=ctx.get("mission_id", ""),
                    cycle=ctx.get("cycle", 0),
                    flow=ctx.get("flow", ""),
                    step=ctx.get("step", ""),
                    session_id=session_id,
                    success=found,
                )
            )
        return found

    async def end_open_inference_sessions(self) -> int:
        """Drain any still-open mock sessions (test parity with LocalEffects)."""
        open_ids = list(getattr(self, "_mock_active_sessions", set()))
        for sid in open_ids:
            await self.end_inference_session(sid)
        return len(open_ids)

    async def session_snapshot(self, session_id: str, key: str) -> dict:
        """Pin a mock snapshot: records the session's turn list under key.

        Deterministic fork parity: start_inference_session(from_snapshot=key)
        seeds the new session's turns from this list. Duplicate keys raise
        like the server does.
        """
        if not hasattr(self, "_mock_snapshots"):
            self._mock_snapshots: dict[str, dict] = {}
        if key in self._mock_snapshots:
            raise RuntimeError(f"snapshot key {key!r} already exists — purge first")
        turns = list(getattr(self, "_mock_sessions", {}).get(session_id) or [])
        self._mock_snapshots[key] = {"turns": turns, "session_id": session_id}
        info = {
            "key": key,
            "tokens": sum(len(t.get("prompt") or "") for t in turns),
            "resident": True,
            "turn_count": len(turns),
        }
        self._record("session_snapshot", {"session_id": session_id, "key": key}, info)

        from agent.trace import SessionSnapshot, get_step_context

        ctx = get_step_context()
        if ctx is not None:
            await self.emit_trace(
                SessionSnapshot(
                    mission_id=ctx.get("mission_id", ""),
                    cycle=ctx.get("cycle", 0),
                    flow=ctx.get("flow", ""),
                    step=ctx.get("step", ""),
                    session_id=session_id,
                    key=key,
                    tokens=info["tokens"],
                    resident=True,
                )
            )
        return info

    async def purge_inference_snapshot(self, key: str, domain: str = "") -> bool:
        """Free a mock snapshot; False when it never existed."""
        found = key in getattr(self, "_mock_snapshots", {})
        if found:
            del self._mock_snapshots[key]
        self._record("purge_inference_snapshot", {"key": key}, found)
        return found

    # ── Persistence ───────────────────────────────────────────────

    def _get_persistence(self):
        """A REAL PersistenceManager on a throwaway temp dir.

        The archive sweep (agent/persistence/archive.py) writes append-
        only JSONL under agent_dir — giving the mock a real disposable
        directory keeps flow tests able to assert relocation without
        faking the file layer. Mission load/save stay in-memory below.
        """
        if not hasattr(self, "_mock_persistence"):
            import tempfile

            from agent.persistence.manager import PersistenceManager

            self._mock_persistence = PersistenceManager(
                tempfile.mkdtemp(prefix="mock-agent-")
            )
        return self._mock_persistence

    async def load_mission(self) -> Any:
        result = self._state.get("mission")
        self._record("load_mission", {}, result)
        return result

    async def save_mission(self, state: Any) -> bool:
        self._state["mission"] = state
        self._record("save_mission", {"id": getattr(state, "id", "?")}, True)
        return True

    async def mission_apply(self, ops: list) -> Any:
        """Interpret MissionOps on the in-memory mission — shares the
        engine-down interpreter with the real manager for parity."""
        from agent.persistence.manager import PersistenceManager

        mission = self._state.get("mission")
        if mission is not None:
            PersistenceManager._apply_ops_direct(mission, list(ops))
        self._record("mission_apply", {"ops": [o.op for o in ops]}, mission)
        return mission

    async def read_events(self) -> list:
        result = self._state.get("events", [])
        self._record("read_events", {}, result)
        return list(result)

    async def push_event(self, event: Any) -> bool:
        events = self._state.setdefault("events", [])
        events.append(event)
        self._record("push_event", {"type": getattr(event, "type", "?")}, True)
        return True

    async def clear_events(self) -> bool:
        self._state["events"] = []
        self._record("clear_events", {}, True)
        return True

    async def archive_overflow(self, mission: Any) -> None:
        """Archive mission-state overflow via the mock's persistence manager
        (a real PersistenceManager over a temp dir), best-effort — mirrors
        LocalEffects so archive-sweep behavior is testable."""
        try:
            from agent.persistence.archive import archive_mission_overflow

            archive_mission_overflow(self._get_persistence().agent_dir, mission)
        except AttributeError:
            pass  # mock configured without a persistence dir
        except Exception:
            pass

    def venv_env_overrides(self) -> dict[str, str]:
        """No project venv in tests — inherited environment unchanged."""
        return {}

    async def push_note(
        self,
        content: str,
        category: str = "general",
        tags: list[str] | None = None,
        source_flow: str = "unknown",
    ) -> bool:
        notes = self._state.setdefault("notes", [])
        notes.append(
            {
                "content": content,
                "category": category,
                "tags": tags or [],
                "source_flow": source_flow,
            }
        )
        self._record("push_note", {"category": category, "tags": tags}, True)

        from agent.trace import (
            NotePushed,
            _NOTE_PREVIEW_CHARS,
            _truncate_preview,
            get_step_context,
        )

        ctx = get_step_context()
        if ctx is not None:
            await self.emit_trace(
                NotePushed(
                    mission_id=ctx.get("mission_id", ""),
                    cycle=ctx.get("cycle", 0),
                    flow=ctx.get("flow", ""),
                    step=ctx.get("step", ""),
                    category=category,
                    tags=list(tags or []),
                    source_flow=source_flow,
                    content_preview=_truncate_preview(content, _NOTE_PREVIEW_CHARS),
                    success=True,
                )
            )
        return True

    async def read_state(self, key: str) -> Any:
        result = self._state.get(f"kv:{key}")
        self._record("read_state", {"key": key}, result)
        return result

    async def write_state(self, key: str, value: Any) -> bool:
        self._state[f"kv:{key}"] = value
        self._record("write_state", {"key": key}, True)
        return True

    # ── MCP server interaction ─────────────────────────────────────

    async def mcp_connect(
        self,
        server_name: str,
        server_command: list[str] | None = None,
    ) -> str:
        """Mock MCP connect — returns a fake connection ID."""
        conn_id = (
            f"mock_mcp_{server_name}_{len(self._state.get('mcp_connections', {}))}"
        )
        connections = self._state.setdefault("mcp_connections", {})
        connections[conn_id] = {
            "server_name": server_name,
            "sessions": {},
        }
        self._record(
            "mcp_connect",
            {"server_name": server_name},
            conn_id,
        )
        return conn_id

    async def mcp_call_tool(
        self,
        connection_id: str,
        tool_name: str,
        arguments: dict | None = None,
        timeout: float = 60.0,
    ) -> dict:
        """Mock MCP tool call — returns canned responses.

        Configure with mcp_tool_responses in _state:
            effects._state["mcp_tool_responses"] = {
                "send_input": {"output": "Hello!", "status": "settled"},
                ...
            }

        Emits :class:`McpToolCall` when inside a step context, using the
        same reverse-lookup on connection_id → server_name that
        LocalEffects uses so the rendered trace reads naturally.
        """
        args = arguments or {}

        # Check for canned tool responses
        canned = self._state.get("mcp_tool_responses", {})
        if tool_name in canned:
            result = dict(canned[tool_name])
            self._record("mcp_call_tool", {"tool": tool_name, **args}, result)
        else:
            # Default responses per tool
            if tool_name == "create_session":
                session_id = f"mock_pty_{len(self._state.get('mcp_sessions', {}))}"
                sessions = self._state.setdefault("mcp_sessions", {})
                sessions[session_id] = {"turn_count": 0, "history": []}
                result = {"session_id": session_id, "status": "created"}

            elif tool_name == "send_input":
                session_id = args.get("session_id", "")
                text = args.get("text", "")
                sessions = self._state.get("mcp_sessions", {})
                session = sessions.get(session_id, {})
                turn = session.get("turn_count", 0)
                session["turn_count"] = turn + 1

                # Look up canned command result
                cmd_result = self._commands.get(text.strip())
                if cmd_result is not None:
                    output = cmd_result.stdout + cmd_result.stderr
                else:
                    output = f"mock output for: {text.strip()}"

                result = {"output": output, "status": "settled"}

            elif tool_name == "read_output":
                result = {"output": "", "status": "settled"}

            elif tool_name == "close_session":
                session_id = args.get("session_id", "")
                sessions = self._state.get("mcp_sessions", {})
                sessions.pop(session_id, None)
                result = {"success": True, "total_turns": 0, "transcript": ""}

            else:
                result = {"content": f"mock result for tool {tool_name}"}

            self._record("mcp_call_tool", {"tool": tool_name, **args}, result)

        from agent.trace import McpToolCall, _truncate_preview, get_step_context

        ctx = get_step_context()
        if ctx is not None:
            connections = self._state.get("mcp_connections", {})
            entry = connections.get(connection_id, {})
            server_name = entry.get("server_name") if isinstance(entry, dict) else ""
            if not server_name:
                server_name = connection_id
            await self.emit_trace(
                McpToolCall(
                    mission_id=ctx.get("mission_id", ""),
                    cycle=ctx.get("cycle", 0),
                    flow=ctx.get("flow", ""),
                    step=ctx.get("step", ""),
                    server=server_name,
                    tool=tool_name,
                    arg_keys=list(args.keys()),
                    result_preview=_truncate_preview(repr(result)),
                )
            )
        return result

    async def mcp_disconnect(self, connection_id: str) -> None:
        """Mock MCP disconnect."""
        connections = self._state.get("mcp_connections", {})
        connections.pop(connection_id, None)
        self._record("mcp_disconnect", {"connection_id": connection_id}, True)

    # ── Tracing ───────────────────────────────────────────────────

    async def emit_trace(self, event: Any) -> None:
        """Append a trace event to the public trace_events list for assertions."""
        self.trace_events.append(event)

    async def flush_traces(self) -> None:
        """No-op — tests inspect trace_events directly."""
        pass
