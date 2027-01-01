"""Effects Protocol — the interface that all effects implementations must satisfy.

Actions request effects through this swappable interface. The action never
directly touches the filesystem, runs a process, or makes a network call.
Implementations can be swapped (real, sandboxed, mocked, dry-run) without
changing any action or flow logic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol, runtime_checkable

# ── Return Type Models ────────────────────────────────────────────────


@dataclass
class FileContent:
    """Result of reading a file."""

    path: str
    content: str
    size: int
    exists: bool = True


@dataclass
class WriteResult:
    """Result of writing a file."""

    success: bool
    path: str
    bytes_written: int = 0
    error: str | None = None


@dataclass
class DirEntry:
    """A single entry in a directory listing."""

    name: str
    path: str
    is_file: bool
    is_dir: bool
    size: int = 0


@dataclass
class DirListing:
    """Result of listing a directory."""

    path: str
    entries: list[DirEntry] = field(default_factory=list)
    exists: bool = True


@dataclass
class SearchMatch:
    """A single search match with context."""

    file_path: str
    line_number: int
    line: str
    context_before: list[str] = field(default_factory=list)
    context_after: list[str] = field(default_factory=list)


@dataclass
class SearchResults:
    """Result of searching files."""

    pattern: str
    matches: list[SearchMatch] = field(default_factory=list)
    files_searched: int = 0


@dataclass
class CommandResult:
    """Result of running a subprocess command."""

    return_code: int
    stdout: str
    stderr: str
    command: str
    timed_out: bool = False


@dataclass
class HttpResult:
    """Result of an HTTP request. Never raised-from: connect/timeout
    errors surface as status=0 with ``error`` set (fail-soft, like the
    MCP search handling)."""

    status: int
    url: str
    text: str = ""
    json_data: Any = None  # parsed iff content-type is application/json
    headers: dict[str, str] = field(default_factory=dict)
    error: str | None = None
    elapsed_ms: float = 0.0


class DownloadRefusal(str, Enum):
    """Why ``http_download`` refused a body the server sent with a 200
    (``DownloadResult.refused``). The values are also what a paper record
    stores as ``http_refused`` (agent/actions/scholarly_actions.py)."""

    HTML = "html"  # served as text/html: a landing, login or interstitial page
    NOT_PDF = "not_pdf"  # a .pdf destination whose body does not open with %PDF
    TRUNCATED = "truncated"  # a .pdf body with no %%EOF trailer: the transfer was cut
    OVERSIZE = "oversize"  # the body ran past ``max_bytes``


@dataclass
class DownloadResult:
    """Result of streaming a URL to a workspace file. ``refused`` is set when
    the server answered 200 and the body was refused; None for a success, a
    non-200 answer or no answer at all."""

    success: bool
    url: str
    path: str
    bytes_written: int = 0
    status: int = 0
    content_type: str = ""
    error: str | None = None
    refused: DownloadRefusal | None = None


class FailureKind(str, Enum):
    """What an inference call failed on (``InferenceResult.failure``).

    Set where agent/effects/inference.py builds the result: TRANSPORT from the
    HTTP client's own exception (no connection, a connection lost mid-request,
    an HTTP 5xx, a timeout) and from the watchdog's no-progress abort; the
    other kinds from the ``extensions.code`` LLMVP sends with a GraphQL error
    (llmvp/core/errors.py, whose codes are these members' NAMES); OTHER for an
    error with no code (a 4xx, a GraphQL error LLMVP did not code).

    How the agent reads each kind is stated per member in _READINGS, with no
    default: a member without its row stops the import."""

    TRANSPORT = "transport"
    BUSY = "busy"
    OVERSIZE = "oversize"
    DEGENERATE = "degenerate"
    RETRIABLE = "retriable"
    MODEL_NOT_LOADED = "model_not_loaded"
    # A deliberate unloadModel took the model down and no loadModel has named
    # it since (2026-12-21). Its own kind, not MODEL_NOT_LOADED: that one reads
    # "cold after a restart, load it and go on" (preocr_triage retries it, the
    # OCR recognizer loads the model back), and reading the two alike is what
    # undid a deliberate unload.
    MODEL_UNLOADED = "model_unloaded"
    SESSION_GONE = "session_gone"
    IMAGE_REFUSED = "image_refused"
    # The request states a routing lean outside the serving config's range
    # (agent/lean.py): refused the same way again.
    LEAN_REFUSED = "lean_refused"
    OTHER = "other"

    @classmethod
    def from_code(cls, code: Any) -> "FailureKind":
        """The kind of an LLMVP error code; OTHER for a code it does not send."""
        kind = cls.__members__.get(str(code or ""))
        return kind if kind is not None and _READINGS[kind].coded else cls.OTHER

    @property
    def server_side(self) -> bool:
        """The wire or the server failed, not the request: the same request
        may succeed later, and a lane never counts it against its paper."""
        return _READINGS[self].server_side

    @property
    def retried(self) -> bool:
        """The effects layer sends the same request again
        (InferenceEffect._is_transient): only what a retry may cure."""
        return _READINGS[self].retried


@dataclass(frozen=True)
class _Reading:
    """How the agent reads one FailureKind. ``coded``: LLMVP sends it as
    ``extensions.code`` (the member's NAME); ``server_side``: the wire or the
    server failed, not the request; ``retried``: the effects layer retries the
    same request."""

    coded: bool
    server_side: bool
    retried: bool


#: Every kind, stated (FailureKind's docstring). TRANSPORT is not retried as a
#: kind: only a connection that could not be made is (InferenceResult
#: .connect_failed), never one lost mid-request.
_READINGS: dict = {
    FailureKind.TRANSPORT: _Reading(coded=False, server_side=True, retried=False),
    FailureKind.BUSY: _Reading(coded=True, server_side=True, retried=True),
    FailureKind.OVERSIZE: _Reading(coded=True, server_side=False, retried=False),
    FailureKind.DEGENERATE: _Reading(coded=True, server_side=False, retried=False),
    FailureKind.RETRIABLE: _Reading(coded=True, server_side=True, retried=True),
    # not retried: a retry is refused the same way until something loads it
    FailureKind.MODEL_NOT_LOADED: _Reading(coded=True, server_side=True, retried=False),
    # not retried, and nothing here loads it back: the unload was deliberate
    FailureKind.MODEL_UNLOADED: _Reading(coded=True, server_side=True, retried=False),
    FailureKind.SESSION_GONE: _Reading(coded=True, server_side=True, retried=False),
    FailureKind.IMAGE_REFUSED: _Reading(coded=True, server_side=False, retried=False),
    FailureKind.LEAN_REFUSED: _Reading(coded=True, server_side=False, retried=False),
    FailureKind.OTHER: _Reading(coded=False, server_side=False, retried=False),
}
if set(_READINGS) != set(FailureKind):
    raise RuntimeError(
        "FailureKind members without a reading in agent/effects/protocol.py "
        f"_READINGS: {sorted(k.name for k in set(FailureKind) - set(_READINGS))}"
    )


@dataclass(frozen=True)
class Oversize:
    """LLMVP's measure of a prompt it refused as too large (FailureKind.OVERSIZE).

    ``scope`` is the bound: "room" (it fits the per-stream window but leaves
    too little to generate), "stream" (over the per-stream context limit),
    "window" (with what the seat holds, over the seat's window), "pool" (with
    the minimum generation, over the KV pool even with every evictable stream
    gone). ``limit`` is that bound in tokens (the pool's cells for "pool").
    ``min_generation`` and ``pinned`` (cells held by resident and pinned
    seats) come with a "pool" refusal only."""

    scope: str
    prompt_tokens: int
    limit: int
    min_generation: int = 0
    pinned: int = 0


@dataclass(frozen=True)
class TokenRecordRef:
    """Where LLMVP keeps a generation's token record (its exact token ids and
    the model's odds at every token it wrote; llmvp/inference/token_record.py).
    ``path`` is a file on the host that SERVED the call and is read there
    (`ouroboros.py history show <turn> --tokens`); ``sha256`` says which file,
    ``tokens`` how many generated tokens it holds (2026-12-25)."""

    path: str
    sha256: str
    tokens: int


@dataclass
class InferenceResult:
    """Result of an inference call.

    ``truncated`` indicates the generation was cut off by the max_tokens
    budget rather than ending on an EOS or stop sequence. A truncated
    response may have unclosed channel markers, a partial reasoning
    chain, or (on channel-family models) silently empty ``text`` after
    FSM stripping. Callers log this for observability; most do not
    need to handle it specially.

    See llmvp/core/session_manager.py::session_turn_complete for how
    the flag is derived (generated_tokens >= max_tokens) and
    llmvp/api/graphql_api.py for the parallel completion-path wiring.

    ``failure`` says what a failed call failed on, whenever ``error`` is set
    (OTHER when whoever set the error named no kind); ``error`` is the text
    for logs and people, never for a decision.
    """

    text: str
    tokens_generated: int
    finished: bool = True
    error: str | None = None
    truncated: bool = False
    failure: FailureKind | None = None
    # The request never reached the server (the connection could not be
    # made). The one TRANSPORT failure the effects retry ladder repeats:
    # nothing was sent, so a retry cannot stack load on a server still working.
    connect_failed: bool = False
    # OVERSIZE only: LLMVP's numbers for the refused prompt.
    oversize: Oversize | None = None
    # Cache-aware token accounting from the backend. All default 0/False so a
    # server that doesn't report them degrades gracefully (callers fall back to
    # whitespace counts). generated_tokens is the real completion token count
    # (tokens_generated above is kept for back-compat). cached_prefix = KV the
    # model skipped prefilling (static prefix for stateless, full restored
    # occupancy for sessions); fresh_prefill = tokens actually prefilled this
    # call; cache_hit = flow_kv_cache / resident-seq HIT.
    prompt_tokens: int = 0
    cached_prefix_tokens: int = 0
    fresh_prefill_tokens: int = 0
    generated_tokens: int = 0
    # Of generated_tokens, how many were chain-of-thought — server-tokenized
    # from the FSM-extracted thinking span, so comparable to the counts above.
    # content = generated_tokens - reasoning_tokens. 0 means UNKNOWN (the model
    # did not emit a thinking span, or the count failed); it does not prove the
    # model did not reason, which is why the trace summary reports coverage
    # beside the ratio.
    reasoning_tokens: int = 0
    cache_hit: bool = False
    flow_key: str = ""
    # Server-measured phase timing: prefill (prompt eval) vs decode (generation).
    prefill_ms: float = 0.0
    decode_ms: float = 0.0
    # The SERVER's degeneration verdict, when it aborted the turn itself
    # (failure DEGENERATE; see the ``degenerate`` property). LLMVP's guards
    # (llmvp/inference/repetition.py RepetitionGuard, and the long-cycle
    # distinct-ngram check in runaway_capture.py) name exactly what they saw —
    # "long-cycle repetition: 12/2048 distinct 24B n-grams" — and dump the
    # specimen; the reason travels as the error's ``extensions.reason``. It is
    # what lets a flow tell "the model looped" from "the server was busy".
    degenerate_reason: str = ""
    # Tokens the model really produced before the guard killed the generation
    # (``extensions.tokens_generated``). An aborted call returns no text, so
    # `generated_tokens` above is 0 — and a 0 there made the trace report that
    # nothing was generated, when in fact the run had burned tens of thousands
    # of tokens and the wall clock to match. Every tokens-per-output figure
    # therefore flattered exactly the models that degenerate most
    # (laguna-s-2.1-apex traced 2,883 for a run whose single capture held
    # 45,056).
    #
    # None = NOT REPORTED, never 0. "We did not measure" and
    # "nothing was generated" are the two readings this exists to keep apart.
    degenerate_tokens: int | None = None
    # The correlation id the client minted for this request ("ouro-<hex>").
    # A degenerate abort returns no text, but the server dumped the partial
    # generation to its runaway-capture log keyed by this id — so carrying
    # it back is what lets the batch slicer ask `runawayCapture(requestId)`
    # and salvage completed FILE blocks out of an aborted mega-turn
    # (bartowski laguna 2026-08-02: all 8 files complete in the first 42%
    # of a 45k-token orbit, discarded whole). Empty = no id was minted
    # (a vision call).
    request_id: str = ""
    # Session turns only. The server's id for this turn — what
    # rewind_inference_session_turn takes back. None = not a session turn.
    session_turn_id: int | None = None
    # Why generation stopped, as the server saw it ("length" = the budget or
    # the context ceiling; "" = not reported).
    end_reason: str = ""
    # The sampling temperature LLMVP ACTUALLY used, after its per-model floor,
    # session-depth floor and degenerate-retry recipe. LLMVP owns the model's
    # parameters; the client only requests one. None = not reported (a
    # remote provider, or a failed call).
    temperature: float | None = None
    # The routing lean LLMVP served it at (agent/lean.py): a number of logits or
    # "resident". None on a model that is not streamed.
    lean: float | str | None = None
    # The generation's token record on the serving host; None when the served
    # config turns them off (generation.token_record: false). An aborted generation has
    # one too: it comes in the error's extensions.
    token_record: TokenRecordRef | None = None
    # Why there is none, as the server names it (OFF, IMAGE, FAILED, ...).
    no_token_record: str | None = None
    # This call's turn: the id minted for it before it was sent, which its token
    # record names it by and its history row takes. "" outside a mission.
    turn_id: str = ""
    # What this client asked for — the resolved number it sent (a "t*0.1"
    # spec resolved against the client's base). None = no temperature sent.
    temperature_sent: float | None = None

    def __post_init__(self) -> None:
        if self.error and self.failure is None:
            self.failure = FailureKind.OTHER

    @property
    def degenerate(self) -> bool:
        """The server aborted the generation as degenerate."""
        return self.failure is FailureKind.DEGENERATE


def command_output(res: Any) -> str:
    """A command result's stdout then stderr, as one text ("" for a missing
    or None stream)."""
    return (getattr(res, "stdout", "") or "") + (getattr(res, "stderr", "") or "")


@dataclass
class EffectsLogEntry:
    """A single logged effects operation."""

    method: str
    args_summary: str
    result_summary: str
    timestamp: str
    duration_ms: float


# ── Effects Protocol ──────────────────────────────────────────────────


@runtime_checkable
class Effects(Protocol):
    """Protocol defining all side-effect operations available to actions.

    Every method is async. Implementations provide real, mock, dry-run,
    or git-managed behavior behind the same interface.
    """

    # ── File operations ───────────────────────────────────────────

    async def read_file(self, path: str) -> FileContent:
        """Read a file's content.

        Args:
            path: Path relative to the working directory.

        Returns:
            FileContent with the file's content, or exists=False if not found.
        """
        ...

    async def write_file(self, path: str, content: str) -> WriteResult:
        """Write content to a file, creating directories as needed.

        Args:
            path: Path relative to the working directory.
            content: The content to write.

        Returns:
            WriteResult with success status.
        """
        ...

    async def append_file(self, path: str, content: str) -> WriteResult:
        """Append content to a file atomically with respect to concurrent
        appenders in THIS process.

        Unlike read-then-write_file, concurrent append_file calls lose
        nothing: the implementation serializes appends per path and opens in
        append mode. If the existing file does not end with a newline, one is
        inserted first so a JSONL record can never concatenate onto a partial
        last line. Creates the file (and parent directories) if absent.

        Args:
            path: Path relative to the working directory.
            content: The content to append (caller includes trailing newline
                for line-oriented formats).

        Returns:
            WriteResult with success status.
        """
        ...

    async def list_directory(self, path: str, recursive: bool = False) -> DirListing:
        """List files and directories.

        Args:
            path: Directory path relative to the working directory.
            recursive: If True, list recursively.

        Returns:
            DirListing with entries.
        """
        ...

    async def search_files(
        self, pattern: str, content_pattern: str | None = None
    ) -> SearchResults:
        """Search for files matching a glob pattern, optionally filtering by content.

        Args:
            pattern: Glob pattern for file names.
            content_pattern: Regex pattern to search within matching files.

        Returns:
            SearchResults with matches.
        """
        ...

    async def makedirs(self, path: str, exist_ok: bool = True) -> None:
        """Create directory and all parent directories.

        Args:
            path: Directory path relative to the working directory.
            exist_ok: If True, don't raise if directory already exists.
        """
        ...

    async def file_exists(self, path: str) -> bool:
        """Check whether a file exists.

        Args:
            path: Path relative to the working directory.

        Returns:
            True if the file exists.
        """
        ...

    # ── Process execution ─────────────────────────────────────────

    async def run_command(
        self,
        command: list[str],
        working_dir: str | None = None,
        timeout: int = 30,
    ) -> CommandResult:
        """Run a subprocess command.

        Args:
            command: Command as a list of arguments (no shell).
            working_dir: Working directory (relative to effects working_dir).
            timeout: Timeout in seconds.

        Returns:
            CommandResult with return code, stdout, stderr.
        """
        ...

    # ── HTTP (scholarly APIs and other plain REST endpoints) ──────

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
        """Make an HTTP request. Never raises — transport errors return
        ``HttpResult(status=0, error=...)``. ``json_data`` is populated
        when the response content-type is JSON.

        Rate-limit politeness is the CALLER's job (see
        scholarly_actions.polite_request) — the effect is a dumb pipe.
        """
        ...

    async def http_download(
        self,
        url: str,
        path: str,
        *,
        headers: dict | None = None,
        timeout: float = 120.0,
        max_bytes: int = 50_000_000,
    ) -> DownloadResult:
        """Stream a URL to a file under the working directory (binary-
        safe — write_file is str-only). Rejects text/html responses
        (paywall redirect pages masquerading as PDFs), bodies over
        ``max_bytes`` and, for a .pdf destination, a body that is not a PDF
        or has no %%EOF trailer; each refusal of a 200 names its
        ``DownloadRefusal``. Never raises.
        """
        ...

    # ── Inference (via LLMVP GraphQL API) ─────────────────────────

    async def run_inference(
        self,
        prompt: str,
        config_overrides: dict | None = None,
        static_prefix: str | None = None,
        flow_key: str | None = None,
    ) -> InferenceResult:
        """Run an inference call against the LLMVP backend.

        Args:
            prompt: The prompt to send to the model.
            config_overrides: Optional overrides for temperature, max_tokens, etc.

        Returns:
            InferenceResult with the model's response text.
        """
        ...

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
        """Vision completion: one image path + text in, completion out.

        The path is read server-side and only under its configured image
        roots; remote URLs are refused rather than fetched. `effort` (0-100,
        the effort line; formerly a `reasoning` level) lets the model think
        in its own channel; the answer is then the final channel only.
        """
        ...

    async def inference_pool_health(self, domain: str = "") -> dict:
        """Pool-sizing facts from the inference server's health endpoint
        (status, kvPoolTokens) -- `domain`'s server, default the mission's.

        Returns {} when the server is unreachable or will not say — callers
        (the swarm pool-fit gate) fall back to their static budget.
        """
        ...

    # ── Memoryful inference sessions ──────────────────────────────

    async def start_inference_session(
        self,
        config: dict | None = None,
        from_snapshot: str | None = None,
        domain: str = "",
    ) -> str:
        """Start a memoryful inference session. Pins a pool instance on
        `domain`'s server (default the mission's); the session's later calls
        follow it.

        Args:
            config: Optional dict with 'ttl_seconds' (default 300).
            from_snapshot: Optional semi-permanent snapshot key to fork
                from (see session_snapshot) — the session starts with the
                snapshot's full context at ~zero prefill cost.

        Returns:
            session_id string identifying the session.
        """
        ...

    async def session_inference(
        self,
        session_id: str,
        prompt: str,
        config_overrides: dict | None = None,
    ) -> InferenceResult:
        """Run inference within a memoryful session.

        The pinned instance retains KV cache state between turns.
        Each turn's prompt contains only NEW content.

        Args:
            session_id: The session ID from start_inference_session().
            prompt: The new turn content (not full history).
            config_overrides: Optional overrides for temperature, max_tokens, etc.

        Returns:
            InferenceResult with the model's response text.
        """
        ...

    async def end_inference_session(self, session_id: str) -> bool:
        """End a memoryful session and release the pinned instance.

        Args:
            session_id: The session ID to end.

        Returns:
            True if the session was found and ended.
        """
        ...

    async def rewind_inference_session_turn(
        self, session_id: str, turn_id: int
    ) -> dict:
        """Take back the session's LAST turn, by the id its InferenceResult
        carried (``session_turn_id``) — one level of undo, so a retry starts
        from the context before the failed attempt instead of on top of it.

        Best-effort: never raises. Returns ``{"ok": bool, "reason": str, ...}``
        (reasons: rolled_back, history_truncated, already_absent,
        not_last_turn, in_flight, refused, or an error string).
        """
        ...

    async def end_open_inference_sessions(self) -> int:
        """End every session this effects instance opened but never closed —
        the mission-teardown drain, so a parked/killed mission never strands a
        session on the single-instance pool for the next one. Best-effort;
        returns the count closed.
        """
        ...

    async def session_snapshot(self, session_id: str, key: str) -> dict:
        """Pin the session's current context as a SEMI-PERMANENT snapshot.

        Survives end_inference_session and TTL expiry; freed only by
        purge_inference_snapshot. Later sessions fork from it via
        start_inference_session(from_snapshot=key) — pay a long-context
        prefill once, branch many passes (the curator's ingest-once tier).

        Returns:
            {"key", "tokens", "resident", "turn_count"} — resident=False
            is the replay fallback (recurrent models): forks re-prefill.
        """
        ...

    async def purge_inference_snapshot(self, key: str, domain: str = "") -> bool:
        """Free a pinned semi-permanent snapshot (the explicit release).

        Returns:
            True if the snapshot existed.
        """
        ...

    # ── Persistence ───────────────────────────────────────────────

    async def load_mission(self) -> Any:
        """Load mission state from persistence.

        Returns:
            MissionState if found, None otherwise.
        """
        ...

    async def save_mission(self, state: Any) -> bool:
        """Save mission state to persistence.

        Returns:
            True on success.
        """
        ...

    async def mission_apply(self, ops: list) -> Any:
        """Apply typed MissionOps (persistence.models.MissionOp) — the
        op-based alternative to whole-document save_mission. Appends
        commute, counter increments sum, field sets are last-writer-wins
        at field granularity; the mission doc journal records them with
        CRDT merge semantics for future multi-process/multi-machine sync.

        Returns:
            The resulting MissionState (None if no mission exists).
        """
        ...

    async def push_note(
        self,
        content: str,
        category: str = "general",
        tags: list[str] | None = None,
        source_flow: str = "unknown",
    ) -> bool:
        """Append a note to the mission's notes list and persist.

        Returns:
            True on success.
        """
        ...

    async def archive_overflow(self, mission: Any) -> None:
        """Archive mission-state overflow (dispatch records, notes) beyond
        the in-memory caps to sidecar files, best-effort.

        Centralizes what two actions previously did by reaching into the
        private persistence manager for its agent_dir.
        """
        ...

    def venv_env_overrides(self) -> dict[str, str]:
        """Env overrides activating the workspace's ``.venv`` when present
        (VIRTUAL_ENV + PATH with the venv bin prepended). Empty dict when
        there is no project venv — callers keep the inherited environment.
        """
        ...

    async def read_events(self) -> list:
        """Read pending events from the event queue.

        Returns:
            List of Event objects.
        """
        ...

    async def push_event(self, event: Any) -> bool:
        """Push an event to the event queue.

        Returns:
            True on success.
        """
        ...

    async def ack_events(self, ids) -> bool:
        """Remove the processed events (by id) from the event queue; events
        pushed after they were read stay queued.

        Returns:
            True on success.
        """
        ...

    async def read_state(self, key: str) -> Any:
        """Read a value from generic key-value state.

        Returns:
            The value, or None if not found.
        """
        ...

    async def write_state(self, key: str, value: Any) -> bool:
        """Write a key-value pair to generic state.

        Returns:
            True on success.
        """
        ...

    # ── MCP server interaction ───────────────────────────────────

    async def mcp_connect(
        self,
        server_name: str,
        server_command: list[str] | None = None,
    ) -> str:
        """Connect to an MCP server (launching it if needed).

        For well-known servers (e.g., "terminal"), the implementation
        manages the subprocess lifecycle automatically. For custom
        servers, provide the launch command.

        Args:
            server_name: Name of the server (e.g., "terminal").
            server_command: Command to launch the server (optional for
                well-known servers).

        Returns:
            A connection_id for subsequent mcp_call_tool calls.
        """
        ...

    async def mcp_call_tool(
        self,
        connection_id: str,
        tool_name: str,
        arguments: dict | None = None,
        timeout: float = 60.0,
    ) -> dict:
        """Call a tool on a connected MCP server.

        Args:
            connection_id: The connection from mcp_connect().
            tool_name: Name of the tool to call.
            arguments: Tool arguments.
            timeout: Timeout in seconds.

        Returns:
            Tool result as a dict.
        """
        ...

    async def mcp_disconnect(self, connection_id: str) -> None:
        """Disconnect from an MCP server.

        Args:
            connection_id: The connection to close.
        """
        ...

    # ── Tracing ───────────────────────────────────────────────────

    async def emit_trace(self, event: Any) -> None:
        """Record a trace event: a row in the history store
        (``.agent/history/``, LocalEffects) and a fold into the ledger.

        Args:
            event: A TraceEvent dataclass instance.
        """
        ...

    async def flush_traces(self) -> None:
        """Cycle-boundary flush of the history store (buffered rows written,
        the cycle's part files compacted, the summary head refreshed).

        Called at cycle boundaries by loop.py. Implementations may
        no-op (MockEffects).
        """
        ...

    async def workspace_log(self) -> list[dict] | None:
        """The commands run in the workspace and the changes to its files, in
        the order they were recorded (agent/history/reader.py workspace_log);
        None where no such record is kept."""
        ...

    async def history_close(self, final_status: str = "ended") -> None:
        """Finalize and close the history store (drain_effects calls it after
        the inference sessions end, before MCP disconnects). Optional —
        implementations without a store omit it."""
        ...

    # ── Effects log ───────────────────────────────────────────────

    def get_log(self) -> list[EffectsLogEntry]:
        """Return the accumulated effects log entries."""
        ...

    def clear_log(self) -> None:
        """Clear the effects log."""
        ...
