"""Ouroboros chat server — the browser-facing GraphQL surface (chat-serve).

Topology for one turn:

    browser (chat.html) ── graphql-transport-ws ──► this app (/graphql, :8009)
        │                                              │ runs ONE flow per turn
        │                                              ▼
        │                                     chat_control (flows/chat/)
        │                                              │ effects
        ├──◄── notices + answer chunks ◄──────────────┤
        │                                              ├─► LLMVP :8008 (inference)
        └──────────────────────────────────────────────┴─► exa-mcp subprocess (search)

The app serves the single-file chat page at ``/`` and a GraphQL endpoint at
``/graphql`` on one port, so the page is same-origin with zero CORS setup.
It mirrors LLMVP's own server shape (FastAPI + strawberry, the same WS
subprotocol) deliberately: the browser client is a port of Kippa's chat
widget, which already speaks this protocol against an LLMVP-derivative.

Design notes:

- **One flow per turn, one run per turn.** A turn is one run of the
  ``chat_control`` entry flow with ``entry_inputs={"message", "charter",
  "search_available"}`` — no mission state, no goal ladder, no tail call
  (see flows/chat/chat_control.cue). Conversation memory is the browser's
  job; it packs prior exchanges into the message.

- **Fresh effects for every turn.** ``run_mission_isolated`` is a whole-run
  harness: it drains sessions, closes the history store and disconnects MCP
  when the run ends. Effects shared across turns therefore recorded only the
  first turn of a server's life (the store stayed closed after it), and an
  abandoned turn's teardown could disconnect the next turn's search. Each
  turn now builds its own effects and history run, so every turn is recorded
  as a run of its own and nothing one turn tears down belongs to another.

- **The history records turns, not a workspace.** The chat flow reads and
  writes no files, so tree snapshots are off; the store lives in the chat's
  own state directory (``~/ouroboros-runs/chat`` by default), never in the
  repository.

- **The engine runs on a dedicated thread.** Turns go through
  ``run_mission_isolated`` — the same harness the CLI and adapters use —
  because the turn's MCP machinery (Exa) opens anyio cancel scopes that are
  task-bound; running it inside this server's loop would let an ambient
  cancellation (a dropped WebSocket) enter one scope in another task.

- **Notices ride trace events.** The flow engine emits ``StepStart`` via
  ``effects.emit_trace`` on the turn thread; a tee on the turn's effects
  forwards mapped step names onto this server's loop through an
  asyncio.Queue, where the subscription generator yields them as
  ``notice`` chunks. Telemetry never breaks a run: a failed forward is
  logged and dropped.

- **Turns are serialized, for as long as they run.** One turn at a time (an
  asyncio.Lock): the local pool serves one middle manager. A thread cannot
  be cancelled, so when the browser goes away mid-turn the turn runs on and
  the lock stays held until it ends; the browser's re-ask waits for it (with
  a notice saying so) instead of running beside it.

- **Same origin only.** The page is served from here, so no browser request
  from another origin has a reason to exist. Any request or WebSocket that
  names a foreign ``Origin`` is refused. (The first version allowed every
  origin — CORS "*" — so any page open in the browser could POST a turn and
  read the answer; strawberry already refused foreign WebSockets by Host.
  This is the surface that will one day command the shop's workers.)
"""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator, Callable, Iterable, Optional

from fastapi import FastAPI
from fastapi.responses import FileResponse
from strawberry.fastapi import GraphQLRouter
from strawberry.subscriptions import GRAPHQL_TRANSPORT_WS_PROTOCOL
import strawberry

from agent import paths

logger = logging.getLogger(__name__)

DEFAULT_CHAT_PORT = 8009
CHAT_MISSION_ID = "chat"
# The flow set chat-serve runs: each turn is one run of its entry flow.
CHAT_FLOW_SET = "chat"
# Where chat state (the history of turns) lives when no --working-dir or YAML
# working_dir names a place. Under the runs root (agent/paths.runs_root) like
# every mission; never /tmp (tmp_cleaner) and never the repository.
DEFAULT_CHAT_STATE_DIR = str(paths.runs_root() / "chat")

# Step → notice for the chat set's turn flow. The browser shows a notice
# while no answer text has come yet; it is never part of the answer itself.
STEP_NOTICES: dict[tuple[str, str], str] = {
    ("chat_control", "decide"): "Thinking…",
    ("chat_control", "run_search"): "Searching the web…",
    ("chat_control", "compose_answer"): "Writing answer…",
}
WAITING_NOTICE = "Finishing the previous question first…"

# Sentinel pushed onto a turn's queue when its thread is done.
_DONE = object()


@strawberry.type
class ChatHealth:
    """What the page shows before the first question (status dot + hints)."""

    status: str
    flow_set: str
    llmvp_endpoint: str
    exa_key_present: bool


@strawberry.type
class ChatChunk:
    """One piece of a turn's delivery.

    ``notice`` chunks carry progress while no text has come; the final chunk
    carries the full answer in ``text`` with ``is_complete=True``. (Turn-
    granular by design today — token streaming is a later change, and the
    client's fade-in renders either shape.)
    """

    text: str = ""
    is_complete: bool = False
    notice: Optional[str] = None


@strawberry.type
class AskResult:
    """The non-streaming answer (the browser's HTTP fallback path)."""

    text: str


def _chat_entry() -> str:
    """The chat set's entry flow (flows/chat/set.cue)."""
    from agent.flow_sets import get_flow_set

    return get_flow_set(CHAT_FLOW_SET).entry_flow


def step_notice(flow: str, step: str) -> Optional[str]:
    """Map a StepStart to its user-facing notice (None for unmapped steps)."""
    return STEP_NOTICES.get((flow, step))


class ChatTurnFailed(RuntimeError):
    """A turn ended without an answer. The message is shown to the user as
    is, so it names the cause (the model's own error when there is one)."""


class ChatDriver:
    """Runs chat turns against the flow engine and yields delivery chunks.

    One instance per server; one turn at a time (``_turn_lock``), and every
    turn on effects of its own (``_turn_effects``).
    """

    def __init__(
        self,
        working_dir: str,
        llmvp_endpoint: str,
        charter: str,
        effects_factory: Optional[Callable[[], Any]] = None,
    ):
        """
        ``effects_factory`` (tests): builds the effects for one turn. The
        default builds a LocalEffects on the chat state directory and opens
        that turn's history run.
        """
        self.working_dir = os.path.realpath(working_dir)
        self.llmvp_endpoint = llmvp_endpoint
        self.charter = charter
        self._effects_factory = effects_factory or self._local_turn_effects
        self.flows_dir = paths.flows_dir()
        self.prompts_dir = paths.prompts_dir()
        self._turn_lock = asyncio.Lock()
        self._started = False

    def start(self) -> None:
        """Check the state directory is usable. Raises RuntimeError if not."""
        if not os.path.isdir(self.working_dir):
            raise RuntimeError(f"chat state directory missing: {self.working_dir}")
        self._started = True

    async def shutdown(self) -> None:
        """Nothing outlives a turn: each turn drains its own effects."""

    @property
    def exa_key_present(self) -> bool:
        """Whether the Exa key file exists (the search path's precondition)."""
        from agent.credentials import exa_key_file

        return os.path.exists(exa_key_file())

    def _local_turn_effects(self) -> Any:
        """One turn's effects: LocalEffects on the state directory, with that
        turn's history run opened here so a lock held by another process
        fails the turn plainly instead of mid-flow."""
        from agent.effects.local import LocalEffects
        from agent.history.store import HistoryLocked

        local = LocalEffects(
            working_directory=self.working_dir,
            llmvp_endpoint=self.llmvp_endpoint,
            history_snapshot=False,
            history_meta={"flow_set": CHAT_FLOW_SET, "entry_flow": _chat_entry()},
        )
        try:
            local.history_open(CHAT_MISSION_ID)
        except HistoryLocked as e:
            raise ChatTurnFailed(
                f"chat state in {self.working_dir} is locked by another "
                f"process — stop it first ({e})"
            ) from e
        return local

    async def run_turn(self, message: str) -> AsyncGenerator[ChatChunk, None]:
        """Run one chat turn; yield notice chunks, then the final answer.

        Raises ChatTurnFailed when the turn ends without an answer —
        strawberry turns that into a GraphQL error on the subscription, and
        the page shows its message.
        """
        if not self._started:
            raise RuntimeError("chat driver not started")
        if self._turn_lock.locked():
            yield ChatChunk(notice=WAITING_NOTICE)
        await self._turn_lock.acquire()
        task: Optional[asyncio.Task] = None
        try:
            queue: asyncio.Queue = asyncio.Queue()
            loop = asyncio.get_running_loop()

            def sink(event: Any) -> None:
                notice = step_notice(
                    getattr(event, "flow", ""), getattr(event, "step", "")
                )
                if notice:
                    loop.call_soon_threadsafe(
                        queue.put_nowait, ChatChunk(notice=notice)
                    )

            def done() -> None:
                loop.call_soon_threadsafe(queue.put_nowait, _DONE)

            task = asyncio.create_task(
                asyncio.to_thread(self._run_turn_thread, message, sink, done)
            )
            while True:
                item = await queue.get()
                if item is _DONE:
                    break
                yield item
            result = await task
            yield ChatChunk(text=_answer_of(result), is_complete=True)
        finally:
            if task is not None and not task.done():
                # The client went away mid-turn. The thread runs on; the
                # lock is released when it ends, not now.
                task.add_done_callback(self._release_after_abandoned_turn)
            else:
                self._turn_lock.release()

    def _release_after_abandoned_turn(self, task: asyncio.Task) -> None:
        if not task.cancelled() and task.exception() is not None:
            logger.info("abandoned chat turn ended in error: %s", task.exception())
        self._turn_lock.release()

    def _run_turn_thread(
        self,
        message: str,
        sink: Callable[[Any], None],
        done: Callable[[], None],
    ) -> Any:
        """The turn on its dedicated thread (see module docstring).

        Returns the entry flow's FlowResult; raises the turn's error.
        ``done`` is always called so the generator cannot hang.
        """
        from agent.mission_runner import run_mission_isolated

        try:
            effects = _ChatTeeEffects(self._effects_factory(), sink)
            outcome = run_mission_isolated(
                effects,
                mission_id=CHAT_MISSION_ID,
                entry_flow=_chat_entry(),
                max_cycles=1,
                flows_dir=self.flows_dir,
                prompts_dir=self.prompts_dir,
                entry_inputs={
                    "message": message,
                    "charter": self.charter,
                    "search_available": self.exa_key_present,
                },
            )
            if outcome.error is not None:
                raise ChatTurnFailed(
                    f"the turn crashed: {outcome.error}"
                ) from outcome.error
            if outcome.result is None:
                raise ChatTurnFailed(
                    outcome.park_message or "the turn ended without a result"
                )
            return outcome.result
        finally:
            done()


def _answer_of(result: Any) -> str:
    """The answer a finished turn published, or ChatTurnFailed naming why
    there is none: the model's own error when the flow recorded one."""
    context = dict(getattr(result, "context", {}) or {})
    answer = str((getattr(result, "returns", None) or {}).get("answer") or "").strip()
    if getattr(result, "status", "") == "success" and answer:
        return answer
    error = str(context.get("inference_error") or "").strip()
    raise ChatTurnFailed(
        f"The model did not answer: {error}"
        if error
        else "The model returned an empty answer."
    )


class _ChatTeeEffects:  # noqa: N801 — effects are named *Effects by convention
    """Wraps one turn's effects and tees StepStart trace events to the turn's
    notice sink.

    Delegates (rather than reimplements) so every other effect call is
    untouched; the only override is emit_trace, which defers to the wrapped
    instance's normal history/trace path and then forwards the notice.
    """

    def __init__(self, wrapped: Any, sink: Callable[[Any], None]):
        self.__dict__["_local"] = wrapped
        self.__dict__["_chat_sink"] = sink

    def __getattr__(self, name: str) -> Any:
        # Delegates every protocol method (read_file, run_inference,
        # mcp_connect, emit_trace's siblings, ...) to the wrapped instance.
        return getattr(self.__dict__["_local"], name)

    def __setattr__(self, name: str, value: Any) -> None:
        # Attribute writes land on the wrapped instance, where its own
        # methods will read them.
        setattr(self.__dict__["_local"], name, value)

    async def emit_trace(self, event: Any) -> None:
        await self.__dict__["_local"].emit_trace(event)
        if getattr(event, "event_type", "") == "step_start":
            try:
                self.__dict__["_chat_sink"](event)
            except Exception:  # noqa: BLE001 — telemetry never breaks a run
                logger.debug("chat notice tee failed", exc_info=True)


def allowed_origins(port: int) -> frozenset[str]:
    """The origins the page itself is served from."""
    return frozenset({f"http://127.0.0.1:{port}", f"http://localhost:{port}"})


class _SameOriginOnly:
    """ASGI middleware: refuse any request or WebSocket whose ``Origin``
    header names another site. Requests without one pass: curl, the page's
    own navigation, and the plain GET a chat.html opened from disk sends to
    see whether the server is up before it reopens itself from here (its
    other requests say ``Origin: null`` and are refused)."""

    def __init__(self, app: Any, allowed: Iterable[str]):
        self.app = app
        self.allowed = frozenset(allowed)

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] in ("http", "websocket"):
            origin = dict(scope.get("headers") or []).get(b"origin")
            if origin is not None and origin.decode("latin-1") not in self.allowed:
                logger.warning(
                    "refused a %s from origin %r (this server answers only "
                    "its own page; open it at %s)",
                    scope["type"],
                    origin.decode("latin-1"),
                    min(self.allowed),
                )
                if scope["type"] == "websocket":
                    await receive()  # websocket.connect
                    await send({"type": "websocket.close", "code": 4403})
                    return
                await send(
                    {
                        "type": "http.response.start",
                        "status": 403,
                        "headers": [(b"content-type", b"text/plain")],
                    }
                )
                await send({"type": "http.response.body", "body": b"foreign origin"})
                return
        await self.app(scope, receive, send)


def build_app(driver: ChatDriver, port: int = DEFAULT_CHAT_PORT) -> FastAPI:
    """The chat server app: the page at /, GraphQL (WS + HTTP) at /graphql."""

    @strawberry.type
    class Query:
        @strawberry.field
        def health(self) -> ChatHealth:
            return ChatHealth(
                status="ok",
                flow_set=CHAT_FLOW_SET,
                llmvp_endpoint=driver.llmvp_endpoint,
                exa_key_present=driver.exa_key_present,
            )

        @strawberry.field
        async def ask(self, message: str) -> AskResult:
            # The HTTP fallback path (the page asks here when the WS stream
            # drops twice): same turn, no streaming.
            text = ""
            async for chunk in driver.run_turn(message):
                if chunk.text:
                    text = chunk.text
            return AskResult(text=text)

    @strawberry.type
    class Subscription:
        @strawberry.subscription
        async def chat_turn(self, message: str) -> AsyncGenerator[ChatChunk, None]:
            async for chunk in driver.run_turn(message):
                yield chunk

    schema = strawberry.Schema(query=Query, subscription=Subscription)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        yield
        await driver.shutdown()

    app = FastAPI(
        title="Ouroboros Chat",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=_lifespan,
    )
    app.add_middleware(_SameOriginOnly, allowed=allowed_origins(port))

    router = GraphQLRouter(
        schema,
        path="/graphql",
        graphql_ide="apollo-sandbox",
        # No query by GET: a link must not be able to start a turn.
        allow_queries_via_get=False,
        subscription_protocols=[GRAPHQL_TRANSPORT_WS_PROTOCOL],
    )
    app.include_router(router)

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(os.path.join(paths.repo_root(), "chat.html"))

    # Exposed for tests (schema execution without a live server).
    app.state.chat_schema = schema
    app.state.chat_driver = driver

    return app
