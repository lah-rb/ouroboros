"""PersistenceManager — file-backed JSON read/write on .agent/ directory.

Handles mission state, event queue, flow artifacts, and generic key-value state.
All writes are atomic (temp file + rename). Event queue uses fcntl.flock for
safe concurrent access from CLI commands.

Directory structure:
    .agent/
    ├── mission.json        # current mission state
    ├── events.json         # pending event queue
    ├── config.json         # agent-level config / generic key-value
    ├── history/            # completed flow artifacts
    │   └── {timestamp}_{task_id}.json
    └── snapshots/          # context snapshot metadata (future)
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Optional

from agent.fsio import atomic_write_bytes, atomic_write_text

from agent.persistence.models import (
    Event,
    MissionState,
)

logger = logging.getLogger(__name__)

AGENT_DIR = ".agent"
MISSION_FILE = "mission.json"
# CRDT journal beside the JSON view: mission.loro is the Loro snapshot,
# mission.loro.stat records the (mtime_ns, size) of the mission.json the
# snapshot last materialized. mission.json stays the canonical READ path —
# external writers (ouroboros.py message/pause from another process) write
# it directly, and a stat mismatch tells us to re-bootstrap the doc from
# the view rather than trust a stale journal.
MISSION_DOC_FILE = "mission.loro"
MISSION_DOC_STAT_FILE = "mission.loro.stat"
EVENTS_FILE = "events.json"
CONFIG_FILE = "config.json"
# The worker pool's controllers keep their own records here: the balancer's
# cycle log and state (agent/scheduler/balancer.py) and the intake
# controller's last decision (agent/intake_control.py).
BALANCER_LOG_FILE = "balancer.jsonl"
BALANCER_STATE_FILE = "balancer_state.json"
INTAKE_STATE_FILE = "intake_state.json"
# Workspace-relative state locations the effects take (an effect's path is
# relative to the workspace): the provisioned environment record
# (pipeline_actions), the retired authored tests, and the tool outputs saved
# whole because they were too long to show (runtime, the session actions).
ENV_FILE = f"{AGENT_DIR}/env.json"
QUARANTINE_DIR = f"{AGENT_DIR}/quarantine"
OUTPUTS_DIR = f"{AGENT_DIR}/outputs"
# The cold floor under acceptance checks (agent/actions/cold_floor.py): the
# session's runtime files wait here, each at its own workspace path, while
# the checks run; a file an interrupted run left here whose place was taken
# in the meantime is kept beside it, under a stamp, never overwritten.
COLD_FLOOR_DIR = f"{AGENT_DIR}/cold_floor"
COLD_FLOOR_KEPT_DIR = f"{AGENT_DIR}/cold_floor_kept"


def output_path(name: str) -> str:
    """Workspace-relative path of the saved output file `name`."""
    return f"{OUTPUTS_DIR}/{name}"


def agent_dir_path(working_dir: str) -> str:
    """The mission's state directory inside ``working_dir`` (.agent)."""
    return os.path.join(working_dir, AGENT_DIR)


def workspace_before(working_dir: str) -> str:
    """MissionConfig.workspace_before for a mission about to be made in
    ``working_dir``: call it before anything is written there. A leftover .agent
    counts as occupied: whatever left it may have left more. "" (not recorded)
    where the directory cannot be read."""
    try:
        return "occupied" if os.listdir(working_dir) else "empty"
    except OSError:
        return ""


def mission_path(working_dir: str) -> str:
    """The mission's canonical state file (.agent/mission.json)."""
    return os.path.join(working_dir, AGENT_DIR, MISSION_FILE)


class PersistenceError(Exception):
    """Raised when a persistence operation fails."""

    pass


class PersistenceManager:
    """File-backed persistence for mission state and events.

    All paths are relative to a working directory. The .agent/ directory
    is created within that working directory.

    Args:
        working_directory: The mission's working directory.
    """

    def __init__(self, working_directory: str) -> None:
        self._working_dir = os.path.realpath(working_directory)
        self._agent_dir = agent_dir_path(self._working_dir)
        # load_mission parse cache: ((mtime_ns, size), MissionState).
        self._mission_cache: tuple[tuple[int, int], MissionState] | None = None
        # In-memory CRDT doc handle (persistence/mission_doc.py); rebuilt
        # lazily and re-bootstrapped whenever mission.json changed under us.
        # _doc_synced_stat is the view stat THIS handle was last synced to —
        # distinct from the on-disk sidecar, which vouches only for the
        # snapshot file (another process can journal a save, making the
        # sidecar current while our in-memory doc is stale).
        self._mission_doc = None
        self._doc_synced_stat: list | None = None

    @property
    def agent_dir(self) -> str:
        """The full path to the .agent/ directory."""
        return self._agent_dir

    @property
    def working_directory(self) -> str:
        return self._working_dir

    # ── Initialization ────────────────────────────────────────────

    def init_agent_dir(self) -> None:
        """Create the .agent/ directory if it doesn't exist."""
        os.makedirs(self._agent_dir, exist_ok=True)
        logger.debug("Initialized agent directory at %s", self._agent_dir)

    # ── Atomic Write ──────────────────────────────────────────────

    @staticmethod
    def _atomic_write(path: str, data: str) -> None:
        """Write data to a file atomically (agent/fsio.py), owner-only
        (0600): a crash mid-write leaves the previous valid file intact."""
        atomic_write_text(path, data, mode=0o600)

    def _file_path(self, filename: str) -> str:
        """Get full path to a file in .agent/."""
        return os.path.join(self._agent_dir, filename)

    # ── Mission State ─────────────────────────────────────────────

    def load_mission(self) -> MissionState | None:
        """Load mission state from .agent/mission.json.

        Returns:
            MissionState if the file exists, None otherwise.

        Raises:
            PersistenceError: If the file exists but can't be parsed.
        """
        path = self._file_path(MISSION_FILE)
        if not os.path.isfile(path):
            return None

        # Parse cache, validated by stat: load_mission runs several times
        # per cycle (projections, push_note, attach/save bookkeeping) and
        # re-parsing a multi-MB Pydantic graph each time was the agent
        # process's dominant allocator churn (memory audit). (mtime_ns,
        # size) match -> serve the cached OBJECT — the same shared-mutable
        # semantics actions already have within a cycle via context. An
        # external writer (ouroboros.py message/pause/reopen while a run
        # is live) changes mtime -> miss -> fresh parse.
        try:
            st = os.stat(path)
            key = (st.st_mtime_ns, st.st_size)
        except OSError:
            key = None
        if key is not None and self._mission_cache is not None:
            cached_key, cached_state = self._mission_cache
            if cached_key == key:
                return cached_state

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            # Schema is unstable during development — no version gating.
            # Pydantic defaults handle missing fields gracefully.
            state = MissionState.model_validate(data)
            self._rebind_working_directory(state)
            if key is not None:
                self._mission_cache = (key, state)
            return state
        except Exception as e:
            raise PersistenceError(f"Failed to load mission: {e}") from e

    def _rebind_working_directory(self, state: MissionState) -> None:
        """Point config.working_directory at where the mission ACTUALLY lives.

        The stored path is a memory of the machine that wrote it; this
        manager's own directory is the one the file was just read from, so
        the latter is authoritative and the former is at best a duplicate.

        A corpus carried between machines makes them disagree. Nothing
        crashes when they do: effects resolve their own paths and every
        read/write through this class keeps working, so the mission runs,
        acquires, plans and reports fine. The damage is confined to the
        actions that build an ABSOLUTE path out of the stored string and
        hand it to a subprocess — they address a directory that does not
        exist on this machine.

        Live cost of learning that: a spectra mission moved from macOS to
        Linux kept `/Users/lah-rb/corpora/...`, and the OCR lane dispatched
        99 papers' worth of extraction at paths with no files behind them.
        Every one crashed, emitted no report line, and was booked
        `extract_failed` — a data-loss event dressed as 99 quality failures.
        The stale path was invisible in every status view.
        """
        cfg = getattr(state, "config", None)
        stored = getattr(cfg, "working_directory", "") if cfg else ""
        if not stored or os.path.realpath(stored) == self._working_dir:
            return
        logger.warning(
            "Mission working_directory %r does not match the directory it was "
            "loaded from; rebinding to %r",
            stored,
            self._working_dir,
        )
        cfg.working_directory = self._working_dir

    def save_mission(self, state: MissionState) -> bool:
        """Save mission state to .agent/mission.json atomically.

        Updates the updated_at timestamp before saving.

        Returns:
            True on success.
        """
        state.updated_at = datetime.now(timezone.utc).isoformat()
        path = self._file_path(MISSION_FILE)

        try:
            self._atomic_write(path, state.model_dump_json(indent=2))
            # Refresh the parse cache with the object just persisted —
            # the very next load_mission serves it without a re-parse.
            try:
                st = os.stat(path)
                self._mission_cache = ((st.st_mtime_ns, st.st_size), state)
            except OSError:
                self._mission_cache = None
            # Journal the owner write into the CRDT doc (delta-encoded via
            # replace_from — unchanged fields emit no ops). Best-effort: the
            # JSON view is already durable, and a journal failure must not
            # fail a save.
            self._journal_owner_write(state)
            logger.debug("Saved mission state: %s", state.id)
            return True
        except Exception as e:
            logger.error("Failed to save mission: %s", e)
            return False

    # ── CRDT doc journal ──────────────────────────────────────────

    def _doc_paths(self) -> tuple[str, str]:
        return (
            self._file_path(MISSION_DOC_FILE),
            self._file_path(MISSION_DOC_STAT_FILE),
        )

    def _view_stat(self) -> list | None:
        try:
            st = os.stat(self._file_path(MISSION_FILE))
            return [st.st_mtime_ns, st.st_size]
        except OSError:
            return None

    def _doc_in_sync(self) -> bool:
        """True when mission.loro was materialized from the CURRENT
        mission.json — i.e., no external writer touched the view since."""
        _, stat_path = self._doc_paths()
        try:
            with open(stat_path, "r", encoding="utf-8") as f:
                recorded = json.load(f)
        except (OSError, ValueError):
            return False
        return recorded == self._view_stat()

    def _get_doc(self, state: MissionState):
        """The mission's CRDT doc, loaded from mission.loro when it is in
        sync with the view, else re-bootstrapped from ``state``. Returns
        None when the loro engine is unavailable (callers degrade)."""
        try:
            from agent.persistence.mission_doc import LoroMissionDoc
        except Exception as e:  # engine import failure — degrade loudly once
            logger.warning("mission doc engine unavailable: %s", e)
            return None
        doc_path, _ = self._doc_paths()
        view_stat = self._view_stat()
        if (
            self._mission_doc is not None
            and self._doc_synced_stat is not None
            and self._doc_synced_stat == view_stat
        ):
            return self._mission_doc
        if os.path.isfile(doc_path) and self._doc_in_sync():
            try:
                with open(doc_path, "rb") as f:
                    self._mission_doc = LoroMissionDoc.from_snapshot(f.read())
                self._doc_synced_stat = view_stat
                return self._mission_doc
            except Exception as e:
                logger.warning(
                    "mission.loro unreadable (%s) — re-bootstrapping from view", e
                )
        try:
            doc = LoroMissionDoc.bootstrap(state)
        except ImportError as e:  # the engine is imported lazily, by the doc
            logger.warning("mission doc engine unavailable: %s", e)
            return None
        self._mission_doc = doc
        self._doc_synced_stat = view_stat
        return self._mission_doc

    def _persist_doc(self, doc) -> None:
        """Snapshot + stat sidecar, atomically. Called AFTER the JSON view
        write so the recorded stat is the view this snapshot matches."""
        doc_path, stat_path = self._doc_paths()
        self._atomic_write_bytes(doc_path, doc.export_snapshot())
        self._atomic_write(stat_path, json.dumps(self._view_stat()))
        self._doc_synced_stat = self._view_stat()

    def _journal_owner_write(self, state: MissionState) -> None:
        try:
            doc = self._get_doc(state)
            if doc is None:
                return
            doc.replace_from(state)
            self._persist_doc(doc)
        except Exception as e:  # never fail a save over the journal
            logger.warning("mission doc journal failed (owner write): %s", e)

    @staticmethod
    def _atomic_write_bytes(path: str, data: bytes) -> None:
        atomic_write_bytes(path, data, mode=0o600)

    def apply_ops(self, ops: list) -> MissionState | None:
        """Apply typed MissionOps (see models.MissionOp) — the migrated
        alternative to load-mutate-save. Applies to the CRDT doc, then
        materializes the JSON view from it; falls back to interpreting the
        ops directly on the pydantic object if the engine is unavailable,
        so a binding failure degrades to today's semantics instead of
        blocking the mission. Returns the resulting state (None = no
        mission)."""
        state = self.load_mission()
        if state is None:
            logger.warning("apply_ops with no mission — dropped %d op(s)", len(ops))
            return None
        from agent.persistence.models import FieldSetOp

        ops = list(ops) + [
            FieldSetOp(key="updated_at", value=datetime.now(timezone.utc).isoformat())
        ]
        doc = self._get_doc(state)
        if doc is not None:
            try:
                doc.apply(ops)
                view = doc.to_mission_state()
                self._rebind_working_directory(view)
                self._atomic_write(
                    self._file_path(MISSION_FILE), view.model_dump_json(indent=2)
                )
                try:
                    st = os.stat(self._file_path(MISSION_FILE))
                    self._mission_cache = ((st.st_mtime_ns, st.st_size), view)
                except OSError:
                    self._mission_cache = None
                self._persist_doc(doc)
                return view
            except Exception as e:
                logger.warning(
                    "mission doc apply failed (%s) — falling back to direct "
                    "interpretation",
                    e,
                )
                # ROLL BACK: the document took the ops in memory. Kept, a
                # refused op failed every later apply_ops of this process in
                # the document; dropped, the next _get_doc reads mission.loro
                # (or the view) again.
                self._mission_doc = None
                self._doc_synced_stat = None
        self._apply_ops_direct(state, ops)
        self.save_mission(state)
        return state

    @staticmethod
    def _apply_ops_direct(state: MissionState, ops: list) -> None:
        """Pure-pydantic op interpretation — the engine-down fallback.
        Must agree with LoroMissionDoc.apply semantics: the same ops are
        skipped (mission_doc.op_skip_reason), and a value is validated into
        its field as the document's view validates it (a value the field
        refuses raises, as the view does)."""
        from agent.persistence.mission_doc import op_skip_reason
        from agent.persistence.models import (
            DispatchRecord,
            NoteRecord,
            WarningRecord,
            WorkspaceLedgerEntry,
        )

        _entry_types = {
            "note_append": ("notes", NoteRecord),
            "dispatch_append": ("dispatch_history", DispatchRecord),
            "ledger_append": ("workspace_ledger", WorkspaceLedgerEntry),
            "warning_append": ("pending_warnings", WarningRecord),
        }

        def assign(obj, name: str, value) -> None:
            type(obj).__pydantic_validator__.validate_assignment(obj, name, value)

        for op in ops:
            kind = op.op
            why = op_skip_reason(op)
            if why:
                logger.warning("%s skipped", why)
                continue
            if kind in _entry_types:
                field, model = _entry_types[kind]
                getattr(state, field).append(model.model_validate(op.entry))
            elif kind == "counter_inc":
                setattr(state, op.field, int(getattr(state, op.field, 0)) + op.n)
            elif kind == "mission_status":
                assign(state, "status", op.status)
            elif kind == "field_set":
                assign(state, op.key, op.value)
            elif kind == "plan_replace":
                assign(state, op.section, op.value)

    def mission_exists(self) -> bool:
        """Check if a mission.json file exists."""
        return os.path.isfile(self._file_path(MISSION_FILE))

    # ── Event Queue ───────────────────────────────────────────────

    def _lock_events_file(self, fd: int, exclusive: bool = True) -> None:
        """Acquire a lock on the events file descriptor."""
        mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        fcntl.flock(fd, mode)

    def _unlock_events_file(self, fd: int) -> None:
        """Release the lock on the events file descriptor."""
        fcntl.flock(fd, fcntl.LOCK_UN)

    def read_events(self) -> list[Event]:
        """Read all pending events from .agent/events.json.

        Returns:
            List of Event objects (empty if file doesn't exist).
        """
        path = self._file_path(EVENTS_FILE)
        if not os.path.isfile(path):
            return []

        try:
            with open(path, "r", encoding="utf-8") as f:
                self._lock_events_file(f.fileno(), exclusive=False)
                try:
                    data = json.load(f)
                finally:
                    self._unlock_events_file(f.fileno())

            events_data = data.get("events", [])
            # Per event: one this process cannot read (a newer type) is
            # skipped and named, never allowed to hide the rest of the queue
            # -- a pause behind it must still be seen.
            out = []
            for e in events_data:
                try:
                    out.append(Event.model_validate(e))
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "event skipped (unreadable here): %s", str(exc)[:160]
                    )
            return out
        except json.JSONDecodeError:
            logger.warning("Corrupt events.json — returning empty list")
            return []
        except Exception as e:
            logger.error("Failed to read events: %s", e)
            return []

    def push_event(self, event: Event) -> bool:
        """Append an event to .agent/events.json with file locking.

        Creates the file if it doesn't exist. Uses fcntl.flock for
        safe concurrent access from CLI commands.

        Returns:
            True on success.
        """
        path = self._file_path(EVENTS_FILE)
        os.makedirs(os.path.dirname(path), exist_ok=True)

        try:
            # Open or create the file
            fd = os.open(path, os.O_RDWR | os.O_CREAT)
            with os.fdopen(fd, "r+", encoding="utf-8") as f:
                self._lock_events_file(f.fileno(), exclusive=True)
                try:
                    # Read existing events
                    content = f.read()
                    if content.strip():
                        data = json.loads(content)
                    else:
                        data = {"events": [], "schema_version": 1}

                    # Append new event
                    data["events"].append(event.model_dump())

                    # SERIALIZE BEFORE TRUNCATING. The destructive step must
                    # be unreachable if encoding fails: the old order was
                    # seek/truncate/json.dump, so a non-serializable event
                    # emptied the entire events history and handed the caller
                    # a `False` it may well ignore. json.dumps raising here
                    # leaves the file byte-for-byte intact.
                    payload = json.dumps(data, indent=2)
                    f.seek(0)
                    f.truncate()
                    f.write(payload)
                finally:
                    self._unlock_events_file(f.fileno())

            logger.debug("Pushed event: %s (%s)", event.type, event.id)
            return True
        except Exception as e:
            logger.error("Failed to push event: %s", e)
            return False

    def _drop_events_where(self, drop, what: str) -> Optional[int]:
        """Remove the queued events for which ``drop(event_dict)`` is true,
        keeping the rest.

        Under the same exclusive flock as push_event, and serialized before
        the truncate, so a failure leaves the queue intact and an event
        pushed meanwhile is never lost. Returns how many were dropped (0
        when there is no queue), or None on failure.
        """
        path = self._file_path(EVENTS_FILE)
        if not os.path.isfile(path):
            return 0
        try:
            with open(path, "r+", encoding="utf-8") as f:
                self._lock_events_file(f.fileno(), exclusive=True)
                try:
                    content = f.read()
                    if not content.strip():
                        return 0
                    data = json.loads(content)
                    events = data.get("events", [])
                    kept = [e for e in events if not drop(e)]
                    dropped = len(events) - len(kept)
                    if dropped:
                        data["events"] = kept
                        payload = json.dumps(data, indent=2)
                        f.seek(0)
                        f.truncate()
                        f.write(payload)
                finally:
                    self._unlock_events_file(f.fileno())
            if dropped:
                logger.debug("Dropped %d queued event(s) (%s)", dropped, what)
            return dropped
        except Exception as e:
            logger.error("Failed to drop events: %s", e)
            return None

    def drop_events(self, types: set[str]) -> Optional[int]:
        """Remove the queued events of the given types, keeping the rest."""
        return self._drop_events_where(lambda e: e.get("type") in types, str(types))

    def drop_events_by_id(self, ids: set[str]) -> Optional[int]:
        """Remove the queued events with the given ids (the ones a reader
        has processed), keeping every other event, including any pushed
        after the read."""
        ids = set(ids)
        return self._drop_events_where(lambda e: e.get("id") in ids, "processed")

    # ── Generic Key-Value State ───────────────────────────────────

    def read_state(self, key: str) -> Any:
        """Read a value from .agent/config.json by key.

        Returns:
            The value, or None if the key doesn't exist.
        """
        path = self._file_path(CONFIG_FILE)
        if not os.path.isfile(path):
            return None

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data.get(key)
        except Exception as e:
            logger.error("Failed to read state key %r: %s", key, e)
            return None

    def write_state(self, key: str, value: Any) -> bool:
        """Write a key-value pair to .agent/config.json.

        Returns:
            True on success.
        """
        path = self._file_path(CONFIG_FILE)

        try:
            if os.path.isfile(path):
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            else:
                data = {}

            data[key] = value
            self._atomic_write(path, json.dumps(data, indent=2))
            return True
        except Exception as e:
            logger.error("Failed to write state key %r: %s", key, e)
            return False
