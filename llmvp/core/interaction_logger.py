#!/usr/bin/env python3
"""
Interaction Logger — the interaction log and the raw-output capture.

Writes two log streams under ``logging.directory``:
  1. interactions.jsonl — prompt/response pairs (with extra diagnostics)
  2. captured_raw.jsonl — raw model output, one JSON object a line, for
     annotating FSM regression examples

WHO ASKED. A line of the first whose caller said which mission it is for begins
with that mission's id and the turn's, before everything else (line_head): so
`ouroboros.py mission clean` finds a mission's lines without reading them, and
takes those (agent/cleanup/holders.py, 2026-12-25, which loads this file by path:
nothing of LLMVP's is imported at its top). The capture names no mission: it is
specimens collected on purpose, which a reviewer edits.

The capture is written by ``--log-training`` (every raw response while
serving, through log_raw_generation) and by ``llmvp.py --collect-training``
(a prompt suite run against a server's rawCompletion); both build their
entries with capture_entry. Entries carry no ***[C]***/***[T]***
annotation fences: a reviewer adds them and copies annotated entries to
knowledge/crf/curated.json, the annotated corpus.
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from inference.token_record import AskedBy

log = logging.getLogger("llm-mvp")

# ── Module state ──────────────────────────────────────────────────────

_training_log_mode: bool = False
_model_family: str = ""
_model_name: str = ""
_infield_counter: int = 0

#: The interaction log, under logging.directory.
INTERACTIONS_FILE = "interactions.jsonl"

#: What a line that names a mission begins with, whichever it is.
ANY_HEAD = b'{"mission_id": '


def line_head(mission_id: str) -> bytes:
    """What every line of ``mission_id`` begins with, and no other line: a
    newline inside a prompt is escaped, so no text can begin one."""
    head = json.dumps({"mission_id": mission_id}, ensure_ascii=False)
    return head[:-1].encode() + b", "


#: The capture file, under logging.directory.
CAPTURE_FILE = "captured_raw.jsonl"


def enable_training_log_mode(model_family: str, model_name: str) -> None:
    """Enable infield training capture during live serving.

    Called once at startup when --log-training is active. Every raw model
    response is then appended to captured_raw.jsonl for later review.
    """
    global _training_log_mode, _model_family, _model_name
    _training_log_mode = True
    _model_family = model_family
    _model_name = model_name
    log.info(
        "📊 Training log mode enabled: family=%s, model=%s — "
        "raw responses will be captured to %s",
        model_family,
        model_name,
        CAPTURE_FILE,
    )


# ── Standard interaction logging ──────────────────────────────────────


def _ensure_directory(path: Path) -> None:
    """Ensure the log directory exists."""
    path.mkdir(parents=True, exist_ok=True)


def log_interaction(
    prompt: str,
    response: str,
    mode: str,
    extra: dict | None = None,
    *,
    asked_by: "AskedBy | None" = None,
) -> None:
    """
    Append an interaction record to the standard JSONL log.

    Args:
        prompt: User prompt text
        response: Model response text (post-stripping)
        mode: "stream", "non-stream", or "session:..." for session turns
        extra: Optional diagnostic metadata merged into the log entry
        asked_by: Whose request it is, as the caller said (module doc)
    """
    from core.config import get_config

    config = get_config()
    if not config.logging.enabled:
        return

    try:
        directory = config.logging.directory
        _ensure_directory(directory)

        who = (
            {"mission_id": asked_by.mission_id, "turn_id": asked_by.turn_id}
            if asked_by is not None and asked_by.mission_id
            else {}
        )
        record = {
            **who,  # first: line_head
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "prompt": prompt,
            "response": response,
            "mode": mode,
        }
        if extra:
            record.update(extra)

        log_path = directory / INTERACTIONS_FILE
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as exc:
        log.warning(f"⚠️ Failed to log interaction: {exc}")


# ── Raw-output capture ────────────────────────────────────────────────


def capture_entry(
    raw: str,
    *,
    family: str,
    model: str,
    method: str,
    source: str,
    tokens: int = 0,
    stop: str = "",
    prompt_excerpt: str = "",
    notes: str = "NEEDS_ANNOTATION",
) -> dict:
    """One captured_raw.jsonl entry: the raw output (no annotation fences)
    and where it came from. ``family`` is the model's format family
    (config.model.family), the name the FSM and the annotated corpus use."""
    return {
        "family": family,
        "source": source,
        "notes": notes,
        "model": model,
        "method": method,
        "tokens": tokens,
        "stop": stop,
        "prompt_excerpt": prompt_excerpt,
        "raw": raw,
    }


def append_capture(entry: dict, path: Path) -> None:
    """Append one entry to the capture file, one JSON object a line (append
    only: a long capture run never rereads the file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def log_raw_generation(
    raw_text: str,
    stop_reason: str = "",
    tokens_generated: int = 0,
    prompt_text: str = "",
) -> None:
    """Capture a raw model output (before any delimiter stripping) to
    ``logs/captured_raw.jsonl`` while --log-training is active; a no-op
    otherwise. Entries are numbered infield-0001, infield-0002, ..."""
    if not _training_log_mode:
        return

    global _infield_counter

    try:
        from core.config import get_config

        capture_path = get_config().logging.directory / CAPTURE_FILE
        _infield_counter += 1
        source = f"infield-{_infield_counter:04d}"
        # The prompt's ends, for review context.
        excerpt = prompt_text
        if len(excerpt) > 200:
            excerpt = excerpt[:100] + " ... " + excerpt[-100:]
        append_capture(
            capture_entry(
                raw_text,
                family=_model_family,
                model=_model_name,
                method="log-training",
                source=source,
                tokens=tokens_generated,
                stop=stop_reason,
                prompt_excerpt=excerpt,
            ),
            capture_path,
        )
        log.debug(
            "📊 Captured %s: %d chars raw, %d tokens → %s",
            source,
            len(raw_text),
            tokens_generated,
            capture_path,
        )
    except Exception as exc:
        log.warning("⚠️ Failed to capture raw generation: %s", exc)
