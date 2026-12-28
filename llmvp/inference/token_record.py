"""The token record: what the model thought at every position it wrote (the operator, 2026-12-25: "Go, build the top
20 record with token ids").

``generation.token_record`` is on by default ("default on like the other history tracking measures", the operator the
same day); false turns it off. The batched engine then keeps one record a generation: for every token it samples, the
TOP_K most likely tokens AS THE MODEL GAVE THEM (the row's logits before the grammar and every sampler stage:
temperature 1, whole vocabulary), and for the turn, the exact token ids the model was fed and wrote. So afterwards the
odds the served model (its routing lean, its split and all) gave a token can be read, not measured again from
re-tokenized text. This module is the ONE writer and reader of the layout: the engine writes through
``TokenRecordStore``, and the agent loads this file by path to read (agent/paths.py ``llmvp_lib``), so it imports
nothing but the standard library and numpy.

THE FILE. One a generation, ``<logging.directory>/token_records/<YYYYMMDD>/<HHMMSS>-<stream id>.npz`` (UTC), mode 0600:
it holds the prompt. An uncompressed numpy ``.npz`` (``np.load``, no pickle) of

  header        uint8     UTF-8 JSON, below
  prompt_ids    int32[P]  every token the model held or was fed before the first written one, in order. The first
                          header.prompt.cached of them were in the seat's cache already (its pinned head, the first
                          header.prompt.head of them; then a session's earlier turns); the rest this request prefilled
  rows          R rows of ``row_dtype``, one a sampled token in order, the end-of-generation token included:
                  token            int32       the token written
                  rank             uint32      1 + how many tokens the model held more likely, over the whole
                                               vocabulary (tied tokens share a rank; above TOP_K: not in top_ids)
                  logprob          float32     its log-probability, whatever its rank
                  normaliser       float32     log-sum-exp of the row's logits: logit = logprob + normaliser
                  top_ids          int32[20]   the most likely tokens, likeliest first, ties by the lower id
                  top_logprobs     float32[20]
                  always_logprobs  float32[A]  of header.always, in its order; NaN where that entry has no id
                188 bytes a row with the three entries of ``FormatRenderer.always_recorded``
  piece_ids     int32[N]  every distinct id above, sorted,
  piece_ends    int64[N]  where its bytes end in
  piece_bytes   uint8     the ids' texts (special tokens rendered), one after another: no tokenizer is needed to read

The header: ``layout`` (LAYOUT), ``created``, ``request_id``, ``stream_id``, ``model`` (what was served), ``n_vocab``,
``top_k``, ``always`` ([{name, text, id, ids, why}], below), ``prompt`` ({tokens, cached, head}), ``max_tokens``, ``sampler`` (the
request's chain: batched_engine.sampling_settings), ``lean`` and ``cached_leans`` (below), ``asked_by``, ``generated`` and ``end`` ({reason, error,
by_end_token}).

THE ALWAYS-RECORDED TEXTS (``header.always``) are the format's: what ends the turn, what ends the reasoning, and the code
fence. ``ids`` is the text's tokens in this vocabulary and ``id`` the first of them, whose probability every row holds.
Of a text of ONE token that is the text's own probability. Of a GROUP (2026-12-28, layout 2; until then it was not
recorded) it is the probability that the group's first token comes next: at least the group's, since the others must
follow it, and it says so only where nothing else begins with that token. Kimi K3.1's end of reasoning is
<|close|>think<|sep|>, and <|close|> also begins the close of its answer and of its message: inside the reasoning it can
only be the end of the reasoning, and after it the number is about another close. Nothing more is decoded for a group:
where one was written its tokens stand in consecutive rows (``TokenRecord.written`` finds them), each with its own
probability, and their product is what the model gave the whole there.

THE ROUTING LEAN (2026-12-25; core/routing_lean.py). A request of a streamed model states its own, so the header says it a
generation: ``lean``, the one every row was written at and the prefilled prompt read at (a number of logits, or
"resident"), and ``cached_leans``, the ones the cached cells before it were written at ([{tokens, lean}], in order, their
tokens adding up to header.prompt.cached; a lean of null: not known). Both null for a model that is not streamed.
``model.moe_stream_lean`` is the config's, what a request takes that states none.

WHO ASKED. ``asked_by`` is the caller's AskedBy (the agent's mission, turn and step) or null. Each day's folder has an
``index.jsonl``, a line a file in the order written (``read_index``: path, sha256, bytes, tokens, request_id,
mission_id, turn_id, end), so a mission's files are found without opening them and without the agent's history.

NOT RECORDED. A request without a record writes no file. NoRecord says why, in the reply (``noTokenRecord``) and as a
count by reason in health. An image's rows are embeddings: they have no token id, so a prompt that holds one cannot be
told, and its request is not recorded.

NOTHING REMOVES A RECORD but the operator's own command, at a mission's clean-up: `ouroboros.py mission clean`, on
the serving host (agent/cleanup/). The server never does (the operator, 2026-12-25: "deleted
alongside and mission clean up, not reaped in anyway").

THE COUNT. ``generated`` is the reply's generated token count, and it equals the rows, less the end-of-generation
token's own row when ``end.by_end_token`` (the reply does not count that token). ``TokenRecordStore.close`` holds the
two against each other: a record that would skip a token is an error and is NOT written.

THE WRITER'S THREAD. The decode thread waits for no arithmetic: ``TokenRecorder.add`` copies the row's logits (the
context's own are the next decode's a moment later) into one of BUFFERS buffers and queues it. One thread a store does
the rest in the order it was queued: a token's row, and at a generation's end its file and THEN the release of its
reply (``close``'s ``then``), so whoever has the reply can read the file. With every buffer waiting, the decode thread
waits for one: the record never falls behind without bound. Measured 2026-12-25 on one efficiency core, 152,576 tokens
of vocabulary: 0.05 ms a token on the decode thread (0.70 when it did the arithmetic itself) and 0.55 on the writer's.

THE AS-SAMPLED PROBABILITY can be worked out from a row and ``header.sampler`` where the chain keeps no token outside
the row's TOP_K (a top_k of at most 20, or a top_p / min_p that cuts inside them) and no grammar or ban acted.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import queue
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

log = logging.getLogger("llm-mvp")

LAYOUT = "llmvp-token-record/2"
#: Written until 2026-12-28 and read for good, as records are kept for good: header.always without ``ids``.
LAYOUT_1 = "llmvp-token-record/1"
TOP_K = 20
#: The sidecars' folder under the server's logging.directory.
DIRECTORY = "token_records"
#: Each day's list of the files beside it.
INDEX = "index.jsonl"
#: Rows that may wait for the writer: a decode step of 64 streams (39 MB at 152,576 tokens of vocabulary, allocated as
#: they are first needed).
BUFFERS = 64
#: Seconds the decode thread waits for a buffer before it gives a record up: the writer is dead or its disk is.
BUFFER_WAIT_S = 30.0
#: The requests whose references this process keeps for ``records_of``.
INDEXED_REQUESTS = 4096


class TokenRecordError(RuntimeError):
    """A record that cannot be written as what it claims to be, or a file that is not the record asked for."""


class NoRecord(Enum):
    """Why a reply has no token record."""

    OFF = "off"  # generation.token_record: false
    IMAGE = "image"  # an image in the prompt: its rows have no token id
    FAILED = "failed"  # it could not be written: an ERROR in the server's log
    # a tool reply: each round has a record of its own (records_of)
    SEVERAL_GENERATIONS = "several generations"
    REMOTE = "remote"  # a remote provider answered


@dataclass(frozen=True)
class AskedBy:
    """Whose generation it is, as the caller says: attribution alone, nothing decides on it. ``turn_id`` is the
    history row's (agent/history/store.py), minted by the agent before the call."""

    mission_id: str = ""
    turn_id: str = ""
    cycle: int = 0
    flow: str = ""
    step: str = ""


def row_dtype(n_always: int) -> np.dtype:
    """One token's row (module doc), packed."""
    return np.dtype(
        [
            ("token", "<i4"),
            ("rank", "<u4"),
            ("logprob", "<f4"),
            ("normaliser", "<f4"),
            ("top_ids", "<i4", (TOP_K,)),
            ("top_logprobs", "<f4", (TOP_K,)),
            ("always_logprobs", "<f4", (n_always,)),
        ]
    )


@dataclass(frozen=True)
class TokenRecordRef:
    """What a reply carries: the sidecar's path ON THE SERVING HOST (reading it needs to be there), its sha256, and the
    generated tokens it holds, which is the reply's own count."""

    path: str
    sha256: str
    tokens: int

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Always:
    """A text whose first token (``id``) is recorded at every position whatever its rank; ``ids`` is all of it (module
    doc, THE ALWAYS-RECORDED TEXTS). ``id`` None: the format has no such text. ``why`` says what is not plain.
    """

    name: str
    text: str
    id: Optional[int]
    why: str = ""
    ids: Tuple[int, ...] = ()

    def __post_init__(self):
        if self.id is not None and not self.ids:
            object.__setattr__(self, "ids", (self.id,))


def resolve_always(
    texts: Dict[str, str], tokenize: Callable[[str], Sequence[int]]
) -> List[Always]:
    """The always-recorded tokens of a format (``FormatRenderer.always_recorded``) in this vocabulary. ``tokenize``
    parses special tokens."""
    out = []
    for name, text in texts.items():
        ids = list(tokenize(text)) if text else []
        if ids:
            why = f"the first of {len(ids)} tokens" if len(ids) > 1 else ""
            out.append(Always(name, text, int(ids[0]), why, tuple(map(int, ids))))
        else:
            out.append(Always(name, text, None, "the format has none"))
    return out


# {request id: the references written for it, in order}, the oldest request forgotten first. The process's: a request's
# id does not say which model's store kept it.
_index: "OrderedDict[str, List[TokenRecordRef]]" = OrderedDict()
_index_lock = threading.Lock()


def records_of(request_id: str) -> List[TokenRecordRef]:
    """The records written for a request since this process began, in order: one a generation, so several for a reply
    made of several (a tool reply's rounds, a session's turns under the session's id). What asks for a record that no
    reply carried: a cancelled request's, a tool reply's."""
    with _index_lock:
        return list(_index.get(request_id, ()))


def _index_record(request_id: str, ref: TokenRecordRef) -> None:
    with _index_lock:
        _index.setdefault(request_id, []).append(ref)
        _index.move_to_end(request_id)
        while len(_index) > INDEXED_REQUESTS:
            _index.popitem(last=False)


#: The rows a vocabulary is folded into for the selection (top_of).
_FOLD = 64


def top_of(logits: np.ndarray, mask: np.ndarray) -> tuple:
    """(the TOP_K most likely ids, their logits, the log-sum-exp) of one row: likeliest first, ties by the lower id.
    ``logits`` is the caller's own copy and is USED UP; ``mask`` (bool, the row's size) is scratch.

    The selection sorts no vocabulary. Folded into _FOLD rows, the vocabulary has one maximum a column, and the
    TOP_K-th largest of those is reached by at least TOP_K logits: all of the top is at or above it, and little else
    is (0.03 ms, where a partition of the whole row takes 0.16)."""
    columns = logits.shape[0] // _FOLD
    if columns >= TOP_K:
        bounds = logits[: columns * _FOLD].reshape(_FOLD, columns).max(axis=0)
    else:
        bounds = logits
    at = bounds.shape[0] - TOP_K
    threshold = np.partition(bounds, at)[at]
    ids = np.flatnonzero(np.greater_equal(logits, threshold, out=mask))
    ids = ids[np.lexsort((ids, -logits[ids]))[:TOP_K]]
    values = logits[ids]
    peak = values[0]
    np.subtract(logits, peak, out=logits)
    np.exp(logits, out=logits)
    return ids, values, float(peak) + float(np.log(logits.sum(dtype=np.float64)))


class TokenRecorder:
    """One generation's record as it grows. ``add`` never raises into the decode loop, which would fail every stream
    of the batch: what went wrong is kept (``broken``), and closing refuses the record. ``ref`` is set on the writer's
    thread once the file is there, before the reply is released; ``none`` says why there is no ``ref`` if none comes.
    """

    def __init__(self, store: "TokenRecordStore", header: dict, prompt_ids: np.ndarray):
        self.header = header
        self.prompt_ids = prompt_ids
        self.broken: Optional[str] = None
        self.ref: Optional[TokenRecordRef] = None
        self.none = NoRecord.FAILED
        self.n_vocab = 0
        self.n = 0
        self._store = store
        self._rows = np.empty(256, store.dtype)

    def add(self, logits: np.ndarray, token: int) -> None:
        """The token just sampled from this row's logits (the context's own, not the sampler's copy): they are copied
        and queued (DECODE THREAD)."""
        if self.broken is not None:
            return
        try:
            self._store.queue_row(self, logits, int(token))
        except Exception as exc:  # noqa: BLE001 — see the class doc
            self.fail(f"{type(exc).__name__}: {exc}")

    def fail(self, why: str) -> None:
        self.broken = self.broken or why

    def write_row(self, logits: np.ndarray, token: int, mask: np.ndarray) -> None:
        """One token's row (writer's thread). ``logits``, this row's copy, is used up."""
        store = self._store
        self.n_vocab = logits.shape[0]
        written, always = logits[token], logits[store.always_ids]
        rank = 1 + np.count_nonzero(np.greater(logits, written, out=mask))
        ids, values, normaliser = top_of(logits, mask)
        if not np.isfinite(normaliser):
            raise TokenRecordError(f"the logits' normaliser is {normaliser}")
        if self.n == len(self._rows):
            grown = np.empty(2 * self.n, store.dtype)
            grown[: self.n] = self._rows
            self._rows = grown
        row = self._rows[self.n]
        row["token"] = token
        row["rank"] = rank
        row["logprob"] = written - normaliser
        row["normaliser"] = normaliser
        row["top_ids"] = ids
        row["top_logprobs"] = values - normaliser
        row["always_logprobs"] = np.where(
            store.always_known, always - normaliser, np.nan
        )
        self.n += 1

    @property
    def rows(self) -> np.ndarray:
        return self._rows[: self.n]

    def release(self) -> None:
        """Drop the rows and the prompt: the seat holds this object until its next request."""
        self._rows = self._rows[:0].copy()
        self.prompt_ids = self.prompt_ids[:0].copy()


class TokenRecordStore:
    """The sidecars one model's engine writes: their folder, what every one of them says of the model, and what has
    accumulated there. Nothing here deletes one (module doc).

    ``piece_of``: an id's text as bytes, special tokens rendered (called on the writer's thread; it reads the
    vocabulary, so ``stop`` comes before the model is freed). ``strict``: a record that cannot be written fails its
    request (the tests); a server keeps the reply, logs an error and counts it. ``open``, ``queue_row`` and ``close``
    are the decode thread's; ``stats`` and ``drain`` any's."""

    def __init__(
        self,
        directory: Union[str, Path],
        *,
        always: Sequence[Always],
        piece_of: Callable[[int], bytes],
        model: Dict[str, Any],
        strict: bool = False,
    ):
        self.directory = Path(directory).resolve()
        self.always = list(always)
        self.model = dict(model)
        self.strict = strict
        self.dtype = row_dtype(len(self.always))
        self.always_known = np.array([a.id is not None for a in self.always], bool)
        self.always_ids = np.array([a.id or 0 for a in self.always], np.int64)
        self._piece_of = piece_of
        self._pieces: Dict[int, bytes] = {}
        self._none: Dict[str, int] = {}  # NoRecord's name: requests
        # counted once here and kept by each write: health is polled, the folder grows without bound
        found = [
            (p.parent.name, p.stat().st_size) for p in self.directory.glob("*/*.npz")
        ]
        self._files, self._bytes = len(found), sum(size for _day, size in found)
        self._oldest = min((day for day, _size in found), default=None)
        # the writer's thread (module doc), begun with the first job
        self._thread: Optional[threading.Thread] = None
        self._jobs: "queue.SimpleQueue" = queue.SimpleQueue()
        self._free: "queue.SimpleQueue" = queue.SimpleQueue()
        self._allocated = 0
        self._stopped = False
        self._mask = np.empty(0, bool)

    def stats(self) -> dict:
        """The sidecars in the folder, their bytes and the day of the oldest (YYYYMMDD), as found at boot plus this
        engine's (one deleted, or written by another process, since then is not seen); and the requests this engine
        kept no record of, by reason (NoRecord's names)."""
        return {
            "files": self._files,
            "bytes": self._bytes,
            "oldest": self._oldest,
            "not_recorded": dict(self._none),
        }

    # -- the writer's thread --------------------------------------------------

    def _put(self, job: Callable, *args: Any) -> None:
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._work, name="token-records", daemon=True
            )
            self._thread.start()
        self._jobs.put((job, args))

    def _work(self) -> None:
        while True:
            job, args = self._jobs.get()
            if job is None:
                return
            try:
                job(*args)
            except (
                Exception
            ):  # noqa: BLE001 — the next job's reply waits on this thread
                log.exception("📼 the token records' writer")

    def drain(self) -> None:
        """Wait until everything queued so far is written and released."""
        if self._thread is not None and self._thread.is_alive():
            done = threading.Event()
            self._jobs.put((done.set, ()))
            done.wait()

    def stop(self) -> None:
        """Finish what is queued and end the thread. A generation closed after this goes without its record: the
        vocabulary may be gone."""
        self._stopped = True
        if self._thread is not None and self._thread.is_alive():
            self._jobs.put((None, ()))
            self._thread.join()

    # -- one generation -------------------------------------------------------

    def open(
        self,
        *,
        request_id: str,
        stream_id: str,
        cached_ids: Sequence[int],
        cached: int,
        head: int,
        prompt_ids: Sequence[int],
        max_tokens: int,
        sampler: dict,
        asked_by: Optional[AskedBy] = None,
        lean: Union[None, float, str] = None,
        cached_leans: Optional[List[dict]] = None,
    ) -> Union[TokenRecorder, NoRecord]:
        """A generation's record, begun at its admission, or why none is kept (counted). ``cached_ids``: the ids the
        seat holds, ``cached`` its position (the two must agree, or the prompt's ids are not known); ``head`` how many
        are its pinned head. ``lean``, ``cached_leans``: the module doc's, as JSON says them.
        """
        ids = np.array([*cached_ids, *prompt_ids], dtype=np.int32)
        if ids.size and ids.min() < 0:
            # BatchedEngine.MEDIA_SENTINEL stands where an image's rows are
            return self._without(NoRecord.IMAGE)
        header = {
            "layout": LAYOUT,
            "created": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "request_id": request_id,
            "stream_id": stream_id,
            "model": self.model,
            "top_k": TOP_K,
            "always": [asdict(a) for a in self.always],
            "prompt": {
                "tokens": len(cached_ids) + len(prompt_ids),
                "cached": len(cached_ids),
                "head": min(int(head), len(cached_ids)),
            },
            "max_tokens": int(max_tokens),
            "sampler": sampler,
            "lean": lean,
            "cached_leans": cached_leans,
            "asked_by": asdict(asked_by) if asked_by is not None else None,
        }
        recorder = TokenRecorder(self, header, ids)
        if len(cached_ids) != int(cached):
            recorder.fail(
                f"the seat is at position {cached} and knows {len(cached_ids)} ids"
            )
        return recorder

    def queue_row(
        self, recorder: TokenRecorder, logits: np.ndarray, token: int
    ) -> None:
        """Hand the writer a copy of the row (DECODE THREAD)."""
        if self._stopped:
            raise TokenRecordError("the store has stopped")
        try:
            row = self._free.get_nowait()
        except queue.Empty:
            row = self._another_buffer(logits.shape[0])
        np.copyto(row, logits)
        self._put(self._row, recorder, row, token)

    def _another_buffer(self, n_vocab: int) -> np.ndarray:
        if self._allocated < BUFFERS:
            self._allocated += 1
            return np.empty(n_vocab, np.float32)
        try:
            return self._free.get(timeout=BUFFER_WAIT_S)
        except queue.Empty:
            raise TokenRecordError(
                f"the writer freed no buffer in {BUFFER_WAIT_S:.0f} s"
            ) from None

    def _row(self, recorder: TokenRecorder, row: np.ndarray, token: int) -> None:
        try:
            if recorder.broken is None:
                if self._mask.shape != row.shape:
                    self._mask = np.empty(row.shape, bool)
                recorder.write_row(row, token, self._mask)
        except Exception as exc:  # noqa: BLE001 — see TokenRecorder
            recorder.fail(f"token {recorder.n}: {type(exc).__name__}: {exc}")
        finally:
            self._free.put(row)

    def close(
        self,
        recorder: TokenRecorder,
        *,
        generated: int,
        reason: str,
        error: Optional[str],
        by_end_token: bool,
        then: Callable[[Optional[TokenRecordError]], None] = lambda refused: None,
    ) -> None:
        """Have a generation that is over written, however it ended, after its last queued row. ``generated`` is the
        reply's count. The reference is then on ``recorder.ref``, or None where the record would be wrong or cannot be
        written (logged as an error and counted), and ``then`` is called, on the writer's thread, with what a strict
        store refuses the request with."""
        if self._stopped:
            self.failed(
                recorder.header["request_id"], TokenRecordError("the store has stopped")
            )
            then(None)
            return
        end = {"reason": reason, "error": error, "by_end_token": bool(by_end_token)}
        self._put(self._close, recorder, int(generated), end, then)

    def _close(
        self,
        recorder: TokenRecorder,
        generated: int,
        end: dict,
        then: Callable[[Optional[TokenRecordError]], None],
    ) -> None:
        refused = None
        try:
            recorder.ref = self._write_whole(recorder, generated, end)
        except TokenRecordError as exc:
            refused = exc if self.strict else None
        except Exception as exc:  # noqa: BLE001 — the reply was paid for
            refused = TokenRecordError(str(exc)) if self.strict else None
        finally:
            recorder.release()
            then(refused)

    def _write_whole(
        self, recorder: TokenRecorder, generated: int, end: dict
    ) -> TokenRecordRef:
        """The file of a generation that is over; what keeps it from being written is said and counted, and raised."""
        started = time.perf_counter()
        request_id = recorder.header["request_id"]
        try:
            if recorder.broken is not None:
                raise TokenRecordError(recorder.broken)
            if recorder.n != generated + end["by_end_token"]:
                raise TokenRecordError(
                    f"{recorder.n} rows for {generated} generated tokens"
                    + (" and the end token" if end["by_end_token"] else "")
                )
            header = {
                **recorder.header,
                "n_vocab": recorder.n_vocab,
                "generated": generated,
                "end": end,
            }
            ref, size = self._write(recorder, header)
        except Exception as exc:
            self.failed(request_id, exc)
            raise
        self._files += 1
        self._bytes += size
        self._oldest = self._oldest or Path(ref.path).parent.name
        _index_record(request_id, ref)
        log.info(
            "📼 token record of request %s: %d tokens, %.1f KB in %.0f ms → %s",
            request_id,
            generated,
            size / 1e3,
            (time.perf_counter() - started) * 1e3,
            ref.path,
        )
        return ref

    def _without(self, why: NoRecord) -> NoRecord:
        self._none[why.name] = self._none.get(why.name, 0) + 1
        return why

    def failed(self, request_id: str, exc: Exception) -> NoRecord:
        """A generation goes without its record: an ERROR and a count."""
        log.error(
            "📼 NO token record for request %s: %s: %s",
            request_id,
            type(exc).__name__,
            exc,
        )
        return self._without(NoRecord.FAILED)

    def _write(self, recorder: TokenRecorder, header: dict) -> tuple:
        rows = recorder.rows
        used = np.unique(
            np.concatenate(
                [
                    recorder.prompt_ids,
                    rows["token"],
                    rows["top_ids"].ravel(),
                    [t for a in self.always for t in a.ids],
                ]
            ).astype(np.int32)
        )
        texts = [self._piece(t) for t in used.tolist()]
        body = io.BytesIO()
        np.savez(
            body,
            header=np.frombuffer(json.dumps(header).encode(), np.uint8),
            prompt_ids=recorder.prompt_ids,
            rows=rows,
            piece_ids=used,
            piece_ends=np.cumsum([len(t) for t in texts], dtype=np.int64),
            piece_bytes=np.frombuffer(b"".join(texts), np.uint8),
        )
        data = body.getbuffer()
        now = datetime.now(timezone.utc)
        folder = self.directory / now.strftime("%Y%m%d")
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{now:%H%M%S}-{header['stream_id']}.npz"
        part = path.with_suffix(f".{uuid.uuid4().hex[:6]}.part")
        fd = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            os.replace(part, path)
        except BaseException:
            part.unlink(missing_ok=True)
            raise
        digest = hashlib.sha256(data).hexdigest()
        ref = TokenRecordRef(str(path), digest, header["generated"])
        try:
            self._list(folder, ref, len(data), header)
        except OSError:
            path.unlink(missing_ok=True)  # a file no index names would be lost
            raise
        return ref, len(data)

    @staticmethod
    def _list(folder: Path, ref: TokenRecordRef, size: int, header: dict) -> None:
        """The file's line in its day's index (module doc, WHO ASKED)."""
        who = header["asked_by"] or asdict(AskedBy())
        line = {
            "file": Path(ref.path).name,
            "sha256": ref.sha256,
            "bytes": size,
            "tokens": ref.tokens,
            "request_id": header["request_id"],
            "mission_id": who["mission_id"],
            "turn_id": who["turn_id"],
            "end": header["end"]["reason"],
        }
        fd = os.open(folder / INDEX, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as f:
            f.write(json.dumps(line) + "\n")

    def _piece(self, token: int) -> bytes:
        text = self._pieces.get(token)
        if text is None:
            text = self._pieces[token] = bytes(self._piece_of(token))
        return text


class TokenRecord:
    """A sidecar read back: ``header``, ``prompt_ids``, ``rows`` (module doc) and each id's text."""

    def __init__(self, path: Path, arrays: Dict[str, np.ndarray], header: dict):
        self.path = path
        self.header = header
        self.prompt_ids = arrays["prompt_ids"]
        self.rows = arrays["rows"]
        self._ids = arrays["piece_ids"]
        self._ends = arrays["piece_ends"]
        self._bytes = arrays["piece_bytes"].tobytes()

    @property
    def generated(self) -> int:
        """The reply's generated tokens: the rows, less the end token's own."""
        return int(self.header["generated"])

    def written(self, name: str) -> List[int]:
        """The rows at which an always-recorded text was written whole, by its first token's; KeyError for a name the
        header does not have."""
        ids = {a["name"]: a["ids"] for a in self.header["always"]}[name]
        if not ids:
            return []
        tokens = self.rows["token"]
        starts = np.flatnonzero(tokens == ids[0]).tolist()
        return [i for i in starts if tokens[i : i + len(ids)].tolist() == list(ids)]

    def piece(self, token: int) -> bytes:
        """An id's text; KeyError for one the file does not name."""
        at = int(np.searchsorted(self._ids, token))
        if at == len(self._ids) or self._ids[at] != token:
            raise KeyError(token)
        return self._bytes[int(self._ends[at - 1]) if at else 0 : int(self._ends[at])]


def read_index(root: Union[str, Path]) -> List[dict]:
    """Every file the day indexes under ``root`` (a token_records folder) name, in the order written: _list's line, with
    ``path`` for ``file``. A file may be gone since. A line cut short (a server killed as it wrote) is passed over.
    """
    out = []
    for index in sorted(Path(root).glob(f"*/{INDEX}")):
        for line in index.read_text(encoding="utf-8").splitlines():
            try:
                entry = json.loads(line)
                entry["path"] = str(index.parent / entry.pop("file"))
            except (ValueError, KeyError, TypeError):
                log.warning("📼 %s holds a line that does not read", index)
                continue
            out.append(entry)
    return out


def read_record(path: Union[str, Path], sha256: Optional[str] = None) -> TokenRecord:
    """The record at ``path``, which must hash to ``sha256`` when given (a reply's reference names both)."""
    path = Path(path)
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise TokenRecordError(
            f"{path} cannot be read here ({exc.strerror}): a token record is a file on the serving host"
        ) from exc
    if sha256 is not None and hashlib.sha256(data).hexdigest() != sha256:
        raise TokenRecordError(
            f"{path} is not the file referred to: its sha256 differs"
        )
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as npz:
            arrays = {name: npz[name] for name in npz.files}
        header = json.loads(arrays["header"].tobytes())
        layout = header["layout"]
    except Exception as exc:
        raise TokenRecordError(f"{path} is no token record: {exc}") from exc
    if layout == LAYOUT_1:
        for entry in header["always"]:
            entry["ids"] = [] if entry["id"] is None else [entry["id"]]
    elif layout != LAYOUT:
        raise TokenRecordError(f"{path} has layout {layout}; this reads {LAYOUT}")
    return TokenRecord(path, arrays, header)
