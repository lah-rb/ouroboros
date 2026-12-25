"""The token record: what the model thought at every position it wrote (the operator, 2026-12-25: "Go, build the top
20 record with token ids").

With ``generation.token_record`` on, the batched engine keeps one record a generation: for every token it samples, the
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
``top_k``, ``always`` ([{name, text, id, why}]), ``prompt`` ({tokens, cached, head}), ``max_tokens``, ``sampler`` (the
request's chain: batched_engine.sampling_settings), ``generated`` and ``end`` ({reason, error, by_end_token}).

THE COUNT. ``generated`` is the reply's generated token count, and it equals the rows, less the end-of-generation
token's own row when ``end.by_end_token`` (the reply does not count that token). ``TokenRecordStore.close`` holds the
two against each other: a record that would skip a token is an error and is NOT written.

THE AS-SAMPLED PROBABILITY can be worked out from a row and ``header.sampler`` where the chain keeps no token outside
the row's TOP_K (a top_k of at most 20, or a top_p / min_p that cuts inside them) and no grammar or ban acted.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import numpy as np

log = logging.getLogger("llm-mvp")

LAYOUT = "llmvp-token-record/1"
TOP_K = 20
#: The sidecars' folder under the server's logging.directory.
DIRECTORY = "token_records"


class TokenRecordError(RuntimeError):
    """A record that cannot be written as what it claims to be, or a file that is not the record asked for."""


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
    """A token recorded at every position whatever its rank. ``id`` None: this vocabulary has no one token for
    ``text``, and ``why`` says so."""

    name: str
    text: str
    id: Optional[int]
    why: str = ""


def resolve_always(
    texts: Dict[str, str], tokenize: Callable[[str], Sequence[int]]
) -> List[Always]:
    """The always-recorded tokens of a format (``FormatRenderer.always_recorded``) in this vocabulary. ``tokenize``
    parses special tokens."""
    out = []
    for name, text in texts.items():
        ids = list(tokenize(text)) if text else []
        if len(ids) == 1:
            out.append(Always(name, text, int(ids[0])))
        else:
            why = f"{len(ids)} tokens" if text else "the format has none"
            out.append(Always(name, text, None, why))
    return out


def top_of(logits: np.ndarray, scratch: np.ndarray) -> tuple:
    """(the TOP_K most likely ids, their logits, the log-sum-exp) of one row: likeliest first, ties by the lower id.
    ``scratch`` (float32, the row's size) takes the one copy of the vocabulary this makes; ``logits`` is only read.
    """
    n = logits.shape[0]
    np.copyto(scratch, logits)
    scratch.partition(n - TOP_K)
    ids = np.flatnonzero(logits >= scratch[n - TOP_K])
    ids = ids[np.lexsort((ids, -logits[ids]))[:TOP_K]]
    values = logits[ids]
    # the partitioned copy holds every logit still, and a sum does not ask their order
    peak = values[0]
    np.subtract(scratch, peak, out=scratch)
    np.exp(scratch, out=scratch)
    return ids, values, float(peak) + float(np.log(scratch.sum(dtype=np.float64)))


class TokenRecorder:
    """One generation's record as it grows. ``add`` never raises into the decode loop, which would fail every stream
    of the batch: what went wrong is kept (``broken``), and closing refuses the record.
    """

    def __init__(self, store: "TokenRecordStore", header: dict, prompt_ids: np.ndarray):
        self.header = header
        self.prompt_ids = prompt_ids
        self.broken: Optional[str] = None
        self.n_vocab = 0
        self.n = 0
        self._store = store
        self._rows = np.empty(256, store.dtype)

    def add(self, logits: np.ndarray, token: int) -> None:
        """The token just sampled from this row's logits (the context's own, not the sampler's copy)."""
        if self.broken is not None:
            return
        try:
            self._add(logits, int(token))
        except Exception as exc:  # noqa: BLE001 — see the class doc
            self.fail(f"token {self.n}: {type(exc).__name__}: {exc}")

    def fail(self, why: str) -> None:
        self.broken = self.broken or why

    def _add(self, logits: np.ndarray, token: int) -> None:
        self.n_vocab = logits.shape[0]
        ids, values, normaliser = top_of(logits, self._store.scratch(self.n_vocab))
        if not np.isfinite(normaliser):
            raise TokenRecordError(f"the logits' normaliser is {normaliser}")
        if self.n == len(self._rows):
            grown = np.empty(2 * self.n, self._store.dtype)
            grown[: self.n] = self._rows
            self._rows = grown
        row = self._rows[self.n]
        row["token"] = token
        row["rank"] = 1 + np.count_nonzero(logits > logits[token])
        row["logprob"] = logits[token] - normaliser
        row["normaliser"] = normaliser
        row["top_ids"] = ids
        row["top_logprobs"] = values - normaliser
        always, known = self._store.always_ids, self._store.always_known
        row["always_logprobs"] = np.where(known, logits[always] - normaliser, np.nan)
        self.n += 1

    @property
    def rows(self) -> np.ndarray:
        return self._rows[: self.n]


class TokenRecordStore:
    """The sidecars one model's engine writes: their folder, what every one of them says of the model, and what has
    accumulated there. Nothing here deletes one (retention is the operator's to rule on, 2026-12-25).

    ``piece_of``: an id's text as bytes, special tokens rendered. ``strict``: a record that cannot be written fails
    its request (the tests); a server keeps the reply, logs an error and counts it. Used on the decode thread;
    ``stats`` from any."""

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
        self._scratch = np.empty(0, np.float32)
        self._failures = 0
        # counted once here and kept by each write: health is polled, the folder grows without bound
        sizes = [p.stat().st_size for p in self.directory.glob("*/*.npz")]
        self._files, self._bytes = len(sizes), sum(sizes)

    def scratch(self, n_vocab: int) -> np.ndarray:
        if self._scratch.shape[0] != n_vocab:
            self._scratch = np.empty(n_vocab, np.float32)
        return self._scratch

    def stats(self) -> dict:
        """The sidecars in the folder and their bytes (as found at boot, plus this engine's), and the records this
        engine could not write."""
        return {
            "files": self._files,
            "bytes": self._bytes,
            "failures": self._failures,
        }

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
    ) -> TokenRecorder:
        """A generation's record, begun at its admission. ``cached_ids``: the ids the seat holds, ``cached`` its
        position (the two must agree, or the prompt's ids are not known); ``head`` how many are its pinned head.
        """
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
        }
        ids = np.array([*cached_ids, *prompt_ids], dtype=np.int32)
        recorder = TokenRecorder(self, header, ids)
        if len(cached_ids) != int(cached):
            recorder.fail(
                f"the seat is at position {cached} and knows {len(cached_ids)} ids"
            )
        elif ids.size and ids.min() < 0:
            recorder.fail("the prompt holds rows with no token id (an image's)")
        return recorder

    def close(
        self,
        recorder: TokenRecorder,
        *,
        generated: int,
        reason: str,
        error: Optional[str],
        by_end_token: bool,
    ) -> Optional[TokenRecordRef]:
        """Write a generation that is over, however it ended: ``generated`` is the reply's count. None when the record
        would be wrong or cannot be written (logged as an error and counted; raised by a strict store).
        """
        started = time.perf_counter()
        try:
            if recorder.broken is not None:
                raise TokenRecordError(recorder.broken)
            if recorder.n != generated + bool(by_end_token):
                raise TokenRecordError(
                    f"{recorder.n} rows for {generated} generated tokens"
                    + (" and the end token" if by_end_token else "")
                )
            header = {
                **recorder.header,
                "n_vocab": recorder.n_vocab,
                "generated": int(generated),
                "end": {
                    "reason": reason,
                    "error": error,
                    "by_end_token": bool(by_end_token),
                },
            }
            ref, size = self._write(recorder, header)
        except Exception as exc:  # noqa: BLE001 — the reply was paid for
            self.failed(recorder.header["request_id"], exc)
            return None
        self._files += 1
        self._bytes += size
        log.info(
            "📼 token record of request %s: %d tokens, %.1f KB in %.0f ms → %s",
            recorder.header["request_id"],
            generated,
            size / 1e3,
            (time.perf_counter() - started) * 1e3,
            ref.path,
        )
        return ref

    def failed(self, request_id: str, exc: Exception) -> None:
        """A generation goes without its record: an ERROR and a count, and in a strict store the request's failure."""
        self._failures += 1
        log.error(
            "📼 NO token record for request %s: %s: %s",
            request_id,
            type(exc).__name__,
            exc,
        )
        if self.strict:
            raise TokenRecordError(str(exc)) from exc

    def _write(self, recorder: TokenRecorder, header: dict) -> tuple:
        rows = recorder.rows
        known = [a.id for a in self.always if a.id is not None]
        used = np.unique(
            np.concatenate(
                [recorder.prompt_ids, rows["token"], rows["top_ids"].ravel(), known]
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
        return TokenRecordRef(str(path), digest, header["generated"]), len(data)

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

    def piece(self, token: int) -> bytes:
        """An id's text; KeyError for one the file does not name."""
        at = int(np.searchsorted(self._ids, token))
        if at == len(self._ids) or self._ids[at] != token:
            raise KeyError(token)
        return self._bytes[int(self._ends[at - 1]) if at else 0 : int(self._ends[at])]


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
    if layout != LAYOUT:
        raise TokenRecordError(f"{path} has layout {layout}; this reads {LAYOUT}")
    return TokenRecord(path, arrays, header)
