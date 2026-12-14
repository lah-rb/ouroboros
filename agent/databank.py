"""The paper databank's record I/O: one reader, the two appenders, field ownership.

``databank/papers.jsonl`` — one JSON object per line; the LAST record for a
``paper_key`` wins (append-only updates). The scraper owns it; its record
contract is in agent/actions/scholarly_actions.py's docstring.

``databank/extraction.jsonl`` — the extraction sidecar: the fields in
EXTRACTION_OWNED_FIELDS, last-record-wins the same way. read_databank overlays
it onto papers.jsonl, so callers see ONE merged view.

THE LAST ROW REPLACES. Within each file the last row for a key replaces every
earlier one wholesale, so every write appends the key's FULL record; a row of
just the changed fields erases the rest (update_extraction_row /
update_papers_row read the current row and change only what they own, and
write nothing when that read fails).

A file the databank cannot write, or an update whose current row it cannot
read, raises a DatabankError naming the file: the booking stops there.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

DATABANK_PATH = "databank/papers.jsonl"
# Extractor-owned sidecar — see read_databank for why it is separate.
EXTRACTION_PATH = "databank/extraction.jsonl"
#: Extraction statuses whose markdown is usable text: the curator reads it and
#: the downstream lanes may take the paper.
USABLE_EXTRACTION = ("extracted", "extract_unverified", "extract_lingual")
#: A paper's markdown (workspace-relative): <key>.md is the OCR's, <key>.en.md
#: the gated English translation.
MARKDOWN_DIR = "databank/markdown"
#: A chapter cut's pre-cut originals, <key>[.en].md (agent/chapter_cut.py).
CHAPTER_CUT_DIR = f"{MARKDOWN_DIR}/_chapter_cut"
#: The figure readings sidecar, <key>.json (tools/fig_review writes it; the curator
#: doc inlines it).
FIGTEXT_DIR = "databank/figtext"


#: The papers-side facts of a record's last failed fetch, cleared: what a fetch
#: that succeeds books, and a record sent back to acquisition with no failed
#: fetch to describe. agent/actions/scholarly_actions.py writes the facts
#: (fetch_failure_fields) and reads them (classify_failure).
NO_FETCH_FAILURE = {"http_status": None, "http_content_type": "", "http_refused": ""}


def md_rel(key: str) -> str:
    """The paper's OCR markdown, by its key."""
    return f"{MARKDOWN_DIR}/{key}.md"


def md_en_rel(key: str) -> str:
    """The paper's English translation, by its key."""
    return f"{MARKDOWN_DIR}/{key}.en.md"


def source_md_rel(rec: dict, key: str) -> str:
    """The record's own md_path, else the key's OCR markdown."""
    return rec.get("md_path") or md_rel(key)


def paper_key(record: dict) -> str:
    """Stable identity: normalized DOI, else arXiv id, else S2 id."""
    doi = str(record.get("doi") or "").strip().lower()
    if doi:
        return "doi_" + doi.replace("/", "_")
    arxiv = str(record.get("arxiv_id") or "").strip().lower()
    if arxiv:
        return "arxiv_" + arxiv
    s2 = str(record.get("s2_id") or "").strip()
    if s2:
        return "s2_" + s2
    # Last resort: title slug (deterministic, collision-tolerant).
    title = str(record.get("title") or "untitled").strip().lower()
    return "title_" + "".join(c if c.isalnum() else "_" for c in title)[:80]


#: INCREMENTAL JSONL INDEX (2026-10-10). The databank files are append-only
#: and last-record-wins, so papers.jsonl grew to 426 MB holding 70 MB of
#: current rows, and EVERY read parsed all of it: ~3.7 s of CPU on the
#: mission's one event-loop thread, called by every lane every round. Two
#: idle OCR lanes alone kept the loop at 100 % (py-spy: _read_jsonl_records
#: under action_ocr_drain_batch), starving the curate lanes for 40 minutes
#: and timing out the capacity websocket. Per absolute path this keeps the
#: last RAW line per key and the byte offset read so far; a read parses only
#: the bytes appended since (an append never rewrites earlier rows), then
#: json-loads the current lines into FRESH objects, so no caller can mutate
#: what the next caller sees. A new inode or a shorter file rebuilds from
#: zero; an unterminated tail (a writer mid-append) waits for its newline.
_JSONL_INDEX: dict[str, dict] = {}


def _jsonl_disk_path(effects: Any, path: str) -> str:
    """The file a disk-backed effects object would read ('' for mocks)."""
    resolve = getattr(effects, "_resolve_path", None)
    if not getattr(effects, "disk_backed", False) or not callable(resolve):
        return ""
    try:
        return str(resolve(path))
    except Exception:  # noqa: BLE001 -- a refused path reads through read_file
        return ""


#: What a line is stripped of before it is parsed: whitespace, and the NUL
#: bytes a power cut leaves where an unflushed append was (the next row lands
#: after them on the same line).
_LINE_PADDING = b"\x00 \t\n\r\x0b\x0c"


def _index_rows(data: bytes, lines: dict[str, bytes]) -> None:
    """Index each line of `data` into `lines` (key -> raw line, the last one
    wins). The line cases, one rule each:
      - split on b"\n" only: a row whose text holds U+0085 or U+2028 (which
        str.splitlines() would break) is one row;
      - NUL padding at either end of a line is stripped and the row read; a
        line with NULs inside it does not parse and is skipped;
      - a line that is not JSON, not UTF-8, or not an object is skipped (the
        key's earlier row stays current);
      - a row without paper_key is keyed by paper_key(row)."""
    for raw in data.split(b"\n"):
        raw = raw.strip(_LINE_PADDING)
        if not raw:
            continue
        try:
            rec = json.loads(raw)
        except ValueError:  # UnicodeDecodeError included
            continue
        if isinstance(rec, dict):
            lines[rec.get("paper_key") or paper_key(rec)] = raw


def _jsonl_current_lines(abs_path: str) -> dict[str, bytes] | None:
    """key -> last raw line of an append-only JSONL file (None: no file). An
    unterminated last line is a writer mid-append: it is read once its
    newline arrives."""
    try:
        st = os.stat(abs_path)
    except FileNotFoundError:
        _JSONL_INDEX.pop(abs_path, None)
        return None
    ident = (st.st_dev, st.st_ino)
    idx = _JSONL_INDEX.get(abs_path)
    with open(abs_path, "rb") as f:
        if idx is not None and idx["ident"] == ident and st.st_size >= idx["offset"]:
            # An in-place rewrite keeps the inode and may keep the size: the
            # bytes just before the offset must still be the ones indexed.
            sig_at = idx["offset"] - len(idx["sig"])
            f.seek(sig_at)
            if f.read(len(idx["sig"])) != idx["sig"]:
                idx = None
        else:
            idx = None
        if idx is None:
            idx = {"ident": ident, "offset": 0, "sig": b"", "lines": {}}
            _JSONL_INDEX[abs_path] = idx
        data = b""
        if st.st_size > idx["offset"]:
            f.seek(idx["offset"])
            data = f.read(st.st_size - idx["offset"])
    if data:
        end = data.rfind(b"\n")
        if end >= 0:
            _index_rows(data[:end], idx["lines"])
            idx["offset"] += end + 1
            idx["sig"] = (idx["sig"] + data[: end + 1])[-256:]
    return idx["lines"]


async def _read_jsonl_records(effects: Any, path: str) -> dict[str, dict]:
    """paper_key -> record for one JSONL file, last-record-wins."""
    abs_path = _jsonl_disk_path(effects, path)
    if abs_path:
        lines = _jsonl_current_lines(abs_path)
        if lines is None:
            return {}
        return {k: json.loads(v) for k, v in lines.items()}
    # Effects without a disk (test doubles): the file's whole text, read by
    # the same line rules (all of it: a snapshot has no writer mid-append).
    fc = await effects.read_file(path)
    if not getattr(fc, "exists", False):
        return {}
    lines: dict[str, bytes] = {}
    _index_rows(fc.content.encode("utf-8"), lines)
    return {k: json.loads(v) for k, v in lines.items()}


def jsonl_rows(abs_path: str | os.PathLike, *, required: bool = False) -> dict:
    """paper_key -> current row of one databank JSONL file on disk (the agent's
    incremental reader; fresh objects on every call). A missing file reads as
    {} unless `required`, when it raises FileNotFoundError. For readers with
    no effects object (the host tools, the sync projections). The index is
    keyed by the real path, the one LocalEffects resolves, so a file read both
    ways is indexed once."""
    path = os.path.realpath(abs_path)
    lines = _jsonl_current_lines(path)
    if lines is None:
        if required:
            raise FileNotFoundError(f"no databank file at {path}")
        return {}
    return {k: json.loads(v) for k, v in lines.items()}


def overlay_extraction(papers: dict, extraction: dict) -> dict:
    """read_databank's merged view: each extraction row laid over its
    papers row ({**papers, **extraction}); a sidecar row with no papers row
    is kept as it is. Changes and returns `papers`."""
    for key, ext in extraction.items():
        base = papers.get(key)
        papers[key] = {**base, **ext} if base else ext
    return papers


def databank_rows(root: str | os.PathLike) -> dict:
    """read_databank for a workspace root on disk, synchronously: the host
    tools' merged view of papers.jsonl and extraction.jsonl."""
    return overlay_extraction(
        jsonl_rows(os.path.join(root, DATABANK_PATH)),
        jsonl_rows(os.path.join(root, EXTRACTION_PATH)),
    )


async def read_databank(effects: Any) -> dict[str, dict]:
    """paper_key -> record, last-record-wins, with the extraction sidecar
    overlaid so callers see ONE merged view and need no changes.

    TWO WRITERS, TWO FILES. append_records is a read-modify-write of the
    WHOLE file, so a scraper appending candidates and an extractor
    appending extraction_status to the same path lose each other's work —
    whichever writes second wins. That is the one thing standing between
    here and running acquisition and OCR concurrently, which is worth a
    lot: the extractor flow set contains ZERO LLM turns, so gpt-oss idles
    for the entire OCR stage (~12 min per 3-PDF dispatch).

    The stages own disjoint fields, so they get disjoint files. The
    scraper owns papers.jsonl; the extractor owns extraction.jsonl and
    overlays it here. Sidecar keys with no base record are kept rather
    than dropped, so an orphan is visible instead of silently missing.
    """
    return overlay_extraction(
        await _read_jsonl_records(effects, DATABANK_PATH),
        await _read_jsonl_records(effects, EXTRACTION_PATH),
    )


# The extraction sidecar's field ownership, ENFORCED AT THE WRITERS.
#
# read_databank overlays extraction.jsonl over papers.jsonl per key
# ({**base, **ext}), and within each file the LAST record replaces the
# previous one wholesale. Both writers used to accept whatever dict a
# caller passed — and callers naturally pass records that came from
# read_databank's MERGED view, silently freezing the other stage's fields
# into the wrong file. Live cost (2026-08-16): rebook scripts and the
# translation booking wrote full merged records into extraction.jsonl,
# whose stale scraper-side copies then SHADOWED every later papers.jsonl
# booking for ~40 papers — figtext_done bookings vanished on read and the
# figtext drain re-described the same paper forever. Filtering here makes
# the contract structural: no caller can cross the ownership line again.
#
# tools/pdf_extract/reverify.py runs in the OCR tool's venv and reads this set
# by loading this module by path, so the module's imports stay stdlib-only
# (tests/test_pdf_extract_reverify.py checks it).
EXTRACTION_OWNED_FIELDS = frozenset(
    {
        "paper_key",
        "updated_at",
        "extraction_status",
        "failure_reason",
        # Which rung of the extraction verdict ladder wrote failure_reason
        # (FAILURE_GATES in agent/actions/extraction_actions.py; "" when none).
        "failure_gate",
        "md_path",
        "md_en_path",
        "figure_count",
        "extraction_method",
        "extraction_quality",
        "script_profile",
        "translated",
        "translation_quality",
        "translate_attempts",
        "translate_epoch",
        "book_progress",
        # Segment cursor for resumable extraction. WITHOUT THIS ENTRY the
        # field is silently filtered out on write, every resume starts at
        # page zero, and the durability it exists for is quietly absent —
        # the failure mode is invisible because nothing errors.
        "extract_progress",
        # The Latin-language vote's verdict. Catalog metadata also writes
        # a language on the papers side, but for the 168-paper blind-spot
        # cohort it was empty or wrong ("en" on Spanish text) — extraction
        # is the layer that actually READ the document, so its verdict is
        # the one translation should trust. Only set when detected, so an
        # absent key never shadows a real catalog value on overlay.
        "language",
        # Pre-OCR triage verdicts. The content-derived technique bin and the
        # queue priority derived from it, both read off the paper's FIRST
        # PAGE. Same argument as `language` above: extraction is the layer
        # that actually read the document, so its verdict beats the search
        # aspect that happened to find the paper — measured, that aspect
        # binned a coffee-classification paper and a single-cell imaging
        # paper into mineral spectroscopy.
        #
        # These MUST live here and not on the papers side: source_aspects is
        # scraper-owned, both writers do whole-file read-modify-write, and a
        # field absent from this set is dropped on write with no error.
        "content_bin",
        "content_priority",
        # Which model gave the verdict (the single-page VL pass, 2026-10-04);
        # absent on the paddle -> muse lane's verdicts.
        "content_judge",
        # The escalated LONG-document screen's verdict (long_doc_screen.screen_claimed, 2026-10-12): read
        # off the PDF before OCR, so it is extraction-side like content_bin; its presence means "judged".
        "long_screen",
        # Stage B's pre-OCR slice plan (agent/actions/pdf_slice.py): the page ranges the extraction drain
        # OCRs, and after assembly `md_pages` (each markdown page's PDF page) for table triage.
        "pdf_slice",
        # The post-OCR fallback (agent/actions/oversize_cut.py): the boss model's verdict and attempts on a
        # document still over the local seat; a cut's provenance is `chapter_cut`.
        "oversize_cut",
        # Chunk-level re-translation (agent/translation_rebank.py,
        # 2026-10-04). `retranslate` is what makes the translate drain owe a
        # finished translation a patch; dropped on write it would never run.
        "retranslate",
        "retranslate_failed",
        "retranslate_info",
        "rebank_info",
        # agent/chapter_cut.py (2026-10-07): the oversize document's markdown
        # was cut to its kept chapters -- where the provenance record lives
        # and how many tokens were kept and cut. Extraction-owned because the
        # cut rewrote the extraction's own output (the markdown).
        "chapter_cut",
        # agent/ocr_loops.py (2026-10-16): the OCR-loop hold. It is about the
        # extraction's own output (paddle's collapsed loops); dropped on write it
        # would never hold anything.
        "ocr_loops",
        # tools/extract_triage.py --promote: a human read the markdown against
        # its PDF and overrode the gate. reverify keeps a promoted paper's
        # verdict on `promoted_by`; dropped on write, the next rescore would
        # treat the paper as a machine verdict again.
        "promoted_by",
        "promoted_from",
        "promoted_reason",
    }
)


async def append_extraction_records(effects: Any, records: list[dict]) -> None:
    """Append extractor-owned fields to the sidecar, never to papers.jsonl.

    Keeps the extractor off the scraper's file so the two can run at the
    same time without losing each other's appends (see read_databank).
    Records are FILTERED to EXTRACTION_OWNED_FIELDS: a merged record from
    read_databank can be passed safely without freezing scraper-side
    fields into the sidecar, where they would shadow the scraper's file.
    """
    filtered = [
        {k: v for k, v in rec.items() if k in EXTRACTION_OWNED_FIELDS}
        for rec in records
    ]
    await _append_jsonl(effects, EXTRACTION_PATH, filtered)


async def append_records(effects: Any, records: list[dict]) -> None:
    """Append scraper records as JSONL lines (last-wins on read).

    Extraction-owned fields are DROPPED (except the shared key/timestamp):
    they live in the sidecar, which overlays this file — carrying stale
    copies here is at best noise and at worst a future shadowing bug in
    the other direction."""
    # failure_reason is the one genuinely shared field: acquisition books
    # download failures to THIS file, extraction books its own to the
    # sidecar (whose overlay wins when both are set — pre-existing
    # semantics, preserved).
    filtered = [
        {
            k: v
            for k, v in rec.items()
            if k not in EXTRACTION_OWNED_FIELDS
            # language is the second genuinely shared field: catalog
            # metadata writes it here, the extraction-side Latin-language
            # vote writes its verdict to the sidecar, and the overlay
            # rightly prefers the layer that actually READ the document.
            or k in ("paper_key", "updated_at", "failure_reason", "language")
        }
        for rec in records
    ]
    await _append_jsonl(effects, DATABANK_PATH, filtered)


async def _append_jsonl(effects: Any, path: str, records: list[dict]) -> None:
    if not records:
        return
    from agent.persistence.models import _now_iso

    lines = []
    for rec in records:
        rec = dict(rec)
        rec.setdefault("paper_key", paper_key(rec))
        rec["updated_at"] = _now_iso()
        lines.append(json.dumps(rec, ensure_ascii=False))
    payload = "\n".join(lines) + "\n"
    await append_text(effects, path, payload)


class DatabankError(RuntimeError):
    """A databank file the agent could not write, or could not read for an
    update; ``path`` names it. The booking it belongs to stops."""

    def __init__(self, path: str, message: str) -> None:
        super().__init__(message)
        self.path = path


class DatabankWriteError(DatabankError):
    """A databank write the effects did not land, naming the file.

    The effects report a failed write as a value (WriteResult.success False:
    LocalEffects turns an OSError into one); the databank's two writers below
    turn it into this, so a booking stops at the write that failed. Write
    order is the databank's crash rule (the safe side first): a failed first
    write that went unnoticed let the second land, which is the very hybrid
    the order exists to prevent."""

    def __init__(self, path: str, error: str | None) -> None:
        super().__init__(path, f"databank write to {path} failed: {error or 'unknown'}")


class DatabankReadError(DatabankError):
    """The current row an update starts from could not be read, so the update
    is not written: a row without the fields it would have carried REPLACES
    the whole row (THE LAST ROW REPLACES)."""

    def __init__(self, path: str, error: BaseException) -> None:
        super().__init__(
            path,
            f"databank read of {path} failed ({type(error).__name__}: {error}); "
            f"the update was not written",
        )


def _landed(result: Any, path: str) -> None:
    if not result.success:
        raise DatabankWriteError(path, result.error)


async def append_text(effects: Any, path: str, payload: str) -> None:
    """Append `payload` to the workspace file `path`; DatabankWriteError when
    it does not land.

    A true append (O_APPEND + per-path lock) wherever the effects offer one:
    concurrent bookers can never drop each other's records. The
    read-whole-file-then-write_file idiom had a read-modify-write window that
    was safe only while every booking happened to be serial; it remains only
    for duck-typed test doubles without append_file.
    """
    appender = getattr(effects, "append_file", None)
    if appender is not None:
        _landed(await appender(path, payload), path)
        return
    fc = await effects.read_file(path)
    existing = fc.content if getattr(fc, "exists", False) else ""
    if existing and not existing.endswith("\n"):
        existing += "\n"
    _landed(await effects.write_file(path, existing + payload), path)


async def write_text(effects: Any, path: str, content: str) -> None:
    """Write the whole databank file `path` (a dataset, an English markdown, a
    sidecar); DatabankWriteError when it does not land. A write that comes
    first in a booking (the data before the record that points at it) must
    stop the booking when it fails."""
    _landed(await effects.write_file(path, content), path)


async def current_row(effects: Any, path: str, key: str) -> dict:
    """A copy of `key`'s current row in ONE databank file (DATABANK_PATH or
    EXTRACTION_PATH; not the merged view), {} when it has none. A read error
    propagates."""
    return dict((await _read_jsonl_records(effects, path)).get(key) or {})


async def _row_to_update(effects: Any, path: str, key: str) -> dict:
    """`key`'s current row in `path`, the base of an update; DatabankReadError
    when it cannot be read."""
    try:
        return await current_row(effects, path, key)
    except Exception as e:  # noqa: BLE001 -- any failed read stops the update
        raise DatabankReadError(path, e) from e


async def update_extraction_row(effects: Any, key: str, **fields: Any) -> dict:
    """Book `fields` on `key`'s FULL current extraction row and return it.

    FULL ROW, NOT A STUB: the sidecar is last-row-wins, so a row carrying only
    the changed fields shadowed md_path, figure_count, extraction_quality (and
    translated/md_en_path on translated papers) for every paper it touched
    (2026-08-22, 2026-09-06). So a read that fails books nothing
    (DatabankReadError); a write that fails raises DatabankWriteError.
    """
    row = await _row_to_update(effects, EXTRACTION_PATH, key)
    row.update(paper_key=key, **fields)
    await append_extraction_records(effects, [row])
    return row


async def update_papers_row(effects: Any, key: str, **fields: Any) -> dict:
    """update_extraction_row for the scraper's file (papers.jsonl)."""
    row = await _row_to_update(effects, DATABANK_PATH, key)
    row.update(paper_key=key, **fields)
    await append_records(effects, [row])
    return row


async def read_json_object(effects: Any, path: str, *, warn: str = "") -> dict:
    """The JSON object stored at workspace `path`; {} when the file is missing,
    blank, unparseable or not an object (logging `warn` on a parse failure when
    given). A read error propagates."""
    fc = await effects.read_file(path)
    if not getattr(fc, "exists", False) or not fc.content.strip():
        return {}
    try:
        data = json.loads(fc.content)
    except json.JSONDecodeError:
        if warn:
            logger.warning(warn)
        return {}
    return data if isinstance(data, dict) else {}
