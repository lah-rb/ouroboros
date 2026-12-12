"""Paddle's collapsed OCR loops: hold the document, re-read the page, splice, let Sonnet judge (2026-10-16).

WHY. PaddleOCR-VL sometimes loops on a region even after the extraction loop guard's warmer retry, and the
census collapses what still loops to `*[degenerate OCR run collapsed: ... -- content at this location was not
read]*`. On 2026-10-15, 631 source documents carried 1,644 markers and went straight to the curator, which
read them as extraction damage. An Opus audit and a 20-page bench (dev/ocr_backup_bench) found three kinds:
junk paddle appended AFTER a correct read (nothing lost), genuinely repetitive content (empty-cell tables),
and real decode loops that lost text.

THE STAGE (operator, 2026-10-15/16; OPEN_TASKS §25a):
  1. HOLD. A document whose markdown carries a marker is held out of every downstream lane (`held`); the
     OCR booking sets the hold as the row lands (`hold_on_booking`), tools/ocr_loop_fallback.py marks the
     backlog.
  2. RE-READ the marked PAGE with OvisOCR2 (llmvp/configs/ovis-ocr2: whole-page, Qwen3.5-0.8B) on the 3060
     box -- never the PDF text layer (operator: sanitation).
  3. SPLICE only what sits at the marker (`splice`): OvisOCR2 also transcribes page furniture, so a page is
     never swapped whole. Prose is aligned on paddle's words before and after the marker; a marker inside a
     table replaces that whole table with OvisOCR2's best-matching one. An empty splice removes the marker.
  4. JUDGE. Sonnet reads the page IMAGE beside the repaired passage and says whether it is complete
     (`JUDGE_BRIEF`, `parse_judgement`). It judges; it never transcribes (its filter blocks verbatim copy).
     Complete -> released; otherwise -> quarantined for the operator (operator choice (a)).

A translated document is repaired at its SOURCE, and its translation re-banked onto the repaired source so
the translate drain patches only the changed chunks (agent/actions/ocr_loop_actions.py: the lane, the booking
and the downstream re-arming).
"""

from __future__ import annotations

import importlib.util
import os
import re
import sys
from dataclasses import dataclass, field

from agent.databank import USABLE_EXTRACTION
from agent.llm_json import decode_braced
from agent.paths import repo_root
from datetime import datetime, timezone
from typing import Any


def _load_lib():
    """tools/pdf_extract/ocr_loop_lib.py -- stdlib-only, shared with the OCR tool's own venv -- by path,
    so the pipeline and the extractor detect loops and markers with ONE definition."""
    if "ocr_loop_lib" in sys.modules:
        return sys.modules["ocr_loop_lib"]
    path = os.path.join(repo_root(), "tools", "pdf_extract", "ocr_loop_lib.py")
    spec = importlib.util.spec_from_file_location("ocr_loop_lib", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ocr_loop_lib"] = mod
    spec.loader.exec_module(mod)
    return mod


L = _load_lib()
MARKER_RE = L._MARKER_RE
PAGE_SEP = L.PAGE_SEP

#: `ocr_loops.status` values that keep a document out of every lane.
HELD_STATES = ("held", "quarantined")
#: `ocr_loops.status` of a quarantined DENIED paper whose denial holds on its merits (the denial check,
#: tools/ocr_loop_fallback.py denial-check, 2026-10-16): it is with the rest of the denied papers, its
#: damage on record (`ocr_loops.denial_check`). NOT held: no lane repairs it and no stage waits on it.
KNOWN_DAMAGE = "known_damage"


def held(record: dict) -> bool:
    """Is the document held for its OCR loops (waiting for repair, or quarantined)?"""
    return (record.get("ocr_loops") or {}).get("status") in HELD_STATES


def lane_may_take(record: dict) -> bool:
    """May a downstream lane take this record? Not a DUPLICATE (`duplicate_of`: the same work under a second
    identity, whose twin carries the paper) and not HELD for its OCR loops (it waits for the repair).
    """
    return not record.get("duplicate_of") and not held(record)


def repack_after_patch(record: dict) -> bool:
    """A released translated paper whose pack was cut from English made of the damaged source: the
    translate drain's patch of the repaired chunks queues its repack (agent/actions/ocr_loop_actions.py).
    """
    st = record.get("ocr_loops") or {}
    return st.get("status") == "released" and bool(st.get("repack_after_patch"))


def patch_before_review(record: dict) -> bool:
    """An UNREVIEWED translated paper owed a translation patch -- a released denial re-armed for review.
    Its review reads the English, so the patch of the repaired chunks goes first (the curate stage waits,
    the translate drain patches it before any acceptance; cf. translate_before_review).
    """
    return (
        bool(record.get("retranslate"))
        and bool(record.get("translated"))
        and not record.get("review_status")
    )


def marker_pages(md: str) -> list[int]:
    """0-based page indices (PAGE_SEP pages) that carry a marker."""
    return [i for i, pg in enumerate(md.split(PAGE_SEP)) if MARKER_RE.search(pg)]


def hold_state(md: str, now: str | None = None) -> dict | None:
    """The `ocr_loops` value that holds a document with markers, or None when it has none."""
    pages = marker_pages(md)
    if not pages:
        return None
    return {"status": "held", "pages": pages, "markers": len(MARKER_RE.findall(md)),
            "at": now or datetime.now(timezone.utc).isoformat()}  # fmt: skip


async def hold_on_booking(effects: Any, rec: dict) -> None:
    """Set the hold on an extraction row about to be booked (mutates `rec`). A row whose document is not
    usable text, or that a repair already released, is left alone; never raises (a booking must land).
    """
    try:
        if rec.get("extraction_status") not in USABLE_EXTRACTION:
            return
        if (rec.get("ocr_loops") or {}).get("status") == "released":
            return
        fc = await effects.read_file(str(rec.get("md_path") or ""))
        state = hold_state(fc.content) if getattr(fc, "exists", False) else None
        if state:
            rec["ocr_loops"] = state
    except Exception:  # noqa: BLE001
        import logging

        logging.getLogger(__name__).exception(
            "ocr_loops: hold check failed for %s", rec.get("paper_key")
        )


# ── the splice ───────────────────────────────────────────────────────

_TAG = re.compile(r"<[^>]+>")
#: Scripts written without spaces (kana, Han, Hangul): one token per character. As words, a whole
#: clause was one token, and a single character the two readers disagree on lost every anchor
#: ("the backup read shares no stretch of text", a Japanese thesis, 2026-10-16).
_CJK = "\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\uff66-\uff9f"
_CJK_RE = re.compile(f"[{_CJK}]")
_TOKEN = re.compile(f"[{_CJK}]|(?:(?![{_CJK}])[^\\W_])+(?:[.,][0-9]+)*", re.UNICODE)
#: Lines OvisOCR2 writes that paddle's layout stage drops as furniture: page numbers ("8", "8 of 25"),
#: download/licence banners (anywhere in the line: "21562202: 2006, E2. Downloaded from https://..."),
#: and DOI/URL-only lines.
_FURNITURE = re.compile(
    r"^\s*(?:\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?|https?://\S+|doi:?\s*10\.\S+)\s*$"
    r"|downloaded (?:via|from|by)\b|terms and conditions|creative commons licen[cs]e|all rights reserved",
    re.IGNORECASE,
)
#: Paddle's own markup next to a shared block that a cut must not take: closing tags just after the block
#: before the marker, opening tags just before the block after it.
_CLOSERS_AHEAD = re.compile(r"(?:\s*</[a-z]+>)*", re.IGNORECASE)
_OPENERS_BEHIND = re.compile(r"(?:<[a-z]+\b[^>]*>\s*)+$", re.IGNORECASE)
#: Structure-closing tags a backup tail starts with when the anchor sat inside its last table cell.
_LEADING_CLOSERS = re.compile(
    r"^(?:\s*</(?:td|th|tr|table|tbody|thead)>)+", re.IGNORECASE
)
ANCHOR = 4  # tokens that must match exactly on each side of the marker
#: The longest paddle passage a splice may remove without a shared block after it: what the judge sees whole.
TAIL_REVIEWABLE = 1500
#: The raw text kept on each side of a place for the judge (`repair_brief` shows the nearest CONTEXT_CHARS
#: of it that is text). Raw characters undercounted it: a figure's caption, image tag and blank lines took
#: the whole 600-character AFTER window, and the judge ruled the next paragraph "missing" (jrs.1901,
#: 2026-10-16).
CONTEXT_WINDOW = 2400
CONTEXT_CHARS = 400
#: Page FURNITURE in a backup read (2026-10-16: 21 of the judge's 90 rejections were a running footer or
#: header spliced into the text -- "Atmos. Chem. Phys., 24, 6883-6910, 2024", "FACULTAD DE CIENCIAS EXACTAS |
#: UNLP", a roman page number). OvisOCR2 reads it, paddle's layout stage drops it, and in every case it sat in
#: the read's top or bottom ZONE_LINES. A zone line is furniture when it is a bare page number or a
#: _FURNITURE line, or when the same line (digits aside) recurs in the zone of another page read of the
#: document (`furniture_lines`: running heads and feet repeat; body text does not).
ZONE_LINES = 3
#: A line of dashes alone: the page separator's shape. Inside a page it split the page in two (a table
#: legend's "— : non déterminer", a reference list's ditto dash; 2026-10-16 audit).
BARE_DASH_LINE = re.compile(r"(?m)^[ \t]*-{3,}[ \t]*$")
_PAGE_NO = re.compile(
    r"(?:page\s+)?(?:\d{1,4}|[ivxlcdm]{1,7})(?:\s*(?:of|/)\s*\d{1,4})?", re.IGNORECASE
)


def _norm_line(line: str) -> str:
    return " ".join(line.split()).lower()


def _fold(norm: str) -> str:
    return "#:" + re.sub(r"\d+", "#", norm)


def zone_lines(read: str) -> list[str]:
    """The first and last ZONE_LINES non-empty lines of a page read, stripped (tables and image tags aside:
    they are content wherever they sit)."""
    lines = [
        ln.strip()
        for ln in read.splitlines()
        if ln.strip() and "<t" not in ln and "<img" not in ln
    ]
    return (
        lines[:ZONE_LINES] + lines[-ZONE_LINES:]
        if len(lines) > 2 * ZONE_LINES
        else lines
    )


def furniture_lines(reads: dict[int, str] | list[str]) -> frozenset[str]:
    """Zone lines recurring in the zones of two DIFFERENT page reads ({PDF page index: read}).

    Exactly (whitespace and case aside), or differing only in ONE number that moves by the pages
    between the reads -- an inline page number ("... / Page 6 / ..."). A number that moves otherwise
    is content: "Plot for Hole ID=8. HARC080" captions one plot per page."""
    paged = isinstance(reads, dict)
    if not paged:
        reads = dict(enumerate(reads))
    exact: dict[str, set[int]] = {}
    folded: dict[str, list[tuple[int, list[int]]]] = {}
    for page, read in reads.items():
        for ln in zone_lines(read):
            if not 3 <= len(ln) <= 200:  # a panel label ("a", "b") recurs as content
                continue
            n = _norm_line(ln)
            exact.setdefault(n, set()).add(page)
            folded.setdefault(_fold(n), []).append(
                (page, [int(x) for x in re.findall(r"\d+", n)])
            )
    out = {k for k, v in exact.items() if len(v) >= 2}
    if paged:
        for k, seen in folded.items():
            for a, (pa, na) in enumerate(seen):
                for pb, nb in seen[a + 1 :]:
                    diff = [(x, y) for x, y in zip(na, nb) if x != y]
                    if (
                        pa != pb
                        and len(na) == len(nb)
                        and len(diff) == 1
                        and diff[0][1] - diff[0][0] == pb - pa
                    ):
                        out.add(k)
    return frozenset(out)


def _drop_furniture(seg: str, backup: str, furniture: frozenset[str]) -> str:
    zone = set(zone_lines(backup))
    keep = []
    for ln in seg.split("\n"):
        s = ln.strip()
        n = _norm_line(s)
        if s in zone and (
            _PAGE_NO.fullmatch(s)
            or _FURNITURE.search(s)
            or n in furniture
            or _fold(n) in furniture
        ):
            continue
        keep.append(ln)
    return "\n".join(keep)


def word_loops(text: str) -> list[dict]:
    """The loops in `text` whose repeated unit carries WORDS (tags aside). A run of symbols or numbers is
    content often enough to leave to the judge: a code listing's %%%% comment banners, a data file's
    ++++ separator and dot elisions, a table's repeated 0.000 values (2026-10-16: two restorations and
    several backup reads refused as "looping" on exactly these)."""
    return [
        s
        for s in L.find_loops(text)
        if re.search(r"[^\W\d_]{2,}", _TAG.sub(" ", s["unit"]))
    ]


def _tokens(text: str) -> list[tuple[str, int, int]]:
    """(normalized token, start, end) over the text with tags blanked (offsets stay the text's)."""
    blanked = _TAG.sub(lambda m: " " * len(m.group()), text)
    return [(m.group().lower(), m.start(), m.end()) for m in _TOKEN.finditer(blanked)]


@dataclass
class Splice:
    ok: bool
    page: str = ""  # the repaired page text (marker gone)
    inserted: str = ""  # what came from the backup read
    mode: str = ""  # "prose" | "table"
    why: str = ""  # when not ok
    meta: dict = field(default_factory=dict)


def _enclosing_table(page: str, at: int) -> tuple[int, int] | None:
    start = page.rfind("<table", 0, at)
    if start < 0 or page.rfind("</table>", 0, at) > start:
        return None
    end = page.find("</table>", at)
    return (start, end + len("</table>")) if end >= 0 else None


_TABLE_RE = re.compile(r"<table\b.*?</table>", re.S | re.I)


def _splice_table(page: str, span: tuple[int, int], m: re.Match, backup: str) -> Splice:
    """Replace paddle's table holding the marker with the backup's matching table: the one sharing most of
    the paddle table's words, or -- when the paddle table has almost none left (a grid of empty cells whose
    styling looped) -- the backup table at the same position among the page's tables."""
    ts, te = span
    ours = {t for t, _, _ in _tokens(MARKER_RE.sub(" ", page[ts:te]))}
    tables = [bm.group() for bm in _TABLE_RE.finditer(backup)]
    best, best_score, how = None, 0.0, "overlap"
    for t in tables:
        theirs = {x for x, _, _ in _tokens(t)}
        if ours and theirs:
            score = len(ours & theirs) / len(ours)
            if score > best_score:
                best, best_score = t, score
    if best_score < 0.5:
        # paddle's table kept too few of its own words to match on (a grid of empty cells whose styling
        # looped leaves the style words as "text"): fall back to the backup table at the same position,
        # when both reads hold the same number of tables. The judge sees the result either way.
        ordinal = len(_TABLE_RE.findall(page[:ts]))
        if ordinal < len(tables) and len(tables) == len(_TABLE_RE.findall(page)):
            best, how = tables[ordinal], "position"
    if best is None or (best_score < 0.5 and how != "position"):
        return Splice(
            False,
            why=f"no backup table matches the marked one (best overlap {best_score:.2f})",
        )
    if word_loops(best):
        return Splice(False, why="the backup's table loops too")
    return Splice(True, page=page[:ts] + best + page[te:], inserted=best, mode="table",
                  meta={"table_match": how, "table_overlap": round(best_score, 3), "seg_at": ts,
                        "before": page[max(0, ts - CONTEXT_WINDOW):ts], "after": page[te:te + CONTEXT_WINDOW]})  # fmt: skip


def _anchors(words: list[str]) -> bool:
    """At least ANCHOR words of shared text (a CJK character counts half)."""
    return sum(0.5 if _CJK_RE.fullmatch(w) else 1.0 for w in words) >= ANCHOR


def _aligned_blocks(pw: list[str], bw: list[str]) -> list[tuple[int, int, int]]:
    """Matching blocks (paddle index, backup index, size) of at least ANCHOR tokens, in page order
    (a CJK character weighs half a word: 8 of them anchor)."""
    import difflib

    sm = difflib.SequenceMatcher(None, pw, bw, autojunk=False)
    return [
        (a, b, n) for a, b, n in sm.get_matching_blocks() if _anchors(pw[a : a + n])
    ]


def splice(page: str, backup: str, furniture: frozenset[str] = frozenset()) -> Splice:
    """Repair the FIRST marker on `page` from `backup` (the same page read by the backup reader).

    Prose, by GLOBAL ALIGNMENT (2026-10-16): paddle's page and the backup read are aligned token by token
    (difflib); the last block of at least ANCHOR tokens both reads share BEFORE the marker and the first one
    AFTER it bound the damage. Paddle's text between them -- the marker, the loop unit the collapse kept,
    any hallucination or duplication paddle drifted into around it -- is replaced by the backup's text
    between them. Nearest-window anchoring was tried first and matched common phrases ("with the formation
    of the") INSIDE paddle's hallucination, leaving invented words in place. No shared block after the
    marker (end of page): the backup's tail, furniture dropped. Nothing between the blocks: an empty splice
    -- the marker sat on junk paddle appended after a correct read. A marker inside a table:
    `_splice_table`."""
    m = MARKER_RE.search(page)
    if not m:
        return Splice(False, why="no marker on the page")
    span = _enclosing_table(page, m.start())
    if span:
        return _splice_table(page, span, m, backup)
    ptoks = _tokens(MARKER_RE.sub(lambda x: " " * len(x.group()), page))
    btoks = _tokens(backup)
    pw, bw = [t for t, _, _ in ptoks], [t for t, _, _ in btoks]
    at_marker = sum(
        1 for _, s, _ in ptoks if s < m.start()
    )  # paddle tokens before the marker
    blocks = []
    for a, b, n in _aligned_blocks(pw, bw):
        if a < at_marker < a + n:
            # the reads agree straight across the marker: no word was lost there (a contents page whose
            # dot leaders paddle read as a run of "∗∗", 2026-10-16) -- split the block into the two anchors
            # -- each half an anchor in its own right, or it is no anchor at all (one shared character
            # either side is chance: "た" ends both "評価した" and "あった")
            k = at_marker - a
            blocks += [
                h
                for h in ((a, b, k), (at_marker, b + k, n - k))
                if _anchors(pw[h[0] : h[0] + h[2]])
            ]
        else:
            blocks.append((a, b, n))
    before = [blk for blk in blocks if blk[0] + blk[2] <= at_marker]
    after = [blk for blk in blocks if blk[0] >= at_marker]
    if not before and not after:
        return Splice(
            False, why="the backup read shares no stretch of text with paddle's page"
        )
    lb = before[-1] if before else None
    fa = next((blk for blk in after if lb is None or blk[1] >= lb[1] + lb[2]), None)
    if after and fa is None:
        return Splice(
            False,
            why="the backup's text after the marker comes before its text before it",
        )
    if fa is None and len(page[m.end() :].strip()) > TAIL_REVIEWABLE:
        # Tail mode replaces ALL of paddle's text after the marker. Whether that text is the loop's own
        # hallucination (a dielectric thesis: "The case is being written by the same parties...", rightly
        # replaced) or real text the backup misread (a Russian page) only the page image tells, so the
        # judge decides -- but only over a REMOVED passage short enough for it to see whole.
        return Splice(False, why="paddle's text after the marker has no counterpart in the backup read "
                                 "and is too long to put before the judge")  # fmt: skip
    if lb:
        cut_before, seg_start = ptoks[lb[0] + lb[2] - 1][2], btoks[lb[1] + lb[2] - 1][2]
        # never cut paddle's own structure: closing tags right after the shared block stay (the AGU page
        # lost its table's </td></tr></table> before this)
        cut_before += len(_CLOSERS_AHEAD.match(page, cut_before).group())
        cut_before = min(cut_before, m.start())
    else:
        cut_before, seg_start = 0, 0
    if fa:
        cut_after, seg = ptoks[fa[0]][1], backup[seg_start : btoks[fa[1]][1]]
        opener = _OPENERS_BEHIND.search(page, 0, cut_after)
        if opener and opener.start() >= m.end():
            cut_after = (
                opener.start()
            )  # and paddle's opening tags right before the next shared block
    else:
        cut_after = len(page.rstrip())
        lines = _LEADING_CLOSERS.sub("", backup[seg_start:]).splitlines()
        seg = "\n".join(ln for ln in lines if not _FURNITURE.search(ln))
    seg = _drop_furniture(seg, backup, furniture)
    seg = BARE_DASH_LINE.sub(
        "—", seg
    )  # never the page separator's shape (OvisOCR2 writes rules as ---)
    if page[:cut_before].count("<table") == page[:cut_before].count("</table>"):
        seg = _LEADING_CLOSERS.sub("", seg)
    seg = seg.strip()
    if seg and word_loops(seg):
        return Splice(False, why="the backup loops at the same place")
    head, tail = page[:cut_before], page[cut_after:]
    joiner_l = "" if not seg or head.endswith(("\n", " ")) else " "
    joiner_r = "" if not seg or tail.startswith(("\n", " ")) else " "
    dropped = (
        page[cut_before : m.start()].strip()[-TAIL_REVIEWABLE:]
        + " [loop] "
        + page[m.end() : cut_after].strip()[:TAIL_REVIEWABLE]
    ).strip()
    return Splice(True, page=head + joiner_l + seg + joiner_r + tail, inserted=seg, mode="prose",
                  meta={"anchored_before": lb is not None, "anchored_after": fa is not None,
                        "seg_at": len(head) + len(joiner_l),  # where `inserted` starts in `page`
                        "paddle_dropped": dropped, "before": head[-CONTEXT_WINDOW:], "after": tail[:CONTEXT_WINDOW]})  # fmt: skip


def repair_page(
    page: str, backup: str, furniture: frozenset[str] = frozenset()
) -> tuple[str, list[Splice]]:
    """Every marker on one page, in turn. Stops at the first that cannot be spliced (the page is then
    returned unrepaired with that Splice last). `furniture`: `furniture_lines` of the document's reads.
    """
    done: list[Splice] = []
    cur = page
    while MARKER_RE.search(cur):
        s = splice(cur, backup, furniture)
        done.append(s)
        if not s.ok:
            return page, done
        cur = s.page
    return cur, done


# ── the judge ────────────────────────────────────────────────────────

JUDGE_BRIEF = """You are checking OCR repairs in a scientific document. Read `repair.md` in this directory; each
place's heading names its page image (`page_<N>.png`), which you also read. Then answer.

The first OCR pass looped at the places marked in repair.md, and its text there was lost. A second reader
re-read the page; repair.md shows, for each place, the first pass's text just BEFORE, the first pass's text
the repair REMOVED there (the loop's own hallucination, usually), what was INSERTED from the second reader
(sometimes nothing), and the first pass's text just AFTER.

For EACH place, compare with the page image:
  - "complete": BEFORE + INSERTED + AFTER read on as the page does; nothing the page shows there is missing.
    Nothing inserted is also complete when the page shows nothing between BEFORE and AFTER.
  - "incomplete": the page shows text, values or table rows there that are still missing -- including
    anything in REMOVED that the page really shows and INSERTED does not carry.
  - "wrong": the inserted text is not what the page shows there (another passage, invented, garbled), or
    it adds page furniture (running headers, page numbers, download banners) mid-text.
Also say what the first pass's loop was: "junk_after_read" (the page has nothing there; the loop was
appended after correctly read content), "genuine_repetition" (the page really repeats: empty cells,
identical values), or "real_loop" (content was lost).

Do not transcribe the page. Answer with ONLY this JSON:
{"places": [{"place": 1, "verdict": "complete|incomplete|wrong", "loop_kind": "junk_after_read|genuine_repetition|real_loop", "note": "<= 20 words"}]}
"""


def _context(text: str, chars: int, *, tail: bool) -> str:
    """The lines of `text` nearest the place (its end when `tail`) holding `chars` characters of text:
    tags and blank space do not count, so markup cannot crowd the next paragraph out of view.
    """
    lines = text.split("\n")
    out, have = [], 0
    for line in reversed(lines) if tail else lines:
        room = chars - have
        if room <= 0:
            break
        weight = len(_TAG.sub("", line).strip())
        if weight > room:
            line, weight = (line[-room:] if tail else line[:room]), room
        out.append(line)
        have += weight
    return "\n".join(reversed(out) if tail else out)


def repair_brief(splices: list[Splice], context_chars: int = CONTEXT_CHARS) -> str:
    """repair.md for the judge: each place's BEFORE / INSERTED / AFTER (tags kept: tables matter)."""
    out = []
    for n, s in enumerate(splices, 1):
        removed = s.meta.get("paddle_dropped") or (
            "(the first pass's whole table)" if s.mode == "table" else ""
        )
        img = f"page_{s.meta['page']}.png, " if s.meta.get("page") else ""
        out.append(f"## Place {n} ({img}{s.mode})\n\nBEFORE:\n```\n{_context(s.meta.get('before', ''), context_chars, tail=True)}\n```\n\n"
                   f"REMOVED:\n```\n{removed or '(nothing but the loop marker)'}\n```\n\n"
                   f"INSERTED:\n```\n{s.inserted or '(nothing)'}\n```\n\nAFTER:\n```\n"
                   f"{_context(s.meta.get('after', ''), context_chars, tail=False)}\n```\n")  # fmt: skip
    return "\n".join(out)


def parse_judgement(text: str, places: int) -> list[dict] | None:
    """The judge's places, or None when the reply is not a judgement for every place."""
    data = decode_braced(text)
    rows = data.get("places") if isinstance(data, dict) else None
    if not isinstance(rows, list) or len(rows) != places:
        return None
    ok = {"complete", "incomplete", "wrong"}
    if any(not isinstance(r, dict) or r.get("verdict") not in ok for r in rows):
        return None
    return rows
