"""Translation drain: non-English extracted markdowns → English, gated.

The lingual verdict (extraction_actions.extract_lingual) preserves faithful
non-Latin extractions whose numerics verified but whose span score measured
English prose that wasn't there. This module owns the follow-up: translate
the markdown chunk-by-chunk on muse's TEXT seats (idle through the
network-bound discovery window; the parallel step mounts this as a branch),
then verify the translation DETERMINISTICALLY before booking it back into
the corpus:

  numeric preservation ≥ TRANSLATE_MIN_NUMERIC — numbers are
      language-invariant, so a faithful translation keeps the source's
      numeric tokens (the same anchor extract_batch and the curator's
      grounding_check stand on);
  <img> tag count equality — figtext anchoring must survive;
  repetition run-length guard — the degeneration check, because a looped
      decode preserves every number and would pass the anchor;
  length-ratio sanity — a translation that halved or tripled the text
      did something other than translate.

Pass → extraction_status "extracted" + md_en_path (+ translated flag): the
paper enters the curator like any other, and build_curator_doc prefers the
English markdown.

BANK AND REPAIR (operator ruling 2026-09-17: follow the OCR drain's policy,
which works). The drain is bounded, resumable work that never retires a
document for one bad segment:
  * every chunk that translates is BANKED as it lands (databank/translations/
    <key>.parts.jsonl); every chunk that fails is RECORDED there too, with its
    reason, and retried on later rounds BEHIND the chunks never tried;
  * a chunk past _CHUNK_MAX_FAILURES waits for the SALVAGE pass, which
    re-translates it in _SALVAGE_PIECES smaller pieces; what still fails is
    kept in the source language behind gap markers, and the gaps are listed
    in translation_quality.gaps for a repair pass;
  * the paper's attempt counter advances only on a round that banks NOTHING
    (or on a failed assembly gate → warmer epoch); a paper is retired
    (translate_failed) only when nothing of it ever translated, or when more
    than _GAP_MAX_FRACTION of its chunks would be gaps. The bank is kept in
    both cases — that is what "banked for repair" means.
Before this policy an attempt was any round that hit a chunk error, so a
33-chunk paper died on its third round with 15 chunks never tried; of 144
retired papers, 64 had one failing chunk and 28 were over 90 % banked.
Mission-clean throughout: markdown + databank writes only.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import time
from pathlib import Path

from agent.bibliography import (
    BIBLIOGRAPHY_HEADING,
    bibliography_spans,
    strip_bibliography,
)

from agent import ocr_loops
from agent.models import StepInput, StepOutput
from agent.paths import pdf_extract_lib
from agent.language import (
    _IMG_TAG_RE,
    _TABLE_BLOCK_RE,
    _output_language_problem,
    _strip_img_tags,
    foreign_passage,
    strip_table_decoration,
)

from agent.actions.drain_lane import decline
from agent.knobs import knob
from agent.markdown_fence import unwrap_fence
from agent.databank import (
    append_extraction_records,
    append_records,
    append_text,
    read_databank,
    write_text,
)
from agent.fsio import atomic_write_text

logger = logging.getLogger(__name__)

# Numeric tokens: the OCR tool's (tools/pdf_extract/extraction_lib.py).
_NUM_RE = pdf_extract_lib("extraction_lib").NUM_RE
_IMG_RE = re.compile(r"<img\b", re.IGNORECASE)

# Chunk target in characters (~3k tokens at ~4 chars/token): fits a turn
# inside the 32k shared cell beside the static head and a sibling seat.
_CHUNK_CHARS = 12_000
# Concurrent translation turns — 2 of the 4 batched seats; discovery's own
# refine_queries turn and the engine's slack keep the rest.
_TRANSLATE_SEATS = 2


def _lane_seats(effects) -> int:
    """Chunks a round sends at once: the lane's route `seats` when it declares
    one (the 3060 box's translate route serves ONE stream -- a second request
    only queues there toward a timeout), else _TRANSLATE_SEATS."""
    from agent.effects.route import lane_route

    route = lane_route(effects)
    try:
        return (
            max(1, int(route.get("seats") or 0))
            if route.get("seats")
            else _TRANSLATE_SEATS
        )
    except (TypeError, ValueError):
        return _TRANSLATE_SEATS


# Language-code → name for the prompt's source hint. Codes the corpus has
# actually produced (the extraction-side stopword vote + catalog metadata);
# an unknown code passes through verbatim — a code beats "cyrillic"-by-bug.
# The page-one triage judge answers with a NAME and books the code through
# this table too (preocr_triage.language_code), so it is the one list.
_LANGUAGE_NAMES = {
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "pt": "Portuguese",
    "de": "German",
    "it": "Italian",
    "ru": "Russian",
    "ja": "Japanese",
    "zh": "Chinese",
    "ko": "Korean",
    "el": "Greek",
    "pl": "Polish",
    "cs": "Czech",
    "sk": "Slovak",
    "uk": "Ukrainian",
    "bg": "Bulgarian",
    "sr": "Serbian",
    "hr": "Croatian",
    "ro": "Romanian",
    "hu": "Hungarian",
    "nl": "Dutch",
    "sv": "Swedish",
    "no": "Norwegian",
    "da": "Danish",
    "fi": "Finnish",
    "ca": "Catalan",
    "tr": "Turkish",
    "id": "Indonesian",
    "ms": "Malay",
    "vi": "Vietnamese",
    "th": "Thai",
    "ar": "Arabic",
    "fa": "Persian",
    "he": "Hebrew",
    "hi": "Hindi",
}

#: 0.98 -> 0.95 (operator ruling 2026-10-03). Of 18 accepted papers booked
#: pack_failed on a failed translation, ~10 had translated correctly and lost
#: only furniture the translator legitimately reformats (citation markers,
#: affiliation superscripts, journal lines, an unmatched reference list).
#: With reference SECTIONS excluded (agent/bibliography.py), 0.95 passed
#: every correct one but two furniture-only papers (0.926, 0.937) and none
#: of the genuine failures -- 0.93 would have let a 9 %-data-loss paper
#: (0.936) through.
TRANSLATE_MIN_NUMERIC = 0.95
# Per-chunk retry threshold — looser than the assembly bar on purpose: a
# chunk is a small sample (a few dozen tokens), so one boundary artifact
# shouldn't force a retry; the assembly gate still holds 0.98 overall.
_CHUNK_MIN_NUMERIC = 0.95
# Three, counting error-ended rounds (operator ruling 2026-09-04): a paper
# that has not converged after its third attempt is marked translate_failed
# with the reason, so a human can clear it, and never re-selected.
TRANSLATE_MAX_ATTEMPTS = 3
# Output budget per source TOKEN, applied when the server's tokenizer
# answers (context_fit.engine_counts). The honest
# expectation for a translation is ~1.0x source tokens across this
# corpus's scripts; the one large stream observed running to completion
# (2026-08-19) generated 0.70x. 1.5 covers both with real headroom, and
# a truncated output is the worse failure — it drops trailing numbers,
# fails the numeric gate, and burns one of the paper's two attempts.
_TRANSLATE_OUT_MARGIN = 1.5
# Length-ratio sanity band for translated/source text (whitespace-free).
_RATIO_MIN, _RATIO_MAX = 0.4, 2.5
_MAX_REPEAT_WORDS = 200

# ── Bank-and-repair knobs (see the module docstring) ──────────────────
#: Recorded failures a chunk may collect (across rounds, within one epoch)
#: before it stops being retried whole and waits for the salvage pass.
_CHUNK_MAX_FAILURES = 3
#: SOURCE-LOOP COLLAPSE (2026-09-19). A chunk whose SOURCE carries a degenerate
#: OCR run — one phrase dozens of times back to back — is translated faithfully
#: and then killed by the engine's repetition guard (12 exact repeats of a
#: short period, ~50–60 words), on every model: muse's degenerate aborts sat
#: on sources with a median distinct-n-gram ratio of 0.30 vs 0.89 for banked
#: chunks, and the 27B reproduced both of its failures on such sources. The
#: OCR census leaves runs up to 200 words in the text by design (whole-
#: document ruin was the question there). So collapse_source_loops collapses
#: PROSE runs longer than ocr_loop_lib.LOOP_WORDS (40) words into the
#: extraction marker before prompting, and the paper is judged against the
#: collapsed source. Chunk boundaries and the parts bank stay bound to the
#: ORIGINAL text. Markup units are never collapsed (ocr_loop_lib.prose_unit):
#: measured over the 2026-09-19 queue, 3,249 of 4,664 runs over 40 words were
#: the repeated cell attribute of ordinary HTML tables and 81 the
#: figure-removed marker. Scripts without spaces (CJK) are invisible to the
#: word census; ocr_loop_lib's character pass (a unit of at least LOOP_CHARS
#: characters, LOOP_CHAR_REPS times back to back) is the same loop in another
#: alphabet.
#: The salvage pass re-cuts a failing chunk into this many smaller pieces.
_SALVAGE_PIECES = 3
#: A paper whose gaps would exceed this share of its chunks is retired
#: instead of booked — the pack must be (mostly) English.
_GAP_MAX_FRACTION = 0.5
#: A PATCH books with at most this many gap chunks (operator, 2026-10-05:
#: "keep the good chunks and flag the bad for inspection"). The five patches
#: that stalled were each one or two chunks an OCR loop, a run of sample
#: labels, author bios or a number-only table would not let through, in
#: papers of 8-397 chunks; all-or-nothing threw the rest away. More gaps
#: than this still keeps the English already on disk.
_PATCH_MAX_GAPS = 2
_GAP_OPEN = (
    "<!-- translation gap: chunk {idx} of {n} kept in the source language "
    "({reason}) -->"
)
_GAP_CLOSE = "<!-- end translation gap -->"

_TRANSLATE_CLAIMS: set[str] = set()
# Papers whose last round ended in CHUNK failure(s). Selection is
# finish-first by design — "a partially translated paper keeps being
# selected until it completes" — and until 2026-09-04 attempts advanced
# only at ASSEMBLY, so a chunk that failed every retry re-selected its
# paper forever without burning an attempt (live 2026-08-19: one
# degenerating 12.6k-token chunk held the lane for hours while 87 eligible
# papers sat at zero attempts; live 2026-09-03/04: two such chunks, 297
# aborted streams). Deferral ORDERS the pool — deferred papers sort LAST,
# not out, and banked parts survive — while the attempt cap BOUNDS the
# loop: an error-ended round now counts as an attempt too. In-process on
# purpose, like the claims set — a restart forgiving all deferrals is the
# right amnesty.
_TRANSLATE_DEFERRED: set[str] = set()
# Papers whose markdown could not be read, set aside for this process.
# Selection is deterministic, so a DECLINE on an unreadable paper handed the
# same head to every lane in turn (live 2026-10-14: one accepted row whose
# md_path was databank-relative, "markdown/<key>.md", sat second in the order
# all night -- 5,348 instant declines against 23 working rounds, and every
# paper ranked behind it waited; the bad form came from
# dev/rearm_translation_cohort.py, 2026-08-29). In-process like the claims:
# a restart re-tries the read once, and a repaired md_path is picked up.
_TRANSLATE_UNREADABLE: set[str] = set()


def collapse_source_loops(text: str) -> tuple[str, dict]:
    """Collapse degenerate OCR loops in a SOURCE chunk before translation.

    Two passes: the extraction census for word-periodic prose runs over
    ocr_loop_lib.LOOP_WORDS (markup excluded via ocr_loop_lib.prose_unit),
    then ocr_loop_lib's character-periodic pass for the runs the word census
    cannot see (CJK).
    Returns (text, {"words": n, "chars": n}) — what was cut, for provenance.
    """
    from agent.actions.extraction_actions import collapse_degenerate_runs

    L = ocr_loops.L
    out, words = collapse_degenerate_runs(
        text, limit=L.LOOP_WORDS, unit_filter=L.prose_unit
    )
    chars = 0

    def _sub(m: re.Match) -> str:
        nonlocal chars
        unit = m.group(1)
        if not L.prose_unit(unit):
            return m.group(0)
        reps = len(m.group(0)) // len(unit)
        chars += len(m.group(0)) - len(unit)
        return unit + (
            f"*[degenerate OCR run collapsed: {reps - 1} repeats of "
            f"{unit[:40]!r} — content at this location was not read]*"
        )

    out = L._CHAR_LOOP_RE.sub(_sub, out)
    return out, {"words": words, "chars": chars}


def chunk_markdown(md: str, target_chars: int = _CHUNK_CHARS) -> list[str]:
    """Split on paragraph boundaries into ~target_chars chunks.

    Paragraph blocks are never split (tables and fenced blocks live inside
    one block), so reassembly with "\\n\\n" is identity on the source."""
    blocks = md.split("\n\n")
    chunks: list[str] = []
    cur: list[str] = []
    size = 0
    for block in blocks:
        if cur and size + len(block) > target_chars:
            chunks.append("\n\n".join(cur))
            cur, size = [], 0
        cur.append(block)
        size += len(block) + 2
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks


# Reference-section headings across the corpus's languages. Character-level
# \s* because CJK journals typeset headings with inter-character spacing
# ("参 考 文 献", "文 献" — both live in this corpus).
# The reference-list heading lives in agent/bibliography.py (one definition).
_REFS_HEADING_RE = BIBLIOGRAPHY_HEADING


def strip_reference_section(md: str) -> str:
    """Body of the document: everything before the reference-list heading.

    THE GATE WAS MEASURING FURNITURE (the extraction-gate lesson, recurred):
    on the live failures, up to 69% of a paper's numeric tokens were
    reference-list years/volumes/pages/DOIs, weighed identically to
    measurement values — so a translator reformatting citations failed the
    0.98 bar while preserving every number the curator will ever ground
    against. The verdict must score the BODY. When no heading matches, the
    full text stands (over-stripping would blind the gate for real)."""
    return strip_bibliography(md)


def _numeric_preservation(src: str, out: str) -> float:
    """Fraction of the source BODY's numeric tokens present in the output.

    The source is stripped of its reference section (furniture — see
    strip_reference_section); the output is searched in FULL, so a
    translation keeping its references can only gain, never lose."""
    src_tokens = _NUM_RE.findall(strip_reference_section(src))
    if not src_tokens:
        return 1.0
    out_compact = re.sub(r"[\s,]", "", out)
    hit = sum(1 for t in src_tokens if t.lstrip("-") in out_compact)
    return hit / len(src_tokens)


def _max_repeat_words(text: str, max_period: int = 12) -> int:
    """Longest back-to-back repeated word block (degeneration signal).
    Simplified mirror of tools/pdf_extract/extract_batch.py."""
    words = text.split()
    best = 0
    for period in range(1, max_period + 1):
        run = 0
        for i in range(period, len(words)):
            if words[i] == words[i - period]:
                run += 1
                if run + period > best:
                    best = run + period
            else:
                run = 0
    return best


_FIG_NUM_RE = re.compile(r"(?:Fig(?:ure)?\.?|図|Table|Tab\.|表)\s*(\d+)", re.IGNORECASE)


def reinsert_missing_imgs(src: str, out: str) -> tuple[str, int]:
    """Put back the ``<img>`` blocks a translator dropped. Returns (text, n).

    Measured 2026-09-19 over the retired papers: every one of 20 dropped tags
    sat in the same structure — a centred ``<div>`` holding only the image,
    followed by a centred ``<div>`` holding "Fig. N …" — and the caption was
    translated while the image-only div vanished, on muse and on the 27B
    alike. The census only counts tags, so the fix is mechanical: each
    missing tag goes back as its own centred block, placed before the
    translated caption that carries the same figure/table number when one
    is found within 400 characters after the tag in the source, else at the
    end of the chunk. Never removes anything; idempotent when nothing is
    missing. Best-of-bank reassembly rescued 7 of 11 retired papers with
    this alone (6 of them purely on tags)."""
    src_tags = _IMG_TAG_RE.findall(src)
    out_tags = _IMG_TAG_RE.findall(out)
    if not src_tags or len(out_tags) >= len(src_tags):
        return out, 0
    have: dict[str, int] = {}
    for t in out_tags:
        have[t] = have.get(t, 0) + 1
    added = 0
    for tag in src_tags:
        if have.get(tag, 0) > 0:
            have[tag] -= 1
            continue
        pos = src.find(tag)
        after = src[pos + len(tag) : pos + len(tag) + 400]
        block = f'<div style="text-align: center;">{tag}</div>'
        placed = False
        m = _FIG_NUM_RE.search(after)
        if m:
            num = re.escape(m.group(1))
            cap = re.search(
                r"(?:Fig(?:ure)?\.?|図|Table|Tab\.|表)\s*%s(?!\d)" % num,
                out,
                re.IGNORECASE,
            )
            if cap:
                ls = out.rfind("\n", 0, cap.start()) + 1
                out = out[:ls] + block + "\n\n" + out[ls:]
                placed = True
        if not placed:
            out = out.rstrip() + "\n\n" + block + "\n"
        added += 1
    return out, added


_TABLE_OPEN_RE = re.compile(r"<table\b", re.IGNORECASE)
_TABLE_CLOSE_RE = re.compile(r"</table\s*>", re.IGNORECASE)
_TABLE_ROW_RE = re.compile(r"<tr\b", re.IGNORECASE)


def table_problem(src: str, out: str) -> str:
    """'' when the English carries the source's HTML tables whole: none cut
    off, none dropped or merged, every table with its rows (in order).

    WHY (audit 2026-10-05): 43 of 531 translated papers had fewer table rows
    than their source. 33 of them -- 84 % of the 520 rows -- were a chunk's
    output stopping MID-TABLE, mid-tag (`<tr><td>Cl II</td` and then the next
    chunk's prose); two dropped a whole table with its caption (one the cell
    dimensions of BaZnGeO4 at five temperatures). None was a superfluous row
    pruned. The numeric checks miss it in number-dense papers. Tables are
    reliable HTML out of OCR, so the structure itself is the check."""
    s_open, s_close = len(_TABLE_OPEN_RE.findall(src)), len(
        _TABLE_CLOSE_RE.findall(src)
    )
    o_open, o_close = len(_TABLE_OPEN_RE.findall(out)), len(
        _TABLE_CLOSE_RE.findall(out)
    )
    if o_open - o_close > s_open - s_close:
        return SpanProblem("table cut off (unclosed <table>)", "table")
    if o_open != s_open:
        return SpanProblem(f"tables {o_open} != source {s_open}", "table")
    if s_open != s_close:
        return ""  # the source's own markup is broken: counts are all we can hold
    s_rows = [len(_TABLE_ROW_RE.findall(t)) for t in _TABLE_BLOCK_RE.findall(src)]
    o_rows = [len(_TABLE_ROW_RE.findall(t)) for t in _TABLE_BLOCK_RE.findall(out)]
    if s_rows != o_rows:
        return SpanProblem(f"table rows {sum(o_rows)} != source {sum(s_rows)}", "table")
    return ""


class SpanProblem(str):
    """A span verdict: the reason as text (what parts files and logs carry)
    and its ``kind``: "img", "table", "numeric", "language" or "truncated"."""

    def __new__(cls, text: str, kind: str) -> "SpanProblem":
        problem = super().__new__(cls, text)
        problem.kind = kind
        return problem


#: Span verdicts never banked: they lose content -- or keep the wrong
#: language -- where no gate downstream can see it (see translate_text).
BLOCKING_KINDS = frozenset({"truncated", "table", "language"})


def blocks_banking(problem: str) -> bool:
    """The span verdict ``problem`` keeps its chunk out of the bank."""
    return getattr(problem, "kind", "") in BLOCKING_KINDS


class _ChunkRefused(RuntimeError):
    """translate_text refused to bank its span; ``problem`` is the verdict."""

    def __init__(self, problem: SpanProblem) -> None:
        super().__init__(problem)
        self.problem = problem


class _ServerFault(RuntimeError):
    """The wire or the server failed the call (FailureKind.server_side): it
    says nothing about the paper, so it is never banked and spends nothing."""


def _span_problem(text_src: str, text: str) -> str:
    """The per-span verdict the two-temperature loop retries on: image
    census, table structure (2026-10-05), numeric recall, and — since
    2026-09-19 — the source script. An echoed chunk (the Russian NdF3 paper
    came back 70 % Cyrillic on two of six chunks) preserves every number and
    every tag, so the old checks let it bank and the paper only failed at
    assembly, where the warmer retry re-translates everything. Judged on
    prose (tag paths stripped)."""
    if len(_IMG_RE.findall(text)) != len(_IMG_RE.findall(text_src)):
        return SpanProblem("img tags", "img")
    if problem := table_problem(text_src, text):
        return problem
    if _numeric_preservation(text_src, text) < _CHUNK_MIN_NUMERIC:
        return SpanProblem("numeric", "numeric")
    language = _output_language_problem(_strip_img_tags(text)) or foreign_passage(text)
    return SpanProblem(language, "language") if language else ""


#: Smallest output budget a span is offered, and the tokens kept free of the
#: window beside the prompt (chat-template wrapping the count cannot see).
_MIN_OUT_TOKENS = 1024
_WINDOW_SAFETY_TOKENS = 512


async def span_budgets(effects, spans: list[str], hint: str) -> list[tuple[int, int]]:
    """(budget, ceiling) output tokens per span, sized against the span ON
    THE LANE'S OWN SERVER and bounded by that lane's window.

    budget  = margin x the span's tokens -- counted by the tokenizer of the
              server the lane's calls go to (ChildEffects stamps the domain;
              the remote lane used to count with muse's), else curation's
              script-aware estimate (the old len/2 fallback gave dense CJK
              about a third of what its English needs);
    ceiling = what the lane's window holds after the prompt: the room a
              truncated output is retried with. The context_fit idiom the
              curate and figure flows already size with (2026-10-05).
    """
    from agent.actions.curate_doc import estimate_doc_tokens
    from agent.context_fit import engine_counts, lane_window

    counts = await engine_counts(effects, list(spans))
    exact = len(counts) == len(spans)
    window, _how = await lane_window(effects)
    overhead = estimate_doc_tokens(_render_translate_prompt("", hint))
    out = []
    for j, span in enumerate(spans):
        src_tok = int(counts[j]) if exact else estimate_doc_tokens(span)
        ceiling = max(
            _MIN_OUT_TOKENS, window - src_tok - overhead - _WINDOW_SAFETY_TOKENS
        )
        want = max(_MIN_OUT_TOKENS, int(src_tok * _TRANSLATE_OUT_MARGIN))
        out.append((min(want, ceiling), ceiling))
    return out


def nothing_to_translate(span: str) -> bool:
    """A span with no text (whitespace only: an empty paragraph where a cut
    fell, in chunk_markdown's cut, a salvage's pieces or a re-bank's plan)
    has nothing to translate. Its translation is the span itself, with no
    model call, and it is never a gap: sent, the translator answered
    nothing, the span failed as an empty translation and ended a gap."""
    return not span.strip()


def ride_through_indices(src: str, chunks: list[str]) -> set[int]:
    """The chunks that are their own translation: copied, never sent to a
    model, never a gap. A chunk with no text (nothing_to_translate) and a
    chunk wholly inside the reference section (reference_chunk_indices).
    The drain and fill-gaps both decide by this; ``chunks`` are the
    ORIGINAL chunks, slices of ``src``."""
    blank = {i for i, c in enumerate(chunks) if nothing_to_translate(c)}
    return blank | reference_chunk_indices(src, chunks)


def reference_chunk_indices(src: str, chunks: list[str]) -> set[int]:
    """Chunks lying wholly inside the source's reference section(s)
    (agent/bibliography.py's spans). Located in order on the ORIGINAL
    chunks, which are slices of the source."""
    spans = bibliography_spans(src)
    if not spans:
        return set()
    out, pos = set(), 0
    for i, c in enumerate(chunks):
        body = c.strip()
        if not body:
            continue
        j = src.find(body[:200], pos)
        if j < 0:
            continue
        end = j + len(body)
        pos = end
        # Judged on the chunk's TEXT: a page separator before the heading (or after the last entry) is
        # not outside the reference list. A chapter's "Références bibliographiques" chunk began at the
        # "---" five characters before its span; every one was translated, failed the language gate
        # as names and titles, and four such gaps retired an OCR-loop patch (2026-10-16).
        lead = _SEPARATORS_LEAD.match(body).end()
        trail = len(body) - len(_SEPARATORS_TRAIL.sub("", body))
        a, b = j + lead, end - trail
        if a < b and any(bs <= a and b <= be for bs, be in spans):
            out.add(i)
    return out


_SEPARATORS_LEAD = re.compile(r"(?:-{3,}[ \t]*(?:\n|\Z)\s*)*")
_SEPARATORS_TRAIL = re.compile(r"(?:\s*\n[ \t]*-{3,}[ \t]*)+\Z")


def translation_gate(src: str, out: str) -> dict:
    """Deterministic verdict on one assembled translation.

    Both sides are measured without table decoration: parts banked before
    2026-10-02 still carry paddle's cell style, their sources no longer do,
    and the length ratio must not read the attribute as text."""
    src, out = strip_table_decoration(src), strip_table_decoration(out)
    numeric = _numeric_preservation(src, out)
    img_src, img_out = len(_IMG_RE.findall(src)), len(_IMG_RE.findall(out))
    src_len = max(1, len(re.sub(r"\s", "", src)))
    ratio = len(re.sub(r"\s", "", out)) / src_len
    repeats = _max_repeat_words(out)
    problems = []
    # THE OUTPUT MUST BE ENGLISH. Measured 2026-09-06: nine packs had been cut
    # from an .en.md that was still Russian, Japanese or Spanish -- the gate
    # checked numbers, image tags, length and repetition, never the language,
    # so a model that echoed its source passed. Two tests: the source script
    # must not dominate the output, and Latin output must carry English
    # function words. Numeric-dense outputs (tables) legitimately have few
    # function words, so the ratio test is skipped when digits dominate.
    lang = _output_language_problem(_strip_img_tags(out))
    if lang:
        problems.append(lang)
    if numeric < TRANSLATE_MIN_NUMERIC:
        problems.append(f"numeric preservation {numeric:.3f} < {TRANSLATE_MIN_NUMERIC}")
    if img_out != img_src:
        problems.append(f"img tags {img_out} != source {img_src}")
    if not (_RATIO_MIN <= ratio <= _RATIO_MAX):
        problems.append(
            f"length ratio {ratio:.2f} outside [{_RATIO_MIN}, {_RATIO_MAX}]"
        )
    if repeats > _MAX_REPEAT_WORDS:
        problems.append(
            f"degenerate: {repeats} repeated words (limit {_MAX_REPEAT_WORDS})"
        )
    return {
        "passed": not problems,
        "numeric_preservation": round(numeric, 4),
        "img_tags": [img_src, img_out],
        "length_ratio": round(ratio, 3),
        "max_repeat_words": repeats,
        "problems": problems,
    }


def _render_translate_prompt(chunk: str, script_hint: str) -> str:
    from agent.runtime import _get_prompt_renderer

    namespaces = {
        "input": {},
        "context": {"chunk": chunk, "script_hint": script_hint or "non-Latin"},
        "meta": {"flow_name": "translate_drain", "step_id": "drain"},
    }
    static_prefix, dynamic = _get_prompt_renderer().render_with_cache_split(
        "scraper/translate_chunk", namespaces
    )
    return static_prefix + dynamic


# Partial-progress store (the book-segment pattern): a paper larger than
# one round's chunk budget accumulates translated chunks here across
# rounds and books only when complete. Without this, deterministic
# selection + a whole-paper budget check head-of-line-blocked the lane:
# the first over-budget paper was re-selected and re-declined every
# window, and `translated` froze while the lingual queue tripled.
_PARTS_DIR = "databank/translations"


def _parts_path(key: str) -> str:
    return f"{_PARTS_DIR}/{key}.parts.jsonl"


def parse_parts(text: str) -> list:
    """The decoded rows of a parts bank, in file order: plan rows, part rows
    {idx, n, src_len, attempt, text} and failure rows {failed: true, reason};
    blank and undecodable lines skipped."""
    rows = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


async def _parts_rows(effects, key: str) -> list:
    """parse_parts over the paper's parts bank; [] when it has none."""
    fc = await effects.read_file(_parts_path(key))
    if not getattr(fc, "exists", False) or not fc.content.strip():
        return []
    return parse_parts(fc.content)


async def _load_parts(
    effects, key: str, n_chunks: int, src_len: int, attempt: int
) -> dict[int, str]:
    """Valid persisted chunk translations for THIS source and epoch.

    A part is valid only if it was cut from the same chunking (n, src_len)
    and the same epoch (a warmer retry after a FAILED GATE re-translates
    everything — mixing temperatures inside one assembly would blur the
    gate's verdict). The JSON field is still named "attempt": until
    2026-09-04 attempt and epoch were the same number, and every part on
    disk carries that name.
    """
    parts: dict[int, str] = {}
    for d in await _parts_rows(effects, key):
        try:
            n_ok = int(d.get("n", -1)) == n_chunks
            src_ok = int(d.get("src_len", -1)) == src_len
            # `.get(...) or -1` would turn a legitimate attempt 0 into -1
            # and silently invalidate every first-attempt part.
            att_ok = int(d.get("attempt", -1)) == attempt
        except (TypeError, ValueError):
            continue
        if n_ok and src_ok and att_ok and str(d.get("text") or "").strip():
            parts[int(d["idx"])] = str(d["text"])
    return parts


async def _load_plan(effects, key: str, src: str) -> list[int] | None:
    """The chunk PLAN banked for THIS source, or None.

    Written by the re-bank (agent/translation_rebank.py) when a source
    changed under banked or finished translation: the plan keeps the chunks
    the carried parts were cut from, so only the changed spans are translated.
    A plan line has no idx/n, so every parts reader skips it. Valid only for
    the exact source it was made for (src_len) and when it tiles it."""
    from agent.translation_rebank import plan_fits

    plan = None
    for d in await _parts_rows(effects, key):
        if not isinstance(d, dict) or "plan" not in d:
            continue
        try:
            if int(d.get("src_len", -1)) == len(src) and plan_fits(src, d.get("plan")):
                plan = [int(x) for x in d["plan"]]
        except (TypeError, ValueError):
            continue
    return plan


def _retranslation_pending(record: dict) -> bool:
    """A FINISHED translation the drain owes a patch: its source changed (an
    OCR page repair) and the re-bank left the changed spans to translate.
    The paper stays translated, with its current English, until the patch
    books — curation, packing and export never see it as untranslated."""
    return (
        bool(record.get("retranslate"))
        and bool(record.get("translated"))
        and bool(record.get("md_path"))
        and (
            record.get("review_status") == "accepted"
            or ocr_loops.patch_before_review(record)  # a re-armed review reads it
        )
        and ocr_loops.lane_may_take(record)  # not a duplicate, not held for OCR loops
    )


async def _load_all_parts(
    effects, key: str, n_chunks: int, src_len: int
) -> dict[int, list[str]]:
    """Every banked translation of every chunk, ACROSS epochs, for this
    source (same n, same src_len) — the best-of-bank pass chooses among them
    per chunk. Epoch discipline still governs the normal assembly; this is
    the last look before a retirement."""
    parts: dict[int, list[str]] = {}
    for d in await _parts_rows(effects, key):
        try:
            if int(d.get("n", -1)) != n_chunks or int(d.get("src_len", -1)) != src_len:
                continue
        except (TypeError, ValueError):
            continue
        text = str(d.get("text") or "")
        if d.get("failed") or not text.strip():
            continue
        parts.setdefault(int(d["idx"]), []).append(text)
    return parts


async def _append_parts(
    effects,
    key: str,
    new: dict[int, str],
    n_chunks: int,
    src_len: int,
    attempt: int,
    extra: dict | None = None,
) -> None:
    """Append part rows {idx, n, src_len, attempt, text} (+ `extra`'s fields,
    e.g. who filled a gap) to the paper's bank, in idx order. A part with no
    text is not a part (_load_parts reads none back): it is not written."""
    lines = "".join(
        json.dumps(
            {
                "idx": i,
                "n": n_chunks,
                "src_len": src_len,
                "attempt": attempt,
                "text": t,
                **(extra or {}),
            },
            ensure_ascii=False,
        )
        + "\n"
        for i, t in sorted(new.items())
        if t.strip()
    )
    if lines:
        await append_text(effects, _parts_path(key), lines)


def translation_epoch(rec: dict) -> int:
    """The paper's translation epoch: `translate_epoch`, else its attempt
    count (records from before 2026-09-04, when the two were one number)."""
    raw = rec.get("translate_epoch")
    return int(raw if raw is not None else (rec.get("translate_attempts") or 0))


def write_rebanked_parts(
    root: Path, key: str, src: str, plan: list[int], parts: dict, epoch: int
) -> None:
    """Replace the paper's bank (under the workspace `root`) with a re-bank:
    the plan line {plan, src_len}, then each carried part at `epoch`, marked
    `rebanked`. The old bank is kept under databank/translations/
    _rebank_backup/; the new one is written atomically."""
    tdir = Path(root) / _PARTS_DIR
    tdir.mkdir(parents=True, exist_ok=True)
    path = Path(root) / _parts_path(key)
    if path.is_file() and path.stat().st_size:
        bdir = tdir / "_rebank_backup"
        bdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, bdir / f"{key}.{int(time.time())}.parts.jsonl")
    lines = [json.dumps({"plan": plan, "src_len": len(src)})]
    for i in sorted(parts):
        lines.append(
            json.dumps(
                {
                    "idx": i,
                    "n": len(plan),
                    "src_len": len(src),
                    "attempt": epoch,
                    "text": parts[i],
                    "rebanked": True,
                },
                ensure_ascii=False,
            )
        )
    atomic_write_text(str(path), "\n".join(lines) + "\n")


def arm_patch(
    root: Path,
    key: str,
    rec: dict,
    src: str,
    plan: list[int],
    parts: dict,
    info: dict,
    now: str,
) -> dict:
    """Arm the patch of a FINISHED translation whose source changed: the
    re-bank's carried `parts` are banked at the next epoch, and the returned
    extraction record (rec + the patch fields) has the drain translate the
    rest (_retranslation_pending). `info` becomes retranslate_info."""
    epoch = translation_epoch(rec) + 1
    write_rebanked_parts(root, key, src, plan, parts, epoch)
    ext = dict(rec)
    ext.update(
        retranslate=True,
        retranslate_failed="",
        translate_epoch=epoch,
        translate_attempts=0,
        retranslate_info=info,
        updated_at=now,
    )
    return ext


async def _load_failures(
    effects, key: str, n_chunks: int, src_len: int, attempt: int
) -> dict[int, list[str]]:
    """Recorded chunk failures for THIS chunking and epoch: idx -> reasons.

    Failure lines share the parts file (`failed: true`, no text), so
    _load_parts ignores them and a pre-policy parts file reads unchanged."""
    out: dict[int, list[str]] = {}
    for d in await _parts_rows(effects, key):
        if not d.get("failed"):
            continue
        try:
            if (
                int(d.get("n", -1)) != n_chunks
                or int(d.get("src_len", -1)) != src_len
                or int(d.get("attempt", -1)) != attempt
            ):
                continue
            idx = int(d["idx"])
        except (TypeError, ValueError, KeyError):
            continue
        # Every row is the paper's failure: a server fault is never banked
        # (_ServerFault). Rows already on disk are read as they were booked.
        out.setdefault(idx, []).append(str(d.get("reason") or ""))
    return out


async def _append_failure(
    effects,
    key: str,
    idx: int,
    reason: str,
    n_chunks: int,
    src_len: int,
    attempt: int,
    *,
    salvage: bool = False,
) -> None:
    line = (
        json.dumps(
            {
                "idx": idx,
                "n": n_chunks,
                "src_len": src_len,
                "attempt": attempt,
                "failed": True,
                "salvage": salvage,
                "reason": str(reason)[:200],
            },
            ensure_ascii=False,
        )
        + "\n"
    )
    await append_text(effects, _parts_path(key), line)


def _tag_priority(record: dict) -> int:
    """0 = tagged exact/close (corpus-bound), 1 = adjacent-only/untagged.

    The multilingual wave sweeps in humanities/pedagogy strays (a
    translation-studies paper, a design paper — live finds) that the
    curator will deny after we spend seats translating them. Strong-tagged
    papers translate first; the strays still get their turn, just last."""
    tiers = {
        str(t.get("relevance") or "").strip().lower()
        for t in (record.get("tags") or [])
        if isinstance(t, dict)
    }
    return 0 if tiers & {"exact", "close"} else 1


def _doc_size_hint(record: dict) -> int:
    """Length proxy from fields the record already carries -- no file read.
    extraction_quality.pages is present on ~7,700 rows; 0 when unknown, which
    sorts unknown-length papers first rather than last (a deliberate bias:
    most rows without pages are small older extractions)."""
    q = record.get("extraction_quality") or {}
    try:
        return int(q.get("pages") or 0)
    except (TypeError, ValueError):
        return 0


def select_translation_paper(databank: dict) -> str | None:
    """One unclaimed ACCEPTED extract_lingual paper.

    Post-acceptance by design (see _translation_pending): curation reads
    originals, so only papers the curator accepted spend translate seats.
    Re-translation PATCHES first (operator, 2026-10-05; see below), then
    ordered by (tag strength, size, key): relevance first, then SMALLEST
    first, then deterministic -- which still doubles as finish-first: a
    partially translated paper keeps being selected until it completes.
    Smallest-first is the throughput policy (2026-09-06): translation time
    scales with length, and one 300-450k-token thesis would hold a lane for
    hours while dozens of 12k-token papers waited behind it; recovered packs
    per hour is the objective.

    The attempt counter no longer gates selection (2026-09-17): termination
    is the drain's decision — per-chunk failure caps, the salvage pass and
    the gap booking bound every paper, and a retired paper carries the
    terminal `translate_failed` status that _translation_pending excludes.
    Deferral (a round that hit failures) still sorts a paper LAST."""
    from agent.actions.extraction_actions import _translation_pending

    eligible = [
        key
        for key, r in databank.items()
        if (_translation_pending(r) or _retranslation_pending(r))
        and key not in _TRANSLATE_CLAIMS
        and key not in _TRANSLATE_UNREADABLE
    ]
    if not eligible:
        return None
    # Patches of finished translations go FIRST (operator ruling, 2026-10-05):
    # they are the injection repair's tail, and the re-check of the translated
    # packs waits on them, so they leave the pipeline before new work enters.
    # (Until then patches went last -- "a first translation unlocks a pack, a
    # patch only cleans text" -- and seven accepted theses, ~1,500 chunks, sat
    # ahead of 102 patches.) A full translation started earlier keeps its
    # banked chunks and resumes when the patches are done.
    return min(
        eligible,
        key=lambda k: (
            not _retranslation_pending(databank[k]),
            k in _TRANSLATE_DEFERRED,
            _tag_priority(databank[k]),
            _doc_size_hint(databank[k]),
            k,
        ),
    )


async def action_translate_drain_batch(step_input: StepInput) -> StepOutput:
    """Translate one claimed lingual paper (chunk-budgeted) — the
    translate_drain flow's work step, built to ride as a parallel branch.

    Inputs: working_directory. Result: paper, chunks, gate, status, reason.
    """

    effects = step_input.effects
    budget = knob("OUROBOROS_TRANSLATE_CHUNKS")

    def _decline(reason: str) -> StepOutput:
        return decline(
            reason,
            summary_key="translate_summary",
            counters={"paper": "", "chunks": 0},
            label="translate",
        )

    if budget <= 0:
        return _decline("disabled")
    if effects is None or not hasattr(effects, "run_inference"):
        return _decline("no inference effects")

    databank = await read_databank(effects)
    # An unreadable paper is set aside and the round moves to the next one
    # (see _TRANSLATE_UNREADABLE): declining on it would hand the same head
    # to the next lane, and the one after that. The round bounds itself: a
    # paper selected twice means the selection stopped skipping what the round
    # set aside, and nothing else would end the loop.
    taken: set[str] = set()
    while True:
        key = select_translation_paper(databank)
        if key is None:
            return _decline("nothing unclaimed pending")
        if key in taken:
            raise RuntimeError(
                f"translate: {key} selected twice in one round; "
                "select_translation_paper no longer skips a paper set aside"
            )
        taken.add(key)
        rec = dict(databank[key])
        md_rel = str(rec.get("md_path") or "")
        fc = await effects.read_file(md_rel)
        if getattr(fc, "exists", False) and fc.content.strip():
            break
        _TRANSLATE_UNREADABLE.add(key)
        logger.warning(
            "translate: %s set aside -- markdown unreadable at md_path %r",
            key,
            md_rel,
        )
    # A PATCH re-translates the changed spans of a finished translation
    # (_retranslation_pending); it never un-books the English it replaces.
    patch = _retranslation_pending(rec)
    src = fc.content
    # CHUNK PLAN (agent/translation_rebank.py): when the source changed under
    # banked work, the re-bank recorded which spans the carried parts cover.
    plan = await _load_plan(effects, key, src)
    if plan:
        from agent.translation_rebank import chunks_from_plan

        chunks = chunks_from_plan(src, plan)
    elif patch:
        # The source moved again since the re-bank: a patch without its plan
        # would re-translate the whole paper. Stand down; a re-bank re-arms it.
        rec["retranslate"] = False
        rec["retranslate_failed"] = "plan does not fit the current source; re-bank"
        await append_extraction_records(effects, [rec])
        return _decline(f"patch for {key} has no plan for its current source")
    else:
        chunks = chunk_markdown(src)
    # SOURCE-LOOP COLLAPSE (see collapse_source_loops) and TABLE DECORATION
    # (see _CELL_STYLE_RE): the prompt, the span checks, the salvage pieces
    # and the paper gate all see the cleaned chunk; n and len(src) — the
    # parts-file binding — stay on the original.
    riding = ride_through_indices(src, chunks)
    source_collapsed = {"words": 0, "chars": 0}
    for _i, _c in enumerate(chunks):
        _c2, _rep = collapse_source_loops(_c)
        chunks[_i] = strip_table_decoration(_c2)
        if _rep["words"] or _rep["chars"]:
            source_collapsed["words"] += _rep["words"]
            source_collapsed["chars"] += _rep["chars"]

    _TRANSLATE_CLAIMS.add(key)
    try:
        import asyncio

        # SOURCE HINT. The record's `language` (the extraction-side vote,
        # present on ~88% of the lingual cohort) beats any script guess —
        # the old profile-max fired unconditionally and its default was
        # dead code (max over a non-empty literal tuple), so every
        # Latin-script Spanish/French/German paper was prompted "source
        # script: cyrillic". Language first; a real non-Latin script
        # second (only when actually present); the honest unknown last.
        # The page-one judge's read (it saw the page) beats catalog metadata,
        # which says "en" for many a Greek or Portuguese thesis.
        from agent.actions.extraction_actions import page_judged_language

        lang = (
            page_judged_language(rec) or str(rec.get("language") or "").strip().lower()
        )
        profile = rec.get("script_profile") or {}
        if lang and lang != "en":
            hint = _LANGUAGE_NAMES.get(lang, lang)
        else:
            present = [
                s
                for s in ("cyrillic", "cjk", "hangul", "greek")
                if float(profile.get(s) or 0.0) >= 0.05
            ]
            hint = (
                max(present, key=lambda s: float(profile.get(s) or 0.0))
                if present
                else "non-Latin"
            )
        attempts = int(rec.get("translate_attempts") or 0)
        # Parts are keyed by EPOCH, not attempt. An epoch is one pass over
        # the source at one temperature regime; it advances only when the
        # assembly gate FAILS, because the warmer retry re-translates
        # everything and parts from a colder pass must not mix into it. An
        # attempt that ends in a chunk ERROR keeps its epoch: the chunks
        # that banked are good, and re-translating them would spend decode
        # on work the server already did. Records from before 2026-09-04
        # carry no epoch; their attempt count IS their epoch (the two were
        # the same number then).
        epoch = translation_epoch(rec)
        # Retry rounds run warmer: the first failure is often a too-literal
        # decode loop or an omitted passage; temperature is the lever.
        temperature = 0.3 if attempts == 0 else 0.7
        sem = asyncio.Semaphore(_lane_seats(effects))

        def _end_patch(why: str, retired_on: str) -> str:
            """A patch that cannot finish leaves the paper exactly as it was:
            translated, its English on disk, its pack untouched. The bank
            stays for inspection; the reason is recorded, and what retired it
            is typed in retranslate_info.retired_on ("gaps": too many chunks
            would be gaps, which fill-gaps repairs; "gate": the assembly
            failed the paper gate)."""
            rec["retranslate"] = False
            rec["retranslate_failed"] = str(why)[:200]
            rec["retranslate_info"] = {
                **(rec.get("retranslate_info") or {}),
                "retired_on": retired_on,
            }
            return "patch_failed"

        # ROUND SLICE (the OCR drain's book-segment pattern). Papers over the
        # round budget make PROGRESS instead of blocking: translate up to
        # `budget` missing chunks, bank each as it lands, and assemble only
        # when every chunk is translated or a recorded gap. Chunks never
        # tried go first; chunks that failed before go after them, fewest
        # failures first; a chunk past _CHUNK_MAX_FAILURES waits for the
        # salvage pass. A round that banks NOTHING is the only kind that
        # spends one of the paper's attempts.
        n = len(chunks)
        done = await _load_parts(effects, key, n, len(src), epoch)
        failed = await _load_failures(effects, key, n, len(src), epoch)
        # REFERENCE LISTS RIDE THROUGH UNTRANSLATED (2026-10-09). A chunk
        # wholly inside the reference section is copied, not translated: packs
        # and the paper gate strip references anyway, and the gap audit found
        # reference chunks among the empty answers, the token-budget cuts and
        # the "not English" verdicts (a bibliography is names and titles).
        # A chunk with no text rides the same way (nothing_to_translate); the
        # bank keeps no part without text, so it rides again every round.
        ride = {i: chunks[i] for i in riding if i not in done}
        if ride:
            done.update(ride)
            await _append_parts(effects, key, ride, n, len(src), epoch)

        def _missing() -> tuple[list[int], list[int]]:
            """(tryable, gapped) among the chunks not yet translated."""
            miss = [i for i in range(n) if i not in done]
            untried = [i for i in miss if i not in failed]
            retry = sorted(
                (
                    i
                    for i in miss
                    if i in failed and len(failed[i]) < _CHUNK_MAX_FAILURES
                ),
                key=lambda i: (len(failed[i]), i),
            )
            gapped = [
                i for i in miss if i in failed and len(failed[i]) >= _CHUNK_MAX_FAILURES
            ]
            return untried + retry, gapped

        tryable, _gapped = _missing()
        todo = tryable[:budget]

        # OUTPUT BUDGETS, one batched sizing call for the round's slice: the
        # chunk's tokens on the lane's own server x margin, bounded by the
        # lane's window (span_budgets). The char heuristic before it (len/2)
        # erred both ways by script -- a 13,236-token chunk entitled
        # max_gen=22,686 and starved the pool; dense CJK got less than its
        # English needs, i.e. silent truncation.
        budgets = dict(
            zip(todo, await span_budgets(effects, [chunks[i] for i in todo], hint))
        )

        async def translate_text(
            text_src: str, out_tokens: int, ceiling: int | None = None
        ) -> str:
            """One source span → English: the two-temperature per-span loop.

            Span-level defect checks with ONE warmer retry: a dropped <img>
            tag or a truncated/abridged passage in ONE chunk would fail the
            whole-paper gate (live: 7/9 tags; numeric misses down to 0.78 on
            real papers). Both censuses are per-span checkable, so retry at
            the granularity where the defect happens; the assembly gate
            stays the authority on whatever this banks. Reference-list
            chunks strip to zero body tokens and score 1.0, so citation
            reformatting never churns retries. Raises _ServerFault when the
            wire or the server failed the call (never banked), _ChunkRefused
            for a span verdict that must not bank, RuntimeError with the
            engine's reason otherwise — the caller banks those two."""
            text, problem, budget = "", "", out_tokens
            for temp in (temperature, 0.7):
                # EFFORT 0 (2026-12-04, dev/effort_line/STEP_RECOMMENDATIONS.md):
                # the budget is sized to the span's own tokens, so thinking is
                # truncation; muse spent ~46 % of decode on CoT here, and the
                # lane's models since run thinking off.
                result = await effects.run_inference(
                    _render_translate_prompt(text_src, hint),
                    {"temperature": temp, "max_tokens": budget, "effort": 0},
                )
                if getattr(result, "error", None):
                    failure = getattr(result, "failure", None)
                    if failure is not None and failure.server_side:
                        raise _ServerFault(str(result.error))
                    raise RuntimeError(str(result.error))
                # Muse sometimes wraps its whole answer in ```markdown ... ```
                # (287 finished translations carried the fence, 2026-10-09
                # audit): a fence the source does not have is dropped.
                text = unwrap_fence(
                    str(getattr(result, "text", "") or ""), source=text_src
                )
                if not text.strip():
                    raise RuntimeError("empty translation text")
                # Dropped image blocks are put back mechanically before the
                # span is judged (see reinsert_missing_imgs); the retry is
                # for what cannot be repaired — numbers and an echoed script.
                text, _ = reinsert_missing_imgs(text_src, text)
                # THE SERVER SAYS WHEN IT CUT THE OUTPUT AT max_tokens, and the
                # drain never read it: the English simply ended mid-table
                # (2026-10-05 audit). The retry gets ALL the room the lane's
                # window has after the prompt; already there, nothing helps.
                if getattr(result, "truncated", False):
                    problem = SpanProblem(
                        "output truncated at the token budget", "truncated"
                    )
                    room = ceiling if ceiling is not None else budget * 2
                    if room <= budget:
                        break
                    budget = room
                    continue
                problem = _span_problem(text_src, text)
                if not problem:
                    break
            # A CUT-OFF OUTPUT, A BROKEN TABLE OR SOURCE-LANGUAGE TEXT IS NEVER
            # BANKED. The other span problems still bank and leave the verdict
            # to the assembly gate; these lose content -- or keep the wrong
            # language -- where no gate downstream can see it (the assembly
            # gate judges the whole paper at 15 %, so one untranslated chunk
            # passed: 153 finished translations kept such passages, leak scan
            # 2026-10-08). The chunk is a recorded FAILURE: retried behind
            # untried chunks, then the salvage pass, then the gap policy
            # (source kept behind gap markers, flagged for repair).
            if blocks_banking(problem):
                raise _ChunkRefused(problem)
            return text

        bank_rescued: list[int] = []

        async def _rescue_from_bank(idx: int) -> str | None:
            """An earlier epoch's version of chunk `idx` that passes the span
            check: a chunk that echoes its source this pass often translated
            cleanly before (the per-chunk form of the best-of-bank pass, which
            a language failure no longer reaches)."""
            bank = await _load_all_parts(effects, key, n, len(src))
            for t in bank.get(idx, []):
                t2, _ = reinsert_missing_imgs(chunks[idx], t)
                if not _span_problem(chunks[idx], t2):
                    return t2
            return None

        async def one(idx: int):
            """(idx, text, failure reason, server fault) for one chunk."""
            async with sem:
                try:
                    text = await translate_text(chunks[idx], *budgets[idx])
                except _ServerFault as exc:
                    # TRANSPORT, NOT TRANSLATION (2026-09-29). A dead or
                    # unreachable server fails every chunk of every round: in
                    # run v50c LLMVP died on an NVLink fault for five hours and
                    # the lanes banked 533 connection errors, spent an attempt
                    # on ~100 papers and retired two. None of it says anything
                    # about the paper: never banked, never an attempt, never a
                    # gap. Loops (DEGENERATE) are the model's and still count.
                    return idx, None, str(exc)[:200], True
                except Exception as exc:  # noqa: BLE001 — a chunk failure is data
                    # BANK THE FAILURE: the reason and the chunk, so the next
                    # round tries the untried chunks first and a repair pass
                    # knows exactly what to redo.
                    reason = str(exc)[:200]
                    if (
                        isinstance(exc, _ChunkRefused)
                        and exc.problem.kind == "language"
                    ):
                        rescued = await _rescue_from_bank(idx)
                        if rescued is not None:
                            bank_rescued.append(idx)
                            await _append_parts(
                                effects, key, {idx: rescued}, n, len(src), epoch
                            )
                            return idx, rescued, None, False
                    await _append_failure(effects, key, idx, reason, n, len(src), epoch)
                    return idx, None, reason, False
                # BANK THIS CHUNK NOW, not after the round's gather.
                # A chunk is minutes of decode; under continuous
                # scheduling a round of eight can run 20 minutes against a
                # contended server, and banking at the end means a stop
                # anywhere in that window throws away everything. Writes
                # are serialized per path by append_file's lock, so
                # concurrent chunks appending is safe.
                await _append_parts(effects, key, {idx: text}, n, len(src), epoch)
                return idx, text, None, False

        def _deferred(reason: str) -> StepOutput:
            """The SERVER failed, not the paper: no attempt spent, nothing
            booked. Deferred, so the lane moves on instead of re-offering it."""
            _TRANSLATE_DEFERRED.add(key)
            summary = {
                "paper": key,
                "chunks": n,
                "status": "deferred",
                "reason": reason[:120],
            }
            return StepOutput(
                result=summary,
                observations=f"translate drain: {key} deferred, server unreachable ({reason[:120]})",
                context_updates={"translate_summary": summary},
            )

        results = await asyncio.gather(*(one(i) for i in todo))
        fresh = {i: t for i, t, err, _ in results if err is None}
        # the balancer's unit: source characters banked this round
        round_chars = sum(len(chunks[i]) for i in fresh)
        errs = {i: err for i, t, err, _ in results if err is not None}
        server = {i for i, t, err, server_fault in results if server_fault}
        # Already banked by `one()` as each chunk landed — nothing to
        # write here.
        done.update(fresh)
        for i, err in errs.items():
            if i not in server:
                failed.setdefault(i, []).append(err)
        tryable, gapped = _missing()

        if errs and not fresh and set(errs) <= server:
            return _deferred(str(next(iter(errs.values()))))

        what = (
            f"{len(errs)} chunk failure(s) ({str(next(iter(errs.values())))[:100]}), "
            f"{len(done)}/{n} banked"
            if errs
            else f"{len(done)}/{n} banked"
        )
        if errs and not fresh:
            # NO PROGRESS this round: that spends an attempt — the counter is
            # the record of rounds that produced nothing. Progress beside a
            # failure costs nothing: the failure is banked and retried behind
            # the untried chunks. The EPOCH never advances here: banked
            # chunks stay valid, so a fault costs a counter tick, not work.
            attempts += 1
            rec["translate_attempts"] = attempts
            rec["translate_epoch"] = epoch
            # (A patch used to END here after TRANSLATE_MAX_ATTEMPTS rounds
            # without progress. It now goes the way a full translation does:
            # a chunk past its failure cap is salvaged in pieces, and what
            # still fails becomes a flagged gap -- see _PATCH_MAX_GAPS.)
            if not done and attempts >= TRANSLATE_MAX_ATTEMPTS:
                # Nothing of this paper has ever translated: retire it. The
                # failures stay banked (parts file kept) for a repair pass.
                _TRANSLATE_DEFERRED.discard(key)
                rec["extraction_status"] = "translate_failed"
                rec["failure_reason"] = (
                    f"translation: {what}; nothing banked after {attempts} attempts"
                )
                rec["translation_quality"] = {
                    "chunks": n,
                    "banked": 0,
                    "failed_chunks": sorted(failed),
                }
                # The pack first, as every verdict below books it: stopped
                # between the two rows, the paper is still lingual (the lane
                # retires it again) and its original-language pack no longer
                # reads `packed`, which the export ships.
                await _book_pack_state_after_translation(
                    effects, rec, "failed", rec["failure_reason"]
                )
                await append_extraction_records(effects, [rec])
                summary = {
                    "paper": key,
                    "chunks": n,
                    "status": "failed",
                    "reason": what,
                    "work_units": round_chars,
                }
                return StepOutput.failed(
                    "action",
                    f"translate failed {key}: {what}",
                    result=summary,
                    context_updates={"translate_summary": summary},
                )

        if tryable:
            # More to do next round. DEFER after a failure so the lane tries
            # someone else first — finish-first would re-offer this paper.
            if errs:
                _TRANSLATE_DEFERRED.add(key)
                rec["failure_reason"] = (
                    f"translation (chunk failures banked, retrying): {what}"
                )
            else:
                _TRANSLATE_DEFERRED.discard(key)  # a clean round earns the front
                rec["failure_reason"] = ""
            await append_extraction_records(effects, [rec])
            summary = {
                "paper": key,
                "chunks": n,
                "status": "progress",
                "banked": len(done),
                "failing": len(failed),
                "work_units": round_chars,
            }
            return StepOutput(
                result=summary,
                observations=(
                    f"translate drain: {key} — {len(done)}/{n} chunk(s) banked, "
                    f"{len(failed)} with recorded failures, continues next round"
                ),
                context_updates={"translate_summary": summary},
            )

        # This paper reaches a verdict this round: it leaves the deferral set.
        _TRANSLATE_DEFERRED.discard(key)

        # SALVAGE. Every chunk not translated has exhausted its retries. Each
        # gets one pass in smaller pieces — a loop or an empty answer on a
        # 12k-char chunk is often one table or reference block that
        # translates fine a third at a time. What still fails is kept in the
        # source language behind gap markers and recorded for repair.
        gaps: list[dict] = []
        for idx in gapped:
            pieces = chunk_markdown(
                chunks[idx], max(1000, _CHUNK_CHARS // _SALVAGE_PIECES)
            )
            out_pieces: list[str] = []
            salvage_err = ""
            piece_budgets = await span_budgets(effects, pieces, hint)
            for piece, (p_budget, p_ceiling) in zip(pieces, piece_budgets):
                if nothing_to_translate(piece):
                    # a chunk with no text rides; one of its pieces may have none
                    out_pieces.append(piece)
                    continue
                try:
                    out_pieces.append(await translate_text(piece, p_budget, p_ceiling))
                except _ServerFault as exc:
                    # the server, not the chunk: no gap, the paper comes back
                    # (this round's attempt count, if it spent one, is kept)
                    await append_extraction_records(effects, [rec])
                    return _deferred(str(exc))
                except Exception as exc:  # noqa: BLE001 — recorded, not raised
                    salvage_err = str(exc)[:120]
                    break
            if not salvage_err:
                text = "\n\n".join(out_pieces)
                done[idx] = text
                await _append_parts(effects, key, {idx: text}, n, len(src), epoch)
                continue
            await _append_failure(
                effects,
                key,
                idx,
                f"salvage: {salvage_err}",
                n,
                len(src),
                epoch,
                salvage=True,
            )
            gaps.append(
                {
                    "idx": idx,
                    "reason": (failed.get(idx) or [salvage_err])[0][:120],
                    "salvage": salvage_err,
                }
            )
        gap_set = {g["idx"] for g in gaps}
        translated_idx = [i for i in range(n) if i not in gap_set]

        # Parts banked before 2026-09-19 never had their dropped image blocks
        # put back; do it here too, so an old bank passes on its own merits.
        img_reinserted = 0
        for i in translated_idx:
            done[i], _added = reinsert_missing_imgs(chunks[i], done[i])
            img_reinserted += _added

        def _assemble(parts_map: dict[int, str]) -> tuple[str, dict]:
            # ASSEMBLY. Gap chunks ride through in the source language,
            # marked. The gate judges the TRANSLATED text alone: gap chunks
            # are source by construction and would only echo the
            # source-language check.
            md = "\n\n".join(
                (
                    parts_map[i]
                    if i not in gap_set
                    else "\n".join(
                        (
                            _GAP_OPEN.format(
                                idx=i + 1,
                                n=n,
                                reason=next(g["reason"] for g in gaps if g["idx"] == i),
                            ),
                            chunks[i],
                            _GAP_CLOSE,
                        )
                    )
                )
                for i in range(n)
            )
            # copied chunks (ride_through_indices) are source by construction,
            # like gaps
            judged = [i for i in translated_idx if i not in riding]
            verdict = translation_gate(
                "\n\n".join(chunks[i] for i in judged),
                "\n\n".join(parts_map[i] for i in judged),
            )
            return md, verdict

        out_md, gate = _assemble(done)
        assembled_from = ""
        if not gate["passed"] and attempts + 1 >= TRANSLATE_MAX_ATTEMPTS:
            # BEST OF BANK before retiring. Every epoch's parts are still on
            # disk, and a chunk that failed this pass often passed an earlier
            # one (numbers, tags) or the reverse (language). Choose per chunk
            # on (English, tags, numbers) and gate the result: measured
            # 2026-09-19 on the 11 retired papers, this plus the image
            # reinsertion passed 7 with no model call. Provenance is kept.
            bank = await _load_all_parts(effects, key, n, len(src))
            best: dict[int, str] = dict(done)
            for i in translated_idx:
                scored = []
                for t in bank.get(i, []) + [done[i]]:
                    t2, _ = reinsert_missing_imgs(chunks[i], t)
                    scored.append(
                        (
                            not _output_language_problem(_strip_img_tags(t2)),
                            len(_IMG_RE.findall(t2)) == len(_IMG_RE.findall(chunks[i])),
                            _numeric_preservation(chunks[i], t2),
                            t2,
                        )
                    )
                scored.sort(key=lambda s: s[:3], reverse=True)
                best[i] = scored[0][3]
            alt_md, alt_gate = _assemble(best)
            if alt_gate["passed"]:
                done, out_md, gate = best, alt_md, alt_gate
                assembled_from = "best_of_bank"
                logger.info(
                    "translate drain: %s assembled from the best banked parts", key
                )
        if bank_rescued and not assembled_from:
            assembled_from = "best_of_bank"  # chunk by chunk, this round
        too_gappy = len(gaps) / n > _GAP_MAX_FRACTION
        gap_quality = {"chunks": n, "gap_chunks": len(gaps), "gaps": gaps[:20]}
        if source_collapsed["words"] or source_collapsed["chars"]:
            gap_quality["source_collapsed"] = dict(source_collapsed)
        if img_reinserted:
            gap_quality["img_reinserted"] = img_reinserted
        if assembled_from:
            gap_quality["assembled_from"] = assembled_from
        if bank_rescued:
            gap_quality["bank_rescued"] = sorted(bank_rescued)

        rec["translate_attempts"] = attempts + 1  # an assembly is an attempt
        rec["translate_epoch"] = epoch
        reclaim = False
        if patch and (len(gaps) > _PATCH_MAX_GAPS or not gate["passed"]):
            # A patch gets one assembly: its carried parts are bound to this
            # epoch, and the warmer retry would re-translate the whole paper.
            # Up to _PATCH_MAX_GAPS gaps it BOOKS -- the good chunks kept, each
            # bad one in the source language behind gap markers and listed in
            # translation_quality.gaps for inspection (operator, 2026-10-05).
            # Beyond that, or on a failed gate, the English on disk stays.
            if gate["passed"]:
                status = _end_patch(
                    f"{len(gaps)} of {n} chunks would be gaps (patch limit {_PATCH_MAX_GAPS})",
                    "gaps",
                )
            else:
                status = _end_patch("; ".join(gate["problems"]), "gate")
        elif gate["passed"] and not too_gappy:
            en_rel = (
                md_rel[:-3] + ".en.md" if md_rel.endswith(".md") else md_rel + ".en"
            )
            await write_text(effects, en_rel, out_md)
            rec["extraction_status"] = "extracted"
            rec["md_en_path"] = en_rel
            rec["translated"] = True
            rec["translation_quality"] = {
                **{
                    k: gate[k]
                    for k in ("numeric_preservation", "img_tags", "length_ratio")
                },
                **gap_quality,
            }
            rec["failure_reason"] = ""
            status = "translated"
            # Nothing left to repair: the bank is reclaimed once the rows
            # below have booked (after the extraction row, at the end).
            reclaim = not gaps
            if patch:
                # The pack was cut from the English this replaces; whether
                # any of its values moved is a separate, targeted check —
                # a patch never queues a whole repack on its own. A FAILED
                # pack is different: there is none, and the failure was the
                # missing English this patch just booked (four accepted papers
                # sat pack_failed with finished English, 2026-10-09).
                # An OCR-loop repair is the other: the pack was cut from English
                # made of a damaged source, so the repaired English is repacked
                # (once -- the flag is spent here, and `rec` is booked below).
                from datetime import datetime, timezone

                owed = ocr_loops.repack_after_patch(rec)
                if rec.get("pack_status") == "pack_failed" or owed:
                    await _book_pack_state_after_translation(
                        effects, rec, "translated", "", repack=owed
                    )
                if owed:
                    rec["ocr_loops"] = {
                        **rec["ocr_loops"],
                        "repack_after_patch": False,
                        "repack_queued_at": datetime.now(timezone.utc).isoformat(),
                    }
                rec["retranslate"] = False
                rec["retranslate_failed"] = ""
                if "retired_on" in (rec.get("retranslate_info") or {}):
                    rec["retranslate_info"] = {
                        k: v
                        for k, v in rec["retranslate_info"].items()
                        if k != "retired_on"
                    }
                rec["translation_quality"]["patched_at"] = datetime.now(
                    timezone.utc
                ).isoformat()
                status = "patched"
                if gaps:
                    status = "patched_with_gaps"
                    logger.info(
                        "translate drain: %s patched with %d gap chunk(s) flagged "
                        "for inspection: %s",
                        key,
                        len(gaps),
                        [(g["idx"], g["reason"][:60]) for g in gaps],
                    )
            else:
                await _book_pack_state_after_translation(effects, rec, "translated", "")
        elif gate["passed"]:
            # Translated text is fine but too little of the paper is English.
            # Retired, with the bank and the gap list kept for repair.
            rec["extraction_status"] = "translate_failed"
            rec["failure_reason"] = (
                f"translation: {len(gaps)} of {n} chunks would be gaps "
                f"(limit {_GAP_MAX_FRACTION:.0%}); bank kept for repair"
            )
            rec["translation_quality"] = gap_quality
            status = "failed"
            await _book_pack_state_after_translation(
                effects, rec, "failed", rec["failure_reason"]
            )
        elif rec["translate_attempts"] >= TRANSLATE_MAX_ATTEMPTS:
            rec["extraction_status"] = "translate_failed"
            rec["failure_reason"] = "translation: " + "; ".join(gate["problems"])
            rec["translation_quality"] = {**gap_quality, "problems": gate["problems"]}
            status = "failed"
            await _book_pack_state_after_translation(
                effects, rec, "failed", rec["failure_reason"]
            )
        else:
            # Stays extract_lingual; the bumped attempt count selects the
            # warmer retry next round, and the bumped EPOCH retires this
            # pass's parts so the retry re-translates everything (the old
            # epoch's lines stay in the bank as the record of what happened).
            rec["translate_epoch"] = epoch + 1
            rec["failure_reason"] = "translation (will retry warmer): " + "; ".join(
                gate["problems"]
            )
            status = "retry"
        await append_extraction_records(effects, [rec])
        if reclaim:
            # LAST, after the row that retires the bank's work: a booking that
            # stopped after an earlier reclaim left the paper owed with an
            # empty bank, so the next round re-translated the whole paper (a
            # first translation) or found no plan and retired the patch until
            # a hand re-bank. A stop here leaves a booked paper with its bank,
            # as a paper booked with gaps keeps it.
            await write_text(effects, _parts_path(key), "")
    finally:
        release_translation_keys([key])

    summary = {
        "paper": key,
        "chunks": len(chunks),
        "status": status,
        "gate": gate,
        "work_units": round_chars,
    }
    return StepOutput(
        result=summary,
        observations=(
            f"translate drain: {key} — {len(chunks)} chunk(s), {status} "
            f"(numeric {gate['numeric_preservation']})"
        ),
        context_updates={"translate_summary": summary},
    )


async def _book_pack_state_after_translation(
    effects, rec: dict, outcome: str, why: str, *, repack: bool = False
) -> None:
    """Keep the PACK honest about the language it was cut from.

    OPERATOR RULING 2026-09-06: the corpus feeds continued pre-training of
    models too small for multilingual packs, so a pack must be English. Two
    consequences land here, on the papers side of the databank (pack_status
    is not an extraction-owned field, so the extraction-side append the
    translate round already makes cannot carry it):

      translated  -> a paper that was PACKED from its original-language text
                     (every lingual pack before the ruling) goes to
                     needs_repack, so the English pack replaces it.
      failed      -> an ACCEPTED paper whose translation did not converge is
                     booked pack_failed: there is no English text to pack, and
                     an original-language pack already cut must not stay
                     `packed`, which is what the export reads.

    This row is the first of the verdict's two, so a write that fails raises
    (DatabankWriteError) and the extraction row is never booked without it:
    swallowed, the paper was retired beside an original-language pack still
    `packed`. Nothing is undone by the raise: the bank keeps the round's
    chunks, and the next round reaches the verdict again from it.
    """
    # A pack VERIFIED ENGLISH stands either way (2026-10-03): papers whose
    # translation failed were packed from the original text straight into
    # English (dev/pack_failed_sonnet.py), so neither a later translation
    # nor a failed one says anything about the pack's language.
    # ...unless the English it was cut from was made from a DAMAGED source
    # (`repack`: an OCR-loop repair re-banked the translation, and this
    # patch is the repaired English).
    if (
        not repack
        and rec.get("pack_language") == "en"
        and rec.get("pack_status") == "packed"
    ):
        return
    # A SUPPLEMENT CHILD is never packed alone (pack_skipped_supplement, for
    # good): its translation says nothing about a pack. Two English children
    # mis-tagged fr/es were booked pack_failed here (2026-10-15).
    if rec.get("record_kind") == "supplement":
        return
    # A prior pack_failed booked by a translation that later completed
    # (the bank-and-repair policy re-arms such papers) re-enters the pack
    # queue the same way a stale original-language pack does.
    if outcome == "translated" and rec.get("pack_status") in (
        "packed",
        "pack_failed",
    ):
        await append_records(
            effects,
            [{**rec, "pack_status": "needs_repack", "failure_reason": ""}],
        )
    elif outcome == "failed" and rec.get("review_status") == "accepted":
        prior = rec.get("pack_status") or ""
        note = (
            "translation did not converge; the existing pack was cut from "
            "original-language text and must not stand"
            if prior == "packed"
            else "translation did not converge, so there is no English text to pack"
        )
        await append_records(
            effects,
            [
                {
                    **rec,
                    "pack_status": "pack_failed",
                    "failure_reason": f"{why[:160]} | {note}",
                }
            ],
        )


def release_translation_keys(keys: list[str]) -> None:
    _TRANSLATE_CLAIMS.difference_update(keys)
