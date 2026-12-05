"""Curator stage: review + pack extracted papers into the open-key dataset.

Stage 3 of the corpus pipeline (scrape → extract → CURATE). Per paper:
figtext (VLM sidecar, tools/fig_review) is inlined into the curator
doc, one memoryful session ingests the doc once, a review pass delivers
summary + accept/deny, and pack passes strip raw data into an open-key
JSON governed by the key registry. Model output is a CLAIM behind the
deterministic gates in this module; denials and failures are terminal
with reasons, never silent.

## Dataset artifacts (workspace files — never in mission state)

``databank/dataset/<paper_key>.json`` — per-paper envelope::

    {
      "paper_key": ..., "title": ..., "doi": ..., "license": ..., "year": ...,
      "review": {"status": "accepted", "summary": ...},
      "data": { <open keys — registry-governed> },
      "provenance": {"model": ..., "figtext_model": ..., "packed_at": ...,
                     "md_path": ...}
    }

``databank/dataset/key_registry.json`` — the growing key vocabulary::

    {key: {"type": ..., "description": ..., "exemplar": ..., "count": N,
           "first_paper": ..., "similar_to": [..]}}

## Gates (deterministic, ordered)

1. JSON parses (fenced block extraction, parse-and-retry — no grammar
   in v1: grammar would constrain thinking channels too).
2. Required envelope fields (required_fields_check).
3. Per-key type consistency vs the registry (registry_check).
4. Near-duplicate key flags — difflib ratio >= 0.85 + compatible type
   (near_duplicate_keys; v1 FLAGS, merge is a later pass).
5. GROUNDING: every numeric token in ``data`` leaves must appear in the
   curator doc (grounding_check — the anti-fabrication gate).

Numeric tokenization mirrors tools/pdf_extract/extract_batch.py
(separate venv — keep in sync).
"""

from __future__ import annotations
from agent import ocr_loops
from agent.actions.identifiers import envelope_identity
from agent.paths import repo_root as _repo_root
from agent.scheduler.capacity_claim import current_claim
from agent.actions.drain_lane import (
    ClaimSet,
    decline,
    drain_budget,
    select_cost_bounded,
    server_alive,
)

import asyncio
import difflib
import contextvars
import json
import os
import time
import logging
import re

logger = logging.getLogger(__name__)

DATASET_DIR = "databank/dataset"
FIGTEXT_DIR = "databank/figtext"
KEY_REGISTRY_PATH = "databank/dataset/key_registry.json"

MIN_GROUNDING_RATE = 0.95
NEAR_DUP_RATIO = 0.85
REGISTRY_PROMPT_TOP_N = 60
KEY_QUARANTINE_PATH = "databank/dataset/key_registry_quarantine.json"
# COINAGE GUARD (operator ruling 2026-09-04). Measured over 1,766 packs the
# day it was added: new_keys median 0, p90 9, p99 42, max 313; 19 packs
# coined more than 40 keys and 18 of those coined more than twice what they
# reused. The right tail is where a pack stops speaking the registry's
# language -- a faculty newsletter accepted on one LIBS figure coined 227
# keys of admission dates and figure captions, every one folded silently
# into the registry. A pack past BOTH thresholds keeps its data but its new
# keys are HELD in a quarantine file, never folded, until reviewed
# (dev/coinage_quarantine.py). A GREEN registry exempts itself: while fewer
# than COINAGE_MATURE_SHARED_KEYS keys have been seen in two or more papers,
# every pack legitimately coins most of its vocabulary, so the guard only
# logs. The prompt shows the 60 most-used keys, so coined singletons never
# reach a model either way; the guard protects the registry as a shared
# vocabulary, which is the property that makes packs comparable.
COINAGE_MAX_NEW = 40
COINAGE_RATIO = 2.0
COINAGE_MATURE_SHARED_KEYS = 200

# Mirrors tools/pdf_extract/extract_batch.py _NUM_RE (separate venvs).
_NUM_RE = re.compile(r"-?\d+\.\d+(?:[eE][+-]?\d+)?|-?\d{2,}")

_FIGTEXT_MARK = "> [FIGURE {fig} — VLM reading]: {text}"


# ── Curator document ──────────────────────────────────────────────────


def build_curator_doc(md: str, figtext: dict | None) -> str:
    """Paper markdown with figtext inlined as labeled VLM claims.

    Each figure's reading lands directly after the paragraph that
    references it, as an explicitly labeled blockquote — the review
    pass judges the claim in context, and pack grounding matches
    against the combined doc so figure-derived values stay traceable.
    Figures the layout model never anchored are appended at the end.
    Deterministic: the gate rebuilds this identically; the doc is never
    persisted as a second copy of the paper.
    """
    if not figtext or not figtext.get("figs"):
        return md
    key = str(figtext.get("paper_key") or "")
    paragraphs = md.split("\n\n")
    orphans = []
    for entry in figtext["figs"]:
        fig = str(entry.get("fig") or "")
        text = str(entry.get("figtext") or "").strip()
        if not text:
            continue
        block = _FIGTEXT_MARK.format(fig=fig, text=" ".join(text.split()))
        ref = f"figures/{key}/{fig}"
        for i, para in enumerate(paragraphs):
            if ref in para:
                paragraphs[i] = para + "\n\n" + block
                break
        else:
            orphans.append(block)
    doc = "\n\n".join(paragraphs)
    if orphans:
        doc += "\n\n## Unanchored figures (VLM readings)\n\n" + "\n\n".join(orphans)
    return doc


# ── Gates ─────────────────────────────────────────────────────────────


def _norm(s: str) -> str:
    s = re.sub(r"[#*_`|\[\]()>~\-]", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def _numeric_leaf_claims(value, path: str = "") -> list[tuple[str, str, str]]:
    """(json_path, numeric_token, run) for every numeric claim under ``value``.

    Numbers inside strings count too — "1.2 GPa at 77 K" carries two
    groundable claims. Booleans are not numerics. ``run`` is the whole
    number-like stretch of the packed STRING the token was cut from
    (digits, points, commas): a packed "doi 10.1016/j.x.2011.05.030" yields
    the tokens "2011.05" and "030", neither of which stands alone in the
    paper, but their run "2011.05.030" does. For a numeric leaf the run is
    the token itself.
    """
    out: list[tuple[str, str, str]] = []
    if isinstance(value, bool) or value is None:
        return out
    if isinstance(value, (int, float)):
        for tok in _NUM_RE.findall(_numeric_repr(value)):
            out.append((path, tok, tok.lstrip("-")))
    elif isinstance(value, str):
        for m in _NUM_RE.finditer(value):
            a, b = m.start(), m.end()
            while a > 0 and value[a - 1] in _RUN_CHARS:
                a -= 1
            while b < len(value) and value[b] in _RUN_CHARS:
                b += 1
            out.append((path, m.group(), value[a:b].strip(".,").lstrip("-")))
    elif isinstance(value, list):
        for i, v in enumerate(value):
            out.extend(_numeric_leaf_claims(v, f"{path}[{i}]"))
    elif isinstance(value, dict):
        for k, v in value.items():
            out.extend(_numeric_leaf_claims(v, f"{path}.{k}" if path else str(k)))
    return out


_RUN_CHARS = frozenset("0123456789.,")


def _numeric_repr(value) -> str:
    """A number as the claim it makes: repr, except that a float Python would
    print in e-notation is written out plainly -- repr(1e-05) is "1e-05",
    whose only token used to be the exponent "05" (2026-10-02 audit)."""
    r = repr(value)
    if "e" in r.lower() and isinstance(value, float):
        from decimal import Decimal

        r = format(Decimal(r), "f")
    return r


def _numeric_leaf_tokens(value, path: str = "") -> list[tuple[str, str]]:
    """(json_path, numeric_token) for every leaf under ``value``."""
    return [(p, tok) for p, tok, _ in _numeric_leaf_claims(value, path)]


_DIGITS = frozenset("0123456789")


def _stands_whole(u: str, text: str) -> bool:
    """Does the number ``u`` appear in ``text`` as a WHOLE number?

    Not touching a digit on the left (nor "<digit>." -- the tail of a
    decimal), and on the right allowed only trailing zeros: "0.8" stands in
    "0.80", "200" in "200.0" or "200.", but "0.5" never in "0.52", "63" never
    in "632", "200" never in "2000" or "200.5", "87" never in "2.87". A
    point that multiplies a power of ten ("1,90.10^{-9}") ends the number.
    """
    n, k = len(text), len(u)
    i = text.find(u)
    while i >= 0:
        ok = not (
            (i > 0 and text[i - 1] in _DIGITS)
            or (i > 1 and text[i - 1] == "." and text[i - 2] in _DIGITS)
        )
        j = i + k
        if ok and ("." in u or u.startswith(("0,", ","))):
            # trailing zeros: "0.8" in "0.80"; and "0,72" in "0,720" -- a
            # comma after a 0 is a decimal comma, never a thousands group
            while j < n and text[j] == "0":
                j += 1
        elif ok and j + 1 < n and text[j] == "." and text[j + 1] == "0":
            z = j + 1
            while z < n and text[z] == "0":
                z += 1
            if not (z < n and text[z] in _DIGITS):
                j = z
        if ok and not (
            (j < n and text[j] in _DIGITS)
            or (
                j + 1 < n
                and text[j] == "."
                and text[j + 1] in _DIGITS
                and not _POWER_OF_TEN_DOT.match(text, j)
            )
        ):
            return True
        i = text.find(u, i + 1)
    return False


#: A point used as the MULTIPLICATION dot before a power of ten -- Laue 1912's
#: "1,90.10^{-9} cm" is 1.90 x 10^-9 -- so "1.9" stands whole there.
_POWER_OF_TEN_DOT = re.compile(r"\.10 ?[\^{]")


#: A thousands-grouped integer ("17,500", "4 922", "1 234 567", and the
#: comma-space "15, 160" an OCR'd 1952 table prints -- 77 values of the
#: 2026-10-02 audit): one to three leading digits not themselves the tail of
#: a decimal, then groups of exactly three.
_THOUSANDS_RE = re.compile(r"(?<![\d.])\d{1,3}(?:(?:, |[ ,])\d{3})+(?!\d)")
#: A decimal whose FRACTION is grouped in threes, as ISO typesetting prints
#: it and OCR keeps it in table cells: "0.107 98", "0.113 78", "1.257 7".
_DECIMAL_GROUPS_RE = re.compile(r"(?<![\d.])\d+\.\d{3}(?: \d{3})*(?: \d{1,3})(?!\d)")
#: OCR's space after a decimal point in a table cell: "4. 19".
_SPLIT_POINT_RE = re.compile(r"(?<=\d\.) (?=\d)")


def _join_digit_groups(text: str) -> str:
    """``text`` with grouped and split numbers rejoined ("17500", "0.10798").

    An ADDITIONAL text a token may match, replacing the old whole-document
    compaction: stripping every space and comma also manufactured numbers
    the paper never prints ("0.1 0.05 0" -> "0.10.050", which "grounded" a
    packed 10.0). Joining only digit groups keeps the printed forms that
    compaction existed for -- measured on the 2026-10-02 audit of 2,269 packs.
    """
    text = _THOUSANDS_RE.sub(lambda m: re.sub(r"[ ,]", "", m.group()), text)
    return _DECIMAL_GROUPS_RE.sub(lambda m: m.group().replace(" ", ""), text)


def _join_split_points(text: str) -> str:
    """OCR's split decimal point rejoined ("4. 19" -> "4.19") -- its OWN text:
    applied together with the thousands join it turned a list marker and a
    value ("7. 1,250") into "7.1250", hiding the 1250 the join had made."""
    return _SPLIT_POINT_RE.sub("", text)


#: A space TYPESET inside a number: LaTeX ``\ ``, ``\,``, ``\;``, ``\:``,
#: ``\thinspace`` and the Unicode thin / narrow no-break / no-break spaces.
#: Chinese and ISO-style journals group digits this way; paddle keeps it as
#: LaTeX ("0.540\ 28 (11) nm", "1\,275 ^\circ C").
_NUMBER_SPACE_RE = re.compile(r"(?<=\d) ?(?:\\[ ,;:]|\\thinspace\b|[   ]) ?(?=\d)")


def _thin_space_variant(text: str) -> str:
    r"""``text`` with typeset number spaces read as plain spaces, or "" when it
    has none -- the form the digit-group joins above already rejoin.

    WHY THIS EXISTS. 2026-10-15: a Chinese Journal of Luminescence paper
    (doi_10.37188_cjl.20240219) prints its refined cell as
    ``a=0.540\ 28 (11) nm`` and its calcination as ``1\,275 ^\circ C``; Sonnet
    packed 0.54028 and 1275, and the gate rejected the pack for being right.
    ADDITIVE like the variants above: one more text a token may match, never a
    replacement for the document's own."""
    out = _NUMBER_SPACE_RE.sub(" ", text)
    return out if out != text else ""


#: A comma acting as a DECIMAL separator: between digits, with one or two
#: digits after it. Two exclusions carry real weight:
#:   * thousands separators always group in THREES, so {1,2} drops "1,234";
#:   * the trailing (?!\d{1,2},) drops CHAINS — an enumeration like
#:     "batches 1,2,3,4,5,6,7" otherwise reads as six decimal commas and
#:     can convince the convention detector below that a point-convention
#:     document is a comma-convention one, which then grounds a
#:     fabricated "1.2". Caught by test_point_convention_document_is_
#:     left_alone before this ever ran on the corpus.
#: 4+ digits after the comma are ALSO a decimal ("0,0571"): a thousands group
#: is exactly three, so only {3} is ambiguous. Laue 1912 (found 2026-09-07)
#: writes every ratio as 0,0555 / 0,0563 / 0,0571 — none matched, the paper
#: grounded at 0.39 while right.
#: The tail ends at a non-digit, not a word boundary: a unit glued to the
#: value ("288,2nm", "45,3mg", "18,8dB") is a decimal too, and \b fails
#: between a digit and a letter (a Hungarian LIBS thesis, 2026-10-20).
#: Substitution only: the convention EVIDENCE keeps \b, where a glued run
#: like a citation "21,23However" would let an English paper vote.
_DECIMAL_COMMA_RE = re.compile(r"(?<=\d),(?=\d{1,2}(?!\d)|\d{4,}(?!\d))(?!\d{1,2},)")
#: A point used the same way, for deciding which convention a doc follows.
_DECIMAL_POINT_RE = re.compile(r"\d\.\d")


#: EVIDENCE that a document uses the comma convention, as opposed to the
#: substitution pattern above. Requires TWO OR MORE digits before the
#: comma, because the cheap look-alikes are single-digit: citation
#: brackets ("[1,2]"), figure references ("Fig. 3,4") and short
#: enumerations all pair single digits, while real measurements
#: ("57,65 %", "1486,6 eV", "45,3 emu/g") carry a multi-digit integer
#: part. Counting only those keeps a bibliography from voting.
_DECIMAL_COMMA_EVIDENCE_RE = re.compile(
    # two-plus digits before + 1-2 after ("57,65"), OR any digits before +
    # 4-plus after ("0,0571"): a four-digit tail is neither a thousands
    # group nor a citation pair, so a leading zero still votes.
    r"(?<!\d)\d{2,},(?=\d{1,2}\b)(?!\d{1,2},)|(?<!\d)\d+,(?=\d{4,}\b)"
)


def _decimal_comma_variant(doc_n: str) -> str:
    """``doc_n`` with decimal commas rewritten as points, or "" if the
    document does not use that convention.

    WHY THIS EXISTS. The comma-stripped compact form below was added so
    thousands-separated numbers ground ("1,234,567" -> "1234567"). On a
    document that writes decimals with commas — French, Spanish,
    Portuguese, Russian, German, and plenty of European-published
    English — that same stripping DESTROYS the number: "57,65 %"
    compacts to "5765", so a correctly parsed 57.65 could never match
    and the paper was rejected for being right. Measured 2026-08-24:
    46% of corpus markdown contains decimal-comma numbers and 10% use
    the convention predominantly; 4 of the 5 standing ungrounded pack
    failures were this bug, not fabrication.

    GATED ON THE DOCUMENT'S OWN CONVENTION, deliberately. Rewriting
    unconditionally would turn an enumeration like "samples 1,2 and 3"
    into "1.2" and could ground a value the paper never states — the
    exact failure this gate exists to prevent. So the rewrite applies
    only where comma-decimals are frequent AND at least as common as
    point-decimals, which is the signature of a document that has
    committed to the convention.
    """
    # Evidence and substitution use DIFFERENT patterns on purpose. The
    # evidence bar is strict (multi-digit integer part) so only real
    # measurements vote; once the document has demonstrably committed to
    # the convention, substitution runs on the looser pattern so short
    # values like "5,5" convert too.
    #
    # NOT a ratio against point-decimals — that was the first attempt and
    # it failed on real documents: paddle's HTML tables, DOIs and version
    # strings contribute plenty of point-decimals, so a Russian paper
    # with 94 comma-decimals lost 94-to-190 and never engaged. An
    # absolute floor of demonstrably-measurement-shaped commas is the
    # signal; the point count is not evidence about the body text.
    if len(_DECIMAL_COMMA_EVIDENCE_RE.findall(doc_n)) < 5:
        return ""
    return _DECIMAL_COMMA_RE.sub(".", doc_n)


def comma_convention(doc: str) -> bool:
    """Does this document write decimals with commas? Decided once on the
    WHOLE document and handed to each window's gate (grounding_check's
    ``decimal_comma``): a window is too short to vote on its own."""
    return bool(_decimal_comma_variant(_norm(doc)))


#: LaTeX's braced separator: math mode prints a decimal comma as "1{,}78897"
#: (and a thousands group as "1{,}000"); unbraced, the comma rules read it.
_LATEX_SEP_RE = re.compile(r"\{([.,])\}")
#: A table cell the OCR split at its decimal separator: "<td>253</td><td>,3987"
#: is 253,3987 (an LIBS thesis's NIST wavelength table, 2026-10-20).
_SPLIT_CELL_RE = re.compile(r"(\d)\s*</t[dh]>\s*<t[dh][^>]*>\s*([.,]\d)")
#: THE EITHER/OR FORMS (operator, 2026-10-20: "if a true either-or case comes
#: up, flag, don't fail"). "1,606" is 1.606 under a decimal comma and 1606
#: under a thousands separator; "11, 6" is 11.6 with an OCR space, or a list.
#: A value that grounds only through one reading of such a form is FLAGGED
#: (grounding_check's ``ambiguous``) -- it passes the gate and waits for a
#: reviewer to say which reading the paper means (resolve_ambiguous_values).
#: A comma decimal standing alone in a table cell or beside a ± -- "<td>5,8</td>",
#: "$ 7,8 \pm 0,8 $" -- is a measurement whatever the paper's convention vote:
#: citation pairs never stand there. A Russian paper whose decimals are all
#: single-digit ("4,57", "0,95") never votes for the convention (2026-10-20).
_CELL_COMMA_RE = re.compile(
    r"(?:<t[dh][^>]*>|\\pm|±)\s*\$?\s*(\d+,\d+)\s*(?=\$|\\pm|±|</t[dh]>)"
)
_COMMA3_RE = re.compile(r"(?<![\d.,])(\d{1,3},\d{3})(?!\d|,\d)")
_SPACED_COMMA_RE = re.compile(r"(?<![\d.,])(\d{1,3}, \d{1,2})(?!\d)")
_PLAIN_INT_RE = re.compile(r"(?<![\d.,])(\d{4,6})(?!\d|[.,]\d)")
_SPACE_GROUP_RE = re.compile(r"(?<![\d.,])(\d{1,3})[ \u00a0\u2009\u202f](\d{3})(?!\d)")


#: A raised/middle dot acting as a DECIMAL POINT between digits: the OCR
#: renders the pre-1950s typographic decimal ("63·57") as LaTeX
#: ``63\cdot 57`` inside table cells, or keeps the Unicode dot. Digits on
#: both sides, optional spaces, and the right-hand side is NOT the start of a
#: power-of-ten product ("2\cdot 10^{-3}"), which is the one place a raised
#: dot between digits means multiplication.
_CDOT_DECIMAL_RE = re.compile(
    r"(?<=\d) ?(?:\\cdot|[\u00b7\u2219\u2022]) ?(?=\d)(?!10 ?[\^{])"
)


def _cdot_decimal_variant(doc_n: str) -> str:
    r"""``doc_n`` with raised-dot decimals rewritten as points, or "" when
    the document has none.

    WHY THIS EXISTS. Measured 2026-09-07 on the binder shelf: Barkla 1911
    tabulates atomic weights and absorbabilities as "63·57"; paddle writes
    that as ``63\cdot 57`` in the table cell, so a correctly packed 63.57
    grounded at 0.30 and the paper was rejected for being right — twice,
    because the gate feedback told the model to remove values the paper
    states. 6 of 24 binder papers and ~6% of accepted-corpus markdowns carry
    the form; the one pre-1935 paper the local model did pack "grounded" at
    1.0 by packing a single number.

    ADDITIVE, like the decimal-comma variant: this is one more text a token
    may match, never a replacement for the base document, so it can only
    turn a rejection of a stated value into an acceptance. Its exposure is a
    fabricated "a.b" that happens to appear as a product "a\cdot b" in the
    paper; the power-of-ten exclusion above removes the common case.
    """
    out = _CDOT_DECIMAL_RE.sub(".", doc_n)
    return out if out != doc_n else ""


# ── Printed forms that are not digit strings (2026-10-02 audit) ─────
#
# Four reviewers read 120 gate-flagged values against their papers: 55% were
# CORRECT, written in a form the matcher could not see. These are the forms;
# each yields VALUES (compared numerically) or an extra TEXT (matched whole),
# never a replacement for the paper's own text.

_SUP = "⁰¹²³⁴⁵⁶⁷⁸⁹"
_SUB = "₀₁₂₃₄₅₆₇₈₉"
_SUPSUB_TO_ASCII = str.maketrans(_SUP + _SUB + "⁻₋⁺₊", "0123456789" * 2 + "  ++")
_TIMES = r"(?:×|\\times|\\cdot|·|\*|[xX])"
#: m × 10^e with an EXPLICIT exponent marker (^, **, LaTeX braces or a
#: superscript): "3 x 10 mm" is a dimension, never 30.
_POW_ASCII_RE = re.compile(
    r"(?<![\d.])(\d+(?:[.,]\d+)?)\s*"
    + _TIMES
    + r"\s*10\s*(?:\^|\*\*)\s*\{*\s*([-−–+]?)\s*(\d+)"
)
_POW_SUP_RE = re.compile(
    r"(?<![\d.])(?:(\d+(?:[.,]\d+)?)\s*" + _TIMES + r"\s*)?10([⁻⁺]?)([" + _SUP + r"]+)"
)
_POW_BARE_RE = re.compile(r"(?<![\d.])10\s*\^\s*\{*\s*([-−–+]?)\s*(\d+)")
_E_NOTATION_RE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)[eE]([-+−]?\d+)(?!\w)")
#: E-notation the plain pattern misses: a comma mantissa ("6,22E+07", "2,4e+09")
#: and Fortran's D exponent ("5.0361D-03", USGS 1988). Both need a decimal
#: mantissa and a signed exponent, so "2D" and "3d-orbital" never match.
_E_NOTATION_X_RE = re.compile(
    r"(?<![\w.,])(\d+[.,]\d+) ?[eEdD] ?([-+−]) ?(\d+)(?!\w)"
)  # and OCR's spaces: "7.50E + 07"
_SCALE_WORD_RE = re.compile(
    r"(?<![\d.])(\d+(?:[.,]\d+)?)\s*(hundred|thousand|million|billion|trillion)\b", re.I
)
_SCALE = {
    "hundred": 1e2,
    "thousand": 1e3,
    "million": 1e6,
    "billion": 1e9,
    "trillion": 1e12,
}
_UNITS = "one two three four five six seven eight nine".split()
_TEENS = "ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_WORD_NUMBER_RE = re.compile(
    r"\b(?:("
    + "|".join(_TENS)
    + r")(?:[\s-]("
    + "|".join(_UNITS)
    + r"))?|("
    + "|".join(_TEENS)
    + r"))\b",
    re.I,
)
_HKL_RE = re.compile(r"\(\s*(\d)\s+(\d)\s+(\d)\s*\)")
_PERIOD_CHAIN_RE = re.compile(r"(?<![\d.,])\d{1,3}(?:\.\d{3}){2,}(?!\d|\.\d)")
_PERIOD_GROUP_RE = re.compile(r"(?<![\d.,])\d{1,3}\.\d{3}(?!\d|\.\d)")


def _num_key(v: float) -> float:
    return float(f"{abs(v):.10g}")


def _mantissa(m: str) -> float:
    return float(m.replace(",", "."))


def _signed(sign: str, digits: str) -> int:
    return -int(digits) if sign and sign in "-−–" else int(digits)


def _printed_values(doc: str) -> set[float]:
    """Numbers the paper prints in a form that is not a plain digit string:
    powers of ten, E-notation, number words, a numeral with a scale word."""
    out: set[float] = set()

    def add(v: float) -> None:
        if v and v == v and abs(v) < 1e300:
            out.add(_num_key(v))

    def scaled(m: float, e: int) -> None:
        # Exponents beyond a double's range are OCR noise ("3E400"), not
        # values: 10.0 ** 400 raises OverflowError, which took the whole
        # gate down on 2026-10-02 (caught in a corpus pass before a pack).
        if abs(e) <= 300:
            add(m * 10.0**e)

    for m in _POW_ASCII_RE.finditer(doc):
        scaled(_mantissa(m.group(1)), _signed(m.group(2), m.group(3)))
    for m in _POW_SUP_RE.finditer(doc):
        e = _signed(
            "-" if m.group(2) == "⁻" else "", m.group(3).translate(_SUPSUB_TO_ASCII)
        )
        scaled(_mantissa(m.group(1)) if m.group(1) else 1.0, e)
    for m in _POW_BARE_RE.finditer(doc):
        scaled(1.0, _signed(m.group(1), m.group(2)))
    for m in _E_NOTATION_RE.finditer(doc):
        scaled(float(m.group(1)), int(m.group(2).replace("−", "-")))
    for m in _E_NOTATION_X_RE.finditer(doc):
        scaled(_mantissa(m.group(1)), int((m.group(2) + m.group(3)).replace("−", "-")))
    for m in _SCALE_WORD_RE.finditer(doc):
        add(_mantissa(m.group(1)) * _SCALE[m.group(2).lower()])
    for m in _WORD_NUMBER_RE.finditer(doc):
        if m.group(3):
            add(10 + _TEENS.index(m.group(3).lower()))
        else:
            add(
                20
                + 10 * _TENS.index(m.group(1).lower())
                + (_UNITS.index(m.group(2).lower()) + 1 if m.group(2) else 0)
            )
    return out


def _extra_texts(doc: str, doc_n: str, comma_convention: bool) -> list[str]:
    """Additional texts a token may stand whole in: super/subscript digits
    written plainly (P₀.₉₃, ⁸⁰Kr; power-of-ten superscripts are values, not
    text), spaced Miller indices "(0 0 6)", and period thousands -- a chain
    "1.000.000" always, a single "50.000" only where decimals take commas."""
    texts = []
    plain = _POW_SUP_RE.sub(" ", doc_n).translate(_SUPSUB_TO_ASCII)
    if plain != doc_n:
        texts.append(plain)
    hkl = " ".join("".join(m.groups()) for m in _HKL_RE.finditer(doc))
    if hkl:
        texts.append(hkl)
    joined = _PERIOD_CHAIN_RE.sub(lambda m: m.group().replace(".", ""), doc_n)
    if comma_convention:
        joined = _PERIOD_GROUP_RE.sub(lambda m: m.group().replace(".", ""), joined)
    if joined != doc_n:
        texts.append(joined)
    return texts


def grounding_check(
    data: dict, doc: str, *, cap: int | None = 25, decimal_comma: bool = False
) -> dict:
    """Every numeric token in ``data`` must appear in the curator doc.

    The anti-fabrication gate: a value the paper (text or inlined
    figtext) never states cannot be packed. Matching runs against the
    normalized doc, its digit-group-joined form, and -- only for documents
    that use the convention -- a decimal-comma variant (see
    ``_decimal_comma_variant``) and a raised-dot variant.

    WHOLE NUMBERS ONLY (2026-10-02). A token used to ground if it was a
    SUBSTRING of the doc or of the doc with every space and comma removed.
    Audited over 300 production packs, 70 of 31,002 numbers grounded only
    that way and most were wrong: 0.5 packed from "0.52", 0.0 from
    "0.0008", 63 (a space group) from "632 nm", 200 from "2000", 10.0 from
    an axis reading "0.1 0.05 0". A token now grounds only where it stands
    whole (``_stands_whole``), or where the whole run of the packed string
    it came from does (an identifier like "2011.05.030"). Trailing zeros,
    decimal commas, raised-dot decimals and thousands separators still
    ground. What no matcher can catch: a stated number filed under the
    wrong quantity.
    """
    doc = _LATEX_SEP_RE.sub(r"\1", doc)
    doc_n = _norm(doc)
    doc_decimal = _decimal_comma_variant(doc_n)
    if decimal_comma and not doc_decimal:
        # The DOCUMENT writes decimals with commas (comma_convention), though
        # this window of it is too short to show it: a German thesis window
        # whose values are "3,2 %", "9,4 T" and "0,46" casts no vote (the
        # evidence needs two integer digits), so its correct packs failed the
        # window gate the whole-document gate passes (2026-10-20: 37 of 251
        # lingering missed windows).
        v = _DECIMAL_COMMA_RE.sub(".", doc_n)
        doc_decimal = v if v != doc_n else ""
    texts = [
        t
        for t in (
            doc_n,
            doc_decimal,
            _cdot_decimal_variant(doc_n),
            _thin_space_variant(doc_n),
        )
        if t
    ]
    texts += _extra_texts(doc, doc_n, bool(doc_decimal))
    comma_doc = bool(doc_decimal) or decimal_comma
    split = _SPLIT_CELL_RE.sub(r"\1\2", doc)
    split_n = _norm(split) if split != doc else ""
    if split_n:
        texts.append(split_n)
        if comma_doc:
            texts.append(_DECIMAL_COMMA_RE.sub(".", split_n))
    base = list(texts)
    texts += [j for t in base if (j := _join_digit_groups(t)) != t]
    texts += [j for t in base if (j := _join_split_points(t)) != t]
    # Grouping joined BEFORE normalisation too: _norm turns "(" into a space,
    # so "23 400(570)" -- a value and its uncertainty -- fused into 23400570.
    raw = _thin_space_variant(doc) or doc
    if (j := _norm(_join_digit_groups(raw))) not in texts:
        texts.append(j)
    values = _printed_values(doc)
    claims = _numeric_leaf_claims(data)
    either_text = doc_n + "\n" + split_n
    cell_commas = set(_CELL_COMMA_RE.findall(doc)) | set(_CELL_COMMA_RE.findall(split))
    comma3 = set(_COMMA3_RE.findall(either_text))
    spaced = set(_SPACED_COMMA_RE.findall(either_text)) if comma_doc else set()
    plain_ints = set(_PLAIN_INT_RE.findall(either_text)) if comma_doc else set()
    space_grouped = (
        {a + b for a, b in _SPACE_GROUP_RE.findall(doc)} if comma_doc else set()
    )

    def either_or(tok: str, grounded_already: bool) -> str:
        """The printed either/or form the token rests on, or "" (see _COMMA3_RE)."""
        u = tok.lstrip("-")
        m = re.fullmatch(r"(\d{1,3})\.(\d{1,3})", u)
        if m and not grounded_already:
            whole, frac = m.groups()
            # 1.606 from "1,606"; 1.6 from "1,600" (the float dropped the zeros).
            # A leading 0 is never a thousands group: "0,606" grounds outright.
            if whole != "0" and f"{whole},{frac.ljust(3, '0')}" in comma3:
                return f"{whole},{frac.ljust(3, '0')}"
            if comma_doc and len(frac) <= 2 and f"{whole}, {frac}" in spaced:
                return f"{whole}, {frac}"
        if (
            grounded_already
            and comma_doc
            and re.fullmatch(r"[1-9]\d{3,5}", u)  # "0478" is no integer reading
            and u not in plain_ints
            and u not in space_grouped
            and f"{u[:-3]},{u[-3:]}" in comma3
        ):
            # 1606 that stands only as "1,606" in a paper whose commas are decimals
            return f"{u[:-3]},{u[-3:]}"
        return ""

    # Match UNSIGNED: _norm strips '-' from the doc (markdown dash
    # punctuation), so a signed packed token can never match — live,
    # every negative quantity (Curie-Weiss theta, mixing enthalpies,
    # interaction parameters) failed grounding while sitting verbatim
    # in the paper's tables. Magnitude+digits is the grounding anchor;
    # the sign is not a fabrication discriminator.
    def grounded(tok: str, run: str) -> bool:
        u = tok.lstrip("-")
        candidates = {u, run, _join_digit_groups(run)}
        if "." in u:
            # A lone decimal comma in a paper that does not use the convention
            # often enough for the comma variant: "(0,87)", "12,0017 Å". Never a
            # three-digit fraction (a thousands group) -- unless the integer
            # part is 0, which no thousands grouping prints ("tg alpha 0,059")
            # -- and never "d,d" (a citation pair like [1,2]).
            whole, frac = u.split(".", 1)
            # A three-place fraction after FOUR or more integer digits is a
            # decimal: thousands groups lead with one to three ("1095,661",
            # histogram bin labels, 2026-10-21).
            if whole == "0" or (len(frac) >= 2 and (len(frac) != 3 or len(whole) >= 4)):
                candidates.add(f"{whole},{frac}")
            if whole == "0":
                # The leading zero dropped, as older tables print it (".85",
                # "-.04" in USGS reports; SPSS output in a comma paper prints
                # ",905" and "-,281"): 0.85 is the only value ".85" can be.
                candidates.add(f".{frac}")
                candidates.add(f",{frac}")
            if f"{whole},{frac}" in cell_commas and (len(frac) != 3 or whole == "0"):
                return True  # a three-place group stays either/or, even in a cell
        if re.fullmatch(r"\d+\.0+", u):
            candidates.add(u.split(".")[0])  # 10.0 packed for a printed "10"
        exp = re.search(r"[eE]([-+]?\d+)$", u)
        if exp and abs(int(exp.group(1))) <= 30:  # "5.9e-05" packed, "0.000059" printed
            try:
                from decimal import Decimal

                plain = format(Decimal(u), "f")
                candidates.add(plain.rstrip("0").rstrip(".") if "." in plain else plain)
            except ArithmeticError:
                pass
        if any(c and _stands_whole(c, t) for c in candidates for t in texts):
            return True
        try:
            return _num_key(float(u)) in values  # "7 × 10^5", "fifty-three"
        except ValueError:
            return False

    ungrounded: list[dict] = []
    ambiguous: list[dict] = []
    for path, tok, run in claims:
        ok = grounded(tok, run)
        printed = either_or(tok, ok)
        if printed:  # flagged, not failed: a reviewer says which reading it is
            ambiguous.append({"path": path, "token": tok, "printed": printed})
        elif not ok:
            ungrounded.append({"path": path, "token": tok})
    rate = 1.0 if not claims else 1 - len(ungrounded) / len(claims)
    return {
        "grounding_rate": round(rate, 4),
        "numeric_leaves": len(claims),
        "ungrounded": ungrounded[:cap] if cap is not None else ungrounded,
        "ambiguous": ambiguous,
        "passed": rate >= MIN_GROUNDING_RATE,
    }


def required_fields_check(envelope: dict) -> list[str]:
    """Missing/invalid required envelope fields (empty list = pass).

    IDENTITY (operator ruling 2026-09-03). The rule was `doi|arxiv_id`, which
    refused 332 accepted-or-pending papers -- theses and institutional reports
    from CORE, national registries and university repositories, two thirds of
    everything waiting on curation. They packed cleanly and were thrown away
    at the envelope. The envelope now requires an identity BLOCK rather than a
    DOI: whatever tier was resolved (doi, arxiv, openalex, a repository
    handle/urn, a CORE id) or the explicit "none". "none" is a legitimate,
    RECORDED state -- a consumer can tell an unidentified paper from one
    nobody looked at -- and `identifier_kind` says which tier it is, so a
    weakly-identified record is never mistaken for a DOI'd one.
    """
    problems = []
    for field in ("paper_key", "title", "license"):
        if not str(envelope.get(field) or "").strip():
            problems.append(f"missing {field}")
    kind = str(envelope.get("identifier_kind") or "").strip()
    if not kind:
        problems.append("missing identifier_kind (expected a tier or 'none')")
    elif kind != "none" and not str(envelope.get("identifier") or "").strip():
        problems.append(f"identifier_kind {kind!r} with no identifier")
    review = envelope.get("review") or {}
    if review.get("status") not in ("accepted", "denied"):
        problems.append("review.status not in accepted|denied")
    if not str(review.get("summary") or "").strip():
        problems.append("missing review.summary")
    data = envelope.get("data")
    if not isinstance(data, dict) or not data:
        problems.append("data empty or not an object")
    return problems


def _type_name(value) -> str:
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, dict):
        return "object"
    if isinstance(value, list):
        inner = {_type_name(v) for v in value}
        return f"list[{inner.pop()}]" if len(inner) == 1 else "list"
    return type(value).__name__


def _types_compatible(expected: str, actual: str) -> bool:
    """T and list[T] are one vocabulary slot, not a mismatch.

    The registry pins a key's type from its FIRST paper; a later paper
    with several phases/samples honestly needs a list of the same
    scalar (live: lattice_parameter_angstrom, one phase then three).
    Real drift (number vs string) still fails.
    """
    if actual == f"list[{expected}]" or expected == f"list[{actual}]":
        return True
    # A registry entry typed bare "list" was pinned by a paper whose value was
    # a MIXED list, so it says "a list of things" and cannot then refuse a list
    # of one kind of thing. Measured 2026-09-03: a window grounding 547 values
    # at 0.998 was thrown away because xps_peak_binding_energy_ev is registered
    # `list` and the pack sent `list[object]`.
    return "list" in (expected, actual) and (
        expected.startswith("list") and actual.startswith("list")
    )


def registry_check(data: dict, registry: dict) -> dict:
    """Per-key type consistency vs the registry + new-key inventory."""
    mismatches, new_keys, reused = [], [], []
    for key, value in data.items():
        entry = registry.get(key)
        if entry is None:
            new_keys.append(key)
            continue
        reused.append(key)
        expected = str(entry.get("type") or "")
        actual = _type_name(value)
        if expected and actual != expected and not _types_compatible(expected, actual):
            mismatches.append({"key": key, "expected": expected, "actual": actual})
    return {"type_mismatches": mismatches, "new_keys": new_keys, "reused_keys": reused}


def near_duplicate_keys(new_keys: list[str], registry: dict, data: dict) -> list[dict]:
    """New keys suspiciously close to existing ones (flag, don't merge).

    A near-duplicate is a probable synonym the model coined instead of
    reusing the registry ("yield_strength_mpa" vs "yield_strength") —
    string ratio >= NEAR_DUP_RATIO AND compatible value type.
    """
    flags = []
    for new in new_keys:
        new_n = new.lower().replace("-", "_")
        for existing, entry in registry.items():
            ratio = difflib.SequenceMatcher(
                None, new_n, existing.lower().replace("-", "_")
            ).ratio()
            if ratio >= NEAR_DUP_RATIO and _type_name(data.get(new)) == str(
                entry.get("type") or ""
            ):
                flags.append(
                    {"new_key": new, "existing": existing, "ratio": round(ratio, 3)}
                )
    return flags


# ── Key registry ──────────────────────────────────────────────────────


# ── canonical vocabulary (operator reform, 2026-08-22) ────────────────
#
# The registry grew to 1,522 observed keys, 94% used once. The reform
# tiers it: `core` (>=10 uses, 54 keys), `family` (753 keys annotated
# into six semantic families), `bespoke-pool` (764 idiosyncratic
# quantities kept AS a pool, observed for future overlap). Only
# UNIT-SAFE spelling variants merge (12 aliases in
# databank/dataset/key_aliases.json): plural/filler/unit-spelling
# differences of the SAME unit. Cross-unit (um vs nm) and
# digit-parameterized keys (ph2/ph3, formula_2) never merge — those
# digits carry conditions, and a merge would corrupt values.

_KEY_FAMILY_PATTERNS = [
    (
        "composition",
        r"composition|content|concentration|ratio|formula|elemental|stoichi",
    ),
    (
        "instrument",
        r"laser|voltage|current|power|detector|resolution|exposure|wavelength|source|excitation|spectrometer|diffractometer|grating",
    ),
    ("peaks", r"peak|band|shift|line|mode|assign|wavenumber|frequenc|2theta|dspacing"),
    ("conditions", r"temperature|pressure|time|duration|humidit|atmosphere|ph\b|rate"),
    (
        "sample",
        r"sample|specimen|prep|synthesi|anneal|sinter|deposit|coating|substrate|particle|grain",
    ),
    ("structure", r"crystal|lattice|space_group|phase|structure|cell|symmetry"),
]


def key_family(key: str) -> str:
    """The semantic family a key belongs to, '' when bespoke."""
    low = key.lower()
    for fam, pat in _KEY_FAMILY_PATTERNS:
        if re.search(pat, low):
            return fam
    return ""


async def load_key_aliases(effects) -> dict:
    """alias -> canonical spelling, {} when the map is absent."""
    try:
        fc = await effects.read_file("databank/dataset/key_aliases.json")
        if getattr(fc, "exists", False):
            return json.loads(fc.content)
    except Exception:  # noqa: BLE001 — canonicalization is best-effort
        pass
    return {}


def canonicalize_pack_keys(data: dict, aliases: dict) -> dict:
    """Rename aliased keys to their canonical spellings; merge lists on
    collision, first-value-wins otherwise."""
    if not aliases:
        return data
    out: dict = {}
    for k, v in data.items():
        ck = aliases.get(k, k)
        if ck in out:
            if isinstance(out[ck], list) and isinstance(v, list):
                out[ck] = out[ck] + [x for x in v if x not in out[ck]]
        else:
            out[ck] = v
    return out


def update_key_registry(registry: dict, data: dict, paper_key: str) -> dict:
    """Fold an ACCEPTED pack into the registry (returns the same dict).

    Deterministic bookkeeping only — descriptions come from the first
    exemplar; near-duplicate merging is a later, separate pass.
    """
    for key, value in data.items():
        entry = registry.get(key)
        if entry is None:
            exemplar = json.dumps(value, ensure_ascii=False)
            fam = key_family(key)
            registry[key] = {
                "type": _type_name(value),
                "description": "",
                "exemplar": exemplar[:120],
                "count": 1,
                "first_paper": paper_key,
                "similar_to": [],
                # tier: promoted to "core" by count in later passes; new
                # keys start as their family or in the observed pool.
                "tier": "family" if fam else "bespoke-pool",
                **({"family": fam} if fam else {}),
            }
        else:
            entry["count"] = int(entry.get("count") or 0) + 1
            # WIDEN, don't drift. _types_compatible already lets a paper with
            # several values send list[T] where the registry says T, so the
            # pack passes -- but the entry kept saying T forever and the
            # registry stopped describing its own data. Worse, a model reading
            # the registry block sees a scalar and coins the plural spelling
            # instead, which is how 19 duplicate key pairs were manufactured
            # (spectrometer_model/spectrometer_models). A container is the
            # honest slot: list[T] holds one value, T cannot hold several.
            actual = _type_name(value)
            if actual == f"list[{entry.get('type')}]":
                from datetime import datetime, timezone

                entry["type"] = actual
                entry["widened_at"] = datetime.now(timezone.utc).date().isoformat()
    return registry


def coinage_verdict(registry: dict, data: dict) -> dict:
    """Should this pack's NEW keys be folded into the registry, or held?

    Pure: the thresholds above against the pack's key set and the
    registry's maturity. Returned fields ride on pack_quality.
    """
    new = [k for k in data if k not in registry]
    reused = [k for k in data if k in registry]
    shared = sum(
        1
        for e in registry.values()
        if isinstance(e, dict) and int(e.get("count") or 0) >= 2
    )
    mature = shared >= COINAGE_MATURE_SHARED_KEYS
    excessive = len(new) > COINAGE_MAX_NEW and len(new) > COINAGE_RATIO * len(reused)
    held = mature and excessive
    if held:
        rule = (
            f"{len(new)} new keys > {COINAGE_MAX_NEW} and > {COINAGE_RATIO:g}x "
            f"{len(reused)} reused; registry mature ({shared} shared keys)"
        )
    elif excessive:
        rule = f"excessive coinage tolerated: registry green ({shared} shared keys)"
    else:
        rule = ""
    return {
        "coinage_quarantined": len(new) if held else 0,
        "coinage_rule": rule,
        "registry_shared_keys": shared,
        "_new": new,
        "_reused": reused,
    }


async def _load_quarantine(effects) -> dict:
    fc = await effects.read_file(KEY_QUARANTINE_PATH)
    if not getattr(fc, "exists", False) or not fc.content.strip():
        return {}
    try:
        data = json.loads(fc.content)
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


async def fold_pack_into_registry(
    effects, registry: dict, data: dict, paper_key: str
) -> dict:
    """Fold an accepted pack into the registry under the coinage guard.

    Held keys go to KEY_QUARANTINE_PATH with exemplar, first paper and a
    count that grows when another paper coins the same key -- a second
    independent coinage is evidence of real vocabulary, which is what the
    review tool promotes on. Reused keys always count. Saves the registry.
    """
    from datetime import datetime, timezone

    v = coinage_verdict(registry, data)
    new, reused = v.pop("_new"), v.pop("_reused")
    if v["coinage_quarantined"]:
        update_key_registry(registry, {k: data[k] for k in reused}, paper_key)
        q = await _load_quarantine(effects)
        stamp = datetime.now(timezone.utc).isoformat()
        for k in new:
            e = q.get(k)
            if not isinstance(e, dict):
                q[k] = {
                    "type": _type_name(data[k]),
                    "exemplar": json.dumps(data[k], ensure_ascii=False)[:120],
                    "count": 1,
                    "first_paper": paper_key,
                    "papers": [paper_key],
                    "quarantined_at": stamp,
                }
            else:
                if paper_key not in (e.get("papers") or []):
                    e["count"] = int(e.get("count") or 0) + 1
                    e.setdefault("papers", []).append(paper_key)
        await effects.write_file(
            KEY_QUARANTINE_PATH, json.dumps(q, indent=1, ensure_ascii=False)
        )
        logger.warning(
            "coinage guard: %s held %d new keys out of the registry (%s)",
            paper_key,
            len(new),
            v["coinage_rule"],
        )
    else:
        update_key_registry(registry, data, paper_key)
        if v["coinage_rule"]:
            logger.info("coinage guard: %s -- %s", paper_key, v["coinage_rule"])
    await _save_registry(effects, registry)
    return v


# EXEMPLARS ARE SHAPES, NOT VALUES (operator ruling 2026-10-02). Each registry
# line showed the first paper's real value ("xrd_wavelength_angstrom ... e.g.
# 1.54"), and the 2026-10-02 audit of gate-flagged values found models pasting
# them into papers that never state them: ICSD/PDF card codes in 12-16 packs,
# 1.54 A for a Co Kalpha paper and for a thesis with no XRD, 1064 nm for an
# Nd:KGW laser, 128 scans, pH 8.2 -- 112 flagged values in 52 packs, and the
# copies that happened to ground elsewhere in their paper were invisible. A
# number in an exemplar is now masked digit for digit ("1.54" -> "x.xx",
# "ICSD 01-080-0019" -> "ICSD xx-xxx-xxxx"): the key's shape and units stay,
# the value does not. Digits glued to a name are kept: formula subscripts
# (Fe2O3, H2O), unit exponents in key names (peak_cm-1), alloy and identifier
# parts (Ti-6Al-4V, d_200) are structure, not a copyable measurement.
_EXEMPLAR_NUMBER_RE = re.compile(r"(?<!\w)(?<![^\W\d_]-)\d+")
#: A masked exemplar copied into a pack: runs of x joined like a number, at
#: least one run two long ("x.xx", "xx-xxx-xxxx") -- an equation's
#: "(x-x_{0})" has single x's and failed a real pack on the first pass.
_PLACEHOLDER_RE = re.compile(
    r"(?<![^\W\d_])(?=[x.,:/-]*xx)x+(?:[.,:/-]x+)+(?![^\W\d_])|\bx{3,}\b"
)


def mask_exemplar(text: str) -> str:
    return _EXEMPLAR_NUMBER_RE.sub(lambda m: "x" * len(m.group()), text)


def placeholder_leaves(value, path: str = "") -> list[str]:
    """Paths of string leaves carrying a masked-exemplar placeholder."""
    if isinstance(value, str):
        return [path] if _PLACEHOLDER_RE.search(value) else []
    if isinstance(value, list):
        return [
            p
            for i, v in enumerate(value)
            for p in placeholder_leaves(v, f"{path}[{i}]")
        ]
    if isinstance(value, dict):
        return [
            p
            for k, v in value.items()
            for p in placeholder_leaves(v, f"{path}.{k}" if path else str(k))
        ]
    return []


def format_key_registry(registry: dict, top_n: int = REGISTRY_PROMPT_TOP_N) -> str:
    """Prompt block: the current vocabulary, most-used first.

    Presented to the pack turn so the model reuses an equivalent key
    instead of coining a synonym; new keys stay allowed for genuinely
    new quantities.
    """
    if not registry:
        return "(registry is empty — this is the first paper; coin clear, unit-suffixed keys)"
    ranked = sorted(registry.items(), key=lambda kv: -int(kv[1].get("count") or 0))
    lines = []
    for key, entry in ranked[:top_n]:
        desc = str(entry.get("description") or "").strip()
        line = f"- {key} ({entry.get('type')}, {entry.get('count')} paper(s))"
        if desc:
            line += f": {desc}"
        line += f" — e.g. {mask_exemplar(str(entry.get('exemplar') or ''))}"
        lines.append(line)
    if len(ranked) > top_n:
        lines.append(f"...and {len(ranked) - top_n} more keys")
    return "\n".join(lines)


# ── Stage constants ───────────────────────────────────────────────────

FIG_BATCH_SIZE = 3
# Figures, not papers, are what the dispatch actually spends. At the endpoint's
# measured ~37s/figure this budget is ~37 min against FIG_TIMEOUT_S=3600, which
# leaves headroom for a slow figure without letting three figure-heavy papers
# (this corpus has 54, 53 and 40) walk the batch past its own timeout.
FIG_BATCH_FIGURES = 60
FIG_TIMEOUT_S = 3600
CURATE_SESSION_TTL = 1800  # a paper's review+pack passes span many minutes

FIG_GOAL_SIGNATURE = "corpus-fig-review"
CURATE_GOAL_SIGNATURE = "corpus-curate"

_FIG_TOOL_PY = "tools/fig_review/.venv/bin/python"
_FIG_TOOL_SCRIPT = "tools/fig_review/fig_review.py"

# WHO READS THE FIGURES. Default llmvp: the fleet server's GraphQL
# visionCompletion, i.e. whatever model the active config serves. That settles the open FIG_MODEL
# question by removing it — model choice belongs to LLMVP's config, not to a
# constant in a curation action.
#
# The retired constant was "mlx-community/Qwen3-VL-8B-Instruct-8bit", marked
# "M6's vision bake-off decides the production model; mid-size default". That
# bake-off ran on 2026-08-11 and ANSWERED it: the whole Qwen3-VL MLX family
# (4B/8B/30B-A3B) went in with every other mmproj-bearing model in the initial
# pass and was dominated on BOTH speed and transcription quality, so it never
# reached the 10-figure final. muse-glimmer-30b won that final at 145/192, and
# scored 155/192 re-measured through this endpoint. The incumbent was not
# untested — it was beaten, and had simply never been replaced.
#
# `mlx` keeps the private mlx_vlm.server child, which needs no server running
# and reaches MLX-only models; it then needs --model again.
FIG_BACKEND_DEFAULT = "llmvp"
# NO DEFAULT MLX MODEL, deliberately. It used to be Qwen3-VL-8B-8bit; that
# family was retired after losing the bake-off and its 45GB of weights were
# deleted on 2026-08-12. Keeping the name here would make the mlx opt-in
# silently re-download 9.2GB of a beaten model. Name one explicitly instead —
# fig_review fails fast and says so when the mlx backend has no --model.
FIG_MODEL = ""


def _fig_backend() -> str:
    """Read at call time, not import time, so a station's env actually
    reaches an already-imported module (and tests can flip it)."""
    import os

    return os.environ.get("OUROBOROS_FIG_BACKEND", FIG_BACKEND_DEFAULT)


def _fig_mlx_model() -> str:
    """The MLX model for the opt-in path — env only, no baked-in default."""
    import os

    return os.environ.get("OUROBOROS_FIG_MLX_MODEL", FIG_MODEL)


def _active_text_model() -> str:
    """The LLMVP config name serving this run (per-paper provenance —
    the denial second-opinion pass runs a different model over the same
    corpus, so 'which model said this' must live on the record)."""
    import os

    try:
        # Sanctioned raw read: repo-level server config OUTSIDE the workspace
        # root — the workspace-scoped effects seam cannot reach it by design.
        path = os.path.join(_repo_root(), "llmvp", "active_config.txt")
        # the pointer may name a folder path (`family/stem`); the model's name is the file stem
        name = open(path).read().strip().removesuffix(".yaml").rsplit("/", 1)[-1]
        return name or "unknown"
    except OSError:
        return "unknown"


def _provenance_model(effects) -> str:
    """Which model actually reviewed and packed this paper. A lane routed to
    another engine (ChildEffects.inference_domain -> llmvp_domains[domain])
    ran on THAT domain's model; only a lane on the default server ran on the
    config named in llmvp/active_config.txt. Before this, every pack a remote
    lane produced was stamped with the LOCAL server's config."""
    from agent.effects.route import lane_route

    model = str(lane_route(effects).get("model") or "")
    if model:
        return model
    # FLEET MODE (symmetric lanes P6): the local host's model as the fleet
    # records it -- the one source every lane's routing derives from -- not
    # a file beside the server config.
    fleet = getattr(effects, "_fleet", None) or {}
    local = (
        ((fleet.get("hosts") or {}).get("local") or {})
        if isinstance(fleet, dict)
        else {}
    )
    return str(local.get("model") or "") or _active_text_model()


def _prompts_dir():
    import os

    return os.path.join(_repo_root(), "prompts")


# EXTRACTION STATES THIS STAGE WILL CONSUME.
#
# `extract_unverified` is here by operator decision (2026-08-14). It means OCR
# produced a document but the source PDF has NO TEXT LAYER to check it against
# — which is the scanned-paper case OCR exists for. Verification cannot ever
# succeed there: there is nothing to compare with, and re-running produces the
# same unverifiable result, so holding these forever only guaranteed they were
# never looked at.
#
# The curator is a competent judge of them because its own gate does not depend
# on the missing text layer: `grounding_check` matches the extracted data
# against the CURATOR DOC — the markdown itself — so it works identically on a
# scan. What it cannot detect is an OCR that hallucinated the scan wholesale
# and reads plausibly; that residual risk is the reason the STATUS IS NOT
# REWRITTEN. A promoted paper keeps `extract_unverified`, so an audit can
# always separate "machine-verified against a publisher text layer" from
# "admitted on curator judgement alone".
#
# extract_lingual joined 2026-08-29 (post-acceptance translation, executing
# the 2026-08-22 lane-closure design): the curator reviews non-English
# originals accurately — all 22 untranslated non-en denials were substantive
# content verdicts — so lingual papers pay the acceptance tax FIRST and only
# the accepted ones spend translate seats (_translation_pending gates on
# review_status == "accepted"). The status stays extract_lingual through
# review; the translation drain books it to "extracted" + writes the .en.md
# beside the source, which _build_doc_for already prefers by convention.
_EXTRACTION_USABLE = ("extracted", "extract_unverified", "extract_lingual")


#: TEXT-FIRST CURATION FOR FIGURE-HEAVY PAPERS (operator, 2026-10-07). A paper
#: with at least this many figures is reviewed on its TEXT first, and its
#: figures are read only once it is accepted (the pack still reads them).
#: History: of 5,141 reviewed papers whose figures were read, papers with
#: 50-99 figures were denied 59 % of the time, 100-199 80 %, 200+ 69 %
#: (against ~40 % below 50); reading the figures of denied papers at or above
#: 50 cost 38,066 of 128,327 figure reads, ~30 % of all figure reading. On
#: 2026-10-07 the queue owing figures was 69 books/theses (9,686 figures),
#: figure reading had become the drain's critical path, and a 306-figure
#: science-policy report was waiting to be read in full before its denial.
#: OUROBOROS_FIGS_AFTER_REVIEW overrides; 0 restores figures-before-review.
FIGS_AFTER_REVIEW_MIN = 50


def _figs_after_review_min() -> int:
    raw = os.environ.get("OUROBOROS_FIGS_AFTER_REVIEW", "").strip()
    try:
        return max(0, int(raw)) if raw else FIGS_AFTER_REVIEW_MIN
    except ValueError:
        return FIGS_AFTER_REVIEW_MIN


def _figs_after_review(record: dict) -> bool:
    """Is this record reviewed on its text before its figures are read?
    Supplement children are never curated, so they keep figures-first."""
    n = _figs_after_review_min()
    return (
        n > 0
        and record.get("record_kind") != "supplement"
        and int(record.get("figure_count") or 0) >= n
    )


def _fig_pending(record: dict) -> bool:
    """A record the fig-review pass still owes work to. A figure-heavy paper
    (_figs_after_review) is owed figure reads only once it is ACCEPTED: a
    denial never reads them, an unreviewed paper waits for its verdict."""
    # A DUPLICATE (`duplicate_of`: the same work under a second identity,
    # scholarly_actions' catalog flag, set on accepted copies 2026-10-09)
    # is owed nothing: its twin carries the paper. A document HELD for its
    # OCR loops (agent/ocr_loops.py) is owed nothing until it is released.
    if record.get("duplicate_of") or ocr_loops.held(record):
        return False
    if not (
        record.get("extraction_status") in _EXTRACTION_USABLE
        and int(record.get("figure_count") or 0) > 0
        and record.get("figtext_status") not in ("figtext_done", "figtext_failed")
    ):
        return False
    if _figs_after_review(record) and record.get("review_status") != "accepted":
        return False
    return True


def _figtext_ready(record: dict) -> bool:
    """Fig pass terminal for this record (done, failed, or no figures)."""
    return int(record.get("figure_count") or 0) == 0 or record.get(
        "figtext_status"
    ) in ("figtext_done", "figtext_failed")


def _curation_pending(record: dict) -> bool:
    """A record the curate pass still owes work to.

    Terminal review states: denied, review_failed. An accepted paper
    stays pending until its pack reaches packed | pack_failed.

    A SUPPLEMENT CHILD RECORD (record_kind == "supplement", spawned by
    tools/supplement_records.py) is never curated or packed on its own: it
    inherits its parent's acceptance and enters training as a marked
    document beside the parent. It still takes OCR, figtext and translation
    — those predicates are unchanged — but this stage owes it nothing.
    """
    if record.get("record_kind") == "supplement":
        return False
    # A DUPLICATE (`duplicate_of`: the same work under a second identity,
    # scholarly_actions' catalog flag, set on accepted copies 2026-10-09)
    # is owed nothing: its twin carries the paper. A document HELD for its
    # OCR loops (agent/ocr_loops.py) is owed nothing until it is released.
    if record.get("duplicate_of") or ocr_loops.held(record):
        return False
    if record.get("extraction_status") not in _EXTRACTION_USABLE:
        return False
    review = record.get("review_status") or ""
    if (
        not review
        and record.get("translate_before_review")
        and not record.get("translated")
    ):
        return False  # tagged to translate first: its review reads the English
    if not review and ocr_loops.patch_before_review(record):
        return False  # its English is patched first, for the same reason
    if not _figtext_ready(record):
        # Figures unread: only an UNREVIEWED figure-heavy paper is owed work
        # here (its text-first review); once accepted it waits for its
        # figure reads before the pack, like the translation wait below.
        if review or not _figs_after_review(record):
            return False
    if review in ("denied", "review_failed"):
        return False
    if review == "accepted":
        if record.get("pack_status") in ("packed", "pack_failed"):
            return False
        # AN ACCEPTED LINGUAL PAPER WAITS FOR ITS TRANSLATION. The review may
        # judge the original -- the curator reads it fine -- but the pack must
        # be English: the models this corpus feeds for continued pre-training
        # are too small for multilingual packs (operator ruling 2026-09-06).
        # The translate lane picks up exactly this state (accepted +
        # extract_lingual + untranslated) and, on success, sets
        # extraction_status back to "extracted" and translated=True, at which
        # point the paper is pack-eligible again; on the third failure it
        # becomes translate_failed, which is not a usable status and so falls
        # out above.
        if record.get("extraction_status") == "extract_lingual" and not record.get(
            "translated"
        ):
            return False
        # AN ACCEPTED PAPER WITH TABLES WAITS FOR TABLE TRIAGE (2026-10-03),
        # the same shape as the translation wait: the table_triage lane takes
        # exactly this state and books a terminal table_triage_status, after
        # which the pack reads the corrected tables (table_triage_actions).
        from agent.actions.table_triage_actions import awaiting_table_triage

        if awaiting_table_triage(record):
            return False
        return True
    return True  # review not yet run


def _pack_waiting(record: dict) -> bool:
    """An accepted paper still owed a pack that waits on a prerequisite lane
    (translation, table triage). Not selectable -- _curation_pending says so
    -- but still WORK: the completion checks must not read it as done."""
    if (
        record.get("record_kind") == "supplement"
        or record.get("duplicate_of")
        or ocr_loops.held(record)
    ):
        return False
    if record.get("review_status") != "accepted" or record.get("pack_status") in (
        "packed",
        "pack_failed",
    ):
        return False
    if not _figtext_ready(record):
        return True  # accepted on its text; its figures are being read
    if record.get("extraction_status") == "extract_lingual" and not record.get(
        "translated"
    ):
        return True
    from agent.actions.table_triage_actions import awaiting_table_triage

    return awaiting_table_triage(record)


# ── Drain backlog: the gate's admission check ─────────────────────────


def drain_backlog(databank: dict) -> dict[str, int]:
    """Owed downstream work by stage, by the drains' OWN pending predicates
    (gate admission in v2, supervise_corpus in v3)."""
    from agent.actions.extraction_actions import (
        _extraction_pending,
        _translation_pending,
    )

    by_stage = {"extract": 0, "figtext": 0, "curate": 0, "translate": 0}
    for rec in databank.values():
        if _extraction_pending(rec):
            by_stage["extract"] += 1
        if _fig_pending(rec):
            by_stage["figtext"] += 1
        if _curation_pending(rec):
            by_stage["curate"] += 1
        if _translation_pending(rec):
            by_stage["translate"] += 1
    return by_stage


#: The corpus fingerprint (accepted, records) at the last gate run made short of a
#: milestone; the gate is not re-admitted until it changes (action_check_drain_backlog).
_LAST_SHORT_GATE: dict = {}


async def action_check_drain_backlog(step_input):
    """How much unfinished pipeline work is waiting, by stage.

    WHY THE GATE NEEDS THIS. The research gate asks "is the corpus
    covered?" — a question whose answer is only stable once the pipeline
    has drained. Asked while thousands of papers are still queued it
    reports a shortfall, `harvest_research_findings` reopens the aspect,
    discovery finds nothing new (its queries are exhausted), the gate is
    re-asked, and the controller spins. Measured 2026-09-01: 1,479
    gate_fails against 96 curate rounds, both engines idle, two packs in
    six hours — the lanes had 1,548 papers ready and could not get the
    event loop.

    So the gate is treated as a JOB that must be ADMITTED, exactly as a
    worker lane is admitted against free seats (scheduler/capacity_model).
    A lane waits for capacity; the gate waits for the backlog to clear.
    The difference from a plain retry cap is that this is not a guess
    about how many failures are too many — it is the actual condition
    under which the gate's answer means anything.

    Counts reuse the drains' OWN pending predicates rather than
    re-deriving them, so "pending" cannot drift between the lane that
    does the work and the gate that waits for it.

    Context: none. Result: backlog, by_stage, admitted.
    """
    from agent.actions.scholarly_actions import read_databank
    from agent.models import StepOutput

    effects = step_input.effects
    try:
        databank = await read_databank(effects)
    except Exception as e:  # noqa: BLE001 — an unreadable databank must not
        # wedge the controller; admit the gate and let it decide.
        logger.warning("drain backlog unreadable (%s) — admitting the gate", e)
        return StepOutput(
            result={"backlog": 0, "by_stage": {}, "admitted": True},
            observations="drain backlog unreadable; gate admitted",
        )

    by_stage = drain_backlog(databank)
    backlog = sum(by_stage.values())
    admitted = backlog == 0
    detail = ", ".join(f"{k} {v}" for k, v in by_stage.items() if v)
    # CORPUS-SHAPE MILESTONES (agent/milestones.py, 2026-10-10): measured every
    # cycle, goals kept in step, intake closed once every milestone is met.
    # Short of a milestone, a drained pipeline re-admits the gate only after
    # the corpus changed since its last failed run: the gate's harvest sends
    # the short charters back to discovery, and an exhausted search must
    # stand down rather than spin the gate.
    from agent import milestones

    ms = None
    try:
        ms = await milestones.cycle(effects, step_input.context.get("mission"))
    except Exception:  # noqa: BLE001 -- milestones must never wedge the controller
        logger.exception("milestone cycle failed; gate admission unchanged")
    if ms is not None and admitted and not ms["all_met"]:
        fingerprint = (ms["accepted"], len(databank))
        if _LAST_SHORT_GATE.get("fp") == fingerprint:
            admitted = False
            detail = "milestones short and the corpus unchanged since the last gate"
        else:
            _LAST_SHORT_GATE["fp"] = fingerprint
    shape = ""
    if ms is not None:
        shape = (
            f"; milestones {'met' if ms['all_met'] else 'short'}, intake {ms['intake']}"
        )
    return StepOutput(
        result={
            "backlog": backlog,
            "by_stage": by_stage,
            "admitted": admitted,
            "milestones": ms,
        },
        observations=(
            f"drain backlog {backlog} ({detail}) — gate stands down{shape}"
            if not admitted
            else f"pipeline drained — gate admitted{shape}"
        ),
    )


async def _load_registry(effects) -> dict:
    fc = await effects.read_file(KEY_REGISTRY_PATH)
    if not getattr(fc, "exists", False) or not fc.content.strip():
        return {}
    try:
        data = json.loads(fc.content)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        logger.warning("key_registry.json unparseable — starting fresh")
        return {}


async def _save_registry(effects, registry: dict) -> None:
    await effects.write_file(
        KEY_REGISTRY_PATH, json.dumps(registry, indent=1, ensure_ascii=False)
    )


async def _load_figtext(effects, paper_key: str) -> dict | None:
    fc = await effects.read_file(f"{FIGTEXT_DIR}/{paper_key}.json")
    if not getattr(fc, "exists", False):
        return None
    try:
        data = json.loads(fc.content)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None


async def _figtext_model(effects, paper_key: str) -> str:
    """Which VLM actually read THIS paper's figures.

    Read from the sidecar rather than assumed from config: under the llmvp
    backend the caller does not choose the model — LLMVP's active config
    does — so a constant here would record a guess. Papers processed before
    the backend changed keep the model that really read them, which is the
    whole point of provenance.
    """
    figtext = await _load_figtext(effects, paper_key)
    served = str((figtext or {}).get("model") or "").strip()
    # "unknown" beats an empty string in a dataset envelope, which would read
    # as "no VLM involved" rather than "the sidecar did not say".
    return served or "unknown"


# ── Actions: goals + sweeps ───────────────────────────────────────────


async def action_derive_curation_goals(step_input):
    """Bootstrap the two corpus-level goals (idempotent by signature).

    fig_review sweeps VLM figure readings; curate reviews + packs each
    paper. The databank is the plan — a databank without extracted
    papers means this flow set has nothing to do.
    """
    from agent.actions.scholarly_actions import read_databank
    from agent.models import StepOutput
    from agent.persistence.models import GoalRecord

    effects = step_input.effects
    mission = step_input.context.get("mission")
    if not mission or not effects:
        return StepOutput(
            result={"goals_ready": False},
            observations="No mission/effects — cannot derive curation goals",
        )

    databank = await read_databank(effects)
    extracted = sum(
        1 for r in databank.values() if r.get("extraction_status") in _EXTRACTION_USABLE
    )
    if not extracted:
        return StepOutput(
            result={"goals_ready": False, "created": 0},
            observations=(
                "Databank has no extracted papers — run an extractor mission first"
            ),
        )

    created = 0
    existing = {g.finding_signature for g in mission.goals}
    if FIG_GOAL_SIGNATURE not in existing:
        mission.goals.append(
            GoalRecord(
                description="VLM figure readings (figtext) for every extracted paper",
                type="fig_review",
                status="incomplete",
                finding_signature=FIG_GOAL_SIGNATURE,
            )
        )
        created += 1
    if CURATE_GOAL_SIGNATURE not in existing:
        mission.goals.append(
            GoalRecord(
                description=(
                    f"Review + pack every extracted paper ({extracted} in the databank)"
                ),
                type="curate",
                status="incomplete",
                finding_signature=CURATE_GOAL_SIGNATURE,
            )
        )
        created += 1
    if created:
        await effects.save_mission(mission)
    return StepOutput(
        result={"goals_ready": True, "created": created},
        observations=f"Curation goals ready ({extracted} extracted papers)",
    )


def _fig_batch(databank: dict) -> list[str]:
    """The next batch, budgeted by FIGURES rather than papers.

    A paper-count batch was safe against an 8B MLX model at a few seconds a
    figure. It is not safe against the endpoint: muse reads a figure in ~16s
    on this rig (measured 2026-08-16, afc65ec, once the vision projector moved
    to CUDA1; it was ~37s on the M1, and that stale constant over-budgeted
    figure batches by more than 2x). This corpus has papers with 54, 53 and 40
    figures — three of those in one dispatch still approaches the 3600s
    timeout, and the batch would die mid-flight with every paper in it booking
    figtext_failed, having done the work.

    So the unit of work is the figure, which is what actually costs time.
    FIG_BATCH_SIZE still caps the paper count (a batch of many tiny papers
    stays bounded), and a single paper over the figure budget is ALWAYS
    dispatched alone rather than skipped — it must still get its turn.
    """
    pending = sorted(k for k, r in databank.items() if _fig_pending(r))
    batch: list[str] = []
    figures = 0
    for key in pending:
        n = int((databank.get(key) or {}).get("figure_count") or 0)
        if batch and (figures + n > FIG_BATCH_FIGURES or len(batch) >= FIG_BATCH_SIZE):
            break
        batch.append(key)
        figures += n
    return batch


# ── figtext drain (parallel-branch consumer) ──────────────────────────
#
# Same claim discipline as the OCR drain (extraction_actions._OCR_CLAIMS):
# figtext_status is only booked AFTER the tool runs, so a drain branch and
# a curator fig_review dispatch selecting concurrently would read the same
# figures twice. In-process set; the multi-process claim is the same
# follow-on flock story. At the endpoint's measured ~37 s/figure the drain
# budget is FIGURES (default 6 ≈ ~4 min — one discovery round), and unlike
# _fig_batch a paper OVER the budget is SKIPPED here, not dispatched alone:
# an 86-minute figure-heavy paper belongs to a dedicated curator dispatch,
# never to a branch riding a discovery round.
_FIGTEXT_CLAIMS = ClaimSet("figtext")


def _figtext_drain_budget() -> int:
    return drain_budget("OUROBOROS_FIGTEXT_FIGS", 6)


def _figs_remaining(record: dict) -> int:
    """Undescribed figures on this record, from booked partial progress."""
    total = int(record.get("figure_count") or 0)
    prog = str(record.get("figtext_progress") or "")
    if "/" in prog:
        try:
            return max(0, total - int(prog.split("/")[0]))
        except ValueError:
            return total
    return total


def select_figtext_batch(databank: dict, max_figures: int) -> list[str]:
    """Claimed, figure-budgeted selection — REMAINING-aware.

    Papers in-progress finish first, then fewest-remaining. Whole papers
    pack greedily into the budget; when none fits whole, the head paper is
    taken ALONE and the tool's --max-figures pool caps the round — big
    papers make progress across rounds instead of being skipped forever
    (693 papers at 13+ figures were structurally unreachable under the
    old skip rule).

    The packing rule itself now lives in drain_lane.select_cost_bounded,
    shared with the OCR drain; what stays here is what is actually about
    figures — the pending predicate, the cost, and the finish-first order.
    """
    return select_cost_bounded(
        databank,
        budget=max_figures,
        pending=_fig_pending,
        cost=lambda k, r: _figs_remaining(r),
        sort_key=lambda k, r: (
            # a paper whose last round ended on an error goes behind clean
            # ones (translation's fewest-failures-first), so in-progress-first
            # cannot bring a failing paper back every round
            int(r.get("figtext_attempts") or 0),
            0 if "/" in str(r.get("figtext_progress") or "") else 1,
            _figs_remaining(r),
            k,
        ),
        claims=_FIGTEXT_CLAIMS,
    )


def release_figtext_keys(keys: list[str]) -> None:
    _FIGTEXT_CLAIMS.release(keys)


async def action_figtext_drain_batch(step_input):
    """Describe a bounded, claimed slice of undescribed figures — the
    figtext_drain flow's one work step, built to ride as a parallel branch.

    Delegates to action_fig_review_batch (the bake-off-validated fleet
    vision pipeline, over GraphQL); muse vision runs on its own contexts, so
    this consumes NO batched text seats (measured vision+text
    serialization 0.068). Preflights the tool venv: a missing interpreter
    DECLINES the round instead of booking figtext_failed on papers the
    tool never saw.

    Inputs: working_directory. Result: attempted_papers, figures, done,
    failed, reason.
    """
    from agent.actions.scholarly_actions import read_databank
    from agent.models import StepOutput

    effects = step_input.effects
    budget = _figtext_drain_budget()

    def _decline(reason: str) -> StepOutput:
        return decline(
            reason,
            summary_key="figtext_summary",
            counters={"attempted_papers": 0, "figures": 0},
        )

    if budget <= 0:
        return _decline("disabled")
    if effects is None:
        return _decline("no effects")
    tool_py = os.path.join(_repo_root(), _FIG_TOOL_PY)
    if not os.path.isfile(tool_py):
        return _decline("fig_review venv missing")

    databank = await read_databank(effects)
    keys = select_figtext_batch(databank, budget)
    if not keys:
        return _decline("nothing unclaimed pending")
    figures = min(budget, sum(_figs_remaining(databank.get(k) or {}) for k in keys))
    try:
        sub = step_input.model_copy(
            update={
                "inputs": {
                    **dict(step_input.inputs or {}),
                    "paper_keys": keys,
                    # The tool banks per-figure readings and resumes, so the
                    # budget is a round PACER, not an eligibility wall.
                    "max_figures": budget,
                }
            }
        )
        out = await action_fig_review_batch(sub)
        result = dict(out.result or {})
    finally:
        release_figtext_keys(keys)
    summary = {
        "attempted_papers": len(keys),
        "figures": figures,
        "done": result.get("done", 0),
        "failed": result.get("failed", 0),
        "partial": result.get("partial", 0),
        # the balancer's unit: figures actually described this round
        # (`figures` is the round's budget -- it read 4x the truth, 2026-10-08)
        "work_units": int(result.get("described") or 0),
    }
    return StepOutput(
        result=summary,
        observations=(
            f"figtext drain: {figures} figure(s) across {len(keys)} paper(s) — "
            f"{summary['done']} done, {summary['partial']} partial, "
            f"{summary['failed']} failed"
        ),
        context_updates={"figtext_summary": summary},
    )


# ── The curate drain: whole-paper review+pack on an idle text seat ───
#
# WHY STATELESS. The dispatch curator runs a memoryful session (ingest →
# review → pack in one KV lineage). A drain branch instead re-sends the doc
# per turn: the context PEAK is one doc + one prompt + one answer, never the
# accumulated session — which is what lets whole-paper work fit a shared
# batched cell at all. The doc prefix is identical across the two turns, so
# prefix reuse recovers most of the re-prefill when the engine offers it.

_CURATE_CLAIMS: set[str] = set()
#: paper_key -> (raw_chars, floor_chars). BOTH ARE BUDGET-INDEPENDENT.
#: The old cache stored the size of a doc built FOR ONE BUDGET, which under a
#: per-round budget is wrong in both directions: a doc compressed for a small
#: budget caches small and looks eligible forever, and a doc measured under a
#: large budget never learns it could compress under a small one. Keying the
#: cache by budget instead would rebuild ~500-1,100 compressed docs per round
#: in an executor, on the same box as the GPU.
#: Value = (fingerprint, raw_chars, floor_chars). The fingerprint is the
#: record's DOCUMENT STATE (markdown paths, extraction status, translation,
#: figtext) — a measurement is reused only while the document it measured is
#: the document on disk. An EMPTY measurement is never stored: a record whose
#: markdown was missing when first seen (a zombie re-armed and OCR'd, a row
#: repointed at its file) stayed (0, 0) for a whole run and no lane could ever
#: select it (2026-09-16: three reviewable papers, six lanes, 4,120 idle rounds).
_CURATE_DOC_CACHE: dict[str, tuple[tuple, int, int]] = {}
#: (paper_key, fingerprint) -> the measurement in progress, so concurrent lanes
#: share one doc build instead of each repeating it (_cached_doc_sizes).
_SIZE_INFLIGHT: dict[tuple, "asyncio.Future"] = {}
#: paper_key -> selection rounds this paper was pending but over budget.
#: In-process on purpose: it rides the same lifetime as _CURATE_CLAIMS and
#: _CURATE_DOC_CACHE, and a mission run sees hundreds of rounds (400+ idle
#: rounds per lane observed), so aging fires well inside one run without
#: adding a sidecar write per round.
_CURATE_STARVED: dict[str, int] = {}
#: DEGENERATE POISON PILL (2026-09-19). A transport fault declines the round
#: without burning the paper — right for a dropped connection, wrong for the
#: engine's repetition guard: a document that makes THIS model orbit will
#: make it orbit again, and the selector hands the same paper straight back.
#: Measured overnight 2026-09-19 on the remote qwen3-next seat: 9 packs in
#: the first five hours, then 3.5 hours of consecutive "cycle period" and
#: "long-cycle" aborts on two documents (five in a row on one 3.3M-char
#: thesis), each a 15–30-minute turn, while 70 repacks waited. So the faults
#: are counted per paper for the life of the process: at the cap an ACCEPTED
#: paper is booked pack_failed with the count and the last fault in
#: pack_quality (it leaves the queue with provenance, like a gate failure),
#: and an unreviewed one is skipped by this process's selector.
_CURATE_DEGENERATE_FAULTS: dict[str, int] = {}
_CURATE_MAX_DEGENERATE_FAULTS = 3
_CURATE_SKIP: set[str] = set()
_CURATE_DEGENERATE_MARKERS = ("cycle period", "long-cycle", "run-length", "degenerate")


def _is_degenerate_fault(text: str) -> bool:
    low = str(text).lower()
    return any(m in low for m in _CURATE_DEGENERATE_MARKERS)


# Papers booked TERMINAL by this process (denied, review_failed, packed,
# pack_failed), keyed to WHEN. The claim set guards work in flight; once a
# round books and releases, the only guard left is the on-disk status -- and a
# sibling lane's `databank` argument is a snapshot it read seconds earlier,
# before that booking landed. Measured 2026-09-01: twice in one hour a lane
# selected a paper 4-8 s BEFORE its sibling's round ended, on a snapshot taken
# before the sibling booked, and curated it again (one pack record overwritten
# by the second run). Selection skips anything booked here regardless of what
# the snapshot says -- for _CURATE_BOOKED_SHADOW_S, not for the life of the
# process.
#
# WHY TIMED. The first cut was process-lifetime, reasoning that "a terminal
# booking is never undone by the pipeline, only by hand" -- and by hand is
# exactly what happened. Measured 2026-09-05: a paper booked pack_failed
# (envelope: missing title) 77 min into a run had its title filled and was
# re-armed needs_repack on disk; it was the SMALLEST eligible paper in the
# queue (8.4k-token floor) and every lane skipped it for two hours while
# reviewing 10-50k papers around it, because this set still held it. A
# long-running mission is exactly where fixes land while it runs. The race
# this guards is seconds wide; the shadow is 120 s, fifteen times the
# measured window, after which the on-disk status is trusted again.
_CURATE_BOOKED: dict[str, float] = {}
_CURATE_BOOKED_SHADOW_S = 120.0


def _recently_booked(key: str) -> bool:
    """Is `key` still inside the post-booking shadow? Expired entries are
    dropped here so the map cannot grow with every booking a run makes."""
    at = _CURATE_BOOKED.get(key)
    if at is None:
        return False
    if time.monotonic() - at < _CURATE_BOOKED_SHADOW_S:
        return True
    _CURATE_BOOKED.pop(key, None)
    return False


#: Rounds over budget before a paper is promoted to the head of its tier.
_CURATE_AGING_ROUNDS = 25

# Seat-budget derivation (tokens), against the live shared cell:
#   static prefix 1,765 + three sibling lanes at their measured p95
#   (3 x ~6.8k) + review answer 4k + pack answer 8k + prompt bodies ~1.5k.
# Everything left is doc room. Chars/token ~3.3 measured on this corpus's
# admitted markdown (18.25M muse tokens over ~60MB text).
# DEGRADED RUNG ONLY. This number bundles "three sibling lanes at their
# measured p95" into a static reserve — a stand-in for free cells from
# before free cells were knowable. It is correct on the degraded rung
# BECAUSE degradation collapses the pool to DEGRADED_WIDTH = 1
# (capacity_model.py): with no signal exactly one unit runs, so sizing
# against the whole configured cell is not oversubscription. On the live
# rungs it would double-charge for siblings that free_cells already counts.
_CURATE_DEGRADED_RESERVE_TOKENS = 36_000
_CURATE_CHARS_PER_TOKEN = 3.3
# SCRIPT-AWARE SIZING. 3.3 chars/token is a LATIN ratio. CJK text runs
# ~1.4 chars/token (back-solved from the 2026-08-26 incident: a 139,705-char
# doc at 49% CJK admitted at 70,868 tokens against a 65,536-token seat), so a
# char-only fit test under-counts a Japanese doc ~2.4x. One such paper — a
# museum-programming survey mis-tagged as LIBS — burned 208 of 419 curate
# rounds in half a day: selected (fits by chars), refused at admission
# (over-seat in tokens), declined as a transient, re-selected. Sizes, ladder
# fits and claim reservations therefore all go through _estimate_doc_tokens;
# comparisons stay in char units via _effective_chars (tokens x 3.3), so a
# Latin doc sizes exactly as before.
_CURATE_CJK_CHARS_PER_TOKEN = 1.4
_CURATE_CYRILLIC_CHARS_PER_TOKEN = 2.2  # estimate; refine when measured
_CURATE_GREEK_CHARS_PER_TOKEN = 1.4  # measured on a Greek thesis (1.35)
_CJK_CHAR_RE = re.compile(r"[\u3000-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]")
_CYRILLIC_CHAR_RE = re.compile(r"[\u0400-\u04ff]")
# Greek and Greek Extended. MEASURED 2026-10-08: a Greek thesis
# (doi_10.12681_eadd_49863, 290k Greek of 616k chars) sized like Latin text
# at ~187k tokens, was sent raw to the 262k seat and refused at 315,927 --
# then PARKED. The engine's count implies ~1.35 chars/token for its Greek.
_GREEK_CHAR_RE = re.compile(r"[\u0370-\u03ff\u1f00-\u1fff]")

# Mirrors the engine's per-stream seat (n_ctx_seq). Read ONLY by the
# oversize park rule; a wrong value cannot corrupt anything — too small
# parks papers a human can un-park (clear the status), too large leaves the
# admission-fault backstop in the drain to catch what selection lets through.
_CURATE_SEAT_TOKENS = int(os.environ.get("OUROBOROS_CURATE_SEAT_TOKENS", "") or 65_536)
# Park only when the floor is CLEARLY over the seat. A corpus dry-run
# (2026-08-26, 155 pending) found ~100 papers with floors over the seat —
# mostly big Latin theses/monographs already starving silently under the
# char model. For docs within estimator noise of the boundary, a wrong park
# loses a paper while a wrong starve merely keeps the status quo — so the
# unsure band starves (recoverable any time budgets or geometry grow) and
# only the sure band parks. Same authority principle as pre-OCR triage:
# never a terminal verdict on an unsure judgement.
#
# 2026-09-16: the PARK test no longer uses this margin (see select_curate_paper
# — parked == unselectable by every lane, same arithmetic as the budget). It
# now shapes only the remote-first tier boundary (`local_usable_chars`): a doc
# within 10 % of the local seat is treated as remote-only work, which errs
# toward handing it to the seat that surely fits.
_CURATE_OVERSIZE_PARK_MARGIN = 1.1

# The engine's admission refusal for a prompt larger than one seat. This
# text arriving as a transport fault is DETERMINISTIC — replaying the same
# doc refuses the same way — so it must never take the decline-and-reselect
# path built for transients (which is otherwise correct: every one-time
# transport faulter from the 2026-08-25 run was later accepted).
_CURATE_OVERSIZE_FAULT_MARKERS = (
    "exceeds the model's per-stream context limit",
    # the engine's newer refusal: the prompt fits the seat but leaves no room
    # to generate ("prompt occupies 130933 of 131072 tokens, leaving 75 after
    # slack — below the 128-token floor"). Same determinism, same loop: one
    # German thesis took 1,094 identical faults on 2026-09-12/13 because
    # this spelling fell through to the transient path.
    "No room to generate",
    # and the pool-level refusal for a prompt that fits a seat but not the
    # pool with its minimum generation ("Request cannot fit the KV pool:
    # prompt 126461 tokens + a minimum 512-token generation …", 2026-09-13)
    "Request cannot fit the KV pool",
    # and the batched engine's PER-STREAM check: the prompt plus the seat's
    # resident KV (the persona head) over the stream ceiling ("Prompt (132297
    # tokens) exceeds context window (131072)"). Read as transient it retried
    # a doomed 130k-token prefill every 20+ min (2026-10-13: the 327k pool
    # lets documents this close to the seat through admission).
    "exceeds context window",
)
_CURATE_OVERSIZE_FAULT_MARKER = _CURATE_OVERSIZE_FAULT_MARKERS[0]  # tests/legacy name


def _is_oversize_fault(text: str) -> bool:
    return any(
        m in str(text) for m in _CURATE_OVERSIZE_FAULT_MARKERS
    ) and not _is_pool_busy_refusal(text)


_POOL_CELLS_RE = re.compile(r"exceeds the (\d+)-cell pool")
#: What the engine sets aside before any prompt, even in an EMPTY pool: every persona's
#: static head and the pool's slack (llmvp batched_engine._pinned_occupancy + _pool_slack).
_POOL_STATIC_RESERVE_TOKENS = 8192


def _is_pool_busy_refusal(text: str) -> bool:
    """The pool refusal for a prompt the pool WOULD hold once the pinned session seats around it close.

    The engine fails a request that cannot fit above its "irreducible" floor rather than queue it
    forever -- but that floor counts other lanes' PINNED SESSION SEATS, which close when their turns end.
    Read as a seat verdict, a 50,286-token prompt refused at 78,719 pinned cells of a 131,072-cell pool
    was marked as needing a 131,073-token seat; on 2026-10-12, 31 undecided papers (one under 4k tokens)
    waited for a 262k model that is rarely loaded. A prompt that fits the pool with its minimum
    generation and the static reserve is a busy pool: the transient path retries it with backoff.
    """
    t = str(text or "")
    if "Request cannot fit the KV pool" not in t:
        return False
    m = _POOL_CELLS_RE.search(t)
    need = _refusal_prompt_tokens(t)
    if not m or not need:
        return False  # unmeasured: the seat verdict stands
    return need + _CURATE_MIN_GEN_TOKENS + _POOL_STATIC_RESERVE_TOKENS <= int(
        m.group(1)
    )


def _estimate_doc_tokens(text: str) -> int:
    """Script-aware token estimate for a curator doc."""
    cjk = len(_CJK_CHAR_RE.findall(text))
    cyr = len(_CYRILLIC_CHAR_RE.findall(text))
    greek = len(_GREEK_CHAR_RE.findall(text))
    other = len(text) - cjk - cyr - greek
    return int(
        cjk / _CURATE_CJK_CHARS_PER_TOKEN
        + cyr / _CURATE_CYRILLIC_CHARS_PER_TOKEN
        + greek / _CURATE_GREEK_CHARS_PER_TOKEN
        + other / _CURATE_CHARS_PER_TOKEN
    )


def _effective_chars(text: str) -> int:
    """Doc size in the char units a char-denominated budget compares against.

    For Latin text this equals len(text) to within rounding; for CJK-heavy
    text it inflates to the doc's true token cost x 3.3.
    """
    return int(_estimate_doc_tokens(text) * _CURATE_CHARS_PER_TOKEN)


# Non-doc cost of ONE curate turn, in tokens. The review and pack turns are
# SEQUENTIAL and stateless, so the peak is one of them: the pack answer
# (8,192 — the ENGINE charges max_tokens at admission, not what is actually
# generated), the pack prompt with its key-registry block, and the tokenizer
# margin the client cannot measure.
_CURATE_TURN_OVERHEAD_TOKENS = 14_000
#: Papers one selection may route away as over-seat before the round gives up
#: (each costs a doc build and an engine token count).
_CURATE_OVER_SEAT_TRIES = 3
_CURATE_MIN_DOC_TOKENS = 4_000


class _CurateTransportFault(Exception):
    """Server/transport failure — decline the round, book NOTHING."""


#: consecutive faulted windows that read as an outage rather than a window
_PACK_FAULT_RUN = 3

#: FAULT BACKOFF (2026-10-07). A paper whose round ended in a transport fault
#: is not re-selected for a while: pack-only work sorts first in its tier, so
#: without this a paper that faults every round holds a lane forever (the
#: 2026-09-06 lane sink, again on 2026-10-07 with four papers). Doubles per
#: fault in this process: 20 min, 40, 80, ... capped at 4 h.
_CURATE_FAULT_BACKOFF: dict[str, tuple[float, int]] = {}
_FAULT_BACKOFF_S, _FAULT_BACKOFF_MAX_S = 20 * 60, 4 * 3600


def _note_transport_fault(key: str) -> float:
    n = _CURATE_FAULT_BACKOFF.get(key, (0.0, 0))[1] + 1
    wait = min(_FAULT_BACKOFF_S * 2 ** (n - 1), _FAULT_BACKOFF_MAX_S)
    _CURATE_FAULT_BACKOFF[key] = (time.monotonic() + wait, n)
    return wait


def _in_fault_backoff(key: str) -> bool:
    until = _CURATE_FAULT_BACKOFF.get(key)
    return bool(until) and time.monotonic() < until[0]


def _curate_drain_budget() -> int:
    raw = os.environ.get("OUROBOROS_CURATE_PAPERS", "").strip()
    try:
        return max(0, int(raw)) if raw else 1
    except ValueError:
        return 1


async def _curate_doc_budget_chars(effects, claim_tokens: int = 0) -> int:
    """Doc budget for THIS lane, THIS round, sized against LIVE free cells.

    Rung 1  operator override (env)
    Rung 2  the dispatcher's reservation-adjusted claim   <- the normal path
    Rung 2b the lane's REMOTE seat (llmvp_domains[domain].seat_tokens)
    Rung 3  a live capacity snapshot  (single-lane callers, no worker pool)
    Rung 4  the legacy static cell    (feed degraded => width 1 => sole consumer)

    0 means "don't run" — never "run something smaller than a paper".

    WHY NOT kvPoolTokens. That field is the STATIC CONFIGURED n_ctx
    (llama_cpp_backend: info["kv_pool_tokens"] = int(n_ctx)), not what is
    free. Every curate lane therefore computed the same budget as though it
    were the only consumer, and four lanes oversubscribed the pool ~4x. That
    is what produced the 31,244-token prompt behind the 2026-08-24/25 wedge.

    n_ctx_seq is load-bearing, not decoration: a SEAT's window can be smaller
    than the pool, and the engine rejects a prompt against the seat
    (_admit: "Prompt (N tokens) exceeds context window"). "Up to the max
    context" is bounded by the seat, not the cell.
    """
    raw = os.environ.get("OUROBOROS_CURATE_DOC_CHARS", "").strip()
    if raw:
        try:
            return max(0, int(raw))
        except ValueError:
            pass

    cells = int(claim_tokens or 0)  # rung 2

    # Rung 2b: a lane whose inference runs on ANOTHER engine. It holds no
    # local claim (the worker pool does not admit it against the local
    # model), so without this rung it fell to rung 3 and sized its document
    # against the LOCAL server's free cells -- cells the five local lanes had
    # already spent. Measured 2026-09-01: 40 of 46 remote rounds declined
    # "nothing unclaimed fits the seat budget" while the remote engine sat
    # idle. The remote seat is whatever the domain declares (`seat_tokens`,
    # the engine's per-stream window -- for kv_unified pools the health
    # field nCtxSeq reports the POOL and cannot be used); undeclared, it is
    # assumed to be shaped like ours.
    from agent.effects.route import lane_domain, route_seat_tokens

    if cells <= 0 and lane_domain(effects):
        cells = route_seat_tokens(effects) or _local_seat_tokens(effects)

    if cells <= 0:  # rung 3
        snap = None
        fn = getattr(effects, "capacity_snapshot", None)
        if fn is not None:
            try:
                snap = await fn()
            except Exception:  # noqa: BLE001 — capacity never breaks a caller
                snap = None
        if snap is not None and getattr(snap, "knows_kv", False):
            # Parked, latched, or head-blocked: adding load cannot help, and
            # a queued oversized prompt is what head-blocks everything else.
            if (
                not getattr(snap, "serving", True)
                or getattr(snap, "engine_fatal", None)
                or int(getattr(snap, "waiting", 0) or 0) > 0
            ):
                return 0
            free = int(getattr(snap, "free_cells", 0) or 0)
            seat = int(getattr(snap, "n_ctx_seq", 0) or 0)
            cells = min(free, seat) if seat else free
    if cells <= 0:  # rung 4
        try:
            pool = await effects.inference_pool_health()
        except Exception:  # noqa: BLE001 — unreachable server just declines
            return 0
        cell = int((pool or {}).get("kvPoolTokens") or 0)
        # Written so this rung reproduces the pre-2026-08-25 number exactly:
        # cell - 36,000 doc tokens, once the overhead below is subtracted.
        cells = cell - _CURATE_DEGRADED_RESERVE_TOKENS + _CURATE_TURN_OVERHEAD_TOKENS

    # SEAT CAP. A turn runs on ONE stream, so no rung may offer more than this
    # lane's per-stream seat. The claim (rung 2) is the POOL's free cells, and
    # once the pool opened past the seat (96c924a: 327,680 cells against a
    # 131,072-token seat) the budget overshot it: raw docs of 135-213k tokens
    # were sent, refused, and marked for a 262k seat no running lane offered,
    # while a near-seat doc (127k) was admitted with its answer clamped to
    # 2,076 tokens -- the verdict truncated, the re-ask landed in a full
    # session, and the server windowed it as a last resort (2026-10-14 07:44,
    # the LLMVP abort that followed).
    seat = _lane_seat_tokens(effects)
    if seat > 0:
        cells = min(cells, seat)

    doc_tokens = cells - _CURATE_TURN_OVERHEAD_TOKENS
    if doc_tokens < _CURATE_MIN_DOC_TOKENS:
        return 0
    return int(doc_tokens * _CURATE_CHARS_PER_TOKEN)


# ── coverage priority ────────────────────────────────────────────────
#
# THE THIN BINS, measured over the 995 packed papers (2026-08-23):
# LIBS appears in 6% of the accepted corpus and Raman/FTIR-on-heritage
# in 31%, against XRD 50% and microscopy 58%. Both thin bins are the
# best-represented aspects in the PENDING pool (172 LIBS, 112 heritage
# of 546) — i.e. the marginal pending paper closes a real gap while the
# average one deepens a bin that is already thick.
#
# Two aspect-naming generations coexist on records (the goal-phrase form
# and a later snake_case form); both map here, because a record written
# under either must sort the same.
_PRIORITY_ASPECTS = frozenset(
    {
        "libs mineral spectra",
        "emission_spectroscopy",
        "raman ftir cultural heritage",
        "vibrational_spectroscopy",
        # Foundations goals (2026-08-29): technique physics + mineral
        # formation/chemistry — added to help the trained model generalize
        # (the OLMo probe found polymorphs unsolved for want of INPUT, not
        # capacity), so their papers should be worked early, not queued
        # behind the survey bins.
        "spectroscopy technique physics",
        "mineral formation and chemistry",
    }
)


#: Technique-level mirror of _PRIORITY_ASPECTS, for content bins the
#: pre-OCR triage assigns from the page itself.
_PRIORITY_TECHNIQUES = frozenset({"libs", "raman", "ftir"})


def _aspect_priority(record: dict) -> int:
    """0 = closes a thin coverage bin, 1 = everything else.

    Deliberately NOT starvation-free, unlike the lane fairness rule: the
    priority pool is finite and drains, after which every paper is tier 1
    again. Retune by re-measuring bin coverage, not by taste.
    """
    # THE CONTENT BIN WINS WHEN PRESENT. `source_aspects` records which
    # search query FOUND the paper, which is not the same claim as what the
    # paper is about — measured, it binned a coffee-classification study and
    # a single-cell Raman imaging paper into mineral spectroscopy. The
    # pre-OCR triage read the actual first page, so its verdict is the better
    # evidence, exactly as extraction's `language` beats the catalog's.
    #
    # Absent (untriaged, or triage unavailable) falls through to the aspect,
    # so this is additive and a corpus with no triage behaves as before.
    bin_ = str(record.get("content_bin") or "").strip().lower()
    if bin_:
        if bin_ in _PRIORITY_TECHNIQUES:
            return 0
        if bin_ in ("off_topic", "review"):
            return 1
    aspects = record.get("source_aspects")
    if not isinstance(aspects, list):
        return 1
    for a in aspects:
        if str(a).strip().lower() in _PRIORITY_ASPECTS:
            return 0
    return 1


#: paper_key -> is its curator doc script-dense (>= 20 % Greek/Cyrillic/CJK)?
_SCRIPT_DENSE: dict[str, bool] = {}
#: (paper_key, doc fingerprint, lane domain) -> the floor doc's size in
#: effective chars by THAT lane engine's own token count
_ENGINE_FLOOR: dict[tuple, int] = {}
#: -inf, not 0.0: monotonic time counts from BOOT, so a 0.0 start silenced the first
#: warning for 30 min after every reboot (found 2026-10-16, 19 min after one).
_SEAT_STARVATION_LOGGED = [float("-inf")]


def _is_script_dense(text: str) -> bool:
    if not text:
        return False
    n = (
        len(_CJK_CHAR_RE.findall(text))
        + len(_CYRILLIC_CHAR_RE.findall(text))
        + len(_GREEK_CHAR_RE.findall(text))
    )
    return n >= 0.2 * len(text)


async def _engine_floor_chars(effects, paper_key: str, rec: dict) -> int:
    """The deepest-rung doc's size by the lane engine's OWN tokenizer, in
    effective chars (0 when the engine will not say). Cached per lane domain."""
    from agent.effects.route import lane_domain

    key = (paper_key, _doc_fingerprint(rec or {}), lane_domain(effects))
    if key in _ENGINE_FLOOR:
        return _ENGINE_FLOOR[key]
    counter = getattr(effects, "token_count", None)
    exact = 0
    if counter is not None:
        try:
            doc = await _build_doc_for(effects, paper_key, 1)
            counts = await counter([doc])
            exact = int(counts[0] * _CURATE_CHARS_PER_TOKEN) if counts else 0
        except Exception:  # noqa: BLE001 -- sizing never fails a selection
            exact = 0
    if exact:
        _ENGINE_FLOOR[key] = exact
    return exact


def _log_seat_starvation(n: int, assigned_max: int, catalog_max: int) -> None:
    """Papers no RUNNING curate lane can take, but a catalog model could --
    they wait (never parked) for that model to be loaded. Every 30 min."""
    now = time.monotonic()
    if now - _SEAT_STARVATION_LOGGED[0] < 1800:
        return
    _SEAT_STARVATION_LOGGED[0] = now
    logger.warning(
        "curate: %d paper(s) wait for a curate seat over %s tokens that no running lane "
        "offers (largest catalog seat %s) -- assign it to review them",
        n, f"{assigned_max:,}", f"{catalog_max:,}",
    )  # fmt: skip


async def _curate_doc_sizes(effects, paper_key: str) -> tuple[int, int]:
    """(raw_chars, floor_chars) for one paper — independent of any budget.

    `raw` is the uncompressed curator doc; `floor` is the deepest rung of the
    compression ladder. Between them they answer both questions selection
    asks — "can this ever fit?" and "how big will it be at this budget?" —
    without the answer depending on the budget it was measured under.
    """
    raw_doc = await _build_doc_for(effects, paper_key, 0)  # raw form
    _SCRIPT_DENSE[paper_key] = _is_script_dense(raw_doc)
    raw = _effective_chars(raw_doc)
    if raw <= 0:
        return 0, 0
    # An unmeetable budget forces the walk to the deepest rung.
    floor_doc = await _build_doc_for(effects, paper_key, 1)
    floor = _effective_chars(floor_doc)
    # EXACT where the lane's engine will say (operator, 2026-10-14: tokenizing
    # is a cheap CPU pass, so size against the real tokenizer, not a guess).
    # The 3.3 chars/token model passes table-heavy Latin text at ~1.6, and a
    # doc it under-counts is selected, built, and either refused or admitted
    # beside the seat with its answer clamped. Comparisons stay in char units:
    # tokens x 3.3, so a count and an estimate are interchangeable downstream.
    counts = await _engine_counts(effects, [raw_doc, floor_doc])
    if counts:
        raw, floor = (int(c * _CURATE_CHARS_PER_TOKEN) for c in counts)
    return raw, min(raw, floor)


async def _engine_counts(effects, docs: list[str]) -> list[int]:
    """The lane engine's token counts for `docs`, or [] when it will not say
    (no counter, a failure, or a short answer) -- callers keep the estimate."""
    counter = getattr(effects, "token_count", None)
    if counter is None:
        return []
    try:
        counts = await counter(docs)
    except Exception:  # noqa: BLE001 -- sizing never fails a selection
        return []
    if not counts or len(counts) != len(docs):
        return []
    return [int(c) for c in counts]


def _doc_fingerprint(rec: dict) -> tuple:
    """What the curator doc is built from; a change here means re-measure."""
    return (
        str(rec.get("md_en_path") or ""),
        str(rec.get("md_path") or ""),
        str(rec.get("extraction_status") or ""),
        bool(rec.get("translated")),
        str(rec.get("figtext_status") or ""),
        int(rec.get("figure_count") or 0),
        # a chapter cut rewrites the markdown in place, figure count unchanged or not
        str((rec.get("chapter_cut") or {}).get("at") or ""),
    )


async def _cached_doc_sizes(effects, paper_key: str, rec: dict) -> tuple[int, int]:
    """(raw_chars, floor_chars) via _CURATE_DOC_CACHE, refreshed on doc change.

    Empty measurements are not cached (see the cache's own note)."""
    from agent.effects.route import lane_domain

    # The lane's DOMAIN is part of what was measured: sizes are counted with
    # that lane's own tokenizer (_curate_doc_sizes), and muse's count is not
    # qwen3-next's (~10-20 % apart on the same text).
    fp = _doc_fingerprint(rec or {}) + (lane_domain(effects),)
    hit = _CURATE_DOC_CACHE.get(paper_key)
    if hit is not None and hit[0] == fp:
        return hit[1], hit[2]
    # ONE MEASUREMENT PER PAPER, HOWEVER MANY LANES ASK (2026-10-10). After a
    # restart the cache is cold and every curate lane walks the same candidate
    # list at once: six lanes built the same ~170 docs six times over on the
    # one event-loop thread (100 % CPU, no review for 25+ min; a 350k-token
    # thesis was compressed to its floor and parked six times). A lane that
    # finds the paper already being measured awaits that measurement.
    pending = _SIZE_INFLIGHT.get((paper_key, fp))
    if pending is not None:
        return await asyncio.shield(pending)
    fut = asyncio.get_running_loop().create_future()
    _SIZE_INFLIGHT[(paper_key, fp)] = fut
    try:
        raw, floor = await _curate_doc_sizes(effects, paper_key)
    except BaseException as e:
        fut.set_exception(e)
        fut.exception()  # retrieved: a lane that never awaited it must not warn
        raise
    else:
        fut.set_result((raw, floor))
    finally:
        _SIZE_INFLIGHT.pop((paper_key, fp), None)
    if floor > 0:
        _CURATE_DOC_CACHE[paper_key] = (fp, raw, floor)
    else:
        _CURATE_DOC_CACHE.pop(paper_key, None)
    return raw, floor


def _largest_seat_budget_chars(seat_tokens: int) -> int:
    """The doc budget a lane on `seat_tokens` is offered — rung 2b of
    _curate_doc_budget_chars, in characters. The oversize park compares the
    deepest-compression floor against THIS, so "parked" and "unselectable by
    every lane" are the same statement."""
    return int((seat_tokens - _CURATE_TURN_OVERHEAD_TOKENS) * _CURATE_CHARS_PER_TOKEN)


def _fleet_view(effects) -> dict:
    """The fleet's curate seat facts (agent/scheduler/fleet.curate_view), or
    {} for a legacy mission -- every reader below falls back to the legacy
    rule then, byte for byte."""
    view = getattr(effects, "_fleet_view", None)
    return view if isinstance(view, dict) else {}


async def _chapter_cut_original(effects, paper_key: str) -> str:
    """The document as it was before its chapter cut (tools/chapter_cut.py keeps it as
    databank/markdown/_chapter_cut/<key>[.en].md); '' when there is none."""
    for name in (f"{paper_key}.en.md", f"{paper_key}.md"):
        try:
            fc = await effects.read_file(f"databank/markdown/_chapter_cut/{name}")
        except Exception:  # noqa: BLE001 -- a missing original falls back to the doc
            continue
        if getattr(fc, "exists", False) and fc.content:
            return fc.content
    return ""


async def curate_seat_need(effects, paper_key: str, rec: dict) -> int:
    """The seat (tokens) a paper's REVIEW needs: its deepest compression by the engine's own count plus the
    turn, or the engine's refusal mark (curate_min_seat_tokens) when that is larger; 0 when it cannot be
    sized. The selector's own numbers (_cached_doc_sizes, cached per lane domain), so the balancer plans
    against what the lanes will actually do (2026-10-15: it priced eight theses no local lane could seat at
    the local lanes' rate, and judged the one swap that could review them a loss)."""
    mark = int(rec.get("curate_min_seat_tokens") or 0)
    try:
        _, floor = await _cached_doc_sizes(effects, paper_key, rec)
    except Exception:  # noqa: BLE001 -- sizing never breaks a caller
        floor = 0
    need = (
        int(floor / _CURATE_CHARS_PER_TOKEN) + _CURATE_TURN_OVERHEAD_TOKENS
        if floor > 0
        else 0
    )
    return max(mark, need)


def _local_seat_tokens(effects) -> int:
    """This machine's curate seat: the fleet's local model, else the env."""
    return int(_fleet_view(effects).get("local_seat") or 0) or _CURATE_SEAT_TOKENS


def _smallest_curate_seat(effects) -> int:
    """The smallest seat a RUNNING curate lane offers (fleet), else local."""
    seats = list((_fleet_view(effects).get("assigned_curate_seats") or {}).values())
    return min(seats) if seats else _local_seat_tokens(effects)


def _largest_seat_tokens(effects) -> int:
    """The biggest per-stream seat any curate lane can run on. The oversize
    PARK compares against THIS, so a paper is parked only when no lane at all
    could take it.

    FLEET MODE: the CATALOG's largest curate seat -- a model a host can load,
    not only the one loaded now. A role swap (the Mac from qwen3-next to muse)
    must never park the 131k-262k papers the big seat will take back: parks do
    not undo themselves. LEGACY: the local seat or the largest `seat_tokens`
    any declared domain advertises."""
    view = _fleet_view(effects)
    if view:
        return max(
            int(view.get("catalog_curate_max") or 0), _local_seat_tokens(effects)
        )
    seats = [_CURATE_SEAT_TOKENS]
    routes = getattr(effects, "_llmvp_domains", None) or {}
    if isinstance(routes, dict):
        for route in routes.values():
            try:
                seats.append(int((route or {}).get("seat_tokens") or 0))
            except (TypeError, ValueError):
                continue
    return max(seats)


def _operator_accepted(rec: dict) -> bool:
    """An acceptance an operator ruled (operator_accept, operator+... triage)
    or a hand-assembled shelf preapproved (binder: true, binder_preapproved):
    final, never re-reviewed by a model. A landed pack appends its model to
    curation_method ("binder_preapproved+claude-sonnet-5"), hence the head."""
    head = str(rec.get("curation_method") or "").split("+")[0]
    return rec.get("review_status") == "accepted" and (
        head.startswith("operator")
        or head.endswith("_preapproved")
        or bool(rec.get("binder"))
    )


#: OPERATOR PRIORITY (2026-10-08). {"<lane domain>": [paper_key, ...]}, with
#: "local" naming the unrouted lanes. Listed keys a lane may take go first, in
#: list order, ahead of every tier -- for THAT domain's lanes only (the three
#: raw-oversize theses for the Mac's 262k seat must not be taken compressed by
#: a local lane). Re-read on every selection, so an edit applies live.
CURATE_PRIORITY_PATH = ".agent/curate_priority.json"


async def _curate_priority(effects) -> list[str]:
    from agent.effects.route import lane_domain

    try:
        fc = await effects.read_file(CURATE_PRIORITY_PATH)
        if not getattr(fc, "exists", False) or not fc.content.strip():
            return []
        data = json.loads(fc.content)
    except Exception:  # noqa: BLE001 -- a bad priority file never stops a lane
        logger.warning(
            "curate priority: %s unreadable -- ignored", CURATE_PRIORITY_PATH
        )
        return []
    keys = data.get(lane_domain(effects) or "local") if isinstance(data, dict) else None
    return [str(k) for k in keys] if isinstance(keys, list) else []


async def select_curate_paper(
    effects, databank: dict, budget_chars: int
) -> tuple[str, str]:
    """Claim the smallest fitting pending paper, thin-bin aspects first.

    Ordered by (coverage priority, doc chars, key). Smallest-first within
    a tier remains the throughput policy — the drain eats each tier from
    the short end — and papers over the budget are still left rather than
    truncated (the compression ladder in `_build_doc_for` is what gets
    most of them under it).
    """
    sized: list[tuple[int, int, int, int, str]] = []
    pack_only: set[str] = set()
    lane_seat = _lane_seat_tokens(effects)
    view = _fleet_view(effects)
    # The SMALL seat the remote-first tier compares against: fleet mode, the
    # smallest seat a running curate lane offers (a lane is "remote-first"
    # because its seat is BIGGER, not because it is remote -- the Mac on muse
    # at 32k never is); legacy, the local seat and "any domain is bigger".
    base_seat = _smallest_curate_seat(effects) if view else _CURATE_SEAT_TOKENS
    remote_lane = (
        lane_seat > base_seat
        if view
        else bool(getattr(effects, "_inference_domain", "") or "")
    )
    local_usable_chars = int(
        (base_seat - _CURATE_TURN_OVERHEAD_TOKENS)
        * _CURATE_OVERSIZE_PARK_MARGIN
        * _CURATE_CHARS_PER_TOKEN
    )
    # papers waiting for a seat no running lane offers (starvation log)
    assigned_max = max(
        list((view.get("assigned_curate_seats") or {}).values()) or [base_seat]
    )
    waiting_for_seat = 0
    reviews_first = bool(view.get("trusted_repack_hosts"))
    for key, rec in databank.items():
        if (
            key in _CURATE_CLAIMS
            or _recently_booked(key)
            or key in _CURATE_SKIP
            or _in_fault_backoff(key)
        ):
            continue
        if not _curation_pending(rec):
            continue
        # A paper the engine already refused on a smaller seat carries the
        # seat it needs (_book_curate_min_seat); lanes below it pass.
        if _operator_accepted(rec) or rec.get("review_status") == "accepted":
            # AN ACCEPT IS FINAL; THE PACK NEEDS NO SEAT. An accepted paper
            # owed a pack (its pack deferred for figures, translation or table
            # triage) used to come back through the REVIEW path: reviewed a
            # second time -- a deny would undo the accept -- and, sized
            # against this lane's seat, left waiting for a bigger one it never
            # needed (_pack_only_raw windows the raw text). Measured
            # 2026-10-08: 20 accepted theses (130-690k chars) sat ready with
            # no pack for an hour, the local seat too small and the Mac's
            # 262k curate seat not loaded. Operator accepts were already
            # routed here (2026-10-07). Pack-only, first in its tier.
            pack_only.add(key)
            # Pack-only goes first in its tier -- unless repack lanes on a trusted model carry the packs:
            # then this lane's reviews come first (they had sat flat for 20 h behind packs, 2026-10-17)
            sized.append((2 if reviews_first else 1, 0, 0, 0, key))
            continue
        min_seat = int(rec.get("curate_min_seat_tokens") or 0)
        if min_seat and min_seat > lane_seat:
            continue
        raw_chars, floor_chars = await _cached_doc_sizes(effects, key, rec)
        # A floor over EVERY seat can never run at any budget: park it in a
        # visible review queue instead of letting it starve (or worse,
        # select-fault-reselect — the 2026-08-26 poison-pill loop).
        #
        # "Every seat" is the largest seat ANY lane can offer, not this
        # lane's. Measured 2026-09-02: 222 papers sat parked against the
        # 65k local seat while a declared 256k remote seat fit 210 of them
        # -- the remote lanes never saw those papers, because whichever lane
        # sized the doc first parked it for all of them. A doc that fits
        # some other lane's seat is skipped here (starved, aged like any
        # other over-budget paper) and left for the lane that fits.
        floor_tokens = int(floor_chars / _CURATE_CHARS_PER_TOKEN)
        largest_seat = _largest_seat_tokens(effects)
        # SAME ARITHMETIC AS THE BUDGET. A lane on the largest seat is offered
        # _largest_seat_budget_chars(seat) characters; a floor above that is
        # unselectable by every lane. A 1.1 margin used to sit here so an
        # estimator-noise band would starve rather than park — but nothing
        # recovers a starved doc while the seat geometry stands, and three
        # theses sat in exactly that band for a whole run (2026-09-16),
        # scanned by six lanes every round and taken by none. A doc that
        # measures under the budget yet over the seat is still caught by the
        # engine's own refusal (_is_oversize_fault → park), so the estimator's
        # error in the other direction costs nothing.
        over_every_seat = floor_chars > 0 and floor_chars > _largest_seat_budget_chars(
            largest_seat
        )
        # A SCRIPT-DENSE doc (Greek, Cyrillic, CJK) is sized by an estimate that
        # is wrong in BOTH directions by model (2026-10-08: a Greek thesis is
        # 146k tokens on muse, ~310k on qwen3-next). When the estimate says
        # "park" or "too big for this lane", the lane's ENGINE decides with its
        # own count; an engine that will not say leaves the estimate standing.
        dense = _SCRIPT_DENSE.get(key, False)
        if dense and (over_every_seat or floor_chars > budget_chars):
            exact = await _engine_floor_chars(effects, key, rec)
            if exact:
                floor_chars = exact
                raw_chars = max(raw_chars, exact)
                floor_tokens = int(floor_chars / _CURATE_CHARS_PER_TOKEN)
                over_every_seat = floor_chars > _largest_seat_budget_chars(largest_seat)
        # (An ACCEPTED paper never reaches here: it is pack-only above, at any
        # size -- the over-every-seat pack-only of 2026-09-06, generalised.)
        if over_every_seat:
            await _book_curate_oversize(
                effects,
                key,
                f"curation: doc floor ~{floor_tokens:,} tokens exceeds the "
                f"{largest_seat:,}-token seat even at deepest "
                "compression; review by hand",
            )
            continue
        # Eligible if the DEEPEST compression fits; ordered by what this
        # budget will actually produce.
        if not (0 < floor_chars <= budget_chars):
            _CURATE_STARVED[key] = _CURATE_STARVED.get(key, 0) + 1
            if view and floor_chars > _largest_seat_budget_chars(assigned_max):
                waiting_for_seat += 1
            continue
        chars = raw_chars if 0 < raw_chars <= budget_chars else floor_chars
        # Aging: a paper repeatedly passed over for being too big is promoted
        # to the head of its tier as soon as a claim covers it. Smallest-first
        # is still the throughput policy; this only bounds the tail's latency,
        # which is otherwise unbounded when discovery keeps feeding small docs.
        aged = 0 if _CURATE_STARVED.get(key, 0) >= _CURATE_AGING_ROUNDS else 1
        # A REMOTE lane takes the papers ONLY IT can take first. Smallest-first
        # hands every lane the same small paper, so the 256k remote lane spent
        # its rounds on documents the five local lanes could serve while the
        # tail only it can serve barely moved: measured 2026-09-06, 30 verdicts
        # in 4 h on local-band papers, ONE on a remote-only paper, 88 waiting.
        # Tier 0 = beyond the local seat; local lanes are always tier 1, so
        # their ordering is untouched, and a remote lane with no remote-only
        # work left falls through to the same smallest-first as everyone else.
        # A raw doc over the local seat counts as remote-only too (operator,
        # 2026-10-07): a local lane can only review it COMPRESSED, the big
        # seat reads it whole -- three cut theses (586-618k raw chars) sat at
        # the tail of every lane's smallest-first order while the 262k Mac
        # lane, which could read them uncompressed, took small papers.
        remote_first = (
            0
            if (
                remote_lane
                and (
                    floor_chars > local_usable_chars
                    or raw_chars > local_usable_chars
                    or min_seat > base_seat
                )
            )
            else 1
        )
        sized.append((remote_first, _aspect_priority(rec), aged, chars, key))
    if waiting_for_seat:
        _log_seat_starvation(
            waiting_for_seat, assigned_max, _largest_seat_tokens(effects)
        )
    if not sized:
        return "", ""

    # CLAIM BEFORE THE AWAIT. ClaimSet's safety argument is "no awaits between
    # check and claim", and this function had many: the loop above awaits doc
    # sizing for every uncached key, and _build_doc_for awaits again, with
    # the claim taken only at the very end. Every selector that entered that
    # window computed the same smallest-fitting key and claimed it after the
    # fact. Measured 2026-09-01: four lanes (three remote, one local) started
    # within 24 s of each other on a cold size cache and all curated
    # doi_10.34321_22063 -- 2.5 lane-hours on a paper one lane finished in
    # seven minutes, booked five times, dataset record taken by whichever
    # finished last. The race was latent for the local lanes all along; the
    # remote lanes, launching together with identical budgets, made it
    # near-certain.
    #
    # So: re-check the claim set NOW, take the claim synchronously, and only
    # then build. A key claimed by a sibling during our awaits is skipped for
    # the next candidate rather than returned empty -- an empty return costs
    # the lane a 30 s idle backoff for a queue that has work in it.
    # Operator priority first (read BEFORE the synchronous claim loop below).
    rank = {k: i for i, k in enumerate(await _curate_priority(effects))}
    ordered = sorted(
        sized, key=lambda t: ((0, rank[t[4]]) if t[4] in rank else (1, 0)) + t
    )
    over_seat = 0
    for _, _, _, _, key in ordered:
        if key in _CURATE_CLAIMS:
            continue
        _CURATE_CLAIMS.add(key)
        if key in pack_only:
            return (
                key,
                "",
            )  # the drain reads an empty doc on an accepted paper as pack-only
        try:
            doc = await _build_doc_for(effects, key, budget_chars)
        except BaseException:
            release_curate_keys([key])  # a failed build must not pin the paper
            raise
        if _DOC_FORMS.get(key) == "full-over":
            # The ENGINE counted every rung over this lane's budget although the
            # char estimate passed (table-heavy text runs ~1.6 chars/token, not
            # 3.3). Sent anyway, a doc over the seat was refused at admission,
            # and one just under it was ADMITTED with its answer clamped -- the
            # verdict truncated, the re-ask landed in a full session and the
            # server windowed it (2026-10-14: 125k and 128k prompts against the
            # 131k seat, twice in a day). Route it like a refusal; next paper.
            release_curate_keys([key])
            _CURATE_DOC_CACHE.pop(key, None)
            try:
                counts = await effects.token_count([doc])
            except Exception:  # noqa: BLE001 -- the engine already said "over"
                counts = []
            # The engine's count, else "just over this lane's budget": never 0,
            # which would read as "no seat anywhere" and park the paper.
            need = (
                int(counts[0])
                if counts
                else int(budget_chars / _CURATE_CHARS_PER_TOKEN) + 1
            ) + _CURATE_TURN_OVERHEAD_TOKENS
            if need > _lane_seat_tokens(effects):
                await _route_over_seat(
                    effects,
                    key,
                    need,
                    f"deepest compression counts {need:,} tokens with the turn "
                    f"against this lane's {_lane_seat_tokens(effects):,}-token seat",
                )
            # else: it fits the SEAT and only this round's claim (a busy pool) was
            # short -- next paper, nothing booked. A mark here would shut a paper
            # this lane can read out of every lane this size, for good.
            over_seat += 1
            if over_seat >= _CURATE_OVER_SEAT_TRIES:
                return "", ""
            continue
        # The doc changed under the build (rewritten since it was sized): it must
        # fit by the SAME test the build uses, the engine's count. This guard used
        # to be char-only and sat BEFORE the full-over routing: 2026-10-15, three
        # French theses the engine fits (112-117k tokens, 412-450k effective
        # chars) passed selection on their engine floor, failed it, and returned
        # EMPTY -- as the aged head of the queue, every curate lane declined
        # every round, all night. (_CURATE_CLAIMS is a set: `.release` raised
        # here and PINNED the paper for the process -- a crashed round, 2026-10-08.)
        if not await _rung_fits(effects, doc, budget_chars):
            release_curate_keys([key])
            _CURATE_DOC_CACHE.pop(key, None)
            await _cached_doc_sizes(effects, key, databank.get(key) or {})
            return "", ""
        _CURATE_STARVED.pop(key, None)
        return key, doc
    return "", ""


def release_curate_keys(keys: list[str]) -> None:
    _CURATE_CLAIMS.difference_update(keys)


def _booked_terminal(out, state: dict) -> bool:
    """Did action_curate_book_result leave this paper in a state the pipeline
    will never revisit? Mirrors _curation_pending's terminal set exactly:
    review denied/review_failed, or pack packed/pack_failed. A booking whose
    own status is 'failed' wrote nothing durable and must not count."""
    res = (getattr(out, "result", None) or {}) if out is not None else {}
    if str(res.get("status") or "") == "failed":
        return False
    review = str((state.get("review") or {}).get("status") or "")
    pack = str((state.get("pack") or {}).get("status") or "")
    if review in ("denied", "review_failed"):
        return True
    return review == "accepted" and pack in ("packed", "pack_failed")


async def _book_curate_oversize(effects, paper_key: str, reason: str) -> None:
    """Park a paper the curate seat can never hold — a REVIEW QUEUE, not a
    rejection, following the extract_off_topic precedent: status + reason in
    the extraction sidecar, listable and clearable by hand. A booking
    failure must never break selection or the drain."""
    from agent.actions.scholarly_actions import append_extraction_records

    try:
        # FULL ROW, NOT A STUB. The sidecar is last-row-wins on read, so a
        # three-field park row shadowed md_path, figure_count,
        # extraction_quality -- and translated/md_en_path on translated papers.
        # Measured 2026-09-06: 0 of 28 parked rows still carried
        # extraction_quality; the history beneath each still did. Same incident
        # class as 2026-08-22 (never append partial databank rows). Read the
        # key's current row and change only what the park owns.
        from agent.actions.scholarly_actions import EXTRACTION_PATH, _read_jsonl_records

        try:
            current = (await _read_jsonl_records(effects, EXTRACTION_PATH)).get(
                paper_key
            ) or {}
        except Exception:  # noqa: BLE001 -- enrichment only; a park must still land
            current = {}
        row = dict(current)
        row.update(
            paper_key=paper_key,
            extraction_status="curate_oversize",
            failure_reason=reason[:300],
        )
        await append_extraction_records(effects, [row])
        logger.warning("curate oversize: parked %s — %s", paper_key, reason[:160])
    except Exception:  # noqa: BLE001 — a park must not break the lane
        logger.exception("failed to book curate_oversize for %s", paper_key)
    _CURATE_DOC_CACHE.pop(paper_key, None)
    _CURATE_STARVED.pop(paper_key, None)


async def _book_pack_failed_degenerate(effects, rec: dict, fault: str, n: int) -> None:
    """An accepted paper that made the model degenerate ``n`` times leaves the
    pack queue as pack_failed, with the count and the last fault in
    pack_quality — the same terminal state a failed pack gate books, so the
    pack_failed pool stays the one place to look. Papers side (pack_status is
    papers-owned), FULL merged row, never a stub."""
    from datetime import datetime, timezone

    from agent.actions.scholarly_actions import append_records

    key = str(rec.get("paper_key") or "")
    try:
        row = dict(rec)
        row["pack_status"] = "pack_failed"
        row["pack_quality"] = {
            **(rec.get("pack_quality") or {}),
            "degenerate_faults": n,
            "last_fault": fault[:200],
            "model": _provenance_model(effects),
        }
        row["updated_at"] = datetime.now(timezone.utc).isoformat()
        await append_records(effects, [row])
        logger.warning(
            "curate drain: %s made the model degenerate %d times — booked pack_failed",
            key,
            n,
        )
    except Exception:  # noqa: BLE001 — a booking failure must not break the lane
        logger.exception("failed to book pack_failed (degenerate) for %s", key)
    _CURATE_STARVED.pop(key, None)


_REFUSAL_TOKENS_RE = re.compile(
    r"prompt (\d+) tokens|Combined prompt length \((\d+)\)|prompt occupies (\d+) of"
    r"|Prompt \((\d+) tokens\) exceeds context window"
)
#: The engine's minimum generation reserve, quoted in its own refusals.
_CURATE_MIN_GEN_TOKENS = 512


def _refusal_prompt_tokens(text: str) -> int:
    """The prompt size the engine measured, read off its refusal; 0 if absent."""
    m = _REFUSAL_TOKENS_RE.search(text or "")
    if not m:
        return 0
    return int(next(g for g in m.groups() if g))


def _lane_seat_tokens(effects) -> int:
    """The per-stream seat THIS lane runs on: its remote route's, else local."""
    from agent.effects.route import route_seat_tokens

    return route_seat_tokens(effects) or _local_seat_tokens(effects)


def _larger_seat_for(effects, prompt_tokens: int) -> int:
    """A seat some OTHER lane offers that holds this refused prompt, else 0.

    The estimator under-counts some documents by 2x (table-heavy Latin text
    measured 1.6 chars/token against the 3.3 model), so a local lane can be
    handed a doc the 65k pool refuses while the 262k remote seat would take
    it. Parking such a paper lost it: measured 2026-09-17, three papers
    (52k–126k prompts) sat in curate_oversize for that reason."""
    if prompt_tokens <= 0:
        return 0
    largest = _largest_seat_tokens(effects)
    if largest <= _lane_seat_tokens(effects):
        return 0
    return largest if prompt_tokens + _CURATE_MIN_GEN_TOKENS <= largest else 0


async def _route_over_seat(
    effects, paper_key: str, prompt_tokens: int, reason: str
) -> None:
    """A doc THIS lane's seat cannot hold, by the engine's own count: leave it
    for a lane whose seat does (curate_min_seat_tokens), else park it. One rule
    for the engine's refusal and for the pre-send check in select_curate_paper."""
    if _larger_seat_for(effects, prompt_tokens):
        # "Needs more than THIS lane's seat": the pool is shared, so a prompt
        # under the seat's nominal size can still be refused against it -- the
        # mark must clear the refusing lane, not just the prompt.
        await _book_curate_min_seat(
            effects,
            paper_key,
            max(
                prompt_tokens + _CURATE_MIN_GEN_TOKENS,
                _lane_seat_tokens(effects) + 1,
            ),
            reason,
        )
        return
    await _book_curate_oversize(
        effects,
        paper_key,
        f"curation: over-seat ({reason[:160]}); review by hand",
    )


async def _book_curate_min_seat(
    effects, paper_key: str, min_seat: int, reason: str
) -> None:
    """Leave a paper the local engine refused for the lane whose seat holds it.

    Papers-side mark `curate_min_seat_tokens`: select_curate_paper skips the
    paper on any lane whose seat is smaller and puts it in the remote-first
    tier for the lane that fits. Full row, never a stub."""
    from agent.actions.scholarly_actions import (
        DATABANK_PATH,
        _read_jsonl_records,
        append_records,
    )

    try:
        try:
            current = (await _read_jsonl_records(effects, DATABANK_PATH)).get(
                paper_key
            ) or {}
        except Exception:  # noqa: BLE001 -- enrichment only; the mark must still land
            current = {}
        row = dict(current)
        row.update(paper_key=paper_key, curate_min_seat_tokens=int(min_seat))
        await append_records(effects, [row])
        logger.info(
            "curate: %s needs a %d-token seat (%s) — left for the larger lane",
            paper_key,
            min_seat,
            reason[:120],
        )
    except Exception:  # noqa: BLE001 — a routing mark must not break the lane
        logger.exception("failed to book curate_min_seat_tokens for %s", paper_key)
    _CURATE_DOC_CACHE.pop(paper_key, None)
    _CURATE_STARVED.pop(paper_key, None)


async def clear_curate_min_seat(effects, paper_key: str, reason: str) -> int:
    """Drop a paper's `curate_min_seat_tokens` once the document it was measured
    on is gone; returns the cleared value (0 when there was none).

    The mark is a measurement of ONE document. A chapter cut replaces that
    document with a smaller one, and the mark used to outlive it: 2026-10-15,
    three papers cut by the Sonnet reader to 26k / 31k / 50k engine tokens
    still carried 141k / 152k / 196k marks from their uncut text, so every
    131k lane skipped them and they waited all night for a seat they no longer
    needed. The cleared value is kept as `curate_min_seat_cleared`, with why.
    Full row, never a stub; a failure is logged and never breaks the caller."""
    from datetime import datetime, timezone

    from agent.actions.scholarly_actions import (
        DATABANK_PATH,
        _read_jsonl_records,
        append_records,
    )

    was = 0
    try:
        current = (await _read_jsonl_records(effects, DATABANK_PATH)).get(
            paper_key
        ) or {}
        was = int(current.get("curate_min_seat_tokens") or 0)
        if not was:
            return 0
        row = {k: v for k, v in current.items() if k != "curate_min_seat_tokens"}
        row.update(
            paper_key=paper_key,
            curate_min_seat_cleared={
                "was": was,
                "reason": reason[:200],
                "at": datetime.now(timezone.utc).isoformat(),
            },
        )
        await append_records(effects, [row])
        logger.info(
            "curate: %s min-seat mark %d cleared (%s)", paper_key, was, reason[:120]
        )
    except Exception:  # noqa: BLE001 -- a routing mark must not break the caller
        logger.exception("failed to clear curate_min_seat_tokens for %s", paper_key)
    _CURATE_DOC_CACHE.pop(paper_key, None)
    _CURATE_STARVED.pop(paper_key, None)
    return was


#: The papers-side fields a review verdict writes. Clearing them is what sends
#: a reviewed paper back to curation (`_curation_pending` reads review_status).
REVIEW_VERDICT_FIELDS = (
    "review_status", "review_doc_form", "review_summary", "review_issues", "deny_category",
    "tag_review_agreement", "curation_method", "review_document_form", "charter_review",
)  # fmt: skip


async def rearm_review(effects, paper_key: str, reason: str, by: str) -> dict:
    """Send a reviewed, UNPACKED paper back to curation; returns the prior verdict.

    One helper for every re-review the operator orders (2026-10-15: two theses
    re-cut after the reference-span bug, 139 compressed extraction_damage
    denials under the two-review rule). The verdict fields are cleared and kept
    in `review_rearmed` (a list, one entry per re-arm) with why and by whom --
    a full papers row, never a stub. A packed paper is refused: its pack is a
    product of the verdict, and re-reviewing it is a repack decision."""
    from datetime import datetime, timezone

    from agent.actions.scholarly_actions import (
        DATABANK_PATH,
        _read_jsonl_records,
        append_records,
    )

    current = (await _read_jsonl_records(effects, DATABANK_PATH)).get(paper_key)
    if not current:
        raise KeyError(f"{paper_key}: no papers row")
    if current.get("pack_status") == "packed":
        raise ValueError(f"{paper_key}: packed; re-reviewing it is a repack decision")
    prior = {
        f: current[f]
        for f in REVIEW_VERDICT_FIELDS
        if current.get(f) not in (None, "", [], {})
    }
    row = {k: v for k, v in current.items() if k not in REVIEW_VERDICT_FIELDS}
    entry = {"prior": prior, "reason": reason[:300], "by": by,
             "at": datetime.now(timezone.utc).isoformat()}  # fmt: skip
    row.update(
        paper_key=paper_key,
        review_rearmed=[*(current.get("review_rearmed") or []), entry],
    )
    await append_records(effects, [row])
    _CURATE_DOC_CACHE.pop(paper_key, None)
    _CURATE_STARVED.pop(paper_key, None)
    logger.info("curate: %s re-armed for review (%s)", paper_key, reason[:120])
    return prior


#: DEGENERATE-ABORT RETRIES per turn, for the lanes that set it (2026-10-03,
#: operator ruling: one retry on gemma). The repack lane's gemma aborted 21
#: pack turns in a day on genuine loops (16-923 distinct n-grams of 8,161)
#: that a replay at the same temperature did not reproduce: the loop is a
#: sampling accident, and one more draw usually clears it -- far cheaper than
#: handing the whole paper back to the muse lanes. Set by
#: action_repack_drain_batch only; every other lane keeps zero.
_DEGENERATE_TURN_RETRIES: contextvars.ContextVar[int] = contextvars.ContextVar(
    "degenerate_turn_retries", default=0
)


#: EFFORTS of the curate turns (0-100, the effort line; 2026-12-04,
#: dev/effort_line/STEP_RECOMMENDATIONS.md). Until then no curate turn sent
#: one, so each served its server's default_effort -- harmless on muse (rests
#: low) and gemma-4-12b (off), but 100 on gemma-4-31b and 75 on deepseek-v4.1,
#: inside budgets sized for no thinking ("reasoning-swallowed budget", below).
#:   review (review_data, both two-review draws; legacy review_paper): 10 -- a
#:     glance; once per paper and prefill-bound, 4,096 out, and draw variance on
#:     the costly denial is the two-review rule's job.
#:   charter check: 0 -- a 1,024-token cap that real thinking would truncate;
#:     the paper was read in the review turn.
#:   pack window / curate_pack_data: 0 -- extraction graded by the whole-number
#:     grounding gate; gemma-4-12b packs at muse quality with thinking off.
#:   ambiguity review: 10 -- a glance per flagged value, 40 to a 4,096 budget.
#:   verdict re-ask: 0 -- a format repair ("return ONLY the JSON").
_REVIEW_EFFORT = 10
_CHARTER_EFFORT = 0
_PACK_EFFORT = 0
_AMBIGUITY_EFFORT = 10
_REASK_EFFORT = 0


def _turn_config(max_tokens: int, effort: int | None) -> dict:
    """A curate turn's config_overrides. `effort` (0-100, the effort line) is
    sent only when given: None keeps the server's default_effort, which is
    what every curate turn got before 2026-12-04."""
    cfg: dict = {"max_tokens": max_tokens, "temperature": "t*0.4"}
    if effort is not None:
        cfg["effort"] = int(effort)
    return cfg


async def _curate_turn(
    effects, prompt: str, max_tokens: int, effort: int | None = None
):
    # No `domain` here ON PURPOSE. Which engine a curate turn runs on is a
    # property of the LANE, not of the action: worker_pool stamps it on the
    # branch's ChildEffects, so curate..curate5 stay local while curate_r1-4
    # run on the remote host, from this one code path. Setting it here would
    # force every lane onto one server and re-create the no-op it replaced.
    # `effort` IS per call (2026-12-04): this one helper carries review, pack
    # windows and ambiguity grading, which want different efforts.
    retries = _DEGENERATE_TURN_RETRIES.get()
    while True:
        result = await effects.run_inference(prompt, _turn_config(max_tokens, effort))
        err = str(getattr(result, "error", None) or "")
        if err and retries > 0 and _is_degenerate_fault(err):
            retries -= 1
            logger.info("degenerate abort -- retrying the turn once: %s", err[:120])
            continue
        break
    if getattr(result, "error", None):
        raise _CurateTransportFault(str(result.error))
    text = result.text or ""
    if not text.strip():
        # An empty response is an infrastructure symptom (contention,
        # reasoning-swallowed budget), never a verdict — replaying the same
        # doc parsed cleanly. Booking it as review_failed would burn the
        # paper permanently; deferring re-selects it next round.
        raise _CurateTransportFault("empty response text")
    return text


_CHARTER_NUDGE = '\n\nReturn ONLY the fenced JSON object with "fit" ("core", "transfer" or "none"), "evidence" and "reason".'
_DATA_NUDGE = (
    'Return ONLY the fenced JSON object with "verdict" ("usable" or "unusable"), "document_form", "values" '
    '("in_text", "graphical_only" or "none"), "summary" and "issues".'
)
_SEQUENTIAL_PREFACE = "Set aside your answers to the earlier charters: judge the next charter on its own, against the paper.\n\n"


async def _end_session_quietly(effects, session_id: str) -> None:
    """End a curate session; a failure is logged, never raised (cleanup)."""
    try:
        await effects.end_inference_session(session_id)
    except Exception:  # noqa: BLE001
        logger.warning("end_session failed for %s", session_id)


async def _session_text(
    effects, session_id: str, prompt: str, max_tokens: int, effort: int | None = None
):
    """One curate session turn -> (text, turn id). Transport-class failures raise _CurateTransportFault, exactly
    as _curate_turn's do: the round declines and the paper is never burned on them. `effort` as _curate_turn's
    (None = the server's default_effort)."""
    result = await effects.session_inference(
        session_id,
        prompt,
        config_overrides=_turn_config(max_tokens, effort),
    )
    if getattr(result, "error", None):
        raise _CurateTransportFault(str(result.error))
    text = result.text or ""
    if not text.strip():
        raise _CurateTransportFault("empty response text")
    return text, getattr(result, "session_turn_id", None)


async def _review_with_charters(
    effects, paper_key: str, doc: str, rec: dict | None, cs
) -> dict:
    """Charter mode's review (operator, 2026-10-10; agent/actions/charters.py): the booked review dict, with
    `charter_review` attached.

    Turn 1 reads the paper and reviews its DATA, with the mission's shared charter rules in the same turn. Then
    each charter is ONE turn on that context, taken back after its verdict (rewind), so every charter is judged
    on the paper alone and the paper is prefilled once. A memory that refuses the rewind (a hybrid's recurrent
    state cannot be cut back) runs the remaining charters as successive turns, told to set earlier answers aside;
    the mode is recorded. Discovery charter first, then the file's order; the first core/transfer verdict whose
    data bar the paper meets accepts and stops the loop."""
    from datetime import datetime, timezone

    from agent.actions import charters as ch
    from agent.actions.scholarly_actions import read_databank
    from agent.llm_json import parse_llm_json

    review_prompt = await _render_prompt(
        "curator/review_data", {**cs.review_context(), **ch.record_context(rec or {})}
    )
    sid = await effects.start_inference_session(
        config={"ttl_seconds": CURATE_SESSION_TTL}
    )
    try:
        data = None
        for prompt in (doc + "\n\n---\n\n" + review_prompt, _DATA_NUDGE):
            text, _ = await _session_text(
                effects, sid, prompt, 4096, effort=_REVIEW_EFFORT
            )
            data = ch.parse_data_review(parse_llm_json(text))
            if data is not None:
                break
        if data is None:
            return {"status": "review_failed", "summary": "", "issues": []}
        record = {"version": cs.version, "mission": cs.mission, "values": data["values"],
                  "at": datetime.now(timezone.utc).isoformat()}  # fmt: skip
        # IDENTITY, layer 2 (2026-10-10): the review read another work, or a
        # collection that merely lists this one. Routed back to acquisition by
        # the drain, unless the text itself carries this record's DOI or its
        # title verbatim (then the reading is overruled and noted).
        if data["identity"] in ("different_work", "collection"):
            from agent import identity as I

            # A CUT document may have lost its front matter (the cut reader drops
            # front_matter units), so the text that identifies it -- title page,
            # DOI -- lives in the pre-cut original, which the cut keeps. Checked on
            # the cut text, a JCU thesis whose first kept chapter is "Thesis Summary
            # and Future Work" was quarantined as another work (2026-10-15).
            body = doc
            if (rec or {}).get("chapter_cut"):
                body = await _chapter_cut_original(effects, paper_key) or doc
            text_check = I.check(
                {**(rec or {}), "paper_key": paper_key}, body[: I.HEAD_CHARS], body=body
            )
            sig = text_check["signals"]
            if (
                sig.get("doi") == "own"
                # a collection lists the title verbatim: only a different-work
                # reading is overruled by the title
                or (sig.get("title_verbatim") and data["identity"] == "different_work")
            ):
                data["issues"] = (data["issues"] + [f"identity: the review read {data['identity']} "
                                  f"({data['document_title'][:120]!r}) but the text carries the record's "
                                  "DOI or title; kept"])[:20]  # fmt: skip
            else:
                verdict = (
                    I.WRONG_DOCUMENT
                    if data["identity"] == "different_work"
                    else I.COLLECTION
                )
                return {"status": "wrong_document", "summary": data["summary"], "issues": data["issues"],
                        "document_form": data["document_form"],
                        "identity": {**text_check, "verdict": verdict, "layer": 2,
                                     "observed_title": data["document_title"] or text_check["observed_title"],
                                     "review_reading": {"identity": data["identity"],
                                                        "document_title": data["document_title"],
                                                        "summary": data["summary"][:400]}}}  # fmt: skip
        pre = ch.pre_charter_denial(data, NON_PAPER_FORMS)
        if pre and pre["deny_category"] == "extraction_damage":
            # TWO-REVIEW RULE (operator, 2026-10-15). One draw decided borderline
            # papers: re-reviewed twice, 7 of 15 compressed extraction_damage
            # denials read usable both times, 6 split, 2 unusable both times
            # (dev/compression_audit). So the denial needs a SECOND, independent
            # data review (a fresh session, same document and prompt) that agrees.
            # Disagreement: the paper goes on as the second review read it, in the
            # SECOND session -- no charter is asked in a context holding the
            # "unusable" reading. An unparseable second denies nothing. The finally
            # below ends whichever session is current.
            first = {"verdict": data["verdict"], "deny_category": pre["deny_category"],
                     "summary": data["summary"][:400], "issues": data["issues"][:8]}  # fmt: skip
            # The first session is done with: its reading is kept in `first`, and the
            # paper goes on (if at all) in the second. Ended BEFORE the second opens,
            # so the rule never holds two seats for one paper -- a held pair met
            # "All inference instances are busy" on the first live night.
            await _end_session_quietly(effects, sid)
            sid = await effects.start_inference_session(
                config={"ttl_seconds": CURATE_SESSION_TTL}
            )
            second = None
            for prompt in (doc + "\n\n---\n\n" + review_prompt, _DATA_NUDGE):
                # the SAME request as the first review: an independent re-draw
                text, _ = await _session_text(
                    effects, sid, prompt, 4096, effort=_REVIEW_EFFORT
                )
                second = ch.parse_data_review(parse_llm_json(text))
                if second is not None:
                    break
            if second is None:
                return {"status": "review_failed", "summary": data["summary"],
                        "issues": data["issues"] + ["two-review rule: the second data review did not parse"]}  # fmt: skip
            pre2 = ch.pre_charter_denial(second, NON_PAPER_FORMS)
            record["two_review"] = {
                "first": first,
                "second": {"verdict": second["verdict"],
                           "deny_category": (pre2 or {}).get("deny_category", ""),
                           "summary": second["summary"][:400], "issues": second["issues"][:8]},
                "agreed": bool(pre2 and pre2["deny_category"] == "extraction_damage"),
            }  # fmt: skip
            if not record["two_review"]["agreed"]:
                logger.info(
                    "charters: %s -- extraction_damage not confirmed by a second review (%s)",
                    paper_key, second["verdict"],
                )  # fmt: skip
                data, pre = second, pre2
                record["values"] = data["values"]
        if pre:
            issues = (data["issues"] + ([pre["issue"]] if pre["issue"] else []))[:20]
            return {"status": "denied", "deny_category": pre["deny_category"], "summary": data["summary"],
                    "issues": issues, "document_form": data["document_form"],
                    "charter_review": {**record, "decided_by": "data_review", "discovery": "", "mode": "",
                                       "accepted_by": "", "fit": "", "tried": []}}  # fmt: skip

        discovery = ch.discovery_charter(cs, rec or {}, await read_databank(effects))
        order = ch.charter_order(cs, discovery)
        mode, tried = "rewind", []
        for n, c in enumerate(order, 1):
            ask = await _render_prompt(
                "curator/charter_check", ch.charter_turn_context(c, n, len(order))
            )
            verdict = None
            for p in (ask, ask + _CHARTER_NUDGE):
                if mode == "sequential":
                    p = _SEQUENTIAL_PREFACE + p
                text, turn_id = await _session_text(
                    effects, sid, p, 1024, effort=_CHARTER_EFFORT
                )
                verdict = ch.parse_charter_verdict(parse_llm_json(text))
                if mode == "rewind":
                    back = {}
                    if turn_id is not None:
                        try:
                            back = await effects.rewind_inference_session_turn(
                                sid, int(turn_id)
                            )
                        except (
                            Exception
                        ) as e:  # noqa: BLE001 -- a failed rewind changes the mode, not the paper
                            back = {"ok": False, "reason": f"{type(e).__name__}: {e}"}
                    if not back.get("ok"):
                        logger.warning(
                            "charters: rewind refused for %s (%s) -- remaining charters run as successive turns",
                            paper_key,
                            back.get("reason") or "no turn id",
                        )
                        mode = "sequential"
                if verdict is not None:
                    break
            row = {
                "charter": c.id,
                **(
                    verdict
                    or {"fit": "none", "evidence": "", "reason": "unparseable verdict"}
                ),
                "parsed": verdict is not None,
                "data_bar_met": ch.meets_data_bar(c, data),
            }
            row["grounded"] = row["fit"] != "none" and ch.grounded(row["evidence"], doc)
            tried.append(row)
            if row["fit"] in ("core", "transfer") and row["data_bar_met"]:
                break
        if not any(t["parsed"] for t in tried):
            return {
                "status": "review_failed",
                "summary": data["summary"],
                "issues": data["issues"],
            }
        review = ch.decide(data, tried, cs)
        review["charter_review"] = {**record, "decided_by": "charters", "discovery": discovery, "mode": mode,
                                    "accepted_by": review.pop("accepted_by"), "fit": review.pop("fit"),
                                    "tried": tried}  # fmt: skip
        return review
    finally:
        try:
            await effects.end_inference_session(sid)
        except Exception:  # noqa: BLE001
            logger.warning("end_session failed for %s", sid)


def _non_english_reason(doc: str) -> str:
    """Why a document cannot be packed as it is: its prose is not English, or
    its TABLES are labelled in another language ('' when neither). The second
    test exists because the first reads prose only (operator ruling
    2026-10-07: labels must be translated for training too)."""
    from agent.language import non_english_reason

    return non_english_reason(doc)


async def _flag_for_translation(effects, paper_key: str, why: str) -> None:
    """Mark an untranslated paper extract_lingual so the translate lane takes
    it and every pack path waits (_curation_pending); best-effort. The
    extraction row is the LAST row + the change, never a partial row."""
    try:
        from agent.actions.scholarly_actions import (
            EXTRACTION_PATH,
            _read_jsonl_records,
            append_extraction_records,
        )

        current = (await _read_jsonl_records(effects, EXTRACTION_PATH)).get(
            paper_key
        ) or {}
        row = dict(current)
        row.update(
            paper_key=paper_key,
            extraction_status="extract_lingual",
            translated=False,
            failure_reason="",
        )
        await append_extraction_records(effects, [row])
    except Exception:  # noqa: BLE001 -- flagging is best-effort
        logger.exception("could not flag %s as lingual", paper_key)
    logger.info("curate: %s reads as non-English (%s); pack deferred", paper_key, why)


async def _curate_stateless(
    effects, paper_key: str, doc: str, rec: dict | None = None
) -> dict:
    """Review + pack via stateless turns; returns book_result-shaped state.

    Model-quality failures (unparseable review, gates failed twice) come
    back as bookable review_failed/pack_failed states. Transport faults
    raise — the caller declines the round without burning the paper (the
    fig_review transport-burn lesson).
    """
    from agent.llm_json import parse_llm_json

    state: dict = {"paper_key": paper_key, "session_id": ""}
    # CHARTER MODE (operator, 2026-10-10): a workspace with an active charter
    # file is reviewed charter by charter (agent/actions/charters.py). An
    # invalid file declines the round like a transport fault -- never a
    # silent fall-back to the single-charter review, never a burned paper.
    from agent.actions.charters import CharterFileError, active_charters

    try:
        charter_set = await active_charters(effects)
    except CharterFileError as e:
        raise _CurateTransportFault(f"charters invalid: {e}") from e
    if charter_set is not None:
        state["review"] = await _review_with_charters(
            effects, paper_key, doc, rec, charter_set
        )
        if state["review"]["status"] != "accepted":
            return state
    else:
        review_prompt = await _render_prompt(
            "curator/review_paper", {"corpus_subject": await _corpus_subject(effects)}
        )
        review = None
        for nudge in (
            "",
            '\n\nReturn ONLY the fenced JSON verdict object with "verdict" '
            '("accept" or "deny"), "document_form", "summary", and "issues".',
        ):
            text = await _curate_turn(
                effects,
                doc + "\n\n---\n\n" + review_prompt + nudge,
                4096,
                effort=_REVIEW_EFFORT,
            )
            review = parse_llm_json(text)
            if isinstance(review, dict) and review.get("verdict") in (
                "accept",
                "deny",
            ):
                break
            review = None
        if review is None:
            state["review"] = {"status": "review_failed", "summary": "", "issues": []}
            return state

        state["review"] = review_state_from(review)
        if state["review"]["status"] == "denied":
            return state

    # AN ACCEPTED LINGUAL PAPER IS NOT PACKED HERE. The _curation_pending gate
    # (2026-09-06) holds accepted-but-untranslated papers out of the pack, but
    # it is evaluated at SELECTION, when a paper about to be reviewed is
    # legitimately pending -- so a paper accepted in THIS round went straight
    # on to be packed from its original text (measured 13:05: a Spanish
    # mortars-and-paints paper, 19 raw windows, 2,687 non-English leaves).
    # The pack must be English, so the review books and the pack waits: the
    # translate lane picks up accepted + extract_lingual + untranslated, and
    # on success the paper is pack-eligible again. Two detectors, because the
    # extraction flag missed 16 of ~115 Latin-script non-English papers in
    # the pending queue: the flag, and the text itself.
    lingual = bool(rec) and (
        rec.get("extraction_status") == "extract_lingual" and not rec.get("translated")
    )
    if not lingual and rec is not None and not rec.get("translated"):
        why = _non_english_reason(doc)
        if why:
            lingual = True
            await _flag_for_translation(effects, paper_key, why)
    if lingual:
        state["pack"] = {
            "status": "awaiting_translation",
            "reason": "accepted; pack deferred until an English translation exists",
            "attempts": 0,
            "quality": {},
        }
        return state

    # A FIGURE-HEAVY PAPER IS REVIEWED ON ITS TEXT (2026-10-07,
    # FIGS_AFTER_REVIEW_MIN): accepted, it books the review and the pack waits
    # for the figtext lane, which reads its figures only now; the pack is
    # selected again once they are read (_curation_pending).
    if rec is not None and not _figtext_ready(rec):
        state["pack"] = {
            "status": "awaiting_figtext",
            "reason": "accepted on its text; pack deferred until its figures are read",
            "attempts": 0,
            "quality": {},
        }
        return state

    # TABLES ARE TRIAGED BEFORE THE PACK (2026-10-03): a paper accepted this
    # round with tables in its doc books the review and waits for the
    # table_triage lane; one without tables is marked so it never waits.
    from agent.actions.table_triage_actions import (
        awaiting_table_triage,
        doc_tables,
        pack_markdown,
    )

    if awaiting_table_triage({**(rec or {}), "review_status": "accepted"}):
        _, md = await pack_markdown(effects, paper_key)
        if doc_tables(md):
            state["pack"] = {
                "status": "awaiting_table_triage",
                "reason": "accepted; pack deferred until its tables are triaged",
                "attempts": 0,
                "quality": {},
            }
            return state
        state["table_triage_status"] = "no_tables"

    registry = await _load_registry(effects)
    # THE PACK READS THE WHOLE PAPER. The review is a judgement and may see a
    # compressed doc; the pack is an extraction, and a fact in a paragraph
    # the compression dropped can never be packed (operator ruling
    # 2026-09-06: "we cannot pack facts the LLM never sees -- even with the
    # cost, the loss of facts is far more detrimental"). Windows are
    # seat-independent, so the raw doc is always available to them; the
    # price is 2-4x more pack turns on the largest papers and page furniture
    # reaching the packer, where the grounding gate and coinage guard hold.
    state["pack"] = await _pack_windowed(
        effects, await _raw_curator_doc(effects, paper_key), registry
    )
    state["pack_doc_form"] = "raw"
    return state


async def _raw_curator_doc(effects, paper_key: str, corrected: bool = True) -> str:
    """The UNCOMPRESSED curator doc: raw markdown (the gated English
    translation when one exists) with figtext anchored -- what the pack
    reads. Kept apart from _build_doc_for so building it never overwrites
    the review form recorded in _DOC_FORMS.

    `corrected` overlays the table_triage lane's applied corrections
    (2026-10-03); the markdown on disk is never edited. The missed-window
    repair cuts both forms and keeps the one whose windows match the booked
    map (the pack cuts the corrected form; an older map, the raw)."""
    from agent.actions.table_triage_actions import (
        apply_corrections,
        load_sidecar,
        pack_markdown,
    )

    _, md = await pack_markdown(effects, paper_key)
    if corrected and md:
        md = apply_corrections(md, await load_sidecar(effects, paper_key))
    return build_curator_doc(md, await _load_figtext(effects, paper_key))


async def _pack_only_raw(
    effects, paper_key: str, rec: dict, doc_form: str = "raw-oversize"
) -> dict:
    """Pack an already-accepted paper from its UNCOMPRESSED curator doc.

    No review turn: the verdict on record is carried through verbatim so the
    booking rewrites it unchanged and books only the pack. The doc is
    _build_doc_for at budget 0 -- the raw markdown (English translation when
    one exists) with figtext anchored -- which _pack_windowed cuts into
    section-bounded windows exactly as it does for a compressed doc. The
    form is recorded as "raw-oversize" so the artifact says which text it was
    cut from; every other pack form is unchanged. The remote repack lane
    passes doc_form="raw": its papers are not oversize, and the text is the
    same raw doc the local pack path records as "raw".

    What this trades, deliberately: a compressed doc is 2-4x smaller on the
    largest theses, so raw windows cost that many more pack turns, and
    reference lists and page furniture reach the packer, where the coinage
    guard and the grounding gate -- not compression -- have to hold the line.
    """
    doc = await _raw_curator_doc(effects, paper_key)
    _DOC_FORMS[paper_key] = doc_form
    registry = await _load_registry(effects)
    return {
        "paper_key": paper_key,
        "session_id": "",
        "review": {
            "status": "accepted",
            "summary": str(rec.get("review_summary") or ""),
            "issues": list(rec.get("review_issues") or []),
            "deny_category": "",
            "document_form": str(rec.get("review_document_form") or ""),
        },
        "pack": await _pack_windowed(effects, doc, registry),
        "pack_doc_form": doc_form,
    }


# Document forms that are not scientific works. A relevant figure inside one
# does not carry the document (operator ruling 2026-09-04: a faculty newsletter
# with one LIBS spectrum was accepted, its review described a LIBS paper the
# document does not contain, and the pack coined 227 keys of admission dates
# and figure captions). The model names the form; this rule makes the
# consequence deterministic instead of hoping the verdict follows.
NON_PAPER_FORMS = frozenset(
    {
        "newsletter",
        "magazine",
        "brochure",
        "press_release",
        "event_programme",
        "event_program",
        "annual_report",
        "advertisement",
        "catalogue",
        "catalog",
        "website",
        "slides",
    }
)


def review_state_from(review: dict) -> dict:
    """The booked review from a parsed verdict object, composition rule applied.

    Shared by the stateless and the session review paths so the two cannot
    drift. "deny_category" is kept verbatim when the model gave one (an
    unexpected category is a signal about the prompt); a composition
    downgrade sets it to corpus_fit and records why in "issues".
    """
    verdict = "accepted" if review.get("verdict") == "accept" else "denied"
    form = (
        str(review.get("document_form") or "")
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
    )
    issues = [str(i) for i in (review.get("issues") or [])][:20]
    deny_category = (
        str(review.get("deny_category") or "").strip().lower()
        if verdict == "denied"
        else ""
    )
    if verdict == "accepted" and form in NON_PAPER_FORMS:
        verdict = "denied"
        deny_category = "corpus_fit"
        issues = (
            issues
            + [
                f"document form '{form}' is not a scientific work; an isolated "
                "relevant figure or item does not carry the document "
                "(composition rule)"
            ]
        )[:20]
    return {
        "status": verdict,
        "summary": str(review.get("summary") or "").strip(),
        "issues": issues,
        "deny_category": deny_category,
        "document_form": form,
    }


# ── Windowed packing ─────────────────────────────────────────────────
#
# THE ONLY PACKING PATH (operator ruling 2026-09-03: "no reason to maintain
# the un-windowed strategy"). Pack success collapses with document length on
# every model -- 96% at 10-25k tokens, 58% at 50-100k, 36% over 100k,
# measured over 1,941 accepted papers -- and the failures are the grounding
# gate rejecting numbers the paper never states: the model stops attending
# and starts completing the schema. Section-bounded windows recovered 12/12
# papers whole-document packing had failed (6,865 grounded values, one of
# them a 387k-token document no seat could hold).
#
# Small papers are unchanged BY CONSTRUCTION: a document under the window
# target is exactly one window, a single window carries no part-of-N
# preface, and its gates run once against the whole document -- so the
# prompt and the turn count are byte-for-byte what they were.

# THE WORDING IS THE ORIGINAL, ON PURPOSE (operator ruling 2026-09-04). fb801b5
# softened it to "pack this part as you would the whole paper, with the same
# selectivity and the registry's vocabulary" after the first windowed packs
# coined a median 25 new registry keys (p90 209), and added the prior_keys
# block in the same commit. A four-arm A/B on the two worst papers
# (dev/bench_preface_ab.py; dev/CURATE_LANE_BENCH_2026-08-31.md) separated
# the two: the soft wording LOST grounded values with and without the block
# (289 -> 66, 403 -> 263) and passed fewer windows, while the block GAINED
# values both times (289 -> 403, 66 -> 263) at no coinage cost. The August
# coinage was the wording's, before the registry had absorbed those keys;
# coinage is only comparable arm-to-arm on one day. So: original wording +
# prior_keys block -- the best arm on both papers (243 and 160 values). The
# first production pack under it coined 227 keys on a mis-accepted
# newsletter; coinage is now the COINAGE GUARD's job (fold_pack_into_registry),
# not the wording's, and the wording stays.
_PACK_PREFACE = (
    "[This is part {n} of {total} of one paper — {sections} consecutive "
    'section(s) starting at "{heading}". Pack ONLY values stated in THIS '
    "part; other parts are packed separately and merged.]\n\n"
)


def _pack_window_sizes() -> tuple[int, int]:
    """(target, cap) tokens; env overrides for ops and tests."""
    from agent.actions.pack_windows import DEFAULT_MAX_TOKENS, DEFAULT_TARGET_TOKENS

    def _env(name: str, default: int) -> int:
        raw = os.environ.get(name, "").strip()
        try:
            return max(1, int(raw)) if raw else default
        except ValueError:
            return default

    target = _env("OUROBOROS_PACK_WINDOW_TOKENS", DEFAULT_TARGET_TOKENS)
    cap = max(target, _env("OUROBOROS_PACK_WINDOW_CAP", DEFAULT_MAX_TOKENS))
    return target, cap


def no_data_claim(parsed) -> str | None:
    """The pack turn's declaration that its window states no data value --
    {"_no_data": "<reason>"} (curator/pack_data) -- as the reason, else None."""
    if isinstance(parsed, dict) and set(parsed) == {"_no_data"}:
        return str(parsed["_no_data"] or "no data value stated")[:200]
    return None


_TABLE_BLOCK_RE = re.compile(r"<table\b.*?</table>", re.S | re.I)
_DECIMAL_TOKEN_RE = re.compile(r"(?<![\w.,])\d+[.,]\d+(?!\w)")
#: Decimal values in a window's tables at which a no-data claim is refused.
_NO_DATA_TABLE_DECIMALS = 10


def _no_data_veto(text: str) -> str:
    """Gate feedback refusing a no-data claim, or "" to accept it.

    WHY A VETO. Before 2026-10-20 a window could not say "nothing here" ({}
    fails as "not a JSON object"), so models packed reference lists, CVs and
    front matter -- 29 of 251 lingering missed windows held no data, and the
    placeholder keys the first Sonnet agents invented to pass were exactly the
    fabrication the gate exists to stop. The claim is now legitimate; the veto
    keeps it from becoming a way to skip work: a window whose tables print
    _NO_DATA_TABLE_DECIMALS or more decimal values (reference lists aside) has
    data however the turn read it. Integer matrices, index pages and
    qualitative (*, -) tables pass."""
    from agent.bibliography import strip_bibliography

    body = strip_bibliography(text)
    tables = _TABLE_BLOCK_RE.findall(body)
    tables.append("\n".join(ln for ln in body.splitlines() if ln.count("|") >= 2))
    decimals = [d for t in tables for d in _DECIMAL_TOKEN_RE.findall(t)]
    if len(decimals) < _NO_DATA_TABLE_DECIMALS:
        return ""
    return (
        f"NOT A NO-DATA WINDOW: this text prints a table of {len(decimals)} decimal "
        f"values (e.g. {', '.join(decimals[:5])}) -- pack them. Answer "
        '{"_no_data": ...} only when the text states no data value.'
    )


async def _pack_one_window(
    effects,
    w,
    total: int,
    registry: dict,
    aliases: dict,
    prior_keys: list[str],
    *,
    decimal_comma: bool = False,
) -> tuple[dict | None, dict, int, list[dict]]:
    """One window's pack turns: (data, gates, attempts, shape repairs).

    The production prompt (registry block, the paper's prior keys, the
    part-of-N preface on a multi-window paper), two attempts -- the second
    rendered with the first's gate findings -- output canonicalised and
    re-shaped, gates run against the window's own text. Shared by
    _pack_windowed and the missed-window repair so the two cannot drift.
    """
    from agent.actions.pack_windows import repair_shapes
    from agent.llm_json import parse_llm_json

    preface = (
        _PACK_PREFACE.format(
            n=w.index + 1,
            total=total,
            sections=w.section_count,
            heading=w.first_heading,
        )
        if total > 1
        else ""
    )
    feedback = ""
    gates: dict = {"passed": False, "feedback": ""}
    data = None
    repairs: list[dict] = []
    w_attempts = 0
    for _ in range(2):  # attempt 2 renders with attempt 1's gate findings
        w_attempts += 1
        ctx = {
            "key_registry_block": format_key_registry(registry),
            "gate_feedback": feedback,
        }
        if prior_keys:
            ctx["prior_keys"] = ", ".join(prior_keys[:120])
        pack_prompt = await _render_prompt("curator/pack_data", ctx)
        text = await _curate_turn(
            effects,
            preface + w.text + "\n\n---\n\n" + pack_prompt,
            8192,
            effort=_PACK_EFFORT,
        )
        parsed = parse_llm_json(text)
        why = no_data_claim(parsed)
        if why is not None:
            # NOTHING TO PACK, said by the model (2026-10-20): resolved like a
            # reference list -- unless the window prints a table of decimals,
            # which is data however the turn read it (_no_data_veto).
            veto = _no_data_veto(w.text)
            if not veto:
                return (
                    None,
                    {"passed": True, "no_data": why, "feedback": ""},
                    w_attempts,
                    [],
                )
            data, repairs = None, []
            gates = {"passed": False, "feedback": veto}
            feedback = veto
            continue
        data = parsed if isinstance(parsed, dict) and parsed else None
        repairs = []
        if data is not None:
            data = canonicalize_pack_keys(data, aliases)
            data, repairs = repair_shapes(data, registry)
        gates = (
            _run_pack_gates(data, w.text, registry, decimal_comma=decimal_comma)
            if data is not None
            else {"passed": False, "feedback": "output was not a JSON object"}
        )
        if gates["passed"]:
            break
        feedback = gates["feedback"]
    return data, gates, w_attempts, repairs


async def _pack_windowed(
    effects, doc: str, registry: dict, *, resume: dict | None = None, on_window=None
) -> dict:
    """Pack a curator doc window by window; returns the book_result pack state.

    Per window: the production pack prompt (registry block + the previous
    attempt's gate findings), two attempts, output canonicalised then
    re-shaped (repair_shapes: a grounded list in the wrong wrapper is a
    wrapper problem, not a data problem), gates run against THE WINDOW --
    stricter than the whole-document check, and the one that stops a number
    invented while reading the methods being excused by text in the
    appendix. Passed windows merge (lists concatenate, dicts merge, scalars
    first-wins with every disagreement recorded); the merge then faces the
    production gates against the whole document. A window that fails costs
    that window, not the paper.

    RESUMABLE, OPTIONALLY (2026-10-01). A book is 40-50 windows and hours of
    turns; one interruption used to cost all of them. `on_window(index,
    record)` is awaited after each window with everything needed to replay it
    (the window text's sha, passed, data, attempts, outcome, repairs); a later
    call given those records as `resume` ({index: record}) reuses every
    window whose text is unchanged and runs only the rest. Neither argument
    is passed by the production lanes, whose behaviour is unchanged.
    """
    import hashlib

    from agent.actions.pack_windows import (
        MergeReport,
        bibliography_windows,
        merge_packs,
        window_sections,
    )

    target, cap = _pack_window_sizes()
    windows = window_sections(doc, target, cap)
    if not windows:
        return {
            "status": "pack_failed",
            "reason": "empty document",
            "attempts": 0,
            "quality": {"parse_attempts": 0},
        }
    aliases = await load_key_aliases(effects)
    comma = comma_convention(doc)  # the whole document's, for every window's gate
    bib_windows = bibliography_windows(doc, windows)
    multi = len(windows) > 1
    attempts = 0
    passed_packs: list[dict] = []
    outcomes: list[dict] = []
    repairs_all: list[dict] = []
    last_gates: dict = {"passed": False, "feedback": ""}
    resumed = False
    faulted: list[int] = []
    last_fault: Exception | None = None
    for w in windows:
        w_sha = hashlib.sha256(w.text.encode("utf-8")).hexdigest()[:16]
        prev = (resume or {}).get(w.index)
        if prev and prev.get("sha") == w_sha and prev.get("outcome"):
            resumed = True
            attempts += int(prev.get("attempts") or 0)
            outcomes.append(prev["outcome"])
            last_gates = {
                "passed": bool(prev.get("passed")),
                "feedback": str(prev["outcome"].get("feedback") or ""),
            }
            if prev.get("passed") and prev.get("data"):
                passed_packs.append(prev["data"])
                repairs_all.extend(prev.get("repairs") or [])
            continue
        # A REFERENCE LIST HOLDS NOTHING TO PACK (pack_windows.bibliography_windows):
        # recorded as done, never sent to the model, never owed to a repair.
        if w.index in bib_windows:
            outcomes.append(
                {
                    "window": w.index,
                    "tokens": w.tokens,
                    "sections": w.section_count,
                    "oversize": w.oversize,
                    "passed": True,
                    "skipped": "bibliography",
                    "attempts": 0,
                    "numeric_leaves": 0,
                    "feedback": "",
                }
            )
            if on_window is not None:
                await on_window(
                    w.index,
                    {
                        "sha": w_sha,
                        "passed": True,
                        "data": None,
                        "attempts": 0,
                        "outcome": outcomes[-1],
                        "repairs": [],
                    },
                )
            continue
        # The paper's own vocabulary so far: keys the earlier windows packed.
        # Absent on the first window (and so on every single-window paper),
        # which keeps that prompt byte-identical to the pre-windowing one.
        prior_keys = sorted({k for pk in passed_packs for k in pk})
        try:
            data, gates, w_attempts, repairs = await _pack_one_window(
                effects,
                w,
                len(windows),
                registry,
                aliases,
                prior_keys,
                decimal_comma=comma,
            )
        except _CurateTransportFault as e:
            # ONE WINDOW'S FAULT COSTS THAT WINDOW (2026-09-06 and 2026-10-07:
            # an empty or looping window aborted the whole pack, the round
            # declined unbooked, and pack-only-first re-selected the same paper
            # -- lanes cycled on four such papers and reviews fell from ~10/h
            # to ~1/h). The window is recorded unpassed, so the missed-window
            # repair owes it. A seat refusal is deterministic (re-raised for
            # routing); a run of faults is an outage, not a window (re-raised,
            # nothing booked); so is a pack whose every window faulted.
            if _is_oversize_fault(str(e)):
                raise
            faulted.append(w.index)
            last_fault = e
            if len(faulted) >= _PACK_FAULT_RUN and faulted[-_PACK_FAULT_RUN:] == list(
                range(w.index - _PACK_FAULT_RUN + 1, w.index + 1)
            ):
                raise
            outcomes.append(
                {
                    "window": w.index,
                    "tokens": w.tokens,
                    "sections": w.section_count,
                    "oversize": w.oversize,
                    "passed": False,
                    "attempts": 1,
                    "faulted": str(e)[:200],
                    "feedback": f"transport fault: {str(e)[:200]}",
                }
            )
            continue  # never handed to on_window: a resume re-runs it
        attempts += w_attempts
        if gates.get("no_data"):
            # the turn said the window states no value (no_data_claim): done, skipped
            outcomes.append(
                {
                    "window": w.index,
                    "tokens": w.tokens,
                    "sections": w.section_count,
                    "oversize": w.oversize,
                    "passed": True,
                    "skipped": "no_data",
                    "no_data_reason": gates["no_data"],
                    "attempts": w_attempts,
                    "numeric_leaves": 0,
                    "feedback": "",
                }
            )
            if on_window is not None:
                await on_window(
                    w.index,
                    {
                        "sha": w_sha,
                        "passed": True,
                        "data": None,
                        "attempts": w_attempts,
                        "outcome": outcomes[-1],
                        "repairs": [],
                    },
                )
            continue
        last_gates = gates
        g = gates.get("grounding") or {}
        outcomes.append(
            {
                "window": w.index,
                "tokens": w.tokens,
                "sections": w.section_count,
                "oversize": w.oversize,
                "passed": bool(gates["passed"]),
                "attempts": w_attempts,
                "grounding_rate": g.get("grounding_rate"),
                "numeric_leaves": g.get("numeric_leaves"),
                "feedback": (
                    "" if gates["passed"] else str(gates.get("feedback") or "")[:300]
                ),
            }
        )
        if gates["passed"] and data:
            passed_packs.append(data)
            repairs_all.extend(repairs)
        if on_window is not None:
            ok = bool(gates["passed"] and data)
            await on_window(
                w.index,
                {
                    "sha": w_sha,
                    "passed": ok,
                    "data": data if ok else None,
                    "attempts": w_attempts,
                    "outcome": outcomes[-1],
                    "repairs": repairs if ok else [],
                },
            )

    skipped = sum(1 for o in outcomes if o.get("skipped"))
    if faulted and not passed_packs and last_fault is not None:
        # nothing passed and transport had a hand in it: not a verdict on the
        # paper -- decline unbooked (the drain's fault backoff spaces retries)
        raise last_fault
    if not passed_packs:
        return {
            "status": "pack_failed",
            "reason": (
                f"gates failed twice: {last_gates.get('feedback', '')[:300]}"
                if not multi
                else f"no window passed ({len(windows)} windows): "
                f"{last_gates.get('feedback', '')[:240]}"
            ),
            "attempts": attempts,
            "quality": {
                "grounding_rate": (last_gates.get("grounding") or {}).get(
                    "grounding_rate"
                ),
                "parse_attempts": attempts,
                "windows": len(windows),
                "windows_passed": skipped,
                "windows_skipped": skipped,
                "window_outcomes": outcomes,
            },
        }

    report = MergeReport()
    if multi:
        merged = merge_packs(passed_packs, report)
        final = _run_pack_gates(merged, doc, registry)
    elif resumed:
        # A resumed single window carries no gate details: re-run them.
        merged = passed_packs[0]
        final = _run_pack_gates(merged, doc, registry)
    else:
        merged = passed_packs[0]
        final = last_gates  # one window IS the document; do not re-run the gates
    if not final["passed"]:
        return {
            "status": "pack_failed",
            "reason": f"merged pack failed the whole-document gates: {final['feedback'][:300]}",
            "attempts": attempts,
            "quality": {
                "grounding_rate": (final.get("grounding") or {}).get("grounding_rate"),
                "parse_attempts": attempts,
                "windows": len(windows),
                "windows_passed": len(passed_packs) + skipped,
                "windows_faulted": len(faulted),
                "windows_skipped": skipped,
                "window_outcomes": outcomes,
            },
        }
    return {
        "status": "packed",
        "data": merged,
        "attempts": attempts,
        "quality": {
            "grounding_rate": final["grounding"]["grounding_rate"],
            "numeric_leaves": final["grounding"]["numeric_leaves"],
            "ungrounded": final["grounding"]["ungrounded"],
            "new_keys": len(final["registry"]["new_keys"]),
            "reused_keys": len(final["registry"]["reused_keys"]),
            "near_duplicate_flags": final["near_dups"],
            "parse_attempts": attempts,
            "windows": len(windows),
            "windows_passed": len(passed_packs) + skipped,
            "windows_faulted": len(faulted),
            "windows_skipped": skipped,
            "window_conflicts": report.conflicts[:25],
            "shape_repairs": repairs_all[:25],
            "window_outcomes": outcomes,
            **ambiguity_fields({}, (final.get("grounding") or {}).get("ambiguous")),
        },
    }


async def action_curate_drain_batch(step_input):
    """Curate up to OUROBOROS_CURATE_PAPERS seat-sized papers per round —
    the curate_drain flow's work step, built to ride as a parallel branch
    on an idle batched text seat. Papers run SERIALLY (one seat, one doc
    in the cell at a time); the budget exists for long network-bound
    windows where one paper leaves the seat idle for the back half.

    Stateless review+pack (context peak = doc + one answer), booked through
    action_curate_book_result so the envelope, registry update and
    tag_review_agreement ride the production path. Transport faults end
    the round with nothing booked for that paper; claims release either
    way.

    Inputs: working_directory. Result: attempted, outcomes[].
    """
    from agent.actions.scholarly_actions import read_databank
    from agent.models import StepInput, StepOutput

    effects = step_input.effects
    budget = _curate_drain_budget()

    def _summary_out(outcomes: list, reason: str = "") -> StepOutput:
        summary = {"attempted": len(outcomes), "outcomes": outcomes}
        if reason:
            summary["reason"] = reason
        obs = (
            "curate drain: "
            + "; ".join(f"{o['paper_key']} → {o['outcome']}" for o in outcomes)
            if outcomes
            else f"curate drain idle ({reason})"
        )
        return StepOutput(
            result=summary,
            observations=obs,
            context_updates={"curate_drain_summary": summary},
        )

    if budget <= 0:
        return _summary_out([], "disabled")
    if effects is None:
        return _summary_out([], "no effects")
    # The dispatcher admitted this lane against a live reading of the pool
    # and claimed it; size the document against THAT, not against the static
    # configured cell. None outside the worker pool, where rung 3/4 apply.
    claim = current_claim()
    budget_chars = await _curate_doc_budget_chars(
        effects, claim_tokens=(claim.tokens if claim else 0)
    )
    if budget_chars <= 0:
        return _summary_out(
            [], "cell below whole-paper threshold or server unreachable"
        )

    outcomes: list[dict] = []
    for _ in range(budget):
        databank = await read_databank(effects)
        key, doc = await select_curate_paper(effects, databank, budget_chars)
        if not key:
            return _summary_out(outcomes, "nothing unclaimed fits the seat budget")
        rec = databank.get(key) or {}
        pack_only = not doc and rec.get("review_status") == "accepted"
        if pack_only and not rec.get("translated"):
            # A PACK-ONLY paper never passes _curate_stateless's language test
            # (a preapproved binder paper is never reviewed): check the raw doc
            # here, prose AND table labels, and send it to translation instead
            # (the Poellmann binder volume, 2026-10-07).
            why = _non_english_reason(await _raw_curator_doc(effects, key))
            if why:
                await _flag_for_translation(effects, key, why)
                _CURATE_DOC_CACHE.pop(key, None)
                release_curate_keys([key])
                outcomes.append(
                    {
                        "paper_key": key,
                        "outcome": "awaiting_translation",
                        "doc_chars": 0,
                    }
                )
                continue
        if claim is not None:
            # Hand back what this document did not need. A 20k-token paper
            # must not hold a 55k claim for the length of the unit, or the
            # "several small docs give us parallelism" half of the design
            # never happens — the first lane would sit on the whole pool.
            need = _pack_window_sizes()[1] if pack_only else _estimate_doc_tokens(doc)
            claim.resize(need + _CURATE_TURN_OVERHEAD_TOKENS)
        try:
            try:
                state = (
                    await _pack_only_raw(effects, key, rec)
                    if pack_only
                    else await _curate_stateless(effects, key, doc, rec=rec)
                )
            except _CurateTransportFault as e:
                if _is_oversize_fault(str(e)):
                    # The engine's own verdict that this doc cannot fit THIS
                    # seat — deterministic, so re-selection here is a loop,
                    # not a retry. If another lane's seat holds the prompt the
                    # engine measured, leave the paper for that lane; park
                    # only when no seat anywhere does.
                    need = _refusal_prompt_tokens(str(e))
                    await _route_over_seat(
                        effects, key, need, f"engine refused the prompt: {e}"
                    )
                    continue
                if _is_degenerate_fault(str(e)):
                    # See _CURATE_DEGENERATE_FAULTS: the same paper will orbit
                    # the same model again; count it, and at the cap take it
                    # out of this queue instead of handing it straight back.
                    n = _CURATE_DEGENERATE_FAULTS.get(key, 0) + 1
                    _CURATE_DEGENERATE_FAULTS[key] = n
                    if n >= _CURATE_MAX_DEGENERATE_FAULTS:
                        if rec.get("review_status") == "accepted":
                            await _book_pack_failed_degenerate(effects, rec, str(e), n)
                        else:
                            _CURATE_SKIP.add(key)
                            logger.warning(
                                "curate drain: %s made the model degenerate %d times — "
                                "skipped for this process",
                                key,
                                n,
                            )
                        _CURATE_DOC_CACHE.pop(key, None)
                        continue
                # a counted degenerate fault is bounded by its own strikes
                # (above); only an uncounted fault needs the backoff
                wait = 0 if _is_degenerate_fault(str(e)) else _note_transport_fault(key)
                logger.warning(
                    "curate drain transport fault on %s: %s (not re-selected for %d min)",
                    key, e, wait // 60,
                )  # fmt: skip
                return _summary_out(outcomes, f"transport fault ({str(e)[:120]})")
            except Exception:  # noqa: BLE001 — code faults must not burn papers
                logger.exception(
                    "curate drain errored on %s — ending round, not booking", key
                )
                return _summary_out(outcomes, "internal error (see log)")
            if state["review"].get("status") == "wrong_document":
                # IDENTITY, layer 2 (2026-10-10): the data review read another
                # work. Nothing about THIS paper is booked: the document goes
                # back to acquisition (agent/actions/identity_actions.py).
                from agent.actions.identity_actions import route_wrong_document

                try:
                    await route_wrong_document(
                        effects,
                        {**rec, "paper_key": key},
                        state["review"]["identity"],
                        "identity: curator data review (layer 2)",
                    )
                except Exception:  # noqa: BLE001 -- unrouted, the paper stays pending
                    logger.exception("identity routing failed for %s", key)
                    return _summary_out(outcomes, "identity routing failed (see log)")
                _CURATE_DOC_CACHE.pop(key, None)
                _CURATE_BOOKED[key] = time.monotonic()
                outcomes.append(
                    {
                        "paper_key": key,
                        "outcome": "wrong_document",
                        "doc_chars": len(doc),
                    }
                )
                continue
            out = await action_curate_book_result(
                StepInput(effects=effects, context={"curate_state": state})
            )
            _CURATE_DOC_CACHE.pop(key, None)
            # Record the terminal booking BEFORE the claim is released (in
            # `finally` below), so there is no instant at which a sibling can
            # see the key unclaimed, unbooked-in-memory, and pending on a
            # stale snapshot. A booking that itself failed leaves the paper
            # pending and is deliberately NOT recorded.
            if _booked_terminal(out, state):
                _CURATE_BOOKED[key] = time.monotonic()
        finally:
            release_curate_keys([key])
        outcomes.append(
            {
                "paper_key": key,
                "outcome": str(
                    (out.result or {}).get("status")
                    or state["review"].get("status", "")
                ),
                "doc_chars": len(doc),
            }
        )
    return _summary_out(outcomes)


# ── Remote repack lane (2026-10-01) ──────────────────────────────────
#
# WHY. Repacks -- accepted papers whose pack is still owed, 234 of them
# needs_repack -- were the longest queue on muse (~3.7/h, ~60 h) while the 3060
# OCR box sat idle once OCR drained. The pack bench (dev/bench_pack_gemma.py:
# nine already-packed papers, a same-day muse arm) put gemma-4-12b on that box
# at ~13 papers/h with muse's precision -- 48-value samples read in context,
# 44 real / 3 plausible / 1 problem against muse's 35 / 9 / 4 -- and fuller
# table coverage. Operator ruling 2026-10-01: the remote lane repacks on gemma.
#
# WHAT IT TAKES: only accepted papers still owed a pack, needs_repack first and
# then the smallest raw doc, packed by _pack_only_raw -- no review turn, the
# verdict on record carried verbatim. Never a review: gemma's verdicts were
# not benched.
#
# NO-BURN. A pack that fails the gates on this lane books NOTHING. Gemma's
# characteristic failure is filling a table the paper lacks from world
# knowledge; the gates catch it, but a second model must never be the reason a
# paper reaches pack_failed. The paper stays pending for the muse lanes and
# this process's repack lanes skip it (_REPACK_DECLINED) -- as they skip a doc
# with a window over this lane's seat, a raw doc that reads as non-English (the
# muse path flags those for translation), and a paper that made the engine
# refuse or degenerate.

_REPACK_DECLINED: set[str] = set()


def _repack_pending(rec: dict) -> bool:
    """An accepted paper that still owes a pack and is ready for one."""
    return rec.get("review_status") == "accepted" and _curation_pending(rec)


async def _select_repack_paper(effects, databank: dict) -> str:
    """Claim the next repack: needs_repack first, then the smallest raw doc."""
    ranked: list[tuple[int, int, str]] = []
    declines = await _load_repack_declines(effects)
    model = _provenance_model(effects)
    for key, rec in databank.items():
        if (
            key in _CURATE_CLAIMS
            or key in _REPACK_DECLINED
            or key in _CURATE_SKIP
            or _recently_booked(key)
            or _in_fault_backoff(key)
            or not _repack_pending(rec)
            or _repack_declined_before(declines, key, rec, model)
        ):
            continue
        raw_chars, _ = await _cached_doc_sizes(effects, key, rec)
        if raw_chars <= 0:
            continue
        first = 0 if rec.get("pack_status") == "needs_repack" else 1
        ranked.append((first, raw_chars, key))
    # CLAIM BEFORE THE NEXT AWAIT, as select_curate_paper does: siblings were
    # sizing the same candidates during the awaits above.
    for _, _, key in sorted(ranked):
        if key not in _CURATE_CLAIMS:
            _CURATE_CLAIMS.add(key)
            return key
    return ""


def _decline_repack(key: str, why: str) -> dict:
    _REPACK_DECLINED.add(key)
    _REPACK_DECLINES_PENDING[key] = why
    logger.info("repack lane: %s left for the muse lanes -- %s", key, why)
    return {"paper_key": key, "outcome": f"declined: {why[:200]}"}


# DECLINES OUTLIVE THE PROCESS (2026-10-02). _REPACK_DECLINED is per process,
# so every mission restart sent the lane back through every paper it had
# declined -- smallest first, so they came first: ~30 papers at ~5 min each,
# 2.5 h of the box per restart, three restarts that day. A decline is now
# also kept in REPACK_DECLINES_PATH per paper with the model and the doc
# fingerprint it was declined on; the lane skips it while both still hold (a
# translation or figure text landing changes the doc and re-arms it). The
# paper itself is untouched, as no-burn requires.
REPACK_DECLINES_PATH = "databank/repack_declines.json"
_REPACK_DECLINES_PENDING: dict[str, str] = {}


async def _load_repack_declines(effects) -> dict:
    fc = await effects.read_file(REPACK_DECLINES_PATH)
    if not getattr(fc, "exists", False) or not fc.content.strip():
        return {}
    try:
        data = json.loads(fc.content)
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def _repack_declined_before(declines: dict, key: str, rec: dict, model: str) -> bool:
    d = declines.get(key)
    return (
        isinstance(d, dict)
        and d.get("model") == model
        and d.get("doc") == list(_doc_fingerprint(rec))
    )


async def _persist_repack_declines(effects, databank: dict) -> None:
    if not _REPACK_DECLINES_PENDING:
        return
    from datetime import datetime, timezone

    declines = await _load_repack_declines(effects)
    model = _provenance_model(effects)
    stamp = datetime.now(timezone.utc).isoformat()
    for key, why in list(_REPACK_DECLINES_PENDING.items()):
        declines[key] = {
            "model": model,
            "why": why[:300],
            "at": stamp,
            "doc": list(_doc_fingerprint(databank.get(key) or {})),
        }
        _REPACK_DECLINES_PENDING.pop(key, None)
    await effects.write_file(
        REPACK_DECLINES_PATH, json.dumps(declines, indent=1, ensure_ascii=False)
    )


# ── Missed-window repair (2026-10-02) ────────────────────────────────
#
# WHY. A windowed pack books the merge of the windows that passed; "a window
# that fails costs that window, not the paper". Nothing ever came back for the
# window: on 2026-10-02 159 booked packs had missed 240 windows (2.78 M tokens
# of paper), ungrounded values (157), no JSON object (61) and registry type
# mismatches (18), each failed twice in one sitting and then forgotten.
# Operator ruling 2026-10-02: repacks are attempted on the missed sections so
# the rest of the packing work is not wasted, as long as the attempts are
# tracked.
#
# WHAT. Only the missed windows are packed again -- the same prompt, gates
# and two attempts as production (_pack_one_window), with the stored pack's
# keys as the paper's prior vocabulary -- and the windows that pass are merged
# INTO the stored pack (stored first, so its scalars stand; lists append).
# The repaired data first faces the whole-document gates. Only keys the
# stored pack lacked are folded into the registry, under the coinage guard:
# the paper's existing keys were counted when it was booked.
#
# TRACKED. Every attempted window gets repair_rounds, repair_last_at,
# repair_model and (on a miss) repair_feedback on its window_outcomes row; a
# passed window turns passed with repaired_by/repaired_at; every round is also
# logged in pack_quality.window_repairs and the envelope's provenance names
# each repaired window's model. A window stops after
# OUROBOROS_WINDOW_REPAIR_ROUNDS rounds (default 2).
#
# THE WINDOW MAP MUST STILL HOLD. A window is found again by cutting today's
# raw doc the same way; if the doc changed since the pack (figtext added,
# translation re-gated, window sizes changed), the indices no longer name the
# same text and a "missed" window could duplicate a passed one. The paper is
# then marked window_map_stale and left for a full repack -- never repaired
# by guesswork.

_WINDOW_REPAIR_DECLINED: set[str] = set()
#: The log line of a repack round with nothing to take (pack or window).
REPACK_LANE_IDLE = "repack lane idle: no repack or missed window owed"


def _window_repair_rounds() -> int:
    raw = os.environ.get("OUROBOROS_WINDOW_REPAIR_ROUNDS", "").strip()
    try:
        return max(0, int(raw)) if raw else 2
    except ValueError:
        return 2


def missed_windows_owed(rec: dict) -> list[dict]:
    """The window_outcomes rows of a booked partial pack still owed a round."""
    if rec.get("review_status") != "accepted" or rec.get("pack_status") != "packed":
        return []
    q = rec.get("pack_quality") or {}
    if q.get("window_map_stale"):
        return []
    cap = _window_repair_rounds()
    return [
        o
        for o in (q.get("window_outcomes") or [])
        if isinstance(o, dict)
        and not o.get("passed")
        and int(o.get("repair_rounds") or 0) < cap
    ]


def _lane_repairs_first(effects) -> bool:
    """Does this repack lane take repairs before packs? Its host (the lane's route domain; no domain = the
    local host) is in the fleet's repairs_first_hosts {host: N} and the lane is one of the host's first N
    (by the ordinal its name ends in: repack, repack2 ... / repack_mac1 ...)."""
    hosts = _fleet_view(effects).get("repairs_first_hosts") or {}
    if isinstance(hosts, (list, tuple, set)):  # every lane on each listed host
        hosts = {h: 99 for h in hosts}
    n = int(
        hosts.get(str(getattr(effects, "_inference_domain", "") or "") or "local") or 0
    )
    if not n:
        return False
    m = re.search(r"(\d+)$", str(getattr(effects, "_branch", "") or ""))
    return (int(m.group(1)) if m else 1) <= n


async def _select_window_repair_peek(databank: dict) -> bool:
    """Is any missed-window repair owed that a lane may take now? (no claim taken)"""
    return any(
        missed_windows_owed(rec)
        for key, rec in databank.items()
        if key not in _CURATE_CLAIMS
        and key not in _WINDOW_REPAIR_DECLINED
        and key not in _CURATE_SKIP
        and not _recently_booked(key)
        and not _in_fault_backoff(key)
        and not ocr_loops.held(rec)
    )


async def _select_window_repair(effects, databank: dict) -> str:
    """Claim the partial pack with the fewest missed-window tokens owed."""
    ranked: list[tuple[int, str]] = []
    for key, rec in databank.items():
        if (
            key in _CURATE_CLAIMS
            or key in _WINDOW_REPAIR_DECLINED
            or key in _CURATE_SKIP
            or _recently_booked(key)
            or _in_fault_backoff(key)
            or ocr_loops.held(rec)
        ):
            continue
        owed = missed_windows_owed(rec)
        if owed:
            ranked.append((sum(int(o.get("tokens") or 0) for o in owed), key))
    for _, key in sorted(ranked):
        if key not in _CURATE_CLAIMS:
            _CURATE_CLAIMS.add(key)
            return key
    return ""


async def _repair_missed_windows(effects, paper_key: str) -> dict:
    """Pack a booked partial pack's missed windows again and merge the passes.

    Returns {"paper_key", "outcome", "windows_attempted", "windows_repaired"}.
    Raises _CurateTransportFault only when the FIRST window faulted (nothing
    to book); a fault after that books the rounds already finished.
    """
    from datetime import datetime, timezone

    from agent.actions.pack_windows import (
        MergeReport,
        bibliography_windows,
        merge_packs,
        window_sections,
    )
    from agent.actions.scholarly_actions import append_records, read_databank

    rec = (await read_databank(effects)).get(paper_key) or {}
    owed = {int(o["window"]): o for o in missed_windows_owed(rec)}
    q = rec.get("pack_quality") or {}
    stamp = datetime.now(timezone.utc).isoformat()
    model = _provenance_model(effects)
    result = {
        "paper_key": paper_key,
        "windows_attempted": 0,
        "windows_repaired": 0,
    }
    if not owed:
        return {**result, "outcome": "no missed window owed"}

    target, cap = _pack_window_sizes()
    recorded = {
        int(o["window"]): int(o.get("tokens") or 0)
        for o in (q.get("window_outcomes") or [])
        if isinstance(o, dict) and "window" in o
    }
    # THE SAME WINDOWS THE BOOKED PACK WAS CUT FROM. The pack cuts the table-CORRECTED doc
    # (_raw_curator_doc's default), so the map is matched against that form first; the raw form is the
    # fallback for a map booked before its paper's corrections applied. Cutting only the raw form read
    # every corrected paper's fresh map as stale and sent it round full repack -> partial -> "stale"
    # forever: 69 of 97 stale flags matched the corrected doc exactly (2026-10-18).
    cuts = []  # (doc, windows): the corrected form, then the raw
    for corrected in (True, False):
        doc = await _raw_curator_doc(effects, paper_key, corrected=corrected)
        cuts.append((doc, window_sections(doc, target, cap)))
    matched = [
        (d, ws)
        for d, ws in cuts
        if len(ws) == int(q.get("windows") or 0)
        and all(recorded.get(w.index) == w.tokens for w in ws)
    ]
    if not matched:
        rec = (await read_databank(effects)).get(paper_key) or rec
        rec["pack_quality"] = {
            **(rec.get("pack_quality") or {}),
            "window_map_stale": {
                "at": stamp,
                "windows_booked": int(q.get("windows") or 0),
                "windows_now": len(cuts[0][1]),  # the pack path's (corrected) form
            },
        }
        # ...and QUEUED for it: marked stale alone, the paper left every queue (no repair takes a stale map,
        # no repack a packed paper) -- 28 sat so after the repairs-first lanes found them (2026-10-17). The
        # operator ruled stale-map partials go to a full repack (10-16: 262 queued by hand).
        rec["pack_status"] = "needs_repack"
        await append_records(effects, [rec])
        return {**result, "outcome": "window map stale: queued for a full repack"}
    doc, windows = matched[0]

    env_fc = await effects.read_file(str(rec.get("dataset_path") or ""))
    try:
        envelope = json.loads(env_fc.content) if env_fc.exists else None
    except json.JSONDecodeError:
        envelope = None
    stored = (envelope or {}).get("data")
    if not isinstance(stored, dict) or not stored:
        _WINDOW_REPAIR_DECLINED.add(paper_key)
        return {**result, "outcome": "declined: stored pack unreadable"}

    # An owed REFERENCE LIST is resolved here, without a turn: it holds
    # nothing to pack (pack_windows.is_bibliography). Partial packs booked
    # before 2026-10-03 owe theirs; 24 of 60 owed nothing else.
    bib_idx = bibliography_windows(doc, windows)
    bib = {w.index for w in windows if w.index in owed and w.index in bib_idx}
    seat = _lane_seat_tokens(effects)
    todo = [
        w
        for w in windows
        if w.index in owed
        and w.index not in bib
        and w.tokens + _CURATE_TURN_OVERHEAD_TOKENS <= seat
    ]
    if not todo and not bib:
        _WINDOW_REPAIR_DECLINED.add(paper_key)
        return {**result, "outcome": "declined: every missed window exceeds this seat"}

    registry = await _load_registry(effects)
    aliases = await load_key_aliases(effects)
    comma = comma_convention(doc)  # the whole document's, for every window's gate
    prior = set(stored)
    rounds: list[dict] = []
    new_packs: list[tuple[int, dict]] = []
    fault = ""
    for w in todo:
        try:
            data, gates, n_att, _ = await _pack_one_window(
                effects,
                w,
                len(windows),
                registry,
                aliases,
                sorted(prior),
                decimal_comma=comma,
            )
        except _CurateTransportFault as e:
            if not rounds and not bib:
                raise
            fault = str(e)[:160]
            break
        if gates.get("no_data"):  # the turn says the window states no value
            rounds.append(
                {
                    "window": w.index,
                    "at": stamp,
                    "model": model,
                    "passed": True,
                    "attempts": n_att,
                    "no_data": gates["no_data"],
                    "numeric_leaves": 0,
                    "feedback": "",
                }
            )
            continue
        ok = bool(gates["passed"] and data)
        g = gates.get("grounding") or {}
        rounds.append(
            {
                "window": w.index,
                "at": stamp,
                "model": model,
                "passed": ok,
                "attempts": n_att,
                "grounding_rate": g.get("grounding_rate"),
                "numeric_leaves": g.get("numeric_leaves"),
                "feedback": "" if ok else str(gates.get("feedback") or "")[:300],
            }
        )
        if ok:
            new_packs.append((w.index, data))
            prior |= set(data)

    merged_ok = False
    final: dict = {}
    combined = stored
    report = MergeReport()
    if new_packs:
        # The REPAIRED data faces the whole-document gates; the stored pack
        # passed them when it was booked, and judging it again would tie
        # every repair to any later change in the gates themselves.
        fresh = merge_packs([d for _, d in new_packs], MergeReport())
        final = _run_pack_gates(fresh, doc, registry)
        merged_ok = bool(final["passed"])
        if merged_ok:
            combined = merge_packs([stored] + [d for _, d in new_packs], report)
        else:
            why = (
                "repaired windows failed the whole-document gates: "
                + final["feedback"][:240]
            )
            for r in rounds:
                if r["passed"] and not r.get("no_data"):
                    r["passed"] = False
                    r["feedback"] = why
    repaired = {r["window"] for r in rounds if r["passed"] and not r.get("no_data")}
    no_data = {r["window"]: r["no_data"] for r in rounds if r.get("no_data")}

    coinage: dict = {}
    if merged_ok:
        envelope["data"] = combined
        prov = dict(envelope.get("provenance") or {})
        prov["window_repairs"] = list(prov.get("window_repairs") or []) + [
            {"window": i, "model": model, "repaired_at": stamp}
            for i in sorted(repaired)
        ]
        envelope["provenance"] = prov
        # The dataset first, the record second: a reader that sees the record
        # say "repaired" always finds the repaired data behind it.
        await effects.write_file(
            rec["dataset_path"], json.dumps(envelope, indent=1, ensure_ascii=False)
        )
        delta = {k: combined[k] for k in combined if k not in stored}
        if delta:
            coinage = await fold_pack_into_registry(effects, registry, delta, paper_key)

    rec = (await read_databank(effects)).get(paper_key) or rec
    q = dict(rec.get("pack_quality") or {})
    by_window = {r["window"]: r for r in rounds}
    outcomes = []
    for o in q.get("window_outcomes") or []:
        if isinstance(o, dict) and o.get("window") in bib:
            outcomes.append(
                {**o, "passed": True, "skipped": "bibliography", "feedback": "",
                 "resolved_at": stamp}  # fmt: skip
            )
            continue
        r = by_window.get(o.get("window")) if isinstance(o, dict) else None
        if r is None:
            outcomes.append(o)
            continue
        o = {
            **o,
            "repair_rounds": int(o.get("repair_rounds") or 0) + 1,
            "repair_last_at": stamp,
            "repair_model": model,
        }
        if r["window"] in repaired:
            o.update(
                passed=True,
                repaired_by=model,
                repaired_at=stamp,
                grounding_rate=r["grounding_rate"],
                numeric_leaves=r["numeric_leaves"],
                feedback="",
            )
        elif r["window"] in no_data:
            o.update(
                passed=True,
                skipped="no_data",
                no_data_reason=no_data[r["window"]],
                resolved_by=model,
                resolved_at=stamp,
                feedback="",
            )
        else:
            o["repair_feedback"] = r["feedback"]
        outcomes.append(o)
    q["window_outcomes"] = outcomes
    q["window_repairs"] = list(q.get("window_repairs") or []) + rounds
    if bib or no_data:
        n = len(bib) + len(no_data)
        q["windows_passed"] = int(q.get("windows_passed") or 0) + n
        q["windows_skipped"] = int(q.get("windows_skipped") or 0) + n
    if merged_ok:
        g = grounding_check(combined, doc)  # the booked pack's figures, whole
        q.update(
            windows_passed=int(q.get("windows_passed") or 0) + len(repaired),
            grounding_rate=g["grounding_rate"],
            numeric_leaves=g["numeric_leaves"],
            ungrounded=g["ungrounded"],
            window_conflicts=(list(q.get("window_conflicts") or []) + report.conflicts)[
                :25
            ],
        )
        if coinage:
            q["repair_coinage"] = {
                k: v for k, v in coinage.items() if not k.startswith("_")
            }
        q.update(ambiguity_fields(q, g.get("ambiguous")))
    rec["pack_quality"] = q
    await append_records(effects, [rec])

    attempted = len(rounds) - len(no_data)
    outcome = (
        f"repaired {len(repaired)}/{attempted} missed window(s)"
        if attempted
        else "no window attempted"
    )
    if no_data:
        outcome += f"; {len(no_data)} window(s) resolved as no data"
    if bib:
        outcome += f"; {len(bib)} reference-list window(s) resolved as nothing to pack"
    if fault:
        outcome += f"; transport fault after {len(rounds)} ({fault})"
    return {
        **result,
        "outcome": outcome,
        "windows_attempted": attempted,
        "windows_repaired": len(repaired),
        "windows_no_data": len(no_data),
    }


# ── Either/or values: flagged by the gate, graded by a reviewer ─────
#
# Operator, 2026-10-20: a three-place comma decimal ("1,606": 1.606 or 1606?)
# must not fail a window -- "this is a spot where we need a flag to trust LLM
# judgement. If a true either-or case comes up, flag don't fail. Then claude
# agents or the main local LLM review the ambiguity and tell the guard how to
# grade it." grounding_check passes such a value and lists it under
# ``ambiguous``; the booked pack carries the open flags (ambiguity_fields);
# resolve_ambiguous_values asks the lane's engine which reading the paper
# means and grades the pack by the answer. Measured on the 2026-10-20 Sonnet
# window pass: 16 of 24 failed windows failed only on these, 4,240 values.

_AMBIGUITY_BATCH = 40
#: A unanimous batch at least this large, agreeing with the paper convention
#: the reviewer states, grades the paper's remaining "d,ddd" flags too.
_AMBIGUITY_CONVENTION_MIN = 5


def ambiguity_fields(q: dict, ambiguous: list | None) -> dict:
    """pack_quality's either/or fields from a whole-pack gate's ``ambiguous``:
    the flags not already graded (ambiguity_resolved, by path + printed form)
    stay open for a reviewer. {} when the pack never had any."""
    done = {
        (r.get("path"), r.get("printed")) for r in q.get("ambiguity_resolved") or []
    }
    open_ = [
        a for a in ambiguous or [] if (a.get("path"), a.get("printed")) not in done
    ]
    if not open_ and not done and "ambiguous_values" not in q:
        return {}
    return {
        "ambiguous_values": open_,
        "ambiguity_review": "open" if open_ else ("resolved" if done else ""),
    }


def _ambiguity_open(rec: dict) -> bool:
    q = rec.get("pack_quality") or {}
    return (
        rec.get("pack_status") == "packed"
        and q.get("ambiguity_review") == "open"
        and bool(q.get("ambiguous_values"))
    )


def _ambiguity_review_lane(effects) -> bool:
    """Whether this lane grades flags: OUROBOROS_AMBIGUITY_REVIEW = "local"
    (default: lanes on the mission's own server -- the main local LLM), "all"
    or "off". Claude grades them through dev/review_ambiguity.py."""
    from agent.effects.route import lane_route

    mode = os.environ.get("OUROBOROS_AMBIGUITY_REVIEW", "local").strip().lower()
    if mode in ("0", "off", "no", "false"):
        return False
    return mode == "all" or not lane_route(effects)


async def _select_ambiguity_review(databank: dict) -> str:
    """Claim the packed paper with the fewest open either/or flags."""
    ranked = sorted(
        (len((rec.get("pack_quality") or {}).get("ambiguous_values") or []), key)
        for key, rec in databank.items()
        if _ambiguity_open(rec)
        and key not in _CURATE_CLAIMS
        and key not in _AMBIGUITY_DECLINED
        and key not in _CURATE_SKIP
        and not _recently_booked(key)
        and not _in_fault_backoff(key)
    )
    for _, key in ranked:
        if key not in _CURATE_CLAIMS:
            _CURATE_CLAIMS.add(key)
            return key
    return ""


_AMBIGUITY_DECLINED: set[str] = set()


def _path_parts(path: str) -> list:
    """ "a.b[2].c" -> ["a", "b", 2, "c"] (_numeric_leaf_claims' paths)."""
    return [
        int(m.group(2)) if m.group(2) is not None else m.group(1)
        for m in re.finditer(r"([^.\[\]]+)|\[(\d+)\]", path)
    ]


def _either_value(printed: str, reading: str):
    """The value a reading gives the printed either/or form, or None."""
    if ", " in printed:
        return float(printed.replace(", ", ".")) if reading == "decimal" else None
    a, b = printed.split(",")
    if reading == "decimal":
        return float(f"{a}.{b}")
    return int(a + b) if reading == "thousands" else None


def grade_either_or(data: dict, flag: dict, reading: str) -> str:
    """Grade one flagged leaf of ``data`` by the reviewer's reading, in place:
    "kept" (the packed reading stands), "corrected" (the other reading is set),
    "removed" (a list, not one number: the leaf becomes null), "unsure" (left
    as packed) or "missing" (the path no longer resolves)."""
    tok, printed = str(flag.get("token") or ""), str(flag.get("printed") or "")
    if reading not in ("decimal", "thousands", "list"):
        return "unsure"
    packed = "decimal" if "." in tok else "thousands"
    if ", " in printed and reading == "thousands":
        reading = "list"
    if reading == packed:
        return "kept"
    try:
        parts = _path_parts(str(flag.get("path") or ""))
        cont = data
        for k in parts[:-1]:
            cont = cont[k]
        cur = cont[parts[-1]]
    except (KeyError, IndexError, TypeError, ValueError):
        return "missing"
    new = _either_value(printed, reading)
    if isinstance(cur, str):
        if new is None or tok not in cur:
            return "unsure"
        cont[parts[-1]] = cur.replace(tok, str(new), 1)
        return "corrected"
    cont[parts[-1]] = new
    return "corrected" if new is not None else "removed"


_AMBIGUITY_PROMPT = """A data pack was extracted from a scientific paper. Each numbered value below was packed from a number the paper prints in an AMBIGUOUS form:
- "d,ddd" (for example "1,606") is the decimal 1.606 when the paper writes decimals with a comma, or the integer 1606 when the comma separates thousands;
- "d, d" (for example "11, 6") is the decimal 11.6 with a stray space, or two separate numbers.

Read each value's context and the paper's own conventions -- a table of "57,65"-style values writes decimals with commas; "570,000 cases" separates thousands; a mineral formula or a unit cell can tell which magnitude is physical. For EVERY value give one reading: "decimal", "thousands", "list" (two separate numbers) or "unsure". Also say how this paper writes a comma between digits followed by three digits: "decimal_comma", "thousands_separator" or "mixed".

Output ONLY one fenced JSON object:
```json
{{"paper_convention": "decimal_comma|thousands_separator|mixed", "verdicts": [{{"i": 0, "reading": "decimal|thousands|list|unsure"}}]}}
```

Values:
{items}"""


def _either_context(doc: str, printed: str, width: int = 110) -> str:
    m = re.search(rf"(?<![\d.,]){re.escape(printed)}(?!\d)", doc)
    if not m:
        return ""
    ctx = doc[max(0, m.start() - width) : m.end() + width]
    ctx = re.sub(r"<[^>]+>", " | ", ctx)
    return re.sub(r"\s+", " ", ctx).strip()


async def resolve_ambiguous_values(effects, paper_key: str) -> dict:
    """Ask the lane's engine which reading each open either/or flag of one
    booked pack means, grade the pack by the answers (grade_either_or) and
    book it. One turn of up to _AMBIGUITY_BATCH flags; a unanimous batch that
    agrees with the convention the reviewer states grades the paper's other
    "d,ddd" flags as well. Flags left unanswered stay open for the next round."""
    from datetime import datetime, timezone

    from agent.actions.scholarly_actions import append_records, read_databank
    from agent.llm_json import parse_llm_json

    rec = (await read_databank(effects)).get(paper_key) or {}
    q = dict(rec.get("pack_quality") or {})
    flags = list(q.get("ambiguous_values") or [])
    result = {"paper_key": paper_key, "graded": 0}
    if not flags:
        return {**result, "outcome": "no open either/or flag"}
    env_fc = await effects.read_file(str(rec.get("dataset_path") or ""))
    try:
        envelope = json.loads(env_fc.content) if env_fc.exists else None
    except json.JSONDecodeError:
        envelope = None
    if not isinstance((envelope or {}).get("data"), dict):
        _AMBIGUITY_DECLINED.add(paper_key)
        return {**result, "outcome": "declined: stored pack unreadable"}
    doc = await _raw_curator_doc(effects, paper_key, corrected=True)
    batch = flags[:_AMBIGUITY_BATCH]
    items = "\n".join(
        f'{i}. packed {f.get("path")} = {f.get("token")}; printed "{f.get("printed")}"'
        f" in: ...{_either_context(doc, str(f.get('printed') or ''))}..."
        for i, f in enumerate(batch)
    )
    text = await _curate_turn(
        effects,
        _AMBIGUITY_PROMPT.format(items=items),
        4096,
        effort=_AMBIGUITY_EFFORT,
    )
    parsed = parse_llm_json(text)
    parsed = parsed if isinstance(parsed, dict) else {}
    verdicts: dict[int, str] = {}
    for v in parsed.get("verdicts") or []:
        try:
            verdicts[int(v.get("i"))] = str(v.get("reading") or "").strip().lower()
        except (TypeError, ValueError, AttributeError):
            continue
    graded = [(f, verdicts[i]) for i, f in enumerate(batch) if i in verdicts]
    conv = str(parsed.get("paper_convention") or "").strip().lower()
    want = {"decimal_comma": "decimal", "thousands_separator": "thousands"}.get(conv)
    comma3 = [i for i, f in enumerate(batch) if ", " not in str(f.get("printed"))]
    rest = flags[len(batch) :]
    if (
        want
        and len(comma3) >= _AMBIGUITY_CONVENTION_MIN
        and all(verdicts.get(i) == want for i in comma3)
    ):
        graded += [(f, want) for f in rest if ", " not in str(f.get("printed"))]
    stamp = datetime.now(timezone.utc).isoformat()
    model = _provenance_model(effects)
    data = envelope["data"]
    resolved, changed = [], 0
    for f, reading in graded:
        action = grade_either_or(data, f, reading)
        changed += action in ("corrected", "removed")
        resolved.append(
            {**f, "reading": reading, "action": action, "by": model, "at": stamp}
        )
    done = {(r["path"], r["printed"]) for r in resolved}
    if changed:
        prov = dict(envelope.get("provenance") or {})
        prov["ambiguity_review"] = list(prov.get("ambiguity_review") or []) + [
            {"model": model, "at": stamp, "graded": len(resolved), "changed": changed}
        ]
        envelope["provenance"] = prov
        await effects.write_file(
            rec["dataset_path"], json.dumps(envelope, indent=1, ensure_ascii=False)
        )
    rec = (await read_databank(effects)).get(paper_key) or rec
    q = dict(rec.get("pack_quality") or {})
    q["ambiguity_resolved"] = list(q.get("ambiguity_resolved") or []) + resolved
    still = [
        f
        for f in q.get("ambiguous_values") or []
        if (f.get("path"), f.get("printed")) not in done
    ]
    q["ambiguous_values"] = still
    q["ambiguity_review"] = "open" if still else "resolved"
    rec["pack_quality"] = q
    await append_records(effects, [rec])
    if not resolved:
        _AMBIGUITY_DECLINED.add(
            paper_key
        )  # an answer it could not read: not again this run
    return {
        **result,
        "graded": len(resolved),
        "changed": changed,
        "outcome": f"graded {len(resolved)} either/or value(s) ({changed} changed); "
        f"{len(still)} open; paper convention {conv or 'unstated'}",
    }


async def _ambiguity_review_round(effects, databank: dict, _out):
    """The repack lane's third duty, once no missed window is owed either."""
    key = await _select_ambiguity_review(databank)
    if not key:
        logger.info(REPACK_LANE_IDLE)
        return _out([], "no repack, missed window or either/or flag owed")
    try:
        res = await resolve_ambiguous_values(effects, key)
    except _CurateTransportFault as e:
        _note_transport_fault(key)
        logger.warning("ambiguity review transport fault on %s: %s", key, e)
        return _out([], f"transport fault ({str(e)[:120]})")
    except Exception:  # noqa: BLE001 -- code faults must not touch the pack
        logger.exception("ambiguity review errored on %s -- nothing booked", key)
        _AMBIGUITY_DECLINED.add(key)
        return _out([], "internal error (see log)")
    finally:
        release_curate_keys([key])
    _CURATE_BOOKED[key] = time.monotonic()
    logger.info("ambiguity review: %s -- %s", key, res["outcome"])
    return _out([res])


async def _window_repair_round(effects, databank: dict, _out):
    """The repack lane's second duty, once no pack is owed: one partial pack's
    missed windows (the missed-window repair block above); then its third,
    either/or flags (_ambiguity_review_round), on the lanes that grade them."""
    key = await _select_window_repair(effects, databank)
    if not key and _ambiguity_review_lane(effects):
        return await _ambiguity_review_round(effects, databank, _out)
    if not key:
        # Logged every idle round: tools/transition_3060.py --wait-repack-idle
        # reads it to hand the box back to OCR once this lane runs dry.
        logger.info(REPACK_LANE_IDLE)
        return _out([], "no repack or missed window owed that this lane may take")
    try:
        res = await _repair_missed_windows(effects, key)
    except _CurateTransportFault as e:
        if _is_oversize_fault(str(e)) or _is_degenerate_fault(str(e)):
            _WINDOW_REPAIR_DECLINED.add(key)
            logger.info("window repair: %s declined -- engine: %s", key, str(e)[:160])
            return _out(
                [{"paper_key": key, "outcome": f"declined: engine: {str(e)[:160]}"}]
            )
        _note_transport_fault(key)
        logger.warning("window repair transport fault on %s: %s", key, e)
        return _out([], f"transport fault ({str(e)[:120]})")
    except Exception:  # noqa: BLE001 -- code faults must not touch the pack
        logger.exception("window repair errored on %s -- nothing booked", key)
        _WINDOW_REPAIR_DECLINED.add(key)
        return _out([], "internal error (see log)")
    finally:
        release_curate_keys([key])
    _CURATE_BOOKED[key] = time.monotonic()
    logger.info("window repair: %s -- %s", key, res["outcome"])
    return _out([res])


async def action_repack_drain_batch(step_input):
    """One pack-only round on the repack lane's engine; a pack turn that
    aborts degenerate gets one more draw (_DEGENERATE_TURN_RETRIES)."""
    token = _DEGENERATE_TURN_RETRIES.set(1)
    try:
        return await _repack_drain_batch(step_input)
    finally:
        _DEGENERATE_TURN_RETRIES.reset(token)


async def _repack_drain_batch(step_input):
    """One pack-only round on the repack lane's engine (see the block above).

    Books a pack only when it PASSED the gates, through the production booking
    path (envelope, registry fold + coinage guard, provenance naming the lane's
    model). Everything else books nothing: a gate failure, an over-seat window,
    a non-English raw doc, an engine refusal or degenerate abort declines the
    paper for this process; a transport fault ends the round with the paper
    untouched. Inputs: working_directory. Result: attempted, outcomes[].
    """
    from agent.actions.pack_windows import window_sections
    from agent.actions.scholarly_actions import read_databank
    from agent.actions.translation_actions import _output_language_problem
    from agent.models import StepInput, StepOutput

    effects = step_input.effects

    def _out(outcomes: list, reason: str = "") -> StepOutput:
        summary = {"attempted": len(outcomes), "outcomes": outcomes}
        if reason:
            summary["reason"] = reason
        obs = (
            "repack drain: "
            + "; ".join(f"{o['paper_key']} → {o['outcome']}" for o in outcomes)
            if outcomes
            else f"repack drain idle ({reason})"
        )
        return StepOutput(
            result=summary,
            observations=obs,
            context_updates={"repack_drain_summary": summary},
        )

    if effects is None:
        return _out([], "no effects")
    databank = await read_databank(effects)
    # REPAIRS FIRST on the lanes the fleet marks (host flag repack_repairs_first: all, or the first N;
    # 2026-10-17: missed-window repairs grew 42 -> 161 papers behind the packs, none repaired); with no
    # repair owed the lane packs as usual.
    if _lane_repairs_first(effects) and await _select_window_repair_peek(databank):
        return await _window_repair_round(effects, databank, _out)
    key = await _select_repack_paper(effects, databank)
    if not key:
        return await _window_repair_round(effects, databank, _out)
    rec = databank.get(key) or {}
    try:
        doc = await _raw_curator_doc(effects, key)
        if rec.get("translated"):
            why = _output_language_problem(
                doc
            )  # a translation that is still not English
        else:
            why = _non_english_reason(doc)
            if why:  # untranslated: send it to translation, not just away (2026-10-07)
                await _flag_for_translation(effects, key, why)
        if why:
            return _out([_decline_repack(key, f"raw doc reads as non-English ({why})")])
        target, cap = _pack_window_sizes()
        widest = max((w.tokens for w in window_sections(doc, target, cap)), default=0)
        seat = _lane_seat_tokens(effects)
        if widest + _CURATE_TURN_OVERHEAD_TOKENS > seat:
            return _out(
                [
                    _decline_repack(
                        key,
                        f"a {widest:,}-token window needs more than this lane's "
                        f"{seat:,}-token seat",
                    )
                ]
            )
        try:
            state = await _pack_only_raw(effects, key, rec, doc_form="raw")
        except _CurateTransportFault as e:
            if _is_oversize_fault(str(e)) or _is_degenerate_fault(str(e)):
                return _out([_decline_repack(key, f"engine: {str(e)[:160]}")])
            _note_transport_fault(key)
            logger.warning("repack drain transport fault on %s: %s", key, e)
            return _out([], f"transport fault ({str(e)[:120]})")
        except Exception:  # noqa: BLE001 -- code faults must not burn papers
            logger.exception("repack drain errored on %s -- not booking", key)
            return _out([], "internal error (see log)")
        pack = state.get("pack") or {}
        # A MODEL THE FLEET TRUSTS WITH CURATE (muse; qwen3-next) books its packs as the curate lanes do:
        # a gate failure and a partial pack are production outcomes there, and declining them threw
        # muse's own work away for muse to redo (2026-10-17: repack lanes opened on muse for the
        # missed-window repairs). No-burn and whole-packs-only below are the second model's rules.
        trusted = _provenance_model(effects) in (
            _fleet_view(effects).get("curate_models") or ()
        )
        if pack.get("status") != "packed" and not trusted:
            return _out(
                [_decline_repack(key, f"gates: {str(pack.get('reason') or '')[:160]}")]
            )
        # WHOLE PACKS ONLY. Production books a merge of the windows that
        # passed ("a window that fails costs that window, not the paper"),
        # which on this lane booked a paper whose results window had
        # fabricated (grounding 0.80, twice) on the strength of its
        # reference-list window alone: 16 leaves of years and page numbers,
        # pack_status packed, the real data never to be packed by muse
        # (doi_10.7498_aps.73.20240186, 2026-10-01). Under no-burn a partial
        # pack is a failure here: muse may pack the paper whole.
        q = pack.get("quality") or {}
        if not trusted and (q.get("windows_passed") or 0) < (q.get("windows") or 0):
            return _out(
                [
                    _decline_repack(
                        key,
                        f"partial pack: {q.get('windows_passed')}/{q.get('windows')} "
                        "windows passed",
                    )
                ]
            )
        out = await action_curate_book_result(
            StepInput(effects=effects, context={"curate_state": state})
        )
        _CURATE_DOC_CACHE.pop(key, None)
        if _booked_terminal(out, state):
            _CURATE_BOOKED[key] = time.monotonic()
        return _out(
            [
                {
                    "paper_key": key,
                    "outcome": str((out.result or {}).get("outcome") or "packed"),
                    "doc_chars": len(doc),
                }
            ]
        )
    finally:
        release_curate_keys([key])
        await _persist_repack_declines(effects, databank)


async def action_fig_review_sweep_next(step_input):
    """Dispatch the next fig-review batch; empty worklist completes the goal."""
    from agent.actions.scholarly_actions import read_databank
    from agent.models import StepOutput

    effects = step_input.effects
    mission = step_input.context.get("mission")
    if not mission or not effects:
        return StepOutput(
            result={"sweep_complete": True}, observations="No mission/effects"
        )
    goal = next(
        (
            g
            for g in mission.goals
            if g.type == "fig_review" and g.status == "incomplete"
        ),
        None,
    )
    if goal is None:
        return StepOutput(
            result={"sweep_complete": True},
            observations="No incomplete fig_review goal — sweep complete",
        )

    databank = await read_databank(effects)
    batch = _fig_batch(databank)
    if not batch:
        goal.status = "complete"
        await effects.save_mission(mission)
        return StepOutput(
            result={"sweep_complete": True},
            observations="Fig-review worklist empty — corpus goal complete",
        )

    remaining = sum(1 for r in databank.values() if _fig_pending(r))
    return StepOutput(
        result={"needs_fig_review": True},
        observations=(
            f"Fig-review sweep: dispatching {len(batch)} of {remaining} "
            f"pending paper(s)"
        ),
        context_updates={
            "dispatch_config": {
                "goal_id": goal.id,
                "paper_keys": batch,
                "flow_directive": (
                    f"VLM figure readings for {len(batch)} paper(s): "
                    + ", ".join(batch)
                ),
            }
        },
    )


#: Rounds a paper's figure pass may end on a non-transport error before it
#: books figtext_failed (the curate pass then proceeds md-only) --
#: translation's bounded-attempts rule. A transport fault never spends one.
_FIGTEXT_MAX_ATTEMPTS = 3
#: Above this share of a paper's figures unreadable, the paper is booked
#: done but flagged (translation's gap fraction, as a flag: figures are
#: supplementary, the review reads the text either way).
_FIGTEXT_UNREADABLE_FLAG = 0.5
#: Server-state faults the vision endpoint names in a GraphQL error. Such an
#: error reaches the tool as RuntimeError whatever it says, so the exception
#: class proves nothing; these say the SERVER could not serve the read.
_FIGTEXT_SERVER_FAULTS = (
    "all inference instances are busy",
    "try again later",
    "engine is shut down",
    "session manager not initialized",
    "did not reach a step boundary",
    "cannot build a vision context",
    "broken pipe",
    "urlopen error",
)


def figtext_transport_fault(err: str) -> bool:
    """The machinery failed, not the paper's figures. NARROWER than the
    extraction ladder's is_toolchain_fault, which also counts every
    RuntimeError and traceback: a GraphQL error is a RuntimeError whatever it
    says, so under that rule a figure the model could not read deferred its
    paper forever -- and the in-progress-first selector brought it back every
    round (doi_10.2475_09.2009.02, ~50 reads an hour, 2026-10-11)."""
    from agent.actions.extraction_actions import _TOOLCHAIN_FAULT_MARKERS

    low = (err or "").lower()
    if any(m in low for m in _FIGTEXT_SERVER_FAULTS):
        return True
    return any(
        m in low
        for m in _TOOLCHAIN_FAULT_MARKERS
        if m not in ("runtimeerror", "traceback")
    )


async def action_fig_review_batch(step_input):
    """Run the fig_review sidecar over one batch and book the results.

    figtext is a CLAIM (advisory overlap only, no gate here — the
    review pass judges the inlined reading in context). Verdicts on single
    figures (a read that loops twice, an image the server refuses) are the
    tool's: it marks the figure unreadable and the paper finishes, and
    figtext_quality books the count. A round that still ends on a
    non-transport error spends one of _FIGTEXT_MAX_ATTEMPTS; the last books
    figtext_failed and the curate pass proceeds md-only. Transport faults
    spend nothing. A tool that produced no report books figtext_failed at once.
    """
    import os

    from agent.actions.scholarly_actions import append_records, read_databank
    from agent.models import StepOutput

    effects = step_input.effects
    keys = list(step_input.inputs.get("paper_keys") or [])
    working_dir = str(step_input.inputs.get("working_directory") or "")
    if not effects or not keys:
        return StepOutput(
            result={"status": "failed"},
            observations="No effects or empty fig batch",
            context_updates={
                "directive_report": {
                    "flow": "fig_review",
                    "status": "failed",
                    "summary": "Empty fig-review batch",
                }
            },
        )

    root = _repo_root()
    cmd = [
        os.path.join(root, _FIG_TOOL_PY),
        os.path.join(root, _FIG_TOOL_SCRIPT),
        "--keys",
        *keys,
        "--figures-root",
        os.path.join(working_dir, "databank", "figures"),
        "--markdown-dir",
        os.path.join(working_dir, "databank", "markdown"),
        "--out-dir",
        os.path.join(working_dir, FIGTEXT_DIR),
        "--vl-backend",
        _fig_backend(),
    ]
    max_figures = int(step_input.inputs.get("max_figures") or 0)
    if max_figures > 0:
        cmd += ["--max-figures", str(max_figures)]
    if _fig_backend() == "mlx" and _fig_mlx_model():
        cmd += ["--model", _fig_mlx_model()]
    elif _fig_backend() == "llmvp":
        # The lane's host (symmetric lanes P1): a routed figtext lane reads on
        # THAT host's model; an unrouted lane's argv is byte-identical.
        from agent.effects.route import lane_route, route_argv

        cmd += route_argv(lane_route(effects))
    result = await effects.run_command(cmd, timeout=FIG_TIMEOUT_S)

    reports: dict[str, dict] = {}
    for line in (result.stdout or "").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(r, dict) and r.get("paper_key"):
            reports[r["paper_key"]] = r

    if not reports:
        # ZERO reports is the shape of a DEAD SERVER, not of bad figures:
        # the tool exits with nothing when every vision call fails to
        # connect. Booking "no report from tool" here mass-marked 965
        # papers figtext_failed on the 08-22 port day and 437 more during
        # the 2026-08-26 server fault — both mass-heals. Probe the server:
        # if it is unreachable, decline the round with NOTHING booked
        # (claims release in the caller's finally) and let the sweep
        # retry when the server returns. A reachable server with zero
        # reports still books below — a permanently absent tool must not
        # spin forever (the curator e2e pins that).
        if not await server_alive(effects):
            summary = {"status": "failed", "reason": "server unreachable — declined"}
            return StepOutput(
                result=summary,
                observations="Fig review declined: server unreachable, nothing booked",
                context_updates={"figtext_summary": summary},
            )

    databank = await read_databank(effects)
    updates, done, failed, skipped, partial = [], 0, 0, 0, 0
    retrying, unreadable, flagged = 0, 0, 0
    for k in keys:
        rec = dict(databank.get(k) or {"paper_key": k})
        rep = reports.get(k)
        err = (rep or {}).get("error") or "no report from tool"
        if rep is not None and not rep.get("error"):
            if int(rep.get("remaining") or 0) > 0:
                # Partial round under --max-figures: readings are banked in
                # the sidecar; the record stays fig-PENDING so a later round
                # resumes where this one stopped. Progress is bookkeeping,
                # never a terminal status.
                rec["figtext_progress"] = (
                    f"{int(rep.get('described') or 0)}/{int(rep.get('figs_total') or 0)}"
                )
                partial += 1
            else:
                rec["figtext_status"] = "figtext_done"
                rec["figtext_path"] = f"{FIGTEXT_DIR}/{k}.json"
                rec["figtext_progress"] = ""
                total = int(rep.get("figs_total") or 0)
                unread = int(rep.get("unreadable") or 0)
                quality = {
                    "figs": total,
                    "read": int(rep.get("described") or 0),
                    "unreadable": unread,
                }
                if total and unread / total > _FIGTEXT_UNREADABLE_FLAG:
                    quality["mostly_unreadable"] = True
                    flagged += 1
                    logger.warning(
                        "figtext: %s done with %d of %d figures unreadable -- flagged",
                        k,
                        unread,
                        total,
                    )
                rec["figtext_quality"] = quality
                unreadable += unread
                done += 1
        elif rep is not None and figtext_transport_fault(err):
            # TRANSPORT, NOT VERDICT — the same rule the extraction ladder
            # learned from the vlm-500 incident: a reported HTTP 5xx /
            # connection failure says nothing about the paper's figures,
            # and booking figtext_failed on it burned 34 papers terminally
            # during the 2026-08-16 server outage. Leave the record
            # untouched so a later sweep retries it. Deliberately NARROW:
            # a tool that produced NO report (missing venv, misconfigured
            # command) still books figtext_failed below — the curate pass
            # proceeds md-only rather than the sweep spinning forever on a
            # permanently absent tool (the curator e2e pins this).
            skipped += 1
            continue
        elif rep is not None:
            # A VERDICT error the tool could not pin on one figure: it spends
            # an attempt and the paper goes behind clean ones (the selector
            # orders by attempts); the last attempt books figtext_failed.
            attempts = int(rec.get("figtext_attempts") or 0) + 1
            rec["figtext_attempts"] = attempts
            rec["figtext_last_error"] = str(err)[:300]
            if int(rep.get("figs_total") or 0):
                rec["figtext_progress"] = (
                    f"{int(rep.get('described') or 0)}/{int(rep.get('figs_total') or 0)}"
                )
            if attempts >= _FIGTEXT_MAX_ATTEMPTS:
                rec["figtext_status"] = "figtext_failed"
                rec["failure_reason"] = f"fig_review: {err} ({attempts} rounds)"
                failed += 1
            else:
                retrying += 1
        else:
            rec["figtext_status"] = "figtext_failed"
            rec["failure_reason"] = f"fig_review: {err}"
            failed += 1
        updates.append(rec)
    await append_records(effects, updates)

    status = "success" if done or partial else "failed"
    summary = (
        f"Fig review: {done} done, {failed} failed of {len(keys)}"
        + (f", {partial} partial" if partial else "")
        + (f", {retrying} retrying (attempt spent)" if retrying else "")
        + (f", {skipped} deferred (toolchain fault)" if skipped else "")
        + (f"; {unreadable} figure(s) unreadable" if unreadable else "")
        + (f", {flagged} paper(s) mostly unreadable" if flagged else "")
    )
    # Figures DESCRIBED by this call (the tool's per-paper `figs`): what the
    # round moved, for the balancer's rates -- not the round's budget.
    described = sum(
        int((r or {}).get("figs") or 0)
        for r in reports.values()
        if r is not None and not r.get("error")
    )
    return StepOutput(
        result={
            "status": status,
            "done": done,
            "failed": failed,
            "partial": partial,
            "described": described,
        },
        observations=summary,
        context_updates={
            "directive_report": {
                "flow": "fig_review",
                "status": status,
                "summary": summary,
            }
        },
    )


async def action_curate_sweep_next(step_input):
    """Dispatch the next paper to curate (one paper = one session lifecycle).

    needs_repack (one failed pack gate behind it) takes priority; empty
    worklist completes the corpus goal.
    """
    from agent.actions.scholarly_actions import read_databank
    from agent.models import StepOutput

    effects = step_input.effects
    mission = step_input.context.get("mission")
    if not mission or not effects:
        return StepOutput(
            result={"sweep_complete": True}, observations="No mission/effects"
        )
    goal = next(
        (g for g in mission.goals if g.type == "curate" and g.status == "incomplete"),
        None,
    )
    if goal is None:
        return StepOutput(
            result={"sweep_complete": True},
            observations="No incomplete curate goal — sweep complete",
        )

    databank = await read_databank(effects)
    retry = sorted(
        k
        for k, r in databank.items()
        if _curation_pending(r) and r.get("pack_status") == "needs_repack"
    )
    fresh = sorted(
        k
        for k, r in databank.items()
        if _curation_pending(r) and r.get("pack_status") != "needs_repack"
    )
    worklist = retry + fresh
    if not worklist and not any(_pack_waiting(r) for r in databank.values()):
        goal.status = "complete"
        await effects.save_mission(mission)
        return StepOutput(
            result={"sweep_complete": True},
            observations="Curation worklist empty — corpus goal complete",
        )

    key = worklist[0]
    return StepOutput(
        result={"needs_curate": True},
        observations=(
            f"Curation sweep: dispatching {key} "
            f"({len(worklist)} pending{', retry first' if retry else ''})"
        ),
        context_updates={
            "dispatch_config": {
                "goal_id": goal.id,
                "paper_key": key,
                "flow_directive": f"Review and pack paper {key}",
            }
        },
    )


# ── Actions: the per-paper session (ingest → review → pack) ──────────


def _snapshot_key(paper_key: str) -> str:
    return f"paper:{paper_key}"


# These templates use real `when:` sections and {context.x} interpolation,
# so they keep the full PromptRenderer rather than moving to
# load_prompt_text. The renderer is now built ONCE — it was reconstructed
# per call, which defeated its own template cache on every invocation.
_curator_renderer = None  # lazily built PromptRenderer


async def _corpus_subject(effects) -> str:
    """What this corpus collects, in the operator's own words.

    The mission objective is the only place the subject is stated, and it is
    stated by the person who chose it. Empty when unavailable — the prompt
    section is `when`-gated, so a missing objective degrades to the previous
    behaviour instead of asserting a domain nobody chose.
    """
    try:
        mission = await effects.load_mission()
    except Exception:  # noqa: BLE001 — a missing mission must not fail curation
        return ""
    return str(getattr(mission, "objective", "") or "").strip()


async def _render_prompt(template_id: str, context: dict) -> str:
    global _curator_renderer
    if _curator_renderer is None:
        from agent.loader import PromptRenderer

        _curator_renderer = PromptRenderer(_prompts_dir())
    return _curator_renderer.render(
        template_id, {"input": {}, "context": context, "meta": {}}
    )


# Which compression rung each paper's doc was built at, for the booking
# stamp (review_doc_form). In-process, like the claims sets: review,
# pack and gate all run in the one mission process, so the form chosen
# at selection is the form every later rebuild of that key sees.
_DOC_FORMS: dict[str, str] = {}


async def _engine_fits(effects, doc: str, budget_chars: int) -> bool:
    """Does `doc` fit the budget in the LANE ENGINE'S OWN tokens?

    The char model is an estimate, and tokenizers differ by model: measured
    2026-10-08, a Greek thesis's compressed form was 146k tokens on muse and
    ~310k on qwen3-next (the Mac's 262k seat refused it twice and it was
    parked). The rung the estimate picks is confirmed with the lane's server
    (token_count is domain-stamped); a server that will not say ([]) leaves
    the estimate standing, as before."""
    counter = getattr(effects, "token_count", None)
    if counter is None:
        return True
    try:
        counts = await counter([doc])
    except Exception:  # noqa: BLE001 -- sizing never fails a selection
        return True
    if not counts:
        return True
    return int(counts[0]) <= int(budget_chars / _CURATE_CHARS_PER_TOKEN)


#: A doc this many times over the char budget is skipped without asking the engine: no tokenizer averages
#: ~10 chars a token, so nothing that large can fit (and a 3M-char raw thesis is not tokenized for nothing).
_RUNG_ENGINE_CHECK_FACTOR = 3


async def _rung_fits(effects, doc: str, budget_chars: int) -> bool:
    """Does this rung fit the lane's budget? The ENGINE'S OWN COUNT decides, in both directions; the char
    estimate only when the engine will not say.

    The char test used to gate every rung before the engine was asked, so the engine could only tighten it.
    Text with more than 3.3 chars a token (French, German) was refused at every rung the engine accepted:
    2026-10-15, three theses at 112k / 113k / 117k engine tokens against a 117k budget were built
    "full-over" at 412-450k effective chars, after selection had passed them on their engine floor -- and,
    aged to the head of the queue, they made every curate lane decline every round all night.
    """
    eff = _effective_chars(doc)
    if eff > _RUNG_ENGINE_CHECK_FACTOR * budget_chars:
        return False
    counter = getattr(effects, "token_count", None)
    if counter is not None:
        try:
            counts = await counter([doc])
        except Exception:  # noqa: BLE001 -- sizing never fails a selection
            counts = []
        if counts:
            return int(counts[0]) <= int(budget_chars / _CURATE_CHARS_PER_TOKEN)
    return eff <= budget_chars


async def _build_doc_for(
    effects, paper_key: str, budget_chars: int | None = None
) -> str:
    """The curator doc, compressed only as far as the budget requires.

    With no budget the doc is raw (legacy callers). With one, the doc
    walks doc_compression.LADDER — raw first, then the lossless table
    conversion, then two squeeze depths — and takes the FIRST rung that
    fits. Blind-checked at 95% verdict agreement with both misses
    conservative (see doc_compression module docstring); the ladder
    exists precisely because the misses clustered at needless depth.
    Figtext is never compressed — the <img> anchors survive every rung,
    so grounding and figure claims work unchanged.
    """
    from agent.actions.doc_compression import LADDER, compress_rung

    # Prefer the gated English translation when the translation drain has
    # produced one (translation preserves numbers and <img> paths verbatim,
    # so figtext anchoring and the grounding gate work unchanged).
    fc = await effects.read_file(f"databank/markdown/{paper_key}.en.md")
    if not getattr(fc, "exists", False):
        fc = await effects.read_file(f"databank/markdown/{paper_key}.md")
    md = fc.content if getattr(fc, "exists", False) else ""
    figtext = await _load_figtext(effects, paper_key)
    if budget_chars is None:
        budget_chars = await _curate_doc_budget_chars(effects)
    doc = build_curator_doc(md, figtext)
    if budget_chars <= 0:
        _DOC_FORMS[paper_key] = "raw"
        return doc
    if await _rung_fits(effects, doc, budget_chars):
        _DOC_FORMS[paper_key] = "raw"
        return doc
    import asyncio

    loop = asyncio.get_running_loop()
    for rung in LADDER[1:]:
        # Executor, not inline: the ladder is regex-heavy CPU work and the
        # first selection scan walks ~500 oversized docs — run inline it
        # blocks every lane on the one loop (and the monitor's stale-decode
        # recovery would read the stall as a server wedge).
        compressed = await loop.run_in_executor(None, compress_rung, md, rung)
        doc = build_curator_doc(compressed, figtext)
        if await _rung_fits(effects, doc, budget_chars):
            _DOC_FORMS[paper_key] = rung
            return doc
    # Still over: return the deepest form; selection skips it (> budget)
    # exactly as it skipped the raw doc before — genuinely parked.
    _DOC_FORMS[paper_key] = "full-over"
    return doc


async def action_curate_ingest_review(step_input):
    """Turn 1 of the paper session: ingest the curator doc + review it.

    Starts the memoryful session, sends doc + review prompt as one
    turn, parses the verdict (one bounded re-ask on unparseable
    output), then pins the post-review snapshot — the pack retry forks
    from it with the review still in context. A stale snapshot under
    this paper's key (crashed prior dispatch) is purged first, so the
    deterministic key self-heals leaks.

    Publishes curate_state {session_id, paper_key, review{...}} for the
    downstream steps of this flow.
    """
    from agent.llm_json import parse_llm_json
    from agent.models import StepOutput

    effects = step_input.effects
    paper_key = str(step_input.inputs.get("paper_key") or "")
    if not effects or not paper_key:
        return StepOutput(
            result={"verdict": "error"},
            observations="No effects or paper_key",
        )

    doc = await _build_doc_for(effects, paper_key)
    if not doc.strip():
        return StepOutput(
            result={"verdict": "error"},
            observations=f"No markdown on disk for {paper_key}",
            context_updates={
                "curate_state": {"paper_key": paper_key, "session_id": ""}
            },
        )

    # Self-heal a leaked snapshot from a crashed prior dispatch.
    await effects.purge_inference_snapshot(_snapshot_key(paper_key))

    # THE CORPUS HAS TO NAME ITSELF. The review prompt asks "is this paper
    # about the corpus's subject matter?" — a question the model cannot answer
    # unless it is told what the corpus collects. Left blank, it falls back on
    # whatever domain the system role happens to mention, and the pilot showed
    # exactly that: on a SPECTROSCOPY corpus, muse denied a planetary Raman
    # database, a powder-diffraction methods review and an IR study of
    # gallstones, each "not materials science" — three of four denials decided
    # by a word in the prompt rather than by the paper.
    review_prompt = await _render_prompt(
        "curator/review_paper", {"corpus_subject": await _corpus_subject(effects)}
    )
    session_id = await effects.start_inference_session(
        config={"ttl_seconds": CURATE_SESSION_TTL}
    )
    state = {"paper_key": paper_key, "session_id": session_id}
    try:
        result = await effects.session_inference(
            session_id,
            doc + "\n\n---\n\n" + review_prompt,
            config_overrides=_turn_config(4096, _REVIEW_EFFORT),
        )
        review = parse_llm_json(result.text or "")
        if not (
            isinstance(review, dict) and review.get("verdict") in ("accept", "deny")
        ):
            # One bounded re-ask — same session, tiny turn.
            result = await effects.session_inference(
                session_id,
                'Return ONLY the fenced JSON verdict object with "verdict" '
                '("accept" or "deny"), "document_form", "summary", and "issues".',
                config_overrides=_turn_config(2048, _REASK_EFFORT),
            )
            review = parse_llm_json(result.text or "")

        if not (
            isinstance(review, dict) and review.get("verdict") in ("accept", "deny")
        ):
            state["review"] = {"status": "review_failed", "summary": "", "issues": []}
            return StepOutput(
                result={"verdict": "review_failed"},
                observations=f"Review unparseable twice for {paper_key}",
                context_updates={"curate_state": state},
            )

        # WHAT COULD BE DONE ABOUT IT lives in deny_category (kept verbatim);
        # the composition rule lives in review_state_from, shared with the
        # stateless path.
        state["review"] = review_state_from(review)
        verdict = state["review"]["status"]
        # Pin the post-review context: pack (turn 2) continues live; the
        # pack RETRY forks from here with the review still in context.
        snap = await effects.session_snapshot(session_id, _snapshot_key(paper_key))
        state["snapshot"] = {
            "resident": bool(snap.get("resident", True)),
            "tokens": int(snap.get("tokens") or 0),
        }
        return StepOutput(
            result={"verdict": verdict},
            observations=(
                f"Review {paper_key}: {verdict} "
                f"({len(state['review']['issues'])} issue(s) noted)"
            ),
            context_updates={"curate_state": state},
        )
    except Exception as e:  # noqa: BLE001 — book the failure, never hang the sweep
        logger.exception("curate ingest/review failed for %s", paper_key)
        state["review"] = {
            "status": "review_failed",
            "summary": f"error: {type(e).__name__}: {e}"[:200],
            "issues": [],
        }
        return StepOutput(
            result={"verdict": "review_failed"},
            observations=f"Review errored for {paper_key}: {type(e).__name__}",
            context_updates={"curate_state": state},
        )


def tag_review_agreement(rec: dict) -> str:
    """Did the curator's full-text verdict confirm the scraper's tag?

    THE TWO REVIEW LAYERS NEVER TALKED. The scraper sorts every paper into
    exact/close/adjacent from ABSTRACT AND METADATA ONLY, in one batched turn,
    before the PDF is even fetched — so the pipeline commits its relevance
    decision on the weakest evidence it will ever hold. The curator then reads
    the FULL TEXT and accepts or denies. When those two disagree, the pipeline
    has learned something specific about its own sorting and, until now,
    silently discarded it.

    This records the comparison. It changes NO decision: the review verdict
    still governs, the tag is not rewritten, nothing is re-sorted. It exists
    so the disagreement is queryable — as a corpus-quality signal now (a rising
    over_rated rate means the tagger is drifting or the aspect definitions are
    too loose), and as the training signal a re-sorting pass would need later.

      over_rated    tagged exact/close, denied on full text
      under_rated   tagged adjacent only, accepted on full text
      confirmed     the two agree
      unknown       no tags, or the review did not reach a verdict

    `adjacent` is the discriminator on purpose: coverage is satisfied by
    exact+close only (check_aspect_coverage), so those are the tags that
    actually admitted the paper to the corpus.
    """
    from agent.actions.scholarly_actions import RELEVANCE_TIERS

    status = rec.get("review_status") or ""
    if status not in ("accepted", "denied"):
        return "unknown"
    # Only RECOGNISED tiers count. Tags are parsed model output, so a dict
    # with no `relevance`, or a junk value, must read as "no evidence about
    # this paper" — not as a weak tier, which would silently score an
    # unparseable tag as agreement.
    tiers = {
        str(t.get("relevance") or "").strip().lower()
        for t in (rec.get("tags") or [])
        if isinstance(t, dict)
    } & set(RELEVANCE_TIERS)
    if not tiers:
        return "unknown"
    strong = bool(tiers & {"exact", "close"})
    if status == "denied" and strong:
        return "over_rated"
    if status == "accepted" and not strong:
        return "under_rated"
    return "confirmed"


def _run_pack_gates(
    data: dict, doc: str, registry: dict, *, decimal_comma: bool = False
) -> dict:
    """All deterministic pack gates; returns verdict + feedback text.
    ``decimal_comma``: the whole document's convention, for a window's gate."""
    g = grounding_check(data, doc, decimal_comma=decimal_comma)
    reg = registry_check(data, registry)
    dups = near_duplicate_keys(reg["new_keys"], registry, data)
    problems = []
    if not g["passed"]:
        missing = ", ".join(f"{u['path']}={u['token']}" for u in g["ungrounded"][:8])
        problems.append(
            f"UNGROUNDED VALUES (not stated in the paper — remove or fix): {missing}"
        )
    if reg["type_mismatches"]:
        mm = ", ".join(
            f"{m['key']} (registry: {m['expected']}, yours: {m['actual']})"
            for m in reg["type_mismatches"][:8]
        )
        problems.append(f"TYPE MISMATCHES vs registry: {mm}")
    copied = placeholder_leaves(data)
    if copied:
        problems.append(
            "MASKED EXAMPLE COPIED (the registry's x placeholders show a key's "
            f"shape, not a value — remove): {', '.join(copied[:8])}"
        )
    return {
        "passed": g["passed"] and not reg["type_mismatches"] and not copied,
        "feedback": "\n".join(problems),
        "grounding": g,
        "registry": reg,
        "near_dups": dups,
    }


async def action_curate_pack_data(step_input):
    """Turn 2: pack the paper's raw data; deterministic gates; one retry.

    Attempt 1 runs in the live session (paper + review in context).
    A gate failure retries ONCE by forking a fresh session from the
    post-review snapshot with the gate findings as feedback — clean
    context, no failed-attempt contamination. Second failure books
    pack_failed (flagged, never silently included).
    """
    from agent.llm_json import parse_llm_json
    from agent.models import StepOutput

    effects = step_input.effects
    state = dict(step_input.context.get("curate_state") or {})
    paper_key = str(state.get("paper_key") or "")
    session_id = str(state.get("session_id") or "")
    if not effects or not paper_key or not session_id:
        state["pack"] = {"status": "pack_failed", "reason": "no session/paper"}
        return StepOutput(
            result={"gate_passed": False},
            observations="Pack skipped — no session state",
            context_updates={"curate_state": state},
        )

    doc = await _build_doc_for(effects, paper_key)
    registry = await _load_registry(effects)
    pack_prompt = await _render_prompt(
        "curator/pack_data",
        {"key_registry_block": format_key_registry(registry), "gate_feedback": ""},
    )

    async def _attempt(sid: str, prompt: str) -> tuple[dict | None, str]:
        result = await effects.session_inference(
            sid,
            prompt,
            config_overrides=_turn_config(8192, _PACK_EFFORT),
        )
        data = parse_llm_json(result.text or "")
        return (data if isinstance(data, dict) and data else None), (result.text or "")

    attempts = 0
    try:
        attempts = 1
        data, _raw = await _attempt(session_id, pack_prompt)
        gates = (
            _run_pack_gates(data, doc, registry)
            if data is not None
            else {"passed": False, "feedback": "output was not a JSON object"}
        )

        if not gates["passed"]:
            # Retry once from the post-review snapshot: clean context +
            # explicit gate findings. End the contaminated session first.
            attempts = 2
            await effects.end_inference_session(session_id)
            retry_sid = await effects.start_inference_session(
                config={"ttl_seconds": CURATE_SESSION_TTL},
                from_snapshot=_snapshot_key(paper_key),
            )
            state["session_id"] = retry_sid
            retry_prompt = await _render_prompt(
                "curator/pack_data",
                {
                    "key_registry_block": format_key_registry(registry),
                    "gate_feedback": gates["feedback"],
                },
            )
            data, _raw = await _attempt(retry_sid, retry_prompt)
            gates = (
                _run_pack_gates(data, doc, registry)
                if data is not None
                else {"passed": False, "feedback": "output was not a JSON object"}
            )

        if not gates["passed"]:
            state["pack"] = {
                "status": "pack_failed",
                "reason": f"gates failed twice: {gates['feedback'][:300]}",
                "attempts": attempts,
                "quality": {
                    "grounding_rate": gates.get("grounding", {}).get("grounding_rate"),
                    "parse_attempts": attempts,
                },
            }
            return StepOutput(
                result={"gate_passed": False},
                observations=f"Pack gates failed twice for {paper_key}",
                context_updates={"curate_state": state},
            )

        state["pack"] = {
            "status": "packed",
            "data": data,
            "attempts": attempts,
            "quality": {
                "grounding_rate": gates["grounding"]["grounding_rate"],
                "numeric_leaves": gates["grounding"]["numeric_leaves"],
                "ungrounded": gates["grounding"]["ungrounded"],
                "new_keys": len(gates["registry"]["new_keys"]),
                "reused_keys": len(gates["registry"]["reused_keys"]),
                "near_duplicate_flags": gates["near_dups"],
                "parse_attempts": attempts,
                "snapshot_rebuild": not state.get("snapshot", {}).get("resident", True),
                **ambiguity_fields({}, gates["grounding"].get("ambiguous")),
            },
        }
        return StepOutput(
            result={"gate_passed": True},
            observations=(
                f"Packed {paper_key}: {len(data)} keys, grounding "
                f"{gates['grounding']['grounding_rate']:.2f} "
                f"(attempt {attempts})"
            ),
            context_updates={"curate_state": state},
        )
    except Exception as e:  # noqa: BLE001 — book the failure, never hang the sweep
        logger.exception("curate pack failed for %s", paper_key)
        state["pack"] = {
            "status": "pack_failed",
            "reason": f"error: {type(e).__name__}: {e}"[:200],
            "attempts": attempts,
        }
        return StepOutput(
            result={"gate_passed": False},
            observations=f"Pack errored for {paper_key}: {type(e).__name__}",
            context_updates={"curate_state": state},
        )


async def action_curate_book_result(step_input):
    """Book the paper's outcome; ALWAYS ends the session + purges the snapshot.

    The single exit step of curate_paper — every path (accepted+packed,
    denied, review_failed, pack_failed) flows through here, so the
    semi-permanent snapshot's explicit release is structural, not
    best-effort. Accepted+packed papers get their dataset envelope
    written and the key registry updated; every outcome lands in the
    databank record with reasons.
    """
    from datetime import datetime, timezone

    from agent.actions.scholarly_actions import append_records, read_databank
    from agent.models import StepOutput

    effects = step_input.effects
    state = dict(step_input.context.get("curate_state") or {})
    paper_key = str(state.get("paper_key") or "")
    session_id = str(state.get("session_id") or "")
    review = dict(state.get("review") or {})
    pack = dict(state.get("pack") or {})
    # Resolved once — both the envelope and curation_method record it, and
    # re-reading the sidecar per field would be two chances to disagree.
    figtext_model = await _figtext_model(effects, paper_key)

    # Structural cleanup FIRST — even a booking error must not leak the
    # pinned instance or the snapshot's context budget.
    if effects and session_id:
        try:
            await effects.end_inference_session(session_id)
        except Exception:  # noqa: BLE001
            logger.warning("end_session failed for %s", session_id)
    if effects and paper_key:
        try:
            await effects.purge_inference_snapshot(_snapshot_key(paper_key))
        except Exception:  # noqa: BLE001
            logger.warning("snapshot purge failed for %s", paper_key)

    if not effects or not paper_key:
        return StepOutput(
            result={"status": "failed"},
            observations="Nothing to book",
            context_updates={
                "directive_report": {
                    "flow": "curate_paper",
                    "status": "failed",
                    "summary": "Booking with no paper/effects",
                }
            },
        )

    databank = await read_databank(effects)
    rec = dict(databank.get(paper_key) or {"paper_key": paper_key})
    rec["review_status"] = review.get("status") or "review_failed"
    if state.get("table_triage_status"):
        rec["table_triage_status"] = state["table_triage_status"]
    # Which compression rung the reviewed doc was built at ("raw" for
    # the untouched form) — provenance for the serializer and for any
    # later audit of compressed-doc verdicts.
    rec["review_doc_form"] = _DOC_FORMS.pop(paper_key, "") or rec.get(
        "review_doc_form", ""
    )
    # Which text the PACK was cut from -- "raw" on the normal path since
    # 2026-09-06, "raw-oversize" for accepted papers beyond every seat. Kept
    # beside review_doc_form because the two no longer describe one doc.
    rec["pack_doc_form"] = str(state.get("pack_doc_form") or "") or rec.get(
        "pack_doc_form", ""
    )
    rec["review_summary"] = review.get("summary") or ""
    rec["review_issues"] = review.get("issues") or []
    rec["deny_category"] = review.get("deny_category") or ""
    rec["review_document_form"] = review.get("document_form") or ""
    # Charter mode: which charter accepted (or every charter's reason for a
    # denial), the order tried, the discovery charter and the file version.
    if review.get("charter_review"):
        rec["charter_review"] = review["charter_review"]
    rec["tag_review_agreement"] = tag_review_agreement(rec)
    # A DENIAL CLEARS ANY PACK. Live 2026-08-20: two borderline papers
    # were accepted+packed, then re-reviewed ~2 min later by a round that
    # had loaded the databank before the first booking landed; the flip
    # to denied carried the stale pack_status along and two denied
    # papers sat "packed" for two days — headed straight for the
    # training corpus. Whatever the verdict race, a record that says
    # denied must never simultaneously say packed.
    if rec["review_status"] == "denied" and rec.get("pack_status"):
        ds = rec.get("dataset_path") or ""
        rec["pack_status"] = ""
        rec["dataset_path"] = ""
        rec["pack_quality"] = None
        if ds:
            try:
                dp = os.path.join(str(getattr(effects, "working_directory", "")), ds)
                if os.path.isfile(dp):
                    os.remove(dp)
            except OSError:
                logger.warning("could not remove stale pack artifact %s", ds)

    outcome = rec["review_status"]
    if rec["review_status"] == "accepted":
        if pack.get("status") == "packed":
            data = pack.get("data") or {}
            envelope = {
                "paper_key": paper_key,
                "title": rec.get("title", ""),
                "doi": rec.get("doi", ""),
                "arxiv_id": rec.get("arxiv_id", ""),
                **envelope_identity(rec),
                "license": rec.get("license", "") or "unknown",
                "year": rec.get("year", 0),
                "review": {
                    "status": "accepted",
                    "summary": rec["review_summary"],
                },
                "data": data,
                "provenance": {
                    "model": _provenance_model(effects),
                    "figtext_model": figtext_model,
                    "packed_at": datetime.now(timezone.utc).isoformat(),
                    "md_path": rec.get("md_path", ""),
                },
            }
            problems = required_fields_check(envelope)
            if problems:
                # Envelope problems are catalog-side (missing license
                # etc.), not model failures — book pack_failed with the
                # reasons; the record stays flagged, never silent.
                rec["pack_status"] = "pack_failed"
                rec["failure_reason"] = f"envelope: {'; '.join(problems)}"
                # failure_reason is EXTRACTION-owned: written here (papers side) it never reads back, and
                # all eight pack_failed records carried no reason (2026-10-17). The reason lives in
                # pack_quality, which this side owns.
                rec["pack_quality"] = {**(rec.get("pack_quality") or {}),
                                       "failure": rec["failure_reason"], "model": _provenance_model(effects)}  # fmt: skip
                outcome = "pack_failed (envelope)"
            else:
                dataset_path = f"{DATASET_DIR}/{paper_key}.json"
                await effects.write_file(
                    dataset_path, json.dumps(envelope, indent=1, ensure_ascii=False)
                )
                registry = await _load_registry(effects)
                coinage = await fold_pack_into_registry(
                    effects, registry, data, paper_key
                )
                rec["pack_status"] = "packed"
                rec["dataset_path"] = dataset_path
                rec["pack_quality"] = {**(pack.get("quality") or {}), **coinage}
                rec["failure_reason"] = ""
                outcome = f"packed ({len(data)} keys)"
        elif pack.get("status") == "needs_repack":
            rec["pack_status"] = "needs_repack"
            outcome = "needs_repack"
        elif pack.get("status") == "awaiting_table_triage":
            # Not a failure: the pack waits for the table_triage lane. An owed
            # repack stays needs_repack; a fresh acceptance stays unpacked.
            rec["pack_status"] = (
                "needs_repack" if rec.get("pack_status") == "needs_repack" else ""
            )
            rec["failure_reason"] = str(pack.get("reason") or "")
            outcome = "accepted; pack awaiting table triage"
        elif pack.get("status") == "awaiting_figtext":
            # Not a failure: reviewed on its text (figure-heavy), the pack
            # waits for the figtext lane. An empty pack_status keeps it owed.
            rec["pack_status"] = (
                "needs_repack" if rec.get("pack_status") == "needs_repack" else ""
            )
            rec["failure_reason"] = str(
                pack.get("reason") or "pack deferred: awaiting figure reads"
            )
            outcome = "accepted; pack awaiting figure reads"
        elif pack.get("status") == "awaiting_translation":
            # Not a failure: the review stands, the pack waits for English text.
            # An EMPTY pack_status is what the translation gate in
            # _curation_pending reads as "not yet packed"; pack_failed here
            # would be terminal and wrong.
            rec["pack_status"] = ""
            rec["failure_reason"] = str(
                pack.get("reason") or "pack deferred: awaiting translation"
            )
            outcome = "accepted; pack awaiting translation"
        else:
            rec["pack_status"] = "pack_failed"
            rec["failure_reason"] = f"pack: {pack.get('reason') or 'no pack state'}"
            # Keep the window diagnostics on a FAILED pack too: which windows
            # passed, which fabricated, at what grounding. Without this the
            # acceptance check for windowed packing could see only successes.
            # The reason rides there too: failure_reason is extraction-owned and
            # never reads back from this side (see the envelope branch).
            rec["pack_quality"] = {**(pack.get("quality") or {}),
                                   "failure": rec["failure_reason"], "model": _provenance_model(effects)}  # fmt: skip
            outcome = "pack_failed"
    method = f"{_provenance_model(effects)}+{figtext_model}"
    # THE RULING STAYS ON RECORD (2026-10-09). A booking of an operator or
    # preapproved acceptance (pack-only: the verdict is carried, no model
    # reviewed it) APPENDS the models to the ruling's head instead of
    # replacing it -- the overwrite turned every packed operator accept into
    # "muse-glimmer-30b-cuda+muse-glimmer-30b", so the provenance said a model
    # reviewed it and _operator_accepted no longer held (a repack could then
    # re-review a ruling). Only the head is kept, so repacks never stack.
    head = str(rec.get("curation_method") or "").split("+")[0]
    if rec["review_status"] == "accepted" and (
        head.startswith("operator") or head.endswith("_preapproved")
    ):
        method = f"{head}+{method}"
    rec["curation_method"] = method
    await append_records(effects, [rec])

    summary = f"Curated {paper_key}: {outcome}"
    return StepOutput(
        result={"status": "success", "outcome": outcome},
        observations=summary,
        context_updates={
            "directive_report": {
                "flow": "curate_paper",
                "status": "success",
                "summary": summary,
            }
        },
    )


# ── Actions: gate + corpus build ──────────────────────────────────────


async def action_check_curation_complete(step_input):
    """Gate: every extracted record terminal for BOTH curation passes."""
    from agent.actions.scholarly_actions import read_databank
    from agent.models import StepOutput

    effects = step_input.effects
    if not effects:
        return StepOutput(result={"gate_passed": False}, observations="No effects")
    databank = await read_databank(effects)
    pending = sorted(
        k
        for k, r in databank.items()
        if _fig_pending(r) or _curation_pending(r) or _pack_waiting(r)
    )
    if pending:
        return StepOutput(
            result={"gate_passed": False, "pending": len(pending)},
            observations=f"Curation gate: {len(pending)} paper(s) still pending",
            context_updates={"pending_curation": pending[:50]},
        )
    return StepOutput(
        result={"gate_passed": True},
        observations="Curation gate: every extracted paper terminal",
    )


async def action_build_corpus_dataset(step_input):
    """Deterministic merge of accepted dataset envelopes → corpus.json.

    The v3 stage's single input artifact: every packed paper's envelope
    plus the final key registry, with a per-key consistency re-check
    (a registry that disagrees with the envelopes it admitted is a
    booking bug and must fail the gate loudly).
    """
    from datetime import datetime, timezone

    from agent.actions.scholarly_actions import read_databank
    from agent.models import StepOutput

    effects = step_input.effects
    if not effects:
        return StepOutput(result={"built": False}, observations="No effects")
    databank = await read_databank(effects)
    registry = await _load_registry(effects)

    papers, inconsistencies = [], []
    for key, rec in sorted(databank.items()):
        if rec.get("pack_status") != "packed" or not rec.get("dataset_path"):
            continue
        # one copy per work: its keeper carries it (agent/duplicates.py)
        if rec.get("duplicate_of"):
            continue
        fc = await effects.read_file(rec["dataset_path"])
        if not getattr(fc, "exists", False):
            inconsistencies.append(f"{key}: dataset file missing")
            continue
        try:
            envelope = json.loads(fc.content)
        except json.JSONDecodeError:
            inconsistencies.append(f"{key}: dataset file unparseable")
            continue
        check = registry_check(envelope.get("data") or {}, registry)
        for mm in check["type_mismatches"]:
            inconsistencies.append(f"{key}: {mm['key']} type drift")
        papers.append(envelope)

    if inconsistencies:
        return StepOutput(
            result={"built": False, "inconsistencies": len(inconsistencies)},
            observations=("Corpus build blocked: " + "; ".join(inconsistencies[:5])),
        )

    corpus = {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "papers": papers,
        "key_registry": registry,
        "counts": {
            "packed": len(papers),
            "denied": sum(
                1 for r in databank.values() if r.get("review_status") == "denied"
            ),
            "failed": sum(
                1
                for r in databank.values()
                if r.get("review_status") == "review_failed"
                or r.get("pack_status") == "pack_failed"
            ),
        },
    }
    await effects.write_file(
        f"{DATASET_DIR}/corpus.json", json.dumps(corpus, indent=1, ensure_ascii=False)
    )
    return StepOutput(
        result={"built": True, "papers": len(papers)},
        observations=(
            f"Corpus dataset built: {len(papers)} packed, "
            f"{corpus['counts']['denied']} denied, "
            f"{corpus['counts']['failed']} failed"
        ),
    )


async def action_reopen_curation_goal(step_input):
    """Gate failed — reopen incomplete corpus goals for another sweep."""
    from agent.models import StepOutput

    effects = step_input.effects
    mission = step_input.context.get("mission")
    if not mission or not effects:
        return StepOutput(result={"reopened": False}, observations="No mission")
    reopened = 0
    for g in mission.goals:
        if g.type in ("fig_review", "curate") and g.status == "complete":
            g.status = "incomplete"
            reopened += 1
    if reopened:
        await effects.save_mission(mission)
    return StepOutput(
        result={"reopened": reopened > 0},
        observations=f"Reopened {reopened} curation goal(s) after gate failure",
    )
