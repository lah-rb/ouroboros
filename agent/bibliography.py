"""Where a paper's reference list starts: the one heading definition.

ONE SOURCE OF TRUTH (2026-10-03). Three consumers needed it and had grown
two definitions: the translation gate (strip_reference_section, 2026-08-18)
and the biblio lane's reference-DOI extraction shared a narrow pattern --
bare English/CJK/Korean/Russian headings only -- while the pack windows
(2026-10-03) got a wider one. The narrow one missed numbered and bold
headings ("## 7. References", "**REFERENCES**"), Portuguese "Referências",
Spanish "Bibliografía", French "Références bibliographiques" and "Literature
cited"; five of the eighteen accepted papers booked pack_failed for a failed
translation had in fact translated correctly and were failed on their
reference lists, which the translator reformats (gate 0.80-0.97 -> 0.98-1.00
with the list excluded).

A heading line: optional markdown level, optional numbering (arabic or roman),
optional bold, the name, an optional trailing period or colon.
"""

from __future__ import annotations

import re

BIBLIOGRAPHY_HEADING = re.compile(
    r"^[ \t]*#{1,6}[ \t]*(?:[\dIVX]+[.)]?[ \t]*)?(?:\*\*)?[ \t]*"
    # A translated paper's ORIGINAL-LANGUAGE list, as the translation heads it
    # ("## Chinese References", "## Appendix: Chinese References"): Acta
    # Petrologica Sinica papers print one, and 7 such windows sat in lingering
    # partial packs, each turn spent on a reference list (2026-10-20).
    r"(?:appendix[ \t]*[:.\-–]?[ \t]*)?"
    r"(?:supplementary[ \t]+)?"
    r"(?:(?:chinese|english|japanese|korean|russian|original|foreign)[ \t]+(?:language[ \t]+)?)?"
    r"(?:"
    r"references?(?:[ \t]+and[ \t]+notes|[ \t]+cited)?|notes[ \t]+and[ \t]+references"
    r"|bibliographic(?:al)?[ \t]+references"
    r"|bibliography|bibliographie|literature[ \t]+cited|works[ \t]+cited|cited[ \t]+literature"
    r"|refer[êe]ncias(?:[ \t]+bibliogr[áa]ficas)?|referencias(?:[ \t]+bibliogr[áa]ficas)?"
    r"|r[ée]f[ée]rences(?:[ \t]+bibliographiques)?|bibliograf[íi]a|literatur(?:verzeichnis)?"
    r"|参\s*考\s*文\s*献|引\s*用\s*文\s*献|文\s*献|참\s*고\s*문\s*헌"
    r"|список[ \t]+литературы|литература"
    r"|βιβλιογραφ[ίι]α|αναφορ[έε]ς"  # Greek (a 2021 Athens NDT thesis, 2026-10-07)
    r")[ \t]*(?:\*\*)?[ \t]*[.:]?[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)


_HEADING = re.compile(r"^[ \t]*(#{1,6})[ \t]+\S", re.MULTILINE)

#: A reference ENTRY that the OCR promoted to a heading ("### 1 R. Schlögel",
#: "#### S.A. Predoi et al", "### Ayres, L.D", "#### http://..."): a citation
#: number, then initials and a surname or a surname and initials, "et al." or a
#: link. Such a heading continues the list it sits in.
_ENTRY_HEADING = re.compile(
    r"^[ \t]*#{1,6}[ \t]*(?:\*\*)?[ \t]*(?:"
    r"(?:\[\d{1,4}\]|\(\d{1,4}\)|\d{1,4}[.)]?[ \t]+)?(?:[A-Z]\.[ \t-]*){1,3}[A-Z][\w'’-]+"
    r"[ \t]*(?:,|\(|$|(?:and|und|y|et|&)[ \t]+[A-Z]\.)"
    r"|(?:\[\d{1,4}\]|\(\d{1,4}\)|\d{1,4}[.)])?[ \t]*[A-Z][\w'’-]+,[ \t]*(?:[A-Z]\.[ \t-]*){1,3}"
    r")|\bet[ \t]+al\b|https?://|doi\.org/|\b10\.\d{4,9}/",
    re.MULTILINE,
)

#: An alphabetical divider inside a reference list ("## A", "### B", "## A–C"):
#: part of the list, not the end of it (a scandium thesis's list, 2026-10-16).
_LETTER_HEADING = re.compile(
    r"^[ \t]*#{1,6}[ \t]*(?:\*\*)?[ \t]*[A-ZÀ-ÖØ-Þ](?:[ \t]*[-–—][ \t]*[A-ZÀ-ÖØ-Þ])?"
    r"[ \t]*(?:\*\*)?[ \t]*$"
)


def _line(md: str, at: int) -> str:
    end = md.find("\n", at)
    return md[at : end if end >= 0 else len(md)]


def bibliography_spans(md: str) -> list[tuple[int, int]]:
    """Every reference-list SECTION: from its heading to the next heading of
    the same or a higher level, or to the next LOWER-level heading that is not
    itself part of the list (or the end).

    Not "everything after the first heading": a report's annexes and a
    thesis's later chapters follow their reference lists, and cutting there
    blinded the translation gate to data lost in an annex (SPECTRHABENT,
    2026-10-03: a quarter of its data numbers lost, scored 0.997).

    Nor "to the next heading of the same level" alone (2026-10-15): the OCR's
    heading levels are not a hierarchy, so an annex under "### ANNEXE 1", or a
    thesis's next chapter whose top heading a chapter cut replaced by a marker,
    sat INSIDE the "## References" span -- 262 corpus spans held a lower-level
    heading, 237 of them content (appendices, "4.0 RESULTS AND DISCUSSION"),
    ~6.9 M chars that the chapter cut DELETED as references (a CIGSn thesis lost
    its Chapter 4 results), the translation treated as reference chunks and the
    gates never measured. A lower-level heading now ends the list unless it is
    a bibliography heading, a reference entry promoted to one
    (`_ENTRY_HEADING`) or an alphabetical divider (`_LETTER_HEADING`)."""
    md = md or ""
    heads = [(m.start(), len(m.group(1))) for m in _HEADING.finditer(md)]
    spans = []
    for m in BIBLIOGRAPHY_HEADING.finditer(md):
        level = len(re.match(r"[ \t]*(#{1,6})", m.group(0)).group(1))
        end = len(md)
        for at, lv in heads:
            if at <= m.start():
                continue
            line = _line(md, at)
            if _LETTER_HEADING.match(line):  # at any level: OCR levels are no hierarchy
                continue
            if lv <= level:
                end = at
                break
            if not (BIBLIOGRAPHY_HEADING.match(line) or _ENTRY_HEADING.search(line)):
                end = at
                break
        spans.append((m.start(), end))
    return spans


def bibliography_start(md: str) -> int:
    """Offset of the first reference-list heading, or -1 when there is none."""
    spans = bibliography_spans(md)
    return spans[0][0] if spans else -1


def strip_bibliography(md: str) -> str:
    """The text without its reference-list sections; the whole text when no
    heading matches (over-stripping would blind a gate for real)."""
    out, pos = [], 0
    for start, end in bibliography_spans(md):
        out.append(md[pos:start])
        pos = end
    out.append((md or "")[pos:])
    return "".join(out)
