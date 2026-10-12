"""Oversize stage B: slice a long PDF before OCR (operator, 2026-10-12).

WHY. A 300-page thesis OCRs in 15-50 minutes, and the 2026-10-11 oversize review kept about half of each
document's pages (5,593 of 11,646). Cutting AFTER OCR (tools/chapter_cut.py) saves the curator and the
translator but not the OCR. Slicing before OCR saves all three -- if a model can choose the pages from the
raw PDF text layer, which the OCR-to-markdown stage has not cleaned yet. The bench (dev/bench_pdf_slice.py,
46 documents) says it can: one boss-model call over a PAGE MAP keeps 88% of the reviewers' content on firm
cuts, and the SAME planner reading the clean markdown does no better (88%), so the text layer is not the
barrier. Padding kept ranges by 4 pages lifts that to 93% and still OCRs only 56% of the pages.

WHEN (decided at OCR claim time, after stage A's verdict -- long_doc_screen.screen_claimed):
  * a confident on-topic single work (FIT yes, CONFIDENCE high)  -> slice to the corpus-worthy pages
  * a collection holding the record's work (RECORD item)           -> slice to that work alone
  * anything less certain is OCR'd WHOLE: borderline documents are where a slice loses most (58%), and
    the post-OCR chapter cut still has them afterwards.
A plan that would keep more than 85% of the pages, or whose verdict is not "cut", is booked but not applied.
Kept ranges are padded PAD pages both ways; a single work also keeps its first FRONT_PAGES pages, and an
article is padded one page ahead only, so the copy opens on the record's own title page (the identity checks
read the opening).

WHAT A SLICE CHANGES. The extraction drain OCRs only the plan's page ranges (keep and dataset), skipping the
rest at the cursor. On assembly, every omitted span becomes one marker at the head of the next kept page
(no page separator added), and every dataset page becomes a one-line marker page whose text goes to the
dataset staging, so markdown page N is always the Nth OCR'd PDF page (`md_pages`, which table triage reads).
Provenance: databank/pdf_slices/<key>.json.
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)

SLICE_ON = os.environ.get("OUROBOROS_PDF_SLICE", "1") != "0"
PAD = int(os.environ.get("OUROBOROS_PDF_SLICE_PAD", "4"))
FRONT_PAGES = 3  # a single work's title page and abstract, always kept (the identity layers read them)
ARTICLE_PAD_BEFORE = 1
DAILY_CAP = int(os.environ.get("OUROBOROS_PDF_SLICE_DAILY_CAP", "100"))
MAX_KEEP_SHARE = 0.85
PURPOSE = "pdf_slice"
JUDGE = "boss-sonnet (pre-OCR slice)"
PAGE_SEP = "\n\n---\n\n"
PROVENANCE_DIR = "databank/pdf_slices"

_HEAD = re.compile(
    r"^(?:(?:chapter|chapitre|kapitel|cap[ií]tulo|capitolo|part|partie|teil|appendix|annexe?|anhang|ap[ée]ndice|"
    r"references|r[ée]f[ée]rences|bibliograph\w*|literatur\w*|introduction|einleitung|conclusions?|"
    r"schlussfolgerung\w*|abstract|r[ée]sum[ée]|zusammenfassung|resumen|summary|acknowledg\w*|remerciements|"
    r"danksagung|agradecimientos|contents|table des mati[èe]res|inhaltsverzeichnis|[ií]ndice)\b"
    r"|\d{1,2}(?:\.\d{1,2}){0,3}\.?\s+\S|[IVX]{1,4}\.\s+\S|第[0-9一二三四五六七八九十]+章)",
    re.I,
)
_TOC = re.compile(
    r"(table of contents|contents|índice|indice|sumario|содержание|оглавление|目次|目\s*次|"
    r"table des matières|sommaire|inhaltsverzeichnis|indice generale|spis treści)",
    re.I,
)


# ── the plan ──────────────────────────────────────────────────────────


def page_map(pdf: str) -> tuple[str, int]:
    """The planner's view of the PDF text layer: the opening pages and the table of contents in full, then
    one line per page -- size, table and figure references, opening text, heading-like lines.
    """
    import pymupdf

    with pymupdf.open(pdf) as doc:
        n = doc.page_count
        rows, front, toc = [], [], ""
        for i in range(n):
            try:
                t = doc[i].get_text()
            except Exception:  # noqa: BLE001 -- one unreadable page is an empty line
                t = ""
            lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
            body = re.sub(r"\s+", " ", t).strip()
            heads = [ln[:90] for ln in lines if 3 <= len(ln) <= 90 and _HEAD.match(ln)][
                :4
            ]
            tables = len(
                re.findall(r"\b(?:table|tableau|tabelle|tabla|tabella)\s*\d", t, re.I)
            )
            figs = len(
                re.findall(
                    r"\b(?:fig(?:ure|\.)?|abb(?:ildung|\.)?|figura)\s*\d", t, re.I
                )
            )
            marks = (
                f"{len(body)}c"
                + (f", {tables} table refs" if tables else "")
                + (f", {figs} fig refs" if figs else "")
            )
            head = " | ".join(heads)
            rows.append(
                f"p{i + 1} [{marks}] {body[:160]}"
                + (f"  || HEADINGS: {head}" if head else "")
            )
            if i < 3:
                front.append(f"--- page {i + 1} ---\n{body[:1500]}")
            if not toc and i < 25 and _TOC.search(body[:400]):
                nxt = (
                    re.sub(r"\s+", " ", doc[i + 1].get_text()).strip()[:3000]
                    if i + 1 < n
                    else ""
                )
                toc = (
                    f"--- page {i + 1} ---\n{body[:3500]}\n--- page {i + 2} ---\n{nxt}"
                )
    parts = ["=== OPENING PAGES ===\n" + "\n".join(front)]
    if toc:
        parts.append("=== TABLE OF CONTENTS ===\n" + toc)
    parts.append("=== PAGE MAP (every page: size, table/figure references, opening text, heading-like lines) ===\n"
                 + "\n".join(rows))  # fmt: skip
    return "\n\n".join(parts), n


SLICE_PROMPT = """You are planning which PAGES of a long document get OCR'd for a training corpus. OCR is expensive (about 10 seconds a page), so pages the corpus will not use should not be OCR'd at all.

The corpus trains small language models to read and interpret measured spectra and diffraction data of minerals, rocks, regolith, pigments and related materials. These are its charters:

<charters>
{charters}
</charters>

It is used in two stages:
- Stage 1, continued pre-training on TEXT: the document's own methods, measurements and their interpretation; concise technique theory; context tied directly to the measured materials. Transfer material (the corpus's techniques on other materials, as the charters define) belongs here.
- Stage 2, recall of facts: DATASET-quality material only -- measured values on named samples, each labelled with quantity and unit -- such as appendices of analyses and tables of measurements.

Cut (do not OCR): front matter (title pages, acknowledgements, lists of figures/tables/abbreviations, the table of contents itself, a second-language abstract when the main one is kept); reference lists; generic introductions and literature reviews that are not technique exposition; history, policy, economics; chapters on subjects outside every charter; another author's work bound into a collection.
{mode_note}
The document is "{title}", {pages} pages. You get its opening pages, its table of contents when one was found, and a PAGE MAP: one line per PDF page with its size in characters, how many table and figure references it holds, its first 160 characters and any heading-like lines. Page numbers are PDF page numbers (1 = the first page of the file), which can differ from the printed page numbers in the table of contents: use the page map's headings to place each chapter.

Decide:
- "verdict": "cut" (some pages are corpus material: keep only those), "deny" (nothing is), "unsure" (cannot tell; then keep generously).
- "keep_pages": the PDF page ranges to OCR for stage 1, as [first, last] pairs, inclusive.
- "dataset_pages": the PDF page ranges to OCR for stage 2 (appendices of measurements, large data tables).
- "notes": one or two sentences on what you kept and why.

A range that starts or ends inside a chapter is fine; when a chapter boundary is uncertain, keep the page on either side. Answer with ONE JSON object and nothing else:
{{"verdict": "...", "keep_pages": [[a, b], ...], "dataset_pages": [[a, b], ...], "notes": "..."}}

<document>
{packet}
</document>"""

_ARTICLE_NOTE = """
THIS DOCUMENT IS A COLLECTION (a journal issue, proceedings or abstract book) and the corpus record names ONE work inside it: "{title}". Keep only that work's pages (its own reference list excepted); every other work in the collection is cut.
"""


def parse_slice(text: str) -> dict | None:
    """{verdict, keep: set, dataset: set, notes} (1-based PDF pages), or None when no JSON object parses."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None

    def pages(v) -> set[int]:
        out: set[int] = set()
        for r in v or []:
            try:
                a, b = int(r[0]), int(r[-1])
            except (TypeError, ValueError, IndexError):
                continue
            out.update(range(min(a, b), max(a, b) + 1))
        return out

    return {"verdict": str(d.get("verdict", "")).strip().lower(), "keep": pages(d.get("keep_pages")),
            "dataset": pages(d.get("dataset_pages")), "notes": str(d.get("notes", ""))[:500]}  # fmt: skip


def padded(pages: set[int], pad: int, n: int, before: int | None = None) -> set[int]:
    """Each page widened by `before` pages ahead (default `pad`) and `pad` pages after, within 1..n."""
    ahead = pad if before is None else before
    out: set[int] = set()
    for p in pages:
        out.update(range(max(1, p - ahead), min(n, p + pad) + 1))
    return {p for p in out if 1 <= p <= n}


def to_ranges(pages: set[int] | list[int]) -> list[list[int]]:
    """Sorted pages -> [[first, last], ...] (1-based, inclusive)."""
    out: list[list[int]] = []
    for p in sorted(set(pages)):
        if out and p == out[-1][1] + 1:
            out[-1][1] = p
        else:
            out.append([p, p])
    return out


def from_ranges(ranges) -> set[int]:
    return {p for a, b in (ranges or []) for p in range(int(a), int(b) + 1)}


def slice_mode(rec: dict, screen: dict | None) -> str:
    """'slice', 'article' or '' (OCR whole) for a stage-A-screened paper."""
    if not SLICE_ON or not screen or rec.get("pdf_slice"):
        return ""
    if (rec.get("extract_progress") or {}).get("parts"):
        return ""  # extraction already under way: a slice now would leave the banked parts inconsistent
    action = screen.get("action")
    if action == "collection_item":
        return "article"
    confident = screen.get("fit") == "yes" and screen.get("confidence") == "high"
    if action == "ocr" and confident and screen.get("kind") != "collection":
        return "slice"
    return ""


async def plan(
    effects: Any, *, pdf_abs: str, title: str, charters: str, mode: str
) -> dict:
    """One escalated slice plan, ready to book as `pdf_slice`: {'ok', 'limited', 'applied', ...}.
    Not ok books nothing; ok but not applied books the plan (the paper is OCR'd whole, and asked once).
    """
    from agent.actions.cloud_escalation import escalate

    packet, n = page_map(pdf_abs)
    prompt = SLICE_PROMPT.format(
        charters=charters, title=title or "(untitled)", pages=n, packet=packet,
        mode_note=_ARTICLE_NOTE.format(title=title or "(untitled)") if mode == "article" else "",
    )  # fmt: skip
    r = await escalate(
        effects, prompt, purpose=PURPOSE, daily_cap=DAILY_CAP, max_tokens=4000
    )
    p = parse_slice(r.text) if r.ok else None
    if not p:
        return {
            "ok": False,
            "limited": r.limited,
            "error": r.error or r.skipped or "no plan parsed",
        }
    # THE HEAD IS THE RECORD'S OWN. Both identity layers read the copy's opening (agent/identity.py; the
    # curator's review), so a slice must not open mid-thesis or on another article: a single work keeps its
    # title pages, and the article of a collection is padded ONE page ahead, not PAD pages into the last.
    keep = padded(
        p["keep"], PAD, n, before=ARTICLE_PAD_BEFORE if mode == "article" else None
    )
    if mode == "slice" and keep:
        keep |= set(range(1, min(FRONT_PAGES, n) + 1))
    data = padded(p["dataset"], PAD, n) - keep
    share = len(keep | data) / n if n else 1.0
    why_not = ""
    if p["verdict"] != "cut":
        why_not = f"planner verdict {p['verdict']!r}: OCR whole"
    elif not p["keep"]:
        why_not = "the plan keeps no page of the work: OCR whole"
    elif share > MAX_KEEP_SHARE:
        why_not = f"the plan keeps {share:.0%} of the pages: OCR whole"
    return {
        "ok": True, "limited": False, "applied": not why_not, "why_not": why_not, "mode": mode,
        "verdict": p["verdict"], "keep": to_ranges(keep), "dataset": to_ranges(data), "pages": n,
        "pages_ocr": len(keep | data), "pad": PAD, "notes": p["notes"], "judge": JUDGE,
        "at": datetime.now(timezone.utc).isoformat(), "seconds": r.seconds,
    }  # fmt: skip


# ── extraction ────────────────────────────────────────────────────────


def applied(rec: dict) -> dict | None:
    s = rec.get("pdf_slice") or {}
    return s if isinstance(s, dict) and s.get("applied") else None


def extract_ranges(rec: dict) -> list[tuple[int, int]] | None:
    """0-based half-open page ranges to OCR (the extractor's --page-range form), or None to OCR all."""
    s = applied(rec)
    if not s:
        return None
    pages = from_ranges(s.get("keep")) | from_ranges(s.get("dataset"))
    return [(a - 1, b) for a, b in to_ranges(pages)]


def next_segment(
    ranges: list[tuple[int, int]], cursor: int, seg: int
) -> tuple[int, int] | None:
    """The next [a, b) to OCR at or after `cursor`, at most `seg` pages and never across a cut."""
    for a, b in ranges:
        if b <= cursor:
            continue
        start = max(a, cursor)
        return start, min(b, start + seg)
    return None


def pages_left(rec: dict, cursor: int) -> int | None:
    """Pages still to OCR on a sliced paper from `cursor` (0-based), or None when it is not sliced."""
    ranges = extract_ranges(rec)
    if ranges is None:
        return None
    return sum(max(0, b - max(a, cursor)) for a, b in ranges)


def assemble(
    working_dir: str, key: str, parts: list[dict], rec: dict, title: str = ""
) -> str:
    """Write the sliced paper's markdown: kept pages in order, one omission marker at the head of the page
    after each cut span, dataset pages staged as one-line marker pages. Returns the markdown.
    """
    s = applied(rec) or {}
    n = int(s.get("pages") or 0)
    data_pages = from_ranges(s.get("dataset"))
    pages_out: list[tuple[int, str]] = []  # (1-based PDF page, text)
    for p in sorted(parts, key=lambda q: int((q.get("range") or [0])[0])):
        a, b = (list(p.get("range") or [0, 0]) + [0, 0])[:2]
        b = (
            min(int(b), n) if n else int(b)
        )  # the last segment reports the range it asked for
        path = os.path.join(working_dir, "databank", p.get("md_path") or "")
        text = (
            open(path, encoding="utf-8", errors="replace").read()
            if os.path.isfile(path)
            else ""
        )
        chunks = text.split(PAGE_SEP)
        want = int(b) - int(a)
        if len(chunks) != want:
            # the OCR did not keep one chunk per page in this part: keep its pages together, attributed to
            # its first page, so the order (not the per-page map) is what survives
            chunks = [text] + [""] * max(0, want - 1) if want > 0 else [text]
        for i, c in enumerate(chunks):
            pages_out.append((int(a) + i + 1, c))
    staged: list[tuple[int, str]] = []
    out_pages: list[str] = []
    md_pages: list[int] = []
    prev = 0
    for pdf_page, text in pages_out:
        head = ""
        if pdf_page > prev + 1:
            head = (f"[Pages {prev + 1}-{pdf_page - 1} of the PDF omitted from this corpus copy: pre-OCR slice, "
                    f"{PROVENANCE_DIR}/{key}.json]\n\n")  # fmt: skip
        if pdf_page in data_pages:
            staged.append((pdf_page, text))
            text = f"[Page {pdf_page} of the PDF moved to the dataset staging]"
        out_pages.append(head + text)
        md_pages.append(pdf_page)
        prev = pdf_page
    if n and prev < n:
        tail = f"\n\n[Pages {prev + 1}-{n} of the PDF omitted from this corpus copy: pre-OCR slice, {PROVENANCE_DIR}/{key}.json]"
        if out_pages:
            out_pages[-1] += tail
    md = PAGE_SEP.join(out_pages)
    md_dir = os.path.join(working_dir, "databank", "markdown")
    os.makedirs(md_dir, exist_ok=True)
    with open(os.path.join(md_dir, f"{key}.md"), "w", encoding="utf-8") as fh:
        fh.write(md)
    if staged:
        _stage(working_dir, key, title, staged, s)
    prov = {**s, "paper_key": key, "md_pages": to_ranges(md_pages), "dataset_pages_staged": len(staged),
            "assembled_at": datetime.now(timezone.utc).isoformat()}  # fmt: skip
    os.makedirs(os.path.join(working_dir, PROVENANCE_DIR), exist_ok=True)
    with open(
        os.path.join(working_dir, PROVENANCE_DIR, f"{key}.json"), "w", encoding="utf-8"
    ) as fh:
        json.dump(prov, fh, indent=1, ensure_ascii=False)
    s["md_pages"] = to_ranges(md_pages)
    return md


def _stage(
    working_dir: str, key: str, title: str, staged: list[tuple[int, str]], s: dict
) -> None:
    """Dataset pages to mineral-refs/_dataset_staging/<key>/ (the chapter_cut layout: a potential dataset,
    in no training build)."""
    root = os.path.join(
        os.path.dirname(os.path.abspath(working_dir)),
        "mineral-refs",
        "_dataset_staging",
        key[:120],
    )
    os.makedirs(root, exist_ok=True)
    for a, b in to_ranges([p for p, _ in staged]):
        text = PAGE_SEP.join(t for p, t in staged if a <= p <= b)
        with open(
            os.path.join(root, f"pages_{a:04d}-{b:04d}.md"), "w", encoding="utf-8"
        ) as fh:
            fh.write(text)
    with open(os.path.join(root, "README.md"), "w", encoding="utf-8") as fh:
        fh.write(
            f"# Potential dataset: {' '.join((title or key).split())}\n\n"
            f"Source: `{key}`, staged {datetime.now(timezone.utc).date()} by agent/actions/pdf_slice.py (a pre-OCR "
            f"slice: these PDF pages were OCR'd for STAGE 2 and left the corpus text, which carries one marker "
            f"page each).\n\n- pages: {to_ranges([p for p, _ in staged])}\n- planner notes: {s.get('notes', '')}\n\n"
            f"STATUS: potential dataset -- not parsed, not validated, not in any training build.\n"
        )


def md_page_map(rec: dict, n_md_pages: int) -> list[int] | None:
    """PDF page (1-based) of each markdown page of a sliced paper, when the markdown still has one page per
    OCR'd PDF page; None otherwise."""
    s = rec.get("pdf_slice") or {}
    pages = sorted(from_ranges(s.get("md_pages"))) if isinstance(s, dict) else []
    return pages if pages and len(pages) == n_md_pages else None
