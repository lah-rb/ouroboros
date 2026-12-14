"""Is the document a record holds the work the record names? (operator, 2026-10-10)

WHY. Acquisition can hand a record the wrong document: a repository or landing page that serves a different
item, or a COLLECTION (a meeting programme, a newsletter, an abstract book) that lists the paper among many.
2026-10-10 alone turned up about ten: a hard-carbon anode paper filed as a protein-adhesive review, a battery
perspective filed as a ChemCam calibration paper, four ISIJ meeting programmes, a newsletter holding three
records. A wrong document is an ACQUISITION failure, not a judgement of the paper: it trains packs under the
wrong identity, hides the real paper behind a denial, and spends review compute on the wrong text.

THREE LAYERS (operator design, 2026-10-10):
  1. `check` here, when a document's markdown is first booked (the OCR drain): deterministic signals on the
     first pages -- the record's DOI or another DOI, the record's title verbatim (whitespace-, punctuation-,
     case- and accent-blind; digits dropped for line-numbered manuscripts), title-word coverage, the first
     authors' surnames, and the titles of OTHER records (a collection lists many). It routes only the clear
     cases; everything ambiguous is "unclear" and goes on to curation.
  2. The charter data review (prompts/curator/review_data) is shown the record and names the document's
     identity; a different work or a collection is routed the same way, unless this layer's own signals (the
     record's DOI or title verbatim) say it matches.
  3. dev/identity_audit.py: this check over every stored document, agents confirming before repairs.
ROUTING (`wrong_document_rows`, `quarantine`): the document and everything derived from it move to
<corpus>/quarantine/identity/<key>/<stamp>/; the extraction side says `wrong_document` (no lane takes it);
the papers side goes back to `oa_unresolved` with the source recorded in `identity_bad_sources`, which every
fetch path skips, so recovery, the browser or the operator list fetches it again. A document that is another
record's paper (`salvage_target`) is handed to that record when it lacks one.

The text helpers and TitleIndex moved here from the manual intake (now tools/manual_intake.py), which imports
them back: one matcher for the operator's intake and the pipeline.
"""

from __future__ import annotations

import collections
import glob
import html
import json
import re
import shutil
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

from agent import duplicates
from agent.databank import MARKDOWN_DIR, NO_FETCH_FAILURE, USABLE_EXTRACTION

EN_WORDS = frozenset(
    "the of and in for on with by from to an using study analysis its at as into via between based "
    "new case during under".split()
)
OTHER_WORDS = frozenset(
    "de la le les des du et en el los las del y una der die das und von im mit zur zum für auf dem den "
    "ein eine di il della per do da dos em na no com uma sur par au aux".split()
)
STOP = EN_WORDS | OTHER_WORDS
DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"'<>]+", re.IGNORECASE)
#: papers-side fields derived from the held document; cleared when it is replaced
DOC_DERIVED_FIELDS = (
    "review_status", "review_doc_form", "review_summary", "review_issues", "deny_category",
    "tag_review_agreement", "curation_method", "review_document_form", "pack_doc_form", "pack_status",
    "dataset_path", "pack_quality", "figtext_status", "figtext_path", "figtext_progress",
    "curate_min_seat_tokens", "charter_review",
)  # fmt: skip
#: How much of a document is its title pages (about three markdown pages).
HEAD_CHARS = 8000
#: Verdicts. Only WRONG_DOCUMENT and COLLECTION are routed.
MATCH, WRONG_DOCUMENT, COLLECTION, UNCLEAR = (
    "match",
    "wrong_document",
    "collection",
    "unclear",
)
ROUTED = (WRONG_DOCUMENT, COLLECTION)
#: Flagged for the review (layer 2) to decide; never routed by this layer alone.
SUSPECT = "suspect"
#: A body this long is a thesis or a book: its title pages are not where this check can look.
LONG_DOC_CHARS = 200_000
_SI_HEADING = re.compile(
    r"supplement|supporting information|electronic supplementary|^s\d+\b|^table s\d",
    re.I,
)


# ── text ─────────────────────────────────────────────────────────────


def clean_title(t: str) -> str:
    t = html.unescape(re.sub(r"<[^>]+>", "", t or ""))
    return re.sub(r"\s+", " ", t).strip().rstrip(".")


def compact(s: str) -> str:
    """Case-, whitespace-, punctuation- and accent-blind form (NFKC folds
    ligatures; accents fold because title pages print capitals without them:
    "COPOLYMERES ANTIBACTERIENS" for a record's "copolymères antibactériens",
    2026-10-03)."""
    s = unicodedata.normalize("NFKC", s or "").lower().replace("-\n", "")
    s = "".join(
        c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)
    )
    return re.sub(r"[\W_]+", "", s)


def tokens(s: str) -> set[str]:
    s = unicodedata.normalize("NFKC", s or "").lower()
    return {w for w in re.findall(r"\w+", s) if len(w) >= 3 and w not in STOP}


def dois_in(text: str) -> set[str]:
    """The DOIs written in `text`, normalized (duplicates.normalized_doi) after
    the closing punctuation a sentence or a bracket leaves on them."""
    return {
        duplicates.normalized_doi(d.rstrip(".,;:)]}"))
        for d in DOI_RE.findall(text or "")
    }


def latin_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 1.0
    return sum(1 for c in letters if ord(c) < 0x250) / len(letters)


class TitleIndex:
    """Every databank record by DOI and by compacted title."""

    def __init__(self, papers: dict[str, dict]):
        self.by_doi: dict[str, list[str]] = collections.defaultdict(list)
        self.titles: list[tuple[str, str, set[str]]] = []
        for k, r in papers.items():
            d = duplicates.normalized_doi(r.get("doi"))
            if d:
                self.by_doi[d].append(k)
            t = clean_title(r.get("title") or "")
            if len(compact(t)) >= 12:
                self.titles.append((k, compact(t), tokens(t)))

    def candidates(self, text: str) -> list[dict]:
        ctext, ttoks = compact(text), tokens(text)
        doi_keys = {k for d in dois_in(text) for k in self.by_doi.get(d, ())}
        out = []
        for k, ct, toks in self.titles:
            doi_hit = k in doi_keys
            contained = ct in ctext
            if contained:
                score = 1.0
            elif len(toks) >= 4 or doi_hit:
                # Word coverage is weaker evidence than the title verbatim: a paper on the same
                # topic can carry every word of a short generic title. Capped below 1.0 so it
                # never passes for a verbatim match (2026-09-25: "Pigments and Mixtures
                # Identification by Visible Reflectance Spectroscopy" matched a Rembrandt paper).
                score = min(0.99, len(toks & ttoks) / max(1, len(toks)))
            else:
                continue
            if (
                (contained and len(ct) >= 20)
                or (score >= 0.85 and len(toks) >= 4)
                or (doi_hit and score >= 0.5)
            ):
                out.append(
                    {
                        "key": k,
                        "score": round(score, 3),
                        "doi_hit": doi_hit,
                        "tlen": len(ct),
                        "contained": contained,
                    }
                )
        out.sort(key=lambda c: (c["doi_hit"], c["score"], c["tlen"]), reverse=True)
        return out

    def contained_others(self, ctext: str, key: str, min_len: int = 25) -> list[str]:
        """OTHER records whose title (at least `min_len` compacted chars) is verbatim in `ctext`."""
        return [
            k
            for k, ct, _ in self.titles
            if k != key and len(ct) >= min_len and ct in ctext
        ]


# ── the check (layer 1) ──────────────────────────────────────────────


def surnames(authors, n: int = 3) -> list[str]:
    """Lower-case surnames of the first `n` authors, Latin script only ('Smith, J.' or 'J. Smith'; a
    romanised CJK entry like 'Jiawei 佳伟 CHANG 常' gives 'chang')."""
    out = []
    for a in (authors or [])[:n]:
        name = str(a.get("name") if isinstance(a, dict) else a or "")
        if "," in name:
            cand = name.split(",")[0]
        else:
            latin = [
                w
                for w in re.findall(r"[^\W\d_]+", name)
                if latin_ratio(w) == 1.0 and len(w) >= 2
            ]
            cand = latin[-1] if latin else ""
        cand = compact(cand)
        if len(cand) >= 2:
            out.append(cand)
    return out


def observed_title(text: str) -> str:
    """The document's own heading: its first markdown heading, else its first substantial line."""
    head = (text or "")[:HEAD_CHARS]
    for line in head.splitlines():
        s = line.strip().lstrip("#").strip()
        if line.lstrip().startswith("#") and len(s) >= 8:
            return s[:200]
    for line in head.splitlines():
        s = line.strip()
        if len(s) >= 20 and not s.startswith(("<", "!", "|")):
            return s[:200]
    return ""


def check(
    rec: dict,
    text: str,
    *,
    index: TitleIndex | None = None,
    en_text: str = "",
    body: str = "",
) -> dict:
    """{verdict, signals, observed_title, other_titles}: does `text` (the stored document's markdown, at least its
    title pages; `en_text`, its English translation when one exists; `body`, the whole document when the caller
    has it) carry the work `rec` names? Pure."""
    head = (text or "")[:HEAD_CHARS] + "\n" + (en_text or "")[:HEAD_CHARS]
    c = compact(head)
    c_bare = re.sub(r"\d+", "", c)
    title = clean_title(rec.get("title") or "")
    ct = compact(title)
    ct_bare = re.sub(r"\d+", "", ct)
    tt = tokens(title)
    doi = duplicates.normalized_doi(rec.get("doi"))
    found = dois_in(head)
    doi_sig = "own" if doi and doi in found else ("other" if found - {doi} else "none")
    verbatim = len(ct) >= 12 and (ct in c or (len(ct_bare) >= 12 and ct_bare in c_bare))
    coverage = round(len(tt & tokens(head)) / len(tt), 3) if tt else 0.0
    words = set(re.findall(r"[^\W\d_]+", unicodedata.normalize("NFKC", head).lower()))
    names = surnames(rec.get("authors"))
    authors_found = sum(1 for s in names if s in words)
    others = index.contained_others(c, str(rec.get("paper_key") or "")) if index else []
    # A Latin record title over a document in (or partly in) another script: a Chinese copy of an English-
    # titled paper carries its English abstract and reads "mostly Latin" (2026-10-10, EPMA of beryllium).
    script_gap = (
        latin_ratio(title) >= 0.5
        and latin_ratio((text or "")[:HEAD_CHARS]) < 0.8
        and not en_text
    )
    in_body = bool(body) and len(ct) >= 20 and ct in compact(body)
    long_doc = len(body) > LONG_DOC_CHARS
    signals = {
        "doi": doi_sig,
        "title_verbatim": verbatim,
        "title_coverage": coverage,
        "title_words": len(tt),
        "authors_found": authors_found,
        "authors_checked": len(names),
        "other_titles": len(others),
        "script_gap": script_gap,
        "title_in_body": in_body,
        "long_doc": long_doc,
    }
    signals["head_chars"] = len(c)
    signals["si_heading"] = bool(_SI_HEADING.search(observed_title(text)))
    strong = (
        doi_sig == "own"
        or verbatim
        or (coverage >= 0.8 and authors_found >= 1)
        or (coverage >= 0.9 and len(tt) >= 6)
    )
    if rec.get("record_kind") == "supplement" or "__supp" in str(
        rec.get("paper_key") or ""
    ):
        verdict = UNCLEAR  # a supplement holds its supplementary file by design
    elif strong:
        # Its own title AND other records' titles, title verbatim only: a programme listing the paper, or a
        # thesis listing its own publications. Not decidable from text: the review reads it (layer 2).
        thin = doi_sig != "own" and not (coverage >= 0.8 and authors_found >= 1)
        verdict = UNCLEAR if (len(others) >= 2 and thin) else MATCH
    elif len(c) < 500 or signals["si_heading"] or script_gap or in_body:
        # empty title pages, a supplementary file, a script the title cannot match, or the title verbatim deeper
        # in (a thesis behind its table of contents, a volume): a reader decides, not this check
        verdict = UNCLEAR
    elif len(tt) < 4 and doi_sig != "other":
        verdict = UNCLEAR  # a short generic title cannot be judged by its words
    elif authors_found == 0 and len(others) >= 3 and coverage < 0.2 and not long_doc:
        verdict = COLLECTION
    elif not long_doc and (
        (
            names
            and authors_found == 0
            and (coverage == 0.0 or (doi_sig == "other" and coverage <= 0.1))
        )
        # no authors to check: only another DOI with no title word convicts
        or (not names and doi_sig == "other" and coverage == 0.0)
    ):
        verdict = WRONG_DOCUMENT
    elif (len(others) >= 2 and coverage < 0.5) or (
        authors_found == 0
        and (coverage < 0.3 or (doi_sig == "other" and coverage < 0.5))
    ):
        # Little of the record on the title pages, but not unmistakably another work: a translated or
        # retitled version, a thesis opening mid-chapter, an abstract book's index. The review reads it
        # (layer 2) and decides; this layer never routes it.
        verdict = SUSPECT
    else:
        verdict = UNCLEAR
    return {"verdict": verdict, "signals": signals, "observed_title": observed_title(text),
            "other_titles": others[:5]}  # fmt: skip


# ── routing ──────────────────────────────────────────────────────────


def derived_paths(root: str | Path, key: str, rec: dict) -> list[Path]:
    """Every stored artifact derived from the document a record holds."""
    root = Path(root)
    db = root / "databank"
    md = root / MARKDOWN_DIR
    paths = [
        root / "pdfs" / f"{key}.pdf", md / f"{key}.md", md / f"{key}.en.md", db / "figures" / key,
        db / "figtext" / f"{key}.json", db / "figdata" / f"{key}.json", db / "_preocr" / f"{key}.png",
        db / "dataset" / f"{key}.json", db / "translations" / f"{key}.parts.jsonl",
        db / "translations" / f"{key}..parts.jsonl",
    ]  # fmt: skip
    # per-key sidecars of the same document (2026-10-15: a jailed duplicate kept its OCR regions, table
    # corrections and chapter-cut provenance until these were listed)
    paths += [db / "table_triage" / f"{key}.json", db / "chapter_cuts" / f"{key}.json"]
    paths += [
        Path(p) for p in sorted(glob.glob(str(md / f"{glob.escape(key)}.part_*.md")))
    ]
    paths += [
        Path(p)
        for p in sorted(
            glob.glob(str(db / "ocr_regions" / f"{glob.escape(key)}.part_*.json"))
        )
    ]
    for field in ("pdf_path", "md_path", "md_en_path", "figtext_path", "dataset_path"):
        v = rec.get(field)
        if v:
            paths.append(root / v)
    seen, out = set(), []
    for p in paths:
        if p.exists() and p not in seen:
            seen.add(p)
            out.append(p)
    return out


def extraction_reset_row(key: str) -> dict:
    return {
        "paper_key": key, "extraction_status": "", "failure_reason": "", "failure_gate": "",
        "md_path": "", "md_en_path": "",
        "figure_count": 0, "extraction_method": "", "extraction_quality": {}, "extract_progress": {},
        "translated": False, "translate_attempts": 0, "translate_epoch": 0,
    }  # fmt: skip


def quarantine_dir(root: str | Path, key: str, kind: str = "identity") -> Path:
    """A new, empty <root>/quarantine/<kind>/<key>/<stamp>/, created so the name is taken. A caller that
    records where the files go before it moves them (agent/duplicates.py's jail) takes it first.
    """
    q = (
        Path(root)
        / "quarantine"
        / kind
        / key
        / datetime.now().strftime("%Y%m%dT%H%M%S")
    )
    if q.exists():  # a second quarantine of the same record within the second
        q = q.with_name(q.name + datetime.now().strftime("%f"))
    q.mkdir(parents=True, exist_ok=True)
    return q


def quarantine(
    root: str | Path,
    key: str,
    rec: dict,
    why: dict,
    keep: tuple[str, ...] = (),
    kind: str = "identity",
    only: list[Path] | None = None,
    into: Path | None = None,
) -> Path | None:
    """MOVE the document and its derived artifacts to <root>/quarantine/<kind>/<key>/<stamp>/ (corpus-relative
    paths kept: figtext/ and figdata/ share file names), with why.json. `keep` names files to COPY instead (a
    PDF salvaged for another record is copied out first); `only` narrows the move to these paths (a jailed
    duplicate never takes a file its keeper points at -- agent/duplicates.py); `into` is a directory
    quarantine_dir gave out (already on record). None when nothing was stored.
    """
    root = Path(root)
    moved = (
        derived_paths(root, key, rec)
        if only is None
        else [p for p in only if p.exists()]
    )
    if not moved:
        return None
    q = into or quarantine_dir(root, key, kind)
    for src in moved:
        dst = q / src.relative_to(root)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
    (q / "why.json").write_text(
        json.dumps({"key": key, **why}, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return q


def wrong_document_rows(
    rec: dict, result: dict, by: str, now: str | None = None
) -> tuple[dict, dict]:
    """(extraction row, papers row) that take a wrong document out of every lane and send the paper back to
    acquisition. Write the extraction row FIRST (the safe side: no lane selects it), move the files, then the
    papers row (the activating side: acquisition fetches again). Full rows: the papers row is the record plus
    the changes (last-row-replaces)."""
    now = now or datetime.now(timezone.utc).isoformat()
    key = str(rec.get("paper_key") or "")
    source = str(rec.get("oa_pdf_url") or "")
    ext = {**extraction_reset_row(key), "extraction_status": WRONG_DOCUMENT,
           "failure_reason": f"identity: the stored document is not this work ({result.get('verdict')}; it reads "
                             f"{result.get('observed_title', '')[:120]!r})"}  # fmt: skip
    bad = list(
        dict.fromkeys(
            [*(rec.get("identity_bad_sources") or []), *([source] if source else [])]
        )
    )
    tried = list(
        dict.fromkeys([*(rec.get("oa_attempted") or []), *([source] if source else [])])
    )
    papers = {**{k: v for k, v in rec.items() if k not in DOC_DERIVED_FIELDS},
              "access_status": "oa_unresolved", "pdf_path": "", "identity_bad_sources": bad,
              "oa_attempted": tried, **NO_FETCH_FAILURE,
              "failure_reason": f"identity: {result.get('verdict')} from {source or 'an unknown source'}",
              "identity": {"verdict": result.get("verdict"), "signals": result.get("signals") or {},
                           "observed_title": result.get("observed_title", ""),
                           "other_titles": result.get("other_titles") or [], "source": source, "by": by,
                           "at": now, "layer": result.get("layer", 1),
                           "review_reading": result.get("review_reading") or {},
                           "prior": {f: rec.get(f) for f in DOC_DERIVED_FIELDS if rec.get(f) not in (None, "", [], {})}}}  # fmt: skip
    return ext, papers


#: The document's own title sits in its first lines; past this, titles are CITED (2026-10-10: salvage on the
#: first pages gave Le Deit 2016's PDF to a Cambridge book its introduction cites).
TITLE_REGION_CHARS = 1200


def salvage_target(index: TitleIndex, text: str, key: str, databank: dict) -> str:
    """Another record whose paper this document IS, when that record holds no usable document of its own; ''
    else. The document's OWN title must be that record's: its title verbatim (20+ compacted chars) or its DOI
    with half its title, in the title region -- and exactly one record may qualify. Never for a collection
    (the caller routes only wrong documents here)."""
    found = []
    for cand in index.candidates((text or "")[:TITLE_REGION_CHARS]):
        k = cand["key"]
        if k == key or not (
            (cand["contained"] and cand["tlen"] >= 20)
            or (cand["doi_hit"] and cand["score"] >= 0.5)
        ):
            continue
        found.append(k)
    if len(set(found)) != 1:
        return ""  # none, or ambiguous: a document is never handed to a guess
    k = found[0]
    r = databank.get(k) or {}
    if r.get("duplicate_of") or r.get("review_status"):
        return ""
    if r.get("pdf_path") and r.get("extraction_status") in USABLE_EXTRACTION:
        return ""
    return k


def salvage_rows(
    target: dict, pdf_rel: str, source: str, from_key: str, now: str | None = None
) -> tuple[dict, dict]:
    """(extraction reset row, papers row) that give `target` the salvaged PDF at `pdf_rel` (copied there
    first): extraction reset (safe), then access_status oa_pdf (activating: the OCR drain takes it).
    """
    now = now or datetime.now(timezone.utc).isoformat()
    key = str(target.get("paper_key") or "")
    papers = {**target, "access_status": "oa_pdf", "pdf_path": pdf_rel, "oa_pdf_url": source or target.get("oa_pdf_url", ""),
              "failure_reason": "", "salvaged_from": {"key": from_key, "source": source, "at": now}}  # fmt: skip
    return extraction_reset_row(key), papers


def read_head(root: str | Path, rel: str) -> str:
    """The first HEAD_CHARS characters of a workspace file ('' when missing)."""
    p = Path(root) / (rel or "")
    if not rel or not p.is_file():
        return ""
    with open(p, encoding="utf-8", errors="replace") as f:
        return f.read(HEAD_CHARS)
