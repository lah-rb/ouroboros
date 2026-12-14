#!/usr/bin/env python3
"""Operator-browser intake: ranked Scholar fetch lists out, verified documents in.

WHY. The acquisition lanes cannot reach the `oa_unresolved` papers: about half
sit behind publisher bot walls (HTTP 403, or an HTML challenge page) and half
behind dead links. A person in a browser gets through where a crawler must not
(ingest_reading_list.py: this project does not defeat bot management). The
2026-09-24 pilot (dev/manual_intake/scholar_title_pilot.md) recovered 7 of 10 randomly drawn
unresolved papers at ~30 s each, by searching Google Scholar for the exact
title and taking the PDF from its sidebar. This tool makes that a lane. It
never fetches anything: the operator browses, the tool ranks the work and
verifies what comes back.

  export  rank the pool and write a fetch list of --n papers to lists/.
          Ask for more than you mean to do; it's a soft stop (ask 80 for a
          goal of 40).
  ingest  match every PDF / HTML file in the bundle to its record by its FIRST
          PAGE, then book the matches. --through N records items 1..N of the
          list that got no file as misses; misses are not listed again.
          --title (with --doi, --authors, --year, --venue, --aspect, --license,
          --url, --source, --binder) hands over a document no record holds yet
          (an agency report, a thesis): the record is built from that metadata
          and the file must still match it, or be --assign'ed to its key.
  requeue undo a miss so a later list carries the paper again, with the
          reason shown on its item; --partial keeps an incomplete copy.

RANKING (operator ruling 2026-09-24): on-topic first; English first within a
tier; bot-walled before dead links within that. "On-topic" is the curator's
accept rate predicted from what the catalog knows before the text: a logistic
fit, redone on every export over every reviewed paper, of accept on
- the number of "exact" catalog tags,
- the best tag label,
- domain terms in the title and abstract,
- citations from accepted papers.

Measured 2026-09-24: 0/1/2/3+ exact tags → 46/71/90/93 % accepted; 0 → 4+
domain terms → 35 → 80 %. Tiers: high ≥ 0.75, good ≥ 0.60, fair ≥ 0.45, low.
Each item leads with its Scholar exact-title link, because the operator found
Scholar's PDF sidebar faster than publisher landing pages. The DOI link comes
second.

VERIFICATION. A file is matched to a record when its first two pages carry
either the record's whole title, or its DOI plus half its title. The title
check ignores whitespace and punctuation, so line-broken and CJK titles
still match. The longest matching title wins, so "Part VI" never takes Part
VII's PDF. A record outside the list needs its DOI, or a long title (40+
compacted characters), to be matched.

A record that already holds a PDF is re-checked the same way:
- If its PDF matches the record, the new file is a duplicate and is skipped.
- If it doesn't, the record holds a WRONG DOCUMENT and is replaced, but only
  with --replace-mismatched. The old PDF and every derived artifact move to
  <corpus>/manual_intake/quarantine/<key>/<stamp>/, extraction and review are
  reset, and OCR and curation run again.

The motivating case, 2026-09-24: doi_10.1002_jrs.5214 held an 11-page
battery paper. The article runs 11 pages, so the page-extent guard passed it,
and the curator correctly denied the battery text.

WRITES (only with --apply). Every row goes through the agent's own appenders
and is the key's last row plus changes (last-row-replaces). The safe side is
written first (a replacement's reset row before any file moves), the
activating side last.

Papers side:
- access_status oa_pdf + pdf_path. A full-text HTML page instead gets
  oa_html; it is converted here with pandoc (the Word-supplement route) and
  booked to the extraction sidecar as extracted.
- retrieval_method operator_browser, and a manual_intake provenance dict.
- license restricted-asn for academia.edu / ResearchGate copies of works that
  carry no open licence (the licence-gate convention).
- status stays "cataloged" when the tag lane already stamped the record.

Files are COPIED; the bundle is left as it was. The ledger
(<corpus>/manual_intake/ledger.jsonl) keeps every export, hit and miss.

  .venv/bin/python tools/manual_intake.py export --n 80
  .venv/bin/python tools/manual_intake.py ingest --list <corpus>/manual_intake/lists/<list>.md --through 60
  .venv/bin/python tools/manual_intake.py ingest --list ... --through 60 --apply
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import datetime as dt
import html
import json
import math
import os
import re
import shutil
import subprocess
import sys
import unicodedata
import urllib.parse
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from agent.persistence.manager import mission_path  # noqa: E402
from tools.corpus import DEFAULT_CORPUS, OPENALEX_META_DB  # noqa: E402
from tools.fetch_list import item_lines, parse_list  # noqa: E402
from tools.supplement_records import sha256_file  # noqa: E402
from agent.databank import jsonl_rows  # noqa: E402
from agent.duplicates import normalized_doi  # noqa: E402

from agent import identity as _identity  # noqa: E402
from agent.identity import (  # noqa: E402  (one matcher for intake and the pipeline)
    DOC_DERIVED_FIELDS,
    EN_WORDS,
    OTHER_WORDS,
    TitleIndex,
    clean_title,
    compact,
    dois_in,
    extraction_reset_row,
    latin_ratio,
    tokens,
)
from agent.acquisition_routes import (  # noqa: E402
    acquirer,
    browser_exhausted,
    read_browser_log,
)

CORPUS = DEFAULT_CORPUS
DATABANK = CORPUS / "databank"
INTAKE = CORPUS / "manual_intake"
LEDGER = INTAKE / "ledger.jsonl"
#: The fetch lists, beside the ledger whose export rows cite them (corpus-relative).
LISTS = INTAKE / "lists"
BUNDLE = Path(os.path.expanduser("~/Downloads/paper_bundle"))

TIERS = ((0.75, "high"), (0.60, "good"), (0.45, "fair"), (0.0, "low"))
#: Tiers on EXPECTED YIELD = p(accept) x p(fetch) (operator, 2026-10-08).
YIELD_TIERS = ((0.60, "high"), (0.45, "good"), (0.30, "fair"), (0.0, "low"))
DOMAIN_TERMS = re.compile(
    r"raman|laser[- ]induced breakdown|\blibs\b|spectroscop|spectrometr|spectra\b|spectrum|"
    r"x-ray diffraction|\bxrd\b|x-ray fluorescence|\bxrf\b|\bftir\b|infrared|reflectance|mineral|"
    r"crystal|pigment|\bores?\b|\brocks?\b|geolog|meteorit|\bmars\b|lunar|planetary|ceramic|glass|"
    r"luminescen|emission line",
    re.IGNORECASE,
)
ASN_HOSTS = ("academia.edu", "researchgate")
OPEN_LICENCE_PREFIXES = ("cc-", "cc0", "public-domain")


# ── databank reads ─────────────────────────────────────────────────────


def tail_ok(path: Path) -> bool:
    """The file ends in a newline and its last line parses (power-cut check)."""
    with open(path, "rb") as fh:
        fh.seek(0, 2)
        size = fh.tell()
        fh.seek(max(0, size - 262144))
        chunk = fh.read()
    if size and not chunk.endswith(b"\n"):
        return False
    lines = [ln for ln in chunk.split(b"\n") if ln.strip(b"\x00\r ")]
    if not lines:
        return True
    try:
        json.loads(lines[-1])
        return True
    except json.JSONDecodeError:
        return False


def read_ledger() -> list[dict]:
    if not LEDGER.exists():
        return []
    out = []
    for line in open(LEDGER, encoding="utf-8"):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def append_ledger(events: list[dict]) -> None:
    INTAKE.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a", encoding="utf-8") as fh:
        for e in events:
            fh.write(json.dumps(e, ensure_ascii=False) + "\n")


def missed_keys(events: list[dict]) -> set[str]:
    """Keys an export leaves out: a miss stands until a LATER requeue undoes it
    (the ledger is chronological)."""
    out: set[str] = set()
    for e in events:
        if e.get("event") == "miss":
            out.add(e["key"])
        elif e.get("event") == "requeue":
            out.discard(e["key"])
    return out


def requeue_notes(events: list[dict]) -> dict[str, str]:
    """The latest requeue reason per key, shown on the item when it is listed again."""
    return {e["key"]: e.get("why", "") for e in events if e.get("event") == "requeue"}


#: A MANUAL-ROUTE MISS CLOSES THE PAPER (operator ruling 2026-10-09). An operator
#: list asks for an open copy anywhere -- publisher, repository, author page,
#: academia/ResearchGate -- and the operator not finding one is the strongest
#: evidence the pile has that there is none. The paper leaves the open-access
#: pile (access_status `closed`, `closed_by` keeps the list, position and the
#: failure it replaced) and stops counting as open value. A BROWSER-route miss
#: does not close: the fetcher's failure is a challenge page or a transient
#: refusal, and the routes table hands the paper to the operator after
#: BROWSER_ATTEMPTS failures. `requeue` reopens a paper a miss closed.
MISS_CLOSES = "manual_intake_miss"


def miss_closures(
    misses: list[tuple[int, str]],
    papers: dict[str, dict],
    exhausted: set[str],
    batch: str,
    now: str,
    browser_log: list[dict] = (),
) -> list[dict]:
    """Full papers rows closing every missed paper the OPERATOR route owns and
    that is still in the open-access pile (oa_unresolved). A miss the browser
    fetcher made (its log names the paper on this list) is not the operator's,
    whichever route owns the paper now."""
    fetcher_tried = {
        (str(e.get("key")), Path(str(e.get("list") or "")).name) for e in browser_log
    }
    rows = []
    for pos, key in misses:
        rec = papers.get(key)
        if not rec or rec.get("access_status") != "oa_unresolved":
            continue
        if acquirer(rec, exhausted) != "operator":
            continue
        if (key, Path(batch).name) in fetcher_tried:
            continue
        row = dict(rec)
        row["access_status"] = "closed"
        row["failure_reason"] = (
            f"manual intake miss ({batch} #{pos}): the operator found no open copy"
        )
        row["closed_by"] = {
            "by": MISS_CLOSES, "list": batch, "pos": pos, "at": now,
            "was": str(rec.get("failure_reason") or ""),
        }  # fmt: skip
        rows.append(row)
    return rows


def reopen_row(rec: dict) -> dict | None:
    """The papers row putting a paper a manual-route miss closed back in the
    open-access pile, its earlier failure restored; None for any other paper."""
    closed_by = rec.get("closed_by") or {}
    if rec.get("access_status") != "closed" or closed_by.get("by") != MISS_CLOSES:
        return None
    row = dict(rec)
    row["access_status"] = "oa_unresolved"
    row["failure_reason"] = str(closed_by.get("was") or "")
    row["closed_by"] = {}
    return row


# ── text helpers ───────────────────────────────────────────────────────


def is_english(rec: dict) -> bool:
    lang = str(rec.get("language") or "").lower()
    if lang:
        return lang.startswith("en")
    text = f"{rec.get('title') or ''} {(rec.get('abstract') or '')[:400]}"
    if latin_ratio(text) < 0.5:
        return False
    words = re.findall(r"[a-zà-ÿ]+", text.lower())
    en = sum(w in EN_WORDS for w in words)
    other = sum(w in OTHER_WORDS for w in words)
    return en > other or (en == other == 0 and text.isascii())


def failure_class(rec: dict) -> str:
    """The operator list's view of the last failed fetch (its typed facts):
    a 403 or a landing page is a bot wall, a 400/404/410 a dead link."""
    from agent.actions.scholarly_actions import classify_failure

    if classify_failure(rec) in ("hard_wall", "landing_page"):
        return "bot wall"
    if rec.get("http_status") in (400, 404, 410):
        return "dead link"
    return "other"


def scholar_url(title: str) -> str:
    return "https://scholar.google.com/scholar?hl=en&q=" + urllib.parse.quote_plus(
        f'"{title}"'
    )


# ── ranking ────────────────────────────────────────────────────────────


def cited_counts(papers: dict[str, dict]) -> collections.Counter:
    """DOI -> how many accepted papers cite it."""
    c: collections.Counter = collections.Counter()
    for r in papers.values():
        if r.get("review_status") == "accepted":
            for d in {normalized_doi(x) for x in (r.get("reference_dois") or [])}:
                c[d] += 1
    return c


def features(rec: dict, cites: collections.Counter) -> list[float]:
    tags = [t for t in (rec.get("tags") or []) if isinstance(t, dict)]
    labels = {t.get("relevance") for t in tags}
    exact = min(3, sum(1 for t in tags if t.get("relevance") == "exact"))
    text = f"{rec.get('title') or ''} {rec.get('abstract') or ''}"
    terms = len({m.group(0).lower() for m in DOMAIN_TERMS.finditer(text)})
    try:
        stored = int(rec.get("cited_by_accepted") or 0)
    except (TypeError, ValueError):
        stored = 0
    cited = max(
        stored, cites.get(normalized_doi(rec.get("doi")), 0) if rec.get("doi") else 0
    )
    return [
        1.0,
        float(exact),
        float(exact == 0 and "close" in labels),
        float(exact == 0 and "close" not in labels and "adjacent" in labels),
        min(4, terms) / 4.0,
        math.log1p(cited),
        float(bool(str(rec.get("abstract") or "").strip())),
    ]


def fit_logistic(X, y, ridge: float = 1e-3, iters: int = 50):
    """Ridge logistic regression by Newton steps (numpy only)."""
    import numpy as np

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-X @ w))
        H = X.T @ (X * (p * (1 - p))[:, None]) + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p) - ridge * w)
        w += step
        if np.abs(step).max() < 1e-9:
            break
    return w


def auc(scores, y) -> float:
    pos = [s for s, t in zip(scores, y) if t]
    neg = [s for s, t in zip(scores, y) if not t]
    if not pos or not neg:
        return float("nan")
    order = sorted((s, i) for i, s in enumerate(list(pos) + list(neg)))
    ranks = [0.0] * len(order)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and order[j + 1][0] == order[i][0]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k][1]] = (i + j) / 2 + 1
        i = j + 1
    rp = sum(ranks[: len(pos)])
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def tier(p: float) -> str:
    return next(name for cut, name in TIERS if p >= cut)


def yield_tier(y: float) -> str:
    return next(name for cut, name in YIELD_TIERS if y >= cut)


# ── fetch odds (operator, 2026-10-08) ───────────────────────────────
#
# WHY. The pool is not one kind of paper. Over the first 1,356 listed (as
# they stood when listed) the operator fetched 96 % of OpenAlex-gold papers
# and 53 % of OpenAlex-closed ones, 86 % behind a bot wall and 53 % behind a
# dead link, 83 % from 2020 on and 40 % before 2000. A logistic fit on those
# signals predicts a fetch at AUC ~0.77 (5-fold); lists rank by the EXPECTED
# YIELD p(accept) x p(fetch), refit on every export as the ledger grows.

_REPO_HOSTS = (
    "ncbi.nlm.nih.gov", "europepmc", "arxiv.org", "hal.", "core.ac.uk", "zenodo",
    "researchgate", "academia.edu", "semanticscholar", "repository", "repositorio",
    "eprints", "dspace", "handle.net", "osti.gov", "scielo", "jstage", "cyberleninka",
    "elibrary", "cnki", "researchsquare", "biorxiv", "chemrxiv", "preprints.org",
    "ssrn", "web.archive.org",
)  # fmt: skip


def oa_statuses(dois: list[str], db: Path) -> dict[str, str]:
    """DOI -> OpenAlex oa_status from the local mirror ({} when unavailable)."""
    try:
        import duckdb

        con = duckdb.connect(str(db), read_only=True)
        con.execute("CREATE TEMP TABLE _q (doi VARCHAR)")
        con.executemany("INSERT INTO _q VALUES (?)", [[d] for d in dois if d])
        rows = con.execute(
            "SELECT _q.doi, w.oa_status FROM _q JOIN works_meta w "
            "ON lower(replace(w.doi, 'https://doi.org/', '')) = _q.doi"
        ).fetchall()
        return {d: str(st or "") for d, st in rows}
    except Exception:  # noqa: BLE001 -- the ranking stands without it
        return {}


def link_kind(rec: dict) -> str:
    urls = [u for u in (rec.get("oa_pdf_urls") or [rec.get("oa_pdf_url")]) if u]
    hosts = [urllib.parse.urlparse(u).netloc.lower() for u in urls]
    if not urls:
        return "none"
    if all(h.endswith("doi.org") for h in hosts):
        return "doi_only"
    if any(any(p in h for p in _REPO_HOSTS) for h in hosts):
        return "repository"
    if any(u.lower().endswith(".pdf") or "/pdf" in u.lower() for u in urls):
        return "publisher_pdf"
    return "page"


def fetch_features(rec: dict, oa: dict[str, str]) -> dict[str, float]:
    from agent.actions.scholarly_actions import classify_failure

    doi = normalized_doi(rec.get("doi"))
    y = str(rec.get("year") or "")[:4]
    y = int(y) if y.isdigit() else 0
    status = oa.get(doi) or ("absent" if doi else "nodoi")
    return {
        f"oa={status}": 1.0,
        f"fail={classify_failure(rec)}": 1.0,
        f"link={link_kind(rec)}": 1.0,
        "yr=" + ("<2000" if y < 2000 else "2000s" if y < 2010 else "2010s" if y < 2020 else "2020+"): 1.0,
    }  # fmt: skip


def listing_states(ledger: list[dict], papers_path: Path) -> list[tuple[dict, bool]]:
    """(the record AS LISTED, fetched?) for every listed paper with an outcome:
    the papers.jsonl row before its first export (a hit's row loses its
    failure reason when the hit is booked)."""
    hits = {
        h["key"]
        for e in ledger
        if e.get("event") == "ingest"
        for h in e.get("hits") or []
    }
    misses = missed_keys(ledger) - hits
    listed_at: dict[str, str] = {}
    for e in ledger:
        if e.get("event") == "export":
            for k in e.get("keys") or []:
                listed_at.setdefault(k, str(e.get("at") or ""))
    state: dict[str, dict] = {}
    with open(papers_path, "rb") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            k = r.get("paper_key") if isinstance(r, dict) else None
            if k in listed_at and str(r.get("updated_at") or "") < listed_at[k]:
                state[k] = r
    return [(state[k], k in hits) for k in listed_at if k in state and (k in hits or k in misses)]  # fmt: skip


def fit_fetch_model(
    samples: list[tuple[dict, bool]], oa: dict[str, str], folds: int = 5
):
    """(predict(rec) -> p(fetch), report). Too few outcomes: a constant."""
    import numpy as np

    y = [bool(t) for _, t in samples]
    base = sum(y) / len(y) if y else 1.0
    if len(y) < 60 or base in (0.0, 1.0):
        return (lambda rec: base), {"labelled": len(y), "auc_cv": None, "hit_rate": round(base, 3),
                                    "note": "too few outcomes: a constant"}  # fmt: skip
    feats = [fetch_features(r, oa) for r, _ in samples]
    names = sorted({n for f in feats for n in f})

    def vec(f):
        return [1.0] + [f.get(n, 0.0) for n in names]

    X = np.array([vec(f) for f in feats])
    yy = np.array(y, dtype=float)
    scores = [0.0] * len(y)
    for k in range(folds):
        test = [i for i in range(len(y)) if i % folds == k]
        train = [i for i in range(len(y)) if i % folds != k]
        w = fit_logistic(X[train], yy[train], ridge=1.0)
        for i in test:
            scores[i] = float(X[i] @ w)
    w = fit_logistic(X, yy, ridge=1.0)
    report = {"labelled": len(y), "hit_rate": round(base, 3),
              "auc_cv": round(auc(scores, y), 3), "features": len(names)}  # fmt: skip

    def predict(rec: dict) -> float:
        return float(1 / (1 + math.exp(-(np.array(vec(fetch_features(rec, oa))) @ w))))

    return predict, report


# ── three-prong priority (operator, 2026-10-08) ──────────────────────
#
# 1. RELEVANCE: a Sonnet pass labels the pool core / relevant / peripheral /
#    off-topic (+ form; an erratum sinks) from title + abstract -- the first,
#    rough filter: less corpus-relevant material goes to the bottom.
# 2. INFORMATION DENSITY within a label: OpenAlex citation_normalized_
#    percentile and FWCI (snapshot, dev/openalex_impact.py) as the proxy.
# 3. RETRIEVAL: the fetch odds above, floored for a PubMed Central link (the
#    PDF sits behind PMC's bot challenge, which a browser passes).
# Within a label: priority = p(accept) x p(fetch) x density ** weight. The
# accept model stays because it compounds with the labels: on 120 blind
# reviewed papers the labels alone score AUC 0.82, p alone 0.85, label + p
# 0.87, and p still separates accepts within a label (AUC 0.81 inside
# relevant and peripheral, 0.90 inside off-topic).
#
# DENSITY WEIGHT DEFAULTS TO 0 (measured 2026-10-08, snapshot 12,059 DOIs):
# the proxy runs against the corpus. Over 4,623 reviewed papers cnp / fwci /
# citations predict a curator accept at AUC 0.45 / 0.47 / 0.44; the top
# density quintile is accepted least (0.48 vs 0.61-0.68); within accept-model
# quartiles it is AUC 0.36-0.51. Over 2,811 packs it tracks neither the
# values packed (Spearman +0.04) nor values per character (-0.08). High
# impact here means reviews, surveys, methods and neighbouring fields. It is
# shown on every line; --density-weight 1 puts it in the order.

PRIORITY_LABELS = INTAKE / "priority_labels.jsonl"
IMPACT = INTAKE / "openalex_impact.json"
BRIEF = Path(__file__).resolve().with_name("manual_intake_brief.md")
CATEGORY_ORDER = ("core", "relevant", "unlabeled", "peripheral", "off-topic")
LABELS = ("core", "relevant", "peripheral", "off-topic")
PMC_FETCH_FLOOR = 0.95  # reasoned: open content behind a challenge (2/2 listed fetched)
_PMC = re.compile(
    r"ncbi\.nlm\.nih\.gov/pmc|pmc\.ncbi\.nlm\.nih\.gov|europepmc\.org", re.I
)


def read_priority_labels(path: Path) -> dict[str, dict]:
    """paper_key -> its latest relevance label row."""
    out: dict[str, dict] = {}
    if path.exists():
        for line in open(path, encoding="utf-8"):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and row.get("key") and row.get("label") in LABELS:
                out[row["key"]] = row
    return out


def read_impact(path: Path) -> dict[str, dict]:
    """DOI -> {fwci, cnp, top10, cites} from the snapshot ({} when absent)."""
    try:
        return dict(json.load(open(path)).get("works") or {})
    except (OSError, ValueError):
        return {}


def density(rec: dict, impact: dict[str, dict]):
    """The information-density proxy in [0, 1] (None: no OpenAlex metric):
    the citation-normalised percentile and FWCI (4 x world average -> 1),
    averaged over whichever exist."""
    w = impact.get(normalized_doi(rec.get("doi"))) or {}
    parts = []
    if w.get("cnp") is not None:
        parts.append(max(0.0, min(1.0, float(w["cnp"]))))
    if w.get("fwci") is not None:
        parts.append(min(1.0, math.log1p(max(0.0, float(w["fwci"]))) / math.log1p(4.0)))
    return sum(parts) / len(parts) if parts else None


def has_pmc(rec: dict) -> bool:
    links = list(rec.get("oa_pdf_urls") or []) + list(rec.get("oa_new_leads") or [])
    return any(_PMC.search(str(u)) for u in links + [rec.get("oa_pdf_url")])


def category(rec: dict, labels: dict[str, dict]) -> str:
    row = labels.get(rec.get("paper_key"))
    if not row:
        return "unlabeled"
    if row.get("form") == "erratum":
        return "off-topic"  # no data to fetch for
    return row["label"]


def reviewed_papers(papers: dict[str, dict]) -> list[dict]:
    """The papers the curator accepted or denied: what the accept model of
    rank_pool is fit on."""
    return [
        r for r in papers.values() if r.get("review_status") in ("accepted", "denied")
    ]


def rank_pool(
    papers: dict[str, dict],
    pool: list[dict],
    fetch=None,
    labels: dict | None = None,
    impact: dict | None = None,
    density_weight: float = 0.0,
) -> tuple[list[dict], dict]:
    """Score and order the pool; returns (ordered items, fit report).

    With `fetch` (a fit_fetch_model predictor) the order is the EXPECTED
    YIELD: its tier, then English, then the yield itself (operator ruling
    2026-10-08). Without, the 2026-09-24 order: accept tier, then English,
    then bot-walled before dead links."""
    import numpy as np

    cites = cited_counts(papers)
    reviewed = reviewed_papers(papers)
    X = [features(r, cites) for r in reviewed]
    y = [r["review_status"] == "accepted" for r in reviewed]
    w = fit_logistic(X, y)
    fit_scores = 1 / (1 + np.exp(-np.asarray(X) @ w))
    report = {
        "reviewed": len(reviewed),
        "accept_rate": round(sum(y) / max(1, len(y)), 3),
        "auc": round(auc(fit_scores.tolist(), y), 3),
        "weights": [round(float(v), 3) for v in w],
    }
    items = []
    for r in pool:
        p = float(1 / (1 + np.exp(-np.asarray(features(r, cites)) @ w)))
        pf = fetch(r) if fetch is not None else None
        items.append(
            {
                "rec": r,
                "p": p,
                "fetch": pf,
                "yield": None if pf is None else p * pf,
                "tier": tier(p) if pf is None else yield_tier(p * pf),
                "english": is_english(r),
                "klass": failure_class(r),
            }
        )
    order = {name: i for i, (_, name) in enumerate(TIERS)}
    if labels:
        # THREE PRONGS (operator, 2026-10-08): label, then density x retrieval
        imp = impact or {}
        dens = [density(it["rec"], imp) for it in items]
        known = sorted(d for d in dens if d is not None)
        neutral = known[len(known) // 2] if known else 0.5
        for it, d in zip(items, dens):
            r = it["rec"]
            pf = it["fetch"] if it["fetch"] is not None else 1.0
            if has_pmc(r):
                pf = max(pf, PMC_FETCH_FLOOR)
            it["fetch"] = pf
            it["density"] = d
            it["category"] = category(r, labels)
            it["label_row"] = labels.get(r.get("paper_key")) or {}
            it["priority"] = (
                it["p"] * pf * (neutral if d is None else d) ** density_weight
            )
            it["tier"] = it["category"]
        items.sort(
            key=lambda it: (
                CATEGORY_ORDER.index(it["category"]),
                -it["priority"],
                it["rec"]["paper_key"],
            )
        )
        report["labelled_in_pool"] = sum(1 for it in items if it["label_row"])
        report["density_known"] = len(known)
        return items, report
    if fetch is not None:
        items.sort(
            key=lambda it: (
                order[it["tier"]],
                not it["english"],
                -it["yield"],
                it["rec"]["paper_key"],
            )
        )
        return items, report
    items.sort(
        key=lambda it: (
            order[it["tier"]],
            not it["english"],
            it["klass"] != "bot wall",
            -it["p"],
            it["rec"]["paper_key"],
        )
    )
    return items, report


# ── export ─────────────────────────────────────────────────────────────


def cmd_export(args) -> int:
    # INTAKE HOLD (agent/milestones.py): every corpus milestone is met and the
    # mission closed intake; new papers would only lengthen the owed queue.
    from agent.milestones import intake_hold

    if intake_hold(str(CORPUS)) is not None and not getattr(args, "force", False):
        print(
            "REFUSED: the mission's milestones are met and intake is closed "
            "(.agent/intake_hold.json); pass --force to export a fetch list anyway"
        )
        return 2
    papers = jsonl_rows(DATABANK / "papers.jsonl", required=True)
    if not reviewed_papers(papers):
        print(
            f"REFUSED: {DATABANK / 'papers.jsonl'} has no reviewed paper (accepted "
            "or denied), and the list is ordered by an accept model fit on them"
        )
        return 2
    statuses = {
        "unresolved": ("oa_unresolved",),
        "closed": ("closed",),
        "both": ("oa_unresolved", "closed"),
    }[args.pool]
    ledger = read_ledger()
    missed = missed_keys(ledger)
    notes = requeue_notes(ledger)
    # WHO FETCHES IT comes from the one routes table (agent/acquisition_routes):
    # an operator list never carries a paper the browser fetcher still owns,
    # and a browser list carries only those (operator ruling 2026-10-02).
    exhausted = browser_exhausted(read_browser_log(CORPUS))
    pool = [
        r
        for r in papers.values()
        if r.get("access_status") in statuses
        and clean_title(r.get("title") or "")
        and r.get("record_kind") != "supplement"
        and (args.retry_missed or r["paper_key"] not in missed)
        and acquirer(r, exhausted) == args.route
    ]
    routed_away = sum(
        1
        for r in papers.values()
        if r.get("access_status") in statuses
        and r.get("record_kind") != "supplement"
        and acquirer(r, exhausted) != args.route
    )
    # FETCH ODDS from every outcome so far (operator, 2026-10-08)
    samples = listing_states(ledger, DATABANK / "papers.jsonl")
    oa = oa_statuses(
        sorted(
            {normalized_doi(r.get("doi")) for r, _ in samples}
            | {normalized_doi(r.get("doi")) for r in pool}
        ),
        args.openalex_db,
    )
    fetch, fetch_fit = fit_fetch_model(samples, oa)
    labels = {} if args.order == "yield" else read_priority_labels(args.priority_labels)
    impact = read_impact(args.impact) if labels else {}
    items, fit = rank_pool(
        papers,
        pool,
        fetch=fetch,
        labels=labels,
        impact=impact,
        density_weight=args.density_weight,
    )
    if args.label:
        if not labels:
            print(
                "--label needs relevance labels (labels-merge) and the priority order"
            )
            return 2
        items = [it for it in items if it["category"] in args.label]
    chosen = items[: args.n]
    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M")
    LISTS.mkdir(parents=True, exist_ok=True)
    out = LISTS / f"fetch_{stamp}_n{len(chosen)}.md"
    dist = collections.Counter(it["tier"] for it in items)
    fetch_note = (
        f"fetch = predicted chance you get the PDF (fit on {fetch_fit['labelled']:,} earlier "
        f"list outcomes, AUC {fetch_fit['auc_cv']}, OpenAlex status for {len(oa):,} DOIs)"
    )
    if labels:
        dw = args.density_weight
        order_note = (
            f"(labels: {', '.join(f'{c} {dist.get(c, 0):,}' for c in CATEGORY_ORDER)}; "
            f"{len(missed):,} earlier misses left out). Order: the RELEVANCE label (Sonnet, from the "
            "abstract), then PRIORITY = p x fetch"
            + (f" x density^{dw:g}" if dw else "")
            + f". p = predicted curator accept rate (fit on {fit['reviewed']:,} reviewed papers, AUC "
            f"{fit['auc']}); {fetch_note}, floored at {PMC_FETCH_FLOOR} for a PubMed Central link. "
            "density = OpenAlex citation-normalised percentile and FWCI "
            f"({fit['density_known']:,} of the pool have one"
            + (
                "; the rest take the pool median)."
                if dw
                else "), shown but not weighted: on the papers reviewed so far it runs "
                "against acceptance (AUC 0.45) and tracks no pack yield."
            )
        )
    else:
        order_note = (
            "(tiers: "
            + ", ".join(f"{name} {dist.get(name, 0):,}" for _, name in TIERS)
            + f"; {len(missed):,} earlier misses left out). Order: EXPECTED YIELD = p x fetch -- its tier, then "
            f"English, then the yield. p = predicted curator accept rate (fit on {fit['reviewed']:,} reviewed "
            f"papers, AUC {fit['auc']}); {fetch_note}."
        )
    L = [
        f"# Fetch list {stamp}: {len(chosen)} papers",
        "",
        f"Route: {args.route} ({routed_away:,} `{'/'.join(statuses)}` papers belong to another route). "
        f"Pool: {len(pool):,} `{'/'.join(statuses)}` papers "
        + order_note
        + (f" Listed: only {' / '.join(args.label)} papers." if args.label else ""),
        "",
        f"Save each hit to `{BUNDLE}` under any name. When you stop, note the number of the last item you tried "
        "and ingest with `--through` that number:",
        "",
        f"    .venv/bin/python tools/manual_intake.py ingest --list {out} --through N",
        "",
    ]
    for i, it in enumerate(chosen, 1):
        r = it["rec"]
        t = clean_title(r["title"])
        meta = (
            " · ".join(
                x
                for x in (
                    str(r.get("venue") or "").strip(),
                    str(r.get("year") or "").strip(),
                )
                if x
            )
            or "venue unknown"
        )
        doi = f"[doi](https://doi.org/{r['doi']})" if r.get("doi") else "no DOI"
        lang = "" if it["english"] else " · non-English"
        oa_st = oa.get(normalized_doi(r.get("doi")))
        if labels:
            lr = it["label_row"]
            w = impact.get(normalized_doi(r.get("doi"))) or {}
            dens = (
                "density -" if it["density"] is None else f"density {it['density']:.2f}"
            )
            bits = [
                f"cnp {w['cnp']:.2f}" if w.get("cnp") is not None else "",
                f"fwci {w['fwci']:.1f}" if w.get("fwci") is not None else "",
            ]
            bits = ", ".join(b for b in bits if b)
            score = (
                f"{it['category']}"
                + (f"/{lr['form']}" if lr.get("form") else "")
                + (f" ({lr['reason']})" if lr.get("reason") else "")
                + f" · p {it['p']:.2f} · {dens}"
                + (f" ({bits})" if bits else "")
                + f" · fetch {it['fetch']:.2f} · priority {it['priority']:.2f}"
            )
        else:
            score = f"p {it['p']:.2f} · fetch {it['fetch']:.2f} · yield {it['yield']:.2f} ({it['tier']})"
        L += item_lines(
            i,
            t,
            scholar_url(t),
            f"{meta} · {doi} · {score}{lang} · {it['klass']}"
            + (f" · OpenAlex {oa_st}" if oa_st else ""),
            r["paper_key"],
        )
        if notes.get(r["paper_key"]):
            L.append(f"   REQUEUED: {notes[r['paper_key']]}")
        L.append("")
    if args.preview:  # nothing written: a listing is an outcome-bearing event
        print("\n".join(L))
        return 0
    out.write_text("\n".join(L), encoding="utf-8")
    append_ledger(
        [
            {
                "event": "export",
                "at": dt.datetime.now(dt.timezone.utc).isoformat(),
                "list": str(out.relative_to(CORPUS)),
                "keys": [it["rec"]["paper_key"] for it in chosen],
                "pool": len(pool),
                "fit": fit,
                "fetch_fit": fetch_fit,
                "order": "priority" if labels else "yield",
                "density_weight": args.density_weight if labels else None,
                "label_filter": args.label or None,
            }
        ]
    )
    shown = collections.Counter(it["tier"] for it in chosen)
    print(f"-> {out}")
    print(
        f"pool {len(pool):,}; fit on {fit['reviewed']:,} reviewed (accept {fit['accept_rate']}), AUC {fit['auc']}"
    )
    if labels:
        print(
            f"relevance labels for {fit['labelled_in_pool']:,} of the pool; density for "
            f"{fit['density_known']:,}"
        )
    print(
        f"fetch odds: {fetch_fit['labelled']:,} earlier outcomes (hit rate {fetch_fit['hit_rate']}), "
        f"AUC {fetch_fit['auc_cv']}; expected fetched papers in this list "
        f"{sum(it['fetch'] for it in chosen):.0f} of {len(chosen)}"
    )
    print(
        "list tiers:",
        dict(shown),
        "| English",
        sum(it["english"] for it in chosen),
        "| bot wall",
        sum(it["klass"] == "bot wall" for it in chosen),
    )
    return 0


# ── ingest: reading and matching ───────────────────────────────────────


def read_pdf(path: Path, pages: int = 2) -> tuple[str, int, str]:
    """(first `pages` pages + metadata, page count, page 1 + metadata)."""
    import pymupdf

    with pymupdf.open(path) as doc:
        texts = [doc[i].get_text() for i in range(min(pages, doc.page_count))]
        meta = " ".join(str(v) for v in (doc.metadata or {}).values() if v)
        return (
            "\n".join(texts) + "\n" + meta,
            doc.page_count,
            (texts[0] if texts else "") + "\n" + meta,
        )


def body_match(
    path: Path, papers: dict, listed: dict[str, int], max_pages: int = 60
) -> tuple[str | None, str]:
    """Fallback when the first two pages name no record: a LISTED title, verbatim and at least
    30 compacted characters, anywhere in the document (proceedings excerpts and theses put
    cover matter first). Exactly one such title, or no match."""
    import pymupdf

    with pymupdf.open(path) as doc:
        pages = [
            compact(doc[i].get_text()) for i in range(min(max_pages, doc.page_count))
        ]
    found = []
    for key in listed:
        ct = compact(clean_title(papers.get(key, {}).get("title") or ""))
        if len(ct) >= 30:
            hit = next((i + 1 for i, pg in enumerate(pages) if ct in pg), None)
            if hit:
                found.append((key, hit))
    if not found:
        # LINE-NUMBERED MANUSCRIPTS (2026-10-02): an author's accepted
        # manuscript numbers every line, and the numbers land inside the
        # title ("Post-Landing Major Element Quantification Using 1 SuperCam
        # Laser Induced Breakdown Spectro..."), so the verbatim test never
        # sees it. Second pass with digits dropped from both sides, under the
        # same exactly-one-listed-title rule.
        bare = [re.sub(r"\d+", "", pg) for pg in pages]
        for key in listed:
            ct = re.sub(
                r"\d+", "", compact(clean_title(papers.get(key, {}).get("title") or ""))
            )
            if len(ct) >= 30:
                hit = next((i + 1 for i, pg in enumerate(bare) if ct in pg), None)
                if hit:
                    found.append((key, hit))
        if len(found) == 1:
            return found[0][0], f"title on page {found[0][1]} (line numbers ignored)"
    if len(found) == 1:
        return found[0][0], f"title on page {found[0][1]}"
    return None, (
        ("several listed titles in the body: " + ", ".join(k for k, _ in found))
        if found
        else "no listed title anywhere in the document"
    )


def read_html(path: Path) -> tuple[str, dict]:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    meta: dict[str, str] = {}
    for a, b in (("name", "content"), ("content", "name")):
        for m in re.finditer(
            rf'<meta\s+{a}="([^"]*)"\s+{b}="([^"]*)"', raw, re.IGNORECASE
        ):
            name, value = (
                (m.group(1), m.group(2)) if a == "name" else (m.group(2), m.group(1))
            )
            if name.lower().startswith(("citation_", "dc.")):
                meta.setdefault(name.lower(), html.unescape(value))
    body = re.sub(
        r"<script.*?</script>|<style.*?</style>", " ", raw, flags=re.S | re.IGNORECASE
    )
    body = html.unescape(re.sub(r"<[^>]+>", " ", body))
    return body + "\n" + " ".join(meta.values()), meta


_HAL_ID = re.compile(r"HAL Id:\s*([a-z]+-\d{6,})", re.I)


def hal_id_match(text: str, papers: dict, listed: dict[str, int]) -> str | None:
    """The listed record whose stored HAL link carries the document's HAL Id.

    HAL prepends a cover sheet ("HAL Id: tel-05326197 ... Submitted on ...")
    whose title can differ from the record's (a thesis's French title, an
    English translation in the record); the id is exact (2026-10-03: 6 of 87
    browser-fetched HAL theses)."""
    m = _HAL_ID.search(text or "")
    if not m:
        return None
    hal = m.group(1).lower()
    pat = re.compile(r"/" + re.escape(hal) + r"(?:v\d+)?(?:[/?#]|$)", re.I)
    hits = [
        k
        for k in listed
        if any(
            pat.search(str(u))
            for u in [
                papers.get(k, {}).get("oa_pdf_url") or "",
                *(papers.get(k, {}).get("oa_pdf_urls") or []),
                *(papers.get(k, {}).get("oa_attempted") or []),
            ]
        )
    ]
    return hits[0] if len(hits) == 1 else None


def filename_match(path: Path, papers: dict, listed: dict[str, int]) -> str | None:
    """A file SAVED UNDER a listed title (exact compacted match, >= 30 chars,
    exactly one). Last resort for a manuscript whose own title differs from the
    record's -- 2026-10-02: the accepted manuscript of "Optimisation of fast
    quantification of fluorine content using handheld laser induced breakdown
    spectroscopy" titles itself "... using handheld LIBS"."""
    stem = compact(path.stem)
    if len(stem) < 30:
        return None
    hits = [
        k
        for k in listed
        if compact(clean_title(papers.get(k, {}).get("title") or "")) == stem
    ]
    return hits[0] if len(hits) == 1 else None


def decide(cands: list[dict], listed: set[str]) -> tuple[str | None, str]:
    """(key, reason). The best candidate wins unless the runner-up ties it."""
    if not cands:
        return None, "no record's title or DOI is on the first two pages"
    best = cands[0]
    if len(cands) > 1 and (
        cands[1]["doi_hit"],
        cands[1]["score"],
        cands[1]["tlen"],
    ) == (best["doi_hit"], best["score"], best["tlen"]):
        return None, f"ambiguous: {best['key']} vs {cands[1]['key']}"
    if (
        best["key"] not in listed
        and not best["doi_hit"]
        and not (best.get("contained") and best["tlen"] >= 40)
    ):
        return (
            None,
            f"weak match to an unlisted record ({best['key']}, title score {best['score']})",
        )
    return best["key"], (
        "doi+title"
        if best["doi_hit"]
        else ("title" if best.get("contained") else "title-words")
    )


def holds_itself(rec: dict, text: str) -> bool:
    """Does this text carry this record's title (or DOI + half the title)?"""
    t = clean_title(rec.get("title") or "")
    ct, toks = compact(t), tokens(t)
    if ct and ct in compact(text):
        return True
    cov = len(toks & tokens(text)) / max(1, len(toks))
    doi = normalized_doi(rec.get("doi"))
    return (cov >= 0.85 and len(toks) >= 4) or (
        bool(doi) and doi in dois_in(text) and cov >= 0.5
    )


def infer_host(path: Path, text: str, rec: dict) -> str:
    """Where the operator's copy came from, as far as the file tells."""
    low, name = text.lower(), path.name
    if "researchgate.net/publication" in low:
        return "researchgate"
    if "academia.edu" in low:
        return "academia.edu"
    stem = path.stem
    if re.fullmatch(r"[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+", stem) and len(stem) <= 44:
        folded = (
            unicodedata.normalize("NFKD", rec.get("title") or "")
            .encode("ascii", "ignore")
            .decode()
        )
        if compact(folded).startswith(compact(stem)):
            return "academia.edu"  # its downloads are named Title_words_cut_at_40.pdf
    if "hal id" in low or "hal open science" in low or "to cite this version" in low:
        return "repository:hal"
    if re.search(r"arxiv:\d{4}\.\d{4,5}", low):
        return "repository:arxiv"
    if re.match(r"1-s2\.0-.*-main\.pdf$", name):
        return "publisher:elsevier"
    if re.search(r" - (19|20)\d\d - ", name):
        return "publisher:wiley"
    if re.match(r"[a-z]+-\d+-\d{3,6}(-v\d+)?\.pdf$", name):
        return "publisher:mdpi"
    if re.match(r"s\d{5}-\d{3}-\d{5}-\w\.pdf$", name):
        return "publisher:springer-nature"
    if name.startswith("bitstream"):
        return "repository"
    if path.suffix.lower() in (".html", ".htm"):
        return "html page"
    return "unknown"


def derived_paths(key: str, rec: dict) -> list[Path]:
    """Every stored artifact derived from the document a record holds (agent/identity.py)."""
    return _identity.derived_paths(CORPUS, key, rec)


# ── HTML → markdown (pandoc) ───────────────────────────────────────────


def _stringify(node) -> str:
    if isinstance(node, dict):
        t = node.get("t")
        if t == "Str":
            return node["c"]
        if t in ("Space", "SoftBreak", "LineBreak"):
            return " "
        if t in ("Code", "Math", "RawInline"):
            return str(node["c"][-1])
        return _stringify(node.get("c"))
    if isinstance(node, list):
        return "".join(_stringify(x) for x in node)
    return ""


def _strip_embedded(node):
    """Drop inline data: images (badges, icons) and the links left empty without them."""
    if isinstance(node, list):
        return [y for y in (_strip_embedded(x) for x in node) if y is not None]
    if not isinstance(node, dict):
        return node
    t = node.get("t")
    if t == "Image" and str(node["c"][2][0]).startswith("data:"):
        return None
    if "c" in node:
        node = {**node, "c": _strip_embedded(node["c"])}
    if (
        t == "Link"
        and not _stringify(node["c"][1]).strip()
        and not any(isinstance(i, dict) and i.get("t") == "Image" for i in node["c"][1])
    ):
        return None
    return node


def html_fragment(ast: dict, title: str, min_chars: int = 1500) -> list:
    """The block list of the content container: the innermost Div around the
    title heading that holds at least min_chars of text (navigation, menus and
    footers sit outside it)."""
    target = compact(title)

    def find(blocks, path, kinds):
        for i, b in enumerate(blocks):
            if not isinstance(b, dict):
                continue
            if b.get("t") == "Div":
                hit = find(b["c"][1], path + [(blocks, i)], kinds)
                if hit:
                    return hit
            elif b.get("t") in kinds and target and target in compact(_stringify(b)):
                return path + [(blocks, i)]
        return None

    path = find(ast["blocks"], [], ("Header",)) or find(
        ast["blocks"], [], ("Para", "Plain")
    )
    if not path:
        return []
    for blocks, i in reversed(path[:-1]):
        if len(_stringify(blocks[i])) >= min_chars:
            return blocks[i]["c"][1]
    blocks, i = path[-1]
    return blocks[i:]


def convert_html(src: Path, key: str, record_title: str) -> dict:
    """pandoc the page's content container into the databank as the extractor would."""
    from tools.supplement_records import rasterise, rewrite_images

    rep = {"ok": False, "chars": 0, "figures": 0, "skipped": 0}
    title = clean_title(read_html(src)[1].get("citation_title", "")) or clean_title(
        record_title
    )
    proc = subprocess.run(
        ["pandoc", "-f", "html", "-t", "json", str(src)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if proc.returncode != 0:
        rep["error"] = proc.stderr[:300]
        return rep
    ast = json.loads(proc.stdout)
    blocks = html_fragment(ast, title)
    if not blocks:
        rep["error"] = "title not found in the page"
        return rep
    doc = {
        "pandoc-api-version": ast["pandoc-api-version"],
        "meta": {},
        "blocks": _strip_embedded(blocks),
    }
    proc = subprocess.run(
        ["pandoc", "-f", "json", "-t", "gfm-raw_html", "--wrap=none"],
        input=json.dumps(doc),
        capture_output=True,
        text=True,
        timeout=300,
    )
    if proc.returncode != 0:
        rep["error"] = proc.stderr[:300]
        return rep
    md, sources = rewrite_images(proc.stdout, key)
    fig_dir = DATABANK / "figures" / key
    kept = 0
    for i, s in enumerate(sources, 1):
        local = src.parent / urllib.parse.unquote(s)
        if (
            not s.startswith(("http:", "https:", "data:"))
            and local.is_file()
            and rasterise(local, fig_dir / f"fig_{i:02d}.png")
        ):
            kept += 1
        else:
            rep["skipped"] += 1
            md = md.replace(
                f'<img src="../figures/{key}/fig_{i:02d}.png">',
                f"<!-- dropped figure: {Path(s).name} -->",
            )
    md = re.sub(r"\n{3,}", "\n\n", md).strip() + "\n"
    (DATABANK / "markdown").mkdir(parents=True, exist_ok=True)
    (DATABANK / "markdown" / f"{key}.md").write_text(md, encoding="utf-8")
    rep.update(
        ok=True, chars=len(md), figures=kept, latin_ratio=round(latin_ratio(md), 3)
    )
    return rep


# ── ingest ─────────────────────────────────────────────────────────────


def bundle_files(paths: list[Path]) -> list[Path]:
    out = []
    for p in paths:
        if p.is_dir():
            out += sorted(
                x
                for x in p.iterdir()
                if x.is_file() and x.suffix.lower() in (".pdf", ".html", ".htm")
            )
        elif p.is_file():
            out.append(p)
    return out


def plan_ingest(
    files: list[Path],
    papers: dict,
    listed: dict[str, int],
    replace: bool,
    assign: dict[str, str] | None = None,
) -> list[dict]:
    """``assign`` maps a file NAME to the record the operator says it is:
    the match for documents no text check can verify (2026-10-02: a 1997
    article scanned to JPEG pages with no text layer)."""
    index = TitleIndex(papers)
    done_hashes = {
        h.get("sha256")
        for e in read_ledger()
        if e.get("event") == "ingest"
        for h in e.get("hits", [])
    }
    plans, taken = [], {}
    for f in files:
        kind = "html" if f.suffix.lower() in (".html", ".htm") else "pdf"
        p = {"file": f, "kind": kind, "mtime": f.stat().st_mtime}
        try:
            if kind == "pdf":
                with open(f, "rb") as fh:
                    if fh.read(5) != b"%PDF-":
                        plans.append({**p, "action": "SKIP", "why": "not a PDF"})
                        continue
                text, pages, text1 = read_pdf(f)
                p["pages"] = pages
            else:
                text, _ = read_html(f)
                text1 = text
        except (
            Exception
        ) as exc:  # noqa: BLE001 — one unreadable file must not sink the bundle
            plans.append({**p, "action": "SKIP", "why": f"unreadable: {exc}"[:120]})
            continue
        p["sha256"] = sha256_file(f)
        # A file's identity is its title page: page 1 first; pages 1-2 only for cover pages,
        # and then not when the document carries a DOI that is not the matched record's
        # (a title on page 2 of a paper with its own DOI is a citation).
        key, why = decide(index.candidates(text1), set(listed))
        if not key:
            cands = index.candidates(text)
            key, why = decide(cands, set(listed))
            own = dois_in(text)
            if (
                key
                and not cands[0]["doi_hit"]
                and own
                and normalized_doi(papers[key].get("doi")) not in own
            ):
                key, why = (
                    None,
                    f"its first pages carry a different DOI ({sorted(own)[0]}); {cands[0]['key']}'s title is on page 2 (a citation?)",
                )
        if not key and kind == "pdf" and listed:
            key2, why2 = body_match(f, papers, listed)
            own = dois_in(text)
            rec_doi = normalized_doi(papers.get(key2 or "", {}).get("doi"))
            if key2 and own and rec_doi not in own:
                # a document with its own DOI that names a listed title only in its body is
                # citing it (2026-09-25: a Rembrandt paper whose p. 9 cites a listed paper)
                why = f"its first pages carry a different DOI ({sorted(own)[0]}); {key2}'s title appears only past the title page (a citation?)"
            elif key2:
                key, why = key2, why2
        if not key and listed:
            key_hal = hal_id_match(text1, papers, listed)
            if key_hal:
                key, why = key_hal, "HAL Id on the cover sheet"
        if not key and listed:
            key3 = filename_match(f, papers, listed)
            own = dois_in(text)
            rec_doi = normalized_doi(papers.get(key3 or "", {}).get("doi"))
            if key3 and not (own and rec_doi not in own):
                key, why = key3, "saved under the listed title (file name)"
        if assign and f.name in assign:
            key, why = assign[f.name], "assigned by the operator"
        if not key:
            plans.append(
                {
                    **p,
                    "action": "UNMATCHED",
                    "why": why,
                    "snippet": re.sub(r"\s+", " ", text)[:90],
                }
            )
            continue
        if key in taken:
            plans.append(
                {
                    **p,
                    "action": "SKIP",
                    "key": key,
                    "why": f"second file for {key} (kept {taken[key].name})",
                }
            )
            continue
        rec = papers[key]
        p.update(key=key, match=why, pos=listed.get(key), host=infer_host(f, text, rec))
        if p["sha256"] in done_hashes:
            plans.append({**p, "action": "SKIP", "why": "already ingested (same file)"})
            continue
        held = CORPUS / rec["pdf_path"] if rec.get("pdf_path") else None
        if rec.get("access_status") == "oa_html" or (held and held.is_file()):
            held_ok = rec.get("access_status") == "oa_html"
            if held and held.is_file():
                try:
                    held_ok = holds_itself(rec, read_pdf(held)[0])
                except (
                    Exception
                ):  # noqa: BLE001 — an unreadable held PDF counts as wrong
                    held_ok = False
            if held_ok:
                plans.append(
                    {**p, "action": "SKIP", "why": "record already holds this paper"}
                )
                continue
            if not replace:
                plans.append(
                    {
                        **p,
                        "action": "MISMATCH",
                        "why": "record holds a DIFFERENT document; --replace-mismatched swaps it",
                    }
                )
                continue
            p["action"] = "REPLACE"
        else:
            p["action"] = "NEW"
        if kind == "html":
            p["action"] += "-HTML"
        if p.get("pages") and rec.get("first_page") and rec.get("last_page"):
            try:
                extent = int(rec["last_page"]) - int(rec["first_page"]) + 1
                if (
                    extent > 1 and abs(extent - p["pages"]) > 2
                ):  # extent 1 = an article number, not pages
                    p["note"] = f"PDF has {p['pages']} pages; the article runs {extent}"
            except (TypeError, ValueError):
                pass
        taken[key] = f
        plans.append(p)
    return plans


def paper_row(rec: dict, p: dict, batch: str, now: str) -> dict:
    row = dict(rec)
    for f in (DOC_DERIVED_FIELDS if p["action"].startswith("REPLACE") else ()):
        row.pop(f, None)
    key = rec["paper_key"]
    if p["kind"] == "pdf":
        row["access_status"] = "oa_pdf"
        row["pdf_path"] = f"pdfs/{key}.pdf"
    else:
        row["access_status"] = "oa_html"
        row["pdf_path"] = ""
    if row.get("status") not in ("cataloged", "needs_retag"):
        row["status"] = "acquired"
    row["failure_reason"] = ""
    row["retrieval_method"] = "operator_browser"
    if p["host"] in ASN_HOSTS and not str(row.get("license") or "").lower().startswith(
        OPEN_LICENCE_PREFIXES
    ):
        row["license"] = "restricted-asn"
    row["manual_intake"] = {
        "batch": batch, "position": p.get("pos"), "file": p["file"].name, "host": p["host"], "sha256": p["sha256"],
        "match": p["match"], "ingested_at": now, "replaced_wrong_document": p["action"].startswith("REPLACE"),
    }  # fmt: skip
    return row


def hand_off_record(
    base: dict | None,
    *,
    key: str,
    title: str,
    doi: str,
    arxiv: str,
    authors: list[str],
    year: int | None,
    venue: str,
    aspects: list[str],
    license_: str,
    url: str,
    source: str,
    binder: bool,
) -> dict:
    """The record for a document the operator hands over with its metadata
    (`ingest --title ...`): agency reports, theses, society proceedings that no
    discovery lane reaches. A new key starts from the acquisition skeleton
    (scholarly_actions._candidate_base) plus the metadata; an existing row keeps
    everything it knew and gains the hand-off's location, licence, aspects and
    any of title / venue / year / DOI / authors it lacked. The ingest then
    matches the file to it and books it like any other hit (paper_row)."""
    from agent.actions.scholarly_actions import _candidate_base

    rec = (
        dict(base)
        if base
        else {
            **_candidate_base(""),
            "source_aspects": list(aspects),
            "title": title,
            "abstract": "",
            "year": year,
            "venue": venue,
            "authors": list(authors),
            "doi": doi,
            "arxiv_id": arxiv,
            "s2_id": "",
            "openalex_id": "",
        }
    )
    rec["paper_key"] = key
    rec["oa_pdf_url"] = url
    # A document with no DOI and no recorded URL (a society volume handed over
    # as a file) must not leave "" in the URL lists.
    rec["oa_pdf_urls"] = [
        u for u in dict.fromkeys([url] + list(rec.get("oa_pdf_urls") or [])) if u
    ]
    rec["oa_attempted"] = [
        u for u in dict.fromkeys(list(rec.get("oa_attempted") or []) + [url]) if u
    ]
    rec["ingest_source"] = source
    if license_:
        rec["license"] = license_
    for k, v in (("title", title), ("venue", venue), ("year", year), ("doi", doi)):
        if v and not rec.get(k):
            rec[k] = v
    if authors and not rec.get("authors"):
        rec["authors"] = list(authors)
    rec["source_aspects"] = list(
        dict.fromkeys(list(rec.get("source_aspects") or []) + aspects)
    )
    if binder:
        rec["binder"] = True
    return rec


def extraction_html_row(key: str, rep: dict) -> dict:
    return {
        "paper_key": key,
        "extraction_status": (
            "extracted" if rep.get("latin_ratio", 1.0) >= 0.5 else "extract_lingual"
        ),
        "failure_reason": "",
        "md_path": f"databank/markdown/{key}.md",
        "figure_count": int(rep.get("figures") or 0),
        "extraction_method": "pandoc-html",
        "extraction_quality": {
            "oracle": "none",
            "native_text": True,
            "chars": int(rep.get("chars") or 0),
            "figures_dropped": int(rep.get("skipped") or 0),
            "latin_ratio": rep.get("latin_ratio", 1.0),
        },
    }


# ── relevance labels: prep and merge (operator, 2026-10-08) ─────────


def _label_files_ok(path: Path) -> tuple[list[dict], str]:
    """(rows, "") for a clean labels file; ([], why) for one that looks
    scripted: the first pass (2026-10-08) had 9 of 14 agents default whole
    groups to one generic reason -- repeated reasons are the fingerprint."""
    rows = []
    for line in open(path, encoding="utf-8"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(r, dict) and r.get("id") and r.get("label") in LABELS:
            rows.append(r)
    reasons = collections.Counter(r.get("reason") for r in rows)
    repeated = sum(n for _, n in reasons.items() if n > 2)
    if repeated > 3:
        return [], f"{repeated} rows share a reason (scripted defaults?)"
    return rows, ""


def cmd_labels_prep(args) -> int:
    """Batches for a relevance pass: every pool paper without a label (all with
    --relabel) plus a blind calibration sample of reviewed papers, as ~60-paper
    text batches with the brief and the charter beside them."""
    import random

    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    papers = jsonl_rows(DATABANK / "papers.jsonl", required=True)
    missed = missed_keys(read_ledger())
    have = read_priority_labels(PRIORITY_LABELS)
    pool = sorted(
        k
        for k, r in papers.items()
        if r.get("access_status")
        in ("oa_unresolved",) + (("closed",) if args.closed else ())
        and k not in missed
        and r.get("record_kind") != "supplement"
        and clean_title(r.get("title") or "")
        and (args.relabel or k not in have)
    )
    if not pool:
        print("every pool paper has a label (--relabel labels them again)")
        return 0
    rng = random.Random(args.seed)

    def reviewed(status):
        return sorted(
            k
            for k, r in papers.items()
            if r.get("review_status") == status
            and str(r.get("abstract") or "").strip()
            and r.get("record_kind") != "supplement"
        )

    half = args.calibration // 2
    calib = rng.sample(reviewed("accepted"), half) + rng.sample(
        reviewed("denied"), half
    )
    keys = pool + calib
    rng.shuffle(keys)
    ids = {k: f"i{n:04d}" for n, k in enumerate(keys)}
    json.dump(
        {"ids": ids, "calibration": {k: papers[k]["review_status"] for k in calib}},
        open(out / "key_map.json", "w"),
        indent=1,
    )
    for b in range(0, len(keys), args.size):
        L = []
        for k in keys[b : b + args.size]:
            r = papers[k]
            ab = (
                " ".join(str(r.get("abstract") or "").split())[:1500] or "(no abstract)"
            )
            L += [
                f"## {ids[k]}",
                f"Title: {clean_title(r.get('title') or '')}",
                f"Venue: {r.get('venue') or '-'} | Year: {r.get('year') or '-'}",
                f"Abstract: {ab}",
                "",
            ]
        (out / f"batch_{b // args.size:02d}.md").write_text(
            "\n".join(L), encoding="utf-8"
        )
    shutil.copy(BRIEF, out / "brief.md")
    mission = json.load(open(mission_path(str(CORPUS))))
    (out / "charter.md").write_text(
        str(mission.get("objective") or ""), encoding="utf-8"
    )
    n = (len(keys) + args.size - 1) // args.size
    print(
        f"{len(pool):,} pool papers + {len(calib)} calibration -> {n} batches in {out}"
    )
    print(
        "Give each batch to one Sonnet agent: read brief.md + charter.md, label batch_NN.md,"
    )
    print(
        "write labels_NN.jsonl (Write tool only, no code). Then: tools/manual_intake.py labels-merge --pass",
        out,
    )
    return 0


def cmd_labels_merge(args) -> int:
    """Fold a pass's labels into PRIORITY_LABELS (clean files only, the latest
    label per paper) and score them on the blind calibration sample."""
    import numpy as np

    d = Path(args.pass_dir).expanduser()
    km = json.load(open(d / "key_map.json"))
    by_id = {v: k for k, v in km["ids"].items()}
    calib = km.get("calibration") or {}
    got: dict[str, dict] = {}
    for f in sorted(d.glob("**/labels_*.jsonl"), key=lambda p: p.stat().st_mtime):
        rows, why = _label_files_ok(f)
        print(
            f"  {f.relative_to(d)}: "
            + (f"REJECTED -- {why}" if why else f"{len(rows)} rows")
        )
        for r in rows:
            if r["id"] in by_id:
                got[by_id[r["id"]]] = r
    missing = [k for k in km["ids"] if k not in got]
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    rows = [
        {
            "key": k,
            "label": r["label"],
            "form": r.get("form") or "",
            "reason": str(r.get("reason") or "")[:160],
            "model": args.model,
            "pass": d.name,
            "at": now,
        }
        for k, r in got.items()
        if k not in calib
    ]
    # calibration: the labels against the curator's verdicts, beside the
    # catalog-only accept model on the same papers
    score = {"core": 3, "relevant": 2, "peripheral": 1, "off-topic": 0}
    cal = [
        (score[got[k]["label"]], v == "accepted", k)
        for k, v in calib.items()
        if k in got
    ]
    rep: dict = {"labelled": len(got), "missing": len(missing), "calibration": len(cal)}
    if cal:
        rep["auc_labels"] = round(
            auc([s for s, _, _ in cal], [y for _, y, _ in cal]), 3
        )
        rep["accept_rate_by_label"] = {
            lab: f"{sum(1 for s, y, _ in cal if s == v and y)}/{sum(1 for s, _, _ in cal if s == v)}"
            for lab, v in score.items()
        }
        papers = jsonl_rows(DATABANK / "papers.jsonl", required=True)
        cites = cited_counts(papers)
        reviewed = [
            r
            for r in papers.values()
            if r.get("review_status") in ("accepted", "denied")
            and r["paper_key"] not in calib
        ]
        w = fit_logistic(
            [features(r, cites) for r in reviewed],
            [r["review_status"] == "accepted" for r in reviewed],
        )
        p = [
            float(1 / (1 + np.exp(-np.asarray(features(papers[k], cites)) @ w)))
            for _, _, k in cal
        ]
        rep["auc_catalog_model"] = round(auc(p, [y for _, y, _ in cal]), 3)
    print(json.dumps(rep, indent=1))
    if not args.apply:
        print("(dry run: nothing written; --apply books the labels)")
        return 0
    with open(PRIORITY_LABELS, "a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    append_ledger(
        [
            {
                "event": "priority_pass",
                "at": now,
                "pass": d.name,
                "model": args.model,
                **rep,
            }
        ]
    )
    print(f"booked {len(rows):,} labels -> {PRIORITY_LABELS}")
    return 0


def cmd_ingest(args) -> int:
    papers = jsonl_rows(DATABANK / "papers.jsonl", required=True)
    ext = jsonl_rows(DATABANK / "extraction.jsonl", required=True)
    if args.title:
        from agent.databank import paper_key

        doi = args.doi.strip().lower()
        key = paper_key(
            {"doi": doi, "arxiv_id": args.arxiv, "s2_id": "", "title": args.title}
        )
        base = papers.get(key)
        papers[key] = hand_off_record(
            base,
            key=key,
            title=args.title,
            doi=doi,
            arxiv=args.arxiv,
            authors=[s.strip() for s in args.authors.split(";") if s.strip()],
            year=args.year,
            venue=args.venue,
            aspects=args.aspect,
            license_=args.license_,
            url=args.url or (f"https://doi.org/{doi}" if doi else ""),
            source=args.source,
            binder=args.binder,
        )
        print(f"hand-off {'UPDATE' if base else 'NEW'} {key}: {args.title[:90]}")
    listed = {k: pos for pos, k in parse_list(Path(args.list))} if args.list else {}
    batch = str(Path(args.list).name) if args.list else "unlisted"
    files = bundle_files(
        [Path(os.path.expanduser(b)) for b in (args.bundle or [str(BUNDLE)])]
    )
    assign = {}
    for spec in args.assign or []:
        name, _, item = spec.partition("=")
        item = item.strip().lstrip("#")
        key = next((k for k, pos in listed.items() if str(pos) == item), item)
        if key not in papers:
            print(f"--assign {spec!r}: no record {key!r}")
            return 2
        assign[name.strip()] = key
    plans = plan_ingest(files, papers, listed, args.replace_mismatched, assign)
    book = [p for p in plans if p["action"].startswith(("NEW", "REPLACE"))]
    hits = {
        p["key"]: p
        for p in plans
        if p.get("key") and p.get("pos") and p["action"] != "UNMATCHED"
    }
    for p in sorted(plans, key=lambda p: (p.get("pos") or 999, p["file"].name)):
        pos = f"#{p['pos']:<3}" if p.get("pos") else "    "
        who = p.get("key", "")[:52]
        extra = p.get("why") or f"{p.get('match')} · {p.get('host')}" + (
            f" · NOTE {p['note']}" if p.get("note") else ""
        )
        print(f"  {p['action']:<12} {pos} {who:<52} {p['file'].name[:40]:<40} {extra}")
        if p["action"] == "UNMATCHED":
            print(f"               first page: {p['snippet']}")
    through = args.through or max(
        (pos for k, pos in listed.items() if k in hits), default=0
    )
    misses = [
        (pos, k)
        for k, pos in sorted(listed.items(), key=lambda x: x[1])
        if pos <= through and k not in hits
    ]
    n_hit = sum(1 for k, pos in listed.items() if pos <= through and k in hits)
    if listed:
        print(
            f"\nlist {batch}: through #{through}: {n_hit} hit(s), {len(misses)} miss(es)"
            + (f" → hit rate {n_hit / through:.0%}" if through else "")
        )
        times = sorted(p["mtime"] for p in hits.values())
        if len(times) >= 2:
            span = times[-1] - times[0]
            first = min(p["pos"] for p in hits.values())
            last = max(p["pos"] for p in hits.values())
            print(
                f"files saved over {span / 60:.1f} min between items #{first} and #{last} ≈ {span / max(1, last - first):.0f} s per item"
            )
    print(
        f"{len(book)} to book ({sum(p['action'].startswith('REPLACE') for p in book)} replacement(s)); "
        f"{sum(p['action'] == 'MISMATCH' for p in plans)} wrong-document holder(s) left alone; {sum(p['action'] == 'UNMATCHED' for p in plans)} unmatched file(s)"
    )
    if not args.apply:
        print("DRY RUN — pass --apply to write.")
        return 0
    return apply_ingest(book, papers, ext, batch, misses, n_hit, through, hits)


def apply_ingest(book, papers, ext, batch, misses, n_hit, through, hits) -> int:
    from agent.databank import append_extraction_records, append_records
    from agent.effects.local import LocalEffects

    for f in ("papers.jsonl", "extraction.jsonl"):
        if not tail_ok(DATABANK / f):
            print(f"REFUSED: databank/{f} has a torn tail — repair it before any write")
            return 3
    fx = LocalEffects(str(CORPUS))
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    stamp = dt.datetime.now().strftime("%Y%m%dT%H%M%S")
    received = INTAKE / "received"
    received.mkdir(parents=True, exist_ok=True)
    safe_papers, act_ext, act_papers = [], [], []
    resets = [
        p["key"] for p in book if p["action"].startswith("REPLACE") or p["key"] in ext
    ]
    # THE SAFE ROW BEFORE ANY FILE MOVES, as identity routing writes its own.
    # Booked after the moves, a stop between them left the record `extracted`
    # over markdown already in quarantine, and a re-run skipped it ("record
    # already holds this paper"). Reset, the paper is owed OCR again.
    if resets:
        asyncio.run(
            append_extraction_records(fx, [extraction_reset_row(k) for k in resets])
        )
    for p in book:
        key, rec = p["key"], papers[p["key"]]
        if key in resets:
            moved = derived_paths(key, {**rec, **ext.get(key, {})})
            if moved:
                q = INTAKE / "quarantine" / key / stamp
                q.mkdir(parents=True, exist_ok=True)
                for (
                    src
                ) in (
                    moved
                ):  # keep the corpus-relative path: figtext/ and figdata/ share file names
                    dst = q / src.relative_to(CORPUS)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(src), str(dst))
                (q / "why.json").write_text(
                    json.dumps(
                        {
                            "key": key,
                            "replaced_by": p["file"].name,
                            "at": now,
                            "old_review": {
                                f: rec.get(f)
                                for f in (
                                    "review_status",
                                    "deny_category",
                                    "review_summary",
                                )
                            },
                        },
                        ensure_ascii=False,
                        indent=1,
                    ),
                    encoding="utf-8",
                )
        shutil.copy2(p["file"], received / f"{key}{p['file'].suffix.lower()}")
        if p["kind"] == "pdf":
            shutil.copy2(p["file"], CORPUS / "pdfs" / f"{key}.pdf")
            act_papers.append(paper_row(rec, p, batch, now))  # ACTIVATES the OCR drain
        else:
            companion = p["file"].parent / f"{p['file'].stem}_files"
            if companion.is_dir():
                shutil.copytree(
                    companion, received / f"{key}_files", dirs_exist_ok=True
                )
            rep = convert_html(p["file"], key, rec.get("title") or "")
            if not rep["ok"]:
                print(
                    f"  HTML conversion failed for {key}: {rep.get('error')} — not booked"
                )
                continue
            print(
                f"  HTML {key}: {rep['chars']:,} chars, {rep['figures']} figure(s), {rep['skipped']} dropped"
            )
            safe_papers.append(
                paper_row(rec, p, batch, now)
            )  # oa_html: no acquisition or OCR lane selects it
            act_ext.append(
                extraction_html_row(key, rep)
            )  # ACTIVATES figtext + curation
    if safe_papers:
        asyncio.run(append_records(fx, safe_papers))
    if act_papers:
        asyncio.run(append_records(fx, act_papers))
    if act_ext:
        asyncio.run(append_extraction_records(fx, act_ext))
    blog = read_browser_log(CORPUS)
    closures = miss_closures(misses, papers, browser_exhausted(blog), batch, now, blog)
    if closures:
        asyncio.run(append_records(fx, closures))
        print(f"closed {len(closures)} missed paper(s): out of the open-access pile")
    append_ledger([{
        "event": "ingest", "at": now, "list": batch, "through": through,
        "hits": [{"key": p["key"], "pos": p.get("pos"), "host": p["host"], "file": p["file"].name, "sha256": p["sha256"], "action": p["action"]} for p in book],
        "listed_hits": n_hit, "misses": len(misses),
    }] + [{"event": "miss", "at": now, "list": batch, "pos": pos, "key": k} for pos, k in misses])  # fmt: skip
    print(f"booked {len(act_papers) + len(safe_papers)} record(s); ledger {LEDGER}")
    return 0


def cmd_requeue(args) -> int:
    """Put a missed paper back in the export pool, with the reason it came back.

    For a file that answered the record but could not be booked, e.g. a PDF
    missing pages (Grotzinger et al. 2005, printed pp. 18-46 absent): the
    record stays unresolved, the miss is undone so a later list carries it
    again, and the partial copy is MOVED (never deleted) to
    <corpus>/manual_intake/partials/<key>/ for the next attempt to compare."""
    papers = jsonl_rows(DATABANK / "papers.jsonl", required=True)
    rec = papers.get(args.key)
    if rec is None:
        print(f"no record {args.key!r}")
        return 2
    if rec.get("access_status") not in ("oa_unresolved", "closed"):
        print(
            f"{args.key}: access_status {rec.get('access_status')!r} is not an unresolved pool; nothing to requeue"
        )
        return 2
    event = {"event": "requeue", "at": dt.datetime.now(dt.timezone.utc).isoformat(),
             "key": args.key, "why": args.why}  # fmt: skip
    src = Path(os.path.expanduser(args.partial)) if args.partial else None
    if src is not None:
        if not src.is_file():
            print(f"--partial {src}: no such file")
            return 2
        dest = INTAKE / "partials" / args.key / src.name
        if dest.exists():
            print(f"{dest} exists; refusing to overwrite")
            return 2
        event["partial"] = str(dest.relative_to(CORPUS))
    was_missed = args.key in missed_keys(read_ledger())
    print(
        f"REQUEUE {args.key} ({'undoes a miss' if was_missed else 'no miss on record'}): {args.why}"
    )
    if src is not None:
        print(f"  partial {src} -> {dest}")
    if not args.apply:
        print("DRY RUN — pass --apply to write.")
        return 0
    if src is not None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), dest)
    reopened = reopen_row(rec)
    if reopened is not None:
        from agent.databank import append_records
        from agent.effects.local import LocalEffects

        asyncio.run(append_records(LocalEffects(str(CORPUS)), [reopened]))
        print("  reopened: back in the open-access pile")
    append_ledger([event])
    print(f"requeued; ledger {LEDGER}")
    return 0


def cmd_close_misses(args) -> int:
    """Close every earlier manual-route miss still in the open-access pile
    (the ruling's backfill; ingest closes new misses as it books them)."""
    from collections import Counter

    papers = jsonl_rows(DATABANK / "papers.jsonl", required=True)
    ledger = read_ledger()
    missed = missed_keys(ledger)
    hit = {h["key"] for e in ledger if e.get("event") == "ingest" for h in e.get("hits") or []}  # fmt: skip
    where: dict[str, tuple[str, int]] = {}
    for e in ledger:  # the LATEST miss names the list
        if e.get("event") == "miss" and e["key"] in missed:
            where[e["key"]] = (str(e.get("list") or ""), int(e.get("pos") or 0))
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    blog = read_browser_log(CORPUS)
    exhausted = browser_exhausted(blog)
    rows = []
    for key in sorted(missed - hit):
        batch, pos = where.get(key, ("", 0))
        rows += miss_closures([(pos, key)], papers, exhausted, batch, now, blog)
    left = Counter(
        (papers.get(k) or {}).get("access_status", "no record") for k in missed - hit
    )
    print(
        f"{len(missed)} missed paper(s) on the ledger; {len(rows)} to close; "
        f"current status of the rest: {dict(left)}"
    )
    for batch, n in Counter(r["closed_by"]["list"] for r in rows).most_common():
        print(f"  {n:4d}  {batch}")
    if not args.apply:
        print("DRY RUN — pass --apply to write.")
        return 0
    if rows:
        from agent.databank import append_records
        from agent.effects.local import LocalEffects

        for f in ("papers.jsonl", "extraction.jsonl"):
            if not tail_ok(DATABANK / f):
                print(
                    f"REFUSED: databank/{f} has a torn tail — repair it before any write"
                )
                return 3
        asyncio.run(append_records(LocalEffects(str(CORPUS)), rows))
    print(f"closed {len(rows)} paper(s)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="write a ranked fetch list")
    e.add_argument(
        "--force",
        action="store_true",
        help="export even while the milestones hold intake closed",
    )
    e.add_argument(
        "--n",
        type=int,
        default=80,
        help="list length (ask for more than you plan to do)",
    )
    e.add_argument(
        "--pool", choices=("unresolved", "closed", "both"), default="unresolved"
    )
    e.add_argument(
        "--retry-missed", action="store_true", help="list earlier misses again"
    )
    e.add_argument(
        "--preview",
        action="store_true",
        help="print the list; write no file and no ledger event",
    )
    e.add_argument(
        "--label",
        action="append",
        choices=CATEGORY_ORDER,
        help="list only papers with this relevance label (repeatable)",
    )
    e.add_argument(
        "--density-weight",
        type=float,
        default=0.0,
        help="exponent on the OpenAlex density in the priority (0: shown, not weighted; "
        "it ran against acceptance when measured 2026-10-08)",
    )
    e.add_argument(
        "--order",
        choices=("priority", "yield"),
        default="priority",
        help="priority: relevance label, then density x fetch (when labels exist); "
        "yield: the accept x fetch order",
    )
    e.add_argument(
        "--route",
        choices=("operator", "browser"),
        default="operator",
        help="whose list: the operator's manual fetches, or tools/browser_fetch.py's "
        "(agent/acquisition_routes.py decides which papers are whose)",
    )
    # what the ranking reads besides the databank (the operator's files)
    e.add_argument(
        "--openalex-db",
        type=Path,
        default=OPENALEX_META_DB,
        help="the local OpenAlex mirror: oa_status for the fetch odds (default %(default)s)",
    )
    e.add_argument(
        "--priority-labels",
        type=Path,
        default=PRIORITY_LABELS,
        help="the relevance labels labels-merge books (default %(default)s)",
    )
    e.add_argument(
        "--impact",
        type=Path,
        default=IMPACT,
        help="the OpenAlex impact snapshot: the density proxy (default %(default)s)",
    )
    i = sub.add_parser("ingest", help="match downloaded files to records and book them")
    i.add_argument("--list", help="the fetch list the files answer (positions, misses)")
    i.add_argument(
        "--bundle",
        action="append",
        help=f"a directory or file (repeatable; default {BUNDLE})",
    )
    i.add_argument(
        "--through",
        type=int,
        default=0,
        help="last list item tried (default: the last item with a file)",
    )
    i.add_argument(
        "--replace-mismatched",
        action="store_true",
        help="swap a record's wrong-document PDF",
    )
    i.add_argument(
        "--assign",
        action="append",
        metavar="FILE=ITEM",
        help="book FILE (a bundle file name) as list item ITEM (a position or a paper key) "
        "when no text check can match it, e.g. a scan with no text layer",
    )
    h = i.add_argument_group(
        "a document handed over with its metadata",
        "builds (or completes) the record the bundle's file must then match, e.g. "
        "--bundle ~/Downloads/report.pdf --title '...' --doi 10.21079/11681/38061 "
        "--authors 'R. S. Harmon; R. R. Hark' --year 2020 --venue 'ERDC/CRREL CR-20-1' "
        "--aspect 'multi technique paired spectra' --license public-domain "
        "--source 'operator hand-off 2026-09-16'",
    )
    h.add_argument("--title", default="", help="the document's title")
    h.add_argument("--doi", default="")
    h.add_argument("--arxiv", default="")
    h.add_argument("--authors", default="", help="semicolon-separated")
    h.add_argument("--year", type=int, default=None)
    h.add_argument("--venue", default="")
    h.add_argument("--aspect", action="append", default=[], help="repeatable")
    h.add_argument("--license", dest="license_", default="")
    h.add_argument("--url", default="", help="where the operator found it")
    h.add_argument("--source", default="operator hand-off")
    h.add_argument("--binder", action="store_true", help="the foundations shelf")
    i.add_argument("--apply", action="store_true")
    q = sub.add_parser("requeue", help="put a missed paper back in the export pool")
    q.add_argument("key", help="the record's paper key")
    q.add_argument(
        "--why", required=True, help="shown on the item when it is listed again"
    )
    q.add_argument(
        "--partial", help="a partial file to keep for the next attempt (moved)"
    )
    q.add_argument("--apply", action="store_true")
    cm = sub.add_parser(
        "close-misses", help="close earlier manual-route misses (out of the OA pile)"
    )
    cm.add_argument("--apply", action="store_true")
    lp = sub.add_parser("labels-prep", help="batches for a Sonnet relevance pass")
    lp.add_argument("--out", required=True)
    lp.add_argument("--size", type=int, default=60, help="papers per batch")
    lp.add_argument(
        "--calibration", type=int, default=120, help="blind reviewed papers"
    )
    lp.add_argument("--relabel", action="store_true", help="include labelled papers")
    lp.add_argument("--closed", action="store_true", help="the closed pool too")
    lp.add_argument("--seed", type=int, default=20261008)
    lm = sub.add_parser("labels-merge", help="book a pass's relevance labels")
    lm.add_argument("--pass", dest="pass_dir", required=True)
    lm.add_argument("--model", default="sonnet")
    lm.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    return {
        "export": cmd_export,
        "ingest": cmd_ingest,
        "requeue": cmd_requeue,
        "close-misses": cmd_close_misses,
        "labels-prep": cmd_labels_prep,
        "labels-merge": cmd_labels_merge,
    }[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
