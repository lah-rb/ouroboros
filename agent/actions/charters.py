"""Curation charters: a paper is accepted when ANY charter accepts it (operator, 2026-10-10).

A mission's charter file (`missions/charters/<mission>.yaml`, activated by copying it to the workspace as
`.agent/charters.yaml`) replaces the curator's single corpus-fit judgement. The curator reads the paper once and
reviews its DATA (integrity, document form, what values it holds); then each charter is one short turn forked
from that read, so the paper is prefilled once however many charters run. Order: the paper's discovery charter
first, then the file's order; the first "core" or "transfer" verdict whose data bar the paper meets accepts it
and stops the loop. Everything here is mission-agnostic: the file names the corpus, the shared rules, the
transfer definition and the charters; this module never names a domain.

This module is the pure half (load, order, render context, parse, decide); the session plumbing lives in
curation_actions._review_with_charters.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

#: Workspace-relative path of the ACTIVE charter file. Absent = the legacy single review.
CHARTERS_PATH = ".agent/charters.yaml"
SCHEMA = "charters/v1"
DATA_BARS = ("measured", "foundations")
FITS = ("core", "transfer", "none")
#: The data review's verdict on what values the paper's text holds (figure readings included).
VALUES = ("in_text", "graphical_only", "none")
#: The data review's reading of the document's identity against its record (agent/identity.py, layer 2).
IDENTITIES = ("matches", "different_work", "collection", "unclear")
#: Integrity failures deny before any charter runs.
INTEGRITY_DENIALS = ("extraction_damage", "implausible")


class CharterFileError(ValueError):
    """The active charter file is unreadable or invalid. Never a silent fall-back to the legacy review: the
    curate round declines (a transport-class fault, so no paper is burned) and logs this every round.
    """


@dataclass(frozen=True)
class Charter:
    id: str
    aspect: str
    title: str
    data_bar: str
    scope: str
    transfer: str
    out: str
    # `priority: true`: the corpus is thin in this charter's bin, so a paper
    # found under its aspect (or one of `aliases`, older names of the aspect
    # on records) is curated first.
    priority: bool = False
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class CharterSet:
    version: str
    mission: str
    corpus: str
    shared_rules: str
    transfer_definition: str
    charters: tuple[Charter, ...]
    milestones: dict = field(default_factory=dict)
    # The techniques (a pre-OCR content bin) whose papers are curated first.
    priority_techniques: tuple[str, ...] = ()

    def priority_aspects(self) -> frozenset[str]:
        """The aspects, lower-cased with their aliases, of the priority charters."""
        return frozenset(
            a.strip().lower()
            for c in self.charters
            if c.priority
            for a in (c.aspect, *c.aliases)
        )

    def by_id(self, cid: str) -> Charter | None:
        return next((c for c in self.charters if c.id == cid), None)

    def by_aspect(self, aspect: str) -> Charter | None:
        return next((c for c in self.charters if c.aspect == aspect), None)

    def review_context(self) -> dict:
        """Context for curator/review_data: the text every charter turn relies on rides in the FIRST turn, so it
        is prefilled once with the paper and shared by every fork."""
        return {
            "charter_corpus": self.corpus.strip(),
            "charter_shared_rules": self.shared_rules.strip(),
            "charter_transfer_definition": self.transfer_definition.strip(),
            "charter_titles": "\n".join(f"- {c.title}" for c in self.charters),
        }


def parse_charter_text(text: str) -> CharterSet:
    """Validate a charter file's YAML text; raises CharterFileError naming every problem."""
    import yaml

    try:
        d = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise CharterFileError(f"charter file does not parse: {e}") from e
    if not isinstance(d, dict):
        raise CharterFileError("charter file is not a mapping")
    problems = []
    if d.get("schema") != SCHEMA:
        problems.append(f"schema must be {SCHEMA!r}, got {d.get('schema')!r}")
    for k in ("corpus", "shared_rules", "transfer_definition"):
        if not str(d.get(k) or "").strip():
            problems.append(f"missing {k}")
    charters, seen = [], set()
    for i, c in enumerate(d.get("charters") or []):
        if not isinstance(c, dict):
            problems.append(f"charter #{i + 1} is not a mapping")
            continue
        cid = str(c.get("id") or "").strip()
        if not cid or cid in seen:
            problems.append(f"charter #{i + 1}: id missing or duplicated ({cid!r})")
        seen.add(cid)
        bar = str(c.get("data_bar") or "").strip()
        if bar not in DATA_BARS:
            problems.append(
                f"charter {cid!r}: data_bar must be one of {DATA_BARS}, got {bar!r}"
            )
        for k in ("aspect", "title", "scope", "transfer", "out"):
            if not str(c.get(k) or "").strip():
                problems.append(f"charter {cid!r}: missing {k}")
        if not isinstance(c.get("priority", False), bool):
            problems.append(f"charter {cid!r}: priority must be true or false")
        aliases = c.get("aliases") or []
        if not _str_list(aliases):
            problems.append(f"charter {cid!r}: aliases must be a list of names")
            aliases = []
        charters.append(
            Charter(cid, str(c.get("aspect") or "").strip(), str(c.get("title") or "").strip(), bar,
                    str(c.get("scope") or "").strip(), str(c.get("transfer") or "").strip(),
                    str(c.get("out") or "").strip(), c.get("priority") is True,
                    tuple(str(a).strip() for a in aliases))  # fmt: skip
        )
    techniques = d.get("priority_techniques") or []
    if not _str_list(techniques):
        problems.append("priority_techniques must be a list of technique names")
        techniques = []
    if not charters:
        problems.append("no charters")
    if problems:
        raise CharterFileError("invalid charter file: " + "; ".join(problems))
    return CharterSet(
        version=hashlib.sha256(text.encode("utf-8")).hexdigest()[:12],
        mission=str(d.get("mission") or ""),
        corpus=str(d["corpus"]),
        shared_rules=str(d["shared_rules"]),
        transfer_definition=str(d["transfer_definition"]),
        charters=tuple(charters),
        milestones=dict(d.get("milestones") or {}),
        priority_techniques=tuple(str(t).strip().lower() for t in techniques),
    )


def _str_list(v) -> bool:
    return isinstance(v, list) and all(isinstance(x, str) and x.strip() for x in v)


_CACHE: dict[str, CharterSet] = {}


async def active_charters(effects) -> CharterSet | None:
    """The workspace's active CharterSet, or None when no charter file is active (legacy review).

    Re-read every call (one small file) and parsed once per content version, so swapping the file takes effect
    at the next review without a restart."""
    try:
        fc = await effects.read_file(CHARTERS_PATH)
    except Exception as e:  # noqa: BLE001 -- an unreadable file is not "no charters"
        raise CharterFileError(f"cannot read {CHARTERS_PATH}: {e}") from e
    if not getattr(fc, "exists", False):
        return None
    text = str(fc.content or "")
    key = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    cs = _CACHE.get(key)
    if cs is None:
        cs = parse_charter_text(text)
        _CACHE.clear()
        _CACHE[key] = cs
        logger.info(
            "charters: %s active (version %s, %d charters)",
            cs.mission,
            cs.version,
            len(cs.charters),
        )
    return cs


def _best_tag_aspect(rec: dict) -> str:
    rank = {"exact": 0, "close": 1}
    tags = [
        t
        for t in (rec.get("tags") or [])
        if isinstance(t, dict) and t.get("relevance") in rank
    ]
    tags.sort(key=lambda t: rank[t["relevance"]])
    return str(tags[0].get("aspect") or "") if tags else ""


def discovery_charter(cs: CharterSet, rec: dict, databank: dict) -> str:
    """The charter that found the paper, '' when none did.

    1. a searched paper: its first source aspect that a charter owns;
    2. a citation lead: the charter that accepted the first citing parent with one (a parent accepted before
       charters falls back to its strongest exact/close tag);
    3. otherwise none (BenchChem hubs, manual finds): the loop starts at the first listed charter.
    """
    for a in rec.get("source_aspects") or []:
        c = cs.by_aspect(str(a))
        if c:
            return c.id
    for parent in _citing_parents(rec, databank):
        p = databank.get(str(parent)) or {}
        accepted_by = str((p.get("charter_review") or {}).get("accepted_by") or "")
        if accepted_by and cs.by_id(accepted_by):
            return accepted_by
        c = cs.by_aspect(_best_tag_aspect(p))
        if c:
            return c.id
    return ""


#: (id(databank), len(databank)) -> {doi: [accepted keys citing it]}, rebuilt when the bank changes size.
_CITERS: dict = {}


def _citing_parents(rec: dict, databank: dict) -> list[str]:
    """The accepted papers that cite `rec`. The biblio lane stamps `cited_by_accepted` as a COUNT, not the
    parents (2026-10-10: the count crashed every citation lead's review), so the parents are recovered from the
    accepted papers' reference lists; an explicit key list is honoured as given."""
    given = rec.get("cited_by_accepted")
    if isinstance(given, (list, tuple)):
        return [str(k) for k in given]
    from agent.duplicates import normalized_doi

    doi = normalized_doi(rec.get("doi"))
    if not doi:
        return []
    sig = (id(databank), len(databank))
    if _CITERS.get("sig") != sig:
        index: dict[str, list[str]] = {}
        for k, r in databank.items():
            if r.get("review_status") != "accepted":
                continue
            for d in r.get("reference_dois") or []:
                index.setdefault(normalized_doi(d), []).append(k)
        _CITERS.clear()
        _CITERS.update(sig=sig, index=index)
    return sorted(_CITERS["index"].get(doi, []))


def charter_order(cs: CharterSet, discovery: str) -> list[Charter]:
    first = [c for c in cs.charters if c.id == discovery]
    return first + [c for c in cs.charters if c.id != discovery]


def charter_turn_context(c: Charter, n: int, total: int) -> dict:
    return {
        "charter_n": str(n),
        "charter_total": str(total),
        "charter_title": c.title,
        "charter_scope": c.scope,
        "charter_transfer": c.transfer,
        "charter_out": c.out,
        "charter_foundations": "yes" if c.data_bar == "foundations" else "",
    }


def record_context(rec: dict) -> dict:
    """The record a document was filed under, for the data review's identity reading (layer 2)."""
    authors = [
        str(a.get("name") if isinstance(a, dict) else a)
        for a in (rec.get("authors") or [])[:4]
    ]
    return {
        "record_title": str(rec.get("title") or "").strip()[:400],
        "record_authors": "; ".join(authors)
        + (" et al." if len(rec.get("authors") or []) > 4 else ""),
        "record_year": str(rec.get("year") or ""),
        "record_doi": str(rec.get("doi") or ""),
    }


def parse_charter_verdict(obj) -> dict | None:
    """A charter turn's parsed JSON -> {fit, evidence, reason}; None when it is not a verdict."""
    if not isinstance(obj, dict):
        return None
    fit = str(obj.get("fit") or "").strip().lower()
    if fit not in FITS:
        return None
    return {
        "fit": fit,
        "evidence": str(obj.get("evidence") or "").strip()[:400],
        "reason": str(obj.get("reason") or "").strip()[:600],
    }


def parse_data_review(obj) -> dict | None:
    """The data review's parsed JSON -> normalised dict; None when it is not one."""
    if not isinstance(obj, dict):
        return None
    verdict = str(obj.get("verdict") or "").strip().lower()
    if verdict not in ("usable", "unusable"):
        return None
    values = str(obj.get("values") or "").strip().lower()
    form = (
        str(obj.get("document_form") or "")
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
    )
    cat = str(obj.get("deny_category") or "").strip().lower()
    return {
        "verdict": verdict,
        "values": values if values in VALUES else "in_text",
        "document_form": form,
        "deny_category": cat,
        "summary": str(obj.get("summary") or "").strip(),
        "issues": [str(i) for i in (obj.get("issues") or [])][:20],
        "identity": (
            ident
            if (ident := str(obj.get("identity") or "").strip().lower()) in IDENTITIES
            else "unclear"
        ),
        "document_title": str(obj.get("document_title") or "").strip()[:300],
    }


def pre_charter_denial(data: dict, non_paper_forms) -> dict | None:
    """A denial decided by the data review alone (no charter runs), or None."""
    if data["document_form"] in non_paper_forms:
        return {
            "deny_category": "corpus_fit",
            "issue": f"document form '{data['document_form']}' is not a scientific work; an isolated relevant "
            "figure or item does not carry the document (composition rule)",
        }
    if data["verdict"] == "unusable":
        cat = (
            data["deny_category"]
            if data["deny_category"] in INTEGRITY_DENIALS
            else "extraction_damage"
        )
        return {"deny_category": cat, "issue": ""}
    return None


def meets_data_bar(c: Charter, data: dict) -> bool:
    return c.data_bar == "foundations" or data["values"] == "in_text"


def grounded(evidence: str, doc: str) -> bool:
    """Is the evidence phrase on the page? The research gate's own overlap rule (a non-Latin phrase grounds by
    character bigrams). Recorded on every accepting verdict; it never decides acceptance.
    """
    if not evidence.strip():
        return False
    from agent.actions.research_gate_actions import _overlap_grounded

    if _overlap_grounded(evidence, doc):
        return True
    if re.search(r"[a-z]{4,}", evidence.lower()):
        return False
    s = re.sub(r"\s+", "", evidence)
    grams = {s[i : i + 2] for i in range(len(s) - 1)}
    if len(grams) < 4:
        return False
    t = re.sub(r"\s+", "", doc)
    return sum(1 for g in grams if g in t) / len(grams) >= 0.6


def decide(data: dict, tried: list[dict], cs: CharterSet) -> dict:
    """The booked review from the data review + the charter verdicts gathered so far.

    `tried` rows: {"charter", "fit", "evidence", "reason", "grounded", "data_bar_met"}. The FIRST row with a
    core/transfer fit whose data bar is met accepts. With none: a measured charter's subject fit on a paper
    whose values are not in its text is a DATA denial (data_not_in_text / no_usable_data: the subject serves the
    corpus); otherwise corpus_fit."""
    accepting = next(
        (t for t in tried if t["fit"] in ("core", "transfer") and t["data_bar_met"]),
        None,
    )
    review = {
        "summary": data["summary"],
        "issues": list(data["issues"]),
        "document_form": data["document_form"],
    }
    if accepting:
        return {**review, "status": "accepted", "deny_category": "", "accepted_by": accepting["charter"],
                "fit": accepting["fit"]}  # fmt: skip
    subject_fit = any(t["fit"] in ("core", "transfer") for t in tried)
    if subject_fit:
        cat = (
            "data_not_in_text"
            if data["values"] == "graphical_only"
            else "no_usable_data"
        )
    else:
        cat = "corpus_fit"
    reasons = [f"{t['charter']}: {t['reason']}" for t in tried if t.get("reason")]
    return {**review, "status": "denied", "deny_category": cat, "accepted_by": "", "fit": "",
            "issues": (review["issues"] + reasons)[:20]}  # fmt: skip
