"""One copy of each work in the corpus (operator rulings 2026-10-09 and 2026-10-15).

WHY. A work can reach the databank under two identities that identifier dedup cannot see: a
preprint beside its journal DOI, a title-keyed record beside the DOI record, a malformed or mistyped
DOI, an issue DOI, a second repository copy of a thesis. The 2026-10-09 sweep found 11 accepted
copies of 10 papers (a moss paper packed three times); 2026-10-15 found a twelfth, a title-keyed
record that a one-off backfill later gave the DOI record's DOI. The normalized TITLE and the
normalized DOI see all of them.

FLAG, THEN JAIL. The second identity is flagged `duplicate_of: <keeper>` (every lane, the milestones
and every corpus build skip it), and every file derived from its document moves to
<corpus>/quarantine/duplicate/<key>/<stamp>/ (identity.quarantine), so only the keeper's copy stays
in the proper corpus. The record stays; `duplicate_jail` keeps the cleared pointers' prior values,
and `release` puts the files and pointers back (`distinct_from` then keeps the pair apart for good).

ONE RULE, THREE CALLERS: intake (scholarly_actions.action_merge_candidates: a new candidate whose
twin is already held, or arrives in the SAME batch, is flagged and never fetched), the controller's
supervise cycle (`sweep`: twins that arrived by any other path -- operator tools, backfills), and
tools/duplicates.py (the operator's view, sweep and release).

NEVER AUTOMATICALLY A SWAP. When an existing flag points at a keeper that holds LESS of the work than
the flagged copy (fewer of: a document, an acceptance, a pack), nothing moves; the group is reported
for a ruling. A keeper is only chosen by rank for a group nobody has flagged yet.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent import identity as I
from agent.databank import USABLE_EXTRACTION

logger = logging.getLogger(__name__)

#: Shorter titles ("Raman spectroscopy of gypsum") are shared by different works.
TITLE_MIN_CHARS = 40
#: Fields the jail clears (each points at, or describes, a moved file); their prior values are kept.
PAPERS_POINTERS = ("pdf_path", "dataset_path", "figtext_path", "pack_status")
EXTRACTION_POINTERS = ("md_path", "md_en_path", "extraction_status")
JAILED_PACK_STATUS = "pack_skipped_duplicate"
JAILED_EXTRACTION_STATUS = "duplicate"


def title_fingerprint(title: Any) -> str:
    """Normalized title, or "" when it is too short to identify a paper."""
    text = " ".join(str(title or "").lower().split())
    # Punctuation varies between sources for the same paper (en-dash vs
    # hyphen, curly vs straight quotes), so it cannot participate.
    text = "".join(c for c in text if c.isalnum() or c.isspace())
    text = " ".join(text.split())
    return text if len(text) >= TITLE_MIN_CHARS else ""


def normalized_doi(doi: Any) -> str:
    """Case, resolver prefix and doubled slashes removed (10.46717//IGJ... is 10.46717/igj...); "" when
    not a DOI. Never a prefix match: an issue DOI legitimately prefixes every article in the issue.
    """
    d = str(doi or "").strip().lower()
    d = re.sub(r"^(https?://)?(dx\.)?doi\.org/|^doi:\s*", "", d)
    d = re.sub(r"/{2,}", "/", d).rstrip(".,;")
    return d if d.startswith("10.") and "/" in d else ""


def eligible(rec: dict) -> bool:
    """A record that can be a twin: supplement children share their parent's title by design."""
    return rec.get("record_kind") != "supplement"


def holding(rec: dict) -> int:
    """How much of the work a record carries: 3 a pack, 2 an acceptance, 1 a document, 0 nothing. A jailed
    record is judged by what it held before the jail."""
    jail = rec.get("duplicate_jail") or {}
    view = {**rec, **(jail.get("prior") or {})}
    accepted = view.get("review_status") == "accepted"
    if accepted and view.get("pack_status") == "packed":
        return 3
    if accepted:
        return 2
    if view.get("pdf_path") or view.get("extraction_status") in USABLE_EXTRACTION:
        return 1
    return 0


#: DOI registrants of preprint servers and repositories: beside its journal version, a deposit is the copy.
_DEPOSIT_PREFIXES = (
    "10.21203/", "10.20944/", "10.26434/", "10.1101/", "10.31219/", "10.48550/", "10.22541/",
    "10.2139/", "10.13140/", "10.5281/", "10.6084/", "10.17863/", "10.5282/", "10.17169/",
    "10.7282/", "10.1184/",
)  # fmt: skip


def keeper_rank(key: str, rec: dict) -> tuple:
    """Which of several unflagged twins keeps the work: the most held, then a fetched PDF, an OA PDF, a
    journal (not deposit) DOI, a key that IS the clean DOI (not `...414008.`), any DOI identity, any DOI;
    the key last, so the choice is deterministic."""
    doi = normalized_doi(rec.get("doi"))
    return (
        holding(rec),
        bool(rec.get("pdf_path")),
        rec.get("access_status") == "oa_pdf",
        bool(doi) and not doi.startswith(_DEPOSIT_PREFIXES),
        bool(doi) and key == "doi_" + doi.replace("/", "_"),
        key.startswith("doi_"),
        bool(doi),
        key,
    )


def _distinct(a: str, ra: dict, b: str, rb: dict) -> bool:
    return b in (ra.get("distinct_from") or []) or a in (rb.get("distinct_from") or [])


#: A supplementary-information DOI carries its article's title (ACS `.s001`, figshare deposits, `-sup-`
#: files): never the article's twin. Measured 2026-10-15: two articles would have been flagged as
#: copies of their own SI and never fetched.
_SI_DOI = re.compile(r"\.s\d{3}$|figshare|[.-]sup(p|pl)?[-._]?\d+$", re.IGNORECASE)


def _year(rec: dict) -> int | None:
    m = re.match(r"\s*(\d{4})", str(rec.get("year") or ""))
    return int(m.group(1)) if m else None


def compatible(a: str, ra: dict, b: str, rb: dict, signal: str) -> bool:
    """May two records sharing `signal` ("title" or "doi") be one work? A normalized DOI is the work. A
    title is evidence only when neither is a supplement DOI and their years (when both known) are within
    one: the same title years apart is a recurring editorial ("Raman spectroscopy in art and
    archaeology", 2004/2006/2010), a book and a later review of it, or a talk after the paper.
    """
    if _distinct(a, ra, b, rb):
        return False
    if signal == "doi":
        return True
    if any(_SI_DOI.search(normalized_doi(r.get("doi"))) for r in (ra, rb)):
        return False
    ya, yb = _year(ra), _year(rb)
    return ya is None or yb is None or abs(ya - yb) <= 1


class TwinIndex:
    """title fingerprint / normalized DOI -> the key that keeps the work. Built from the databank (flagged
    records are left out: their keeper is indexed), then grown with `add` as a batch is merged, so two
    copies arriving TOGETHER are caught too (the gap that let 2026-08-27's pair in)."""

    def __init__(self, databank: dict) -> None:
        self.databank = databank
        self.by_title: dict[str, str] = {}
        self.by_doi: dict[str, str] = {}
        for key, rec in databank.items():
            if eligible(rec) and not rec.get("duplicate_of"):
                self._offer(key, rec)

    def _offer(self, key: str, rec: dict) -> None:
        for index, sig in ((self.by_title, title_fingerprint(rec.get("title"))),
                           (self.by_doi, normalized_doi(rec.get("doi")))):  # fmt: skip
            if not sig:
                continue
            held = index.get(sig)
            if held is None or keeper_rank(key, rec) > keeper_rank(
                held, self.databank.get(held) or {}
            ):
                index[sig] = key

    def add(self, key: str, rec: dict) -> None:
        """Index a record just merged (a candidate that is not itself a duplicate)."""
        if eligible(rec) and not rec.get("duplicate_of"):
            for index, sig in ((self.by_title, title_fingerprint(rec.get("title"))),
                               (self.by_doi, normalized_doi(rec.get("doi")))):  # fmt: skip
                if sig:
                    index.setdefault(sig, key)

    def find(self, key: str, rec: dict) -> tuple[str, str]:
        """(twin key, which signal) for a record, or ("", "")."""
        if not eligible(rec):
            return "", ""
        for index, sig, kind in ((self.by_doi, normalized_doi(rec.get("doi")), "doi"),
                                 (self.by_title, title_fingerprint(rec.get("title")), "title")):  # fmt: skip
            twin = index.get(sig) if sig else None
            if twin and twin != key:
                if compatible(key, rec, twin, self.databank.get(twin) or {}, kind):
                    return twin, kind
        return "", ""


def twin_groups(databank: dict) -> list[list[str]]:
    """Every set of eligible records joined by a `compatible` shared title or normalized DOI, or by a
    `duplicate_of` link (an earlier ruling stands), size >= 2."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        if a != b and not _distinct(a, databank.get(a) or {}, b, databank.get(b) or {}):
            parent[find(a)] = find(b)

    buckets: dict[tuple[str, str], list[str]] = {}
    for key, rec in databank.items():
        if not eligible(rec):
            continue
        for sig in (
            ("title", title_fingerprint(rec.get("title"))),
            ("doi", normalized_doi(rec.get("doi"))),
        ):
            if sig[1]:
                buckets.setdefault(sig, []).append(key)
        target = rec.get("duplicate_of")
        if target and eligible(databank.get(target) or {}):
            union(key, target)
    for (
        signal,
        _,
    ), keys in buckets.items():  # pairwise: a bucket is two or three records
        for i, a in enumerate(keys):
            for b in keys[i + 1 :]:
                if compatible(a, databank[a], b, databank[b], signal):
                    union(a, b)
    groups: dict[str, list[str]] = {}
    for key in parent:
        groups.setdefault(find(key), []).append(key)
    return [sorted(g) for g in groups.values() if len(g) >= 2]


def plan(databank: dict) -> list[dict]:
    """What the rule asks of each twin group, one item per copy: {"key", "keeper", "action", "why"}.

    keep  flagged already (an earlier ruling stands, at the keeper it names); the jail step moves
          whatever files the copy still holds
    flag  a new twin of the group's keeper: flag it, then jail its files
    hold  needs a ruling, nothing moves: the copy holds more of the work than its keeper
    """
    out = []
    for group in twin_groups(databank):
        recs = {k: databank.get(k) or {} for k in group}
        flagged = {k for k, r in recs.items() if r.get("duplicate_of")}
        unflagged = [k for k in group if k not in flagged]
        # an earlier keeper stands; among several (now joined by a new twin) the rank decides
        kept = [
            k
            for k in unflagged
            if any(recs[f].get("duplicate_of") == k for f in flagged)
        ]
        keeper = max(
            kept or unflagged, key=lambda k: keeper_rank(k, recs[k]), default=""
        )
        for k in group:
            r = recs[k]
            if k == keeper:
                continue
            if k in flagged:
                own = r["duplicate_of"]
                if holding(r) > holding(databank.get(own) or {}):
                    out.append({"key": k, "keeper": own, "action": "hold",
                                "why": f"the copy holds more of the work ({holding(r)}) than its keeper "
                                       f"({holding(databank.get(own) or {})})"})  # fmt: skip
                else:
                    out.append({"key": k, "keeper": own, "action": "keep", "why": ""})
                continue
            kr = recs[keeper]
            signal = _shared_signal(k, r, keeper, kr)
            # Two never-fetched catalog entries cost nothing until one is fetched; the sweep acts once a
            # document or a verdict exists on either side (intake still flags at arrival).
            if not signal or not (holding(r) or holding(kr)):
                continue
            if holding(r) > holding(kr):
                out.append({"key": k, "keeper": keeper, "action": "hold",
                            "why": f"same {signal} as {keeper}, but the copy holds more of the work"})  # fmt: skip
            else:
                out.append(
                    {
                        "key": k,
                        "keeper": keeper,
                        "action": "flag",
                        "why": f"same {signal} as {keeper}",
                    }
                )
    return out


def _shared_signal(a: str, ra: dict, b: str, rb: dict) -> str:
    """The signal two records share AND that makes them one work ("doi" first), or ""."""
    for signal, sig in (
        ("doi", normalized_doi),
        ("title", lambda r: title_fingerprint(r.get("title"))),
    ):
        x = sig(ra.get("doi")) if signal == "doi" else sig(ra)
        y = sig(rb.get("doi")) if signal == "doi" else sig(rb)
        if x and x == y and compatible(a, ra, b, rb, signal):
            return signal
    return ""


def flag_row(rec: dict, keeper: str, why: str, by: str, now: str) -> dict:
    """The papers-side row that takes a copy out of every lane (the full record: last-row-replaces)."""
    return {
        **rec,
        "duplicate_of": keeper,
        "duplicate_flag": {"why": why, "at": now, "by": by},
    }


def jail_paths(
    root: str | Path, key: str, rec: dict, keeper: str, keeper_rec: dict
) -> list[Path]:
    """Everything derived from the copy's document that a jail moves -- never a file the keeper's own record
    points at (a shared PDF stays with the keeper). The pointers an earlier jail cleared count too (its
    `prior`): a jail stopped before its move finds its files again."""
    ours = set(I.derived_paths(root, keeper, keeper_rec))
    pointers = (rec.get("duplicate_jail") or {}).get("prior") or {}
    return [p for p in I.derived_paths(root, key, {**rec, **pointers}) if p not in ours]


def jail_rows(
    rec: dict, keeper: str, q_rel: str, files: int, now: str
) -> tuple[dict, dict]:
    """(extraction row, papers row) after a jail: pointers cleared, their prior values kept (the FIRST
    jail's: a later one only catches what a lane booked after the flag)."""
    jail = dict(rec.get("duplicate_jail") or {})
    # empty values too: a release must put back "" where the jail wrote pack_skipped_duplicate
    prior = jail.get("prior") or {
        f: rec.get(f) or "" for f in (*PAPERS_POINTERS, *EXTRACTION_POINTERS)
    }
    jail.update(keeper=keeper, prior=prior,
                jails=[*(jail.get("jails") or []), {"path": q_rel, "at": now, "files": files}])  # fmt: skip
    ext = {
        **rec,
        "md_path": "",
        "md_en_path": "",
        "extraction_status": JAILED_EXTRACTION_STATUS,
    }
    papers = {**rec, "pdf_path": "", "dataset_path": "", "figtext_path": "", "pack_status": JAILED_PACK_STATUS,
              "duplicate_jail": jail}  # fmt: skip
    return ext, papers


async def apply(
    effects: Any, root: str, databank: dict, items: list[dict], by: str
) -> dict:
    """Flag what `plan` says to flag, then jail every flagged copy that still holds files. Rows go in the
    safe order: the flag first, then the papers row (the pointers cleared, the jail's directory on record),
    then the files move, then the extraction row. The jail is on record before a file moves, so a stop
    anywhere leaves nothing in quarantine that a release cannot find: a release restores what each recorded
    jail in fact holds, and the next sweep moves what a stopped jail left behind. The flag keeps the copy
    from every lane; the papers row also clears the PDF path. (The extraction row first left the copy's PDF
    path beside the non-terminal `duplicate` status, and OCR took it; the move first left files in
    quarantine with no row naming them.)
    """
    from agent.databank import append_extraction_records, append_records

    now = datetime.now(timezone.utc).isoformat()
    report = {"flagged": [], "jailed": [], "held": [], "files": 0}
    for it in items:
        key, keeper = it["key"], it["keeper"]
        if it["action"] == "hold":
            report["held"].append(it)
            continue
        rec = dict(databank.get(key) or {})
        if it["action"] == "flag":
            rec = flag_row(rec, keeper, it["why"], by, now)
            await append_records(effects, [rec])
            databank[key] = rec
            report["flagged"].append(it)
        moved = jail_paths(root, key, rec, keeper, databank.get(keeper) or {})
        if not moved:
            continue
        q = I.quarantine_dir(root, key, kind="duplicate")
        q_rel, n = os.path.relpath(q, root), len(moved)
        ext, papers = jail_rows(rec, keeper, q_rel, n, now)
        # the jail on record before a file moves
        await append_records(effects, [papers])
        why = rec.get("duplicate_flag", {}).get("why") or it.get("why", "")
        I.quarantine(
            root,
            key,
            rec,
            {"keeper": keeper, "why": why, "by": by, "at": now},
            kind="duplicate",
            only=moved,
            into=q,
        )
        await append_extraction_records(effects, [ext])
        databank[key] = {**papers, **{f: ext[f] for f in EXTRACTION_POINTERS}}
        report["jailed"].append(
            {"key": key, "keeper": keeper, "path": q_rel, "files": n}
        )
        report["files"] += n
    return report


async def sweep(effects: Any, databank: dict, by: str) -> dict:
    """The supervise cycle's pass: flag new twins and jail what flagged copies still hold. Idempotent --
    a quiet corpus costs one grouping pass and a few stats."""
    root = str(getattr(effects, "working_directory", "") or "")
    if not root:
        return {"flagged": [], "jailed": [], "held": [], "files": 0}
    report = await apply(effects, root, databank, plan(databank), by)
    for it in report["flagged"]:
        logger.warning(
            "duplicates: %s flagged as a copy of %s (%s)",
            it["key"],
            it["keeper"],
            it["why"],
        )
    for it in report["jailed"]:
        logger.warning(
            "duplicates: %s jailed (%d files) -> %s", it["key"], it["files"], it["path"]
        )
    return report


async def release(effects: Any, key: str, by: str) -> dict:
    """Undo a wrong flag: move back what each recorded jail in fact holds (a jail stopped before its move
    holds nothing: its files never left), restore the pointers, drop the flag, and record the pair as
    distinct so no sweep joins them again. Refuses (changes nothing) when a destination exists.
    """
    from agent.databank import append_extraction_records, append_records, read_databank

    root = str(getattr(effects, "working_directory", "") or "")
    rec = dict((await read_databank(effects)).get(key) or {})
    keeper = rec.get("duplicate_of") or ""
    if not keeper:
        return {"key": key, "released": False, "why": "not flagged"}
    jail = rec.get("duplicate_jail") or {}
    moves = []
    for j in jail.get("jails") or []:
        base = Path(root) / j["path"]
        for src in sorted(
            p for p in base.rglob("*") if p.is_file() and p.name != "why.json"
        ):
            moves.append((src, Path(root) / src.relative_to(base)))
    clash = [str(d) for _, d in moves if d.exists()]
    if clash:
        return {
            "key": key,
            "released": False,
            "why": f"{len(clash)} destination(s) exist",
            "clash": clash[:5],
        }
    for src, dst in moves:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
    now = datetime.now(timezone.utc).isoformat()
    prior = jail.get("prior") or {}
    distinct = sorted({*(rec.get("distinct_from") or []), keeper})
    restored = {**rec, **prior, "distinct_from": distinct,
                "duplicate_released": {"was_of": keeper, "at": now, "by": by, "files": len(moves)}}  # fmt: skip
    for f in ("duplicate_of", "duplicate_flag", "duplicate_jail"):
        restored.pop(
            f, None
        )  # full rows replace the last ones: an absent field is gone
    await append_extraction_records(
        effects, [restored]
    )  # the record's extraction view first
    await append_records(effects, [restored])
    return {"key": key, "released": True, "files": len(moves), "was_of": keeper}
