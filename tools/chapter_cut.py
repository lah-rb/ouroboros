#!/usr/bin/env python3
"""Cut an oversize document down to the chapters worth keeping, provenance kept.

DESIGN (operator, 2026-09-18; built 2026-10-07): documents over every seat get
a per-chapter keep/drop decision. The EMITTER sees ONE document with the
dropped chapters cut and a provenance record of what was cut (auditability; no
training-side difference between one-doc-with-gaps and several docs).
Translation then translates only what is kept, and the pack windows only that.

  units  split the markdown at its headings into numbered UNITS (consecutive
         headings merged so a document has at most ~80) and write a TSV the
         reviewing agent reads: unit, lines, chars, est. tokens, headings,
         tables, images, plus the markdown's sha256 (a plan binds to it).
  apply  take a plan {paper_key, md_sha256, units: [{unit, keep, category,
         reason}]} and:
           - write the reduced markdown in place (cut runs become one short
             "[Section omitted from this corpus copy: ...]" line);
           - move the original to databank/markdown/_chapter_cut/<key>.md;
           - write databank/chapter_cuts/<key>.json (kept and cut units,
             headings, sizes, categories, reasons, the original's sha256);
           - move figures referenced ONLY in cut units to
             databank/figures/_chapter_cut/<key>/ (fig_review reads every PNG
             in the paper's folder, so this is what stops them being read);
           - append the extraction row: figure_count = figures kept, a
             chapter_cut summary, and a parked (curate_oversize) document
             re-armed to extracted / extract_lingual for curation.
         Refuses when the markdown no longer matches the plan's sha256, when a
         translation exists or is in progress, or when a plan keeps nothing.

  SPLIT HANDLING (operator, 2026-10-07): a document whose text is corpus
  material but whose bulk is data tables keeps the text and STAGES the data.
  A unit with "keep": "dataset" leaves the text under its own marker
  ("[Section moved to the dataset staging: ...]"); a plan-level
  "table_split_min_chars" moves every <table> at least that long out of the
  kept text ("[Table Tnnn moved to the dataset staging: caption]"). Both land
  in mineral-refs/_dataset_staging/<key>/ (unit_NN.md + cited figures,
  tables.jsonl, README.md): a potential dataset, in no training build.

  PER-TABLE STAGING (operator, 2026-10-08): a plan-level "dataset_tables"
  lists table ids (the first 12 hex of the table HTML's sha256, as `units`
  lists them in <key>.tables.jsonl) that move to the staging whatever their
  size -- the reviewer decides per table whether it serves best as stage 1
  text (kept inline) or stage 2 dataset material (recall training). It
  combines with table_split_min_chars; a listed id that is not in the kept
  text (unknown, or inside a cut or dataset unit) refuses the plan.

  COLLECTIONS (2026-10-11): a proceedings volume or journal issue stored
  under ONE article's record is cut to that article. `units --max-units N
  --min-chars 1` splits at every heading so the cut follows the article's own
  boundaries; the plan then carries "granularity" (apply re-splits the same
  way, or its unit numbers mean nothing) and "figures": "referenced_only"
  (every figure the kept text does not reference moves aside, the other
  papers' unreferenced PNGs included).

    .venv/bin/python tools/chapter_cut.py units --key K --out DIR   # + tables.jsonl
    .venv/bin/python tools/chapter_cut.py apply --plan PLAN.json            # dry run
    .venv/bin/python tools/chapter_cut.py apply --plan PLAN.json --apply
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import os
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

WORKSPACE = Path(os.path.expanduser("~/corpora/ouroboros-spectra"))
MAX_UNITS = 80
MIN_UNIT_CHARS = 15000
CHARS_PER_TOKEN = 3.3
_HEADING = re.compile(r"^#{1,6}\s")
_IMG = re.compile(r"figures/[^/\"')\s]+/([^\"')\s]+\.png)")
_TABLE = re.compile(r"<table", re.I)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def split_units(
    md: str, max_units: int = MAX_UNITS, min_chars: int = MIN_UNIT_CHARS
) -> list[dict]:
    """Units = runs of the markdown that start at a heading line, merged forward
    until each holds at least max(min_chars, len/max_units) characters. Units
    tile the document exactly: concatenating their text gives md back."""
    lines = md.splitlines(keepends=True)
    starts = [0] + [i for i, ln in enumerate(lines) if i and _HEADING.match(ln)]
    pieces = []  # (line_start, line_end)
    for a, b in zip(starts, starts[1:] + [len(lines)]):
        if b > a:
            pieces.append((a, b))
    floor = max(min_chars, len(md) // max_units)
    merged: list[list[int]] = []
    for a, b in pieces:
        size = sum(len(x) for x in lines[a:b])
        if merged and merged[-1][2] < floor:
            merged[-1][1] = b
            merged[-1][2] += size
        else:
            merged.append([a, b, size])
    if (
        len(merged) > 1 and merged[-1][2] < floor // 3
    ):  # a tiny tail joins its predecessor
        merged[-2][1] = merged[-1][1]
        merged[-2][2] += merged[-1][2]
        merged.pop()
    units, offset = [], 0
    for n, (a, b, _) in enumerate(merged, 1):
        text = "".join(lines[a:b])
        heads = [ln.strip() for ln in lines[a:b] if _HEADING.match(ln)]
        units.append({
            "unit": n, "line_start": a + 1, "line_end": b, "char_start": offset,
            "char_end": offset + len(text), "chars": len(text),
            "est_tokens": int(len(text) / CHARS_PER_TOKEN), "headings": heads,
            "tables": len(_TABLE.findall(text)), "images": sorted(set(_IMG.findall(text))),
        })  # fmt: skip
        offset += len(text)
    return units


def granularity(spec: dict | None) -> dict:
    """split_units' knobs from a plan's (or the CLI's) `granularity`: the
    defaults unless set. A plan made on a finer split must be APPLIED on the
    same split -- its unit numbers mean nothing on another."""
    spec = spec or {}
    return {
        "max_units": int(spec.get("max_units") or MAX_UNITS),
        "min_chars": int(spec.get("min_chars") or MIN_UNIT_CHARS),
    }


def write_units(md: str, out_tsv: Path, gran: dict | None = None) -> list[dict]:
    units = split_units(md, **granularity(gran))
    with open(out_tsv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(
            [
                "unit",
                "line_start",
                "line_end",
                "chars",
                "est_tokens",
                "tables",
                "images",
                "headings",
            ]
        )
        for u in units:
            w.writerow([u["unit"], u["line_start"], u["line_end"], u["chars"], u["est_tokens"], u["tables"],
                        len(u["images"]), " | ".join(h[:120] for h in u["headings"][:12])
                        + (f" | (+{len(u['headings']) - 12} more)" if len(u["headings"]) > 12 else "")])  # fmt: skip
    return units


REFERENCES_MARKER = "\n\n[References omitted from this corpus copy]\n\n"


def strip_references(text: str) -> tuple[str, int, int]:
    """(text, chars removed, sections) with every reference-list section of ONE
    kept unit replaced by one marker line (agent/bibliography.py's spans, nested
    ones merged)."""
    from agent.bibliography import bibliography_spans

    merged: list[list[int]] = []
    for a, b in sorted(bibliography_spans(text)):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    if not merged:
        return text, 0, 0
    parts, pos = [], 0
    for a, b in merged:
        parts += [text[pos:a], REFERENCES_MARKER]
        pos = b
    parts.append(text[pos:])
    return "".join(parts), sum(b - a for a, b in merged), len(merged)


def reduce(
    md: str,
    units: list[dict],
    keep: set[int],
    key: str,
    dataset: frozenset = frozenset(),
    references: bool = False,
) -> tuple[str, dict]:
    """The reduced markdown and its provenance record. Units in `dataset` leave
    the text like cut ones, under their own marker: their content goes to the
    dataset staging (apply_plan), not away.

    `references`: strip each KEPT UNIT's reference lists, unit by unit
    (2026-10-15). Stripped from the joined text, a "## References" span ran past
    the marker of a cut chapter into the next kept unit and deleted it as
    references: a CIGSn thesis lost its Chapter 4 results (61k chars) and a
    calcium-ion battery thesis three kept units. A list never crosses a unit."""
    out, cut, kept = [], [], []
    run: list[dict] = []
    removed = sections = 0

    def flush():
        if not run:
            return
        first = next((h for u in run for h in u["headings"]), "")
        label = re.sub(r"^#+\s*", "", first)[:120] or "untitled section"
        more = f" and {len(run) - 1} following unit(s)" if len(run) > 1 else ""
        where = (
            "moved to the dataset staging"
            if run[0]["unit"] in dataset
            else "omitted from this corpus copy"
        )
        out.append(f"\n\n[Section {where}: {label}{more}]\n\n")
        run.clear()

    for u in units:
        text = md[u["char_start"] : u["char_end"]]
        if u["unit"] in keep:
            flush()
            if references:
                text, n_chars, n_sections = strip_references(text)
                removed += n_chars
                sections += n_sections
            out.append(text)
            kept.append(u)
        else:
            if run and (run[0]["unit"] in dataset) != (u["unit"] in dataset):
                flush()
            run.append(u)
            cut.append(u)
    flush()
    prov = {
        "paper_key": key, "original_sha256": sha256(md), "original_chars": len(md),
        "kept_units": [u["unit"] for u in kept], "cut_units": [u["unit"] for u in cut],
        "kept_tokens": sum(u["est_tokens"] for u in kept), "cut_tokens": sum(u["est_tokens"] for u in cut),
        "dataset_units": sorted(dataset & {u["unit"] for u in cut}),
    }  # fmt: skip
    if sections:
        prov["references_removed_chars"] = removed
        prov["references_removed_sections"] = sections
    return re.sub(r"\n{4,}", "\n\n\n", "".join(out)), prov


_TABLE_BLOCK = re.compile(r"<table\b.*?</table>", re.S | re.I)


def _triage_sha(html: str) -> str:
    from agent.actions.table_triage_actions import _sha

    return _sha(html)


_CAPTION = re.compile(
    r"^(?:\*\*)?(?:Table|Tableau|Tabla|Tabelle|Tabela|Tab\.)\s*[A-Z]?[\dIVX]", re.I
)


def table_id(html: str) -> str:
    """A table's id in a plan: the first 12 hex of its HTML's sha256. Kept
    units are verbatim, so the id survives the cut."""
    return hashlib.sha256(html.encode("utf-8")).hexdigest()[:12]


def list_tables(md: str, units: list[dict]) -> list[dict]:
    """Every table in document order, for the reviewer: id, unit, size,
    caption guess and the first rows as plain text."""
    out = []
    for n, m in enumerate(_TABLE_BLOCK.finditer(md), 1):
        html = m.group(0)
        unit = next(
            (u["unit"] for u in units if u["char_start"] <= m.start() < u["char_end"]),
            0,
        )
        rows = re.findall(r"<tr\b.*?</tr>", html, re.S | re.I)
        cells = [
            " | ".join(
                re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", c)).strip()
                for c in re.findall(r"<t[dh]\b.*?</t[dh]>", r, re.S | re.I)
            )
            for r in rows[:4]
        ]
        out.append({
            "n": n, "id": table_id(html), "unit": unit, "chars": len(html), "rows": len(rows),
            "cols": max((len(re.findall(r"<t[dh]\b", r, re.I)) for r in rows), default=0),
            "caption": table_caption(md[max(0, m.start() - 1500) : m.start()]),
            "first_rows": " // ".join(cells)[:400],
        })  # fmt: skip
    return out


def table_caption(before: str) -> str:
    """A moved table's caption: the nearest "Table N ..." line in the text
    just before it, else the nearest line of text (page separators, markers
    and bare markup skipped -- a "---" caption is what OCR'd page-top tables
    got first)."""
    lines = []
    for ln in reversed(before.splitlines()):
        ln = re.sub(r"<[^>]+>", " ", re.sub(r"^#+\s*", "", ln.strip())).strip()
        if (
            not ln
            or ln == "---"
            or ln.startswith("[Table T")
            or not re.search(r"[A-Za-zÀ-ÿ]{3}", ln)
        ):
            continue
        if _CAPTION.match(ln):
            return ln[:200]
        lines.append(ln)
    return lines[0][:200] if lines else ""


def split_tables(
    text: str, min_chars: int, ids: frozenset[str] = frozenset()
) -> tuple[str, list[dict]]:
    """Move every table of at least `min_chars` (0: no size rule) and every
    table whose id is in `ids` out of the text: each leaves a one-line marker
    naming its staging id and its caption (the last non-empty line before
    it), and comes back as a record for the dataset staging."""
    out, tables, pos = [], [], 0
    for m in _TABLE_BLOCK.finditer(text):
        html = m.group(0)
        if not ((min_chars and len(html) >= min_chars) or table_id(html) in ids):
            continue
        cap = table_caption(text[max(0, m.start() - 1500) : m.start()])
        heads = re.findall(r"^#{1,6} .*$", text[: m.start()], re.M)
        rows = re.findall(r"<tr\b.*?</tr>", html, re.S | re.I)
        tid = f"T{len(tables) + 1:03d}"
        tables.append({
            "id": tid, "table_id": table_id(html), "caption": cap,
            "section": heads[-1].strip()[:200] if heads else "",
            "chars": len(html), "rows": len(rows),
            "cols": max((len(re.findall(r"<t[dh]\b", r, re.I)) for r in rows), default=0),
            # the caption is a guess (some theses caption BELOW the table):
            # the text on both sides lets a parser settle it
            "text_before": text[max(0, m.start() - 400) : m.start()].strip(),
            "text_after": text[m.end() : m.end() + 400].strip(), "html": html,
        })  # fmt: skip
        out += [
            text[pos : m.start()],
            f"[Table {tid} moved to the dataset staging: {cap or 'untitled'}]",
        ]
        pos = m.end()
    out.append(text[pos:])
    return "".join(out), tables


def remap_triage(sidecar: dict, new_md: str) -> dict:
    """The table-triage sidecar re-indexed onto the cut document.

    Corrections apply by table INDEX while the table keeps its sha
    (table_triage_actions.apply_corrections); a cut shifts every index after
    it, so without this each correction would silently stop applying. Kept
    tables are verbatim, so each entry follows its sha to the table's new
    index (duplicates in order); entries of tables that left the text drop."""
    from agent.actions.table_triage_actions import _sha, doc_tables

    pool: dict[str, list[dict]] = {}
    for e in sidecar.get("tables") or []:
        pool.setdefault(e.get("sha", ""), []).append(e)
    tables = []
    for t in doc_tables(new_md):
        if pool.get(t["sha"]):
            tables.append({**pool[t["sha"]].pop(0), "index": t["index"]})
    return {
        **sidecar, "doc_sha": _sha(new_md), "tables": tables,
        "chapter_cut": {"from_doc_sha": sidecar.get("doc_sha"), "entries_before": len(sidecar.get("tables") or []),
                        "entries_after": len(tables)},
    }  # fmt: skip


def corrected(text: str, by_sha: dict[str, str]) -> str:
    """`text` with every table that has an applied triage correction replaced
    by it (matched by the OCR table's sha)."""
    return _TABLE_BLOCK.sub(
        lambda m: by_sha.get(_triage_sha(m.group(0)), m.group(0)), text
    )


def write_staging(
    root: Path,
    key: str,
    title: str,
    md: str,
    units: list[dict],
    dataset_units: list[int],
    tables: list[dict],
    plan: dict,
    fig_dir: Path | None = None,
    corrections: dict[str, str] | None = None,
) -> Path:
    """Databank-independent staging of a document's data: the moved units as
    markdown (with copies of the figures they cite), every moved table as one
    JSON record, and a README."""
    d = root / key[:120]
    d.mkdir(parents=True, exist_ok=True)
    for u in units:
        if u["unit"] in dataset_units:
            (d / f"unit_{u['unit']:02d}.md").write_text(
                corrected(md[u["char_start"] : u["char_end"]], corrections or {}),
                encoding="utf-8",
            )
            for f in u["images"]:
                if fig_dir and (fig_dir / f).exists():
                    (d / "figures").mkdir(exist_ok=True)
                    shutil.copy2(fig_dir / f, d / "figures" / f)
    with open(d / "tables.jsonl", "w", encoding="utf-8") as fh:
        for t in tables:
            fix = (corrections or {}).get(_triage_sha(t["html"]))
            rec = {**t, "triage_corrected": bool(fix)} | (
                {"html_ocr": t["html"], "html": fix} if fix else {}
            )
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    rows = sum(t["rows"] for t in tables)
    (d / "README.md").write_text(
        f"# Potential dataset: {' '.join(title.split())}\n\n"
        f"Source: `{key}` (corpus markdown), staged {datetime.now(timezone.utc).date()} by tools/chapter_cut.py "
        f"(operator ruling: split handling -- the text goes to the corpus, the tables come here).\n\n"
        f"- {len(dataset_units)} whole unit(s) moved (unit_NN.md): {', '.join(map(str, dataset_units)) or 'none'}\n"
        f"- {len(tables)} table(s) moved from kept text ("
        + (
            f"size rule >= {plan['table_split_min_chars']} chars"
            if plan.get("table_split_min_chars")
            else "no size rule"
        )
        + (
            f"; {len(plan['dataset_tables'])} picked by the reviewer"
            if plan.get("dataset_tables")
            else ""
        )
        + ") "
        f"(tables.jsonl: id, caption GUESS, section, rows, cols, text_before/text_after, html; ~{rows} rows in all;\n"
        f"  the caption is the nearest 'Table N' line above, else the nearest text line -- some documents caption\n"
        f"  below the table, so check text_after)\n"
        f"- the text carries a marker at each table's place: [Table Tnnn moved to the dataset staging: caption]\n"
        f"- {sum(1 for t in tables if (corrections or {}).get(_triage_sha(t['html'])))} table(s) carry their "
        f"page-image table-triage correction (html; the OCR original in html_ocr); unit markdown carries them in place\n\n"
        f"STATUS: potential dataset -- not parsed, not validated, not in any training build.\n\n"
        f"Notes: {plan.get('notes', '')}\n",
        encoding="utf-8",
    )
    return d


def orphan_figures(
    units: list[dict], keep: set[int], on_disk: set[str] | None = None
) -> list[str]:
    """Figures referenced in cut units and nowhere in kept ones. With `on_disk`
    (plan "figures": "referenced_only"), also every figure the text never
    references: a COLLECTION cut to one article (a proceedings volume) keeps
    hundreds of other papers' unreferenced PNGs otherwise, and fig_review
    reads every PNG in the paper's folder."""
    kept_imgs = {i for u in units if u["unit"] in keep for i in u["images"]}
    moved = {i for u in units if u["unit"] not in keep for i in u["images"]}
    if on_disk is not None:
        moved |= set(on_disk)
    return sorted(moved - kept_imgs)


def prune_figtext(ws: Path, key: str, moved: list[str]) -> int:
    """Move the READINGS of figures a cut moved aside out of the figtext
    sidecar (the whole original goes to databank/figtext/_chapter_cut/<key>.json,
    kept once). Returns the readings removed. Why: build_curator_doc appends
    every reading whose figure the text no longer references as an
    "Unanchored figure", so a cut document still carried the readings of its
    cut chapters -- one French thesis, cut to 45k tokens of text, reached the
    curator at 172k (138 cut figures, 171k chars of readings; 2026-10-11)."""
    path = ws / "databank" / "figtext" / f"{key}.json"
    if not moved or not path.exists():
        return 0
    data = json.loads(path.read_text(encoding="utf-8"))
    gone = set(moved)
    figs = data.get("figs") or []
    keep = [e for e in figs if str(e.get("fig") or "") not in gone]
    if len(keep) == len(figs):
        return 0
    aside = ws / "databank" / "figtext" / "_chapter_cut" / f"{key}.json"
    aside.parent.mkdir(parents=True, exist_ok=True)
    if not aside.exists():  # the FIRST original is the one kept
        shutil.copy2(path, aside)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps({**data, "figs": keep}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    os.replace(tmp, path)
    return len(figs) - len(keep)


async def apply_plan(
    plan: dict,
    ws: Path,
    apply: bool,
    effects=None,
    book: dict | None = None,
) -> dict:
    """`effects`: the caller's (a mission lane passes its own; the CLI makes one). `book`: extra fields for
    the extraction row the apply appends (agent/actions/oversize_cut.py books its verdict there).
    """
    from agent.actions.scholarly_actions import (
        EXTRACTION_PATH,
        _read_jsonl_records,
        append_extraction_records,
        read_databank,
    )
    from agent.actions.translation_actions import (
        _output_language_problem,
        foreign_label_problem,
    )
    from agent.effects.local import LocalEffects

    key = plan["paper_key"]
    fx = effects if effects is not None else LocalEffects(str(ws))
    rec = (await read_databank(fx)).get(key) or {}
    md_rel = rec.get("md_path") or f"databank/markdown/{key}.md"
    # target "en": a FINISHED translation is what the pack and the emitter
    # read, so the cut goes on the English (the source stays as it was)
    target = plan.get("target", "source")
    md_path = ws / md_rel
    if target == "en":
        md_path = md_path.with_suffix(".en.md")
        if not (rec.get("translated") and md_path.exists()):
            return {"key": key, "refused": "target en, but no finished translation"}
    md = md_path.read_text(encoding="utf-8")
    if sha256(md) != plan.get("md_sha256"):
        return {"key": key, "refused": "the markdown changed since the plan was made"}
    if target != "en":
        if rec.get("translated") or (ws / md_rel).with_suffix(".en.md").exists():
            return {
                "key": key,
                "refused": "a translation exists; cut its English (target en)",
            }
        if (ws / "databank" / "translations" / f"{key}.parts.jsonl").exists():
            return {"key": key, "refused": "a translation bank exists (in progress)"}
    units = split_units(md, **granularity(plan.get("granularity")))
    decisions = {int(u["unit"]): u for u in plan["units"]}
    if set(decisions) != {u["unit"] for u in units}:
        return {"key": key, "refused": "the plan's units do not match the document's"}
    keep = {n for n, d in decisions.items() if d.get("keep") is True}
    to_dataset = frozenset(
        n for n, d in decisions.items() if d.get("keep") == "dataset"
    )
    if not keep:
        return {
            "key": key,
            "refused": "the plan keeps nothing (deny the document instead)",
        }
    # Reference lists never train anything, and coarse units carry them into
    # kept text (a thesis's chapter bibliographies, an article's closing list):
    # each kept unit's reference-list sections become one line, unit by unit
    # (reduce's `references`; agent/bibliography.py, the shared definition).
    reduced, prov = reduce(md, units, keep, key, to_dataset, references=True)
    tables: list[dict] = []
    picked = frozenset(str(t) for t in plan.get("dataset_tables") or [])
    if picked:
        kept_ids = {table_id(m.group(0)) for m in _TABLE_BLOCK.finditer(reduced)}
        if picked - kept_ids:
            return {
                "key": key,
                "refused": "dataset_tables not in the kept text (unknown, or in a cut or "
                f"dataset unit): {sorted(picked - kept_ids)}",
            }
    if plan.get("table_split_min_chars") or picked:
        reduced, tables = split_tables(
            reduced, int(plan.get("table_split_min_chars") or 0), picked
        )
        prov["tables_moved"] = [
            {k: t[k] for k in ("id", "table_id", "caption", "chars", "rows", "cols")}
            for t in tables
        ]
    fig_dir = ws / "databank" / "figures" / key
    only_referenced = plan.get("figures") == "referenced_only"
    on_disk = (
        {
            f
            for f in os.listdir(fig_dir)
            if f.endswith(".png") and not f.startswith("._")
        }
        if only_referenced and fig_dir.is_dir()
        else None
    )
    figs = orphan_figures(units, keep, on_disk)
    prov.update({
        "at": datetime.now(timezone.utc).isoformat(), "by": plan.get("by", ""),
        "notes": plan.get("notes", ""), "figures_moved": figs, "target": target,
        "granularity": granularity(plan.get("granularity")),
        "units": [{**{k: u[k] for k in ("unit", "line_start", "line_end", "chars", "est_tokens", "headings")},
                   "keep": "dataset" if u["unit"] in to_dataset else u["unit"] in keep, "category": decisions[u["unit"]].get("category", ""),
                   "reason": decisions[u["unit"]].get("reason", "")} for u in units],
    })  # fmt: skip
    kept_figs = (
        len([f for f in os.listdir(fig_dir) if f.endswith(".png") and not f.startswith("._")]) - len(figs)
        if fig_dir.is_dir() else 0
    )  # fmt: skip
    prov["kept_tokens_after_references"] = int(len(reduced) / CHARS_PER_TOKEN)
    summary = {"key": key, "units": len(units), "kept": len(keep), "to_dataset": len(to_dataset), "tables_moved": len(tables),
               "kept_tokens": prov["kept_tokens_after_references"],
               "cut_tokens": prov["cut_tokens"], "figures_moved": len(figs), "figures_kept": kept_figs}  # fmt: skip
    if not apply:
        return {**summary, "dry_run": True}
    name = f"{key}.en.md" if target == "en" else f"{key}.md"
    backup = ws / "databank" / "markdown" / "_chapter_cut" / name
    backup.parent.mkdir(parents=True, exist_ok=True)
    if backup.exists():
        return {"key": key, "refused": f"{backup} exists (already cut once)"}
    shutil.copy2(md_path, backup)
    from agent.actions.table_triage_actions import SIDECAR_DIR

    side_path = ws / SIDECAR_DIR / f"{key}.json"
    sidecar = (
        json.loads(side_path.read_text(encoding="utf-8")) if side_path.exists() else {}
    )
    if sidecar.get("doc_sha") != _triage_sha(md):
        sidecar = {}  # triaged on another version (or never): nothing to carry
    fixes = {
        e["sha"]: e["html"]
        for e in sidecar.get("tables") or []
        if e.get("apply") and e.get("html")
    }
    if to_dataset or tables:
        # the data leaves the text but is staged, never dropped: whole units
        # as markdown, tables as records (mineral-refs/_dataset_staging)
        root = Path(
            plan.get("staging_root") or ws.parent / "mineral-refs" / "_dataset_staging"
        )
        staged = write_staging(
            root,
            key,
            rec.get("title") or key,
            md,
            units,
            sorted(to_dataset),
            tables,
            plan,
            fig_dir,
            fixes,
        )
        prov["dataset_staging"] = str(staged)
    prov_path = ws / "databank" / "chapter_cuts" / f"{key}.json"
    prov_path.parent.mkdir(parents=True, exist_ok=True)
    prov_path.write_text(
        json.dumps(prov, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    tmp = md_path.with_suffix(".md.tmp")
    tmp.write_text(reduced, encoding="utf-8")
    os.replace(tmp, md_path)
    if sidecar:
        aside_side = ws / SIDECAR_DIR / "_chapter_cut" / f"{key}.json"
        aside_side.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(side_path, aside_side)
        side_path.write_text(
            json.dumps(remap_triage(sidecar, reduced), indent=1, ensure_ascii=False),
            encoding="utf-8",
        )
    aside = ws / "databank" / "figures" / "_chapter_cut" / key
    for f in figs:
        src = fig_dir / f
        if src.exists():
            aside.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(aside / f))
    pruned = prune_figtext(ws, key, figs)
    if pruned:
        prov["figtext_moved"] = pruned
        prov_path.write_text(
            json.dumps(prov, indent=1, ensure_ascii=False), encoding="utf-8"
        )
    cur = (await _read_jsonl_records(fx, EXTRACTION_PATH)).get(key) or {
        "paper_key": key
    }
    row = dict(cur)
    row.update(
        paper_key=key, figure_count=kept_figs,
        chapter_cut={"provenance": str(prov_path.relative_to(ws)), "kept_tokens": prov["kept_tokens"],
                     "cut_tokens": prov["cut_tokens"], "at": prov["at"]},
    )  # fmt: skip
    row.update(book or {})
    if row.get("extraction_status") == "curate_oversize":
        lingual = target != "en" and (
            _output_language_problem(reduced) or foreign_label_problem(reduced)
        )
        row.update(
            extraction_status="extract_lingual" if lingual else "extracted",
            failure_reason="",
        )
        if lingual:
            row["translated"] = False
    await append_extraction_records(fx, [row])
    # The reduced document is in place: a curate seat mark measured on the UNCUT text is now stale (written
    # last, so no lane picks the paper before its new document exists).
    from agent.actions.curation_actions import clear_curate_min_seat

    cleared = await clear_curate_min_seat(
        fx,
        key,
        f"chapter cut kept {prov['kept_tokens']} of {prov['kept_tokens'] + prov['cut_tokens']} tokens",
    )
    return {
        **summary,
        "written": True,
        "extraction_status": row.get("extraction_status"),
        "min_seat_cleared": cleared,
    }


def _legacy_moved_ids(text: str, moved: list[dict]) -> frozenset[str] | None:
    """The ids of the tables a cut made before 3a0a86e (2026-10-08) moved.

    Those cuts moved every table at or over a size threshold and recorded each
    table's size and row count but no id. The threshold is the smallest size
    recorded; the tables at or over it, in order, must match the record table
    for table, or None (the record no longer describes this text)."""
    floor = min(int(t.get("chars") or 0) for t in moved)
    found = [
        m.group(0) for m in _TABLE_BLOCK.finditer(text) if len(m.group(0)) >= floor
    ]
    shape = [(len(h), len(re.findall(r"<tr\b.*?</tr>", h, re.S | re.I))) for h in found]
    if shape != [(int(t.get("chars") or 0), int(t.get("rows") or 0)) for t in moved]:
        return None
    return frozenset(table_id(h) for h in found)


async def recut(
    ws: Path, key: str, apply: bool, rearm: bool = False, effects=None
) -> dict:
    """Re-run a cut's REDUCTION with today's rules, the plan's decisions unchanged.

    WHY (2026-10-15). References used to be stripped from the joined reduced
    text, so a "## References" span ran past a cut chapter's marker into the
    next kept unit and deleted it (fixed 270818c): the CIGSn thesis lost its
    Chapter 4 results. The keep/drop decisions were right; only the reduction
    was wrong. So this rebuilds the reduced text from the saved original and
    the provenance record's own unit decisions -- no new plan, no new review.

    Writes (apply): the live reduced markdown (the damaged one moved to
    _chapter_cut/<key>.recut-<stamp>.md), the triage sidecar re-mapped from its
    saved full copy, the provenance record (`recuts` history), the extraction
    row's chapter_cut summary, and -- with `rearm` -- the review re-armed for a
    DENIED paper (curation_actions.rearm_review). A packed paper is reported,
    never re-armed: its pack was cut from the damaged text (a repack decision).
    Moved tables are replayed by the ids the record kept (the dataset staging
    already holds them and is not rewritten). Refuses: a changed original, a
    unit split that no longer matches the record, and a source cut whose
    translation was made from the damaged text."""
    from agent.actions import curation_actions as ca
    from agent.actions.scholarly_actions import (
        EXTRACTION_PATH,
        _read_jsonl_records,
        append_extraction_records,
        read_databank,
    )
    from agent.actions.table_triage_actions import SIDECAR_DIR
    from agent.effects.local import LocalEffects

    fx = effects if effects is not None else LocalEffects(str(ws))
    prov_path = ws / "databank" / "chapter_cuts" / f"{key}.json"
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    target = prov.get("target", "source")
    name = f"{key}.en.md" if target == "en" else f"{key}.md"
    orig_path = ws / "databank" / "markdown" / "_chapter_cut" / name
    live_path = ws / "databank" / "markdown" / name
    if not orig_path.exists() or not live_path.exists():
        return {"key": key, "refused": "original or live markdown missing"}
    orig = orig_path.read_text(encoding="utf-8")
    if sha256(orig) != prov.get("original_sha256"):
        return {"key": key, "refused": "the saved original does not match the record"}
    units = split_units(orig, **granularity(prov.get("granularity")))
    if [(u["unit"], u["line_start"]) for u in units] != [
        (u["unit"], u["line_start"]) for u in prov.get("units") or []
    ]:
        return {"key": key, "refused": "the unit split no longer matches the record"}
    keep = {u["unit"] for u in prov["units"] if u.get("keep") is True}
    dataset = frozenset(u["unit"] for u in prov["units"] if u.get("keep") == "dataset")
    reduced, fresh = reduce(orig, units, keep, key, dataset, references=True)
    moved = prov.get("tables_moved") or []
    moved_ids = frozenset(str(t["table_id"]) for t in moved if t.get("table_id"))
    if moved and len(moved_ids) < len(moved):
        moved_ids = _legacy_moved_ids(reduced, moved)
        if moved_ids is None:
            return {
                "key": key,
                "refused": "a recorded moved table is not in the re-cut text",
            }
    if moved_ids:
        reduced, replayed = split_tables(reduced, 0, moved_ids)
        if {t["table_id"] for t in replayed} != moved_ids:
            return {
                "key": key,
                "refused": "a recorded moved table is not in the re-cut text",
            }
        # the markers carry the record's captions: a caption corrected after the
        # cut (the 2026-10-07 page-separator fix) lives only there
        recorded = {t.get("id"): t.get("caption") for t in moved}
        for t in replayed:
            cap = recorded.get(t["id"])
            if cap and cap != t["caption"]:
                reduced = reduced.replace(
                    f"[Table {t['id']} moved to the dataset staging: {t['caption'] or 'untitled'}]",
                    f"[Table {t['id']} moved to the dataset staging: {cap}]",
                    1,
                )
    live = live_path.read_text(encoding="utf-8")
    rec = (await read_databank(fx)).get(key) or {}
    out = {"key": key, "live_chars": len(live), "recut_chars": len(reduced),
           "refs_removed_before": int(prov.get("references_removed_chars") or 0),
           "refs_removed_now": int(fresh.get("references_removed_chars") or 0),
           "review": rec.get("review_status") or "", "pack": rec.get("pack_status") or ""}  # fmt: skip
    if reduced == live:
        return {**out, "unchanged": True}
    # The OCR-loop stage repairs the LIVE copy; the saved original keeps its collapse markers. A recut
    # rebuilds the live copy from the original and would silently undo those repairs (2026-10-16: a
    # thesis's two re-read pages, 889 -> 5157 and 1828 -> 7718 chars, would have reverted).
    if (rec.get("ocr_loops") or {}).get("status") == "released":
        return {
            **out,
            "refused": "the live copy carries OCR-loop repairs the original lacks: carry them into "
            "the original first",
        }
    if target != "en" and (
        rec.get("translated")
        or (ws / "databank" / "markdown" / f"{key}.en.md").exists()
    ):
        return {
            **out,
            "refused": "translated from the damaged text: re-bank after a re-cut",
        }
    if not apply:
        return {**out, "dry_run": True}
    now = datetime.now(timezone.utc)
    backup = orig_path.with_name(
        f"{key}.recut-{now:%Y%m%dT%H%M%S}" + (".en.md" if target == "en" else ".md")
    )
    shutil.copy2(live_path, backup)
    tmp = live_path.with_suffix(".md.tmp")
    tmp.write_text(reduced, encoding="utf-8")
    os.replace(tmp, live_path)
    aside = ws / SIDECAR_DIR / "_chapter_cut" / f"{key}.json"
    side_path = ws / SIDECAR_DIR / f"{key}.json"
    if aside.exists():
        if side_path.exists():
            shutil.copy2(
                side_path, side_path.with_name(f"{key}.recut-{now:%Y%m%dT%H%M%S}.json")
            )
        side_path.write_text(
            json.dumps(remap_triage(json.loads(aside.read_text(encoding="utf-8")), reduced),
                       indent=1, ensure_ascii=False),
            encoding="utf-8",
        )  # fmt: skip
    prov.setdefault("recuts", []).append(
        {"at": now.isoformat(), "why": "reference spans crossed units (270818c)",
         "prior_references_removed_chars": out["refs_removed_before"], "prior_live_chars": len(live),
         "damaged_copy": str(backup.relative_to(ws))}  # fmt: skip
    )
    prov["references_removed_chars"] = out["refs_removed_now"]
    prov["references_removed_sections"] = int(
        fresh.get("references_removed_sections") or 0
    )
    prov["kept_tokens_after_references"] = int(len(reduced) / CHARS_PER_TOKEN)
    prov_path.write_text(
        json.dumps(prov, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    row = dict(
        (await _read_jsonl_records(fx, EXTRACTION_PATH)).get(key) or {"paper_key": key}
    )
    row["chapter_cut"] = {**(row.get("chapter_cut") or {}), "recut_at": now.isoformat(),
                          "kept_tokens_after_references": prov["kept_tokens_after_references"]}  # fmt: skip
    await append_extraction_records(fx, [row])
    await ca.clear_curate_min_seat(fx, key, "re-cut: the reduced document changed")
    out["written"] = True
    if (
        rearm
        and rec.get("review_status") == "denied"
        and rec.get("pack_status") != "packed"
    ):
        out["rearmed_from"] = await ca.rearm_review(
            fx,
            key,
            "re-cut after the reference-span bug (270818c) restored kept text",
            "chapter_cut recut",
        )
    elif rec.get("pack_status") == "packed":
        out["note"] = "packed from the damaged text: a repack decision"
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("units")
    u.add_argument("--key", required=True)
    u.add_argument("--out", required=True)
    u.add_argument("--workspace", default=str(WORKSPACE))
    u.add_argument("--en", action="store_true", help="the finished English translation")
    u.add_argument(
        "--max-units",
        type=int,
        default=MAX_UNITS,
        help="finer split: a collection's one article needs units at its own headings",
    )
    u.add_argument("--min-chars", type=int, default=MIN_UNIT_CHARS)  # fmt: skip
    f = sub.add_parser(
        "prune-figtext",
        help="repair: drop cut figures' readings from documents cut before 2026-10-11",
    )
    f.add_argument(
        "--key",
        nargs="*",
        default=None,
        help="default: every document with a provenance record",
    )
    f.add_argument("--workspace", default=str(WORKSPACE))
    f.add_argument("--apply", action="store_true")
    p = sub.add_parser("apply")
    p.add_argument("--plan", nargs="+", required=True)
    p.add_argument("--workspace", default=str(WORKSPACE))
    p.add_argument("--apply", action="store_true")
    r = sub.add_parser(
        "recut",
        help="rebuild cut documents' reduced text with today's rules (dry run lists them)",
    )
    r.add_argument("--key", nargs="*", default=None, help="default: every cut document")
    r.add_argument("--workspace", default=str(WORKSPACE))
    r.add_argument("--apply", action="store_true")
    r.add_argument(
        "--rearm", action="store_true", help="re-arm a re-cut DENIED paper's review"
    )
    a = ap.parse_args()
    ws = Path(a.workspace)
    if a.cmd == "recut":
        keys = a.key or sorted(
            p.stem for p in (ws / "databank" / "chapter_cuts").glob("*.json")
        )
        for key in keys:
            res = asyncio.run(recut(ws, key, a.apply, a.rearm))
            if not res.get("unchanged"):
                print(json.dumps(res, ensure_ascii=False))
        return 0
    if a.cmd == "units":
        suffix = ".en.md" if a.en else ".md"
        md = (ws / "databank" / "markdown" / f"{a.key}{suffix}").read_text(
            encoding="utf-8"
        )
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        gran = {"max_units": a.max_units, "min_chars": a.min_chars}
        units = write_units(md, out / f"{a.key[:120]}.units.tsv", gran)
        tables = list_tables(md, units)
        with open(out / f"{a.key[:120]}.tables.jsonl", "w", encoding="utf-8") as fh:
            for t in tables:
                fh.write(json.dumps(t, ensure_ascii=False) + "\n")
        print(json.dumps({"key": a.key, "md_sha256": sha256(md), "units": len(units),
                          "tables": len(tables), "est_tokens": sum(x["est_tokens"] for x in units),
                          "granularity": granularity(gran)}))  # fmt: skip
        return 0
    if a.cmd == "prune-figtext":
        prov_dir = ws / "databank" / "chapter_cuts"
        keys = a.key or sorted(p.stem for p in prov_dir.glob("*.json"))
        total = 0
        for key in keys:
            prov_path = prov_dir / f"{key}.json"
            prov = json.loads(prov_path.read_text(encoding="utf-8"))
            moved = prov.get("figures_moved") or []
            ft = ws / "databank" / "figtext" / f"{key}.json"
            figs = (
                json.loads(ft.read_text(encoding="utf-8")).get("figs") or []
                if ft.exists()
                else []
            )
            n = sum(1 for e in figs if str(e.get("fig") or "") in set(moved))
            if n and a.apply:
                n = prune_figtext(ws, key, moved)
                prov["figtext_moved"] = int(prov.get("figtext_moved") or 0) + n
                prov_path.write_text(
                    json.dumps(prov, indent=1, ensure_ascii=False), encoding="utf-8"
                )
            if n:
                print(
                    json.dumps(
                        {"key": key, "figtext_moved": n, "dry_run": not a.apply},
                        ensure_ascii=False,
                    )
                )
            total += n
        print(
            json.dumps(
                {"documents": len(keys), "readings": total, "dry_run": not a.apply}
            )
        )
        return 0
    for path in a.plan:
        plan = json.loads(Path(path).read_text(encoding="utf-8"))
        print(
            json.dumps(asyncio.run(apply_plan(plan, ws, a.apply)), ensure_ascii=False)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
