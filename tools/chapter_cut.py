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

    .venv/bin/python tools/chapter_cut.py units --key K --out DIR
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


def write_units(md: str, out_tsv: Path) -> list[dict]:
    units = split_units(md)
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


def reduce(md: str, units: list[dict], keep: set[int], key: str) -> tuple[str, dict]:
    """The reduced markdown and its provenance record."""
    out, cut, kept = [], [], []
    run: list[dict] = []

    def flush():
        if not run:
            return
        first = next((h for u in run for h in u["headings"]), "")
        label = re.sub(r"^#+\s*", "", first)[:120] or "untitled section"
        more = f" and {len(run) - 1} following unit(s)" if len(run) > 1 else ""
        out.append(f"\n\n[Section omitted from this corpus copy: {label}{more}]\n\n")
        run.clear()

    for u in units:
        text = md[u["char_start"] : u["char_end"]]
        if u["unit"] in keep:
            flush()
            out.append(text)
            kept.append(u)
        else:
            run.append(u)
            cut.append(u)
    flush()
    prov = {
        "paper_key": key, "original_sha256": sha256(md), "original_chars": len(md),
        "kept_units": [u["unit"] for u in kept], "cut_units": [u["unit"] for u in cut],
        "kept_tokens": sum(u["est_tokens"] for u in kept), "cut_tokens": sum(u["est_tokens"] for u in cut),
    }  # fmt: skip
    return re.sub(r"\n{4,}", "\n\n\n", "".join(out)), prov


def orphan_figures(units: list[dict], keep: set[int]) -> list[str]:
    """Figures referenced in cut units and nowhere in kept ones."""
    kept_imgs = {i for u in units if u["unit"] in keep for i in u["images"]}
    return sorted(
        {i for u in units if u["unit"] not in keep for i in u["images"]} - kept_imgs
    )


async def apply_plan(plan: dict, ws: Path, apply: bool) -> dict:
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
    fx = LocalEffects(str(ws))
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
    units = split_units(md)
    decisions = {int(u["unit"]): u for u in plan["units"]}
    if set(decisions) != {u["unit"] for u in units}:
        return {"key": key, "refused": "the plan's units do not match the document's"}
    keep = {n for n, d in decisions.items() if d.get("keep")}
    if not keep:
        return {
            "key": key,
            "refused": "the plan keeps nothing (deny the document instead)",
        }
    reduced, prov = reduce(md, units, keep, key)
    # Reference lists never train anything, and coarse units carry them into
    # kept text (a thesis's chapter bibliographies, an article's closing list):
    # every reference-list SECTION left in the reduced text is replaced by one
    # line (agent/bibliography.py, the shared heading definition).
    from agent.bibliography import bibliography_spans

    spans = bibliography_spans(reduced)
    if spans:
        parts, pos = [], 0
        for a, b in spans:
            parts += [
                reduced[pos:a],
                "\n\n[References omitted from this corpus copy]\n\n",
            ]
            pos = b
        parts.append(reduced[pos:])
        prov["references_removed_chars"] = sum(b - a for a, b in spans)
        prov["references_removed_sections"] = len(spans)
        reduced = re.sub(r"\n{4,}", "\n\n\n", "".join(parts))
    figs = orphan_figures(units, keep)
    prov.update({
        "at": datetime.now(timezone.utc).isoformat(), "by": plan.get("by", ""),
        "notes": plan.get("notes", ""), "figures_moved": figs, "target": target,
        "units": [{**{k: u[k] for k in ("unit", "line_start", "line_end", "chars", "est_tokens", "headings")},
                   "keep": u["unit"] in keep, "category": decisions[u["unit"]].get("category", ""),
                   "reason": decisions[u["unit"]].get("reason", "")} for u in units],
    })  # fmt: skip
    fig_dir = ws / "databank" / "figures" / key
    kept_figs = (
        len([f for f in os.listdir(fig_dir) if f.endswith(".png") and not f.startswith("._")]) - len(figs)
        if fig_dir.is_dir() else 0
    )  # fmt: skip
    prov["kept_tokens_after_references"] = int(len(reduced) / CHARS_PER_TOKEN)
    summary = {"key": key, "units": len(units), "kept": len(keep), "kept_tokens": prov["kept_tokens_after_references"],
               "cut_tokens": prov["cut_tokens"], "figures_moved": len(figs), "figures_kept": kept_figs}  # fmt: skip
    if not apply:
        return {**summary, "dry_run": True}
    name = f"{key}.en.md" if target == "en" else f"{key}.md"
    backup = ws / "databank" / "markdown" / "_chapter_cut" / name
    backup.parent.mkdir(parents=True, exist_ok=True)
    if backup.exists():
        return {"key": key, "refused": f"{backup} exists (already cut once)"}
    shutil.copy2(md_path, backup)
    prov_path = ws / "databank" / "chapter_cuts" / f"{key}.json"
    prov_path.parent.mkdir(parents=True, exist_ok=True)
    prov_path.write_text(
        json.dumps(prov, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    tmp = md_path.with_suffix(".md.tmp")
    tmp.write_text(reduced, encoding="utf-8")
    os.replace(tmp, md_path)
    aside = ws / "databank" / "figures" / "_chapter_cut" / key
    for f in figs:
        src = fig_dir / f
        if src.exists():
            aside.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(aside / f))
    cur = (await _read_jsonl_records(fx, EXTRACTION_PATH)).get(key) or {
        "paper_key": key
    }
    row = dict(cur)
    row.update(
        paper_key=key, figure_count=kept_figs,
        chapter_cut={"provenance": str(prov_path.relative_to(ws)), "kept_tokens": prov["kept_tokens"],
                     "cut_tokens": prov["cut_tokens"], "at": prov["at"]},
    )  # fmt: skip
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
    return {
        **summary,
        "written": True,
        "extraction_status": row.get("extraction_status"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("units")
    u.add_argument("--key", required=True)
    u.add_argument("--out", required=True)
    u.add_argument("--workspace", default=str(WORKSPACE))
    u.add_argument("--en", action="store_true", help="the finished English translation")
    p = sub.add_parser("apply")
    p.add_argument("--plan", nargs="+", required=True)
    p.add_argument("--workspace", default=str(WORKSPACE))
    p.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    ws = Path(a.workspace)
    if a.cmd == "units":
        suffix = ".en.md" if a.en else ".md"
        md = (ws / "databank" / "markdown" / f"{a.key}{suffix}").read_text(
            encoding="utf-8"
        )
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        units = write_units(md, out / f"{a.key[:120]}.units.tsv")
        print(json.dumps({"key": a.key, "md_sha256": sha256(md), "units": len(units),
                          "est_tokens": sum(x["est_tokens"] for x in units)}))  # fmt: skip
        return 0
    for path in a.plan:
        plan = json.loads(Path(path).read_text(encoding="utf-8"))
        print(
            json.dumps(asyncio.run(apply_plan(plan, ws, a.apply)), ensure_ascii=False)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
