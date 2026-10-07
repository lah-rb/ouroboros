"""tools/chapter_cut.py: oversize documents cut to the chapters worth keeping,
one document with provenance (operator design 2026-09-18, built 2026-10-07)."""

from __future__ import annotations

import asyncio
import json

import tools.chapter_cut as cc


def _doc(repeat: int = 60) -> str:
    parts = []
    for n in range(1, 7):
        body = f"Body of chapter {n}. " * repeat
        img = f'<img src="../figures/k/fig_{n:02d}.png">\n' if n in (2, 5) else ""
        parts.append(f"# Chapter {n}\n{body}\n{img}")
    parts.append('# Appendix\nsee <img src="../figures/k/fig_02.png"> again\n')
    return "\n".join(parts)


def test_units_tile_the_document_and_respect_the_cap():
    md = _doc()
    units = cc.split_units(md, max_units=80, min_chars=500)
    assert "".join(md[u["char_start"] : u["char_end"]] for u in units) == md
    assert [u["unit"] for u in units] == list(range(1, len(units) + 1))
    assert len(cc.split_units(md, max_units=3, min_chars=1)) <= 4


def test_a_cut_run_becomes_one_marker_and_kept_text_is_verbatim():
    md = _doc()
    units = cc.split_units(md, min_chars=500)
    keep = {
        u["unit"]
        for u in units
        if any("Chapter 1" in h or "Chapter 4" in h for h in u["headings"])
    }
    reduced, prov = cc.reduce(md, units, keep, "k")
    assert "Body of chapter 1." in reduced and "Body of chapter 4." in reduced
    assert "Body of chapter 2." not in reduced and "Body of chapter 5." not in reduced
    assert (
        reduced.count(
            "[Section omitted from this corpus copy: Chapter 2 and 1 following unit(s)]"
        )
        == 1
    )
    assert (
        prov["original_sha256"] == cc.sha256(md)
        and prov["kept_tokens"] + prov["cut_tokens"] > 0
    )


def test_a_figure_also_cited_in_a_kept_unit_is_not_moved():
    md = _doc()
    units = cc.split_units(md, min_chars=500)
    keep = {u["unit"] for u in units if any("Appendix" in h for h in u["headings"])}
    assert cc.orphan_figures(units, keep) == [
        "fig_05.png"
    ]  # fig_02 is cited again in the kept appendix


def _workspace(tmp_path, md, status="curate_oversize"):
    db = tmp_path / "databank"
    (db / "markdown").mkdir(parents=True)
    (db / "markdown" / "k.md").write_text(md)
    figs = db / "figures" / "k"
    figs.mkdir(parents=True)
    for n in (2, 5):
        (figs / f"fig_{n:02d}.png").write_bytes(b"png")
    (db / "papers.jsonl").write_text(
        json.dumps(
            {"paper_key": "k", "title": "K", "md_path": "databank/markdown/k.md"}
        )
        + "\n"
    )
    (db / "extraction.jsonl").write_text(
        json.dumps(
            {
                "paper_key": "k",
                "extraction_status": status,
                "md_path": "databank/markdown/k.md",
                "figure_count": 2,
            }
        )
        + "\n"
    )
    return db


def test_apply_writes_one_reduced_document_with_provenance(tmp_path):
    md = _doc(repeat=900)  # chapters above the default unit floor (15k chars)
    db = _workspace(tmp_path, md)
    units = cc.split_units(md)
    plan = {"paper_key": "k", "md_sha256": cc.sha256(md), "by": "test",
            "units": [{"unit": u["unit"], "keep": u["unit"] == 1, "category": "results", "reason": "r"} for u in units]}  # fmt: skip
    res = asyncio.run(cc.apply_plan(plan, tmp_path, apply=True))
    assert res["written"] and res["extraction_status"] == "extracted"
    assert (db / "markdown" / "_chapter_cut" / "k.md").read_text() == md
    prov = json.loads((db / "chapter_cuts" / "k.json").read_text())
    assert prov["original_sha256"] == cc.sha256(md) and prov["units"]
    reduced = (db / "markdown" / "k.md").read_text()
    assert len(reduced) < len(md) and "Section omitted" in reduced
    ext = [json.loads(x) for x in (db / "extraction.jsonl").read_text().splitlines()][
        -1
    ]
    assert ext["chapter_cut"]["provenance"] == "databank/chapter_cuts/k.json"
    assert ext["figure_count"] == 2 - len(prov["figures_moved"])


def test_apply_refuses_a_changed_document_or_an_empty_plan(tmp_path):
    md = _doc(repeat=900)
    _workspace(tmp_path, md)
    units = cc.split_units(md)
    stale = {
        "paper_key": "k",
        "md_sha256": "0" * 64,
        "units": [{"unit": u["unit"], "keep": True} for u in units],
    }
    assert (
        "changed" in asyncio.run(cc.apply_plan(stale, tmp_path, apply=True))["refused"]
    )
    empty = {
        "paper_key": "k",
        "md_sha256": cc.sha256(md),
        "units": [{"unit": u["unit"], "keep": False} for u in units],
    }
    assert (
        "keeps nothing"
        in asyncio.run(cc.apply_plan(empty, tmp_path, apply=True))["refused"]
    )


def test_a_translated_document_is_cut_on_its_english(tmp_path):
    md = _doc(repeat=900)
    db = _workspace(tmp_path, "source text, untouched", status="extracted")
    (db / "markdown" / "k.en.md").write_text(md)
    ext = json.loads((db / "extraction.jsonl").read_text())
    ext["translated"] = True
    (db / "extraction.jsonl").write_text(json.dumps(ext) + "\n")
    units = cc.split_units(md)
    plan = {"paper_key": "k", "target": "en", "md_sha256": cc.sha256(md),
            "units": [{"unit": u["unit"], "keep": u["unit"] == 1} for u in units]}  # fmt: skip
    res = asyncio.run(cc.apply_plan(plan, tmp_path, apply=True))
    assert res["written"]
    assert (db / "markdown" / "_chapter_cut" / "k.en.md").read_text() == md
    assert (db / "markdown" / "k.md").read_text() == "source text, untouched"
    assert len((db / "markdown" / "k.en.md").read_text()) < len(md)


def test_reference_lists_inside_kept_units_are_removed(tmp_path):
    md = (
        _doc(repeat=900)
        + "\n# References\n"
        + "Adams, J. B. 1974. Some paper. J. Geophys. Res.\n" * 300
    )
    db = _workspace(tmp_path, md)
    units = cc.split_units(md)
    plan = {"paper_key": "k", "md_sha256": cc.sha256(md),
            "units": [{"unit": u["unit"], "keep": True} for u in units]}  # fmt: skip
    asyncio.run(cc.apply_plan(plan, tmp_path, apply=True))
    reduced = (db / "markdown" / "k.md").read_text()
    assert "Adams, J. B. 1974" not in reduced and "[References omitted" in reduced
    prov = json.loads((db / "chapter_cuts" / "k.json").read_text())
    assert prov["references_removed_sections"] == 1


def test_greek_bibliography_heading_is_recognised():
    from agent.bibliography import bibliography_spans

    md = "# Αποτελέσματα\nκείμενο\n## Βιβλιογραφία\nΑ. Συγγραφέας 2010.\n# Επόμενο\nx"
    ((a, b),) = bibliography_spans(md)
    assert md[a:b].startswith("## Βιβλιογραφία") and "Επόμενο" not in md[a:b]


def _table(n: int, rows: int) -> str:
    body = "".join(
        f"<tr><td>Sc-{n}-{i}</td><td>{i * 1.5:.2f}</td><td>{i * 7}</td></tr>"
        for i in range(rows)
    )
    return f"<table><tr><th>Sample</th><th>Sc2O3</th><th>ppm</th></tr>{body}</table>"


def test_large_tables_leave_the_text_with_a_marker_small_ones_stay():
    text = (
        "## Results\nTable 3. Scandium in laterite profiles\n"
        + _table(3, 200)
        + "\nprose between\nTable 4. Small\n"
        + _table(4, 2)
        + "\nafter"
    )
    out, tables = cc.split_tables(text, min_chars=2000)
    assert len(tables) == 1 and tables[0]["rows"] == 201 and tables[0]["cols"] == 3
    assert tables[0]["caption"] == "Table 3. Scandium in laterite profiles"
    assert tables[0]["section"] == "## Results"
    assert (
        "[Table T001 moved to the dataset staging: Table 3. Scandium in laterite profiles]"
        in out
    )
    assert "Sc-4-1" in out and "Sc-3-150" not in out and "prose between" in out


def test_split_handling_stages_dataset_units_and_tables(tmp_path):
    md = _doc(repeat=900)
    md = md.replace("Body of chapter 1. ", "Body of chapter 1. " + _table(1, 300), 1)
    db = _workspace(tmp_path, md)
    units = cc.split_units(md)
    ch = {
        u["unit"]: next(
            (h for h in u["headings"] if h.startswith("# Chapter")), u["headings"][0]
        )
        for u in units
    }
    plan = {"paper_key": "k", "md_sha256": cc.sha256(md), "by": "test",
            "table_split_min_chars": 3000, "staging_root": str(tmp_path / "staging"),
            "units": [{"unit": n, "keep": "dataset" if "Chapter 5" in h else ("Chapter 1" in h)}
                      for n, h in ch.items()]}  # fmt: skip
    res = asyncio.run(cc.apply_plan(plan, tmp_path, apply=True))
    assert res["written"] and res["to_dataset"] == 1 and res["tables_moved"] == 1
    reduced = (db / "markdown" / "k.md").read_text()
    assert "[Section moved to the dataset staging: Chapter 5]" in reduced
    assert "[Table T001 moved to the dataset staging" in reduced
    assert "Sc-1-200" not in reduced and "Body of chapter 1." in reduced
    staged = tmp_path / "staging" / "k"
    (unit_md,) = staged.glob("unit_*.md")
    assert "Body of chapter 5." in unit_md.read_text()
    assert (staged / "figures" / "fig_05.png").exists()  # copied before the move
    (row,) = [json.loads(x) for x in (staged / "tables.jsonl").read_text().splitlines()]
    assert row["rows"] == 301 and "Sc-1-200" in row["html"]
    assert "not in any training build" in (staged / "README.md").read_text()
    prov = json.loads((db / "chapter_cuts" / "k.json").read_text())
    assert prov["dataset_staging"] == str(staged) and prov["dataset_units"]
    assert {u["keep"] for u in prov["units"]} >= {True, False, "dataset"}
