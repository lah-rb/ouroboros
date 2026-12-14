"""agent/chapter_cut.py: oversize documents cut to the chapters worth keeping,
one document with provenance (operator design 2026-09-18, built 2026-10-07)."""

from __future__ import annotations

import asyncio
import json

import pytest

from agent import chapter_cut as cc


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


def _plan(md: str, keep=lambda u: u["unit"] == 1, **extra) -> dict:
    """A plan over `md`'s units at the plan's own granularity; `keep` decides
    each unit."""
    units = cc.split_units(md, **cc.granularity(extra.get("granularity")))
    return {"paper_key": "k", "md_sha256": cc.sha256(md), "by": "test", **extra,
            "units": [{"unit": u["unit"], "keep": keep(u)} for u in units]}  # fmt: skip


def _made_at_a_finer_split(db, md):
    plan = _plan(md, granularity={"max_units": 100000, "min_chars": 1})
    del plan["granularity"]  # applied on the default split
    return plan


def _a_second_cut(db, md):
    first = asyncio.run(cc.apply_plan(_plan(md), db.parent, apply=True))
    assert first["written"]
    return _plan((db / "markdown" / "k.md").read_text(), keep=lambda u: True)


def _under_a_translation_bank(db, md):
    (db / "translations").mkdir()
    (db / "translations" / "k.parts.jsonl").write_text('{"i": 0}\n')
    return _plan(md)


def _beside_its_translation(db, md):
    (db / "markdown" / "k.en.md").write_text("English.")
    return _plan(md)


def _on_a_missing_translation(db, md):
    return _plan(md, target="en")


@pytest.mark.parametrize(
    "make, refusal",
    [
        (_made_at_a_finer_split, "units do not match"),
        (_a_second_cut, "already cut once"),
        (_under_a_translation_bank, "translation bank"),
        (_beside_its_translation, "a translation exists"),
        (_on_a_missing_translation, "no finished translation"),
    ],
    ids=[
        "units_mismatch",
        "second_cut",
        "translation_bank",
        "translated_source",
        "no_english",
    ],
)
def test_apply_refuses_a_plan_that_would_book_the_wrong_text(tmp_path, make, refusal):
    """Each refusal keeps the wrong text out of the corpus copy, or the uncut
    original alive: unit numbers made on another split name other text; a
    second cut would overwrite the ONLY saved original with already-reduced
    text (recut could never restore it); a translation and its bank are bound
    to the uncut source; `target: en` needs a finished translation. A refused
    plan writes nothing."""
    md = _doc(repeat=900)
    db = _workspace(tmp_path, md)
    plan = make(db, md)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    res = asyncio.run(cc.apply_plan(plan, tmp_path, apply=True))
    assert refusal in res["refused"]  # the refusal names its reason
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before
    original = db / "markdown" / "_chapter_cut" / "k.md"
    assert not original.exists() or original.read_text() == md


def test_a_cut_foreign_document_goes_to_translation_not_to_the_corpus(tmp_path):
    """An oversize document waits as `curate_oversize`; once cut, its reduced
    text is booked `extracted` only if it reads as English. A foreign thesis
    goes to translation, or it would be packed from the foreign text."""
    fr = "\n".join(
        f"# Chapitre {n}\n"
        + f"Les bandes Raman de la calcite du chapitre {n} sont mesurées. " * 900
        for n in range(1, 5)
    )
    db = _workspace(tmp_path, fr)
    res = asyncio.run(cc.apply_plan(_plan(fr), tmp_path, apply=True))
    assert res["written"] and res["extraction_status"] == "extract_lingual"
    ext = json.loads((db / "extraction.jsonl").read_text().splitlines()[-1])
    assert ext["extraction_status"] == "extract_lingual" and ext["translated"] is False


def test_a_cut_moves_the_readings_of_the_figures_it_moved(tmp_path):
    """A cut document's curator doc appends every reading whose figure the
    text no longer cites; a French thesis cut to 45k tokens reached the
    curator at 172k that way (2026-10-11). The moved figures' readings leave
    the sidecar (the original kept aside); a kept figure's reading stays."""
    md = _doc(repeat=900)
    db = _workspace(tmp_path, md)
    (db / "figtext").mkdir()
    readings = {
        "figs": [{"fig": "fig_02.png", "text": "a"}, {"fig": "fig_05.png", "text": "b"}]
    }
    (db / "figtext" / "k.json").write_text(json.dumps(readings))
    plan = _plan(md, keep=lambda u: not any("Chapter 5" in h for h in u["headings"]))
    res = asyncio.run(cc.apply_plan(plan, tmp_path, apply=True))
    assert res["written"] and res["figures_moved"] == 1
    left = json.loads((db / "figtext" / "k.json").read_text())
    assert [e["fig"] for e in left["figs"]] == ["fig_02.png"]
    assert (
        json.loads((db / "figtext" / "_chapter_cut" / "k.json").read_text()) == readings
    )
    assert (
        json.loads((db / "chapter_cuts" / "k.json").read_text())["figtext_moved"] == 1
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


def test_a_reference_list_never_runs_into_the_next_kept_unit(tmp_path):
    """The CIGSn thesis (2026-10-15): "## References" closed chapter 3, chapter 4's
    "# Chapter 4" heading was in a CUT unit, and the kept results that followed
    carried only lower-level headings -- stripped from the joined text, the span
    ran past the cut marker and deleted them (61k chars) as references."""
    filler = "Measured band gap of CIGS6 is 1.62 eV under these conditions. " * 300
    refs = "(1) Caldes, M. T.; Guillot, P. J. Mater. Chem. 2019, 7, 123.\n" * 200
    md = (
        f"# Chapter 3\n{filler}\n## References\n{refs}\n"
        f"# Chapter 4\nIntro text to cut. {filler}\n"
        f"### 2. Elaboration of CIGSn photocatalysts\nKEPT RESULTS. {filler}\n"
        f"#### 2.1. Synthesis\nMORE KEPT RESULTS. {filler}\n"
    )
    gran = {"min_chars": 1000}  # one unit per heading
    units = cc.split_units(md, **cc.granularity(gran))
    by_head = {u["unit"]: u["headings"][0] for u in units if u["headings"]}
    cut = {n for n, h in by_head.items() if h.startswith("# Chapter 4")}
    assert cut, by_head
    db = _workspace(tmp_path, md)
    plan = {"paper_key": "k", "md_sha256": cc.sha256(md), "granularity": gran,
            "units": [{"unit": u["unit"], "keep": u["unit"] not in cut} for u in units]}  # fmt: skip
    asyncio.run(cc.apply_plan(plan, tmp_path, apply=True))
    reduced = (db / "markdown" / "k.md").read_text()
    assert "KEPT RESULTS" in reduced and "MORE KEPT RESULTS" in reduced
    assert "Caldes, M. T." not in reduced and "[References omitted" in reduced
    prov = json.loads((db / "chapter_cuts" / "k.json").read_text())
    assert prov["references_removed_sections"] == 1
    assert prov["references_removed_chars"] < len(refs) + 100


def test_recut_restores_kept_text_the_old_reduction_deleted(tmp_path):
    """A document cut before 270818c: its live text lost a kept unit to a
    reference span. `recut` rebuilds it from the saved original and the record's
    own decisions, keeps the damaged copy, and re-arms a DENIED review."""
    from agent.databank import _JSONL_INDEX, read_databank
    from agent.effects.local import LocalEffects

    filler = "Measured band gap of CIGS6 is 1.62 eV under these conditions. " * 300
    refs = "(1) Caldes, M. T.; Guillot, P. J. Mater. Chem. 2019, 7, 123.\n" * 200
    md = (
        f"# Chapter 3\n{filler}\n## References\n{refs}\n"
        f"# Chapter 4\nIntro text to cut. {filler}\n"
        f"### 2. Elaboration of CIGSn photocatalysts\nKEPT RESULTS. {filler}\n"
    )
    gran = {"min_chars": 1000}
    units = cc.split_units(md, **cc.granularity(gran))
    cut = {
        u["unit"]
        for u in units
        if u["headings"] and u["headings"][0].startswith("# Chapter 4")
    }
    db = _workspace(tmp_path, md)
    plan = {"paper_key": "k", "md_sha256": cc.sha256(md), "granularity": gran,
            "units": [{"unit": u["unit"], "keep": u["unit"] not in cut} for u in units]}  # fmt: skip
    asyncio.run(cc.apply_plan(plan, tmp_path, apply=True))
    good = (db / "markdown" / "k.md").read_text()
    # what the pre-270818c reduction left: everything after the references marker gone
    damaged = (
        good[: good.index("[References omitted")]
        + "[References omitted from this corpus copy]\n"
    )
    (db / "markdown" / "k.md").write_text(damaged)
    with open(
        db / "papers.jsonl", "a"
    ) as fh:  # the paper was reviewed and denied on it
        fh.write(json.dumps({"paper_key": "k", "title": "K", "review_status": "denied",
                             "deny_category": "extraction_damage"}) + "\n")  # fmt: skip
    _JSONL_INDEX.clear()

    dry = asyncio.run(cc.recut(tmp_path, "k", apply=False))
    assert dry["dry_run"] and dry["recut_chars"] > dry["live_chars"]
    assert (db / "markdown" / "k.md").read_text() == damaged, "a dry run writes nothing"
    res = asyncio.run(cc.recut(tmp_path, "k", apply=True, rearm=True))
    assert res["written"] and res["rearmed_from"]["review_status"] == "denied"
    assert (db / "markdown" / "k.md").read_text() == good
    backups = list((db / "markdown" / "_chapter_cut").glob("k.recut-*.md"))
    assert len(backups) == 1 and backups[0].read_text() == damaged
    prov = json.loads((db / "chapter_cuts" / "k.json").read_text())
    assert prov["recuts"][0]["prior_live_chars"] == len(damaged)
    _JSONL_INDEX.clear()
    rec = asyncio.run(read_databank(LocalEffects(str(tmp_path))))["k"]
    assert (
        not rec.get("review_status")
        and rec["review_rearmed"][0]["prior"]["deny_category"] == "extraction_damage"
    )
    assert asyncio.run(cc.recut(tmp_path, "k", apply=True))["unchanged"], "idempotent"


def test_rearm_refuses_a_packed_paper(tmp_path):
    from agent.actions import curation_actions as ca
    from agent.databank import _JSONL_INDEX
    from agent.effects.local import LocalEffects

    _JSONL_INDEX.clear()
    (tmp_path / "databank").mkdir()
    (tmp_path / "databank" / "papers.jsonl").write_text(
        json.dumps(
            {"paper_key": "p", "review_status": "accepted", "pack_status": "packed"}
        )
        + "\n"
    )
    import pytest

    with pytest.raises(ValueError):
        asyncio.run(ca.rearm_review(LocalEffects(str(tmp_path)), "p", "x", "test"))


def test_a_lower_level_content_heading_ends_a_reference_list():
    from agent.bibliography import bibliography_spans

    refs = "Adams, J. B. 1974. Some paper.\n" * 5
    for heading in ("### ANNEXE 1. SATURATION DES SPECTRES", "### 4. 0 RESULTS AND DISCUSSION",
                    "### I. Material and methods"):  # fmt: skip
        md = f"# Body\nx\n## References\n{refs}{heading}\nannex data 12.5 ppm\n"
        ((a, b),) = bibliography_spans(md)
        assert "annex data" not in md[a:b] and md[b:].startswith(heading), heading
    # ...while a reference entry the OCR promoted to a heading continues the list
    for entry in ("###### 60 S. A. Darke and J. F. Tyson", "#### S.A. Predoi et al",
                  "### Ayres, L.D", "### 1 R. Schlögel", "#### http://www.example.org/",
                  "## A", "### **B**", "## A–C", "## É"):  # fmt: skip
        md = f"## References\n{refs}{entry}\n{refs}# Next chapter\nbody\n"
        ((a, b),) = bibliography_spans(md)
        assert entry in md[a:b] and md[b:].startswith("# Next chapter"), entry
    assert bibliography_spans("## 5. BIBLIOGRAPHIC REFERENCES\nx\n")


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
    assert asyncio.run(cc.recut(tmp_path, "k", apply=False))["unchanged"]


def test_recut_finds_the_tables_a_pre_id_cut_moved(tmp_path):
    """Cuts made before 3a0a86e (2026-10-08) moved tables by size and recorded
    no table id; recut finds them by the recorded size and row count."""
    md = _doc(repeat=900)
    md = md.replace("Body of chapter 1. ", "Body of chapter 1. " + _table(1, 300), 1)
    md = md.replace("Body of chapter 1. ", "Body of chapter 1. " + _table(2, 5), 1)
    _workspace(tmp_path, md)
    units = cc.split_units(md)
    plan = {"paper_key": "k", "md_sha256": cc.sha256(md), "by": "test",
            "table_split_min_chars": 3000, "staging_root": str(tmp_path / "staging"),
            "units": [{"unit": u["unit"], "keep": True} for u in units]}  # fmt: skip
    assert asyncio.run(cc.apply_plan(plan, tmp_path, apply=True))["tables_moved"] == 1
    prov_path = tmp_path / "databank" / "chapter_cuts" / "k.json"
    prov = json.loads(prov_path.read_text())
    for t in prov["tables_moved"]:
        t.pop("table_id")
    prov_path.write_text(json.dumps(prov))
    assert asyncio.run(cc.recut(tmp_path, "k", apply=False))["unchanged"]
    # a caption corrected in the record after the cut survives the recut
    live = tmp_path / "databank" / "markdown" / "k.md"
    guess = prov["tables_moved"][0]["caption"]
    prov["tables_moved"][0]["caption"] = "Table 1. Corrected caption"
    prov_path.write_text(json.dumps(prov))
    live.write_text(live.read_text().replace(guess, "Table 1. Corrected caption", 1))
    assert asyncio.run(cc.recut(tmp_path, "k", apply=False))["unchanged"]
    prov["tables_moved"][0]["rows"] += 1  # a record that no longer describes the text
    prov_path.write_text(json.dumps(prov))
    assert "refused" in asyncio.run(cc.recut(tmp_path, "k", apply=False))


SEP = "\n\n---\n\n"


def _paged_doc() -> str:
    """Six chapters, one page each, tables in chapters 2 (cut) and 3, 4 (kept)."""
    parts = []
    for n in range(1, 7):
        tab = _table(n, 20) if n in (2, 3, 4) else ""
        parts.append(f"# Chapter {n}\n" + f"Body of chapter {n}. " * 900 + f"\n{tab}\n")
    return SEP.join(parts)


def test_a_cut_carries_triage_corrections_to_the_new_indices(tmp_path):
    from agent.actions import table_triage_actions as tta

    md = _paged_doc()
    db = _workspace(tmp_path, md)
    tabs = tta.doc_tables(md)
    assert [t["page"] for t in tabs] == [2, 3, 4]
    fixed = _table(4, 20).replace("Sc2O3", "Sc₂O₃")
    side = {"paper_key": "k", "doc_sha": tta._sha(md), "tables": [
        {"index": 0, "page": 2, "sha": tabs[0]["sha"], "verdict": "fixed", "apply": True, "html": "<table>c2</table>"},
        {"index": 1, "page": 3, "sha": tabs[1]["sha"], "verdict": "ok", "apply": False},
        {"index": 2, "page": 4, "sha": tabs[2]["sha"], "verdict": "fixed", "apply": True, "html": fixed}]}  # fmt: skip
    (db / "table_triage").mkdir()
    (db / "table_triage" / "k.json").write_text(json.dumps(side))
    units = cc.split_units(md)
    keep = {
        u["unit"] for u in units if not any("Chapter 2" in h for h in u["headings"])
    }
    plan = {"paper_key": "k", "md_sha256": cc.sha256(md),
            "units": [{"unit": u["unit"], "keep": u["unit"] in keep} for u in units]}  # fmt: skip
    assert asyncio.run(cc.apply_plan(plan, tmp_path, apply=True))["written"]
    reduced = (db / "markdown" / "k.md").read_text()
    new_side = json.loads((db / "table_triage" / "k.json").read_text())
    assert new_side["doc_sha"] == tta._sha(reduced)
    assert [(e["index"], e["page"]) for e in new_side["tables"]] == [(0, 3), (1, 4)]
    assert "Sc₂O₃" in tta.apply_corrections(reduced, new_side)
    assert (db / "table_triage" / "_chapter_cut" / "k.json").exists()


def test_staged_tables_carry_their_triage_correction(tmp_path):
    from agent.actions import table_triage_actions as tta

    md = _paged_doc()
    db = _workspace(tmp_path, md)
    tabs = tta.doc_tables(md)
    fixed = _table(3, 20).replace("Sc2O3", "Sc₂O₃")
    (db / "table_triage").mkdir()
    (db / "table_triage" / "k.json").write_text(json.dumps({"doc_sha": tta._sha(md), "tables": [
        {"index": 1, "sha": tabs[1]["sha"], "apply": True, "html": fixed, "verdict": "fixed"}]}))  # fmt: skip
    units = cc.split_units(md)
    plan = {"paper_key": "k", "md_sha256": cc.sha256(md), "table_split_min_chars": 500,
            "staging_root": str(tmp_path / "st"),
            "units": [{"unit": u["unit"], "keep": True} for u in units]}  # fmt: skip
    asyncio.run(cc.apply_plan(plan, tmp_path, apply=True))
    rows = [
        json.loads(x)
        for x in (tmp_path / "st" / "k" / "tables.jsonl").read_text().splitlines()
    ]
    assert [r["triage_corrected"] for r in rows] == [False, True, False]
    assert "Sc₂O₃" in rows[1]["html"] and "Sc2O3" in rows[1]["html_ocr"]


def test_triage_maps_a_cut_docs_tables_to_their_original_pages(tmp_path):
    from agent.actions import table_triage_actions as tta
    from agent.effects.local import LocalEffects

    md = _paged_doc()
    db = _workspace(tmp_path, md)
    units = cc.split_units(md)
    plan = {"paper_key": "k", "md_sha256": cc.sha256(md),
            "units": [{"unit": u["unit"], "keep": not any("Chapter 1" in h or "Chapter 2" in h
                                                          for h in u["headings"])} for u in units]}  # fmt: skip
    asyncio.run(cc.apply_plan(plan, tmp_path, apply=True))
    reduced = (db / "markdown" / "k.md").read_text()
    assert reduced.count(SEP) + 1 < 6  # the cut lost pages
    fx = LocalEffects(str(tmp_path))
    rec = {"chapter_cut": {"provenance": "x"}}
    n_pages, page_of = asyncio.run(tta.cut_page_map(fx, "databank/markdown/k.md", rec))
    assert n_pages == 6
    assert [page_of[t["sha"]] for t in tta.doc_tables(reduced)] == [3, 4]
    assert asyncio.run(tta.cut_page_map(fx, "databank/markdown/k.md", {})) is None


def test_the_reviewer_picks_tables_for_the_dataset_by_id(tmp_path):
    """Operator, 2026-10-08: the reviewer decides per table whether it serves
    stage 1 (kept inline) or stage 2 (dataset staging), whatever its size."""
    md = _paged_doc()
    db = _workspace(tmp_path, md)
    units = cc.split_units(md)
    listed = cc.list_tables(md, units)
    assert [t["n"] for t in listed] == [1, 2, 3]
    assert all(len(t["id"]) == 12 and t["rows"] == 21 for t in listed)
    assert "Sc-3-1" in listed[1]["first_rows"] and listed[1]["unit"]
    pick = listed[2]["id"]  # chapter 4's table; chapter 3's stays inline
    unit_of = {u["unit"]: u["headings"] for u in units}
    keep = {n: not any("Chapter 2" in h for h in hs) for n, hs in unit_of.items()}
    plan = {"paper_key": "k", "md_sha256": cc.sha256(md), "by": "test",
            "dataset_tables": [pick], "staging_root": str(tmp_path / "staging"),
            "units": [{"unit": n, "keep": k} for n, k in keep.items()]}  # fmt: skip
    dry = asyncio.run(cc.apply_plan(plan, tmp_path, apply=False))
    assert dry["tables_moved"] == 1, dry
    res = asyncio.run(cc.apply_plan(plan, tmp_path, apply=True))
    reduced = (db / "markdown" / "k.md").read_text()
    assert (
        "Sc-3-1" in reduced and "Sc-4-1" not in reduced
    ), "only the picked table moved"
    (row,) = [
        json.loads(x)
        for x in (tmp_path / "staging" / "k" / "tables.jsonl").read_text().splitlines()
    ]
    assert row["table_id"] == pick and "Sc-4-1" in row["html"]
    assert (
        "picked by the reviewer"
        in (tmp_path / "staging" / "k" / "README.md").read_text()
    )
    assert res["written"]


def test_a_picked_table_that_is_not_in_the_kept_text_refuses_the_plan(tmp_path):
    md = _paged_doc()
    _workspace(tmp_path, md)
    units = cc.split_units(md)
    listed = cc.list_tables(md, units)
    cut_table = listed[0]["id"]  # chapter 2's table, in a cut unit
    unit_of = {u["unit"]: u["headings"] for u in units}
    plan = {"paper_key": "k", "md_sha256": cc.sha256(md),
            "dataset_tables": [cut_table, "0123456789ab"],
            "units": [{"unit": n, "keep": not any("Chapter 2" in h for h in hs)}
                      for n, hs in unit_of.items()]}  # fmt: skip
    res = asyncio.run(cc.apply_plan(plan, tmp_path, apply=False))
    assert "dataset_tables not in the kept text" in res["refused"]
    assert cut_table in res["refused"] and "0123456789ab" in res["refused"]


def test_a_collection_is_cut_to_its_article_on_a_finer_split(tmp_path):
    """A proceedings volume stored under one article's record (2026-10-11):
    split at every heading, keep the article, and move every figure the kept
    text does not reference -- the other papers' unreferenced PNGs included."""
    md = _doc(repeat=900)
    db = _workspace(tmp_path, md)
    (db / "figures" / "k" / "fig_99.png").write_bytes(b"png")  # referenced nowhere
    gran = {"max_units": 100000, "min_chars": 1}
    units = cc.split_units(md, **cc.granularity(gran))
    article = {u["unit"] for u in units if any("Chapter 2" in h for h in u["headings"])}
    plan = {"paper_key": "k", "md_sha256": cc.sha256(md), "by": "test", "granularity": gran,
            "figures": "referenced_only",
            "units": [{"unit": u["unit"], "keep": u["unit"] in article, "category": "results",
                       "reason": "r"} for u in units]}  # fmt: skip
    res = asyncio.run(cc.apply_plan(plan, tmp_path, apply=True))
    assert res["written"] and res["figures_kept"] == 1  # fig_02, cited by the article
    prov = json.loads((db / "chapter_cuts" / "k.json").read_text())
    assert prov["granularity"] == gran
    assert sorted(prov["figures_moved"]) == ["fig_05.png", "fig_99.png"]
    # the finer split is not the default one: a plan without its granularity
    # would not match the document's units
    assert len(units) != len(cc.split_units(md))
    assert cc.granularity(None) == {
        "max_units": cc.MAX_UNITS,
        "min_chars": cc.MIN_UNIT_CHARS,
    }


def test_a_cut_clears_the_seat_mark_measured_on_the_uncut_text(tmp_path):
    # 2026-10-15: three papers cut to 26-50k tokens kept 141-196k seat marks from their uncut text, so
    # every 131k lane skipped them all night. The cut's last write drops the mark and records why.
    md = _doc(repeat=900)
    db = _workspace(tmp_path, md)
    paper = json.loads((db / "papers.jsonl").read_text())
    paper["curate_min_seat_tokens"] = 151651
    with open(db / "papers.jsonl", "a") as fh:
        fh.write(json.dumps(paper) + "\n")
    units = cc.split_units(md)
    plan = {"paper_key": "k", "md_sha256": cc.sha256(md), "by": "test",
            "units": [{"unit": u["unit"], "keep": u["unit"] == 1, "category": "results", "reason": "r"} for u in units]}  # fmt: skip
    res = asyncio.run(cc.apply_plan(plan, tmp_path, apply=True))
    assert res["written"] and res["min_seat_cleared"] == 151651
    last = [json.loads(x) for x in (db / "papers.jsonl").read_text().splitlines()][-1]
    assert "curate_min_seat_tokens" not in last
    assert last["curate_min_seat_cleared"]["was"] == 151651
    assert last["title"] == "K"  # a full row, never a stub


def test_a_cut_without_a_seat_mark_writes_no_papers_row(tmp_path):
    md = _doc(repeat=900)
    db = _workspace(tmp_path, md)
    before = (db / "papers.jsonl").read_text()
    units = cc.split_units(md)
    plan = {"paper_key": "k", "md_sha256": cc.sha256(md), "by": "test",
            "units": [{"unit": u["unit"], "keep": u["unit"] == 1, "category": "results", "reason": "r"} for u in units]}  # fmt: skip
    res = asyncio.run(cc.apply_plan(plan, tmp_path, apply=True))
    assert res["written"] and res["min_seat_cleared"] == 0
    assert (db / "papers.jsonl").read_text() == before


def test_recut_never_undoes_an_ocr_loop_repair_of_the_live_copy(tmp_path):
    """The OCR-loop stage repairs the live copy only: a recut from the original would revert it."""
    from agent.databank import _JSONL_INDEX

    md = _doc(repeat=900)
    db = _workspace(tmp_path, md)
    units = cc.split_units(md)
    plan = {"paper_key": "k", "md_sha256": cc.sha256(md), "by": "test",
            "units": [{"unit": u["unit"], "keep": True} for u in units]}  # fmt: skip
    asyncio.run(cc.apply_plan(plan, tmp_path, apply=True))
    live = db / "markdown" / "k.md"
    live.write_text(live.read_text() + "\n\nre-read text the original lacks")
    with open(db / "extraction.jsonl", "a") as fh:
        fh.write(
            json.dumps({"paper_key": "k", "ocr_loops": {"status": "released"}}) + "\n"
        )
    _JSONL_INDEX.clear()
    res = asyncio.run(cc.recut(tmp_path, "k", apply=True))
    assert "OCR-loop repairs" in res.get("refused", "")
    assert live.read_text().endswith("re-read text the original lacks")


def test_a_plan_that_moves_data_needs_the_missions_staging(tmp_path):
    """No plan staging_root and a workspace whose mission names no
    dataset_staging_dir: the cut is refused, never applied with the data
    dropped or sent to a corpus the mission does not name."""
    md = _doc(repeat=900)
    db = _workspace(tmp_path, md)
    units = cc.split_units(md)
    plan = {"paper_key": "k", "md_sha256": cc.sha256(md), "by": "test",
            "units": [{"unit": u["unit"], "keep": "dataset" if i == 1 else i == 0}
                      for i, u in enumerate(units)]}  # fmt: skip
    res = asyncio.run(cc.apply_plan(plan, tmp_path, apply=True))
    assert "dataset_staging_dir" in res["refused"]
    assert (db / "markdown" / "k.md").read_text() == md
    assert not (tmp_path.parent / "mineral-refs").exists()
