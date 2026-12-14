"""Identity check (operator, 2026-10-10): is the document a record holds the work the record names?
agent/identity.py (pure), agent/actions/identity_actions.py (routing), the review's layer 2, the fetch paths.
"""

import json

import pytest

from agent import identity as I
from agent.acquisition_routes import pending_new_leads
from agent.actions import curate_doc as cd

TITLE = (
    "Raman spectroscopy of calcite and aragonite polymorphs in marine bivalve shells"
)
REC = {
    "paper_key": "doi_10.1234_shell.2020.001",
    "title": TITLE,
    "doi": "10.1234/shell.2020.001",
    "authors": ["J. Smith", "Brown, A.", "Canjiong 灿炯 LIN 林"],
    "year": 2020,
    "oa_pdf_url": "https://repo.example/item/77.pdf",
    "oa_attempted": ["https://repo.example/item/77.pdf"],
}
FILLER = "\n".join(
    f"Paragraph {i} describes sample preparation and instrument settings."
    for i in range(30)
)


def _v(text, rec=REC, **kw):
    return I.check(rec, text, **kw)["verdict"]


# ── the check ────────────────────────────────────────────────────────


def test_own_doi_or_verbatim_title_matches():
    assert _v(f"# Some header\ndoi: 10.1234/shell.2020.001\n{FILLER}") == I.MATCH
    assert _v(f"# {TITLE.upper()}\nJ. Smith\n{FILLER}") == I.MATCH
    numbered = "1 Raman spectroscopy of calcite and aragonite 2 polymorphs in marine bivalve shells"
    assert _v(f"{numbered}\n{FILLER}") == I.MATCH, "line-numbered manuscripts"


def test_full_coverage_with_an_author_matches_a_retitled_version():
    text = f"# Raman spectroscopy of aragonite and calcite polymorphs: marine bivalve shells revisited\nSmith J.\n{FILLER}"
    assert _v(text) == I.MATCH


def test_a_different_work_with_no_title_words_or_authors_is_routed():
    text = f"# Hard carbon anodes for sodium-ion batteries\nKim, Park\n{FILLER}"
    assert _v(text) == I.WRONG_DOCUMENT


def test_little_overlap_is_only_suspect():
    text = f"# Shell growth bands in marine bivalves\nKim, Park\n{FILLER}"
    r = I.check(REC, text)
    assert r["verdict"] == I.SUSPECT and r["signals"]["title_coverage"] > 0


def test_collections_and_programmes():
    others = {f"k{i}": {"paper_key": f"k{i}", "title": f"Phase field analysis of pearlite growth after nucleation number {i}"}
              for i in range(4)}  # fmt: skip
    index = I.TitleIndex({**others, REC["paper_key"]: REC})
    listing = "\n".join(r["title"] for r in others.values())
    assert (
        I.check(REC, f"# Spring meeting programme\n{listing}\n{FILLER}", index=index)[
            "verdict"
        ]
        == I.COLLECTION
    )
    # its own title AND the others' titles: a programme or a thesis's publication list -- the review decides
    assert (
        I.check(REC, f"# Programme\n{TITLE}\n{listing}\n{FILLER}", index=index)[
            "verdict"
        ]
        == I.UNCLEAR
    )


def test_cases_text_cannot_judge_stay_unclear():
    other = f"# Hard carbon anodes for sodium-ion batteries\n{FILLER}"
    assert (
        _v("# 关键金属铍的电子探针分析\n" + "本研究" * 400) == I.UNCLEAR
    ), "script gap"
    assert _v(other, {**REC, "record_kind": "supplement"}) == I.UNCLEAR
    assert _v(other, {**REC, "paper_key": "x__supp01"}) == I.UNCLEAR
    assert _v("# Supplementary Information\nTable S1\n" + FILLER) == I.UNCLEAR
    assert _v("tiny") == I.UNCLEAR, "empty title pages"
    assert _v(other, {**REC, "title": "Calcite shells"}) == I.UNCLEAR, "short title"
    assert _v(other, body=other + "\n" + TITLE) == I.UNCLEAR, "title deeper in the body"
    long_body = other + "x" * (I.LONG_DOC_CHARS + 1)
    assert (
        _v(other, body=long_body) != I.WRONG_DOCUMENT
    ), "a thesis opening mid-chapter is never routed"


def test_no_authors_needs_another_doi_to_convict():
    rec = {**REC, "authors": []}
    other = f"# Hard carbon anodes for sodium-ion batteries\n{FILLER}"
    assert _v(other, rec) != I.WRONG_DOCUMENT
    assert _v(other + "\nhttps://doi.org/10.5555/other.99", rec) == I.WRONG_DOCUMENT


def test_surnames():
    assert I.surnames(REC["authors"]) == ["smith", "brown", "lin"]
    assert I.surnames([{"name": "García Pérez, María"}]) == ["garciaperez"]
    assert I.surnames(None) == []


# ── rows, quarantine, salvage ────────────────────────────────────────


def test_wrong_document_rows():
    rec = {**REC, "review_status": "accepted", "pack_status": "packed", "dataset_path": "databank/dataset/x.json",
           "identity_bad_sources": ["https://old.example/a.pdf"], "pdf_path": "pdfs/x.pdf", "access_status": "oa_pdf",
           "http_status": 403, "http_content_type": "text/html"}  # fmt: skip
    result = {
        "verdict": I.WRONG_DOCUMENT,
        "signals": {"title_coverage": 0.0},
        "observed_title": "Hard carbon",
    }
    ext, papers = I.wrong_document_rows(rec, result, "test", "2026-10-10T00:00:00Z")
    assert ext["extraction_status"] == I.WRONG_DOCUMENT and ext["md_path"] == ""
    assert papers["access_status"] == "oa_unresolved" and papers["pdf_path"] == ""
    assert papers["identity_bad_sources"] == [
        "https://old.example/a.pdf",
        REC["oa_pdf_url"],
    ]
    assert "review_status" not in papers and "pack_status" not in papers
    assert papers["identity"]["prior"]["review_status"] == "accepted"
    assert papers["title"] == TITLE, "a full row: the record plus the changes"
    # back to acquisition with no failed fetch to describe: an earlier fetch's
    # 403 must not file the paper as a hard wall (never retried)
    assert papers["http_status"] is None and papers["http_content_type"] == ""


def test_quarantine_moves_every_derived_artifact(tmp_path):
    key = REC["paper_key"]
    for rel in (f"pdfs/{key}.pdf", f"databank/markdown/{key}.md", f"databank/figtext/{key}.json",
                f"databank/dataset/{key}.json"):  # fmt: skip
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("x")
    (tmp_path / "databank" / "figures" / key).mkdir(parents=True)
    q = I.quarantine(tmp_path, key, {}, {"verdict": "wrong_document"})
    assert not (tmp_path / "pdfs" / f"{key}.pdf").exists()
    assert (q / "pdfs" / f"{key}.pdf").exists() and (
        q / "databank" / "figures" / key
    ).is_dir()
    assert json.loads((q / "why.json").read_text())["verdict"] == "wrong_document"
    assert I.quarantine(tmp_path, key, {}, {}) is None, "nothing left to move"


def test_salvage_target_takes_a_record_without_a_document():
    bank = {
        REC["paper_key"]: REC,
        "real": {"paper_key": "real", "title": "Hard carbon anodes for sodium-ion batteries from waste rosewood",
                 "access_status": "oa_unresolved"},
        "done": {"paper_key": "done", "title": "Sodium-ion battery cathodes based on layered oxides of iron",
                 "pdf_path": "pdfs/done.pdf", "extraction_status": "extracted"},
    }  # fmt: skip
    index = I.TitleIndex(bank)
    text = (
        "# Hard carbon anodes for sodium-ion batteries from waste rosewood\n" + FILLER
    )
    assert I.salvage_target(index, text, REC["paper_key"], bank) == "real"
    text2 = "# Sodium-ion battery cathodes based on layered oxides of iron\n" + FILLER
    assert (
        I.salvage_target(index, text2, REC["paper_key"], bank) == ""
    ), "it has its own document"


def test_salvage_never_follows_a_cited_title():
    bank = {
        REC["paper_key"]: REC,
        "book": {"paper_key": "book", "title": "Mars: An Introduction to its Interior, Surface and Atmosphere",
                 "access_status": "closed"},
    }  # fmt: skip
    index = I.TitleIndex(bank)
    text = ("# The potassic sedimentary rocks in Gale Crater, Mars\n" + FILLER
            + "\nas reviewed in Mars: An Introduction to its Interior, Surface and Atmosphere (2008)\n")  # fmt: skip
    assert I.salvage_target(index, text, REC["paper_key"], bank) == ""


def test_salvage_refuses_an_ambiguous_title_region():
    bank = {
        REC["paper_key"]: REC,
        "a": {"paper_key": "a", "title": "Hard carbon anodes for sodium-ion batteries from waste rosewood"},
        "b": {"paper_key": "b", "title": "Sodium-ion battery cathodes based on layered oxides of iron"},
    }  # fmt: skip
    text = f"# {bank['a']['title']}\n# {bank['b']['title']}\n{FILLER}"
    assert I.salvage_target(I.TitleIndex(bank), text, REC["paper_key"], bank) == ""


# ── layer 1 at the OCR booking, on a real workspace ──────────────────


def _workspace(tmp_path, records, md: dict[str, str]):
    db = tmp_path / "databank"
    (db / "markdown").mkdir(parents=True)
    (tmp_path / "pdfs").mkdir()
    with open(db / "papers.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    for k, text in md.items():
        (db / "markdown" / f"{k}.md").write_text(text, encoding="utf-8")
        (tmp_path / "pdfs" / f"{k}.pdf").write_bytes(b"%PDF-1.4 test")


@pytest.mark.asyncio
async def test_gate_routes_a_wrong_document_and_salvages_it(tmp_path, monkeypatch):
    from agent.actions import identity_actions as IA
    from agent import databank as sa
    from agent.effects.local import LocalEffects

    sa._JSONL_INDEX.clear()
    monkeypatch.setitem(IA._INDEX, "index", None)
    key = REC["paper_key"]
    real = {"paper_key": "real", "title": "Hard carbon anodes for sodium-ion batteries from waste rosewood",
            "access_status": "oa_unresolved", "authors": ["Kim, H."]}  # fmt: skip
    _workspace(tmp_path, [REC, real], {key: f"# {real['title']}\nKim H.\n{FILLER}"})
    fx = LocalEffects(str(tmp_path))
    rec = {**REC, "extraction_status": "extracted", "md_path": f"databank/markdown/{key}.md",
           "pdf_path": f"pdfs/{key}.pdf", "access_status": "oa_pdf"}  # fmt: skip
    finish = await IA.gate_extraction(fx, key, rec)
    assert (
        finish is not None
        and rec["extraction_status"] == I.WRONG_DOCUMENT
        and rec["md_path"] == ""
    )
    await sa.append_extraction_records(fx, [rec])  # what the drain does next
    out = await finish()
    assert out["salvaged_to"] == "real"
    db = await sa.read_databank(fx)
    assert (
        db[key]["access_status"] == "oa_unresolved"
        and db[key]["extraction_status"] == I.WRONG_DOCUMENT
    )
    assert db[key]["identity_bad_sources"] == [REC["oa_pdf_url"]]
    assert (
        db["real"]["access_status"] == "oa_pdf"
        and db["real"]["pdf_path"] == "pdfs/real.pdf"
    )
    assert (tmp_path / "pdfs" / "real.pdf").exists() and not (
        tmp_path / "pdfs" / f"{key}.pdf"
    ).exists()
    assert (
        tmp_path / db[key]["identity"]["quarantine"] / "pdfs" / f"{key}.pdf"
    ).exists()
    sa._JSONL_INDEX.clear()


@pytest.mark.asyncio
async def test_gate_leaves_a_matching_document_alone(tmp_path, monkeypatch):
    from agent.actions import identity_actions as IA
    from agent.effects.local import LocalEffects

    monkeypatch.setitem(IA._INDEX, "index", None)
    key = REC["paper_key"]
    _workspace(tmp_path, [REC], {key: f"# {TITLE}\nSmith J.\n{FILLER}"})
    rec = {
        **REC,
        "extraction_status": "extracted",
        "md_path": f"databank/markdown/{key}.md",
    }
    assert await IA.gate_extraction(LocalEffects(str(tmp_path)), key, rec) is None
    assert rec["extraction_status"] == "extracted"
    rec2 = {**rec, "extraction_status": "extract_failed"}
    assert await IA.gate_extraction(LocalEffects(str(tmp_path)), key, rec2) is None


# ── layers 2 and 3: routing a record already booked ──────────────────


def _booked_wrong_document(tmp_path):
    """A workspace whose record is booked extracted and accepted on another
    work's PDF, markdown and figure readings; the work it holds has a record
    of its own with no document. Returns (key, the record, that work's title)."""
    from agent import databank as dbk

    dbk._JSONL_INDEX.clear()
    key = REC["paper_key"]
    real = {"paper_key": "real", "title": "Hard carbon anodes for sodium-ion batteries from waste rosewood",
            "access_status": "oa_unresolved", "authors": ["Kim, H."]}  # fmt: skip
    from tests.conftest import databank_files

    rec = {**REC, "extraction_status": "extracted", "review_status": "accepted",
           "md_path": f"databank/markdown/{key}.md", "pdf_path": f"pdfs/{key}.pdf",
           "access_status": "oa_pdf"}  # fmt: skip
    _workspace(tmp_path, [], {key: f"# {real['title']}\nKim H.\n{FILLER}"})
    for rel, text in databank_files([rec, real]).items():
        (tmp_path / rel).write_text(text)
    (tmp_path / "databank" / "figtext").mkdir()
    (tmp_path / "databank" / "figtext" / f"{key}.json").write_text("{}")
    return key, rec, real["title"]


_PAPERS, _SIDECAR = ("append_file", "databank/papers.jsonl"), (
    "append_file",
    "databank/extraction.jsonl",
)


@pytest.mark.asyncio
@pytest.mark.parametrize("salvage", [True, False], ids=["salvaged", "no_salvage"])
async def test_route_wrong_document_takes_a_booked_paper_out_of_every_lane(
    tmp_path, monkeypatch, salvage
):
    """The curator's layer 2, the long-document screen and the oversize reader
    route a record ALREADY booked `extracted` here; their own tests replace
    it. The extraction row goes first (`wrong_document`: no lane selects it),
    then the document and what was made from it leave for the quarantine, then
    the papers row sends the paper back to acquisition; with salvage the PDF
    first goes to the record whose paper it is."""
    from agent import databank as dbk
    from agent.actions import identity_actions as IA
    from agent.effects.local import LocalEffects
    from tests.conftest import RecordingEffects

    monkeypatch.setitem(IA._INDEX, "index", None)
    key, rec, title = _booked_wrong_document(tmp_path)
    fx = RecordingEffects(LocalEffects(str(tmp_path)))
    out = await IA.route_wrong_document(
        fx,
        rec,
        {"verdict": I.WRONG_DOCUMENT, "observed_title": title, "layer": 2},
        "identity: curator data review (layer 2)",
        salvage=salvage,
    )

    db = await dbk.read_databank(fx)
    assert db[key]["extraction_status"] == I.WRONG_DOCUMENT and db[key]["md_path"] == ""
    assert db[key]["access_status"] == "oa_unresolved" and db[key]["pdf_path"] == ""
    assert db[key]["identity_bad_sources"] == [REC["oa_pdf_url"]]
    assert "review_status" not in dbk.jsonl_rows(tmp_path / dbk.DATABANK_PATH)[key]
    q = tmp_path / out["quarantine"]
    for rel in (
        f"pdfs/{key}.pdf",
        f"databank/markdown/{key}.md",
        f"databank/figtext/{key}.json",
    ):
        assert (q / rel).exists() and not (tmp_path / rel).exists(), rel
    if salvage:
        # its own safe row, the salvaged record's two rows (safe first), its activating row
        assert fx.writes == [_SIDECAR, _SIDECAR, _PAPERS, _PAPERS]
        assert (
            out["salvaged_to"] == "real" and (tmp_path / "pdfs" / "real.pdf").exists()
        )
        assert db["real"]["access_status"] == "oa_pdf"
        assert db["real"]["pdf_path"] == "pdfs/real.pdf"
    else:
        assert fx.writes == [_SIDECAR, _PAPERS]
        assert (
            out["salvaged_to"] == "" and not (tmp_path / "pdfs" / "real.pdf").exists()
        )
        assert db["real"]["access_status"] == "oa_unresolved"
    dbk._JSONL_INDEX.clear()


@pytest.mark.asyncio
async def test_a_crash_before_the_papers_row_leaves_the_document_out_of_every_lane(
    tmp_path, monkeypatch
):
    """The safe side first: a crash before the activating row leaves the
    wrong document quarantined and its record `wrong_document`, which no
    lane selects; acquisition is armed only by the row that did not land."""
    from agent import databank as dbk
    from agent.actions import identity_actions as IA
    from agent.effects.local import LocalEffects
    from tests.conftest import RecordingEffects, WriteCrash

    monkeypatch.setitem(IA._INDEX, "index", None)
    key, rec, title = _booked_wrong_document(tmp_path)
    fx = RecordingEffects(LocalEffects(str(tmp_path)), crash_at=2)
    with pytest.raises(WriteCrash):
        await IA.route_wrong_document(
            fx,
            rec,
            {"verdict": I.WRONG_DOCUMENT, "observed_title": title},
            "test",
            salvage=False,
        )
    db = await dbk.read_databank(fx.inner)
    assert db[key]["extraction_status"] == I.WRONG_DOCUMENT and db[key]["md_path"] == ""
    assert db[key]["access_status"] == "oa_pdf", "acquisition not yet armed"
    assert not (
        tmp_path / "pdfs" / f"{key}.pdf"
    ).exists(), "the files left before the papers row"
    dbk._JSONL_INDEX.clear()
    dbk._JSONL_INDEX.clear()


# ── acquisition skips a source that served another work ──────────────


def test_fetch_paths_skip_identity_bad_sources():
    rec = {"oa_new_leads": ["https://a.example/x.pdf", "https://b.example/y.pdf"],
           "identity_bad_sources": ["https://a.example/x.pdf"], "oa_attempted": []}  # fmt: skip
    assert pending_new_leads(rec) == ["https://b.example/y.pdf"]


# ── layer 2: the data review reads the identity ──────────────────────


def _cs():
    from agent.actions import charters as ch
    from tests.conftest import MINIMAL_CHARTERS

    return ch.parse_charter_text(MINIMAL_CHARTERS)


def _review_fx(identity, doc_title="Hard carbon anodes"):
    from tests.conftest import SessionScriptEffects, json_fence

    data = json_fence({"identity": identity, "document_title": doc_title, "verdict": "usable", "document_form": "article",
               "values": "in_text", "summary": "S", "issues": []})  # fmt: skip
    return SessionScriptEffects(
        [data] + [json_fence({"fit": "none", "reason": "no"})] * 8
    )


@pytest.mark.asyncio
async def test_review_reading_a_different_work_routes_it():
    from agent.actions import curation_actions as ca

    fx = _review_fx("different_work")
    doc = f"# Hard carbon anodes for sodium-ion batteries\n{FILLER}"
    r = await ca._review_with_charters(fx, REC["paper_key"], doc, REC, _cs())
    assert (
        r["status"] == "wrong_document" and r["identity"]["verdict"] == I.WRONG_DOCUMENT
    )
    assert (
        r["identity"]["layer"] == 2
        and r["identity"]["observed_title"] == "Hard carbon anodes"
    )
    assert len(fx.prompts) == 1, "no charter turn is spent on a wrong document"
    assert TITLE in fx.prompts[0], "the reviewer reads the record's title"


@pytest.mark.asyncio
async def test_text_carrying_the_records_doi_overrules_the_reading():
    from agent.actions import curation_actions as ca

    fx = _review_fx("different_work")
    doc = f"# Something\ndoi: 10.1234/shell.2020.001\n{FILLER}"
    r = await ca._review_with_charters(fx, REC["paper_key"], doc, REC, _cs())
    assert r["status"] != "wrong_document"
    assert any("identity: the review read different_work" in i for i in r["issues"])


@pytest.mark.asyncio
async def test_a_collection_reading_is_not_overruled_by_a_listed_title():
    from agent.actions import curation_actions as ca

    fx = _review_fx("collection", "第191回春季講演大会プログラム")
    doc = f"# Programme\n{TITLE}\n{FILLER}"
    r = await ca._review_with_charters(fx, REC["paper_key"], doc, REC, _cs())
    assert r["status"] == "wrong_document" and r["identity"]["verdict"] == I.COLLECTION


@pytest.mark.asyncio
async def test_drain_routes_layer_two_and_books_no_review(monkeypatch):
    from agent.actions import curation_actions as ca
    from agent.actions import identity_actions as IA
    from tests.conftest import (
        clear_curate_state,
        curate_bank_files,
        curate_paper,
        curate_step,
    )
    from agent.effects.mock import MockEffects

    clear_curate_state()
    fx = MockEffects(files=curate_bank_files([curate_paper("p", figtext_status="figtext_done")], {"p": "doc"}),
                     pool_health={"kvPoolTokens": 65536})  # fmt: skip
    routed = []

    async def fake_select(effects, databank, budget):
        if routed:
            return "", ""
        cd.CURATE_CLAIMS.add("p")
        return "p", "doc"

    async def fake_review(effects, key, doc, rec=None):
        return {"paper_key": key, "session_id": "",
                "review": {"status": "wrong_document", "identity": {"verdict": I.WRONG_DOCUMENT}}}  # fmt: skip

    async def fake_route(effects, rec, result, by, **kw):
        routed.append((rec["paper_key"], result["verdict"], by))
        return {}

    monkeypatch.setattr(ca, "select_curate_paper", fake_select)
    monkeypatch.setattr(ca, "_curate_stateless", fake_review)
    monkeypatch.setattr(IA, "route_wrong_document", fake_route)
    await ca.action_curate_drain_batch(curate_step(fx))
    assert routed == [
        ("p", I.WRONG_DOCUMENT, "identity: curator data review (layer 2)")
    ]
    from agent.databank import read_databank

    assert not (await read_databank(fx))["p"].get(
        "review_status"
    ), "nothing about the paper is booked"
    assert "p" not in cd.CURATE_CLAIMS
    clear_curate_state()


def _cut_review_fx(original: str):
    from tests.conftest import SessionScriptEffects, json_fence

    data = json_fence({"identity": "different_work", "document_title": "Thesis Summary and Future Work",
               "verdict": "usable", "document_form": "thesis", "values": "in_text", "summary": "S",
               "issues": []})  # fmt: skip
    files = {"databank/papers.jsonl": ""}
    if original:
        files[f"databank/markdown/_chapter_cut/{REC['paper_key']}.md"] = original
    return SessionScriptEffects(
        [data] + [json_fence({"fit": "none", "reason": "no"})] * 8, files=files
    )


@pytest.mark.asyncio
async def test_a_cut_document_is_identified_by_its_original_not_its_kept_chapters():
    """2026-10-15: a JCU thesis cut by the Sonnet reader lost its front matter; its first kept chapter was
    "Thesis Summary and Future Work", the review read another work, and the cut text carried neither the
    DOI nor the title -- quarantined, back to acquisition. The original, which the cut keeps, carries both.
    """
    from agent.actions import curation_actions as ca

    fx = _cut_review_fx(f"# {TITLE}\ndoi: 10.1234/shell.2020.001\n{FILLER}")
    doc = f"# Thesis Summary and Future Work\n{FILLER}"
    rec = {**REC, "chapter_cut": {"provenance": "databank/chapter_cuts/x.json"}}
    r = await ca._review_with_charters(fx, REC["paper_key"], doc, rec, _cs())
    assert r["status"] != "wrong_document"
    assert any("identity: the review read different_work" in i for i in r["issues"])


@pytest.mark.asyncio
async def test_a_cut_document_whose_original_is_another_work_is_still_routed():
    from agent.actions import curation_actions as ca

    fx = _cut_review_fx(f"# Some other thesis entirely\n{FILLER}")
    doc = f"# Thesis Summary and Future Work\n{FILLER}"
    rec = {**REC, "chapter_cut": {"provenance": "databank/chapter_cuts/x.json"}}
    r = await ca._review_with_charters(fx, REC["paper_key"], doc, rec, _cs())
    assert r["status"] == "wrong_document"
