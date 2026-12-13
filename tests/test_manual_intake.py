"""tools/manual_intake.py: list parsing, first-page matching, host inference,
ranking order, HTML fragment extraction and the rows it books."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

import tools.manual_intake as intake


def test_the_fetch_lists_live_beside_the_ledger_and_the_brief_ships_with_the_tool():
    """The fetch lists are the corpus's own intake records: they sit in
    <corpus>/manual_intake/lists/, beside the ledger whose export rows cite them."""
    root = Path(__file__).resolve().parents[1]
    assert intake.REPO == root
    assert intake.LISTS == intake.INTAKE / "lists"
    assert intake.BRIEF.is_file()


def _papers():
    rows = [
        (
            "doi_10.1002_jrs.4417",
            "10.1002/jrs.4417",
            "Recent advances in linear and nonlinear Raman spectroscopy. Part VII",
        ),
        (
            "doi_10.1002_jrs.4000",
            "10.1002/jrs.4000",
            "Recent advances in linear and nonlinear Raman spectroscopy. Part VI",
        ),
        ("title_x", "", "X線散乱で調べるPMN-30%PT正方晶相の90度ドメイン境界"),
        (
            "doi_10.1002_jrs.5214",
            "10.1002/jrs.5214",
            "Comparison of seven portable Raman spectrometers: beryl as a case study",
        ),
        ("doi_generic", "10.1/g", "Raman spectroscopy of minerals"),
    ]
    return {k: {"paper_key": k, "doi": d, "title": t} for k, d, t in rows}


def test_parse_list_reads_positions_and_keys(tmp_path):
    md = tmp_path / "l.md"
    md.write_text(
        "# x\n\n2. Open each link.\n\n1. [A title](https://s)\n   Venue · 2013 · doi 10.1/a · `doi_10.1_a`\n\n"
        "2. [B](https://s)\n   venue unknown · no DOI · `title_b`\n\n**3. [C](https://s)\n   x · `title_c`\n\n"
        "~~4. [D](https://s)~~\n   x · `title_d`\n\n| 1 | PDF | host |\n"
    )
    assert intake.parse_list(md) == [
        (1, "doi_10.1_a"),
        (2, "title_b"),
        (3, "title_c"),
        (4, "title_d"),
    ]


def test_longest_title_wins_and_cjk_matches_across_spaces():
    idx = intake.TitleIndex(_papers())
    page = "Review DOI 10.1002/jrs.4417 Recent advances in linear and\nnonlinear Raman spectroscopy. Part VII† Laurence Nafie"
    key, why = intake.decide(idx.candidates(page), {"doi_10.1002_jrs.4417"})
    assert key == "doi_10.1002_jrs.4417" and why == "doi+title"
    page = "Recent advances in linear and nonlinear Raman spectroscopy. Part VII (no DOI on this page)"
    assert (
        intake.decide(
            idx.candidates(page), {"doi_10.1002_jrs.4417", "doi_10.1002_jrs.4000"}
        )[0]
        == "doi_10.1002_jrs.4417"
    )
    jp = "日本物理学会 15pK107-5 X 線散乱で調べる PMN-30%PT 正方晶相の 90 度ドメイン境界 量研"
    assert (
        intake.decide(intake.TitleIndex(_papers()).candidates(jp), {"title_x"})[0]
        == "title_x"
    )


def test_unlisted_matches_need_a_doi_or_a_long_title():
    idx = intake.TitleIndex(_papers())
    stray = "A paper about Raman spectroscopy of minerals in general, with nothing else matching."
    key, why = intake.decide(idx.candidates(stray), set())
    assert key is None and "weak match" in why
    beryl = "DOI 10.1002/jrs.5214 Comparison of seven portable Raman spectrometers: beryl as a case study Jan Jehlička"
    assert intake.decide(idx.candidates(beryl), set())[0] == "doi_10.1002_jrs.5214"
    assert (
        intake.decide(idx.candidates("nothing relevant here at all"), set())[0] is None
    )


def test_title_word_coverage_never_passes_for_a_verbatim_match():
    papers = {
        "doi_10.1016_j.proche.2013.03.007": {
            "paper_key": "doi_10.1016_j.proche.2013.03.007",
            "doi": "10.1016/j.proche.2013.03.007",
            "title": "Pigments and Mixtures Identification by Visible Reflectance Spectroscopy",
        }
    }
    idx = intake.TitleIndex(papers)
    rembrandt = (
        "npj heritage science https://doi.org/10.1038/s40494-025-01572-7 Identification of yellow lake pigments in paintings "
        "by Rembrandt and Vermeer. Mixtures of pigments were studied with visible reflectance spectroscopy."
    )
    c = idx.candidates(rembrandt)
    assert c and not c[0]["contained"] and c[0]["score"] < 1.0
    key, why = intake.decide(c, set())  # unlisted: word coverage alone is not enough
    assert key is None and "weak match" in why
    assert intake.decide(c, {"doi_10.1016_j.proche.2013.03.007"}) == (
        "doi_10.1016_j.proche.2013.03.007",
        "title-words",
    )


def test_holds_itself_catches_the_wrong_document():
    rec = _papers()["doi_10.1002_jrs.5214"]
    assert not intake.holds_itself(
        rec,
        "Regulating closed pore structure enables improved sodium storage for hard carbon",
    )
    assert intake.holds_itself(
        rec, "Comparison of seven portable Raman\nspectrometers: beryl as a case study"
    )


@pytest.mark.parametrize(
    "name,text,host",
    [
        ("Comparison_of_seven_portable_Raman_spect.pdf", "", "academia.edu"),
        ("1-s2.0-S1878929310000058-main.pdf", "", "publisher:elsevier"),
        (
            "Water Resources Research - 2012 - Robinet - Effects of mineral.pdf",
            "",
            "publisher:wiley",
        ),
        ("applsci-14-05755-v3.pdf", "", "publisher:mdpi"),
        (
            "bitstream_117241.pdf",
            "To cite this version: Basile Radisson",
            "repository:hal",
        ),
        (
            "paper.pdf",
            "See discussions at https://www.researchgate.net/publication/123",
            "researchgate",
        ),
        ("74.1_2577.pdf", "", "unknown"),
    ],
)
def test_infer_host(name, text, host):
    rec = {
        "title": "Comparison of seven portable Raman spectrometers: beryl as a case study"
    }
    assert intake.infer_host(Path(name), text, rec) == host


def test_english_heuristic_and_failure_class():
    assert intake.is_english(
        {"title": "Recent advances in linear and nonlinear Raman spectroscopy"}
    )
    assert not intake.is_english(
        {"title": "Stabilité des écoulements de canal à densité variable"}
    )
    assert not intake.is_english({"title": "显微共聚焦拉曼光谱对微量血迹的分析及成像"})
    assert not intake.is_english({"title": "Anything", "language": "de"})
    assert intake.failure_class({"http_status": 403}) == "bot wall"
    landing = {
        "http_status": 200,
        "http_content_type": "text/html",
        "http_refused": "html",
    }
    assert intake.failure_class(landing) == "bot wall"
    for gone in (400, 404, 410):
        assert intake.failure_class({"http_status": gone}) == "dead link"
    # no response at all (DNS, TLS): nothing to classify
    assert intake.failure_class({"http_status": None}) == "other"


def test_ranking_orders_tier_then_english_then_bot_wall():
    exact = [{"aspect": "a", "relevance": "exact"}] * 3
    reviewed = [
        {
            "paper_key": f"r{i}",
            "review_status": "accepted" if i % 10 < 9 else "denied",
            "tags": exact,
            "title": "Raman mineral spectra",
        }
        for i in range(100)
    ] + [
        {
            "paper_key": f"d{i}",
            "review_status": "denied" if i % 10 < 8 else "accepted",
            "tags": [],
            "title": "Unrelated topic",
        }
        for i in range(100)
    ]
    pool = [
        {
            "paper_key": "low_en_wall",
            "tags": [],
            "title": "Unrelated topic of the day",
            "failure_reason": "HTTP 403",
            "http_status": 403,
        },
        {
            "paper_key": "high_de_wall",
            "tags": exact,
            "title": "Raman Spektren der Minerale und die Analyse",
            "failure_reason": "HTTP 403",
            "http_status": 403,
        },
        {
            "paper_key": "high_en_dead",
            "tags": exact,
            "title": "Raman spectra of minerals",
            "failure_reason": "HTTP 404",
            "http_status": 404,
        },
        {
            "paper_key": "high_en_wall",
            "tags": exact,
            "title": "Raman spectra of the minerals",
            "failure_reason": "HTTP 403",
            "http_status": 403,
        },
    ]
    papers = {r["paper_key"]: r for r in reviewed + pool}
    items, fit = intake.rank_pool(papers, pool)
    assert [it["rec"]["paper_key"] for it in items] == [
        "high_en_wall",
        "high_en_dead",
        "high_de_wall",
        "low_en_wall",
    ]
    assert (
        fit["auc"] > 0.8 and items[0]["tier"] == "high" and items[-1]["tier"] == "low"
    )


def test_paper_row_replacement_clears_the_old_verdict_and_tags_asn_copies():
    rec = {
        "paper_key": "k",
        "status": "cataloged",
        "access_status": "oa_pdf",
        "pdf_path": "pdfs/k.pdf",
        "license": "",
        "review_status": "denied",
        "deny_category": "corpus_fit",
        "figtext_status": "figtext_done",
        "title": "T",
    }
    p = {
        "action": "REPLACE",
        "kind": "pdf",
        "host": "academia.edu",
        "file": Path("x.pdf"),
        "sha256": "h",
        "match": "doi+title",
        "pos": None,
    }
    row = intake.paper_row(rec, p, "unlisted", "now")
    assert (
        "review_status" not in row
        and "deny_category" not in row
        and "figtext_status" not in row
    )
    assert (
        row["status"] == "cataloged"
        and row["access_status"] == "oa_pdf"
        and row["license"] == "restricted-asn"
    )
    assert (
        row["retrieval_method"] == "operator_browser"
        and row["manual_intake"]["replaced_wrong_document"]
    )
    new = intake.paper_row(
        {
            **rec,
            "license": "cc-by",
            "status": "candidate",
            "access_status": "oa_unresolved",
            "pdf_path": "",
        },
        {**p, "action": "NEW-HTML", "kind": "html"},
        "l.md",
        "now",
    )
    assert (
        new["license"] == "cc-by"
        and new["status"] == "acquired"
        and new["access_status"] == "oa_html"
    )
    assert (
        new["review_status"] == "denied"
    )  # NEW never touches a verdict; only REPLACE clears one


@pytest.mark.skipif(shutil.which("pandoc") is None, reason="pandoc not installed")
def test_html_fragment_takes_the_content_container_not_the_menus():
    body = "Lorem ipsum spectra. " * 100
    page = (
        "<html><body><div class='nav'><p>Home Programme Sessions SSHADE-BandList search</p></div>"
        "<div class='abstract'><h1>SSHADE-BandList, the new database of spectroscopy band lists of solids</h1>"
        f"<div class='authors'>B. Schmitt</div><div class='content'><p>{body}</p></div></div>"
        "<div class='footer'><p>Imprint Data protection</p></div></body></html>"
    )
    ast = json.loads(
        subprocess.run(
            ["pandoc", "-f", "html", "-t", "json"],
            input=page,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    blocks = intake.html_fragment(
        ast, "SSHADE-BandList, the new database of spectroscopy band lists of solids"
    )
    text = intake._stringify(blocks)
    assert "B. Schmitt" in text and "Lorem ipsum" in text
    assert "Imprint" not in text and "Programme" not in text


@pytest.mark.skipif(shutil.which("pandoc") is None, reason="pandoc not installed")
def test_embedded_badges_and_their_empty_links_are_dropped():
    page = (
        "<p><b>B. Schmitt</b><a href='https://orcid.org/1'><img src='data:image/svg+xml;utf8,%3Csvg%3E'></a>, "
        "M. Furrer <img src='fig.png' alt='Figure 1'></p>"
    )
    ast = json.loads(
        subprocess.run(
            ["pandoc", "-f", "html", "-t", "json"],
            input=page,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    doc = {**ast, "blocks": intake._strip_embedded(ast["blocks"])}
    md = subprocess.run(
        ["pandoc", "-f", "json", "-t", "gfm-raw_html"],
        input=json.dumps(doc),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert (
        "data:" not in md
        and "orcid" not in md
        and "fig.png" in md
        and "B. Schmitt" in md
    )


def test_body_match_finds_a_listed_title_past_the_cover_pages(tmp_path):
    import pymupdf

    doc = pymupdf.open()
    for text in (
        "Serbian Ceramic Society Conference Book of Abstracts",
        "Editors and publisher",
        "KN 5 Synthesis of Ce/Ru Doped ZnO photocatalysts to the degradation of emerging pollutants. Abstract text.",
    ):
        doc.new_page().insert_text((72, 72), text, fontsize=8)
    f = tmp_path / "book.pdf"
    doc.save(f)
    papers = {
        "k69": {
            "title": "Synthesis of Ce/Ru Doped ZnO photocatalysts to the degradation of emerging pollutants"
        },
        "k1": {"title": "Something else entirely about Raman spectra of carbonates"},
    }
    assert intake.body_match(f, papers, {"k69": 69, "k1": 1}) == (
        "k69",
        "title on page 3",
    )
    assert (
        intake.body_match(f, papers, {"k1": 1})[0] is None
    )  # only LISTED titles count


def test_body_match_refuses_a_paper_that_cites_the_listed_title(tmp_path, monkeypatch):
    import pymupdf

    # The operator's intake ledger is not this test's input (it was read from
    # the real corpus directory until 2026-12-13).
    monkeypatch.setattr(intake, "read_ledger", lambda: [])

    doc = pymupdf.open()
    doc.new_page().insert_text(
        (72, 72),
        "npj heritage science https://doi.org/10.1038/s40494-025-01572-7 Yellow lakes in Rembrandt",
        fontsize=8,
    )
    doc.new_page().insert_text((72, 72), "Results and discussion", fontsize=8)
    doc.new_page().insert_text(
        (72, 72),
        "References 12. Identification and mapping of ancient pigments in a Roman Egyptian portrait",
        fontsize=8,
    )
    f = tmp_path / "s40494-025-01572-7.pdf"
    doc.save(f)
    papers = {
        "k99": {
            "paper_key": "k99",
            "doi": "10.1186/s40494-019-0348-9",
            "title": "Identification and mapping of ancient pigments in a Roman Egyptian portrait",
        }
    }
    plans = intake.plan_ingest([f], papers, {"k99": 99}, replace=False)
    assert (
        plans[0]["action"] == "UNMATCHED" and "different DOI" in plans[0]["why"]
    )  # cited in the body (page 3)
    doc = pymupdf.open()
    doc.new_page().insert_text(
        (72, 72),
        "npj heritage science https://doi.org/10.1038/s40494-025-01572-7 Yellow lakes in Rembrandt",
        fontsize=8,
    )
    doc.new_page().insert_text(
        (72, 72),
        "12. Identification and mapping of ancient pigments in a Roman Egyptian portrait",
        fontsize=8,
    )
    g = tmp_path / "short.pdf"
    doc.save(g)
    plans = intake.plan_ingest([g], papers, {"k99": 99}, replace=False)
    assert (
        plans[0]["action"] == "UNMATCHED" and "different DOI" in plans[0]["why"]
    )  # cited on page 2


def test_body_match_reads_a_line_numbered_manuscript(tmp_path):
    """2026-10-02: two author manuscripts number every line, the numbers land
    inside the title, and the verbatim match never saw them."""
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    for i, line in enumerate(
        (
            "Post-Landing Major Element Quantification Using",
            "SuperCam Laser Induced Breakdown Spectroscopy",
            "R.B. Anderson, O. Forni, A. Cousin",
        )
    ):
        page.insert_text((40, 72 + 14 * i), f"{i + 1}", fontsize=8)
        page.insert_text((72, 72 + 14 * i), line, fontsize=8)
    f = tmp_path / "manuscript.pdf"
    doc.save(f)
    papers = {
        "k31": {
            "title": "Post-landing major element quantification using SuperCam laser induced breakdown spectroscopy"
        },
        "k32": {"title": "Post-landing calibration of a different instrument entirely"},
    }
    assert intake.body_match(f, papers, {"k31": 31, "k32": 32}) == (
        "k31",
        "title on page 1 (line numbers ignored)",
    )


def test_filename_match_books_a_file_saved_under_its_listed_title(tmp_path):
    papers = {
        "k52": {
            "title": "Optimisation of fast quantification of fluorine content using handheld laser induced breakdown spectroscopy"
        },
        "k9": {"title": "A short title"},
    }
    f = tmp_path / (
        "Optimisation of fast quantification of fluorine content using handheld laser induced breakdown spectroscopy.pdf"
    )
    assert intake.filename_match(f, papers, {"k52": 52, "k9": 9}) == "k52"
    assert intake.filename_match(f, papers, {"k9": 9}) is None, "only LISTED titles"
    assert (
        intake.filename_match(tmp_path / "A short title.pdf", papers, {"k9": 9}) is None
    )


def test_assign_books_a_file_no_text_check_can_match(tmp_path, monkeypatch):
    """A scan with no text layer: the operator names the record."""
    import pymupdf

    doc = pymupdf.open()
    doc.new_page()  # a page with no text at all
    f = tmp_path / "scan.pdf"
    doc.save(f)
    papers = {"k74": {"title": "Archaeometric application of the Raman microprobe"}}
    monkeypatch.setattr(intake, "read_ledger", lambda: [])
    plans = intake.plan_ingest([f], papers, {"k74": 74}, False)
    assert plans[0]["action"] == "UNMATCHED"
    plans = intake.plan_ingest([f], papers, {"k74": 74}, False, {"scan.pdf": "k74"})
    assert plans[0]["key"] == "k74" and plans[0]["match"] == "assigned by the operator"
    assert plans[0]["action"] == "NEW"


def test_hal_id_match_reads_the_cover_sheet():
    papers = {
        "k85": {"oa_pdf_url": "https://theses.hal.science/tel-05326197/document"},
        "k86": {"oa_pdf_urls": ["https://hal.science/hal-04763842v1/document"]},
    }
    cover = "HAL Id: tel-05326197 https://theses.hal.science/tel-05326197v1 Submitted on 22 Oct 2025"
    assert intake.hal_id_match(cover, papers, {"k85": 85, "k86": 86}) == "k85"
    assert (
        intake.hal_id_match("HAL Id: hal-04763842", papers, {"k85": 85, "k86": 86})
        == "k86"
    )
    assert (
        intake.hal_id_match(cover, papers, {"k86": 86}) is None
    ), "only LISTED records"
    assert intake.hal_id_match("HAL Id: tel-0532619", papers, {"k85": 85}) is None


def test_compact_folds_accents():
    assert intake.compact("Greffage de copolymères antibactériens") == intake.compact(
        "GREFFAGE DE COPOLYMERES ANTIBACTERIENS"
    )
    assert intake.compact("ﬁbre") == "fibre", "ligatures still fold"


def test_a_requeue_undoes_an_earlier_miss_but_not_a_later_one():
    events = [
        {"event": "miss", "key": "a"},
        {"event": "miss", "key": "b"},
        {"event": "requeue", "key": "a", "why": "partial PDF"},
        {"event": "requeue", "key": "b", "why": "x"},
        {"event": "miss", "key": "b"},  # missed again after the requeue
    ]
    assert intake.missed_keys(events) == {"b"}
    assert intake.requeue_notes(events) == {"a": "partial PDF", "b": "x"}


def test_requeue_moves_the_partial_and_refuses_booked_records(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus"
    (corpus / "databank").mkdir(parents=True)
    rows = [
        {"paper_key": "k1", "title": "T1", "access_status": "oa_unresolved"},
        {"paper_key": "k2", "title": "T2", "access_status": "oa_pdf"},
    ]
    (corpus / "databank" / "papers.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n"
    )
    monkeypatch.setattr(intake, "CORPUS", corpus)
    monkeypatch.setattr(intake, "DATABANK", corpus / "databank")
    monkeypatch.setattr(intake, "INTAKE", corpus / "manual_intake")
    monkeypatch.setattr(intake, "LEDGER", corpus / "manual_intake" / "ledger.jsonl")
    part = tmp_path / "Grot_05.pdf"
    part.write_bytes(b"%PDF-1.4 partial")

    def run(*argv):
        import argparse  # the parser lives in main(); call the command directly

        ns = argparse.Namespace(
            key=argv[0], why="pp. 18-46 missing", partial=argv[1], apply=True
        )
        return intake.cmd_requeue(ns)

    assert run("k2", None) == 2, "a booked record is not requeued"
    assert run("k1", str(part)) == 0
    assert not part.exists()
    assert (corpus / "manual_intake" / "partials" / "k1" / "Grot_05.pdf").exists()
    ev = intake.read_ledger()[-1]
    assert (
        ev["event"] == "requeue"
        and ev["partial"] == "manual_intake/partials/k1/Grot_05.pdf"
    )


# ── fetch odds and expected yield (operator, 2026-10-08) ─────────────


def test_fetch_outcomes_are_learned_from_the_record_as_listed(tmp_path):
    rows = [
        {"paper_key": "a", "updated_at": "2026-09-01T00:00:00", "failure_reason": "HTTP 403"},
        {"paper_key": "b", "updated_at": "2026-09-01T00:00:00", "failure_reason": "HTTP 404"},
        # booked AFTER the listing: the hit clears the failure reason
        {"paper_key": "a", "updated_at": "2026-09-30T00:00:00", "failure_reason": ""},
    ]  # fmt: skip
    papers = tmp_path / "papers.jsonl"
    papers.write_text("".join(json.dumps(r) + "\n" for r in rows))
    ledger = [
        {"event": "export", "at": "2026-09-24T00:00:00", "keys": ["a", "b", "c"]},
        {"event": "ingest", "at": "2026-09-25T00:00:00", "hits": [{"key": "a"}]},
        {"event": "miss", "at": "2026-09-25T00:00:01", "key": "b"},
    ]  # fmt: skip
    got = {r["paper_key"]: (r["failure_reason"], hit)
           for r, hit in intake.listing_states(ledger, papers)}  # fmt: skip
    assert got == {
        "a": ("HTTP 403", True),
        "b": ("HTTP 404", False),
    }, "c has no outcome"


def test_the_fetch_model_separates_gold_from_closed_and_needs_data():
    def rec(i, doi):
        return {
            "paper_key": f"k{i}",
            "doi": doi,
            "year": "2021",
            "failure_reason": "HTTP 403",
        }

    samples, oa = [], {}
    for i in range(100):
        oa[f"10.1/g{i}"], oa[f"10.1/c{i}"] = "gold", "closed"
        samples += [
            (rec(i, f"10.1/g{i}"), i % 10 < 9),
            (rec(i, f"10.1/c{i}"), i % 10 < 3),
        ]
    predict, rep = intake.fit_fetch_model(samples, oa)
    gold, closed = rec(0, "10.1/g0"), rec(0, "10.1/c0")
    assert predict(gold) > 0.8 > 0.4 > predict(closed)
    # the best any score can do here is AUC 0.81 (ties within each class)
    assert rep["labelled"] == 200 and rep["auc_cv"] > 0.65
    few, rep2 = intake.fit_fetch_model(samples[:20], oa)
    assert rep2["auc_cv"] is None and few(gold) == few(closed), "a constant"


def test_lists_rank_by_expected_yield_when_fetch_odds_exist():
    exact = [{"aspect": "a", "relevance": "exact"}] * 3
    reviewed = [{"paper_key": f"r{i}", "review_status": "accepted" if i % 10 < 9 else "denied",
                 "tags": exact, "title": "Raman mineral spectra"} for i in range(100)] + [
        {"paper_key": f"d{i}", "review_status": "denied" if i % 10 < 8 else "accepted",
         "tags": [], "title": "Unrelated topic"} for i in range(100)]  # fmt: skip
    pool = [
        {"paper_key": "great_but_walled", "tags": exact, "title": "Raman spectra of minerals"},
        {"paper_key": "good_and_open", "tags": exact[:1], "title": "Raman spectra of rocks"},
    ]  # fmt: skip
    papers = {r["paper_key"]: r for r in reviewed + pool}
    odds = {"great_but_walled": 0.2, "good_and_open": 0.95}
    items, _ = intake.rank_pool(papers, pool, fetch=lambda r: odds[r["paper_key"]])
    assert [it["rec"]["paper_key"] for it in items] == [
        "good_and_open",
        "great_but_walled",
    ]
    assert items[0]["p"] < items[1]["p"], "the better paper, the worse bet"
    assert items[0]["yield"] == items[0]["p"] * 0.95


# ── three-prong priority (operator, 2026-10-08) ─────────────────────────


def _reviewed():
    exact = [{"aspect": "a", "relevance": "exact"}] * 3
    return [{"paper_key": f"r{i}", "review_status": "accepted" if i % 10 < 9 else "denied",
             "tags": exact, "title": "Raman mineral spectra"} for i in range(100)] + [
        {"paper_key": f"d{i}", "review_status": "denied" if i % 10 < 8 else "accepted",
         "tags": [], "title": "Unrelated topic"} for i in range(100)]  # fmt: skip


def test_density_averages_percentile_and_fwci_and_knows_when_it_has_neither():
    imp = {
        "10.1/a": {"cnp": 0.9, "fwci": 4.0},
        "10.1/b": {"cnp": None, "fwci": 0.0},
        "10.1/c": {"cnp": 1.7, "fwci": None},  # clamped
    }
    assert intake.density({"doi": "https://doi.org/10.1/A"}, imp) == pytest.approx(0.95)
    assert intake.density({"doi": "10.1/b"}, imp) == 0.0
    assert intake.density({"doi": "10.1/c"}, imp) == 1.0
    assert intake.density({"doi": "10.1/none"}, imp) is None
    assert intake.density({"doi": ""}, imp) is None


def test_labels_order_first_then_priority_within_a_label():
    pool = [
        {"paper_key": "core_low_density", "doi": "10.1/cl", "title": "Raman spectra of minerals"},
        {"paper_key": "core_high_density", "doi": "10.1/ch", "title": "Raman spectra of rocks"},
        {"paper_key": "peripheral_star", "doi": "10.1/ps", "title": "Raman spectra of ores"},
        {"paper_key": "erratum", "doi": "10.1/er", "title": "Raman spectra of basalt"},
        {"paper_key": "unlabelled", "doi": "10.1/un", "title": "Raman spectra of slag"},
    ]  # fmt: skip
    labels = {
        "core_low_density": {"label": "core", "form": "research"},
        "core_high_density": {"label": "core", "form": "research"},
        "peripheral_star": {"label": "peripheral", "form": "research"},
        "erratum": {"label": "core", "form": "erratum"},  # nothing to fetch for
    }
    impact = {
        "10.1/cl": {"cnp": 0.1, "fwci": 0.1},
        "10.1/ch": {"cnp": 0.95, "fwci": 3.0},
        "10.1/ps": {"cnp": 1.0, "fwci": 20.0},
    }
    papers = {r["paper_key"]: r for r in _reviewed() + pool}
    items, rep = intake.rank_pool(
        papers,
        pool,
        fetch=lambda r: 0.8,
        labels=labels,
        impact=impact,
        density_weight=1,
    )
    assert [it["rec"]["paper_key"] for it in items] == [
        "core_high_density",
        "core_low_density",
        "unlabelled",  # above peripheral: no label is no verdict
        "peripheral_star",  # the best density never lifts it over a better label
        "erratum",
    ]
    assert rep["labelled_in_pool"] == 4 and rep["density_known"] == 3
    un = items[2]
    assert un["density"] is None and un["category"] == "unlabeled"
    # no metric: the pool median, never zero (absence is not low impact)
    assert un["priority"] == pytest.approx(un["p"] * items[0]["density"] * 0.8)


def test_a_pubmed_central_link_floors_the_fetch_odds():
    pool = [
        {"paper_key": "pmc", "title": "Raman spectra of minerals",
         "oa_new_leads": ["https://pmc.ncbi.nlm.nih.gov/articles/PMC123/"]},
        {"paper_key": "plain", "title": "Raman spectra of minerals",
         "oa_pdf_urls": ["https://publisher.example/x.pdf"]},
    ]  # fmt: skip
    labels = {k: {"label": "relevant"} for k in ("pmc", "plain")}
    papers = {r["paper_key"]: r for r in _reviewed() + pool}
    items, _ = intake.rank_pool(
        papers, pool, fetch=lambda r: 0.3, labels=labels, impact={}
    )
    by = {it["rec"]["paper_key"]: it for it in items}
    assert by["pmc"]["fetch"] == intake.PMC_FETCH_FLOOR and by["plain"]["fetch"] == 0.3
    assert items[0]["rec"]["paper_key"] == "pmc"


def test_without_labels_the_yield_order_stands():
    pool = [{"paper_key": "a", "title": "Raman spectra of minerals"}]
    papers = {r["paper_key"]: r for r in _reviewed() + pool}
    items, rep = intake.rank_pool(papers, pool, fetch=lambda r: 0.5, labels={})
    assert "category" not in items[0] and "labelled_in_pool" not in rep


def test_latest_label_wins_and_unknown_labels_are_ignored(tmp_path):
    f = tmp_path / "priority_labels.jsonl"
    f.write_text(
        "\n".join(
            json.dumps(r)
            for r in (
                {"key": "k", "label": "peripheral"},
                {"key": "k", "label": "core"},
                {"key": "j", "label": "maybe"},
            )
        )
        + "\n{torn",
        encoding="utf-8",
    )
    got = intake.read_priority_labels(f)
    assert got["k"]["label"] == "core" and "j" not in got


def test_a_labels_file_with_scripted_reasons_is_rejected(tmp_path):
    """The first pass (2026-10-08): 9 of 14 agents defaulted whole groups to
    one generic reason. Repeated reasons are the fingerprint."""
    good, bad = tmp_path / "labels_00.jsonl", tmp_path / "labels_01.jsonl"
    good.write_text(
        "\n".join(
            json.dumps(
                {"id": f"i{n}", "label": "core", "reason": f"Raman of mineral {n}"}
            )
            for n in range(40)
        ),
        encoding="utf-8",
    )
    bad.write_text(
        "\n".join(
            json.dumps(
                {"id": f"i{n}", "label": "off-topic", "reason": "not spectroscopy"}
            )
            for n in range(40)
        ),
        encoding="utf-8",
    )
    rows, why = intake._label_files_ok(good)
    assert len(rows) == 40 and why == ""
    rows, why = intake._label_files_ok(bad)
    assert rows == [] and "share a reason" in why


def test_density_is_shown_but_not_weighted_by_default():
    """Measured 2026-10-08: the proxy ran against acceptance (AUC 0.45) and
    tracked no pack yield, so the default order is label, then p x fetch."""
    pool = [
        {"paper_key": "famous", "doi": "10.1/f", "title": "Raman spectra of minerals"},
        {"paper_key": "obscure", "doi": "10.1/o", "title": "Raman spectra of minerals"},
    ]  # fmt: skip
    labels = {k: {"label": "core"} for k in ("famous", "obscure")}
    impact = {
        "10.1/f": {"cnp": 1.0, "fwci": 30.0},
        "10.1/o": {"cnp": 0.05, "fwci": 0.1},
    }
    odds = {"famous": 0.5, "obscure": 0.9}
    papers = {r["paper_key"]: r for r in _reviewed() + pool}
    items, _ = intake.rank_pool(
        papers, pool, fetch=lambda r: odds[r["paper_key"]], labels=labels, impact=impact
    )
    assert [it["rec"]["paper_key"] for it in items] == ["obscure", "famous"]
    assert items[1]["density"] == 1.0, "still reported"
    assert items[0]["priority"] == pytest.approx(items[0]["p"] * 0.9)


def test_a_manual_route_miss_closes_the_paper_and_requeue_reopens_it():
    """Operator ruling 2026-10-09: a paper the operator could not find open is
    closed -- out of the open-access pile -- and requeue undoes exactly that."""
    papers = {
        "op": {"paper_key": "op", "doi": "10.9999/a", "access_status": "oa_unresolved",
               "failure_reason": "HTTP 403", "http_status": 403},
        "mdpi": {"paper_key": "mdpi", "doi": "10.3390/min1", "access_status": "oa_unresolved"},
        "got": {"paper_key": "got", "doi": "10.9999/b", "access_status": "oa_pdf"},
        "lead": {"paper_key": "lead", "doi": "10.9999/c", "access_status": "oa_unresolved",
                 "oa_new_leads": ["https://hdl.handle.net/1/2"]},
    }  # fmt: skip
    misses = [(3, "op"), (4, "mdpi"), (5, "got"), (6, "lead"), (7, "absent")]
    rows = intake.miss_closures(misses, papers, set(), "fetch_x.md", "2026-10-09T00:00")
    assert [r["paper_key"] for r in rows] == ["op"], "browser/recovery papers stay open"
    row = rows[0]
    assert row["access_status"] == "closed"
    assert row["closed_by"] == {
        "by": intake.MISS_CLOSES, "list": "fetch_x.md", "pos": 3,
        "at": "2026-10-09T00:00", "was": "HTTP 403",
    }  # fmt: skip
    assert "fetch_x.md #3" in row["failure_reason"]
    # a miss the browser fetcher made on that list is not the operator's
    blog = [
        {
            "key": "op",
            "list": "manual_intake/lists/fetch_x.md",
            "outcome": "blocked",
        }
    ]
    assert intake.miss_closures(misses, papers, set(), "fetch_x.md", "t", blog) == []
    # the browser route's paper closes once the fetcher has failed it twice
    assert [r["paper_key"] for r in intake.miss_closures(misses, papers, {"mdpi"}, "b", "t")] == ["op", "mdpi"]  # fmt: skip
    back = intake.reopen_row(row)
    assert (
        back["access_status"] == "oa_unresolved"
        and back["failure_reason"] == "HTTP 403"
        and back["http_status"] == 403
    ), "the fetch facts travel with the row through the close and the reopen"
    assert back["closed_by"] == {}
    # a paper closed for any other reason is not reopened by requeue
    assert intake.reopen_row({"paper_key": "z", "access_status": "closed"}) is None
