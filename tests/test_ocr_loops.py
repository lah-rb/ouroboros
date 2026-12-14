"""agent/ocr_loops.py: paddle's collapsed OCR loops -- hold, splice from a backup read, judge (2026-10-16)."""

from __future__ import annotations

import json

import pytest

from agent import ocr_loops as O

MARK = "*[degenerate OCR run collapsed: 120 repeated words of 'the case is' — content at this location was not read]*"


# ── the hold ──────────────────────────────────────────────────────────


def test_hold_state_names_the_marked_pages():
    md = O.PAGE_SEP.join(["clean page one", f"page two {MARK} more", "page three"])
    st = O.hold_state(md, now="t")
    assert st == {"status": "held", "pages": [1], "markers": 1, "at": "t"}
    assert O.hold_state("no markers anywhere") is None


def test_a_held_document_is_owed_nothing_by_any_lane():
    from agent.actions import curation_actions as ca
    from agent.actions.extraction_actions import _translation_pending
    from agent.actions.table_triage_actions import awaiting_table_triage

    base = {"paper_key": "k", "review_status": "accepted", "extraction_status": "extracted",
            "md_path": "databank/markdown/k.md", "figure_count": 3, "figtext_status": "",
            "pack_status": "needs_repack", "table_triage_status": ""}  # fmt: skip
    hold = {"ocr_loops": {"status": "held"}}
    assert ca._fig_pending(base) and ca._pack_waiting(base)
    assert not ca._fig_pending({**base, **hold}) and not ca._pack_waiting(
        {**base, **hold}
    )
    ready = {**base, "figtext_status": "figtext_done", "table_triage_status": "done"}
    assert ca._curation_pending(ready) and not ca._curation_pending({**ready, **hold})
    assert not awaiting_table_triage({**base, **hold})
    assert not _translation_pending(
        {**base, "extraction_status": "extract_lingual", **hold}
    )
    # a released document is owed its work again
    assert ca._curation_pending({**ready, "ocr_loops": {"status": "released"}})


def test_the_hold_survives_the_extraction_writer():
    from agent.databank import EXTRACTION_OWNED_FIELDS

    assert (
        "ocr_loops" in EXTRACTION_OWNED_FIELDS
    ), "a field missing here is dropped on write"


@pytest.mark.asyncio
async def test_booking_holds_a_document_with_markers():
    from agent.effects.mock import MockEffects

    md = O.PAGE_SEP.join(["p1", f"p2 {MARK}"])
    fx = MockEffects(files={"databank/markdown/k.md": md})
    rec = {
        "paper_key": "k",
        "extraction_status": "extracted",
        "md_path": "databank/markdown/k.md",
    }
    await O.hold_on_booking(fx, rec)
    assert rec["ocr_loops"]["status"] == "held" and rec["ocr_loops"]["pages"] == [1]
    failed = {
        "paper_key": "k",
        "extraction_status": "extract_failed",
        "md_path": "databank/markdown/k.md",
    }
    await O.hold_on_booking(fx, failed)
    assert "ocr_loops" not in failed, "only usable text is held"


# ── the splice ────────────────────────────────────────────────────────


def test_a_real_loop_is_filled_from_the_backup_and_the_hallucination_dropped():
    page = ("The calcite band sits at 1086 cm-1 in every sample. The case is being written "
            f"{MARK} and the aragonite band follows at 1085 cm-1 here.")  # fmt: skip
    backup = ("The calcite band sits at 1086 cm-1 in every sample. Dolomite shows its band at 1097 cm-1 "
              "instead. And the aragonite band follows at 1085 cm-1 here.")  # fmt: skip
    new, done = O.repair_page(page, backup)
    assert all(s.ok for s in done) and O.MARKER_RE.search(new) is None
    assert "Dolomite shows its band at 1097 cm-1" in new
    assert (
        "The case is being written" not in new
    ), "paddle's loop unit is not on the page"
    assert (
        "The case is being written" in done[0].meta["paddle_dropped"]
    ), "the judge sees what was removed"


def test_a_japanese_page_anchors_by_character():
    """Clause-long tokens never matched when the readers differed by one character."""
    page = ("カルシウムイオン二次電池の正極材料として、層状酸化物の構造を評価した。"
            f"評価した評価した{MARK}XRD測定により各試料の相を同定し、格子定数を求めた。")  # fmt: skip
    backup = ("カルシウムイオン二次電池の正極材料として、層状酸化物の構造を評価した。"
              "充放電試験は二十五度で行い、容量は百二十ミリアンペア時毎グラムであった。"
              "XRD測定により各試料の相を同定し、格子定数を求めた。")  # fmt: skip
    backup = backup.replace("正極", "正種", 1)  # the readers disagree on one character
    new, done = O.repair_page(page, backup)
    assert done[0].ok and O.MARKER_RE.search(new) is None, done[0].why
    assert "充放電試験は二十五度で行い" in new and "評価した評価した" not in new


def test_a_loop_over_dot_leaders_between_agreeing_reads_is_removed():
    """A contents page: paddle read the leaders as "∗∗" and looped; both reads agree on every word
    straight across the marker, which global alignment once called "no shared stretch".
    """
    page = ("## Contents\n1 Background of the study ∗∗∗∗ 1\n1.2 Aim of the study ∗∗ "
            f"{MARK}∗ 7\n2 Existing knowledge of groundwater redox ∗∗ 9")  # fmt: skip
    backup = ("Contents\n1 Background of the study …… 1\n1.2 Aim of the study …… 7\n"
              "2 Existing knowledge of groundwater redox …… 9")  # fmt: skip
    new, done = O.repair_page(page, backup)
    assert done[0].ok and O.MARKER_RE.search(new) is None, done[0].why
    assert "Aim of the study …… 7" in new and "2 Existing knowledge" in new


def test_junk_after_a_correct_read_is_an_empty_splice():
    """The AGU page: paddle read Table 3 whole, then looped on a value the page never prints."""
    page = f"Scene maximum 0.054631 0.008159 0.001978 0.000247\n{MARK}\n"
    backup = ("Scene maximum 0.054631 0.008159 0.001978 0.000247</td></tr></table>\n8 of 25\n"
              "21562202: 2006, E2. Downloaded from https://example.org/doi/x\n")  # fmt: skip
    new, done = O.repair_page(page, backup)
    assert done[0].ok and done[0].inserted == "" and O.MARKER_RE.search(new) is None
    assert "Downloaded" not in new and "8 of 25" not in new


def test_a_marker_inside_a_table_takes_the_backups_matching_table():
    page = ("Table 2.\n<table><tr><td>Sample</td><td>SiO2</td></tr><tr><td>BX-1</td><td>"
            f"{MARK}</td></tr></table>\nNext paragraph.")  # fmt: skip
    backup = ("Table 2.\n<table><tr><td>Sample</td><td>SiO2</td></tr><tr><td>BX-1</td><td>45.2</td></tr>"
              "<tr><td>BX-2</td><td>47.9</td></tr></table>\nNext paragraph.")  # fmt: skip
    new, done = O.repair_page(page, backup)
    assert done[0].ok and done[0].mode == "table"
    assert (
        "<td>47.9</td>" in new
        and O.MARKER_RE.search(new) is None
        and "Next paragraph." in new
    )


_A = "Alpha beta gamma delta epsilon."
_Z = "Omega psi chi phi upsilon."
_TAIL = " ".join(
    f"Sentence {i} of real text the backup reader misread entirely." for i in range(40)
)
_TABLE = "<table><tr><td>Sample</td><td>SiO2</td></tr><tr><td>BX-1</td><td>{}</td></tr></table>"


@pytest.mark.parametrize(
    "page, backup",
    [
        (f"{_A} {MARK} {_Z}", f"{_A} " + "the same words again " * 40 + _Z),
        (f"{_A} {MARK} {_Z}", "an entirely different page of text with nothing in common at all"),
        # tail mode would replace ALL of paddle's text after the marker, more than the judge can see
        (f"{_A} {MARK} {_TAIL}", f"{_A} Dolomite shows its band at 1097 cm-1 instead."),
        (f"Table 2.\n{_TABLE.format(MARK)}", "Table 2.\n" + _TABLE.format("trace of calcite " * 40)),
        (f"Table 2.\n{_TABLE.format(MARK)}", "Table 2. The backup read no table at all here."),
    ],
    ids=["backup_loops", "unanchored", "long_unshared_tail", "backup_table_loops",
         "no_backup_table"],
)  # fmt: skip
def test_a_splice_that_could_lose_or_invent_text_repairs_nothing(page, backup):
    new, done = O.repair_page(page, backup)
    assert not done[-1].ok and done[-1].why and new == page


def test_a_short_unshared_tail_is_replaced_for_the_judge_to_see():
    """The control for `long_unshared_tail`: a removed tail short enough to
    put before the judge whole is spliced (the loop's own hallucination is
    the usual case)."""
    page = f"{_A} {MARK} The case is being written by the same parties."
    new, done = O.repair_page(
        page, f"{_A} Dolomite shows its band at 1097 cm-1 instead."
    )
    assert (
        done[-1].ok
        and "Dolomite" in new
        and "same parties" in done[-1].meta["paddle_dropped"]
    )


# ── the judge ─────────────────────────────────────────────────────────


def test_the_judge_brief_shows_before_removed_inserted_after():
    s = O.Splice(True, page="x", inserted="real text", mode="prose",
                 meta={"before": "BEFORE-TEXT", "after": "AFTER-TEXT", "paddle_dropped": "halluc [loop]"})  # fmt: skip
    brief = O.repair_brief([s])
    for part in (
        "BEFORE-TEXT",
        "REMOVED",
        "halluc [loop]",
        "INSERTED",
        "real text",
        "AFTER-TEXT",
    ):
        assert part in brief


def test_figure_markup_does_not_crowd_the_next_paragraph_out_of_the_judges_view():
    # jrs.1901: a caption, an image tag and blank lines took the whole raw AFTER window, and the judge
    # ruled the paragraph after the figure missing.
    figure = (
        "\n\n\n\n"
        + '<div style="text-align: center;">Figure 5. Spectra recorded.</div>\n\n\n'
        + '<div style="text-align: center;"><img src="../figures/k/fig_07.png" alt="Image" width="40%" /></div>'
        + "\n" * 40
    )
    after = (
        figure + "Two types of spectra (Fig. 6) were recorded. " + "More prose. " * 80
    )
    s = O.Splice(True, page="x", inserted="real text", mode="prose",
                 meta={"before": "older prose. " * 200, "after": after, "paddle_dropped": ""})  # fmt: skip
    brief = O.repair_brief([s])
    assert "Two types of spectra (Fig. 6)" in brief
    # Still bounded: the window counts text, so long prose is clipped on both sides.
    assert brief.count("More prose.") < 40 and brief.count("older prose.") < 40


def test_judgements_must_cover_every_place():
    ok = json.dumps(
        {
            "places": [
                {
                    "place": 1,
                    "verdict": "complete",
                    "loop_kind": "real_loop",
                    "note": "",
                }
            ]
        }
    )
    assert O.parse_judgement(f"```json\n{ok}\n```", 1)[0]["verdict"] == "complete"
    assert (
        O.parse_judgement(ok, 2) is None
    ), "a judgement for fewer places than asked is none"
    assert O.parse_judgement('{"places": [{"verdict": "maybe"}]}', 1) is None
    assert O.parse_judgement("You've hit your usage limit", 1) is None


def test_a_running_footer_that_recurs_across_page_reads_is_not_spliced_in():
    """21 of the judge's rejections were furniture spliced mid-text: OvisOCR2 reads running heads and
    feet, which paddle's layout stage drops, and they sit in the read's top or bottom lines.
    """
    foot = "Atmos. Chem. Phys., 24, 6883–6910, 2024"
    page = f"6900\nThe calcite band sits at 1086 cm-1 in every sample. {MARK} Next page continues here and on."
    backup = (f"6900\nA. Author et al.: Dust\nThe calcite band sits at 1086 cm-1 in every sample. Dolomite "
              f"shows its band at 1097 cm-1.\n{foot}\nNext page continues here and on.\nhttps://doi.org/10.5194/x")  # fmt: skip
    other = (
        f"6902\nA. Author et al.: Dust\nUnrelated body text of another page.\n{foot}\n"
    )
    furniture = O.furniture_lines([backup, other])
    new, done = O.repair_page(page, backup, furniture)
    assert done[0].ok and "Dolomite shows its band at 1097 cm-1" in new
    assert foot not in new, "a recurring zone line is furniture"
    plain, _ = O.repair_page(page, backup)
    assert foot in plain, "one read alone cannot tell a footer from text"
    assert O.furniture_lines([backup]) == frozenset()


def test_a_bare_page_number_in_the_zone_is_dropped_but_body_numbers_stay():
    page = f"Text before the loop is long enough here. {MARK} After the loop the text resumes fine."
    backup = ("Text before the loop is long enough here.\nix\nlost sentence with 42 samples.\n"
              "After the loop the text resumes fine.")  # fmt: skip
    new, done = O.repair_page(page, backup)
    assert done[0].ok and "\nix\n" not in new and "42 samples" in new


def test_an_inline_page_number_recurs_but_a_numbered_caption_does_not():
    a = "Body\nmore\nSciencexpress / 9 December 2013 / Page 6 / 10.1126/science.1245267\nlast\nx\ny\nz"
    b = "Body2\nmore2\nSciencexpress / 9 December 2013 / Page 8 / 10.1126/science.1245267\nlast2\nx2\ny2\nz2"
    f = O.furniture_lines({5: a, 7: b})
    assert (
        O._fold(
            O._norm_line(
                "Sciencexpress / 9 December 2013 / Page 6 / 10.1126/science.1245267"
            )
        )
        in f
    )
    c = "Plot for Hole ID=8. HARC080\n<img/>"
    d = "Plot for Hole ID=9. HARC081\n<img/>"
    assert (
        O.furniture_lines({5: c, 7: d}) == frozenset()
    ), "two numbers move, and not by the page distance"


def test_an_inserted_rule_never_takes_the_page_separator_shape():
    """OvisOCR2 writes horizontal rules as ---: spliced in whole, one would split the page in two."""
    page = f"Text before the loop is long enough here. {MARK} After the loop the text resumes fine."
    backup = ("Text before the loop is long enough here.\n\n---\n\nlost legend line.\n\n"
              "After the loop the text resumes fine.")  # fmt: skip
    new, done = O.repair_page(page, backup)
    assert done[0].ok and new.count(O.PAGE_SEP) == 0 and "—" in new


def test_identical_pages_are_no_loop_page_by_page():
    """Eight image-only pages reading "Content has been removed due to copyright restrictions" were one
    loop over the joined document, and collapsing it swallowed 7 page separators (2026-09-19). The repair
    tool collapses page by page now."""
    page = "Content has been removed due to copyright restrictions"
    md = O.PAGE_SEP.join([page] * 8)
    assert O.L.find_loops(md), "over the joined text the pages read as one loop"
    per_page = O.PAGE_SEP.join(O.L.collapse_loops(p)[0] for p in md.split(O.PAGE_SEP))
    assert per_page == md and per_page.count(O.PAGE_SEP) == 7


def test_banners_and_repeated_values_are_content_not_loops():
    """A MATLAB listing's %%%% banners, a data file's ++++ rule and dot elisions, a table's repeated 0.000:
    the splice once refused backup reads that carried them as 'the backup loops at the same place'.
    """
    banner = "%" * 60 + "\n" + "% function laseranalysis(rock_data)\n" + "%" * 60
    assert O.L.find_loops(banner) and not O.word_loops(banner)
    values = "<table>" + "<tr><td>U</td><td>0.000</td></tr>" * 30 + "</table>"
    assert not O.word_loops(values)
    looping = "the same words again " * 40
    assert O.word_loops(looping), "a loop of words is still a loop"
