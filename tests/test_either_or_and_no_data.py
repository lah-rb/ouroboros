"""Either/or values are flagged, not failed; a window may say it holds no data (operator, 2026-10-20).

"1,606" is 1.606 under a decimal comma and 1606 under a thousands separator. The gate used to fail a window
on it -- 16 of 24 windows the 2026-10-20 Sonnet pass could not repair failed on nothing else, 4,240 values.
Now such a value passes, FLAGGED, and a reviewer (the repack lane's engine, or Claude through
dev/review_ambiguity.py) says which reading the paper means; the guard grades the pack by the answer.

A window that states no value (references, acknowledgements, front matter) may now answer
{"_no_data": reason} -- before, it could not, and models packed placeholders. A decimal table vetoes the claim.
"""

from __future__ import annotations

import json

import pytest

from agent.actions import curation_actions as ca
from agent.actions.curation_actions import (
    _CURATE_BOOKED,
    _WINDOW_REPAIR_DECLINED,
    ambiguity_fields,
    grade_either_or,
    grounding_check,
    missed_windows_owed,
    resolve_ambiguous_values,
)
from agent.actions.curate_doc import CURATE_CLAIMS, DOC_SIZE_CACHE
from agent.actions.pack_windows import bibliography_windows, window_sections
from agent.databank import read_databank
from agent.effects.mock import MockEffects

COMMA = "Valeurs: 57,65 %, 12,30 eV, 45,3 emu/g, 33,12 nm, 21,55 K, 18,75 GPa. "


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("OUROBOROS_PACK_WINDOW_TOKENS", "20")
    monkeypatch.setenv("OUROBOROS_PACK_WINDOW_CAP", "60")
    sets = (
        CURATE_CLAIMS,
        _CURATE_BOOKED,
        DOC_SIZE_CACHE,
        _WINDOW_REPAIR_DECLINED,
        ca._AMBIGUITY_DECLINED,
    )
    for s in sets:
        s.clear()
    yield
    for s in sets:
        s.clear()


def _flags(g):
    return [a["printed"] for a in g["ambiguous"]]


# ── the gate ─────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "value,doc,printed",
    [
        (1.606, COMMA + "<td>1,606</td>", "1,606"),  # decimal reading
        (1.606, "<td>1,606</td>", "1,606"),  # in a point paper too: either/or
        (1.6, "durability >1,600 h", "1,600"),  # the float dropped the zeros
        (1606, COMMA + "<td>1,606</td>", "1,606"),  # integer reading, comma paper
        (11.6, COMMA + " valeur 11, 6 mm", "11, 6"),  # OCR space after a comma
    ],
)
def test_an_either_or_value_is_flagged_not_failed(value, doc, printed):
    g = grounding_check({"x": value}, doc)
    assert g["passed"] and not g["ungrounded"]
    assert _flags(g) == [printed]


@pytest.mark.parametrize(
    "value,doc",
    [
        (1606, "counts 1,606 in total"),  # point paper: thousands is the reading
        (1606, COMMA + "<td>1,606</td> and 1606 again"),  # printed plainly too
        (0.606, "<td>0,606</td>"),  # no thousands group starts with 0
        (
            "0478",
            COMMA + "<td>0,478</td>",
        ),  # a zero-led digit run is no integer reading
    ],
)
def test_an_unambiguous_value_grounds_unflagged(value, doc):
    g = grounding_check({"x": value}, doc)
    assert g["passed"] and not g["ambiguous"]


def test_a_spaced_comma_in_a_point_paper_is_a_list():
    assert not grounding_check({"x": 11.6}, "samples 11, 6 and 7")["passed"]


def test_a_leading_comma_is_never_the_tail_of_a_number():
    assert not grounding_check({"x": 0.905}, "a total of 1,905 counts")["passed"]


def test_a_citation_pair_is_never_a_cell_decimal():
    assert not grounding_check({"x": 1.2}, "as shown [1,2] and (3,4)")["passed"]


def test_a_chain_of_groups_is_thousands_never_flagged():
    g = grounding_check({"x": 12.345}, COMMA + "12,345,678")
    assert not g["passed"] and not g["ambiguous"]


@pytest.mark.parametrize(
    "value,doc",
    [
        (0.0050361, "beta = 5.0361D-03"),  # Fortran D exponent
        (6.22e7, "A = 6,22E+07 s-1"),  # comma mantissa
        (2.4e9, "gA = 2,4e+09"),
        (1.78897, r"lambda = $1{,}78897$ A"),  # LaTeX braced comma
        (253.3987, "<tr><td>253</td><td>,3987</td></tr>"),  # cell split at the comma
        (7.5e7, "A = 7.50E + 07 s-1"),  # OCR spaces in E-notation
        (
            -0.281,
            "<td>DIABO</td><td>,717</td><td>-,281</td>",
        ),  # SPSS: zero dropped, comma
        (0.18, "<td>5</td><td>,180</td>"),  # ... and its trailing zero
        (
            1095.661,
            "bin labels: 871,681; 1095,661; 1319,641",
        ),  # 4 integer digits: no group
        (5.8, "<tr><td>Ni</td><td>5,8</td></tr>"),  # a comma decimal alone in a cell
        (7.8, "<td>$ 7,8 \\pm 0,8 $</td>"),  # ... or beside a +-
    ],
)
def test_rarer_printed_forms_ground(value, doc):
    assert grounding_check({"x": value}, doc)["passed"]


def test_ambiguity_fields_keep_graded_flags_closed():
    flags = [{"path": "a", "token": "1.606", "printed": "1,606"}]
    assert ambiguity_fields({}, []) == {}
    assert ambiguity_fields({}, flags)["ambiguity_review"] == "open"
    q = {
        "ambiguity_resolved": [{"path": "a", "printed": "1,606", "reading": "decimal"}]
    }
    # the corrected value carries another token; the printed form still matches
    f2 = [{"path": "a", "token": "1606", "printed": "1,606"}]
    assert ambiguity_fields(q, f2) == {
        "ambiguous_values": [],
        "ambiguity_review": "resolved",
    }


# ── grading ──────────────────────────────────────────────────────────


def test_grade_either_or_sets_the_reading_in_place():
    data = {"d": [1.606, 1.729], "t": {"v": 1606}, "s": "a = 1.606 nm", "l": 11.6}
    f = lambda p, t, pr: {"path": p, "token": t, "printed": pr}  # noqa: E731
    assert grade_either_or(data, f("d[0]", "1.606", "1,606"), "decimal") == "kept"
    assert (
        grade_either_or(data, f("d[1]", "1.729", "1,729"), "thousands") == "corrected"
    )
    assert data["d"] == [1.606, 1729]
    assert grade_either_or(data, f("t.v", "1606", "1,606"), "decimal") == "corrected"
    assert data["t"]["v"] == 1.606
    assert grade_either_or(data, f("s", "1.606", "1,606"), "thousands") == "corrected"
    assert data["s"] == "a = 1606 nm"
    assert grade_either_or(data, f("l", "11.6", "11, 6"), "list") == "removed"
    assert data["l"] is None
    assert grade_either_or(data, f("d[0]", "1.606", "1,606"), "unsure") == "unsure"
    assert grade_either_or(data, f("zz[9]", "1.606", "1,606"), "thousands") == "missing"


# ── a window may say it holds no data ────────────────────────────────

DOC = (
    "# Paper\n\nRaman spectra were collected at 532 nm with 10 accumulations.\n\n"
    "## Acknowledgements\n\nWe thank the staff of the beamline for their help here.\n\n"
    "## Results\n\nPeaks at 465 and 1091 cm-1 were observed for the quartz sample.\n\n"
)


@pytest.mark.asyncio
async def test_a_window_answering_no_data_is_resolved_skipped():
    windows = window_sections(DOC, 20, 60)
    assert len(windows) == 3
    fx = MockEffects(
        inference_responses=[
            json.dumps({"laser_nm": 532, "accumulations": 10}),
            json.dumps({"_no_data": "acknowledgements only"}),
            json.dumps({"raman_peak_wavenumber_cm-1": [465, 1091]}),
        ]
    )
    pack = await ca._pack_windowed(fx, DOC, {})
    assert pack["status"] == "packed"
    q = pack["quality"]
    assert q["windows_passed"] == 3 and q["windows_skipped"] == 1
    o = q["window_outcomes"][1]
    assert o["skipped"] == "no_data" and o["no_data_reason"] == "acknowledgements only"
    assert "_no_data" not in json.dumps(pack["data"])


@pytest.mark.asyncio
async def test_a_no_data_claim_on_a_decimal_table_is_vetoed():
    table = (
        "<table>"
        + "".join(
            f"<tr><td>S{i}</td><td>{i}.25</td><td>{i}.75</td></tr>" for i in range(1, 7)
        )
        + "</table>"
    )
    w = window_sections("## Table 2\n\n" + table + "\n", 2000, 4000)[0]
    fx = MockEffects(
        inference_responses=[
            json.dumps({"_no_data": "just a table"}),
            json.dumps(
                {"rows": [{"sample": f"S{i}", "a": i + 0.25} for i in range(1, 7)]}
            ),
        ]
    )
    data, gates, n, _ = await ca._pack_one_window(fx, w, 1, {}, {}, [])
    assert n == 2 and gates["passed"] and data["rows"][0]["a"] == 1.25
    assert "NOT A NO-DATA WINDOW" in ca._no_data_veto(w.text)


def test_reference_entries_the_ocr_promoted_to_headings_are_bibliography_windows():
    # "### 12 R. Author": entry headings continue the list (agent.bibliography's
    # _ENTRY_HEADING), so each window they start is still reference list --
    # is_bibliography's heading test alone sent every one of them to a model.
    refs = (
        "## References\n\n[1] Smith, J. A Raman study. J. Phys. 2019, 50, 1-9.\n\n"
        + "".join(
            f"### {i} R. Author{i}\n\nTitle of paper {i}. J. Phys. 20{i:02d}, {i}, 1-9.\n\n"
            for i in range(2, 30)
        )
    )
    doc = "# Paper\n\nResults at 532 nm and 10 K.\n\n" + refs
    windows = window_sections(doc, 20, 60)
    from agent.actions.pack_windows import is_bibliography

    promoted = [w.index for w in windows if w.index > 1]
    assert promoted and not any(is_bibliography(windows[i].text) for i in promoted)
    assert set(promoted) | {1} == bibliography_windows(doc, windows)


# ── the repair and the reviewer ──────────────────────────────────────


def _booked(files_doc: str, data: dict, quality: dict) -> MockEffects:
    rec = {
        "paper_key": "p",
        "title": "T",
        "extraction_status": "extracted",
        "figure_count": 0,
        "review_status": "accepted",
        "pack_status": "packed",
        "dataset_path": "databank/dataset/p.json",
        "pack_quality": quality,
    }
    files = {
        "databank/markdown/p.md": files_doc,
        "databank/dataset/p.json": json.dumps(
            {"paper_key": "p", "data": data, "provenance": {"model": "muse"}}
        ),
        "databank/papers.jsonl": json.dumps(rec) + "\n",
    }
    return MockEffects(files=files)


@pytest.mark.asyncio
async def test_a_missed_window_answered_no_data_is_resolved_by_the_repair():
    first = MockEffects(
        inference_responses=[
            json.dumps({"laser_nm": 532, "accumulations": 10}),
            json.dumps({"bogus": 99}),
            json.dumps({"bogus": 98}),
            json.dumps({"raman_peak_wavenumber_cm-1": [465, 1091]}),
        ]
    )
    pack = await ca._pack_windowed(first, DOC, {})
    assert pack["quality"]["windows_passed"] == 2
    fx = _booked(DOC, pack["data"], pack["quality"])
    assert [
        o["window"] for o in missed_windows_owed((await read_databank(fx))["p"])
    ] == [1]
    fx._inference_responses = [json.dumps({"_no_data": "acknowledgements"})]
    fx._inference_index = 0
    res = await ca._repair_missed_windows(fx, "p")
    assert "1 window(s) resolved as no data" in res["outcome"]
    q = (await read_databank(fx))["p"]["pack_quality"]
    assert q["windows_passed"] == 3 and q["window_outcomes"][1]["skipped"] == "no_data"
    assert not missed_windows_owed((await read_databank(fx))["p"])


DOC_C = COMMA + "Distances: 1,606 1,729 1,664 1,593 1,741 1,668 1,612 1,700.\n"
DISTS = [1.606, 1.729, 1.664, 1.593, 1.741, 1.668, 1.612, 1.7]


@pytest.mark.asyncio
async def test_the_reviewer_grades_flags_and_states_the_convention(monkeypatch):
    g = grounding_check({"d": DISTS}, DOC_C)
    assert g["passed"] and len(g["ambiguous"]) == 8
    q = {"grounding_rate": 1.0, **ambiguity_fields({}, g["ambiguous"])}
    fx = _booked(DOC_C, {"d": list(DISTS)}, q)
    monkeypatch.setattr(ca, "_AMBIGUITY_BATCH", 5)
    fx._inference_responses = [
        json.dumps(
            {
                "paper_convention": "decimal_comma",
                "verdicts": [{"i": i, "reading": "decimal"} for i in range(5)],
            }
        )
    ]
    fx._inference_index = 0
    res = await resolve_ambiguous_values(fx, "p")
    assert res["graded"] == 8, "a unanimous batch grades the paper's other comma flags"
    q = (await read_databank(fx))["p"]["pack_quality"]
    assert q["ambiguity_review"] == "resolved" and not q["ambiguous_values"]
    assert {r["action"] for r in q["ambiguity_resolved"]} == {"kept"}


@pytest.mark.asyncio
async def test_the_reviewer_corrects_a_thousands_reading():
    data = {"cells": [1.606, 1.729]}
    g = grounding_check(data, DOC_C)
    fx = _booked(DOC_C, data, ambiguity_fields({}, g["ambiguous"]))
    fx._inference_responses = [
        json.dumps(
            {
                "paper_convention": "mixed",
                "verdicts": [
                    {"i": 0, "reading": "decimal"},
                    {"i": 1, "reading": "thousands"},
                ],
            }
        )
    ]
    fx._inference_index = 0
    res = await resolve_ambiguous_values(fx, "p")
    assert res["changed"] == 1
    env = json.loads((await fx.read_file("databank/dataset/p.json")).content)
    assert env["data"]["cells"] == [1.606, 1729]
    assert env["provenance"]["ambiguity_review"][0]["changed"] == 1


def test_the_review_lane_switch(monkeypatch):
    class _Fx:
        _inference_domain = ""
        _llmvp_domains = {}

    monkeypatch.delenv("OUROBOROS_AMBIGUITY_REVIEW", raising=False)
    assert ca._ambiguity_review_lane(_Fx())
    monkeypatch.setenv("OUROBOROS_AMBIGUITY_REVIEW", "off")
    assert not ca._ambiguity_review_lane(_Fx())
