"""Foreign TABLE LABELS send a paper to translation (operator ruling 2026-10-07).

_output_language_problem judges function words on prose only, so a document
with English prose or English reference lists and German or Portuguese table
headers, row labels and captions passed it -- and preapproved binder papers,
which go straight to the pack-only path, were never tested at all (the
Poellmann Halle Beiheft 50 volume). foreign_label_problem reads the tables;
every path that can pack an untranslated paper now runs both tests.
"""

from __future__ import annotations

import json

import pytest

from agent.actions import curation_actions as ca
from agent.actions.curation_actions import action_curate_drain_batch
from agent.actions.scholarly_actions import read_databank
from agent.actions.translation_actions import foreign_label_problem
from agent.effects.mock import MockEffects
from tests.test_curate_drain import _bank_files, _clear_state, _rec, _si

GERMAN_TABLE = (
    "<table><tr><td>Mineral</td><td>Formel</td><td>Raumgruppe</td><td>Elementarzelle</td></tr>"
    + "".join(
        f"<tr><td>Granat {i}</td><td>Ca3Al2[SiO4]3</td><td>Ia3d</td><td>a = 11.85 mit Farbe und Dichte</td></tr>"
        for i in range(6)
    )
    + "</table>"
)
ENGLISH_PROSE = (
    "Garnets of the grossular-andradite series were measured by Raman spectroscopy. "
    * 30
)


def test_german_table_labels_are_caught_where_the_prose_test_is_blind():
    from agent.actions.translation_actions import _output_language_problem

    doc = ENGLISH_PROSE + "\n\n" + GERMAN_TABLE
    assert _output_language_problem(doc) == ""  # the prose test passes it
    assert "de" in foreign_label_problem(doc)


def test_place_names_and_ocr_splits_are_not_labels():
    """One repeated foreign word is a place name or an OCR split, not a label."""
    rows = "".join(
        f"<tr><td>Las Pilas {i}</td><td>pow der</td><td>{i * 3}.2</td></tr>"
        for i in range(20)
    )
    assert foreign_label_problem(ENGLISH_PROSE + f"<table>{rows}</table>") == ""
    # German only in the reference list (prose) is no table label either
    refs = (
        "Neues Jahrbuch für Mineralogie, Zeitschrift für Kristallographie und Mineralogie. "
        * 20
    )
    assert foreign_label_problem(ENGLISH_PROSE + refs) == ""


@pytest.mark.asyncio
async def test_a_pack_only_paper_with_foreign_labels_goes_to_translation(monkeypatch):
    _clear_state()
    fx = MockEffects(
        files=_bank_files(
            [
                _rec(
                    "binder",
                    review_status="accepted",
                    binder=True,
                    figtext_status="figtext_done",
                )
            ],
            {"binder": ENGLISH_PROSE + "\n\n" + GERMAN_TABLE},
        ),
        pool_health={"kvPoolTokens": 65536},
    )

    async def fake_select(effects, databank, budget):
        ca._CURATE_CLAIMS.add("binder")
        return "binder", ""  # the pack-only signal

    async def never_pack(*a, **k):
        raise AssertionError(
            "an untranslated foreign-labelled paper must not be packed"
        )

    monkeypatch.setattr(ca, "select_curate_paper", fake_select)
    monkeypatch.setattr(ca, "_pack_only_raw", never_pack)
    out = await action_curate_drain_batch(_si(fx))
    assert out.result["outcomes"][0]["outcome"] == "awaiting_translation"
    rec = (await read_databank(fx))["binder"]
    assert rec["extraction_status"] == "extract_lingual" and rec["translated"] is False
    assert "binder" not in ca._CURATE_CLAIMS, "the claim is released"


@pytest.mark.asyncio
async def test_an_accept_with_foreign_labels_defers_the_pack():
    _clear_state()
    rec = _rec("p")
    fx = MockEffects(
        files={
            "databank/papers.jsonl": json.dumps(rec) + "\n",
            "databank/extraction.jsonl": json.dumps(
                {"paper_key": "p", "extraction_status": "extracted"}
            )
            + "\n",
        },
        pool_health={"kvPoolTokens": 65536},
        inference_responses=[
            json.dumps({"verdict": "accept", "summary": "ok", "issues": []})
        ],
    )
    state = await ca._curate_stateless(fx, "p", ENGLISH_PROSE + GERMAN_TABLE, rec=rec)
    assert state["review"]["status"] == "accepted"
    assert state["pack"]["status"] == "awaiting_translation"
    assert (await read_databank(fx))["p"]["extraction_status"] == "extract_lingual"


def test_the_label_audit_distrusts_only_a_unit_whose_english_kept_foreign_labels():
    from agent.translation_rebank import labels_only

    spanish_cells = "<table><tr><td>muestra</td><td>los valores para la temperatura</td></tr></table>"
    english_cells = (
        "<table><tr><td>sample</td><td>the values for the temperature</td></tr></table>"
    )
    assert labels_only("src", ENGLISH_PROSE + spanish_cells)
    assert labels_only("src", ENGLISH_PROSE + english_cells) == ""


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fields",
    [{"curation_method": "operator_accept"},
     {"curation_method": "operator+frontmatter_triage"},
     {"curation_method": "binder_preapproved+claude-sonnet-5"},
     {"binder": True, "curation_method": "muse-glimmer-30b-cuda+unknown"}],
)  # fmt: skip
async def test_an_operator_accept_that_fits_a_seat_is_never_re_reviewed(fields):
    """Pack-only, not a model review whose verdict would overwrite the ruling
    (operator split handling, 2026-10-07)."""
    _clear_state()
    rec = _rec("op", review_status="accepted", figtext_status="figtext_done", **fields)
    fx = MockEffects(
        files=_bank_files([rec], {"op": ENGLISH_PROSE}),
        pool_health={"kvPoolTokens": 65536},
    )
    db = await read_databank(fx)
    assert ca._operator_accepted(db["op"])
    assert await ca.select_curate_paper(fx, db, 400_000) == ("op", "")


@pytest.mark.asyncio
async def test_a_model_accept_owed_a_pack_is_pack_only_too():
    """Operator, 2026-10-08: an accepted paper whose pack was deferred is
    never reviewed a second time (a deny would undo the accept) and never
    waits for a seat the pack does not need -- 20 accepted theses sat ready
    for an hour with no lane able to take them."""
    _clear_state()
    rec = _rec("m", review_status="accepted", figtext_status="figtext_done",
               curation_method="muse-glimmer-30b-cuda+muse-glimmer-30b")  # fmt: skip
    fx = MockEffects(
        files=_bank_files([rec], {"m": ENGLISH_PROSE}),
        pool_health={"kvPoolTokens": 65536},
    )
    db = await read_databank(fx)
    assert not ca._operator_accepted(db["m"])
    assert await ca.select_curate_paper(fx, db, 400_000) == ("m", "")


@pytest.mark.asyncio
async def test_an_accepted_thesis_over_the_lane_seat_is_packed_not_left_waiting(
    monkeypatch,
):
    """Between the local seat and the catalog's largest: it used to wait for
    the big seat; the pack windows raw text on any lane."""
    _clear_state()
    rec = _rec("t", review_status="accepted", figtext_status="figtext_done")
    fx = MockEffects(
        files=_bank_files([rec], {"t": ENGLISH_PROSE}),
        pool_health={"kvPoolTokens": 65536},
    )
    fx._fleet_view = {"assigned_curate_seats": {"local": 131072},
                      "catalog_curate_max": 262144, "local_seat": 131072}  # fmt: skip
    big = ca._largest_seat_budget_chars(200_000)

    async def sizes(effects, key, rec):
        return big, big

    monkeypatch.setattr(ca, "_cached_doc_sizes", sizes)
    db = await read_databank(fx)
    assert await ca.select_curate_paper(fx, db, 100_000) == ("t", "")


@pytest.mark.asyncio
async def test_a_doc_that_grew_since_its_size_was_cached_releases_its_claim(
    monkeypatch,
):
    """`_CURATE_CLAIMS.release` raised on the plain set and pinned the paper
    for the process (a crashed round, 2026-10-08)."""
    _clear_state()
    rec = _rec("u")
    fx = MockEffects(files=_bank_files([rec], {"u": ENGLISH_PROSE}),
                     pool_health={"kvPoolTokens": 65536})  # fmt: skip

    async def sizes(effects, key, rec):
        return 100, 100

    async def grown(effects, key, budget=None):
        return "x" * 50_000

    monkeypatch.setattr(ca, "_cached_doc_sizes", sizes)
    monkeypatch.setattr(ca, "_build_doc_for", grown)
    db = await read_databank(fx)
    assert await ca.select_curate_paper(fx, db, 10_000) == ("", "")
    assert "u" not in ca._CURATE_CLAIMS
