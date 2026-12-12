"""One DOI normaliser (agent.duplicates.normalized_doi) at every comparison and lookup-key site.

The forms are the ones the five corpora hold: three spectra DOIs each stored once with a trailing dot (their
records were two keys for one work) and a doubled slash. The stored `doi` text is never rewritten; only
comparisons and lookup keys go through the normaliser.
"""

from __future__ import annotations

import json

import pytest

from agent import identity as I
from agent.actions import charters
from agent.databank import _JSONL_INDEX
from agent.duplicates import normalized_doi

PAIRS = (
    "10.1016/j.physb.2022.414008",
    "10.6092/unibo/amsdottorato/2266",
    "10.1016/j.sab.2023.106687",
)


@pytest.mark.parametrize("doi", PAIRS)
def test_the_trailing_dot_forms_are_one_doi(doi):
    assert normalized_doi(doi + ".") == normalized_doi(doi) == doi
    assert normalized_doi("https://doi.org/" + doi.upper() + ".") == doi


def test_a_doubled_slash_is_one_slash():
    assert normalized_doi("10.46717//IGJ.53.1A.R8") == "10.46717/igj.53.1a.r8"
    assert I.dois_in("see doi 10.46717//IGJ.53.1A.R8.") == {"10.46717/igj.53.1a.r8"}


def test_title_index_keys_both_stored_forms_alike():
    bank = {
        "doi_10.1016_j.sab.2023.106687": {"doi": PAIRS[2], "title": "A"},
        "doi_10.1016_j.sab.2023.106687.": {"doi": PAIRS[2] + ".", "title": "B"},
        "url_form": {"doi": "https://doi.org/" + PAIRS[0], "title": "C"},
    }
    idx = I.TitleIndex(bank)
    assert sorted(idx.by_doi[PAIRS[2]]) == sorted(list(bank)[:2])
    assert idx.by_doi[PAIRS[0]] == ["url_form"]


def test_identity_check_sees_its_own_doi_across_the_forms():
    rec = {"doi": "https://doi.org/" + PAIRS[1] + ".", "title": "Tesi di dottorato"}
    out = I.check(rec, f"Tesi di dottorato\ndoi:{PAIRS[1].upper()}\n")
    assert out["signals"]["doi"] == "own"


def test_citing_parents_match_a_reference_with_a_trailing_dot():
    bank = {
        "parent": {
            "review_status": "accepted",
            "reference_dois": [PAIRS[0].upper() + "."],
        },
        "child": {"doi": PAIRS[0]},
    }
    charters._CITERS.clear()
    assert charters._citing_parents(bank["child"], bank) == ["parent"]


def test_intake_matches_a_document_carrying_the_records_doi_without_its_dot():
    from tools import manual_intake as intake

    rec = {
        "doi": PAIRS[2] + ".",
        "title": "Laser induced breakdown spectroscopy of basalts",
    }
    text = "LIBS of basalts, induced breakdown spectroscopy ... " + PAIRS[2]
    assert intake.holds_itself(rec, text)


def test_benchchem_known_dois_are_normalized(tmp_path):
    import tools.benchchem_refs as br

    _JSONL_INDEX.clear()
    (tmp_path / "databank").mkdir()
    rows = [
        {"paper_key": "a", "doi": "https://doi.org/" + PAIRS[0] + ".", "title": "T"},
        {"paper_key": "b", "doi": "not a doi"},
    ]
    (tmp_path / "databank" / "papers.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )
    dois, _ = br.databank_index(tmp_path)
    assert dois == {PAIRS[0]}
    _JSONL_INDEX.clear()
