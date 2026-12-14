"""One copy of each work in the corpus (agent/duplicates.py; operator 2026-10-09 / 2026-10-15).

The rule: a normalized DOI, or a normalized title with years within one (never a supplement DOI),
makes two records one work. The second is flagged `duplicate_of` and its files are jailed in
quarantine/duplicate/; a release undoes both and keeps the pair apart.
"""

from __future__ import annotations

import json

import pytest

from agent import duplicates as D
from agent import identity as I

TITLE = "Identification of cellulosic fibres by FTIR spectroscopy: thread and single fibre analysis"


def _rec(key: str, **kw) -> dict:
    return {"paper_key": key, "title": TITLE, "year": 2003, **kw}


PACKED = {
    "review_status": "accepted",
    "pack_status": "packed",
    "access_status": "oa_pdf",
}


# ── the rule ──────────────────────────────────────────────────────────


def test_doi_normalization_catches_the_live_variants():
    assert D.normalized_doi("10.46717//IGJ.53.1A.R8") == "10.46717/igj.53.1a.r8"
    assert (
        D.normalized_doi("https://doi.org/10.1016/j.physb.2022.414008.")
        == "10.1016/j.physb.2022.414008"
    )
    assert D.normalized_doi("doi: 10.1/x") == "10.1/x"
    assert D.normalized_doi("not a doi") == ""


def test_a_title_alone_needs_the_years_to_agree():
    a = _rec("a", year=2004)
    assert D.compatible("a", a, "b", _rec("b", year=2005), "title")
    assert D.compatible(
        "a", a, "b", _rec("b", year=None), "title"
    ), "an unknown year does not veto"
    # a recurring editorial, a book and a later review of it
    assert not D.compatible("a", a, "b", _rec("b", year=2010), "title")
    # ...while the same DOI is the same work whatever the years say
    assert D.compatible("a", a, "b", _rec("b", year=2010), "doi")


def test_a_supplement_doi_is_never_its_articles_twin():
    art = _rec("doi_10.1021_x", doi="10.1021/x")
    si = _rec("doi_10.1021_x.s001", doi="10.1021/x.s001")
    assert not D.compatible("doi_10.1021_x", art, "doi_10.1021_x.s001", si, "title")
    assert D.plan({"doi_10.1021_x": {**art, **PACKED}, "doi_10.1021_x.s001": si}) == []


def test_the_keeper_is_the_journal_version_with_the_clean_key():
    bank = {
        "doi_10.17863_cam.1": _rec("doi_10.17863_cam.1", doi="10.17863/cam.1", pdf_path="p", review_status="denied"),
        "doi_10.1371_j.1": _rec("doi_10.1371_j.1", doi="10.1371/j.1", pdf_path="p", review_status="denied"),
    }  # fmt: skip
    (it,) = D.plan(bank)
    assert (it["action"], it["key"], it["keeper"]) == (
        "flag",
        "doi_10.17863_cam.1",
        "doi_10.1371_j.1",
    )
    bank = {
        "doi_10.1_a.": _rec("doi_10.1_a.", doi="10.1/a.", pdf_path="p"),
        "doi_10.1_a": _rec("doi_10.1_a", doi="10.1/a", pdf_path="p"),
    }
    (it,) = D.plan(bank)
    assert it["keeper"] == "doi_10.1_a"


def test_the_sweep_leaves_two_unfetched_catalog_entries_alone():
    """Nothing is spent on either until one is fetched; intake flags at arrival."""
    assert D.plan({"a": _rec("a"), "b": _rec("b")}) == []
    # once one side holds the work, the other is flagged so it is never fetched
    (it,) = D.plan({"a": _rec("a", **PACKED), "b": _rec("b")})
    assert (it["action"], it["key"], it["keeper"]) == ("flag", "b", "a")


def test_an_earlier_flag_stands_and_a_stronger_copy_is_held_for_a_ruling():
    bank = {"k": _rec("k", **PACKED), "c": _rec("c", duplicate_of="k", **PACKED)}
    assert [(i["action"], i["key"]) for i in D.plan(bank)] == [("keep", "c")]
    # the flag points at a keeper that holds less: nothing moves, a ruling is asked for
    bank = {
        "k": _rec("k", review_status="denied"),
        "c": _rec("c", duplicate_of="k", **PACKED),
    }
    assert [i["action"] for i in D.plan(bank)] == ["hold"]


def test_a_released_pair_is_never_joined_again():
    bank = {"a": _rec("a", **PACKED), "b": _rec("b", pdf_path="p", distinct_from=["a"])}
    assert D.plan(bank) == []


@pytest.mark.parametrize(
    "flag, taken",
    [({}, True), ({"duplicate_of": "k"}, False)],
    ids=["unflagged", "flagged"],
)
def test_the_ocr_lane_never_takes_a_flagged_copy(flag, taken):
    """A copy flagged and held for a ruling keeps its PDF (nothing moves until
    the jail), so the flag alone must keep the OCR lane off it, as it keeps
    every other lane (the 2026-12-13 audit: OCR's selection never read it)."""
    from agent.actions.extraction_actions import _extraction_pending

    rec = _rec("c", access_status="oa_pdf", pdf_path="pdfs/c.pdf", **flag)
    assert _extraction_pending(rec) is taken


# ── intake ────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_intake_flags_a_twin_arriving_in_the_same_batch():
    """2026-08-27: an article and its mistyped DOI arrived together; each was checked only against the
    databank as it stood before the batch, so both passed."""
    from agent.actions.scholarly_actions import action_merge_candidates
    from agent.databank import read_databank
    from agent.effects.mock import MockEffects
    from agent.models import FlowMeta, StepInput

    fx = MockEffects(files={"databank/papers.jsonl": ""})
    batch = [
        {
            "paper_key": "doi_10.18268_bsgm1",
            "doi": "10.18268/bsgm1",
            "title": TITLE,
            "year": 2024,
        },
        {
            "paper_key": "doi_10.18268_bgsm1",
            "doi": "10.18268/bgsm1",
            "title": TITLE,
            "year": 2024,
        },
        {
            "paper_key": "doi_10.46717__igj.1",
            "doi": "10.46717//IGJ.1",
            "title": "x",
            "year": 2020,
        },
        {
            "paper_key": "doi_10.46717_igj.1",
            "doi": "10.46717/igj.1",
            "title": "y",
            "year": 2020,
        },
    ]
    si = StepInput(context={"raw_candidates": batch}, inputs={}, params={"aspect_name": "libs"},
                   meta=FlowMeta(flow_name="discover", step_id="t"), effects=fx)  # fmt: skip
    out = await action_merge_candidates(si)
    assert out.result["duplicates_flagged"] == 2
    bank = await read_databank(fx)
    assert bank["doi_10.18268_bgsm1"]["duplicate_of"] == "doi_10.18268_bsgm1"
    assert bank["doi_10.46717_igj.1"]["duplicate_of"] == "doi_10.46717__igj.1"
    assert "intake" in bank["doi_10.18268_bgsm1"]["duplicate_flag"]["why"]


# ── jail and release ──────────────────────────────────────────────────


def _corpus(tmp_path, records: list[dict], files: dict[str, str]):
    from agent import databank as sa

    sa._JSONL_INDEX.clear()
    (tmp_path / "databank").mkdir(parents=True, exist_ok=True)
    (tmp_path / "databank" / "papers.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records)
    )
    for rel, body in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(body)


@pytest.mark.asyncio
async def test_sweep_jails_the_copy_and_release_puts_it_back(tmp_path):
    from agent.databank import read_databank
    from agent.effects.local import LocalEffects

    k, c = "doi_10.1179_sic.1", "title_identification_of_cellulosic"
    keeper = _rec(k, doi="10.1179/sic.1", pdf_path=f"pdfs/{k}.pdf", dataset_path=f"databank/dataset/{k}.json", **PACKED)  # fmt: skip
    copy = _rec(c, doi="10.1179/sic.1", pdf_path=f"pdfs/{c}.pdf", dataset_path=f"databank/dataset/{c}.json",
                md_path=f"databank/markdown/{c}.md", **PACKED)  # fmt: skip
    copy_files = [f"pdfs/{c}.pdf", f"databank/dataset/{c}.json", f"databank/markdown/{c}.md",
                  f"databank/ocr_regions/{c}.part_0000.json", f"databank/table_triage/{c}.json"]  # fmt: skip
    _corpus(tmp_path, [keeper, copy], {**{p: "copy" for p in copy_files},
                                       f"pdfs/{k}.pdf": "keeper", f"databank/dataset/{k}.json": "{}"})  # fmt: skip
    fx = LocalEffects(str(tmp_path))
    report = await D.sweep(fx, await read_databank(fx), by="test")
    assert [f["key"] for f in report["flagged"]] == [c] and report["files"] == len(
        copy_files
    )
    q = tmp_path / report["jailed"][0]["path"]
    assert (
        q.parent.parent.name == "duplicate"
        and json.loads((q / "why.json").read_text())["keeper"] == k
    )
    assert not any(
        (tmp_path / p).exists() for p in copy_files
    ), "every derived file is jailed"
    assert all((q / p).exists() for p in copy_files)
    assert (
        tmp_path / f"pdfs/{k}.pdf"
    ).read_text() == "keeper", "the keeper is untouched"

    db = await read_databank(fx)
    assert db[c]["duplicate_of"] == k and db[c]["pack_status"] == D.JAILED_PACK_STATUS
    assert (
        db[c]["pdf_path"] == ""
        and db[c]["md_path"] == ""
        and db[c]["extraction_status"] == "duplicate"
    )
    assert db[c]["duplicate_jail"]["prior"]["pack_status"] == "packed"
    # idempotent: nothing left to flag or move
    again = await D.sweep(fx, db, by="test")
    assert again["flagged"] == [] and again["jailed"] == []

    out = await D.release(fx, c, by="test")
    assert out["released"] and out["files"] == len(copy_files)
    assert all((tmp_path / p).read_text() == "copy" for p in copy_files)
    db = await read_databank(fx)
    assert not db[c].get("duplicate_of") and db[c]["pack_status"] == "packed"
    assert (
        db[c]["pdf_path"] == f"pdfs/{c}.pdf"
        and db[c]["md_path"] == f"databank/markdown/{c}.md"
    )
    assert db[c]["distinct_from"] == [k]
    assert (await D.sweep(fx, db, by="test"))[
        "flagged"
    ] == [], "a released pair stays apart"


@pytest.mark.asyncio
async def test_a_file_the_keeper_points_at_is_never_jailed(tmp_path):
    from agent.databank import read_databank
    from agent.effects.local import LocalEffects

    shared = "manual_intake/received/x.pdf"
    _corpus(tmp_path, [_rec("k", pdf_path=shared, **PACKED), _rec("c", pdf_path=shared, review_status="denied")],
            {shared: "pdf"})  # fmt: skip
    fx = LocalEffects(str(tmp_path))
    report = await D.sweep(fx, await read_databank(fx), by="test")
    assert [f["key"] for f in report["flagged"]] == ["c"] and report["jailed"] == []
    assert (tmp_path / shared).exists()


def test_derived_paths_include_the_per_key_sidecars(tmp_path):
    key = "k"
    for rel in (f"databank/ocr_regions/{key}.part_0000.json", f"databank/table_triage/{key}.json",
                f"databank/chapter_cuts/{key}.json"):  # fmt: skip
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("x")
    assert len(I.derived_paths(tmp_path, key, {})) == 3


# ── the corpus build ──────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_corpus_build_carries_one_copy():
    from agent.actions import curation_actions as ca
    from agent.effects.mock import MockEffects
    from agent.models import FlowMeta, StepInput

    def env(k):
        return json.dumps({"paper_key": k, "data": {}})

    recs = [{"paper_key": k, "review_status": "accepted", "pack_status": "packed",
             "dataset_path": f"databank/dataset/{k}.json", **extra}
            for k, extra in (("k", {}), ("c", {"duplicate_of": "k"}))]  # fmt: skip
    fx = MockEffects(files={"databank/papers.jsonl": "".join(json.dumps(r) + "\n" for r in recs),
                            "databank/dataset/k.json": env("k"), "databank/dataset/c.json": env("c"),
                            ca.KEY_REGISTRY_PATH: "{}"})  # fmt: skip
    out = await ca.action_build_corpus_dataset(
        StepInput(
            context={},
            inputs={},
            params={},
            meta=FlowMeta(flow_name="t", step_id="t"),
            effects=fx,
        )
    )
    assert out.result == {"built": True, "papers": 1}
