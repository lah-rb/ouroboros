"""Databank rule 2: a booking that changes both record files writes the safe side first.

There is no two-file snapshot (agent/databank.py, read_databank): a lane that reads between two appends
sees the new row of one file over the old row of the other, and a crash between them leaves that hybrid
on disk. So a writer appends first the side whose stale combination is harmless. Each writer here has
two checks: the order of its appends, and the state a crash between them leaves (no lane takes the
paper wrongly; where a next run exists, it finishes the job).

Found by the 2026-12-13 test-suite audit: reversing the order in duplicates.apply, duplicates.release
and the oversize denial left the whole suite green. Checking the order showed that duplicates.apply
wrote its jail in the unsafe order: after its extraction row (status `duplicate`, which is not
terminal for OCR) the papers row still held the PDF path, so the OCR lane took the jailed copy, and
the jail's record of what it moved (on the papers row) was lost, so a release put nothing back.
"""

from __future__ import annotations

import pytest

from agent import duplicates as D
from agent.actions import oversize_cut as oc
from agent.actions.curation_actions import _curation_pending, _fig_pending
from agent.actions.extraction_actions import _extraction_pending, _translation_pending
from agent.databank import DATABANK_PATH, EXTRACTION_PATH, read_databank
from agent.effects.local import LocalEffects
from agent.effects.mock import MockEffects
from tests.conftest import (
    RecordingEffects,
    TranslatorEffects,
    WriteCrash,
    databank_files,
    translate_step,
)

PAPERS, SIDECAR = ("append_file", DATABANK_PATH), ("append_file", EXTRACTION_PATH)


def lanes_taking(key: str, rec: dict) -> set[str]:
    """The lanes whose selection predicate takes this merged record."""
    takes = {
        "ocr": _extraction_pending(rec),
        "curate": _curation_pending(rec),
        "figtext": _fig_pending(rec),
        "translate": _translation_pending(rec),
        "oversize_cut": oc.eligible(key, rec),
    }
    return {lane for lane, yes in takes.items() if yes}


# ── duplicates: the jail and the release ──────────────────────────────

KEEPER, COPY = "doi_10.1179_sic.1", "title_identification_of_cellulosic"
TITLE = "Identification of cellulosic fibres by FTIR spectroscopy: thread and single fibre analysis"
COPY_FILES = (f"pdfs/{COPY}.pdf", f"databank/markdown/{COPY}.md")


def _twins(tmp_path) -> LocalEffects:
    """A packed paper and its copy under a second key, both extracted, on disk."""
    from agent import databank as sa

    sa._JSONL_INDEX.clear()

    def rec(key: str) -> dict:
        return {"paper_key": key, "title": TITLE, "year": 2003, "doi": "10.1179/sic.1",
                "access_status": "oa_pdf", "pdf_path": f"pdfs/{key}.pdf",
                "md_path": f"databank/markdown/{key}.md", "extraction_status": "extracted",
                "figure_count": 0, "review_status": "accepted", "pack_status": "packed"}  # fmt: skip

    files = databank_files([rec(KEEPER), rec(COPY)])
    files.update({p: "copy" for p in COPY_FILES})
    files.update(
        {f"pdfs/{KEEPER}.pdf": "keeper", f"databank/markdown/{KEEPER}.md": "keeper"}
    )
    for rel, body in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(body)
    return LocalEffects(str(tmp_path))


@pytest.mark.asyncio
async def test_a_jail_writes_its_papers_row_before_its_extraction_row(tmp_path):
    fx = RecordingEffects(_twins(tmp_path))
    report = await D.sweep(fx, await read_databank(fx), by="test")
    assert [j["key"] for j in report["jailed"]] == [COPY]
    # the flag, then the jail's papers row (pointers cleared, the jail recorded), then its extraction row
    assert fx.writes == [PAPERS, PAPERS, SIDECAR]


@pytest.mark.asyncio
async def test_a_crash_inside_a_jail_leaves_a_copy_no_lane_takes_and_a_release_restores(
    tmp_path,
):
    fx = RecordingEffects(_twins(tmp_path), crash_at=3)
    with pytest.raises(WriteCrash):
        await D.sweep(fx, await read_databank(fx), by="test")
    assert not any((tmp_path / p).exists() for p in COPY_FILES), "the files were jailed"

    rec = (await read_databank(fx.inner))[COPY]
    assert rec["duplicate_of"] == KEEPER and rec["pdf_path"] == "", rec
    assert lanes_taking(COPY, rec) == set()

    # the next sweep keeps the flag; the jail's record lets a release put everything back
    again = await D.sweep(fx.inner, await read_databank(fx.inner), by="test")
    assert again["jailed"] == [] and again["flagged"] == []
    out = await D.release(fx.inner, COPY, by="test")
    assert out["released"] and out["files"] == len(COPY_FILES)
    assert all((tmp_path / p).read_text() == "copy" for p in COPY_FILES)
    rec = (await read_databank(fx.inner))[COPY]
    assert not rec.get("duplicate_of")
    assert (rec["pdf_path"], rec["md_path"], rec["extraction_status"]) == (
        *COPY_FILES,
        "extracted",
    )


async def _jailed(tmp_path) -> LocalEffects:
    fx = _twins(tmp_path)
    report = await D.sweep(fx, await read_databank(fx), by="test")
    assert [j["key"] for j in report["jailed"]] == [COPY]
    return fx


@pytest.mark.asyncio
async def test_a_release_writes_its_extraction_row_before_its_papers_row(tmp_path):
    fx = RecordingEffects(await _jailed(tmp_path))
    assert (await D.release(fx, COPY, by="test"))["released"]
    assert fx.writes == [SIDECAR, PAPERS]


@pytest.mark.asyncio
async def test_a_crash_inside_a_release_leaves_the_copy_flagged_and_a_second_release_finishes(
    tmp_path,
):
    fx = RecordingEffects(await _jailed(tmp_path), crash_at=2)
    with pytest.raises(WriteCrash):
        await D.release(fx, COPY, by="test")

    rec = (await read_databank(fx.inner))[COPY]
    assert rec["duplicate_of"] == KEEPER, "the flag still stands"
    assert lanes_taking(COPY, rec) == set()

    out = await D.release(fx.inner, COPY, by="test")
    assert out["released"]
    rec = (await read_databank(fx.inner))[COPY]
    assert not rec.get("duplicate_of") and rec["distinct_from"] == [KEEPER]
    assert (rec["pdf_path"], rec["md_path"], rec["extraction_status"]) == (
        *COPY_FILES,
        "extracted",
    )


# ── the oversize denial ───────────────────────────────────────────────

DOC = "k"


def _undecided_oversize_paper() -> MockEffects:
    rec = {"paper_key": DOC, "title": "A thesis", "md_path": f"databank/markdown/{DOC}.md",
           "extraction_status": "extracted", "figure_count": 0}  # fmt: skip
    return MockEffects(files={**databank_files([rec]), rec["md_path"]: "# A thesis\n"})


async def _deny(fx) -> None:
    base = (await read_databank(fx))[DOC]
    plan = {
        "what_it_is": "a policy report",
        "notes": "",
        "role": "context",
        "charter": "",
    }
    await oc._book_denial(
        fx, base, plan, {"at": "2026-12-13T00:00:00+00:00", "attempts": 1}
    )


@pytest.mark.asyncio
async def test_an_oversize_denial_writes_its_verdict_before_the_papers_denial():
    fx = RecordingEffects(_undecided_oversize_paper())
    await _deny(fx)
    assert fx.writes == [SIDECAR, PAPERS]
    rec = (await read_databank(fx.inner))[DOC]
    assert (
        rec["review_status"] == "denied" and rec["oversize_cut"]["outcome"] == "denied"
    )


@pytest.mark.asyncio
async def test_a_crash_inside_an_oversize_denial_leaves_the_paper_undecided_and_never_cut_twice():
    fx = RecordingEffects(_undecided_oversize_paper(), crash_at=2)
    with pytest.raises(WriteCrash):
        await _deny(fx)
    rec = (await read_databank(fx.inner))[DOC]
    assert not rec.get("review_status"), "no half of the denial is a verdict"
    assert rec["oversize_cut"]["outcome"] == "denied"
    # the curator still owes it the review it was owed before the cut; the cut lane never retries it
    assert lanes_taking(DOC, rec) == {"curate"}


# ── the translation drain's verdicts ──────────────────────────────────
#
# A verdict books the papers row (the pack's state: needs_repack after a
# translation, pack_failed after a retirement) BEFORE the extraction row
# (translated / translate_failed), and a translation's English file before the
# row that points at it. Stopped between the two rows, the paper is still
# untranslated on the extraction side: the translate lane takes it again and
# no pack lane does, and its original-language pack no longer reads `packed`
# (what the export ships). The other order leaves a translated or retired
# paper beside an original-language pack still `packed`. Found by the
# 2026-12-13 audit: the nothing-banked retirement wrote its extraction row
# first, and every order here could be reversed with the suite green.

LINGUAL = "p1"
LINGUAL_MD = f"databank/markdown/{LINGUAL}.md"
LINGUAL_EN = f"databank/markdown/{LINGUAL}.en.md"


def _para(i: int, marker: str = "") -> str:
    return " ".join(f"{marker}sample{j} of series {i} yields {i * 1000 + j} counts" for j in range(300))  # fmt: skip


def _failures(n: int, src_len: int, chunks) -> str:
    """Bank rows: three recorded failures for each chunk in ``chunks``."""
    import json

    row = {"n": n, "src_len": src_len, "attempt": 0, "failed": True, "reason": "x"}
    return "".join(json.dumps({**row, "idx": i}) + "\n" for i in chunks for _ in range(3))  # fmt: skip


class _Verbose(TranslatorEffects):
    """Each span three times over: the span checks pass, the paper's length
    ratio fails its gate."""

    async def run_inference(self, prompt, config=None, **k):  # noqa: D102
        from types import SimpleNamespace

        r = await super().run_inference(prompt, config, **k)
        return SimpleNamespace(error=r.error, text=" ".join([r.text] * 3))


def _lingual_paper(case: str) -> TranslatorEffects:
    """An accepted Russian paper packed from its original text, one round
    from the verdict ``case``."""
    from agent.actions.translation_actions import _parts_path

    rec = {"paper_key": LINGUAL, "extraction_status": "extract_lingual", "md_path": LINGUAL_MD,
           "review_status": "accepted", "language": "ru", "pack_status": "packed",
           "pack_language": "ru"}  # fmt: skip
    files = {}
    if case == "translated":
        src = "\n\n".join([_para(0), _para(1)])
    elif case == "nothing_banked":  # two rounds already produced nothing
        src = _para(0, "BAD")
        rec.update(translate_attempts=2, translate_epoch=0)
    elif case == "gate":  # two assemblies already failed the paper gate
        src = "\n\n".join([_para(0), _para(1)])
        rec.update(translate_attempts=2, translate_epoch=2)
        return _Verbose(files={**databank_files([rec]), LINGUAL_MD: src})
    else:  # gaps: three of four chunks past their failure cap
        src = "\n\n".join([_para(0)] + [_para(i, "BAD") for i in (1, 2, 3)])
        files[_parts_path(LINGUAL)] = _failures(4, len(src), (1, 2, 3))
    return TranslatorEffects(files={**databank_files([rec]), LINGUAL_MD: src, **files})


VERDICTS = {
    "translated": "translated",
    "nothing_banked": "failed",
    "gaps": "failed",
    "gate": "failed",
}
RECORD_WRITES = (DATABANK_PATH, EXTRACTION_PATH, LINGUAL_EN)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", list(VERDICTS))
async def test_a_translation_verdict_books_the_pack_before_the_extraction_row(case):
    from agent.actions.translation_actions import action_translate_drain_batch

    fx = RecordingEffects(_lingual_paper(case))
    out = await action_translate_drain_batch(translate_step(fx))
    assert out.result["status"] == VERDICTS[case]
    booked = [w for w in fx.writes if w[1] in RECORD_WRITES]
    english = [("write_file", LINGUAL_EN)] if case == "translated" else []
    assert booked == [*english, PAPERS, SIDECAR]


@pytest.mark.asyncio
@pytest.mark.parametrize("case", list(VERDICTS))
async def test_a_stop_between_a_verdicts_rows_leaves_the_paper_to_the_translate_lane(
    case,
):
    from agent.actions.translation_actions import action_translate_drain_batch

    dry = RecordingEffects(_lingual_paper(case))
    await action_translate_drain_batch(translate_step(dry))
    fx = RecordingEffects(_lingual_paper(case), crash_at=dry.writes.index(SIDECAR) + 1)
    with pytest.raises(WriteCrash):
        await action_translate_drain_batch(translate_step(fx))

    rec = (await read_databank(fx.inner))[LINGUAL]
    assert rec["extraction_status"] == "extract_lingual" and not rec.get("translated")
    assert rec["pack_status"] != "packed", "the original-language pack must not ship"
    assert lanes_taking(LINGUAL, rec) == {"translate"}

    # the next round reaches the verdict again and books both rows
    out = await action_translate_drain_batch(translate_step(fx.inner))
    assert out.result["status"] == VERDICTS[case]
    rec = (await read_databank(fx.inner))[LINGUAL]
    if case == "translated":
        assert rec["translated"] and rec["pack_status"] == "needs_repack"
    else:
        assert rec["extraction_status"] == "translate_failed"
        assert rec["pack_status"] == "pack_failed"


# ── a pack's dataset before the record that points at it ──────────────
#
# A record that says packed (or repaired, or graded) is what the corpus
# builder trusts, so the dataset file is written first: stopped between the
# two writes, the record still describes the old data, and the lane that
# owes the paper takes it again. Found by the 2026-12-13 audit: the booking
# of a pack and the ambiguity review could be reversed with the suite green
# (the window repair's is in test_window_repair.py).

PACKED = "b"
PACKED_DATASET = f"databank/dataset/{PACKED}.json"


def _reviewed_paper() -> MockEffects:
    rec = {"paper_key": PACKED, "title": "T", "doi": "10.1/b", "license": "cc-by",
           "md_path": f"databank/markdown/{PACKED}.md", "extraction_status": "extracted",
           "figure_count": 0}  # fmt: skip
    md = {rec["md_path"]: "# T\n\nRaman at 532 nm.\n"}
    return MockEffects(files={**databank_files([rec]), **md})


async def _book_pack(fx) -> None:
    from agent.actions.curation_actions import action_curate_book_result
    from agent.models import FlowMeta, StepInput

    state = {"paper_key": PACKED, "review": {"status": "accepted", "summary": "s"},
             "pack": {"status": "packed", "data": {"laser_nm": 532}, "quality": {}}}  # fmt: skip
    out = await action_curate_book_result(
        StepInput(
            context={"curate_state": state},
            meta=FlowMeta(flow_name="curate_paper", step_id="book"),
            effects=fx,
        )
    )
    assert out.result["outcome"].startswith("packed"), out.result


@pytest.mark.asyncio
async def test_a_pack_writes_its_dataset_before_the_record_says_packed():
    fx = RecordingEffects(_reviewed_paper())
    await _book_pack(fx)
    booked = [w for w in fx.writes if w[1] in (PACKED_DATASET, DATABANK_PATH)]
    assert booked == [("write_file", PACKED_DATASET), PAPERS]


@pytest.mark.asyncio
async def test_a_stop_before_the_pack_is_booked_leaves_the_paper_as_it_was():
    dry = RecordingEffects(_reviewed_paper())
    await _book_pack(dry)
    fx = RecordingEffects(_reviewed_paper(), crash_at=dry.writes.index(PAPERS) + 1)
    before = (await read_databank(fx.inner))[PACKED]
    with pytest.raises(WriteCrash):
        await _book_pack(fx)
    rec = (await read_databank(fx.inner))[PACKED]
    assert not rec.get("pack_status") and not rec.get("review_status")
    assert lanes_taking(PACKED, rec) == lanes_taking(PACKED, before)
    assert "curate" in lanes_taking(PACKED, rec), "the curator owes it its review"


GRADED = "p"
GRADED_DATASET = f"databank/dataset/{GRADED}.json"


def _flagged_pack() -> MockEffects:
    """A booked pack with two either/or values; the reviewer reads the second
    as thousands, which changes the data."""
    import json

    from agent.actions import curation_actions as CA

    data = {"cells": [1.606, 1.729]}
    doc = "Distances: 1,606 1,729 1,664.\n"
    quality = CA.ambiguity_fields({}, CA.grounding_check(data, doc)["ambiguous"])
    rec = {"paper_key": GRADED, "title": "T", "extraction_status": "extracted",
           "figure_count": 0, "review_status": "accepted", "pack_status": "packed",
           "dataset_path": GRADED_DATASET, "pack_quality": quality}  # fmt: skip
    verdicts = [{"i": 0, "reading": "decimal"}, {"i": 1, "reading": "thousands"}]
    return MockEffects(
        files={**databank_files([rec]), f"databank/markdown/{GRADED}.md": doc,
               GRADED_DATASET: json.dumps({"paper_key": GRADED, "data": data})},
        inference_responses=[json.dumps({"paper_convention": "mixed", "verdicts": verdicts})],
    )  # fmt: skip


@pytest.mark.asyncio
async def test_an_ambiguity_review_writes_the_graded_data_before_the_record():
    from agent.actions import curation_actions as CA

    CA._AMBIGUITY_DECLINED.discard(GRADED)
    fx = RecordingEffects(_flagged_pack())
    assert (await CA.resolve_ambiguous_values(fx, GRADED))["changed"] == 1
    booked = [w for w in fx.writes if w[1] in (GRADED_DATASET, DATABANK_PATH)]
    assert booked == [("write_file", GRADED_DATASET), PAPERS]


@pytest.mark.asyncio
async def test_a_stop_before_the_ambiguity_review_is_booked_leaves_the_flags_open():
    import json

    from agent.actions import curation_actions as CA

    CA._AMBIGUITY_DECLINED.discard(GRADED)
    fx = RecordingEffects(_flagged_pack(), crash_at=2)
    with pytest.raises(WriteCrash):
        await CA.resolve_ambiguous_values(fx, GRADED)
    q = (await read_databank(fx.inner))[GRADED]["pack_quality"]
    assert q["ambiguity_review"] == "open" and len(q["ambiguous_values"]) == 2
    env = json.loads((await fx.inner.read_file(GRADED_DATASET)).content)
    assert env["data"]["cells"] == [1.606, 1729], "the graded data is on disk"
    assert fx.writes == [("write_file", GRADED_DATASET), PAPERS]
