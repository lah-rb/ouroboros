"""An unreadable paper at the head of the translate order is set aside, and
the round moves on (2026-10-14). Before: the drain DECLINED on it, selection
is deterministic, so every lane re-selected the same head and declined all
night while the papers ranked behind it waited. The pool now also logs a
lane's decline reason, once per change, so the next such stall says why."""

from __future__ import annotations

import json
import logging

import pytest

from agent.actions.translation_actions import (
    _TRANSLATE_UNREADABLE,
    action_translate_drain_batch,
)
from agent.scheduler.worker_pool import Lane, LaneState, WorkerPool, _decline_reason
from tests.conftest import (
    TranslatorEffects,
    clear_translation_sets,
    translate_step,
    translation_para,
)


def _row(key: str, pages: int, md_path: str) -> dict:
    return {
        "paper_key": key,
        "extraction_status": "extract_lingual",
        "md_path": md_path,
        "review_status": "accepted",
        "language": "ja",
        "extraction_quality": {"pages": pages},
    }


def _bank(*rows: dict) -> str:
    return "".join(json.dumps(r) + "\n" for r in rows)


@pytest.mark.asyncio
async def test_an_unreadable_head_is_set_aside_and_the_round_takes_the_next(
    monkeypatch, caplog
):
    clear_translation_sets()
    monkeypatch.setenv("OUROBOROS_TRANSLATE_CHUNKS", "8")
    # "a" sorts first (fewer pages) but carries the databank-relative form the
    # 2026-08-29 re-arm booked: the file exists, the path does not resolve.
    fx = TranslatorEffects(
        files={
            "databank/papers.jsonl": _bank(
                _row("a", 1, "markdown/a.md"),
                _row("b", 5, "databank/markdown/b.md"),
            ),
            "databank/markdown/a.md": translation_para(1),
            "databank/markdown/b.md": translation_para(2),
        }
    )
    with caplog.at_level(logging.WARNING):
        out = await action_translate_drain_batch(translate_step(fx))
    assert out.result.get("paper") == "b", out.result
    assert not out.result.get("reason"), "the round worked; it did not decline"
    assert "a" in _TRANSLATE_UNREADABLE
    assert "markdown unreadable" in caplog.text and "'markdown/a.md'" in caplog.text
    clear_translation_sets()


class _Spun(Exception):
    """The round read the same markdown again (it would never end)."""


@pytest.mark.asyncio
async def test_a_paper_taken_twice_in_one_round_ends_it_loudly(monkeypatch):
    """Only the unreadable filter in select_translation_paper kept this round
    from taking the same unreadable head forever (the 2026-12-13 sweep: with
    the filter removed the round never returned). The round bounds itself."""
    import agent.actions.translation_actions as ta

    class _Forgets(set):
        def __contains__(self, key):  # the selection's filter stubbed out
            return False

    reads: list[str] = []

    class _Reads(TranslatorEffects):
        async def read_file(self, path):
            if path == "markdown/a.md":
                reads.append(path)
                if len(reads) > 2:
                    raise _Spun(path)
            return await super().read_file(path)

    clear_translation_sets()
    monkeypatch.setenv("OUROBOROS_TRANSLATE_CHUNKS", "8")
    monkeypatch.setattr(ta, "_TRANSLATE_UNREADABLE", _Forgets())
    fx = _Reads(files={"databank/papers.jsonl": _bank(_row("a", 1, "markdown/a.md"))})
    with pytest.raises(RuntimeError, match="a selected twice in one round"):
        await action_translate_drain_batch(translate_step(fx))
    assert reads == ["markdown/a.md"]


def test_decline_reason_reads_the_drain_summary():
    summary = {"paper": "", "chunks": 0, "reason": "nothing unclaimed pending"}
    assert _decline_reason({}, {"translate_summary": summary}) == (
        "nothing unclaimed pending"
    )
    assert _decline_reason({"paper": "b", "chunks": 3}, {}) == ""


def test_a_lane_logs_its_decline_reason_once_per_change(caplog):
    lane = Lane(name="translate3", flow="translate_drain", resource="text_seat")
    st = LaneState()
    with caplog.at_level(logging.INFO, logger="agent.scheduler.worker_pool"):
        WorkerPool._note_decline(lane, st, "markdown unreadable: markdown/a.md")
        WorkerPool._note_decline(lane, st, "markdown unreadable: markdown/a.md")
        WorkerPool._note_decline(lane, st, "nothing unclaimed fits 12 seats")
        WorkerPool._note_decline(lane, st, "nothing unclaimed fits 9 seats")
        WorkerPool._note_decline(lane, st, "")
    lines = [r.getMessage() for r in caplog.records if "idle:" in r.getMessage()]
    assert lines == [
        "lane translate3 idle: markdown unreadable: markdown/a.md",
        "lane translate3 idle: nothing unclaimed fits 12 seats",
    ]


def test_a_paper_tagged_to_translate_first_translates_before_its_review():
    """2026-10-15: a Greek thesis no seat could hold in its own script (153k tokens on muse, ~320k on
    qwen3-next) is tagged `translate_before_review`: the translation drain owes it work while it is
    unreviewed, and curation waits for the English, then reviews it."""
    from agent.actions.curation_actions import _curation_pending
    from agent.actions.extraction_actions import _translation_pending

    rec = {"paper_key": "g", "extraction_status": "extract_lingual", "md_path": "databank/markdown/g.md",
           "figure_count": 0, "translate_before_review": {"by": "operator"}}  # fmt: skip
    assert _translation_pending(rec) and not _curation_pending(rec)
    done = {**rec, "translated": True, "md_en_path": "databank/markdown/g.en.md"}
    assert _curation_pending(done)
    untagged = {k: v for k, v in rec.items() if k != "translate_before_review"}
    assert not _translation_pending(untagged) and _curation_pending(
        untagged
    ), "post-acceptance otherwise"
    reviewed = {**rec, "review_status": "denied"}
    assert not _translation_pending(
        reviewed
    ), "the tag only moves translation ahead of a review"
