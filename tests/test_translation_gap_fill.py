"""tools/translation_rebank.py fill-gaps: the reader translates a RETIRED patch's gap chunks under the
drain's own check, and the patch is re-armed (dev/translation_gaps, 2026-10-16).

The reader is faked (cloud_escalation.escalate_agent, reader_cli): no `claude -p`, no network.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

import tools.translation_rebank as TR
from tests.conftest import RecordingEffects, WriteCrash

CHUNKS = [
    "Образец 1 измерен при 25 °C, полоса 1086 см-1.",
    "Кальцит показывает полосу при 1086 см-1 и 712 см-1.",
    "Доломит показывает полосу при 1097 см-1 и 728 см-1.",
    "## Список литературы\n\n1. Иванов И.И. Минералогия. М.: Наука, 1999. 245 с.\n2. Петров П.П. Спектроскопия. 2001.",
]
SRC = "\n\n".join(CHUNKS)
EPOCH = 2
RETIRED = {
    "translated": True,
    "retranslate": False,
    "retranslate_failed": "3 of 4 chunks would be gaps",
    "retranslate_info": {"mode": "ocr_loop_repair", "chunks": 4, "retired_on": "gaps"},
    "translate_epoch": EPOCH,
}


def _ws(tmp_path: Path, rec: dict | None = None, chunks: list[str] = CHUNKS) -> Path:
    from agent.databank import EXTRACTION_OWNED_FIELDS, _JSONL_INDEX

    _JSONL_INDEX.clear()
    src = "\n\n".join(chunks)
    db = tmp_path / "databank"
    (db / "markdown").mkdir(parents=True)
    (db / "translations").mkdir()
    (db / "markdown" / "k.md").write_text(src, encoding="utf-8")
    (db / "markdown" / "k.en.md").write_text("English.", encoding="utf-8")
    bank = [{"plan": [len(c) for c in chunks], "src_len": len(src)},
            {"idx": 0, "n": len(chunks), "src_len": len(src), "attempt": EPOCH,
             "text": "Sample 1 was measured at 25 °C, band 1086 cm-1."}]  # fmt: skip
    (db / "translations" / "k.parts.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in bank)
    )
    full = {"paper_key": "k", "title": "K", "md_path": "databank/markdown/k.md",
            "md_en_path": "databank/markdown/k.en.md", "extraction_status": "extract_lingual",
            "review_status": "accepted", **RETIRED, **(rec or {})}  # fmt: skip
    (db / "papers.jsonl").write_text(json.dumps(full, ensure_ascii=False) + "\n")
    ext = {
        k: v
        for k, v in full.items()
        if k in EXTRACTION_OWNED_FIELDS or k == "paper_key"
    }
    (db / "extraction.jsonl").write_text(json.dumps(ext, ensure_ascii=False) + "\n")
    return tmp_path


def _fx(ws: Path):
    from agent.effects.local import LocalEffects

    return LocalEffects(str(ws))


def _rec(ws: Path) -> dict:
    from agent.databank import _JSONL_INDEX, read_databank

    _JSONL_INDEX.clear()
    return asyncio.run(read_databank(_fx(ws)))["k"]


def _bank(ws: Path) -> list[dict]:
    path = ws / "databank" / "translations" / "k.parts.jsonl"
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def reader(monkeypatch):
    from agent.actions import cloud_escalation as ce

    state = {"reply": None, "calls": []}

    async def escalate_agent(effects, prompt, **kw):
        state["calls"].append(kw)
        if state["reply"] is None:
            return ce.Escalation(ok=False, error="provider limit", limited=True)
        return ce.Escalation(ok=True, text=state["reply"])

    monkeypatch.setattr(ce, "escalate_agent", escalate_agent)
    monkeypatch.setattr(
        ce, "reader_cli", lambda boss="": ("claude", "sonnet-x", "high")
    )
    return state


#: chunk 1 translated; chunk 2 echoed in Russian (the drain's gate refuses it)
REPLY = (
    "<<<CHUNK 1>>>\nCalcite shows a band at 1086 cm-1 and 712 cm-1.\n<<<END 1>>>\n"
    f"<<<CHUNK 2>>>\n{CHUNKS[2]}\n<<<END 2>>>\n"
)


def test_list_shows_the_gaps_and_calls_nothing(tmp_path, reader):
    ws = _ws(tmp_path)
    res = asyncio.run(TR.fill_gaps(_fx(ws), "k", _rec(ws), apply=False, listing=True))
    assert res == {"key": "k", "chunks": 4, "epoch": EPOCH, "ride": [3],
                   "missing": {1: len(CHUNKS[1]), 2: len(CHUNKS[2])}, "bank_complete": False}  # fmt: skip
    assert reader["calls"] == []


def test_passing_chunks_are_banked_and_the_patch_re_armed(tmp_path, reader):
    ws = _ws(tmp_path)
    reader["reply"] = REPLY
    res = asyncio.run(TR.fill_gaps(_fx(ws), "k", _rec(ws), apply=True))
    assert res["banked"] == [1] and res["ride"] == [3] and res["rearmed"] is True
    assert {i: p.kind for i, p in res["refused"].items()} == {2: "language"}
    rows = {r["idx"]: r for r in _bank(ws) if "idx" in r}
    assert rows[1]["text"] == "Calcite shows a band at 1086 cm-1 and 712 cm-1."
    assert (rows[1]["filled_by"], rows[1]["attempt"], rows[1]["n"]) == (
        "sonnet-x",
        EPOCH,
        4,
    )
    assert rows[3]["filled_by"] == "reference ride" and rows[3]["text"] == CHUNKS[3]
    assert 2 not in rows, "a refused answer is never banked"
    rec = _rec(ws)
    assert rec["retranslate"] is True and rec["retranslate_failed"] == ""
    gap = rec["retranslate_info"]["gap_fill"]
    assert (gap["banked"], gap["ride"], gap["refused"]) == ([1], [3], [2])
    assert gap["retired_as"] == "3 of 4 chunks would be gaps"
    assert rec["retranslate_info"]["mode"] == "ocr_loop_repair", "the record is kept"
    assert "retired_on" not in rec["retranslate_info"], "re-armed, not retired"
    from agent.actions.translation_actions import _retranslation_pending

    assert _retranslation_pending(rec), "the drain owes the patch again"
    (call,) = reader["calls"]
    assert call["purpose"] == "translation_gap_fill" and call["daily_cap"] == 40
    assert call["max_turns"] == 14 and "boss" not in call
    stage = ws / ".agent" / "translation_gaps" / "k"
    brief = (stage / "BRIEF.md").read_text()
    assert brief.startswith(TR._gap_fill_rules()) and "chunk_1.md, chunk_2.md" in brief
    assert (stage / "chunk_2.md").read_text() == CHUNKS[2]
    (log,) = (
        (ws / ".agent" / "translation_gaps" / "results.jsonl").read_text().splitlines()
    )
    assert json.loads(log)["banked"] == [1]


def test_a_chunk_with_no_text_is_never_asked_and_rides_through(tmp_path, reader):
    """fill-gaps decides what rides by the drain's ride_through_indices: a
    whitespace chunk (a retired patch's gap before 2026-12-14) is not missing,
    the reader never sees it, and the bank keeps no part without text."""
    ws = _ws(tmp_path, chunks=[CHUNKS[0], CHUNKS[1], " ", CHUNKS[3]])
    res = asyncio.run(TR.fill_gaps(_fx(ws), "k", _rec(ws), apply=False, listing=True))
    assert (res["missing"], res["ride"]) == ({1: len(CHUNKS[1])}, [2, 3])
    reader["reply"] = REPLY.split("<<<CHUNK 2>>>")[0]
    res = asyncio.run(TR.fill_gaps(_fx(ws), "k", _rec(ws), apply=True))
    assert (res["banked"], res["ride"], res["rearmed"]) == ([1], [2, 3], True)
    stage = ws / ".agent" / "translation_gaps" / "k"
    assert "chunk_1.md." in (stage / "BRIEF.md").read_text()
    assert not (stage / "chunk_2.md").exists(), "the reader was given the blank"
    assert [r["idx"] for r in _bank(ws) if "idx" in r] == [0, 1, 3]


def test_without_apply_nothing_is_banked(tmp_path, reader):
    ws = _ws(tmp_path)
    reader["reply"] = REPLY
    before = _bank(ws)
    res = asyncio.run(TR.fill_gaps(_fx(ws), "k", _rec(ws), apply=False))
    assert res["banked"] == [1] and "rearmed" not in res
    assert _bank(ws) == before and _rec(ws)["retranslate"] is False


def test_an_unavailable_reader_banks_only_the_reference_ride(tmp_path, reader):
    ws = _ws(tmp_path)
    res = asyncio.run(TR.fill_gaps(_fx(ws), "k", _rec(ws), apply=True))
    assert res["banked"] == [] and res["notes"] == [
        "chunks [1, 2]: reader unavailable: provider limit"
    ]
    assert [r["idx"] for r in _bank(ws) if "idx" in r] == [0, 3]


def test_a_bank_without_a_plan_for_the_current_source_is_skipped(tmp_path, reader):
    ws = _ws(tmp_path)
    (ws / "databank" / "markdown" / "k.md").write_text(SRC + " changed")
    res = asyncio.run(TR.fill_gaps(_fx(ws), "k", _rec(ws), apply=True))
    assert res == {"key": "k", "skip": "the bank holds no plan for the current source"}
    assert reader["calls"] == []


def test_only_retired_patches_are_taken(tmp_path, reader, capsys):
    gate = {**RETIRED["retranslate_info"], "retired_on": "gate"}
    db = {
        "k": {"md_path": "x", **RETIRED},
        "armed": {"md_path": "x", **RETIRED, "retranslate": True},
        "other": {"md_path": "x", **RETIRED, "retranslate_info": {"mode": "table_audit", "retired_on": "gaps"}},
        "gate": {"md_path": "x", **RETIRED, "retranslate_info": gate},
    }  # fmt: skip
    assert TR._retired_gap_patches(db) == ["k"]
    ws = _ws(tmp_path, {"retranslate": True})
    a = TR.fill_gaps_parser().parse_args(["--workspace", str(ws), "--keys", "k"])
    assert asyncio.run(TR.fill_gaps_async(a)) == 0
    assert '"skip": "not a retired patch"' in capsys.readouterr().out


def test_the_fill_gaps_command_line(tmp_path, reader, monkeypatch, capsys):
    a = TR.fill_gaps_parser().parse_args([])
    assert (a.workspace, a.keys, a.apply, a.list) == (
        TR.DEFAULT_WORKSPACE,
        None,
        False,
        False,
    )
    ws = _ws(tmp_path)
    argv = ["translation_rebank.py", "fill-gaps", "--workspace", str(ws), "--list"]
    monkeypatch.setattr(sys, "argv", argv)
    assert TR.main() == 0
    out = json.loads(capsys.readouterr().out)
    assert out["missing"] == {"1": len(CHUNKS[1]), "2": len(CHUNKS[2])}
    assert reader["calls"] == []
    monkeypatch.setattr(sys, "argv", ["translation_rebank.py"])
    with pytest.raises(SystemExit):
        TR.main()  # the re-bank modes still need one of their flags


def test_nothing_to_do_skips_are_marked_quiet_not_read_by_wording(tmp_path):
    """The report keeps a skip unless its producer marked it quiet (nothing to
    do); a skip's text decides nothing."""
    ws = tmp_path
    md = ws / "databank" / "markdown"
    md.mkdir(parents=True)
    (md / "k.md").write_text("Quelle\n")
    (md / "k.en.md").write_text("Source\n")
    # no backup of an older source: unchanged since translation
    assert TR.rebank_finished(ws, "k", {})["quiet"] is True
    # a same-source audit that finds nothing to patch
    res = TR.rebank_same_source(ws, "k", {}, "tables")
    assert res["skip"] == "tables intact" and res["quiet"] is True
    # a real reason to skip stays in the report
    (md / "k.en.md").write_text("")
    assert "quiet" not in TR.rebank_finished(ws, "k", {})


# ── BANK FIRST, RE-ARM LAST ───────────────────────────────────────────
#
# The re-arm makes the drain owe the patch (_retranslation_pending). Written
# after the chunks, a stop between the two leaves a retired patch with more
# of its bank filled, which no lane takes; written before them, the drain
# would assemble the patch with its gaps still missing. Found by the
# 2026-12-13 audit: the order could be reversed with the suite green.

PARTS = "databank/translations/k.parts.jsonl"


def test_the_chunks_are_banked_before_the_patch_is_re_armed(tmp_path, reader):
    from agent.databank import EXTRACTION_PATH

    ws = _ws(tmp_path)
    reader["reply"] = REPLY
    fx = RecordingEffects(_fx(ws))
    asyncio.run(TR.fill_gaps(fx, "k", _rec(ws), apply=True))
    assert fx.writes == [
        ("append_file", PARTS),  # the reader's chunks
        ("append_file", PARTS),  # the reference ride
        ("append_file", EXTRACTION_PATH),  # the re-arm
    ]


def test_a_stop_before_the_re_arm_leaves_a_retired_patch_no_lane_takes(
    tmp_path, reader
):
    from agent.actions.translation_actions import _retranslation_pending

    ws = _ws(tmp_path)
    reader["reply"] = REPLY
    fx = RecordingEffects(_fx(ws), crash_at=3)
    with pytest.raises(WriteCrash):
        asyncio.run(TR.fill_gaps(fx, "k", _rec(ws), apply=True))
    rec = _rec(ws)
    assert rec["retranslate"] is False and rec["retranslate_failed"]
    assert not _retranslation_pending(rec), "the drain does not owe it"
    assert (ws / "databank" / "markdown" / "k.en.md").read_text() == "English."
    assert sorted(r["idx"] for r in _bank(ws) if "idx" in r) == [0, 1, 3]


def test_a_patch_stopped_before_its_re_arm_with_a_complete_bank_is_re_armed_next_run(
    tmp_path, reader
):
    """Every missing chunk banked, then a stop before the re-arm: the next run
    finds nothing missing and re-arms the patch without calling the reader
    (it used to skip it, and the paper stayed retired with a complete bank)."""
    from agent.actions.translation_actions import _retranslation_pending

    ws = _ws(tmp_path)
    reader["reply"] = REPLY.replace(
        CHUNKS[2], "Dolomite shows a band at 1097 cm-1 and 728 cm-1."
    )
    with pytest.raises(WriteCrash):
        asyncio.run(
            TR.fill_gaps(RecordingEffects(_fx(ws), crash_at=3), "k", _rec(ws), True)
        )
    assert sorted(r["idx"] for r in _bank(ws) if "idx" in r) == [0, 1, 2, 3]
    assert not _retranslation_pending(_rec(ws))

    asked = len(reader["calls"])
    listed = asyncio.run(TR.fill_gaps(_fx(ws), "k", _rec(ws), False, listing=True))
    assert listed["missing"] == {} and listed["bank_complete"] is True
    res = asyncio.run(TR.fill_gaps(_fx(ws), "k", _rec(ws), apply=True))
    assert res["rearmed"] is True and len(reader["calls"]) == asked
    rec = _rec(ws)
    assert _retranslation_pending(rec) and rec["retranslate_failed"] == ""
    assert "retired_on" not in rec["retranslate_info"]
    assert rec["retranslate_info"]["gap_fill"]["bank_complete"] is True


def test_fill_gaps_without_spend_lists_the_gaps_and_the_calls(
    tmp_path, reader, monkeypatch, capsys
):
    """tools/spend.py: without --spend the command lists what it would read
    and the calls it would make, and stops."""
    ws = _ws(tmp_path)
    argv = ["translation_rebank.py", "fill-gaps", "--workspace", str(ws), "--keys", "k"]
    monkeypatch.setattr(sys, "argv", argv)
    assert TR.main() == 0
    first, last = capsys.readouterr().out.strip().splitlines()
    assert set(json.loads(first)["missing"]) == {"1", "2"}
    assert last.startswith(
        "would call the Sonnet reader (translation_gap_fill): 1 call(s)"
    )
    assert reader["calls"] == []
