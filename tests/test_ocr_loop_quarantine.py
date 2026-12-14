"""agent/actions/ocr_loop_quarantine.py + tools/ocr_loop_fallback.py restore / arbitrate / denial-check:
the operator's ways out of the OCR-loop quarantine (dev/ocr_loop_arbiter, dev/denial_check, 2026-10-16).

Every model call is faked (cloud_escalation.escalate_agent and reader_cli): no `claude -p`, no network.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

import tools.ocr_loop_fallback as F
from agent import ocr_loops as O
from agent.actions import ocr_loop_actions as M
from agent.actions import ocr_loop_quarantine as Q
from agent.knobs import knob
from agent.roles import ROLE_DEFAULTS

MARK = "*[degenerate OCR run collapsed: 120 repeated words of 'the case is' — content at this location was not read]*"
PAGE = f"The calcite band sits at 1086 cm-1 in every sample. The case is {MARK} and the aragonite band follows at 1085 cm-1 here."  # fmt: skip
BACKUP = "The calcite band sits at 1086 cm-1 in every sample. Dolomite shows its band at 1097 cm-1 instead. And the aragonite band follows at 1085 cm-1 here."  # fmt: skip
QUARANTINED = {
    "status": "quarantined",
    "pages": [1],
    "markers": 1,
    "reason": "the judge did not find every place complete",
}


def _ws(tmp_path: Path, rec: dict) -> Path:
    import pymupdf

    from agent.databank import EXTRACTION_OWNED_FIELDS, _JSONL_INDEX

    _JSONL_INDEX.clear()
    db = tmp_path / "databank"
    (db / "markdown").mkdir(parents=True)
    (db / "pdfs").mkdir()
    md = O.PAGE_SEP.join(["Front page text of the paper.", PAGE])
    (db / "markdown" / "k.md").write_text(md, encoding="utf-8")
    pdf = pymupdf.open()
    for _ in range(2):
        pdf.new_page()
    pdf.save(str(db / "pdfs" / "k.pdf"))
    full = {"paper_key": "k", "title": "K", "md_path": "databank/markdown/k.md",
            "pdf_path": "databank/pdfs/k.pdf", "extraction_status": "extracted",
            "review_status": "accepted", "ocr_loops": dict(QUARANTINED), **rec}  # fmt: skip
    (db / "papers.jsonl").write_text(json.dumps(full) + "\n")
    ext = {
        k: v
        for k, v in full.items()
        if k in EXTRACTION_OWNED_FIELDS or k == "paper_key"
    }
    (db / "extraction.jsonl").write_text(json.dumps(ext) + "\n")
    return tmp_path


def _fx(ws: Path):
    from agent.effects.local import LocalEffects

    return LocalEffects(str(ws))


def _rec(ws: Path) -> dict:
    from agent.databank import _JSONL_INDEX, read_databank

    _JSONL_INDEX.clear()
    return asyncio.run(read_databank(_fx(ws)))["k"]


def _md(ws: Path) -> str:
    return (ws / "databank" / "markdown" / "k.md").read_text(encoding="utf-8")


def _rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def claude(monkeypatch):
    """`claude -p` faked: `answers[purpose]` is the reply text, or a callable (kw -> text); a missing
    purpose is a failed run. Every call's kwargs are kept in `calls`."""
    from agent.actions import cloud_escalation as ce

    state = {"answers": {}, "calls": []}

    async def escalate_agent(effects, prompt, **kw):
        state["calls"].append(kw)
        ans = state["answers"].get(kw["purpose"])
        if ans is None:
            return ce.Escalation(ok=False, error="no such model here")
        return ce.Escalation(ok=True, text=ans(kw) if callable(ans) else ans)

    def reader_cli(boss=""):
        return "claude", f"model-of-{boss or 'reader'}", "high"

    monkeypatch.setattr(ce, "escalate_agent", escalate_agent)
    monkeypatch.setattr(ce, "reader_cli", reader_cli)
    return state


def _judge(verdict: str):
    def answer(kw):
        n = (Path(kw["working_dir"]) / "repair.md").read_text().count("## Place ")
        return json.dumps({"places": [{"place": i + 1, "verdict": verdict, "loop_kind": "real_loop",
                                       "note": f"judged {verdict}"} for i in range(n)]})  # fmt: skip

    return answer


RESTORED = json.dumps({"places": [{"place": 1, "kind": "prose", "text": "Dolomite shows its band at 1097 cm-1 instead.",
                                   "trim_before": "The case is", "trim_after": "", "confident": True,
                                   "note": "the lost sentence"}]})  # fmt: skip


# ── restore ───────────────────────────────────────────────────────────────


def test_restore_releases_a_document_the_judge_finds_complete(tmp_path, claude):
    prior = {"page": 2, "verdict": "incomplete", "note": "the dolomite sentence is missing"}  # fmt: skip
    ws = _ws(tmp_path, {"ocr_loops": {**QUARANTINED, "repairs": [prior]}})
    claude["answers"] = {
        Q.RESTORE_PURPOSE: RESTORED,
        M.JUDGE_PURPOSE: _judge("complete"),
    }
    res = asyncio.run(Q.restore_one(_fx(ws), "k", _rec(ws), apply=True))
    assert res["outcome"] == "judged complete" and res["booked"] == "released"
    md = _md(ws)
    assert "Dolomite shows its band at 1097 cm-1 instead." in md
    assert MARK not in md and "The case is" not in md, "the loop's first repeat trimmed"
    st = _rec(ws)["ocr_loops"]
    assert st["status"] == "released" and not O.held(_rec(ws))
    assert st["restoration"]["by"] == "model-of-boss-opus"
    assert st["restoration"]["judged_by"] == "model-of-boss-sonnet-reader"
    assert st["repairs"][0]["verdict"] == "complete"
    (backup,) = (ws / "databank" / "_ocr_loop_repair").glob("*/k.md")
    assert MARK in backup.read_text(), "the original is kept"
    # Opus restores, the lane's Sonnet judge rules: the scripts' boss, caps and briefs
    restorer, judge = claude["calls"]
    assert restorer["boss"] == ROLE_DEFAULTS["ocr_restore"]["model"] == "boss-opus"
    assert restorer["daily_cap"] == 150 and restorer["max_turns"] == 15 + 3
    assert (
        judge["daily_cap"] == knob("OUROBOROS_OCR_LOOP_JUDGE_DAILY_CAP")
        and "boss" not in judge
    )
    stage = ws / ".agent" / "ocr_loop_restore" / "k"
    assert (stage / "BRIEF.md").read_text() == Q.RESTORE_BRIEF
    assert (stage / "JUDGE.md").read_text() == O.JUDGE_BRIEF
    assert (stage / "page_2.png").read_bytes().startswith(b"\x89PNG")
    places = (stage / "places.md").read_text()
    assert (
        "the dolomite sentence is missing" in places
    ), "the earlier rejection is shown"
    (row,) = _rows(ws / ".agent" / "ocr_loop_restore" / "results.jsonl")
    assert row["booked"] == "released" and row["verdicts"] == ["complete"]


def test_restore_keeps_a_rejected_attempt_on_the_record(tmp_path, claude):
    ws = _ws(tmp_path, {})
    claude["answers"] = {
        Q.RESTORE_PURPOSE: RESTORED,
        M.JUDGE_PURPOSE: _judge("incomplete"),
    }
    res = asyncio.run(Q.restore_one(_fx(ws), "k", _rec(ws), apply=True))
    assert res["outcome"] == "judge rejected" and res["booked"] == "still quarantined"
    assert MARK in _md(ws), "the markdown is untouched"
    st = _rec(ws)["ocr_loops"]
    assert st["status"] == "quarantined" and O.held(_rec(ws))
    attempt = st["restore_attempt"]
    assert attempt["by"] == "model-of-boss-opus"
    assert attempt["judge"][0]["verdict"] == "incomplete"
    assert Q._prior_notes(st) == {2: ["judged incomplete"]}, "the next pass sees it"


def test_restore_without_apply_books_nothing(tmp_path, claude):
    ws = _ws(tmp_path, {})
    claude["answers"] = {
        Q.RESTORE_PURPOSE: RESTORED,
        M.JUDGE_PURPOSE: _judge("complete"),
    }
    res = asyncio.run(Q.restore_one(_fx(ws), "k", _rec(ws), apply=False))
    assert res["outcome"] == "judged complete" and "booked" not in res
    assert MARK in _md(ws) and _rec(ws)["ocr_loops"] == QUARANTINED
    assert len(claude["calls"]) == 2, "the models still run (the cost is spent)"


def test_restore_stops_where_opus_is_not_confident(tmp_path, claude):
    ws = _ws(tmp_path, {})
    unsure = json.loads(RESTORED)
    unsure["places"][0].update(confident=False, text="", note="illegible")
    claude["answers"] = {Q.RESTORE_PURPOSE: json.dumps(unsure)}
    res = asyncio.run(Q.restore_one(_fx(ws), "k", _rec(ws), apply=True))
    assert res == {"key": "k", "outcome": "not confident", "notes": ["illegible"]}
    assert len(claude["calls"]) == 1, "no judge"
    assert _rec(ws)["ocr_loops"] == QUARANTINED


@pytest.mark.parametrize("kind", ["prose", "page"])
def test_a_restoration_that_loops_is_never_put_before_the_judge(tmp_path, claude, kind):
    """A restored place, or a page written whole, that itself loops is refused
    before the judge sees it, and the markdown is untouched."""
    ws = _ws(tmp_path, {})
    looping = json.loads(RESTORED)
    looping["places"][0].update(kind=kind, text="the band at 1097 cm-1 is " * 40)
    claude["answers"] = {
        Q.RESTORE_PURPOSE: json.dumps(looping),
        M.JUDGE_PURPOSE: _judge("complete"),
    }
    res = asyncio.run(Q.restore_one(_fx(ws), "k", _rec(ws), apply=True))
    assert res["skip"].startswith("page 2:")
    assert len(claude["calls"]) == 1, "no judge"
    assert MARK in _md(ws) and _rec(ws)["ocr_loops"] == QUARANTINED


def test_restore_keeps_an_unparsed_reply(tmp_path, claude):
    ws = _ws(tmp_path, {})
    claude["answers"] = {Q.RESTORE_PURPOSE: "I could not read the page."}
    res = asyncio.run(Q.restore_one(_fx(ws), "k", _rec(ws), apply=True))
    assert "did not parse" in res["skip"]
    reply = ws / ".agent" / "ocr_loop_restore" / "k" / "reply.txt"
    assert reply.read_text() == "I could not read the page."


def test_a_page_written_whole_keeps_its_figure_tags():
    old = 'Text <div align="center"><img src="images/fig_1.jpg" /></div> more'
    assert Q._keep_images(old, "New page.") == (
        '<div align="center"><img src="images/fig_1.jpg" /></div>\n\nNew page.'
    )
    assert Q._keep_images(old, 'New <img src="images/fig_1.jpg" />') == (
        'New <img src="images/fig_1.jpg" />'
    )


# ── arbitrate ─────────────────────────────────────────────────────────────


def _judged_stage(ws: Path) -> None:
    """The lane's judged read of page 2 and its page image, as the quarantining repair left them."""
    stage = ws / M.STAGE_DIR / "k"
    stage.mkdir(parents=True)
    (stage / "backup_2.md").write_text(BACKUP, encoding="utf-8")
    (stage / "page_2.png").write_bytes(b"\x89PNG judged page")


def _rejected() -> dict:
    """The lane's judgement of its one place: rejected on one digit."""
    inserted = O.splice(PAGE, BACKUP, O.furniture_lines({1: BACKUP})).inserted
    rep = {"page": 2, "mode": "prose", "inserted_chars": len(inserted),
           "verdict": "wrong", "note": "1097 should read 1098"}  # fmt: skip
    return {"ocr_loops": {**QUARANTINED, "repairs": [rep]}}


def _arbiter(edits: list[dict], fixable: bool = True) -> str:
    return json.dumps({"places": [{"place": 1, "reviewer": "correct", "edits": edits,
                                   "fixable": fixable, "note": "one digit"}]})  # fmt: skip


def test_arbitrate_releases_a_near_miss_fixed_by_small_edits(tmp_path, claude):
    ws = _ws(tmp_path, _rejected())
    _judged_stage(ws)
    claude["answers"] = {Q.ARBITER_PURPOSE: _arbiter([{"old": "1097", "new": "1098"}])}
    res = asyncio.run(Q.arbitrate_one(_fx(ws), "k", _rec(ws), apply=True))
    assert (res["places"], res["fixed"], res["booked"]) == (1, 1, "released")
    md = _md(ws)
    assert "Dolomite shows its band at 1098 cm-1" in md and MARK not in md
    st = _rec(ws)["ocr_loops"]
    assert st["status"] == "released"
    assert st["repairs"][0]["verdict"] == "complete"
    assert st["repairs"][0]["arbitrated_from"] == "wrong"
    assert st["arbitration"]["by"] == "model-of-boss-opus"
    assert st["arbitration"]["places"][0]["edits"] == [{"old": "1097", "new": "1098"}]
    (call,) = claude["calls"]
    assert call["boss"] == "boss-opus" and call["daily_cap"] == 60
    stage = ws / ".agent" / "ocr_loop_arbiter" / "k"
    assert (stage / "BRIEF.md").read_text() == Q.ARBITER_BRIEF
    assert (stage / "page_2.png").read_bytes() == b"\x89PNG judged page"
    places = (stage / "places.md").read_text()
    assert (
        '"wrong"' in places and "1097 should read 1098" in places
    ), "the judge's verdict and note"
    (row,) = _rows(ws / ".agent" / "ocr_loop_arbiter" / "results.jsonl")
    assert row["opus_on_sonnet"] == "correct" and row["edits_applied"] is True


def test_arbitrate_refuses_an_edit_that_is_not_found_exactly_once(tmp_path, claude):
    ws = _ws(tmp_path, _rejected())
    _judged_stage(ws)
    claude["answers"] = {
        Q.ARBITER_PURPOSE: _arbiter([{"old": "no such text", "new": "x"}])
    }
    res = asyncio.run(Q.arbitrate_one(_fx(ws), "k", _rec(ws), apply=True))
    assert (res["fixed"], res["booked"]) == (0, "still quarantined")
    assert res["rows"][0]["edits_applied"] is False
    assert MARK in _md(ws)
    st = _rec(ws)["ocr_loops"]
    assert st["status"] == "quarantined" and st["arbitration"]["places"][0]["fixable"]


def test_arbitrate_skips_a_document_whose_places_changed(tmp_path, claude):
    ws = _ws(tmp_path, {})
    _judged_stage(ws)
    res = asyncio.run(Q.arbitrate_one(_fx(ws), "k", _rec(ws), apply=True))
    assert res == {"key": "k", "skip": "1 places now vs 0 judged"}
    assert claude["calls"] == []


# ── denial check ──────────────────────────────────────────────────────────


def _denied(tmp_path: Path, rec: dict | None = None) -> Path:
    ws = _ws(
        tmp_path,
        {"review_status": "denied", "deny_category": "corpus_fit", **(rec or {})},
    )
    (ws / ".agent").mkdir(exist_ok=True)
    (ws / ".agent" / "mission.json").write_text(json.dumps({"objective": "spectra"}))
    (ws / ".agent" / "charters.yaml").write_text("charters: []\n")
    return ws


def _verdict(v: str) -> str:
    return json.dumps({"verdict": v, "damage_relevant": False,
                       "reasons_checked": ["no spectra"], "note": f"{v} denial"})  # fmt: skip


def test_a_strong_denial_becomes_known_damage_and_leaves_the_hold(tmp_path, claude):
    ws = _denied(tmp_path)
    claude["answers"] = {Q.DENIAL_PURPOSE: _verdict("strong")}
    res = asyncio.run(Q.denial_check_one(_fx(ws), "k", _rec(ws), "spectra", True))
    assert res["verdict"] == "strong" and res["booked"] == O.KNOWN_DAMAGE
    rec = _rec(ws)
    st = rec["ocr_loops"]
    assert st["status"] == O.KNOWN_DAMAGE == "known_damage"
    assert st["denial_check"]["verdict"] == "strong"
    assert st["denial_check"]["by"] == "model-of-boss-sonnet-reader"
    assert st["reason"] == QUARANTINED["reason"], "the quarantine's record is kept"
    # the readers: out of the hold and never taken by the lane
    assert not O.held(rec)
    assert M.select({"k": rec}, set()) == ""
    assert rec["review_status"] == "denied", "with the rest of the denied papers"
    (call,) = claude["calls"]
    assert call["daily_cap"] == 120 and call["max_turns"] == 25 and "boss" not in call
    stage = ws / ".agent" / "denial_check" / "k"
    assert (stage / "BRIEF.md").read_text() == Q.DENIAL_BRIEF
    assert json.loads((stage / "damage.json").read_text())["marked_pages_1based"] == [2]
    assert json.loads((stage / "review.json").read_text())["deny_category"] == (
        "corpus_fit"
    )
    (row,) = _rows(ws / ".agent" / "denial_check" / "results.jsonl")
    assert row["verdict"] == "strong" and "booked" not in row


def test_a_weak_denial_stays_quarantined_with_the_check_recorded(tmp_path, claude):
    ws = _denied(tmp_path)
    claude["answers"] = {Q.DENIAL_PURPOSE: _verdict("weak")}
    res = asyncio.run(Q.denial_check_one(_fx(ws), "k", _rec(ws), "spectra", True))
    assert res["booked"] == "quarantined"
    st = _rec(ws)["ocr_loops"]
    assert st["status"] == "quarantined" and st["denial_check"]["verdict"] == "weak"


def test_a_denial_check_reply_that_does_not_parse_books_nothing(tmp_path, claude):
    ws = _denied(tmp_path)
    claude["answers"] = {Q.DENIAL_PURPOSE: '{"verdict": "maybe"}'}
    res = asyncio.run(Q.denial_check_one(_fx(ws), "k", _rec(ws), "spectra", True))
    assert res == {"key": "k", "skip": "reply did not parse (reply.txt kept)"}
    assert _rec(ws)["ocr_loops"] == QUARANTINED


def test_the_denial_check_tool_takes_only_denied_quarantined_papers(
    tmp_path, claude, capsys
):
    ws = _denied(tmp_path)
    claude["answers"] = {Q.DENIAL_PURPOSE: _verdict("strong")}
    assert asyncio.run(F.cmd_denial_check(str(ws), [], apply=False)) == 0
    out = capsys.readouterr().out
    assert "1 denied quarantined paper(s)" in out and '"verdict": "strong"' in out
    assert _rec(ws)["ocr_loops"] == QUARANTINED, "a dry run books nothing"
    assert not Q.denial_check_candidate({**_rec(ws), "review_status": "accepted"})
    assert not Q.denial_check_candidate({"review_status": "denied"})


def test_a_denial_check_without_spend_calls_nobody(tmp_path, claude, capsys):
    """tools/spend.py: without --spend the command says what it would call and
    stops; --apply still means only "book the results"."""
    ws = _denied(tmp_path)
    assert F.main(["denial-check", "--root", str(ws), "--apply"]) == 0
    out = capsys.readouterr().out
    assert "would call the Sonnet reader (denial_check): 1 call(s)" in out
    assert claude["calls"] == []
    assert _rec(ws)["ocr_loops"] == QUARANTINED, "nothing booked"


def test_the_restore_tool_skips_a_document_not_quarantined(tmp_path, claude, capsys):
    ws = _ws(tmp_path, {"ocr_loops": {"status": "held", "pages": [1], "markers": 1}})
    assert asyncio.run(F.cmd_restore(str(ws), ["k"], apply=True)) == 0
    assert '"skip": "not quarantined"' in capsys.readouterr().out
    assert claude["calls"] == []


# ── the command line ──────────────────────────────────────────────────────


def test_the_new_commands_parse_with_dry_run_defaults():
    a = F.parse_args(["restore", "--keys", "a", "b"])
    assert (a.command, a.key, a.apply, a.root) == (
        "restore",
        ["a", "b"],
        False,
        F.CORPUS,
    )
    a = F.parse_args(["arbitrate", "--spots", "s.json", "--root", "/c", "--apply"])
    assert (a.spots, a.root, a.apply) == ("s.json", "/c", True)
    a = F.parse_args(["denial-check"])
    assert (a.key, a.apply) == ([], False)
    a = F.parse_args(["denial-check", "--key", "k1", "--apply"])
    assert (a.key, a.apply) == (["k1"], True)
    with pytest.raises(SystemExit):
        F.parse_args(["restore"])  # the keys are required
    with pytest.raises(SystemExit):
        F.parse_args(["arbitrate"])  # so is the spots file


def test_the_lane_commands_parse_as_before():
    a = F.parse_args(["repair", "--group", "packed", "--limit", "3", "--apply"])
    assert (a.command, a.group, a.limit, a.apply, a.no_judge) == (
        "repair",
        "packed",
        3,
        True,
        False,
    )
    a = F.parse_args(["--root", "/c", "--apply", "mark"])
    assert (a.command, a.root, a.apply) == (
        "mark",
        "/c",
        True,
    ), "flags before the command"
    a = F.parse_args(["status"])
    assert (a.root, a.group, a.key, a.reason) == (F.CORPUS, "unreviewed", [], "")
