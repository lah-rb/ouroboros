"""agent/actions/oversize_cut.py: oversize stage B's fallback -- a document still over the local seat after OCR
is cut by a read-only Sonnet reader and the shared apply (operator, 2026-10-12)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from agent.actions import oversize_cut as oc
from agent.actions.cloud_escalation import Escalation

from agent import chapter_cut as cc
from agent.actions import curate_doc as cd


def _doc() -> str:
    parts = []
    for n in range(1, 5):
        img = f'<img src="../figures/k/fig_{n:02d}.png">\n' if n in (2, 3) else ""
        table = (
            "<table><tr><td>Sample</td><td>SiO2</td></tr><tr><td>A1</td><td>51.2</td></tr></table>\n"
            if n == 3
            else ""
        )
        parts.append(
            f"# Chapter {n}\n"
            + f"Raman bands of chapter {n} calcite. " * 600
            + f"\n{img}{table}"
        )
    return "\n".join(parts)


def _units() -> list[dict]:
    return cc.split_units(_doc())


# ── the plan ──────────────────────────────────────────────────────────


def test_the_readers_inputs_are_staged_in_the_workspace(tmp_path):
    rel, units, tables = oc.stage_inputs(tmp_path, "k", _doc(), md_rel="databank/markdown/k.md", title="Raman",
                                         lang="fr", charters="CHARTER raman", target=245_850)  # fmt: skip
    assert (
        rel == ".agent/oversize_cut/k/brief.md" and len(units) == 4 and len(tables) == 1
    )
    brief = (tmp_path / rel).read_text()
    for s in ('"Raman" (fr;', "`databank/markdown/k.md`", "`.agent/oversize_cut/k/units.tsv`", "CHARTER raman",
              "245,850 tokens"):  # fmt: skip
        assert s in brief, s
    tsv = (tmp_path / ".agent/oversize_cut/k/units.tsv").read_text().splitlines()
    assert tsv[0].startswith("unit\t") and len(tsv) == 5
    assert (
        json.loads((tmp_path / ".agent/oversize_cut/k/tables.jsonl").read_text())[
            "unit"
        ]
        == 3
    )


def test_a_plan_covers_every_unit_and_keeps_only_valid_dataset_tables():
    units, tables = _units(), cc.list_tables(_doc(), _units())
    tid = tables[0]["id"]
    reply = "Plan:\n" + json.dumps({
        "verdict": "cut", "confidence": "high", "what_it_is": "a thesis", "dataset_tables": [tid, "nope"],
        "units": [{"unit": 1, "keep": False}, {"unit": 2, "keep": "true"}, {"unit": 3, "keep": True},
                  {"unit": 4, "keep": "dataset"}, {"unit": 9, "keep": True}]})  # fmt: skip
    plan, why = oc.parse_plan(reply, units, tables)
    assert not why and [u["keep"] for u in plan["units"]] == [
        False,
        True,
        True,
        "dataset",
    ]
    assert plan["dataset_tables"] == [
        tid
    ]  # the table sits in kept unit 3; the unknown id is dropped
    # a dataset table outside the kept text is dropped, not the plan
    reply2 = json.dumps({"verdict": "cut", "dataset_tables": [tid],
                         "units": [{"unit": n, "keep": n == 2} for n in range(1, 5)]})  # fmt: skip
    assert oc.parse_plan(reply2, units, tables)[0]["dataset_tables"] == []


def test_unjudged_units_are_kept_up_to_a_tenth_and_a_bare_plan_is_invalid():
    units = [{"unit": n} for n in range(1, 21)]
    nothing = json.dumps({"verdict": "cut", "units": [{"unit": n, "keep": n == 1 and "dataset"}
                                                      for n in range(1, 21)]})  # fmt: skip
    assert (
        oc.parse_plan(nothing, units, [])[0] is None
    )  # it keeps nothing as text (dataset only)
    two_missing = json.dumps(
        {"verdict": "cut", "units": [{"unit": n, "keep": n == 1} for n in range(1, 19)]}
    )
    plan, _ = oc.parse_plan(two_missing, units, [])
    assert [u["keep"] for u in plan["units"]][-2:] == [
        True,
        True,
    ]  # never cut what was not judged
    three = json.dumps(
        {"verdict": "cut", "units": [{"unit": n, "keep": True} for n in range(1, 18)]}
    )
    assert oc.parse_plan(three, units, [])[0] is None
    assert oc.parse_plan("no plan here", units, [])[0] is None
    assert oc.parse_plan(json.dumps({"verdict": "maybe"}), units, [])[0] is None
    assert (
        oc.parse_plan(json.dumps({"verdict": "deny", "confidence": "high"}), units, [])[
            0
        ]["verdict"]
        == "deny"
    )


def test_only_undecided_uncut_untranslated_documents_are_eligible():
    base = {"extraction_status": "extracted"}
    assert oc.eligible("k", base)
    assert oc.eligible("k", {"extraction_status": "curate_oversize"})
    assert not oc.eligible("k", {**base, "review_status": "denied"})
    assert not oc.eligible("k", {**base, "chapter_cut": {"at": "x"}})
    assert not oc.eligible("k", {**base, "translated": True})
    # its OCR loops wait for a re-read: a cut would freeze the text the
    # OCR-loop lane is about to replace
    assert not oc.eligible("k", {**base, "ocr_loops": {"status": "held"}})
    assert not oc.eligible("k__supp01", base)
    assert not oc.eligible("k", {"extraction_status": "extract_failed"})
    assert not oc.eligible(
        "k", {**base, "oversize_cut": {"attempts": 2, "outcome": "invalid"}}
    )
    assert oc.eligible(
        "k", {**base, "oversize_cut": {"attempts": 1, "outcome": "invalid"}}
    )
    # a doubtful deny gets its second look
    assert oc.eligible(
        "k", {**base, "oversize_cut": {"attempts": 1, "outcome": "deny_unconfirmed"}}
    )


# ── the lane, on a real workspace ─────────────────────────────────────


def _workspace(tmp_path: Path, rec: dict | None = None) -> None:
    db = tmp_path / "databank"
    (db / "markdown").mkdir(parents=True)
    (db / "markdown" / "k.md").write_text(_doc())
    figs = db / "figures" / "k"
    figs.mkdir(parents=True)
    for n in (2, 3):
        (figs / f"fig_{n:02d}.png").write_bytes(b"png")
    from tests.conftest import MINIMAL_CHARTERS

    (tmp_path / ".agent").mkdir()
    (tmp_path / ".agent" / "charters.yaml").write_text(MINIMAL_CHARTERS)
    (db / "papers.jsonl").write_text(json.dumps({"paper_key": "k", "title": "Raman of calcite",
                                                 "md_path": "databank/markdown/k.md", **(rec or {})}) + "\n")  # fmt: skip
    (db / "extraction.jsonl").write_text(json.dumps({"paper_key": "k", "extraction_status": "extracted",
                                                     "md_path": "databank/markdown/k.md", "figure_count": 2}) + "\n")  # fmt: skip


@pytest.fixture
def lane(tmp_path, monkeypatch):
    """A workspace whose one document is over a (shrunken) local seat; `replies` scripts the boss model."""
    _workspace(tmp_path)
    replies: list = []
    calls: list[str] = []

    async def escalate_agent(effects, prompt, *, purpose, daily_cap, working_dir, **kw):
        calls.append((prompt, working_dir))
        r = replies.pop(0)
        return r if isinstance(r, Escalation) else Escalation(ok=True, text=r)

    async def sizes(effects, key, rec):
        n = len(_doc())
        return n, n

    import agent.actions.cloud_escalation as ce

    monkeypatch.setattr(ce, "escalate_agent", escalate_agent)
    monkeypatch.setattr(cd, "cached_doc_sizes", sizes)
    monkeypatch.setattr(cd, "largest_seat_budget_chars", lambda seat: 5000)
    cd.CURATE_CLAIMS.clear()
    yield tmp_path, replies, calls
    cd.CURATE_CLAIMS.clear()


def _run(tmp_path):
    from agent.effects.local import LocalEffects
    from agent.models import FlowMeta, StepInput

    fx = LocalEffects(str(tmp_path))
    si = StepInput(context={}, params={}, inputs={"working_directory": str(tmp_path)},
                   meta=FlowMeta(flow_name="oversize_cut_drain", step_id="drain"), effects=fx)  # fmt: skip
    return asyncio.run(oc.action_oversize_cut_batch(si)), fx


def _bank(fx) -> dict:
    from agent.databank import read_databank

    return asyncio.run(read_databank(fx))


def test_a_document_over_the_local_seat_is_cut_with_its_verdict_booked(lane):
    tmp_path, replies, calls = lane
    replies.append(json.dumps({"verdict": "cut", "confidence": "high", "what_it_is": "a Raman thesis",
                               "units": [{"unit": 1, "keep": True}, {"unit": 2, "keep": False},
                                         {"unit": 3, "keep": True}, {"unit": 4, "keep": False}]}))  # fmt: skip
    out, fx = _run(tmp_path)
    assert out.result["outcomes"][0]["outcome"] == "cut" and "reason" not in out.result
    prompt, wd = calls[0]
    assert wd == str(tmp_path) and ".agent/oversize_cut/k/brief.md" in prompt
    assert (
        '"Raman of calcite"'
        in (tmp_path / ".agent/oversize_cut/k/brief.md").read_text()
    )
    md = (tmp_path / "databank" / "markdown" / "k.md").read_text()
    assert (
        "chapter 1 calcite" in md
        and "chapter 3 calcite" in md
        and "chapter 2 calcite" not in md
    )
    assert (tmp_path / "databank" / "markdown" / "_chapter_cut" / "k.md").exists()
    assert (
        tmp_path / "databank" / "figures" / "_chapter_cut" / "k" / "fig_02.png"
    ).exists()
    rec = _bank(fx)["k"]
    assert rec["chapter_cut"]["provenance"] == "databank/chapter_cuts/k.json"
    assert (
        rec["oversize_cut"]["outcome"] == "cut"
        and rec["oversize_cut"]["verdict"] == "cut"
    )
    assert rec["figure_count"] == 1 and not cd.CURATE_CLAIMS
    out, _ = _run(tmp_path)  # cut once: never again
    assert out.result["reason"].startswith("no undecided document")


def test_a_confident_deny_is_a_denial_and_a_doubtful_one_removes_nothing(lane):
    tmp_path, replies, _ = lane
    replies.append(
        json.dumps(
            {"verdict": "deny", "confidence": "medium", "what_it_is": "a policy report"}
        )
    )
    out, fx = _run(tmp_path)
    rec = _bank(fx)["k"]
    assert out.result["outcomes"][0]["outcome"] == "deny_unconfirmed" and not rec.get(
        "review_status"
    )
    assert rec["oversize_cut"]["attempts"] == 1
    replies.append(
        json.dumps(
            {"verdict": "deny", "confidence": "high", "what_it_is": "a policy report"}
        )
    )
    out, fx = _run(tmp_path)
    rec = _bank(fx)["k"]
    assert rec["review_status"] == "denied" and rec["deny_category"] == "corpus_fit"
    assert (
        rec["curation_method"] == "boss_oversize_cut"
        and rec["oversize_cut"]["outcome"] == "denied"
    )
    assert (
        tmp_path / "databank" / "markdown" / "k.md"
    ).read_text() == _doc()  # nothing cut


def test_a_denial_stopped_before_its_papers_row_is_finished_by_the_next_round(
    lane, monkeypatch
):
    """A stop between the denial's two rows left the reader's verdict booked
    and the paper undecided: the lane never planned it again and the curator
    saw an undecided paper over its seat (the 2026-12-13 audit). The next
    round books the papers row from the verdict, without asking the reader."""
    tmp_path, replies, calls = lane
    replies.append(json.dumps({"verdict": "deny", "confidence": "high",
                               "what_it_is": "a policy report"}))  # fmt: skip

    class Stop(Exception):
        pass

    def stop(*a, **k):
        raise Stop("stopped before the papers row")

    with monkeypatch.context() as m:
        m.setattr(oc, "append_records", stop)
        out, fx = _run(tmp_path)
    assert out.result["reason"] == "internal error (see log)"
    rec = _bank(fx)["k"]
    assert rec["oversize_cut"]["outcome"] == "denied" and not rec.get("review_status")

    out, fx = _run(tmp_path)
    assert [(o["paper_key"], o["outcome"]) for o in out.result["outcomes"]] == [
        ("k", "denied")
    ]
    rec = _bank(fx)["k"]
    assert rec["review_status"] == "denied" and rec["deny_category"] == "corpus_fit"
    assert rec["review_summary"].startswith("OVERSIZE CUT (")
    assert len(calls) == 1, "the reader was asked once"


@pytest.mark.parametrize(
    "what, kind",
    [
        ("a conference proceedings volume", "collection"),
        ("a different paper on garnets", "wrong_document"),
    ],
    ids=["collection", "another_work"],
)
def test_a_document_that_is_not_the_paper_is_routed_back_and_never_cut(
    lane, what, kind
):
    """A wrong document is an acquisition failure: when the reader finds the
    file is not the record's paper, nothing is cut, the document leaves for
    the quarantine whole and the paper goes back to acquisition."""
    from agent import identity as I

    assert kind in (I.COLLECTION, I.WRONG_DOCUMENT)
    tmp_path, replies, calls = lane
    replies.append(json.dumps({"verdict": "wrong_document", "what_it_is": what}))
    out, fx = _run(tmp_path)
    assert out.result["outcomes"][0]["outcome"] == "routed"
    rec = _bank(fx)["k"]
    assert rec["identity"]["verdict"] == kind and rec["identity"]["layer"] == 3
    assert rec["extraction_status"] == I.WRONG_DOCUMENT
    assert rec["access_status"] == "oa_unresolved"
    assert rec["identity"]["signals"]["screen"] == "oversize_cut"
    assert not (tmp_path / "databank" / "markdown" / "_chapter_cut").exists()
    assert (
        tmp_path / rec["identity"]["quarantine"] / "databank" / "markdown" / "k.md"
    ).read_text() == _doc()
    assert len(calls) == 1
    _run(tmp_path)
    assert len(calls) == 1, "a routed document is not read again"


def test_an_invalid_plan_is_an_attempt_and_two_retire_the_document(lane):
    tmp_path, replies, _ = lane
    replies += ["I would keep chapter 1.", json.dumps({"verdict": "cut", "units": []})]
    _run(tmp_path)
    out, fx = _run(tmp_path)
    assert out.result["outcomes"][0]["outcome"] == "invalid"
    assert _bank(fx)["k"]["oversize_cut"]["attempts"] == 2
    out, _ = _run(tmp_path)
    assert "reason" in out.result  # it waits for a large seat or a hand review now


def test_a_provider_limit_books_nothing_and_idles(lane):
    tmp_path, replies, _ = lane
    replies.append(Escalation(ok=False, limited=True, skipped="latched: limit"))
    out, fx = _run(tmp_path)
    assert (
        out.result["reason"].startswith("provider limit") and not out.result["outcomes"]
    )
    assert "oversize_cut" not in _bank(fx)["k"]


def test_a_plan_the_apply_refuses_is_booked_as_an_attempt_not_a_cut(lane):
    """The outcome is set to "cut" before the apply runs; a refused apply
    (here: a saved original already exists) must book "refused" and count
    the attempt, or the document is never looked at again though nothing was
    cut."""
    tmp_path, replies, _ = lane
    saved = tmp_path / "databank" / "markdown" / "_chapter_cut" / "k.md"
    saved.parent.mkdir(parents=True)
    saved.write_text("an earlier original")
    replies.append(json.dumps({"verdict": "cut", "confidence": "high", "what_it_is": "a Raman thesis",
                               "units": [{"unit": n, "keep": n == 1} for n in range(1, 5)]}))  # fmt: skip
    out, fx = _run(tmp_path)
    assert out.result["outcomes"][0]["outcome"] == "refused"
    rec = _bank(fx)["k"]
    assert (
        rec["oversize_cut"]["outcome"] == "refused"
        and rec["oversize_cut"]["attempts"] == 1
    )
    assert "chapter_cut" not in rec and saved.read_text() == "an earlier original"


def test_claimed_translated_or_small_documents_are_left_alone(lane, monkeypatch):
    tmp_path, replies, calls = lane
    cd.CURATE_CLAIMS.add("k")  # a curate lane holds it
    assert "reason" in _run(tmp_path)[0].result
    cd.CURATE_CLAIMS.clear()
    en = tmp_path / "databank" / "markdown" / "k.en.md"
    en.write_text("translated")
    assert "reason" in _run(tmp_path)[0].result
    en.unlink()
    # a translation under way: its parts bank is bound to the uncut source
    bank = tmp_path / "databank" / "translations" / "k.parts.jsonl"
    bank.parent.mkdir(parents=True)
    bank.write_text('{"i": 0}\n')
    assert "reason" in _run(tmp_path)[0].result
    bank.unlink()
    monkeypatch.setattr(
        cd, "SCRIPT_DENSE", {"k": True}
    )  # a CJK estimate; the engine says it fits

    async def engine(effects, key, rec):
        return 4000

    monkeypatch.setattr(cd, "engine_floor_chars", engine)
    assert "reason" in _run(tmp_path)[0].result
    monkeypatch.setattr(cd, "SCRIPT_DENSE", {})
    # it fits the local seat
    monkeypatch.setattr(cd, "largest_seat_budget_chars", lambda seat: 10**7)
    assert "reason" in _run(tmp_path)[0].result
    assert not calls
