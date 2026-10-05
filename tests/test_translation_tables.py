"""Translated tables must arrive whole (2026-10-05).

Audit: 43 of 531 translated papers had fewer table rows than their source --
84 % of the lost rows were a chunk's output cut off mid-table (the drain never
read the server's `truncated` flag), two papers dropped a whole table, none was
a superfluous row pruned. The drain now refuses to bank a cut-off output or a
broken table, and the re-bank can patch exactly the units whose tables broke.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from agent.actions.translation_actions import (
    _TRANSLATE_CLAIMS,
    _TRANSLATE_DEFERRED,
    _load_failures,
    _parts_path,
    _span_problem,
    action_translate_drain_batch,
    chunk_markdown,
    table_problem,
)
from agent.effects.mock import MockEffects
from agent.models import FlowMeta, StepInput
from agent.translation_rebank import plan_rebank, tables_only, units_from_translation


def _table(*rows) -> str:
    return "<table>" + "".join(f"<tr><td>{r}</td></tr>" for r in rows) + "</table>"


def test_table_problem_names_each_defect():
    t = _table(1, 2, 3)
    assert table_problem(t, t) == ""
    assert table_problem(t, _table(1, 2)) == "table rows 2 != source 3"
    assert table_problem(t, "<table><tr><td>1</td></tr><tr><td") == (
        "table cut off (unclosed <table>)"
    )
    assert table_problem(t + _table(4), _table(1, 2, 3, 4)) == "tables 1 != source 2"
    assert table_problem("prose 12", "prose 12") == ""
    # a source whose own markup is broken is held to counts only
    assert table_problem("<table><tr><td>1", "<table><tr><td>1</td></tr>") == ""


def test_the_span_check_includes_tables():
    t = _table("1.5", "2.5", "3.5")
    assert _span_problem(t, _table("1.5", "2.5")) == "table rows 2 != source 3"


# ── the drain ───────────────────────────────────────────────────────────


def _rec() -> dict:
    return {
        "paper_key": "p1",
        "extraction_status": "extract_lingual",
        "md_path": "databank/markdown/p1.md",
        "review_status": "accepted",
        "language": "de",
    }


class _Cutting(MockEffects):
    """Echoes the span, but a span with a table comes back cut off mid-row
    (`truncated` set) unless the budget is at least `room`; `drop_row` instead
    returns the table one row short and NOT truncated."""

    def __init__(self, *a, room: int = 10**9, drop_row: bool = False, **k):
        super().__init__(*a, **k)
        self.room, self.drop_row, self.budgets = room, drop_row, []

    async def run_inference(self, prompt, config=None, **k):  # noqa: D102
        span = prompt.rsplit("):\n\n", 1)[-1].strip()
        budget = int((config or {}).get("max_tokens") or 0)
        self.budgets.append(budget)

        class _R:
            error = None
            text = span
            truncated = False

        if "<table" in span and self.drop_row:
            _R.text = span.replace("<tr><td>row 2.5</td></tr>", "", 1)
        elif "<table" in span and budget < self.room:
            _R.text = span[: span.index("<tr>") + 12]
            _R.truncated = True
        return _R()


def _src() -> str:
    prose = " ".join(f"measured value {i}.{i} at {i * 10} K" for i in range(60))
    return prose + "\n\n" + _table("row 1.5", "row 2.5", "row 3.5")


def _si(fx) -> StepInput:
    return StepInput(
        context={},
        params={},
        inputs={},
        meta=FlowMeta(flow_name="translate_drain", step_id="drain"),
        effects=fx,
    )


@pytest.fixture(autouse=True)
def _clean_claims():
    _TRANSLATE_CLAIMS.clear()
    _TRANSLATE_DEFERRED.clear()
    yield
    _TRANSLATE_CLAIMS.clear()
    _TRANSLATE_DEFERRED.clear()


def _fx(cls_kw: dict) -> _Cutting:
    return _Cutting(
        files={
            "databank/papers.jsonl": json.dumps(_rec()) + "\n",
            "databank/markdown/p1.md": _src(),
        },
        **cls_kw,
    )


@pytest.mark.asyncio
async def test_a_truncated_chunk_is_retried_with_the_whole_room():
    fx = _fx({"room": 0})  # sized at first, cut off: the retry has room
    fx.room = None  # set after the first call below
    first: list[int] = []

    orig = fx.run_inference

    async def _ri(prompt, config=None, **k):
        if fx.room is None:
            fx.room = 2 * int((config or {}).get("max_tokens") or 0)
        first.append(int((config or {}).get("max_tokens") or 0))
        return await orig(prompt, config, **k)

    fx.run_inference = _ri  # type: ignore[method-assign]
    await action_translate_drain_batch(_si(fx))
    assert first[1] > first[0]  # the retry asked for the window's room
    # the retry came back whole, so the paper assembled (and its bank cleared)
    en = fx.written_files.get("databank/markdown/p1.en.md", "")
    assert "row 3.5" in en and table_problem(_src(), en) == ""


@pytest.mark.asyncio
async def test_a_chunk_that_stays_cut_off_is_a_failure_not_a_part():
    fx = _fx({})  # never enough room
    fx.room = 10**9 * 4
    await action_translate_drain_batch(_si(fx))
    n = len(chunk_markdown(_src()))
    failures = await _load_failures(fx, "p1", n, len(_src()), 0)
    assert any("truncated" in r for rs in failures.values() for r in rs)
    for line in fx.written_files.get(_parts_path("p1"), "").splitlines():
        d = json.loads(line)
        assert not (d.get("text") and "<table" in d["text"]), "a cut table was banked"


@pytest.mark.asyncio
async def test_a_table_short_a_row_is_a_failure_not_a_part():
    fx = _fx({"drop_row": True})
    await action_translate_drain_batch(_si(fx))
    n = len(chunk_markdown(_src()))
    failures = await _load_failures(fx, "p1", n, len(_src()), 0)
    assert any("table rows" in r for rs in failures.values() for r in rs)


# ── the re-bank audit ───────────────────────────────────────────────────


def test_a_same_source_rebank_patches_only_the_broken_table():
    from agent.translation_rebank import PAGE_SEP

    pages = [f"Seite {i} misst {i}.{i}1 und {i}.{i}2 Kelvin." for i in range(4)]
    pages[2] += "\n\n" + _table("2.21", "2.22", "2.23")
    src = PAGE_SEP.join(pages)
    en_pages = [p.replace("Seite", "Page").replace("misst", "measures") for p in pages]
    en_pages[2] = en_pages[2].replace("<tr><td>2.23</td></tr>", "")
    units, stats = units_from_translation(
        src, PAGE_SEP.join(en_pages), judge=tables_only
    )
    assert stats["trusted"] == stats["units"] - 1
    res = plan_rebank(src, src, units)
    assert res["dirty_chunks"] == 1 and res["changed_pages"] == []


def _tool():
    path = Path(__file__).resolve().parents[1] / "tools" / "translation_rebank.py"
    spec = importlib.util.spec_from_file_location("translation_rebank_tool", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_bank_audit_drops_only_broken_banked_chunks(tmp_path):
    tool = _tool()
    src = _src()
    chunks = chunk_markdown(src)
    (tmp_path / "databank" / "markdown").mkdir(parents=True)
    (tmp_path / "databank" / "translations").mkdir(parents=True)
    (tmp_path / "databank" / "markdown" / "p1.md").write_text(src)
    rows = []
    for i, c in enumerate(chunks):
        text = c.replace("<tr><td>row 2.5</td></tr>", "") if "<table" in c else c
        rows.append(
            {
                "idx": i,
                "n": len(chunks),
                "src_len": len(src),
                "attempt": 0,
                "text": text,
            }
        )
    bank = tmp_path / "databank" / "translations" / "p1.parts.jsonl"
    bank.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    res = tool.audit_bank_tables(tmp_path, "p1", {"translate_epoch": 0}, dry_run=False)
    broken = [i for i, c in enumerate(chunks) if "<table" in c]
    assert sorted(res["dropped"]) == broken
    kept = [json.loads(x)["idx"] for x in bank.read_text().splitlines() if x.strip()]
    assert sorted(kept) == [i for i in range(len(chunks)) if i not in broken]
    assert list((tmp_path / "databank" / "translations" / "_rebank_backup").iterdir())
