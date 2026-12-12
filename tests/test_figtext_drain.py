"""figtext_drain: claimed, figure-budgeted selection + safe delegation.

Pins the drain-specific contracts: papers over the figure budget are
SKIPPED (dedicated-dispatch material, never drained mid-discovery), a
missing tool venv DECLINES instead of booking figtext_failed on papers
the tool never saw, and claims are disjoint against a concurrent
selector and released after the round.
"""

from __future__ import annotations

import pytest

from agent.actions.curation_actions import (
    _FIGTEXT_CLAIMS,
    action_figtext_drain_batch,
    release_figtext_keys,
    select_figtext_batch,
)
from agent.effects.mock import MockEffects
from agent.models import FlowMeta, StepInput


def _bank(counts: dict[str, int]) -> dict:
    return {
        k: {
            "paper_key": k,
            "extraction_status": "extracted",
            "figure_count": n,
        }
        for k, n in counts.items()
    }


def _si(effects, inputs=None) -> StepInput:
    return StepInput(
        context={},
        params={},
        inputs=inputs or {},
        meta=FlowMeta(flow_name="figtext_drain", step_id="drain"),
        effects=effects,
    )


def test_selection_packs_by_remaining_and_claims():
    bank = _bank({"a": 2, "big": 40, "b": 3, "c": 2})
    _FIGTEXT_CLAIMS.clear()
    try:
        # Fewest-remaining first: a(2)+c(2) pack; b(3) would break 6.
        first = select_figtext_batch(bank, 6)
        assert first == ["a", "c"]
        second = select_figtext_batch(bank, 6)
        assert second == ["b"]
        # 'big' is NO LONGER skipped forever: taken alone, the tool's
        # --max-figures pool caps the round.
        third = select_figtext_batch(bank, 6)
        assert third == ["big"]
        release_figtext_keys(first + second + third)
    finally:
        _FIGTEXT_CLAIMS.clear()


def test_selection_prefers_in_progress_papers():
    bank = _bank({"fresh": 3, "started": 40})
    bank["started"]["figtext_progress"] = "36/40"  # 4 remaining
    _FIGTEXT_CLAIMS.clear()
    try:
        # In-progress finishes first even though 'fresh' has fewer total.
        assert select_figtext_batch(bank, 6) == ["started"]
    finally:
        _FIGTEXT_CLAIMS.clear()


def test_selection_respects_figtext_status():
    bank = _bank({"done": 2, "todo": 2})
    bank["done"]["figtext_status"] = "figtext_done"
    _FIGTEXT_CLAIMS.clear()
    try:
        assert select_figtext_batch(bank, 6) == ["todo"]
    finally:
        _FIGTEXT_CLAIMS.clear()


@pytest.mark.asyncio
async def test_drain_declines_when_disabled(monkeypatch):
    monkeypatch.setenv("OUROBOROS_FIGTEXT_FIGS", "0")
    out = await action_figtext_drain_batch(_si(MockEffects()))
    assert out.result["reason"] == "disabled"
    assert out.context_updates["figtext_summary"]["attempted_papers"] == 0


@pytest.mark.asyncio
async def test_drain_declines_without_tool_venv(monkeypatch, tmp_path):
    """A missing interpreter must DECLINE — never book figtext_failed."""
    import agent.actions.curation_actions as ca

    monkeypatch.setattr(ca, "_repo_root", lambda: str(tmp_path))
    fx = MockEffects()
    out = await action_figtext_drain_batch(_si(fx))
    assert out.result["reason"] == "fig_review venv missing"
    # No databank writes of any kind happened.
    assert not fx.calls_to("write_file")
    assert not fx.calls_to("append_file")


def _stub_fig_tool(monkeypatch, root) -> None:
    """Point the drain's tool preflight at a stand-in interpreter under `root`,
    so a test runs the same whether or not the gitignored
    tools/fig_review/.venv exists in this checkout."""
    import agent.actions.curation_actions as ca

    tool = root / ca._FIG_TOOL_PY
    tool.parent.mkdir(parents=True)
    tool.write_text("")
    monkeypatch.setattr(ca, "_repo_root", lambda: str(root))


@pytest.mark.asyncio
async def test_drain_delegates_and_releases_claims(monkeypatch, tmp_path):
    """The drain selects, delegates to fig_review_batch, and releases its
    claims even when the inner action fails."""
    import json

    import agent.actions.curation_actions as ca

    _stub_fig_tool(monkeypatch, tmp_path)

    bank_lines = "\n".join(
        json.dumps(
            {
                "paper_key": k,
                "extraction_status": "extracted",
                "figure_count": 2,
                "access_status": "oa_pdf",
            }
        )
        for k in ("p1", "p2")
    )
    fx = MockEffects(files={"databank/papers.jsonl": bank_lines})

    seen: dict = {}

    async def fake_review(step_input):
        from agent.models import StepOutput

        seen["keys"] = list(step_input.inputs.get("paper_keys") or [])
        return StepOutput(
            result={"status": "success", "done": 2, "failed": 0},
            observations="ok",
        )

    monkeypatch.setattr(ca, "action_fig_review_batch", fake_review)
    _FIGTEXT_CLAIMS.clear()
    try:
        out = await action_figtext_drain_batch(
            _si(fx, inputs={"working_directory": "/tmp/x"})
        )
        assert seen["keys"] == ["p1", "p2"]
        assert out.result["done"] == 2
        assert out.result["figures"] == 4
        assert not _FIGTEXT_CLAIMS  # released after the round
    finally:
        _FIGTEXT_CLAIMS.clear()


# ── databank field-ownership enforcement ──────────────────────────────


@pytest.mark.asyncio
async def test_writers_enforce_field_ownership():
    """A merged record passed to either writer must not cross the file
    boundary: extraction fields stay out of papers.jsonl and scraper
    fields out of extraction.jsonl. The 2026-08-16 shadowing incident:
    merged records appended to the sidecar froze stale scraper fields
    that then masked every later papers-side booking (figtext_done
    vanished on read; the drain re-described one paper forever)."""
    import json

    from agent.databank import append_extraction_records, append_records, read_databank

    merged = {
        "paper_key": "p1",
        "title": "T",
        "status": "cataloged",
        "figtext_status": "figtext_done",
        "extraction_status": "extracted",
        "md_path": "markdown/p1.md",
        "extraction_quality": {"numeric_match_rate": 0.9},
    }
    fx = MockEffects()
    await append_records(fx, [dict(merged)])
    await append_extraction_records(fx, [dict(merged)])

    papers = json.loads(fx._files["databank/papers.jsonl"].strip())
    ext = json.loads(fx._files["databank/extraction.jsonl"].strip())
    assert "extraction_status" not in papers and "md_path" not in papers
    assert papers["figtext_status"] == "figtext_done"
    assert "title" not in ext and "figtext_status" not in ext and "status" not in ext
    assert ext["extraction_status"] == "extracted"

    # The shadowing regression: a papers-side booking AFTER a sidecar
    # append (of a merged record) must remain visible in the merged view.
    booked = dict(merged)
    booked["figtext_status"] = "figtext_done"
    await append_records(fx, [booked])
    bank = await read_databank(fx)
    assert bank["p1"]["figtext_status"] == "figtext_done"


@pytest.mark.asyncio
async def test_fig_review_partial_report_books_progress_not_status():
    """A --max-figures partial report must book figtext_progress and leave
    the record fig-PENDING; a complete report books figtext_done and
    clears the progress marker."""
    import json

    from agent.actions.curation_actions import action_fig_review_batch
    from agent.effects.protocol import CommandResult

    # Extraction-owned fields live in the SIDECAR (field-ownership rule):
    # they must survive papers-side rewrites via the overlay, exactly as
    # in production.
    paper = {"paper_key": "p1", "access_status": "oa_pdf"}
    ext = {"paper_key": "p1", "extraction_status": "extracted", "figure_count": 40}

    def tool_out(remaining, described):
        return json.dumps(
            {
                "paper_key": "p1",
                "figtext_path": "x/p1.json",
                "figs": described,
                "figs_total": 40,
                "described": described,
                "remaining": remaining,
                "error": "",
            }
        )

    class _ToolEffects(MockEffects):
        stdout = tool_out(remaining=28, described=12)

        async def run_command(self, command, working_dir=None, timeout=30):
            return CommandResult(
                return_code=0, stdout=self.stdout, stderr="", command="fig"
            )

    fx = _ToolEffects(
        files={
            "databank/papers.jsonl": json.dumps(paper) + "\n",
            "databank/extraction.jsonl": json.dumps(ext) + "\n",
        }
    )
    si = _si(fx, inputs={"paper_keys": ["p1"], "working_directory": "/tmp/x"})
    out = await action_fig_review_batch(si)
    assert out.result["partial"] == 1 and out.result["done"] == 0

    from agent.databank import read_databank
    from agent.actions.curation_actions import _fig_pending

    bank = await read_databank(fx)
    assert bank["p1"].get("figtext_progress") == "12/40"
    assert "figtext_status" not in bank["p1"]
    assert _fig_pending(bank["p1"])  # still selectable next round

    # Completion round: remaining 0 → done, progress cleared.
    _ToolEffects.stdout = tool_out(remaining=0, described=40)
    out2 = await action_fig_review_batch(si)
    assert out2.result["done"] == 1
    bank = await read_databank(fx)
    assert bank["p1"]["figtext_status"] == "figtext_done"
    assert bank["p1"]["figtext_progress"] == ""


# ── 2026-10-11: figure reading takes the bounded-attempt / visible-gap policy ──


def _tool_fx(reports: dict, figure_count: int = 4):
    import json

    from agent.effects.protocol import CommandResult

    papers = "".join(
        json.dumps({"paper_key": k, "access_status": "oa_pdf"}) + "\n" for k in reports
    )
    ext = "".join(json.dumps({"paper_key": k, "extraction_status": "extracted",
                              "figure_count": figure_count}) + "\n" for k in reports)  # fmt: skip

    class _ToolEffects(MockEffects):
        out = dict(reports)

        async def run_command(self, command, working_dir=None, timeout=30):
            stdout = "\n".join(
                json.dumps({"paper_key": k, **v}) for k, v in self.out.items()
            )
            return CommandResult(return_code=0, stdout=stdout, stderr="", command="fig")

    return _ToolEffects(
        files={"databank/papers.jsonl": papers, "databank/extraction.jsonl": ext}
    )


async def _round(fx, keys):
    from agent.actions.curation_actions import action_fig_review_batch
    from agent.databank import read_databank

    out = await action_fig_review_batch(
        _si(fx, inputs={"paper_keys": keys, "working_directory": "/tmp/x"})
    )
    return out, await read_databank(fx)


@pytest.mark.asyncio
async def test_unreadable_figures_are_booked_and_a_mostly_unreadable_paper_flagged():
    done = {"figtext_path": "x", "figs_total": 4, "remaining": 0, "error": ""}
    fx = _tool_fx({"ok": {**done, "figs": 3, "described": 3, "unreadable": 1},
                   "bad": {**done, "figs": 1, "described": 1, "unreadable": 3}})  # fmt: skip
    out, bank = await _round(fx, ["ok", "bad"])
    assert out.result["done"] == 2 and "4 figure(s) unreadable" in out.observations
    assert bank["ok"]["figtext_quality"] == {"figs": 4, "read": 3, "unreadable": 1}
    assert bank["bad"]["figtext_quality"]["mostly_unreadable"] is True
    assert (
        bank["bad"]["figtext_status"] == "figtext_done"
    ), "flagged, not failed: the review reads the text"


@pytest.mark.asyncio
async def test_a_verdict_error_spends_attempts_and_transport_spends_none():
    fx = _tool_fx({"v": {"figs": 1, "figs_total": 4, "described": 1, "remaining": 3,
                         "error": "LLMVPError: Request cannot fit the KV pool: prompt 9000 tokens",
                         "error_kind": "other"},
                   "t": {"figs": 0, "error": "LLMVPError: All inference instances are busy [vision]",
                         "error_kind": "toolchain"}})  # fmt: skip
    for n in (1, 2):
        out, bank = await _round(fx, ["v", "t"])
        assert bank["v"]["figtext_attempts"] == n and "figtext_status" not in bank["v"]
        assert bank["v"]["figtext_progress"] == "1/4"
        assert (
            "figtext_attempts" not in bank["t"]
        ), "a busy server is no verdict on the paper"
    out, bank = await _round(fx, ["v"])
    assert (
        bank["v"]["figtext_status"] == "figtext_failed"
        and "(3 rounds)" in bank["v"]["failure_reason"]
    )


def test_a_paper_that_failed_goes_behind_clean_ones():
    from agent.actions.curation_actions import _FIGTEXT_CLAIMS, select_figtext_batch

    bank = {
        "stuck": {"paper_key": "stuck", "extraction_status": "extracted", "figure_count": 4,
                  "figtext_progress": "1/4", "figtext_attempts": 1},
        "fresh": {"paper_key": "fresh", "extraction_status": "extracted", "figure_count": 4},
    }  # fmt: skip
    try:
        assert select_figtext_batch(bank, 4) == ["fresh"]
    finally:
        _FIGTEXT_CLAIMS.release(["fresh", "stuck"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        "LLMVPError: engine shut down",
        "LLMVPError: model swap in progress (draining) — retry shortly",
        "LLMVPError: Session manager not initialized",
    ],
)
async def test_a_retriable_server_fault_spends_no_attempt(error):
    """class-audit-textmatch-2: the figure reader reports LLMVP's RETRIABLE
    refusals as "toolchain"; read by their wording they matched no marker
    ("engine shut down" is one word away from "engine is shut down") and spent
    one of the paper's three attempts, the third booking figtext_failed."""
    fx = _tool_fx({"r": {"figs": 0, "error": error, "error_kind": "toolchain"}})
    out, bank = await _round(fx, ["r"])
    assert "figtext_attempts" not in bank.get("r", {})
    assert "figtext_status" not in bank.get("r", {})


@pytest.mark.asyncio
async def test_a_report_without_an_error_kind_is_the_papers():
    """A report line from before the tool wrote error_kind (a data format on
    disk) carries nothing that names the server: its error is the paper's."""
    fx = _tool_fx(
        {"o": {"figs": 0, "error": "RuntimeError: All inference instances are busy"}}
    )
    out, bank = await _round(fx, ["o"])
    assert bank["o"]["figtext_attempts"] == 1
