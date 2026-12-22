"""Translation drain, bank-and-repair policy (operator ruling 2026-09-17).

Follows the OCR drain: bounded resumable rounds, every failure RECORDED in the
parts bank and retried behind untried chunks, a salvage pass in smaller pieces,
gaps kept in the source language and flagged for repair, and retirement only
when nothing translated or over half the paper would be gaps.
"""

from __future__ import annotations

import json

import pytest

from agent.actions.translation_actions import (
    _GAP_CLOSE,
    _TRANSLATE_CLAIMS,
    _TRANSLATE_DEFERRED,
    _load_failures,
    _parts_path,
    action_translate_drain_batch,
    chunk_markdown,
)
from agent.databank import read_databank
from agent.effects.mock import MockEffects
from agent.effects.protocol import FailureKind
from tests.conftest import (
    TRANSLATE_ERR,
    TranslatorEffects,
    clear_translation_sets,
    databank_files,
    last_extraction_row,
    lingual_paper,
    translate_step,
    translation_para,
    translator_fx,
)


class _EmptyAnswers(TranslatorEffects):
    """A span carrying BAD comes back as an empty answer, not an error."""

    async def run_inference(self, prompt, config=None, **k):  # noqa: D102
        from types import SimpleNamespace

        r = await super().run_inference(prompt, config, **k)
        return SimpleNamespace(error=None, text=r.text) if r.error else r


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fx_cls, reason",
    [(TranslatorEffects, TRANSLATE_ERR), (_EmptyAnswers, "empty translation text")],
    ids=["engine_error", "empty_answer"],
)
async def test_a_chunk_refused_three_times_becomes_a_gap_and_the_paper_completes(
    monkeypatch, fx_cls, reason
):
    """Live 2026-09-03/04: a chunk the server refused on every try
    (degenerate-generation guard) re-selected its paper for 16 hours. The
    2026-09-04 fix retired the whole paper on its third error round — and by
    2026-09-17 that had retired 144 papers, 64 of them for ONE chunk. Under
    the bank-and-repair policy the failing chunk is recorded, retried behind
    the untried chunks, given one salvage pass in pieces, and then kept in
    the source language as a marked GAP; the paper completes. Banked chunks
    survive throughout (the epoch does not move on an error), a round that
    banks nothing spends an attempt, and a refusal is not retried warmer
    within a round — the ladder is for quality misses."""
    monkeypatch.setenv("OUROBOROS_TRANSLATE_CHUNKS", "8")
    src = "\n\n".join([translation_para(0), translation_para(1, "BAD")])
    chunks = chunk_markdown(src)
    assert len(chunks) == 2
    fx = fx_cls(
        files={**databank_files([lingual_paper()]), "databank/markdown/p1.md": src}
    )

    def calls() -> int:
        return fx.call_count("run_inference")

    # Round 1: chunk 0 banks, chunk 1 is refused -> a recorded failure.
    out = await action_translate_drain_batch(translate_step(fx))
    assert out.result["status"] == "progress"  # progress, not a verdict
    assert out.result["banked"] == 1 and out.result["failing"] == 1
    side = last_extraction_row(fx)
    assert int(side.get("translate_attempts") or 0) == 0  # progress costs none
    assert side["extraction_status"] == "extract_lingual"
    assert "banked" in side["failure_reason"]
    assert await _load_failures(fx, "p1", 2, len(src), 0) == {1: [reason]}
    assert "p1" in _TRANSLATE_DEFERRED and not _TRANSLATE_CLAIMS
    assert calls() == 2

    # Round 2: only the refused chunk is retried (the banked one stays: same
    # epoch), and it is refused again. A round that banks nothing spends an
    # attempt.
    out = await action_translate_drain_batch(translate_step(fx))
    assert out.result["status"] == "progress"
    assert calls() == 3, "one chunk, one call: no warmer rung on a refusal"
    side = last_extraction_row(fx)
    assert (side["translate_attempts"], side["translate_epoch"]) == (1, 0)

    # Round 3: the third refusal makes it a gap candidate; the salvage pass
    # tries it once more in pieces (one block, one call) and the paper
    # COMPLETES with that chunk in the source language behind gap markers.
    out = await action_translate_drain_batch(translate_step(fx))
    assert out.result["status"] == "translated"
    assert calls() == 5, "the retry, then the salvage"
    side = last_extraction_row(fx)
    assert side["extraction_status"] == "extracted" and side["translated"] is True
    assert side["translate_attempts"] == 3  # two empty rounds and the assembly
    q = side["translation_quality"]
    assert q["chunks"] == 2 and q["gap_chunks"] == 1 and q["gaps"][0]["idx"] == 1
    assert q["numeric_preservation"] == 1.0
    en = (await fx.read_file(side["md_en_path"])).content
    assert "translation gap: chunk 2 of 2" in en and _GAP_CLOSE in en
    assert chunks[0] in en and chunks[1] in en
    # The bank is KEPT for the repair pass; the paper leaves the pending pool.
    bank = (await fx.read_file(_parts_path("p1"))).content.strip().splitlines()
    assert any('"failed": true' in ln for ln in bank)
    assert any('"text"' in ln for ln in bank)
    assert not _TRANSLATE_CLAIMS and "p1" not in _TRANSLATE_DEFERRED
    out = await action_translate_drain_batch(translate_step(fx))
    assert out.result["reason"] == "nothing unclaimed pending"


@pytest.mark.asyncio
async def test_salvage_translates_a_failing_chunk_in_pieces(monkeypatch):
    clear_translation_sets()
    monkeypatch.setenv("OUROBOROS_TRANSLATE_CHUNKS", "8")
    # Chunk 1 is three ~3.5k blocks: fails whole (>8k chars), passes in pieces.
    big_blocks = [translation_para(10 + b, "BIG", n=85) for b in range(3)]
    src = "\n\n".join([translation_para(0), *big_blocks, translation_para(2)])
    chunks = chunk_markdown(src)
    assert len(chunks) == 3 and len(chunks[1]) > 8000
    fx = translator_fx(src, lingual_paper())
    for _ in range(2):
        out = await action_translate_drain_batch(translate_step(fx))
        assert out.result["status"] == "progress"
    out = await action_translate_drain_batch(translate_step(fx))
    assert out.result["status"] == "translated"
    side = last_extraction_row(fx)
    assert side["translation_quality"]["gap_chunks"] == 0
    en = (await fx.read_file(side["md_en_path"])).content
    assert "translation gap" not in en and chunks[1] in en
    # A clean pass reclaims the bank.
    assert not (await fx.read_file(_parts_path("p1"))).content.strip()
    clear_translation_sets()


@pytest.mark.asyncio
async def test_nothing_banked_at_the_cap_retires_the_paper_but_keeps_the_bank(
    monkeypatch,
):
    clear_translation_sets()
    monkeypatch.setenv("OUROBOROS_TRANSLATE_CHUNKS", "8")
    src = "\n\n".join([translation_para(0, "BAD"), translation_para(1, "BAD")])
    fx = translator_fx(
        src, lingual_paper(translate_attempts=2, translate_epoch=2, pack_status="")
    )
    out = await action_translate_drain_batch(translate_step(fx))
    assert out.result["status"] == "failed"
    side = last_extraction_row(fx)
    assert side["extraction_status"] == "translate_failed"
    assert side["translate_attempts"] == 3
    assert side["translation_quality"] == {
        "chunks": 2,
        "banked": 0,
        "failed_chunks": [0, 1],
    }
    bank = (await fx.read_file(_parts_path("p1"))).content.strip().splitlines()
    assert len(bank) == 2 and all('"failed": true' in ln for ln in bank)
    papers = json.loads(fx._files["databank/papers.jsonl"].strip().splitlines()[-1])
    assert papers["pack_status"] == "pack_failed"
    clear_translation_sets()


DOWN = "Connection error: All connection attempts failed"

#: Server-side faults as the effects layer reports them (the text, and the kind
#: it read from the transport or from LLMVP's code). The last three are
#: class-audit-textmatch-2: no marker list knew them, so each was banked
#: against the paper (on the spectra databank: 44 "seat disagreed" / "shared
#: context failed" rows and 8 model-not-loaded rows by 2026-12-12).
SERVER_FAULTS = [
    (DOWN, FailureKind.TRANSPORT),
    ("GraphQL errors: All inference instances are busy [default]", FailureKind.BUSY),
    ("GraphQL errors: engine shut down", FailureKind.RETRIABLE),
    (
        "GraphQL errors: seq 6 KV ends at 1854: the seat disagreed with the "
        "cache; retry lands on a clean seat",
        FailureKind.RETRIABLE,
    ),
    (
        "GraphQL errors: model 'muse' is a local config but is not hot",
        FailureKind.MODEL_NOT_LOADED,
    ),
    (
        "GraphQL errors: model 'muse' was unloaded (unloadModel) and stays "
        "unloaded until a loadModel names it",
        FailureKind.MODEL_UNLOADED,
    ),
]


class _Down(MockEffects):
    """LLMVP failing every call the way the server does: unreachable (run
    v50c's outage), every seat busy, an engine fault, a model not loaded."""

    fault = SERVER_FAULTS[0]

    async def run_inference(self, prompt, config=None, **k):  # noqa: D102
        error, failure = self.fault

        class _R:
            text = ""

        _R.error, _R.failure = error, failure
        return _R()


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", SERVER_FAULTS, ids=lambda f: f[1].value)
async def test_a_dead_server_spends_no_attempt_and_banks_nothing(monkeypatch, fault):
    """Run v50c (2026-09-29): five hours against a dead server spent an attempt
    on ~100 papers and retired two. A server-side round must leave the
    paper exactly as it was, one attempt short of retirement or not."""
    clear_translation_sets()
    monkeypatch.setenv("OUROBOROS_TRANSLATE_CHUNKS", "8")
    src = "\n\n".join([translation_para(0), translation_para(1)])
    rec = lingual_paper(
        translate_attempts=2, translate_epoch=2, pack_status="needs_repack"
    )
    fx = _Down(
        files={
            "databank/papers.jsonl": json.dumps(rec) + "\n",
            "databank/markdown/p1.md": src,
        }
    )
    fx.fault = fault
    out = await action_translate_drain_batch(translate_step(fx))
    assert out.result["status"] == "deferred"
    assert "databank/extraction.jsonl" not in fx._files  # nothing booked
    parts = fx._files.get(_parts_path("p1"), "")
    assert '"failed": true' not in parts  # nothing banked
    papers = json.loads(fx._files["databank/papers.jsonl"].strip().splitlines()[-1])
    assert papers["pack_status"] == "needs_repack"
    assert "p1" in _TRANSLATE_DEFERRED and not _TRANSLATE_CLAIMS
    clear_translation_sets()


@pytest.mark.asyncio
async def test_a_server_fault_in_the_salvage_pass_gaps_nothing(monkeypatch):
    """A chunk past its failure cap gets one salvage pass in pieces. A server
    fault there says nothing about the chunk: the paper is deferred, with no
    "salvage:" failure banked and no gap (on the spectra databank, four
    retriable engine faults had turned chunks into gaps this way)."""
    clear_translation_sets()
    monkeypatch.setenv("OUROBOROS_TRANSLATE_CHUNKS", "8")
    src = "\n\n".join([translation_para(0), translation_para(1)])
    chunks = chunk_markdown(src)
    seeded = "".join(
        json.dumps({"idx": 1, "n": len(chunks), "src_len": len(src), "attempt": 0,
                    "failed": True, "reason": TRANSLATE_ERR}) + "\n"
        for _ in range(3)
    ) + json.dumps({"idx": 0, "n": len(chunks), "src_len": len(src), "attempt": 0,
                    "text": chunks[0]}) + "\n"  # fmt: skip
    fx = _Down(
        files={
            "databank/papers.jsonl": json.dumps(lingual_paper()) + "\n",
            "databank/markdown/p1.md": src,
            _parts_path("p1"): seeded,
        }
    )
    fx.fault = SERVER_FAULTS[2]  # RETRIABLE
    out = await action_translate_drain_batch(translate_step(fx))
    assert out.result["status"] == "deferred"
    assert "salvage:" not in fx._files[_parts_path("p1")]
    assert await _load_failures(fx, "p1", len(chunks), len(src), 0) == {
        1: [TRANSLATE_ERR] * 3
    }
    clear_translation_sets()


@pytest.mark.asyncio
async def test_banked_rows_are_read_as_booked():
    """Every banked row is the paper's failure (a server fault is never
    banked), so rows already on disk count as they were written."""
    src = "x" * 100
    lines = [
        {"idx": 1, "n": 3, "src_len": 100, "attempt": 0, "failed": True, "reason": r}
        for r in (DOWN, TRANSLATE_ERR)
    ]
    fx = MockEffects(
        files={_parts_path("p1"): "".join(json.dumps(d) + "\n" for d in lines)}
    )
    assert await _load_failures(fx, "p1", 3, len(src), 0) == {1: [DOWN, TRANSLATE_ERR]}


@pytest.mark.asyncio
async def test_more_than_half_gaps_retires_with_the_gap_list_recorded(monkeypatch):
    clear_translation_sets()
    monkeypatch.setenv("OUROBOROS_TRANSLATE_CHUNKS", "8")
    src = "\n\n".join(
        [
            translation_para(0),
            translation_para(1, "BAD"),
            translation_para(2, "BAD"),
            translation_para(3, "BAD"),
        ]
    )
    # Chunks 1–3 already carry three recorded failures each (epoch 0).
    seeded = "".join(
        json.dumps(
            {
                "idx": i,
                "n": 4,
                "src_len": len(src),
                "attempt": 0,
                "failed": True,
                "reason": TRANSLATE_ERR,
            }
        )
        + "\n"
        for i in (1, 2, 3)
        for _ in range(3)
    )
    fx = translator_fx(src, lingual_paper(), {_parts_path("p1"): seeded})
    out = await action_translate_drain_batch(translate_step(fx))
    assert out.result["status"] == "failed"
    side = last_extraction_row(fx)
    assert side["extraction_status"] == "translate_failed"
    assert "would be gaps" in side["failure_reason"]
    assert side["translation_quality"]["gap_chunks"] == 3
    assert [g["idx"] for g in side["translation_quality"]["gaps"]] == [1, 2, 3]
    bank = (await fx.read_file(_parts_path("p1"))).content.strip().splitlines()
    assert any('"text"' in ln for ln in bank)  # chunk 0 banked and kept
    clear_translation_sets()


@pytest.mark.asyncio
async def test_a_completed_translation_reopens_a_pack_failed_paper(monkeypatch):
    clear_translation_sets()
    monkeypatch.setenv("OUROBOROS_TRANSLATE_CHUNKS", "8")
    src = translation_para(0)
    fx = translator_fx(src, lingual_paper(pack_status="pack_failed"))
    out = await action_translate_drain_batch(translate_step(fx))
    assert out.result["status"] == "translated"
    papers = json.loads(fx._files["databank/papers.jsonl"].strip().splitlines()[-1])
    assert papers["pack_status"] == "needs_repack"
    clear_translation_sets()


# ── the whole-paper gate ──────────────────────────────────────────────


class _Verbose(TranslatorEffects):
    """Each span comes back three times over: it passes the span checks
    (numbers, tags, English) and the assembled paper fails the length ratio,
    which only the paper gate judges. Records each call's temperature."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.temps: list[float] = []

    async def run_inference(self, prompt, config=None, **k):  # noqa: D102
        from types import SimpleNamespace

        self.temps.append((config or {}).get("temperature"))
        r = await super().run_inference(prompt, config, **k)
        return SimpleNamespace(error=r.error, text=" ".join([r.text] * 3))


@pytest.mark.asyncio
async def test_a_paper_the_gate_fails_is_retried_warmer_then_retired(monkeypatch):
    """A failed assembly bumps the EPOCH, so the next round re-translates
    every chunk at the warmer temperature instead of re-assembling the same
    failing parts; the third failure retires the paper and its pack. Neither
    branch ran in a test (2026-12-13 audit)."""
    monkeypatch.setenv("OUROBOROS_TRANSLATE_CHUNKS", "8")
    src = "\n\n".join([translation_para(0), translation_para(1)])
    n = len(chunk_markdown(src))
    fx = _Verbose(files={**databank_files([lingual_paper(pack_status="packed")]),
                         "databank/markdown/p1.md": src})  # fmt: skip

    for rnd, temp in ((1, 0.3), (2, 0.7)):
        out = await action_translate_drain_batch(translate_step(fx))
        assert out.result["status"] == "retry"
        assert any("length ratio" in p for p in out.result["gate"]["problems"])
        side = last_extraction_row(fx)
        assert (side["translate_attempts"], side["translate_epoch"]) == (rnd, rnd)
        assert side["failure_reason"].startswith("translation (will retry warmer)")
        assert fx.temps == [temp] * n, "every chunk, re-translated"
        fx.temps.clear()

    out = await action_translate_drain_batch(translate_step(fx))
    assert out.result["status"] == "failed" and fx.temps == [0.7] * n
    rec = (await read_databank(fx))["p1"]
    assert rec["extraction_status"] == "translate_failed"
    assert rec["translate_attempts"] == 3
    assert rec["pack_status"] == "pack_failed"


class _DropsNumbers(TranslatorEffects):
    """Every span comes back with its digits gone: banked (a numeric span
    problem does not block banking), and the paper fails its numeric gate."""

    async def run_inference(self, prompt, config=None, **k):  # noqa: D102
        import re
        from types import SimpleNamespace

        r = await super().run_inference(prompt, config, **k)
        return SimpleNamespace(error=r.error, text=re.sub(r"\d", "", r.text))


@pytest.mark.asyncio
@pytest.mark.parametrize("attempts, status", [(2, "translated"), (0, "retry")])
async def test_the_last_attempt_assembles_the_best_banked_parts(
    monkeypatch, attempts, status
):
    """BEST OF BANK before retiring: on the last attempt every epoch's parts
    are scored and the best set gated; measured 2026-09-19, it rescued 7 of
    11 retirements with no model call. This pass drops every number; an
    earlier epoch banked good parts. Before the last attempt the same bank
    gives the warmer retry. The pass ran in no test (2026-12-13 audit)."""
    monkeypatch.setenv("OUROBOROS_TRANSLATE_CHUNKS", "8")
    src = "\n\n".join([translation_para(0), translation_para(1)])
    chunks = chunk_markdown(src)
    earlier = "".join(
        json.dumps({"idx": i, "n": len(chunks), "src_len": len(src), "attempt": 0,
                    "text": c}) + "\n"
        for i, c in enumerate(chunks)
    )  # fmt: skip
    rec = lingual_paper(translate_attempts=attempts, translate_epoch=1)
    fx = _DropsNumbers(files={**databank_files([rec]), "databank/markdown/p1.md": src,
                              _parts_path("p1"): earlier})  # fmt: skip
    out = await action_translate_drain_batch(translate_step(fx))
    assert out.result["status"] == status
    side = last_extraction_row(fx)
    if status == "translated":
        assert side["translation_quality"]["assembled_from"] == "best_of_bank"
        assert "bank_rescued" not in side["translation_quality"], "not chunk by chunk"
        assert side["translation_quality"]["numeric_preservation"] == 1.0
        assert (await fx.read_file(side["md_en_path"])).content == src
    else:
        assert side["translate_epoch"] == 2
