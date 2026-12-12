"""A local over-seat refusal routes the paper to the larger seat, not the park.

The character estimator under-counts table-heavy documents by up to 2x, so a
local lane can be handed a paper the 65k pool refuses while the declared 262k
remote seat would hold it. Parking it lost it (three papers, 2026-09-17).
"""

from __future__ import annotations

import json

import pytest

from agent.actions.curation_actions import (
    _CURATE_CLAIMS,
    _CURATE_DOC_CACHE,
    _CURATE_STARVED,
    _CurateTransportFault,
    _larger_seat_for,
    action_curate_drain_batch,
    release_curate_keys,
    select_curate_paper,
)
from agent.databank import read_databank
from agent.effects.mock import MockEffects
from agent.effects.protocol import FailureKind, InferenceResult, Oversize
from agent.models import FlowMeta, StepInput

REMOTE = {"curate_remote": {"seat_tokens": 262144, "model": "qwen3-next-80b-a3"}}


def _refused(message: str, **oversize) -> InferenceResult:
    """LLMVP's OVERSIZE refusal as the effects layer returns it: the message,
    and the numbers the error's extensions carried."""
    return InferenceResult(
        text="",
        tokens_generated=0,
        finished=False,
        error=f"GraphQL errors: {message}",
        failure=FailureKind.OVERSIZE,
        oversize=Oversize(**oversize),
    )


def _fault(result: InferenceResult) -> _CurateTransportFault:
    return _CurateTransportFault(str(result.error), result)


# A prompt the 65k pool cannot hold even empty (the static heads and slack stay):
# the estimator under-counted it (2026-09-17).
REFUSAL = _refused(
    "Request cannot fit the KV pool: prompt 61322 tokens + a minimum 512-token "
    "generation exceeds the 65536-cell pool even with every evictable stream",
    scope="pool",
    prompt_tokens=61322,
    limit=65536,
    min_generation=512,
    pinned=4096,
)
# A prompt the pool WOULD hold, refused while other lanes' pinned session seats
# hold the cells (2026-10-12: 50,286 tokens at 78,719 pinned of 131,072).
BUSY = _refused(
    "Request cannot fit the KV pool: prompt 50286 tokens + a minimum 512-token "
    "generation exceeds the 131072-cell pool even with every evictable stream "
    "gone (resident/pinned occupancy 78719 cells).",
    scope="pool",
    prompt_tokens=50286,
    limit=131072,
    min_generation=512,
    pinned=78719,
)


def _rec(key: str, **extra) -> dict:
    return {
        "paper_key": key,
        "title": f"Paper {key}",
        "doi": f"10.1/{key}",
        "license": "cc-by",
        "year": 2024,
        "extraction_status": "extracted",
        "md_path": f"databank/markdown/{key}.md",
        "figure_count": 0,
        **extra,
    }


def _files(records, markdown):
    # Extraction-owned fields live in the sidecar (as in production): the
    # papers-side mark rewrites the papers row, which drops them by design.
    files = {
        "databank/papers.jsonl": "\n".join(json.dumps(r) for r in records) + "\n",
        "databank/extraction.jsonl": "\n".join(
            json.dumps(
                {
                    "paper_key": r["paper_key"],
                    "extraction_status": r["extraction_status"],
                    "md_path": r["md_path"],
                    "figure_count": r["figure_count"],
                }
            )
            for r in records
        )
        + "\n",
    }
    for k, md in markdown.items():
        files[f"databank/markdown/{k}.md"] = md
    return files


def _si(fx):
    return StepInput(
        context={},
        params={},
        inputs={},
        meta=FlowMeta(flow_name="curate_drain", step_id="drain"),
        effects=fx,
    )


class _LocalRefusing(MockEffects):
    """A LOCAL lane (no domain) on a fleet that declares a remote seat."""

    refusal = REFUSAL

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._llmvp_domains = dict(REMOTE)
        self._inference_domain = ""

    async def run_inference(self, *a, **k):  # noqa: D102
        return self.refusal


def _clear():
    _CURATE_CLAIMS.clear()
    _CURATE_DOC_CACHE.clear()
    _CURATE_STARVED.clear()


def test_every_oversize_scope_is_a_seat_verdict_with_its_measured_prompt():
    """LLMVP refuses an oversize prompt four ways; each arrives as OVERSIZE
    with the prompt size it measured, whatever its message says."""
    from agent.actions.curation_actions import _is_oversize_fault

    for scope, prompt, limit in (
        ("stream", 70868, 65536),
        ("room", 130933, 131072),
        ("window", 132297, 131072),
        ("pool", 61322, 65536),
    ):
        fault = _fault(
            _refused("refused", scope=scope, prompt_tokens=prompt, limit=limit)
        )
        assert _is_oversize_fault(fault), scope
        assert fault.oversize.prompt_tokens == prompt
    plain = _CurateTransportFault(
        "GraphQL errors: No room to generate: prompt occupies 9"
    )
    assert not _is_oversize_fault(plain), "the wording decides nothing"


def test_larger_seat_only_when_another_lane_has_one():
    local = _LocalRefusing(files={})
    assert _larger_seat_for(local, 61322) == 262144
    assert _larger_seat_for(local, 300_000) == 0  # too big for every seat
    assert _larger_seat_for(local, 0) == 0
    # The remote lane's own refusal: its seat IS the largest → park path.
    remote = _LocalRefusing(files={})
    remote._inference_domain = "curate_remote"
    assert _larger_seat_for(remote, 281_318) == 0
    # A local-only fleet: nothing larger exists.
    plain = MockEffects(files={})
    assert _larger_seat_for(plain, 61322) == 0


@pytest.mark.asyncio
async def test_local_refusal_marks_the_seat_needed_instead_of_parking():
    _clear()
    fx = _LocalRefusing(
        files=_files([_rec("p1")], {"p1": "Calcite bands at 1085 and 712 cm-1. " * 40}),
        pool_health={"kvPoolTokens": 65536},
    )
    out = await action_curate_drain_batch(_si(fx))
    assert out.result["attempted"] == 0
    bank = await read_databank(fx)
    assert bank["p1"]["extraction_status"] == "extracted"  # NOT curate_oversize
    # The refused prompt (61,322 + 512) is under the local seat's nominal
    # 65,536 but not under it less the static reserve, so the mark clears
    # the refusing lane.
    assert bank["p1"]["curate_min_seat_tokens"] == 65536 + 1
    assert not _CURATE_CLAIMS
    # The local lane now passes it; the remote lane takes it, remote-first.
    try:
        assert await select_curate_paper(fx, bank, 200_000) == ("", "")
        remote = _LocalRefusing(files=fx._files if hasattr(fx, "_files") else {})
        remote._inference_domain = "curate_remote"
        key, doc = await select_curate_paper(remote, bank, 900_000)
        assert key == "p1" and doc
    finally:
        release_curate_keys(["p1"])
        _clear()


def test_a_busy_pool_is_not_a_seat_verdict():
    from agent.actions.curation_actions import _is_oversize_fault, _is_pool_busy_refusal

    busy, refusal = _fault(BUSY), _fault(REFUSAL)
    assert _is_pool_busy_refusal(busy) and not _is_oversize_fault(busy)
    assert not _is_pool_busy_refusal(refusal) and _is_oversize_fault(refusal)
    # no pool size reported: the seat verdict stands
    unmeasured = _fault(_refused("refused", scope="pool", prompt_tokens=50286, limit=0))
    assert _is_oversize_fault(unmeasured)


@pytest.mark.asyncio
async def test_a_busy_pool_refusal_backs_off_without_marking_the_paper():
    from agent.actions import curation_actions as ca

    _clear()
    fx = _LocalRefusing(
        files=_files([_rec("p1")], {"p1": "Calcite bands at 1085 and 712 cm-1. " * 40}),
        pool_health={"kvPoolTokens": 131072},
    )
    fx.refusal = BUSY
    try:
        out = await action_curate_drain_batch(_si(fx))
        assert "transport fault" in out.result.get("reason", "")
        bank = await read_databank(fx)
        assert not bank["p1"].get("curate_min_seat_tokens")  # left for THIS seat, later
        assert bank["p1"]["extraction_status"] == "extracted"
        assert ca._in_fault_backoff("p1") and not _CURATE_CLAIMS
    finally:
        ca._CURATE_FAULT_BACKOFF.pop("p1", None)
        _clear()


def test_the_per_stream_refusal_is_a_seat_verdict():
    """2026-10-13: "Prompt (N tokens) exceeds context window (131072)" -- the prompt plus the seat's persona
    head over one stream's ceiling -- retried as transient, re-paying a 130k-token prefill every 20+ min.
    """
    from agent.actions.curation_actions import _is_oversize_fault

    fault = _fault(
        _refused(
            "Prompt (132297 tokens) exceeds context window (131072)",
            scope="window",
            prompt_tokens=132297,
            limit=131072,
        )
    )
    assert _is_oversize_fault(fault)
    assert fault.oversize.prompt_tokens == 132297
    local = _LocalRefusing(files={})
    assert (
        _larger_seat_for(local, 132297) == 262144
    )  # the 262k seat takes it; never parked
