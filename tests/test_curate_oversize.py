"""Script-aware curate sizing + the oversize park (the poison-pill fix).

Pins the 2026-08-26 incident contracts: a CJK-heavy doc is sized by its
TRUE token cost, not its char count (a 139,705-char 49%-CJK doc admitted at
70,868 tokens against a 65,536 seat while the char model claimed 42k); a
doc whose deepest compression still exceeds the seat is parked VISIBLY as
curate_oversize instead of loop-selecting (208 of 419 rounds burned); the
engine's own over-seat admission refusal — deterministic — books the same
park instead of taking the decline-and-reselect path built for transients;
and a genuine transient still declines with NOTHING booked (every one-time
transport faulter from the 2026-08-25 run was later accepted).
"""

from __future__ import annotations

import json

import pytest

from agent.effects.protocol import FailureKind, InferenceResult, Oversize
from agent.actions.curation_actions import (
    _CURATE_CHARS_PER_TOKEN,
    _CURATE_CLAIMS,
    _CURATE_DOC_CACHE,
    _CURATE_STARVED,
    _effective_chars,
    _estimate_doc_tokens,
    action_curate_drain_batch,
    release_curate_keys,
    select_curate_paper,
)
from agent.databank import read_databank
from agent.effects.mock import MockEffects
from agent.models import FlowMeta, StepInput

CJK_MONSTER = "試料の分析結果を以下に示す。" * 6000  # ~84k chars, all CJK
LATIN_SMALL = "quartz raman shift measured at 464 wavenumbers. " * 40


def _si(effects) -> StepInput:
    return StepInput(
        context={},
        params={},
        inputs={},
        meta=FlowMeta(flow_name="curate_drain", step_id="drain"),
        effects=effects,
    )


def _bank_files(records: list[dict], markdown: dict[str, str]) -> dict[str, str]:
    files = {"databank/papers.jsonl": "\n".join(json.dumps(r) for r in records) + "\n"}
    for key, md in markdown.items():
        files[f"databank/markdown/{key}.md"] = md
    return files


def _rec(key: str, **extra) -> dict:
    return {
        "paper_key": key,
        "title": f"Paper {key}",
        "doi": f"10.1/{key}",
        "license": "cc-by",
        "year": 2024,
        "extraction_status": "extracted",
        "figure_count": 0,
        **extra,
    }


def _clear_state():
    _CURATE_CLAIMS.clear()
    _CURATE_DOC_CACHE.clear()
    _CURATE_STARVED.clear()


# ── The estimator ────────────────────────────────────────────────────


def test_estimator_latin_matches_the_char_model():
    text = "the quick brown fox jumps over the lazy dog. " * 200
    assert _estimate_doc_tokens(text) == int(len(text) / _CURATE_CHARS_PER_TOKEN)
    # Effective chars equal real chars to within int rounding.
    assert abs(_effective_chars(text) - len(text)) <= 4


def test_estimator_cjk_counts_true_token_cost():
    text = "試" * 1400
    est = _estimate_doc_tokens(text)
    assert 950 <= est <= 1050  # ~1.4 chars/token, not len/3.3 = 424
    # A CJK doc's effective size is ~2.4x its char count — this inflation
    # is exactly what the char-only fit test was blind to.
    assert _effective_chars(text) > 2 * len(text)


# ── Selection-time park ──────────────────────────────────────────────


@pytest.mark.asyncio
async def test_select_parks_an_over_seat_cjk_floor():
    _clear_state()
    fx = MockEffects(files=_bank_files([_rec("c1")], {"c1": CJK_MONSTER}))
    bank = await read_databank(fx)
    # A budget generous enough that the OLD char test would have selected
    # it (raw ~84k chars <= 200k) — the park must fire on the SEAT, first.
    key, doc = await select_curate_paper(fx, bank, 200_000)
    assert (key, doc) == ("", "")
    after = await read_databank(fx)
    assert after["c1"]["extraction_status"] == "curate_oversize"
    assert "seat" in after["c1"]["failure_reason"]
    assert not _CURATE_CLAIMS
    assert "c1" not in _CURATE_STARVED
    assert "c1" not in _CURATE_DOC_CACHE


@pytest.mark.asyncio
async def test_select_still_serves_latin_beside_the_parked():
    _clear_state()
    fx = MockEffects(
        files=_bank_files(
            [_rec("c1"), _rec("p1")],
            {"c1": CJK_MONSTER, "p1": LATIN_SMALL},
        )
    )
    bank = await read_databank(fx)
    key, doc = await select_curate_paper(fx, bank, 200_000)
    assert key == "p1" and doc
    after = await read_databank(fx)
    assert after["c1"]["extraction_status"] == "curate_oversize"
    assert after["p1"]["extraction_status"] == "extracted"
    release_curate_keys([key])


@pytest.mark.asyncio
async def test_parked_paper_is_not_reselected():
    _clear_state()
    fx = MockEffects(files=_bank_files([_rec("c1")], {"c1": CJK_MONSTER}))
    bank = await read_databank(fx)
    await select_curate_paper(fx, bank, 200_000)  # parks it
    bank = await read_databank(fx)  # overlay now shows curate_oversize
    key, _doc = await select_curate_paper(fx, bank, 200_000)
    assert key == ""
    # Exactly one sidecar row: the park booked once, not per round.
    fc = await fx.read_file("databank/extraction.jsonl")
    rows = [json.loads(x) for x in fc.content.splitlines() if x.strip()]
    assert (
        len([r for r in rows if r.get("extraction_status") == "curate_oversize"]) == 1
    )


# ── Drain-time backstop: the engine's own refusal ────────────────────


def _oversize(message: str, scope: str, prompt: int, limit: int) -> InferenceResult:
    """LLMVP's OVERSIZE refusal as the effects layer returns it."""
    return InferenceResult(
        text="",
        tokens_generated=0,
        finished=False,
        error=f"GraphQL errors: {message}",
        failure=FailureKind.OVERSIZE,
        oversize=Oversize(scope=scope, prompt_tokens=prompt, limit=limit),
    )


class _OverSeatEffects(MockEffects):
    async def run_inference(self, *a, **k):  # noqa: D102
        return _oversize(
            "Combined prompt length (70868) exceeds the model's per-stream "
            "context limit of 65536 tokens.",
            "stream",
            70868,
            65536,
        )


class _NoRoomEffects(MockEffects):
    """The engine's newer refusal: the prompt fits the seat but leaves no room
    to generate. One German thesis took 1,094 identical faults on
    2026-09-12/13 because only the older spelling parked."""

    async def run_inference(self, *a, **k):  # noqa: D102
        return _oversize(
            "No room to generate: prompt occupies 130933 of 131072 tokens, "
            "leaving 75 after slack — below the 128-token floor.",
            "room",
            130933,
            131072,
        )


@pytest.mark.asyncio
async def test_drain_books_no_room_to_generate_refusal_as_over_seat():
    _clear_state()
    fx = _NoRoomEffects(
        files=_bank_files([_rec("p1")], {"p1": LATIN_SMALL}),
        pool_health={"kvPoolTokens": 131072},
    )
    out = await action_curate_drain_batch(_si(fx))
    assert out.result["attempted"] == 0
    bank = await read_databank(fx)
    assert bank["p1"]["extraction_status"] == "curate_oversize"
    assert "No room to generate" in bank["p1"]["failure_reason"]
    assert not _CURATE_CLAIMS


@pytest.mark.asyncio
async def test_drain_books_engine_over_seat_refusal():
    _clear_state()
    fx = _OverSeatEffects(
        files=_bank_files([_rec("p1")], {"p1": LATIN_SMALL}),
        pool_health={"kvPoolTokens": 65536},
    )
    out = await action_curate_drain_batch(_si(fx))
    assert out.result["attempted"] == 0
    bank = await read_databank(fx)
    assert bank["p1"]["extraction_status"] == "curate_oversize"
    assert "over-seat" in bank["p1"]["failure_reason"]
    assert not _CURATE_CLAIMS


class _TransientDownEffects(MockEffects):
    async def run_inference(self, *a, **k):  # noqa: D102
        return InferenceResult(
            text="",
            tokens_generated=0,
            finished=False,
            error="Transport error (ReadError): connection reset by peer",
            failure=FailureKind.TRANSPORT,
        )


@pytest.mark.asyncio
async def test_drain_transient_fault_still_declines_without_booking():
    _clear_state()
    fx = _TransientDownEffects(
        files=_bank_files([_rec("p1")], {"p1": LATIN_SMALL}),
        pool_health={"kvPoolTokens": 65536},
    )
    out = await action_curate_drain_batch(_si(fx))
    assert out.result["attempted"] == 0
    assert "transport" in out.result["reason"]
    bank = await read_databank(fx)
    assert bank["p1"]["extraction_status"] == "extracted"  # NOT booked
    assert "review_status" not in bank["p1"]
    assert not _CURATE_CLAIMS


# ── fig review outage guard ──────────────────────────────────────────


@pytest.mark.asyncio
async def test_fig_review_dead_server_declines_instead_of_booking():
    """Zero tool reports + unreachable server = decline, never a verdict.
    The tool exits empty when every vision call fails to connect; booking
    'no report from tool' mass-marked 965 papers on 08-22 and 437 on
    08-26. A dead server must cost a round, not the batch's papers."""
    from agent.actions.curation_actions import action_fig_review_batch

    class _DeadServer(MockEffects):
        async def run_command(self, *a, **k):  # noqa: D102
            class _R:
                stdout = ""  # tool produced no reports
                timed_out = False
                return_code = 1

            return _R()

        async def inference_pool_health(self):  # noqa: D102
            raise ConnectionError("server down")

    fx = _DeadServer(files=_bank_files([_rec("p1", figure_count=4)], {"p1": "x"}))
    si = _si(fx)
    si.inputs.update({"paper_keys": ["p1"], "working_directory": "/tmp/x"})
    out = await action_fig_review_batch(si)
    assert "unreachable" in (out.result or {}).get("reason", "")
    bank = await read_databank(fx)
    assert bank["p1"].get("figtext_status") is None  # NOT booked failed


@pytest.mark.asyncio
async def test_park_carries_the_full_sidecar_row_not_a_stub():
    """A park must not erase the paper's extraction record.

    The sidecar is last-row-wins, so a three-field park row shadowed
    md_path, figure_count and extraction_quality -- and translated /
    md_en_path on translated papers. Measured 2026-09-06: 0 of 28 parked
    rows still carried extraction_quality; the history beneath each did.
    """
    _CURATE_CLAIMS.clear()
    # figtext must be terminal or the paper is skipped before the size check
    files = _bank_files(
        [_rec("c1", figtext_status="figtext_done")], {"c1": CJK_MONSTER}
    )
    prior = {
        "paper_key": "c1",
        "extraction_status": "extracted",
        "md_path": "databank/markdown/c1.md",
        "figure_count": 25,
        "extraction_method": "paddle",
        "extraction_quality": {"numeric_match_rate": 0.99},
        "translated": True,
        "md_en_path": "databank/markdown/c1.en.md",
    }
    files["databank/extraction.jsonl"] = json.dumps(prior) + "\n"
    fx = MockEffects(files=files)
    bank = await read_databank(fx)
    key, _ = await select_curate_paper(fx, bank, 10_000)
    assert key == ""  # the monster was parked, not selected
    rows = [
        json.loads(ln)
        for ln in (await fx.read_file("databank/extraction.jsonl")).content.splitlines()
        if ln.strip()
    ]
    last = rows[-1]
    assert last["extraction_status"] == "curate_oversize"
    assert last["failure_reason"].startswith("curation:")
    for field in (
        "md_path",
        "figure_count",
        "extraction_method",
        "extraction_quality",
        "translated",
        "md_en_path",
    ):
        assert last[field] == prior[field], f"park erased {field}"
    _CURATE_CLAIMS.clear()


@pytest.mark.asyncio
async def test_an_accepted_paper_beyond_every_seat_is_pack_only_not_parked():
    """The review needs the whole doc under a seat; the pack does not. An
    accepted paper whose deepest compression still exceeds every seat must
    be selected for a pack-only turn over raw text, not parked."""
    _CURATE_CLAIMS.clear()
    fx = MockEffects(
        files=_bank_files(
            [
                _rec(
                    "c1",
                    review_status="accepted",
                    review_summary="in scope",
                    figtext_status="figtext_done",
                )
            ],
            {"c1": CJK_MONSTER},
        )
    )
    bank = await read_databank(fx)
    key, doc = await select_curate_paper(fx, bank, 10_000)
    assert key == "c1" and doc == "", "pack-only is signalled by an empty doc"
    after = await read_databank(fx)
    assert after["c1"]["extraction_status"] != "curate_oversize", "must not be parked"
    _CURATE_CLAIMS.clear()


@pytest.mark.asyncio
async def test_pack_only_work_is_selected_before_ordinary_reviews():
    """Pack-only is pure yield -- the review is done and a thesis carries
    thousands of leaves -- so it heads its tier instead of trailing a day of
    ordinary reviews (the first cut sorted it last)."""
    _CURATE_CLAIMS.clear()
    fx = MockEffects(
        files=_bank_files(
            [
                _rec("small"),  # unreviewed, tiny: smallest-first would pick it first
                _rec(
                    "thesis",
                    review_status="accepted",
                    review_summary="in scope",
                    figtext_status="figtext_done",
                ),
            ],
            {"small": "x" * 100, "thesis": CJK_MONSTER},
        )
    )
    bank = await read_databank(fx)
    key, doc = await select_curate_paper(fx, bank, 10_000)
    assert key == "thesis" and doc == "", "pack-only must come first"
    # a sibling lane, with the thesis still claimed, gets the ordinary paper
    key, _ = await select_curate_paper(fx, bank, 10_000)
    assert key == "small"
    _CURATE_CLAIMS.clear()


def test_only_an_oversize_refusal_is_an_oversize_fault():
    from agent.actions.curation_actions import _CurateTransportFault, _is_oversize_fault

    def fault(result):
        return _CurateTransportFault(str(result.error), result)

    assert _is_oversize_fault(fault(_oversize("refused", "stream", 70868, 65536)))
    for failure in (FailureKind.DEGENERATE, FailureKind.TRANSPORT, FailureKind.OTHER):
        result = InferenceResult(
            text="",
            tokens_generated=0,
            error="GraphQL errors: Combined prompt length (70868) exceeds",
            failure=failure,
        )
        assert not _is_oversize_fault(fault(result)), failure


def test_greek_is_sized_like_the_engine_counts_it():
    """2026-10-08: a Greek thesis sized as Latin (~187k tokens) was sent raw
    to the 262k seat, refused at 315,927 tokens and parked. Greek costs
    ~1.35 chars/token on the engine (measured on that document)."""
    from agent.actions.curation_actions import _effective_chars, _estimate_doc_tokens

    greek = "Η φασματοσκοπία Raman των ορυκτών " * 1000
    latin = "Raman spectroscopy of the minerals " * 1000
    assert _estimate_doc_tokens(latin) == int(len(latin) / 3.3)
    est = _estimate_doc_tokens(greek)
    n_greek = sum(1 for ch in greek if "Ͱ" <= ch <= "Ͽ")
    assert est >= int(n_greek / 1.4)
    assert (
        _effective_chars(greek) > 1.8 * len(greek) * 0.5
    ), "a Greek doc no longer fits as Latin"


@pytest.mark.asyncio
async def test_the_engine_count_overrides_the_estimate_when_it_disagrees():
    """2026-10-08: a Greek thesis whose compressed form the char model put at
    223k tokens counted ~310k on qwen3-next; the 262k seat refused it twice
    and it was parked. The rung the estimate picks is confirmed with the
    lane's own engine, and the ladder goes deeper while the engine says no."""
    from agent.actions import curation_actions as ca
    from agent.effects.mock import MockEffects

    md = (
        "## Results\n"
        + "Η φασματοσκοπία Raman των ορυκτών μετρήθηκε. " * 400
        + "\n<table>"
        + "<tr><td style='text-align: center;'>12.3</td></tr>" * 200
        + "</table>\n"
    )
    fx = MockEffects(files={"databank/markdown/k.md": md})
    asked: list[int] = []

    async def dense(texts, model=""):
        asked.append(len(texts[0]))
        return [len(texts[0])]  # one token per char: far denser than the estimate

    fx.token_count = dense  # type: ignore[method-assign]
    await ca._build_doc_for(fx, "k", 40_000)
    assert asked, "the engine was asked"
    assert ca._DOC_FORMS["k"] == "full-over", "no rung fits the engine's own count"

    async def roomy(texts, model=""):
        return [len(texts[0]) // 4]

    fx.token_count = roomy  # type: ignore[method-assign]
    await ca._build_doc_for(fx, "k", 40_000)
    # the engine decides BOTH ways (2026-10-15): its count fits the raw doc the
    # char estimate would have compressed, so the doc goes raw
    assert ca._DOC_FORMS["k"] == "raw"

    async def silent(texts, model=""):
        return []  # a server that will not say: the estimate stands

    fx.token_count = silent  # type: ignore[method-assign]
    await ca._build_doc_for(fx, "k", 40_000)
    assert ca._DOC_FORMS["k"] != "full-over"


def _engine_counted(fx, dense_key_marker: str, silent_when_sizing: bool = False):
    """token_count: one token per char for docs carrying the marker (table-heavy
    text the 3.3 chars/token estimate under-counts), a quarter of that otherwise.
    `silent_when_sizing`: the engine gives no answer to the two-doc SIZING call
    (raw + floor), only to the build's one-doc checks."""

    async def count(texts, model=""):
        if silent_when_sizing and len(texts) == 2:
            return []
        return [len(t) if dense_key_marker in t else len(t) // 4 for t in texts]

    fx.token_count = count  # type: ignore[method-assign]


def _unique_prose(tag: str, n: int) -> str:
    return " ".join(
        f"{tag} sample {i} reads {i * 7} counts at {i % 97} K." for i in range(n)
    )


def _two_papers(seat: int, catalog_max: int):
    dense, roomy = _unique_prose("DENSE", 700), _unique_prose("plain", 760)
    assert (
        len(dense) < len(roomy) <= 40_000
    ), "dense sorts first; both pass the estimate"
    fx = MockEffects(
        files=_bank_files(
            [_rec("dense"), _rec("roomy")], {"dense": dense, "roomy": roomy}
        )
    )
    fx._fleet_view = {"local_seat": seat, "catalog_curate_max": catalog_max,  # type: ignore[attr-defined]
                      "assigned_curate_seats": {"local": seat}}  # fmt: skip
    return fx


@pytest.mark.asyncio
async def test_selection_sizes_every_doc_with_the_engine():
    """Operator, 2026-10-14: size against the real tokenizer -- it is a cheap
    CPU pass. The char estimate passes the dense doc; the engine's count does
    not, so this lane skips it (left for the bigger seat, nothing booked) and
    takes the next."""
    _clear_state()
    fx = _two_papers(30_000, 262_144)
    _engine_counted(fx, "DENSE")
    key, doc = await select_curate_paper(fx, await read_databank(fx), 40_000)
    assert key == "roomy" and "plain sample" in doc
    bank = await read_databank(fx)
    assert not bank["dense"].get("curate_min_seat_tokens"), "skipped, not marked"
    assert bank["dense"]["extraction_status"] != "curate_oversize"
    release_curate_keys(["roomy"])


@pytest.mark.asyncio
async def test_with_no_bigger_seat_the_engine_counted_floor_parks_the_doc():
    _clear_state()
    fx = _two_papers(30_000, 30_000)
    _engine_counted(fx, "DENSE")
    await select_curate_paper(fx, await read_databank(fx), 40_000)
    bank = await read_databank(fx)
    assert bank["dense"]["extraction_status"] == "curate_oversize"
    # the ENGINE's floor, not the 3.3 estimate (~9k) the doc would have passed on
    assert "doc floor ~30," in bank["dense"]["failure_reason"]
    release_curate_keys(["roomy"])


@pytest.mark.asyncio
async def test_a_doc_the_engine_counts_over_every_rung_is_never_sent():
    """The pre-send guard (2026-10-14): when sizing could not ask the engine
    but the build's own checks counted every rung over budget, the deepest
    form was sent anyway -- refused over the seat, or ADMITTED just under it
    with its answer clamped (truncated verdict, re-ask into a full session,
    the server windowed it). It is routed like a refusal; next paper."""
    _clear_state()
    fx = _two_papers(30_000, 262_144)
    _engine_counted(fx, "DENSE", silent_when_sizing=True)
    key, doc = await select_curate_paper(fx, await read_databank(fx), 40_000)
    assert key == "roomy" and "plain sample" in doc
    bank = await read_databank(fx)
    assert int(bank["dense"].get("curate_min_seat_tokens") or 0) > 30_000
    assert "dense" not in _CURATE_CLAIMS, "a routed paper is released"
    release_curate_keys(["roomy"])


@pytest.mark.asyncio
async def test_a_doc_the_engine_fits_is_built_although_the_chars_say_over():
    """2026-10-15: French theses at 112-117k engine tokens against a 117k budget measured 412-450k
    effective chars; the char check refused every rung, the build came back "full-over", and the selector
    returned EMPTY -- every curate lane declined every round. The engine's count decides.
    """
    from agent.actions import curation_actions as ca

    _clear_state()
    prose = _unique_prose("wordy", 900)  # ~40k chars
    fx = MockEffects(files=_bank_files([_rec("wordy")], {"wordy": prose}))

    async def sparse(texts, model=""):
        return [
            len(t) // 5 for t in texts
        ]  # 5 chars a token: lighter than the 3.3 estimate

    fx.token_count = sparse  # type: ignore[method-assign]
    budget = int(
        len(prose) * 0.8
    )  # the chars say over; the engine says ~0.6 of the budget
    key, doc = await select_curate_paper(fx, await read_databank(fx), budget)
    assert key == "wordy" and doc
    assert ca._DOC_FORMS["wordy"] != "full-over"
    release_curate_keys(["wordy"])


@pytest.mark.asyncio
async def test_a_doc_over_this_claim_but_inside_the_seat_is_skipped_not_marked():
    """A busy pool hands a lane a claim smaller than its seat. A doc that fits the seat but not this
    round's claim is passed over for the round -- never marked for a bigger seat, which would shut it out
    of every lane this size for good."""
    _clear_state()
    fx = _two_papers(300_000, 600_000)  # a seat far above this round's 40k-char claim
    _engine_counted(fx, "DENSE", silent_when_sizing=True)
    key, _ = await select_curate_paper(fx, await read_databank(fx), 40_000)
    assert key == "roomy"
    bank = await read_databank(fx)
    assert not bank["dense"].get("curate_min_seat_tokens"), "fits the seat: no mark"
    assert bank["dense"]["extraction_status"] != "curate_oversize"
    release_curate_keys(["roomy"])
