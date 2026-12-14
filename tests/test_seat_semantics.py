"""Curate seat semantics in fleet mode (symmetric lanes P4, 2026-10-08).

- PARKING compares against the catalog's largest curate seat: a role swap (the
  Mac from qwen3-next to muse) must never park a paper the 262k seat will take
  back -- parks do not undo themselves.
- The REMOTE-FIRST tier means "this lane's seat is bigger than the smallest
  running curate seat", not "this lane is remote".
- A SCRIPT-DENSE doc is judged by the lane engine's own count (a Greek thesis
  is 146k tokens on muse, ~310k on qwen3-next); a silent engine leaves the
  estimate standing.
- Papers no running lane can take, but a catalog model could, wait and are
  named in a starvation log.
"""

from __future__ import annotations

import logging

import pytest

from agent.actions import curation_actions as ca
from agent.actions.curation_actions import release_curate_keys, select_curate_paper
from agent.databank import read_databank
from agent.effects.mock import MockEffects
from agent.actions import curate_doc as cd
from tests.conftest import (
    clear_curate_state,
    curate_bank_files,
    curate_paper,
)

LOCAL, BIG, SMALL = 131_072, 262_144, 32_768
VIEW = {
    "assigned_curate_seats": {"local": LOCAL},
    "catalog_curate_max": BIG,
    "local_seat": LOCAL,
}


def _fx(keys, view=None, domains=None):
    fx = MockEffects(
        files=curate_bank_files(
            [curate_paper(k) for k in keys], {k: "x" * 100 for k in keys}
        )
    )
    fx._llmvp_domains = domains or {
        "curate_remote": {"endpoint": "http://mac", "seat_tokens": SMALL}
    }
    if view is not None:
        fx._fleet_view = view
    return fx


@pytest.fixture(autouse=True)
def _clean():
    clear_curate_state()
    cd.SCRIPT_DENSE.clear()
    cd._ENGINE_FLOOR.clear()
    ca._SEAT_STARVATION_LOGGED[0] = float("-inf")
    yield
    clear_curate_state()


def _sizes(monkeypatch, table):
    async def fake(effects, key, rec):
        return table[key]

    monkeypatch.setattr(cd, "cached_doc_sizes", fake)


@pytest.mark.asyncio
async def test_a_role_swap_never_parks_what_the_big_seat_will_take(monkeypatch):
    mid = cd.largest_seat_budget_chars(200_000)  # over the local seat, under 262k
    _sizes(monkeypatch, {"thesis": (mid, mid)})
    legacy = _fx(["thesis"])  # the Mac's route now says 32k: legacy parks
    await select_curate_paper(legacy, await read_databank(legacy), 10_000_000)
    assert (await read_databank(legacy))["thesis"][
        "extraction_status"
    ] == "curate_oversize"
    clear_curate_state()
    fleet = _fx(["thesis"], view=VIEW)
    key, _ = await select_curate_paper(fleet, await read_databank(fleet), 100_000)
    assert (
        key == ""
        and (await read_databank(fleet))["thesis"]["extraction_status"]
        != "curate_oversize"
    )


@pytest.mark.asyncio
async def test_remote_first_means_a_bigger_seat_not_a_remote_lane(monkeypatch):
    big_doc = cd.largest_seat_budget_chars(150_000)
    _sizes(monkeypatch, {"small": (100, 100), "big": (big_doc, big_doc)})
    view = {"assigned_curate_seats": {"local": LOCAL, "mac": BIG, "box": SMALL},
            "catalog_curate_max": BIG, "local_seat": LOCAL}  # fmt: skip
    domains = {"curate_remote": {"endpoint": "http://mac", "seat_tokens": BIG},
               "small_remote": {"endpoint": "http://box", "seat_tokens": SMALL}}  # fmt: skip
    fx = _fx(["small", "big"], view=view, domains=domains)
    fx._inference_domain = "curate_remote"
    key, _ = await select_curate_paper(fx, await read_databank(fx), 10_000_000)
    assert key == "big", "the 262k lane takes what the smaller seats cannot"
    release_curate_keys([key])
    fx._inference_domain = "small_remote"  # remote, but the SMALLEST seat
    key, _ = await select_curate_paper(fx, await read_databank(fx), 10_000_000)
    assert key == "small", "a remote lane on a small seat is never tier 0"


def test_the_local_seat_comes_from_the_fleet():
    fx = MockEffects()
    fx._fleet_view = VIEW
    assert cd.local_seat_tokens(fx) == LOCAL and cd.largest_seat_tokens(fx) == BIG
    assert cd.local_seat_tokens(MockEffects()) == cd.seat_tokens()


@pytest.mark.asyncio
async def test_a_dense_doc_is_judged_by_the_lane_engines_count(monkeypatch):
    over = cd.largest_seat_budget_chars(BIG) + 10  # over EVERY seat by estimate
    _sizes(monkeypatch, {"greek": (over, over)})
    cd.SCRIPT_DENSE["greek"] = True
    fx = _fx(["greek"], view=VIEW)

    async def doc(effects, key, budget=None):
        return "Η " * 10

    monkeypatch.setattr(cd, "build_doc_for", doc)

    async def muse(texts, model=""):
        return [90_000]  # muse counts the floor at 90k tokens: fits the local seat

    fx.token_count = muse  # type: ignore[method-assign]
    key, _ = await select_curate_paper(
        fx, await read_databank(fx), cd.largest_seat_budget_chars(LOCAL)
    )
    assert key == "greek", "the engine's count makes it eligible"
    release_curate_keys([key])
    cd._ENGINE_FLOOR.clear()

    async def silent(texts, model=""):
        return []

    fx.token_count = silent  # type: ignore[method-assign]
    await select_curate_paper(
        fx, await read_databank(fx), cd.largest_seat_budget_chars(LOCAL)
    )
    assert (await read_databank(fx))["greek"][
        "extraction_status"
    ] == "curate_oversize", "a silent engine leaves the estimate standing (it parks)"


@pytest.mark.asyncio
async def test_papers_waiting_for_an_unassigned_seat_are_named(monkeypatch, caplog):
    mid = cd.largest_seat_budget_chars(200_000)
    _sizes(monkeypatch, {"thesis": (mid, mid)})
    fx = _fx(["thesis"], view=VIEW)
    with caplog.at_level(logging.WARNING, logger="agent.actions.curation_actions"):
        await select_curate_paper(
            fx, await read_databank(fx), cd.largest_seat_budget_chars(LOCAL)
        )
    assert any("wait for a curate seat" in r.getMessage() for r in caplog.records)
