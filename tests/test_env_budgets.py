"""The lanes' environment knobs: read at call time, a blank or malformed value falls back to the default,
a negative one floors (at 0, or at 1 where a lane needs at least one unit)."""

from __future__ import annotations

import pytest

from agent.actions import acquire_overlap_actions as ao
from agent.actions import curation_actions as ca
from agent.actions import extraction_actions as ea
from agent.actions import scholarly_actions as sa
from agent.actions import table_triage_actions as tt
from agent.actions import translation_actions as ta
from agent.actions.drain_lane import drain_budget

VALUES = [None, "", "7", "0", "-2", "abc", " 3 ", "2.5"]

READERS = {
    "OUROBOROS_SCRAPER_HTTP_BUDGET": (sa._request_budget, [0, 0, 7, 0, 0, 0, 3, 0]),
    "OUROBOROS_OA_NEW_LOCATIONS": (
        lambda: drain_budget("OUROBOROS_OA_NEW_LOCATIONS", 6),
        [6, 6, 7, 0, 0, 6, 3, 6],
    ),
    "OUROBOROS_OA_RETRY_AFTER_DAYS": (
        sa.retry_after_days,
        [1.0, 1.0, 7.0, 0.0, 0.0, 1.0, 3.0, 2.5],
    ),
    "OUROBOROS_OA_REPASS_DAYS": (
        sa._repass_days,
        [30.0, 30.0, 7.0, 0.0, 0.0, 30.0, 3.0, 2.5],
    ),
    "OUROBOROS_EXTRACT_PAGES": (ea._extract_pages, [25, 25, 7, 1, 1, 25, 3, 25]),
    "OUROBOROS_SCRAPER_OVERLAP_PDFS": (ao._overlap_pdfs, [1, 1, 7, 0, 0, 1, 3, 1]),
    "OUROBOROS_SCRAPER_TAG_SUBBATCH": (
        ao._tag_lane_params,
        [(2, 3), (2, 3), (7, 3), (0, 3), (0, 3), (2, 3), (3, 3), (2, 3)],
    ),
    "OUROBOROS_PACK_WINDOW_TOKENS": (
        ca._pack_window_sizes,
        [(18000, 25000), (18000, 25000), (7, 25000), (1, 25000), (1, 25000),
         (18000, 25000), (3, 25000), (18000, 25000)],
    ),  # fmt: skip
}


@pytest.mark.parametrize("env", sorted(READERS))
def test_each_knob_reads_its_variable_at_call_time(env, monkeypatch):
    reader, expected = READERS[env]
    monkeypatch.delenv("OUROBOROS_VL_BACKEND", raising=False)
    got = []
    for value in VALUES:
        if value is None:
            monkeypatch.delenv(env, raising=False)
        else:
            monkeypatch.setenv(env, value)
        got.append(reader())
    assert got == expected


@pytest.mark.parametrize(
    "module, env, default, floor",
    [
        (ta, "OUROBOROS_TRANSLATE_CHUNKS", 8, 0),
        (ca, "OUROBOROS_CURATE_PAPERS", 1, 0),
        (ca, "OUROBOROS_WINDOW_REPAIR_ROUNDS", 2, 0),
        (tt, "OUROBOROS_TABLE_TRIAGE_TABLES", 4, 1),
    ],
)
def test_the_drain_budgets_floor_and_fall_back(
    module, env, default, floor, monkeypatch
):
    expected = [default, default, 7, floor, floor, default, 3, default]
    got = []
    for value in VALUES:
        if value is None:
            monkeypatch.delenv(env, raising=False)
        else:
            monkeypatch.setenv(env, value)
        got.append(drain_budget(env, default, floor=floor))
    assert got == expected
