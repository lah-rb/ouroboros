"""onboarding/draft_scheme.py (llmvp.py --draft-scheme; llmvp/dev/draft_scheme.py
until 2026-12-10): reading a step profile and choosing a scheme
(2026-11-29). The owner: "Could you build the plumbing generally so that we
could measure any model on any machine and find a scheme for the setup?"

Only the reading is tested here; the phases boot a model."""

from __future__ import annotations

import json

import pytest

from onboarding import draft_scheme as ds


def _cell(askers, block, bins, by_block=None, warm=False):
    """A sweep cell with profile bins {(w, k): (steps, tokens, seconds)}."""
    prof = {
        f"{w},{k}": {"steps": n, "tokens": t, "rows": n * w * (k + 1), "seconds": s}
        for (w, k), (n, t, s) in bins.items()
    }
    c = {"askers": askers, "block": block, "profile": prof, "by_block": by_block or {}}
    if warm:
        c["warm"] = True
    return c


def _phase(cells, checks=()):
    return {"config": "x", "cells": list(cells), "checks": list(checks)}


def test_choose_takes_the_fastest_block_that_beats_standing_down_by_the_margin():
    table = ds.profile_table([_phase([
        _cell(1, 0, {(1, 0): (100, 100, 5.0)}),   # 20 tok/s
        _cell(1, 3, {(1, 3): (100, 290, 10.6)}),  # 27.4
        _cell(1, 1, {(1, 1): (100, 183, 9.0)}),   # 20.3: under the margin
        _cell(2, 0, {(2, 0): (100, 200, 9.0)}),   # 22.2
        _cell(2, 1, {(2, 1): (100, 366, 13.0)}),  # 28.2
        _cell(2, 3, {(2, 3): (100, 580, 25.0)}),  # 23.2
        _cell(4, 0, {(4, 0): (100, 400, 12.0)}),  # 33.3
        _cell(4, 1, {(4, 1): (100, 732, 22.5)}),  # 32.5: loses
    ])])  # fmt: skip
    got = ds.choose(table, [0, 1, 3], margin=0.03)
    assert got["scheme"] == [
        3,
        1,
    ], "four writing drafts nothing, so the list ends at two"
    assert got["picks"][4]["block"] == 0
    assert got["picks"][1]["against_standing_down"] == pytest.approx(1.368, abs=0.001)
    assert got["guessed"] == []


def test_a_block_within_the_margin_is_not_taken():
    table = ds.profile_table([_phase([
        _cell(1, 0, {(1, 0): (100, 100, 5.0)}),
        _cell(1, 1, {(1, 1): (100, 102, 5.0)}),  # 2% better
    ])])  # fmt: skip
    assert ds.choose(table, [0, 1], 0.03)["scheme"] == []
    assert ds.choose(table, [0, 1], 0.01)["scheme"] == [1]


def test_an_unmeasured_load_takes_the_smaller_block_of_its_neighbours():
    table = ds.profile_table([_phase([
        _cell(1, 0, {(1, 0): (100, 100, 5.0)}),
        _cell(1, 4, {(1, 4): (100, 340, 10.0)}),
        _cell(3, 0, {(3, 0): (100, 300, 10.0)}),
        _cell(3, 1, {(3, 1): (100, 550, 12.0)}),
    ])])  # fmt: skip
    got = ds.choose(table, [0, 1, 4], 0.03)
    assert got["scheme"] == [4, 1, 1] and got["guessed"] == [2]


def test_cells_with_too_few_steps_and_the_warm_answer_are_not_read():
    table = ds.profile_table([_phase([
        _cell(1, 3, {(1, 3): (500, 5000, 1.0)}, warm=True),
        _cell(1, 0, {(1, 0): (100, 100, 5.0)}),
        _cell(1, 3, {(1, 3): (ds.MIN_STEPS - 1, 400, 1.0)}),
    ])])  # fmt: skip
    assert table[(1, 3)]["steps"] == ds.MIN_STEPS - 1, "the warm cell is left out"
    assert ds.choose(table, [0, 3], 0.03)["scheme"] == []


def test_bins_of_the_same_load_pool_across_cells():
    """A stretch of four askers leaves steps with three writing in its tail:
    they count with the three-asker stretch's own."""
    table = ds.profile_table([_phase([
        _cell(3, 1, {(3, 1): (60, 300, 3.0)}),
        _cell(4, 1, {(4, 1): (100, 700, 7.0), (3, 1): (20, 100, 1.0)}),
    ])])  # fmt: skip
    assert table[(3, 1)]["steps"] == 80 and table[(3, 1)]["tokens"] == 400
    assert table[(3, 1)]["tokens_per_second"] == pytest.approx(100.0)


def test_the_report_writes_the_tables_the_scheme_and_the_config_lines(tmp_path):
    hist4 = {
        "4": {"verify_steps": 10, "accepted": 20, "accepted_hist": [2, 2, 2, 2, 2]},
        # a stream near its budget drafted one: not the block the cell asked for
        "1": {"verify_steps": 3, "accepted": 3, "accepted_hist": [0, 3]},
    }
    drafter = _phase(
        [
            _cell(1, 0, {(1, 0): (100, 100, 5.0)}),
            _cell(1, 4, {(1, 4): (100, 300, 10.0)}, by_block=hist4),
            _cell(2, 0, {(2, 0): (100, 200, 8.0)}),
            _cell(2, 4, {(2, 4): (100, 600, 30.0)}, by_block=hist4),
        ],
        checks=[
            {"check": "chosen", "scheme": [4], "askers": 1, "tokens_per_second": 29.0},
            {
                "check": "standing down",
                "scheme": [0],
                "askers": 1,
                "tokens_per_second": 19.0,
            },
        ],
    )
    plain = _phase(
        [_cell(1, 0, {(1, 0): (100, 105, 5.0)}) | {"tokens_per_second": 20.5}]
    )
    got = ds.report(tmp_path, plain, drafter, 0.03)
    assert got["scheme"] == [4]
    assert set(got["acceptance_by_block"]) == {"4"}, "each cell's own block only"
    saved = json.loads((tmp_path / "scheme.json").read_text())
    assert saved["scheme"] == [4] and "1,4" in saved["profile"]
    text = (tmp_path / "scheme.md").read_text()
    assert "speculative_scheme: [4]" in text and "speculative_n_max: 4" in text
    assert "| 4 | 50% | 3.00 | 80%, 60%, 40%, 20% |" in text
    assert "| 1 | 29.0 (1.53x) | 19.0 | 20.5 |" in text
    assert "| 1 | 21.0 | 20.0 | 1.50x (5) |" in text


def test_no_block_paying_says_to_leave_the_drafter_out(tmp_path):
    drafter = _phase([
        _cell(1, 0, {(1, 0): (100, 100, 5.0)}),
        _cell(1, 2, {(1, 2): (100, 100, 6.0)}),
    ])  # fmt: skip
    got = ds.report(tmp_path, None, drafter, 0.03)
    assert got["scheme"] == [] and "leave the drafter out" in got["report"]


def test_prompts_from_text_json_jsonl_and_a_gold_file_by_id(tmp_path):
    (tmp_path / "p.txt").write_text("one\n\ntwo\n")
    assert ds.load_prompts(str(tmp_path / "p.txt"), "") == ["one", "two"]
    (tmp_path / "p.json").write_text(json.dumps(["a", "b"]))
    assert ds.load_prompts(str(tmp_path / "p.json"), "") == ["a", "b"]
    gold = [{"id": "Q1", "question": "first?"}, {"id": "Q2", "question": "second?"}]
    (tmp_path / "g.json").write_text(json.dumps(gold))
    assert ds.load_prompts(str(tmp_path / "g.json"), "Q2,Q1") == ["second?", "first?"]
    with pytest.raises(SystemExit, match="Q9"):
        ds.load_prompts(str(tmp_path / "g.json"), "Q1,Q9")
    (tmp_path / "p.jsonl").write_text('{"prompt": "x"}\n{"prompt": "y"}\n')
    assert ds.load_prompts(str(tmp_path / "p.jsonl"), "") == ["x", "y"]
    assert ds.load_prompts(None, "") == ds.GENERIC


def test_the_drafter_counts_of_a_cell_are_the_difference_of_two_readings():
    was = {"3": {"verify_steps": 10, "accepted": 12, "accepted_hist": [1, 2, 3, 4]}}
    now = {
        "3": {"verify_steps": 15, "accepted": 20, "accepted_hist": [1, 3, 5, 6]},
        "1": {"verify_steps": 4, "accepted": 3, "accepted_hist": [1, 3]},
    }
    got = ds._diff_blocks(now, was)
    assert got["3"] == {"verify_steps": 5, "accepted": 8, "accepted_hist": [0, 1, 2, 2]}
    assert got["1"]["verify_steps"] == 4
    assert ds._diff_blocks(was, was) == {}


def test_the_ring_check_refuses_only_what_the_engine_would_not_draft():
    """A model with recurrent state cuts a draft's rejected rows only inside
    its rollback ring, so the ring must be longer than the block; a windowed
    cache (restricted, no recurrent state) drafts without a ring, its cuts
    checked against the window. One rule (CacheProfile.draft_refusal) for the
    engine's _draft_for and this tool's drafter phase."""
    import dataclasses

    from inference.batched_engine import CacheProfile

    windowed = CacheProfile(restricted=True, swa_window=1024)
    assert windowed.draft_refusal(3) is None
    hybrid = CacheProfile(restricted=True, recurrent=True, rs_ring=3)
    assert "cannot hold a block of 3" in hybrid.draft_refusal(3)
    assert dataclasses.replace(hybrid, rs_ring=4).draft_refusal(3) is None
    assert CacheProfile().draft_refusal(3) is None
