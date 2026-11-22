"""diff_dose.py and corpus_diff's dose arm (§31l): the cells and their look-alikes, the quotas and the plan drawn from
either place, the held-out pairs, the probe's ask against the corpus's bytes, and a cell's change read by its minerals."""

from __future__ import annotations

import collections
import random

import pytest

import corpus_diff as D
import diff_dose as DD
import element_removal as ER
from test_corpus_diff import double

F = frozenset
NAMES = [f"M{i:02d}" for i in range(40)]
EL = {m: F({"O", "H"} if i % 2 else {"O", "Si"}) | F({"Cu"} if i % 5 == 0 else ()) for i, m in enumerate(NAMES)}
LV = {m: 500 if i % 3 else 1500 for i, m in enumerate(NAMES)}


def test_how_alike_two_band_sets_are():
    a = [(100.0, 1.0), (200.0, 0.8), (300.0, 0.5)]
    assert DD.band_overlap(a, a) == 1.0
    assert DD.band_overlap(a, [(104.0, 0.2), (205.0, 1.0), (900.0, 0.5)]) == pytest.approx(2 / 3)  # two of three within 8 cm-1, in both directions
    assert DD.band_overlap(a, [(700.0, 1.0)]) == 0.0 and DD.band_overlap(a, []) == 0.0
    assert DD.band_overlap(a, [(100.0, 1.0)]) == pytest.approx((1 / 3 + 1.0) / 2)  # the directions are averaged
    weak = [(100.0, 0.01), (500.0, 1.0), (600.0, 0.9)]
    assert DD.band_overlap(weak, [(100.0, 1.0)], top=2) == 0.0  # only the strongest count


def test_the_cells_are_one_draw_and_near_the_pool():
    cells = DD.pick_cells(NAMES, EL, LV, seed=3, arm=6, tries=50)
    every = [m for c in cells.values() for m in c]
    assert set(cells) == {"L", "N", "farL", "farN"} and len(every) == 24 == len(set(every)) and all(len(c) == 6 for c in cells.values())
    assert cells == DD.pick_cells(NAMES, EL, LV, seed=3, arm=6, tries=50) and cells != DD.pick_cells(NAMES, EL, LV, seed=4, arm=6, tries=50)
    target = DD.held_shares(NAMES, EL, ["O", "H", "Si", "Cu"])
    assert target == {"O": 1.0, "H": 0.5, "Si": 0.5, "Cu": 0.2}
    twin = lambda cs, a, b: max(abs(x - y) for x, y in zip(DD.held_shares(cs[a], EL, list(target)).values(), DD.held_shares(cs[b], EL, list(target)).values()))  # noqa: E731
    worst = lambda cs: max(*(DD.mismatch(c, EL, LV, target, 2 / 3) for c in cs.values()), twin(cs, "L", "farL"), twin(cs, "N", "farN"))  # noqa: E731
    assert worst(cells) <= worst(DD.pick_cells(NAMES, EL, LV, seed=3, arm=6, tries=1))  # more draws never pick a worse one: near the pool, and each lifted cell near its control
    assert DD.mismatch(NAMES, EL, LV, target, sum(v < DD.FLOOR for v in LV.values()) / 40) == 0


def test_each_lifted_mineral_gets_its_own_look_alike():
    peaks = {"A": [(100.0, 1.0), (200.0, 1.0)], "B": [(500.0, 1.0), (600.0, 1.0)], "a1": [(101.0, 1.0), (202.0, 1.0)], "a2": [(100.0, 1.0), (900.0, 1.0)], "b1": [(505.0, 1.0), (700.0, 1.0)]}
    assert DD.nearest(["A", "B"], ["a1", "a2", "b1"], peaks) == {"A": "a1", "B": "b1"}
    assert DD.nearest(["A", "B"], ["a1", "a2"], peaks) == {"A": "a1", "B": "a2"}  # no candidate twice: B takes what is left


def test_the_quotas_lift_one_place_and_spread_the_partners():
    cells = {"L": NAMES[:3], "N": NAMES[3:6]}
    pl, pn = DD.quotas(cells, NAMES, extra=10, spread=2)
    assert (pl["tag"], pl["by"], pn["tag"], pn["by"]) == ("L", "second", "N", "first")
    assert pl["follow"] == dict.fromkeys(NAMES[:3], 10) and set(pl["lead"]) == set(NAMES[3:]) and set(pl["lead"].values()) == {2}
    assert pn["lead"] == dict.fromkeys(NAMES[3:6], 10) and set(pn["follow"]) == set(NAMES) - set(NAMES[3:6]) and set(pn["follow"].values()) == {2}
    W = D.weights(NAMES, EL, 1.0, 3.0)
    get = lambda q: {m: q.get(m, 0) for m in NAMES}  # noqa: E731
    rows = D.plan(NAMES, W, get(pl["lead"]), get(pl["follow"]), {}, 1, by="second")
    second, first = collections.Counter(b for _, b in rows), collections.Counter(a for a, _ in rows)
    assert dict(second) == dict.fromkeys(NAMES[:3], 10) and max(first.values()) <= 2 and not set(first) & set(NAMES[:3]) and all(a != b for a, b in rows)
    rows = D.plan(NAMES, W, get(pn["lead"]), get(pn["follow"]), {}, 1, by="first")
    first, second = collections.Counter(a for a, _ in rows), collections.Counter(b for _, b in rows)
    assert dict(first) == dict.fromkeys(NAMES[3:6], 10) and max(second.values()) <= 2 and not set(second) & set(NAMES[3:6])
    barred = D.plan(NAMES, W, get(pl["lead"]), get(pl["follow"]), {NAMES[0]: set(NAMES[3:20])}, 1, by="second")
    assert not any(b == NAMES[0] and a in NAMES[3:20] for a, b in barred)  # a forbidden pair is drawn from neither place


def test_the_held_out_pairs_keep_each_cells_mineral_in_its_place():
    cells = {"L": NAMES[:2], "near": NAMES[2:4], "farL": NAMES[4:6], "N": NAMES[6:8], "farN": NAMES[8:10]}
    taken = {F((NAMES[0], NAMES[20]))}
    pairs = DD.held_out_pairs(cells, NAMES, D.weights(NAMES, EL, 1.0, 3.0), taken, seed=5, per=4)
    assert len(pairs) == 40 and len({F(p[:2]) for p in pairs}) == 40 and collections.Counter(p[2] for p in pairs) == dict.fromkeys(DD.CELLS, 4 * 2)
    inside = set(NAMES[:10])
    for named, left, cell, mineral in pairs:
        assert (left if cell in DD.LEFT_CELLS else named) == mineral and mineral in cells[cell]
        assert (named if cell in DD.LEFT_CELLS else left) not in inside  # the partner is a mineral of no cell
    assert not any(F(p[:2]) in taken for p in pairs) and pairs == DD.held_out_pairs(cells, NAMES, D.weights(NAMES, EL, 1.0, 3.0), taken, seed=5, per=4)
    for cell in DD.CELLS:  # thirty minerals of no cell, eight pairs a cell: no partner twice within a cell
        partners = [(named if cell in DD.LEFT_CELLS else left) for named, left, c, _ in pairs if c == cell]
        assert len(partners) == len(set(partners)) == 8
    many = DD.held_out_pairs({"L": NAMES[:2]}, NAMES[:6], D.weights(NAMES[:6], EL, 1.0, 3.0), set(), seed=5, per=4)
    assert len(many) == 8 and collections.Counter(p[1] for p in many) == {NAMES[0]: 4, NAMES[1]: 4}  # four partners for eight asks: a second round, no pair twice
    assert len({F(p[:2]) for p in many}) == 8


def test_the_probes_ask_is_the_corpus_row_and_scores_as_the_diff_read_does():
    import probe_xml7 as p7
    import schema_check as sc

    s = double()
    ask = D.dose_ask(s, cell="L", mineral="Malachite")
    row = D.diff_row(s, "x", random.Random(2))
    assert p7.fim(ask["doc"]) == p7.diff_prompt(s, ["Calcite"], D.left_bands(s, 1), "C Ca Cu H O")
    assert sc.rebuild({"prompt": p7.fim(ask["doc"]), "completion": ask["truth"]}) == sc.rebuild(row)
    assert (ask["read"], ask["taken"], ask["truth"], ask["cell"]) == ("C Ca Cu H O", "C Ca O", "C Cu H O", "L")
    right, short = ER.score_diff("C Cu H O", ask, p7.STOP), ER.score_diff("Cu H O", ask, p7.STOP)
    assert right["exact"] and right["held"] == ["C", "O"] == right["back"] and right["gone"] == ["Ca"] and right["false"] == []
    assert not short["exact"] and short["back"] == ["O"]  # carbon, shared with the first name, was not put back
    assert D.group_shares({"O": 9, "H": 1, "Cu": 2}, {"O": 10, "H": 4, "Si": 5, "Cu": 8, "Te": 2}) == {"O": 0.9, "H": 0.25, "Si Ca Al": 0.0, "the others": 0.2}


def test_a_cell_is_read_by_its_minerals_before_and_after():
    row = lambda m, exact, held=1, back=1, gone=1, false=0: {"mineral": m, "exact": exact, "held": ["O"] * held, "back": ["O"] * back, "gone": ["Ca"] * gone, "false": ["Ca"] * false}  # noqa: E731
    pre = [row("A", True), row("A", False), row("B", False), row("B", False), row("C", True), row("C", True)]
    post = [row("A", True), row("A", True), row("B", True), row("B", False), row("C", True), row("C", True), row("D", True)]  # D has no before: left out
    name, num, den = DD.READS[0]
    assert DD.by_mineral(pre, num, den) == {"A": 0.5, "B": 0.0, "C": 1.0}
    c = DD.change(pre, post, num, den)
    assert c[0] == pytest.approx(0.5) and c[1] == pytest.approx(5 / 6) and c[2] == pytest.approx(1 / 3) and c[5] == 3 and c[3] < c[2] < c[4]
    assert DD.by_mineral([row("A", True, held=0, back=0)], DD.READS[1][1], DD.READS[1][2]) == {}  # no decision of the kind: the mineral is not in the rate
    same = DD.change(pre, pre, num, den)
    assert DD.contrast(c, same)[0] == pytest.approx(1 / 3) and DD.contrast(c, None) is None
    assert DD.lifts((0.08, 0.02, 0.14)) == "EXPOSURE LIFTS THE ROW" and DD.lifts((0.08, -0.01, 0.17)) == "UNDECIDED" and DD.lifts((0.01, -0.02, 0.04)) == "NO LIFT"
    assert DD.lifts((0.03, 0.01, 0.06)) == "UNDECIDED" and DD.lifts(None) == "–"  # clear of zero but under the bar, and the bar not excluded
    assert DD.under((-0.05, -0.08, -0.02), DD.PRIOR, "yes", "no") == "yes" and DD.under((-0.05, -0.11, 0.01), DD.PRIOR, "yes", "no") == "no" and DD.under((-0.01, -0.02, -0.001), DD.PRIOR, "yes", "no") == "no"


def test_the_validation_series_by_cell(tmp_path):
    log = tmp_path / "train.log"
    log.write_text("step 1\n{'eval_xml_fim_loss': '1.166', 'eval_diff_L_loss': '0.412', 'eval_diff_farL_loss': '0.398', 'num_input_tokens_seen': 0}\n"
                   "{'loss': 1.0}\n{'eval_diff_L_loss': '0.300', 'eval_diff_farL_loss': '0.400', 'eval_diff_near_loss': '0.500', 'num_input_tokens_seen': 3276800}\n")
    assert DD.val_series(str(log)) == [{"step": 0, "L": 0.412, "farL": 0.398}, {"step": 100, "L": 0.3, "farL": 0.4, "near": 0.5}]
    assert DD.val_series(str(tmp_path / "none.log")) == []


def test_what_a_prior_would_leave_on_a_look_alike():
    stop = "<|extra_id_0|>"
    el = {"Twin": F({"Cu", "O", "S"}), "Near": F({"Cu", "H", "O"})}
    # the name took C Ca Cu H O S; the block (Near) holds Cu H O; the twin would leave Cu O S
    ask = lambda answer: {"mineral": "Near", "read": "C Ca Cu H O S", "taken": "C Ca Cu H O S", "truth": "Cu H O", "answer": answer}  # noqa: E731
    t = DD.twin_trace([ask("Cu H O"), ask("Cu O S"), ask("Cu O"), ask(stop), ask(None)], {"Near": "Twin"}, el, stop)
    assert (t["differ"], t["captured"]) == (5, 1)  # one answer is the twin's own line
    assert (t["own"], t["missed"]) == (5, 4)  # hydrogen, which the twin lacks, is missed by every answer but the right one
    assert (t["twin_gone"], t["twin_false"]) == (5, 1) and (t["rest_gone"], t["rest_false"]) == (10, 0)  # sulfur put back once; carbon and calcium never
    same = DD.twin_trace([ask("Cu H O")], {"Near": "Near"}, el, stop)
    assert same.get("differ", 0) == 0 and same.get("own", 0) == 0  # a twin with the same elements leaves no trace to read


def test_the_line_by_the_blocks_size_before_and_after():
    pre = [{"j": 1, "exact": False}, {"j": 2, "exact": True}, {"j": 3, "exact": False}, {"j": 4, "exact": True}]
    post = [{"j": 1, "exact": True}, {"j": 2, "exact": True}, {"j": 3, "exact": True}]  # ask 4 has no after: left out
    assert DD.by_block(pre, post, {1: 2, 2: 3, 3: 7, 4: 5}) == {"two or three bands": [2, 1, 2], "six and more": [1, 0, 1]}


def test_the_verdict_on_an_extension_for_every_mineral():
    assert DD.carries((0.57, 0.75, 0.18, 0.15, 0.21, 415)) == "THE EXTENSION CARRIES"
    assert DD.carries((0.57, 0.66, 0.09, 0.06, 0.12, 415)) == "THE EXTENSION CARRIES IN PART"  # over the part's bar, under the carry's
    assert DD.carries((0.57, 0.58, 0.01, -0.02, 0.04, 415)) == "THE EXTENSION DOES NOT CARRY" and DD.carries(None) == "–"
    assert DD.carries((0.57, 0.71, 0.14, -0.01, 0.29, 3)) == "THE EXTENSION CARRIES IN PART"  # at the bar but the interval is on zero
