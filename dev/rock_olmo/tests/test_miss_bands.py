"""miss_bands.py (§31n): a wrong name's band set read on the block shown -- the set, a band on the block within a
tolerance, near a subset, the kind of fit, the place in the null, who an answer names, the registered rule, the
library read at once against the one-at-a-time count, and the tables over the records."""

from __future__ import annotations

import random

import miss_bands as MB

hit = lambda a, m: a.strip().lower() == m.lower()  # noqa: E731
STOP = "<|extra_id_0|>"


def test_a_minerals_set_is_its_strongest_bands_by_position():
    peaks = [(500.0, 0.2), (300.0, 1.0), (100.0, 0.2), (700.0, 0.6), (900.0, 0.1)]
    assert MB.band_set(peaks, 3) == [100.0, 300.0, 700.0]  # a tie in strength goes to the lower position
    assert MB.band_set(peaks) == [100.0, 300.0, 500.0, 700.0, 900.0]  # fewer than eight: all of them
    assert MB.floor_set(peaks) == [100.0, 300.0, 500.0, 700.0]  # 15 % of the strongest and more
    assert MB.floor_set([(10.0, 2.0), (20.0, 0.3), (30.0, 0.29)]) == [10.0, 20.0]


def test_a_band_is_on_the_block_within_the_tolerance():
    bands = [100.0, 205.0, 300.0]
    assert MB.on_block([95.0, 105.0, 210.0, 294.9, 306.0], bands, 5.0) == 3  # 95 and 105 and 210 are within 5; 294.9 and 306 are not
    assert MB.on_block([95.0, 105.0, 210.0, 294.9, 306.0], bands, 2.0) == 0
    assert MB.on_block([100.0], [], 5.0) == 0 and MB.on_block([], bands, 5.0) == 0
    assert MB.on_block([50.0, 400.0], bands, 5.0) == 0  # below the first band and above the last


def test_near_a_subset_is_all_but_one_band_and_all_of_a_short_set():
    assert MB.near(8, 8) and MB.near(7, 8) and not MB.near(6, 8)
    assert MB.near(3, 4) and not MB.near(2, 4)
    assert MB.near(3, 3) and not MB.near(2, 3) and MB.near(2, 2) and not MB.near(1, 2)  # under four bands: every one
    assert not MB.near(0, 0)


def test_the_kind_of_fit():
    assert MB.kind(8, 8, 7) == "one mineral's look-alike"
    assert MB.kind(8, 7, 4) == "pieced from several"
    assert MB.kind(8, 6, 6) == "half and more" and MB.kind(8, 4, 1) == "half and more"
    assert MB.kind(8, 3, 3) == "not on the block" and MB.kind(4, 1, 1) == "not on the block"


def test_the_place_in_the_null_counts_a_tie_half():
    assert MB.place(0.5, [0.0, 0.25, 0.5, 0.5, 1.0]) == (2 + 1.0) / 5
    assert MB.place(1.0, [0.0, 0.5]) == 1.0 and MB.place(0.0, [0.0, 0.5]) == 0.25
    assert MB.place(0.3, []) is None


def test_who_an_answer_names_at_a_step():
    names, still = ["Quartz", "Albite", "Calcite", "Pyrite"], ["Calcite"]  # two removed; pyrite's bands went with them
    w = lambda a: MB.who(a, names, 2, still, hit, STOP)  # noqa: E731
    assert w("Calcite") == "right" and w("Quartz") == "removed" and w("Pyrite") == "no band left"
    assert w("Baryte") == "outside" and w(STOP) == "stop" and w("") == "empty"
    assert MB.who("Albite", names, 0, names, hit, STOP) == "right"  # the whole block: any mineral of it


def test_lookup_reads_the_name_before_a_comma_or_a_bracket():
    lower = {"baryte": "Baryte"}
    assert MB.lookup("Baryte", lower) == "Baryte" and MB.lookup(" baryte, a sulfate", lower) == "Baryte" and MB.lookup("Baryte (Ba)", lower) == "Baryte"
    assert MB.lookup("Bary", lower) is None


def test_the_registered_rule():
    assert MB.verdict(0.60, 0.10, 0.99) == "LOOK-ALIKES"
    assert MB.verdict(0.60, 0.25, 0.99) == "PARTLY"  # over half, not three times the null
    assert MB.verdict(0.40, 0.01, 0.99) == "PARTLY"  # far over the null, under half
    assert MB.verdict(0.05, 0.04, 0.55) == "NOT ON THE BLOCK"
    assert MB.verdict(0.05, 0.04, 0.80) == "PARTLY"  # no subset, yet placed over three in four of the null
    assert MB.verdict(0.10, 0.04, 0.55) == "PARTLY"  # a random place, yet over twice the null's subsets
    assert MB.verdict(None, 0.1, 0.5) == "–"


def test_the_library_reads_every_mineral_as_the_one_at_a_time_count_does():
    rng = random.Random(3)
    sets = {f"m{i}": sorted(rng.uniform(100, 1500) for _ in range(rng.choice((2, 4, 8, 8)))) for i in range(60)}
    lib = MB.Library(sets)
    for tol in MB.TOLS:
        bands = sorted(float(rng.randint(100, 1500)) for _ in range(40))
        h = lib.hits(bands, tol)
        assert [int(x) for x in h] == [MB.on_block(sets[m], bands, tol) for m in lib.names]
        assert [bool(x) for x in lib.near(h)] == [MB.near(int(x), len(sets[m])) for x, m in zip(h, lib.names)]
        one = lib.hits(bands[:10], tol)
        assert [MB.KINDS[int(k)] for k in lib.kinds(h, one)] == [MB.kind(len(sets[m]), int(a), int(b)) for m, a, b in zip(lib.names, h, one)]
    assert int(lib.hits([], 5.0).sum()) == 0
    assert lib.index["m0"] == 0 and int(lib.size[lib.index["m7"]]) == len(sets["m7"])


INFO = {"lost": {}, "library": 1785, "with elements": 1666, "tier": 1500, "pool": 1666, "pool_high": 230}


def _rec(who, hits=None, one=None, size=8, **kw):
    null = {"share": 0.30, "kinds": [1, 9, 190, 800], "n": 1000, "near": {str(t): 0.01 for t in MB.TOLS}, "near_floor": 0.02, "line": 0.2, "near_line": 0.002, "top": 0.05}
    r = {"model": "r61", "form": "libs", "family": "first", "t": 0, "n": 7, "j": 0, "bands": 56, "left": 7, "who": who, "answer": "x", "guess": "X" if hits is not None else None,
         "ref": hits is not None, "names": ["A", "B"], "null": null, "alike": 10, "alike_line": 2}  # fmt: skip
    if hits is not None:
        r.update(size=size, hits={str(t): hits for t in MB.TOLS}, one={str(t): one for t in MB.TOLS}, floor=[hits, size], top=hits >= 7, place=0.9 if who == "outside" else None, line_ok=True, level=2000 if hits >= 7 else 500)
    return {**r, **kw}


def test_the_summary_reads_the_misses_against_the_null_on_their_own_blocks():
    recs = [_rec("right", 8, 8), _rec("right", 8, 8), _rec("outside", 8, 7), _rec("outside", 7, 3), _rec("outside", 4, 2), _rec("outside", 1, 1), _rec("outside"), _rec("stop")]
    s = MB.summary(recs)
    assert s["asks"] == 8 and s["outside"] == 5 and s["misses"] == 4  # one outside name has no reference spectrum
    assert s["near"] == 0.5 and s["share"] == (8 + 7 + 4 + 1) / 32 and s["null_near"] == 0.01 and s["times"] == 50.0
    assert s["kinds"] == [0.25, 0.25, 0.25, 0.25] and s["null_kinds"] == [0.001, 0.009, 0.19, 0.8]
    assert s["place"] == 0.9 and s["verdict"] == "LOOK-ALIKES" and s["right_near"] == 1.0
    assert MB.summary(recs, 2.0)["verdict"] is None  # the rule is read at the handheld tolerance alone
    empty = MB.summary([_rec("right", 8, 8)])
    assert empty["misses"] == 0 and empty["near"] is None and empty["verdict"] == "–"
    assert [r["who"] for r in MB.misses(recs)] == ["outside"] * 4 and len(MB.group(recs, who="right")) == 2


def test_the_report_writes_its_tables_from_the_records():
    recs = [_rec("right", 8, 8), _rec("outside", 8, 7), _rec("outside", 2, 1, model="r66"), _rec("right", 8, 8, model="r66", form="raman", family="remainder", j=2, bands=12)]
    text = MB.report(recs, INFO)
    assert text.startswith("# Do the wrong names fit the block?")
    for head in ("## The misses' sets on the block", "## What kind of fit", "## By the size of the block", "## By the tolerance", "## With LIBS", "## Is a block missed more", "## Some misses"):
        assert head in text, head
    assert "**LOOK-ALIKES**" in text and "**NOT ON THE BLOCK**" not in text
    no_line = {k: v for k, v in _rec("outside", 8, 7).items() if k not in ("alike_line", "line_ok")}  # a cleared ask whose line is used up shows none
    assert MB.alikes(no_line) == 10 and MB.alikes(_rec("right", 8, 8)) == 2 and MB.is_alike(no_line)
    assert MB.is_alike(_rec("outside", 8, 7)) and not MB.is_alike(_rec("outside", 8, 7, line_ok=False)) and not MB.is_alike(_rec("outside", 4, 2)) and not MB.is_alike(_rec("stop"))
    assert "## Is a block missed more" in MB.report([no_line, _rec("right", 8, 8)], INFO)
    assert MB.binned(0, MB.ALIKE_BINS) == "none" and MB.binned(7, MB.ALIKE_BINS) == "6 – 10" and MB.binned(40, MB.BAND_BINS) == "33 and more"


def test_the_other_direction_counts_the_bands_shown_that_a_mineral_explains():
    lib = MB.Library({"a": [100.0, 200.0, 300.0], "b": [104.0, 500.0], "c": []})
    assert [int(x) for x in lib.covers([101.0, 198.0, 400.0], 5.0)] == [2, 1, 0]  # a explains two of the three shown, b one
    assert [int(x) for x in lib.covers([101.0, 103.0], 5.0)] == [2, 2, 0]  # two shown bands on one band of the mineral both count
    assert [int(x) for x in lib.covers([], 5.0)] == [0, 0, 0]


def test_the_reads_made_after_the_numbers_are_marked_and_split_at_the_median():
    lo, hi = MB.halves([{"x": 1}, {"x": 2}, {"x": 2}, {"x": 9}], lambda r: r["x"])
    assert [r["x"] for r in lo] == [1, 2, 2] and [r["x"] for r in hi] == [9] and MB.halves([], len) == ([], [])
    last = _rec("outside", 2, 2, family="remainder", j=6, left=1, bands=5, cover=[4, 5])
    last["null"] = {**last["null"], "cover": 0.2, "explains": 0.001}
    recs = [_rec("right", 8, 8), _rec("outside", 8, 7), _rec("outside", 2, 1), last, _rec("right", 8, 8, family="remainder", j=6, left=1, bands=5)]
    text = MB.after(recs, INFO)
    assert text.lstrip().startswith("# Read after the numbers (not registered)")
    for head in ("## Is the wrong name on the block's strongest band?", "## The last mineral left", "## At a fixed size", "## Are the wrong names the well-trained minerals?"):
        assert head in text, head
    row = next(x for x in text.splitlines() if x.startswith("| r61 | with LIBS | the first name on the whole block | 2 | **50.0**"))
    assert "| 5.0 | 10.0 |" in row and row.endswith("| 100.0 |")  # one of the two wrong names sits on the strongest band: ten times the null's 5 %; the right name does
    assert "| r61 | with LIBS | 2 | 50.0 | 1 | 80.0 | **100.0** | 20.0 · 0.1 | 5.0 |" in text  # the last one left: four of the five bands shown explained
    assert MB.report(recs, INFO).count("# Read after the numbers (not registered)") == 1
