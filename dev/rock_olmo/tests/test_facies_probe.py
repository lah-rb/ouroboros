"""facies_probe.py (§31m): an answer judged against the owners of the strongest band and the rock's minerals, the
asks grouped by the sample's size, and the report's tables."""

from __future__ import annotations

import facies_probe as FP

hit = lambda a, m: a.strip().lower() == m.lower()  # noqa: E731
STOP = "<|extra_id_0|>"
ASK = {"first": "Quartz", "candidates": ["Calcite", "Quartz"], "phases": ["Quartz", "Calcite", "Pyrite", "Baryte"], "source": "mrds", "libs": True}


def test_an_answer_against_the_strongest_bands_owners_and_the_rock():
    assert FP.judge("Quartz", ASK, hit, STOP) == {"right": True, "trained": True, "in_rock": True, "stop": False}
    assert FP.judge("calcite", ASK, hit, STOP) == {"right": True, "trained": False, "in_rock": True, "stop": False}  # the band is shared: either owner is right
    assert FP.judge("Pyrite", ASK, hit, STOP) == {"right": False, "trained": False, "in_rock": True, "stop": False}  # a mineral of the rock, not the first
    assert FP.judge("Galena", ASK, hit, STOP) == {"right": False, "trained": False, "in_rock": False, "stop": False}
    assert FP.judge(STOP, ASK, hit, STOP) == {"right": False, "trained": False, "in_rock": False, "stop": True}
    assert FP.judge(None, ASK, hit, STOP)["right"] is False and FP.judge("", ASK, hit, STOP)["stop"] is False


def test_the_asks_by_the_samples_size_and_the_tables():
    assert [FP.size({"phases": ["a"] * n}) for n in (3, 4, 5, 6, 9)] == ["three minerals", "four", "five", "six and more", "six and more"]
    rows = [{"source": "mrds", "right": True, "in_rock": True, "stop": False}, {"source": "mrds", "right": False, "in_rock": True, "stop": False},
            {"source": "cgi", "right": False, "in_rock": False, "stop": True}]  # fmt: skip
    assert FP.table(rows, lambda r: r["source"]) == {"mrds": [2, 1, 2, 0], "cgi": [1, 0, 0, 1]}
    assert FP.pct(1, 4) == "25.0" and FP.pct(0, 0) == "–"
    assert FP.report(["a label with no rows on file"]).startswith("# The facies first-name probe")


def test_a_pooled_group_pairs_every_ask_of_every_source(monkeypatch):
    """An ask's number starts again in every source: the paired column of a row that pools sources reads them all."""
    row = lambda source, j, right, libs=True: {"source": source, "j": j, "right": right, "in_rock": right, "stop": False, "libs": libs, "phases": ["a", "b", "c"]}  # noqa: E731
    pre = [row("georoc", 0, False), row("georoc", 1, False), row("mrds", 0, True), row("mrds", 1, True)]
    post = [row("georoc", 0, True), row("georoc", 1, True), row("mrds", 0, True), row("mrds", 1, True)]
    assert sorted(FP.by_item(pre)) == [("georoc", 0), ("georoc", 1), ("mrds", 0), ("mrds", 1)]
    assert FP.by_item([{"source": "cgi"}, {"source": "cgi"}]).keys() == {("cgi", 0), ("cgi", 1)}  # rows without a number: their place
    monkeypatch.setattr(FP.ER, "read_jsonl", lambda p: pre if p.endswith("_pre.jsonl") else post)
    text = FP.report(["pre", "post"])
    cell = lambda group: next(x for x in text.split("## by source")[1].split("##")[0].splitlines() if x.startswith(f"| {group} |")).split("|")[-2].strip()  # noqa: E731
    assert cell("GEOROC norms (held-out analyses)").startswith("+100.0")
    assert cell("USGS deposits (held-out deposits)").startswith("+0.0")
    assert cell("all").startswith("+50.0")  # all four asks: keyed by the number alone it read the last source's two (+0.0)
