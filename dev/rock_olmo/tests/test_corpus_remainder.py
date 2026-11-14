"""corpus_remainder (§31e, r60): the remainder name row is the probe's own second-step prompt -- the second phase's
bands, the left elements, the name blank."""

from __future__ import annotations

import random

import corpus_remainder as R
import corpus_xml2 as x2
import probe_xml7 as p7

F = frozenset


def _sample(libs: bool):
    bands = [(200, 1.0, F({0})), (310, 0.4, F({0, 1})), (450, 0.3, F({1})), (620, 0.2, F({1})), (900, 0.6, F({0})), (1010, 0.1, F({1}))]
    return x2.Sample(bands, 1, True, [("Alphaite", "Ca C O"), ("Betaite", "Fe O S")], ["libs"] if libs else None, "mix2", {}, False)


def test_the_remainder_is_what_the_first_phase_does_not_own():
    s = _sample(False)
    assert [b for b, _, _ in R.remainder(s)] == [450, 620, 1010]  # the shared band goes with the first phase
    assert R.left_elements(s) is None and R.left_elements(_sample(True)) == "Fe S"


def test_the_row_is_the_chains_second_step_prompt_byte_for_byte(monkeypatch):
    monkeypatch.setattr(p7, "FORMAT", "xml8")  # the probe's format global, restored after the test
    for libs in (False, True):
        s = _sample(libs)
        row = R.remainder_row(s, "x8:Alphaite:rem:Betaite:7", random.Random(0), rem_share=0.75)
        assert row["completion"] == "Betaite" and row["phases"] == ["Betaite"] and row["bands_shown"] == [450, 620, 1010] and row["rem_leader"] == "Alphaite"
        assert row["kind"] == ("x10:elslot" if libs else "x10:slot") and row["ex_id"].endswith(f":{row['kind']}:1")
        # the probe's prompt for the same remainder: slot 1 on the remainder block with the left elements (PSM order)
        sub = p7.remainder_sample(s, [450, 620, 1010])
        probe = p7.slot_prompt8(sub, [], R.left_elements(s))
        pre, suf = probe.split("<|fim_suffix|>")
        pre, suf = pre.replace("<|fim_prefix|>", ""), suf.replace("<|fim_middle|>", "")
        assert pre in row["prompt"] and suf in row["prompt"]  # the same prefix and suffix bytes, in the row's own FIM order
        assert "Alphaite" not in row["prompt"] and "200" not in pre.split("<raman")[1]  # the first phase is nowhere in it


def test_no_row_under_the_floor():
    s = _sample(False)
    s.bands = [b for b in s.bands if b[0] not in (620, 1010)]  # the second phase keeps one band of its own
    assert R.remainder_row(s, "x8:a:rem:b:1", random.Random(0)) is None
