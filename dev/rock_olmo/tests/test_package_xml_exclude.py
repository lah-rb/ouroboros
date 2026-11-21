"""package_xml (§31d): a mix may be fractional, and a continuation leaves out the prose its base corpus packed."""

from __future__ import annotations

import json

import pytest

import package_xml as P


def test_a_fractional_mix_parses_and_a_bad_sum_is_refused():
    assert P.parse_mix("62,20,6,12") == (62.0, 20.0, 6.0, 12.0)
    assert P.parse_mix("71.2,15.4,1.4,12") == (71.2, 15.4, 1.4, 12.0)
    with pytest.raises(SystemExit):
        P.parse_mix("70,20,6,12")


def test_used_doc_ids_reads_every_train_shards_index(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "train-000.idx.json").write_text(json.dumps([[["paper:1", 0, 10], ["x10:Q:mix:1:x9:slot:0", 10, 20]], [["replay:7", 0, 5]]]))
    (a / "val-xml_fim.idx.json").write_text(json.dumps([[["paper:val", 0, 3]]]))
    (b / "train-000.idx.json").write_text(json.dumps([[["ref:9", 0, 4]]]))
    assert P.used_doc_ids([str(a), str(b)]) == {"paper:1", "x10:Q:mix:1:x9:slot:0", "replay:7", "ref:9"}


def test_a_validation_row_that_names_its_set_is_packed_apart():
    rows = [{"val": False}, {"val": True}, {"val": True, "val_set": "diff_L"}, {}, {"val": True, "val_set": "diff_farN"}, {"val": True, "val_set": "diff_L"}]
    train, val, sets = P.split_rows(rows)
    assert train == [0, 3] and val == [1] and sets == {"diff_L": [2, 5], "diff_farN": [4]}
    assert P.split_rows([{"val": False}, {"val": True}]) == ([0], [1], {})  # no named set: the corpus packs as before
    with pytest.raises(SystemExit):
        P.split_rows([{"val": True, "val_set": "diff-L"}])  # a hyphen would cut the set's name where the trainer reads it
