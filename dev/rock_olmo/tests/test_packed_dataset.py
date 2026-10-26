"""packed_dataset: a block whose pads are a suffix carries an all-ones attention mask (causal attention never lets a
real token see them, and a padding mask costs SDPA its flash kernel, 2026-10-26); a pad anywhere else keeps the exact
mask; labels are -100 wherever the block's mask says a token does not train, pads included."""

import json

import numpy as np
import pytest

import packed_dataset as PD

torch = pytest.importorskip("torch")

SEQ = 8


def _write(tmp_path, blocks, masks=None):
    ids = np.array(blocks, dtype="<u4")
    ids.tofile(tmp_path / "train-000.bin")
    if masks is not None:
        np.array(masks, dtype="u1").tofile(tmp_path / "train-000.mask.bin")
    (tmp_path / "manifest.json").write_text(json.dumps({"seq": SEQ}))
    return PD.PackedDataset(str(tmp_path), prefix="train", seq=SEQ)


def test_trailing_pads_give_an_all_ones_mask_and_untrained_labels():
    P = PD.PAD_ID
    assert PD.attention_mask_for(np.array([5, 6, 7, P, P, P, P, P])).tolist() == [1] * 8
    assert PD.attention_mask_for(np.array([5, 6, 7, 8, 9, 10, 11, 12])).tolist() == [1] * 8
    assert PD.attention_mask_for(np.array([5, P, 7, 8, 9, 10, 11, P])).tolist() == [1, 0, 1, 1, 1, 1, 1, 0]


def test_dataset_rows_use_the_block_mask_for_labels_and_the_suffix_rule_for_attention(tmp_path):
    P = PD.PAD_ID
    ds = _write(tmp_path, [[5, 6, 7, 8, P, P, P, P], [5, P, 7, 8, 9, 10, 11, P]], masks=[[0, 0, 1, 1, 0, 0, 0, 0], [1, 0, 1, 1, 1, 1, 1, 0]])
    row = ds[0]
    assert row["attention_mask"].tolist() == [1] * 8
    assert row["labels"].tolist() == [-100, -100, 7, 8, -100, -100, -100, -100]  # the prompt and the pads do not train
    assert row["input_ids"].tolist() == [5, 6, 7, 8, P, P, P, P]
    assert ds[1]["attention_mask"].tolist() == [1, 0, 1, 1, 1, 1, 1, 0]  # an interior pad keeps the exact mask
    assert ds[1]["labels"].tolist() == [5, -100, 7, 8, 9, 10, 11, -100]


def test_without_a_mask_file_pads_alone_are_untrained(tmp_path):
    P = PD.PAD_ID
    row = _write(tmp_path, [[5, 6, 7, P, P, P, P, P]])[0]
    assert row["labels"].tolist() == [5, 6, 7, -100, -100, -100, -100, -100]
    assert row["attention_mask"].tolist() == [1] * 8
    batch = PD.collate([row, row])
    assert batch["input_ids"].shape == (2, SEQ) and batch["attention_mask"].dtype == torch.int64
