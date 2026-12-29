"""dev/moe_stream/requant/matrix.py: an importance matrix read before it is used, and whether more text would move it.

A pass's saved copies are running sums, so the difference of two is the text between them. ``trend`` and ``halves`` read
them that way, and ``regret`` prices the noise that is left in what the quantiser writes. The files here are small ones
written with the same names llama-imatrix writes.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from gguf import GGMLQuantizationType, GGUFReader, GGUFWriter

MATRIX = Path(__file__).resolve().parents[2] / "dev/moe_stream/requant/matrix.py"
ATTN, SHARED, EXPERTS = "blk.1.attn_q.weight", "blk.1.ffn_up_shexp.weight", "blk.1.ffn_up_exps.weight"  # fmt: skip
#: A chunk's sum of squared inputs a column, for the two always-on tensors: four chunks of 100 tokens
CHUNKS = [
    {ATTN: [100.0, 200.0, 300.0], SHARED: [10.0, 10.0]},
    {ATTN: [120.0, 180.0, 300.0], SHARED: [30.0, 10.0]},
    {ATTN: [100.0, 220.0, 280.0], SHARED: [10.0, 10.0]},
    {ATTN: [80.0, 200.0, 320.0], SHARED: [10.0, 30.0]},
]
TOKENS = 100


@pytest.fixture
def matrix():
    spec = importlib.util.spec_from_file_location("requant_matrix", MATRIX)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write(path: Path, sums: dict, tokens: float, silent: tuple = (), counts: dict | None = None) -> None:  # fmt: skip
    """A matrix as llama-imatrix writes one: sums, counts and its statistics a tensor, the experts' among them."""
    w = GGUFWriter(str(path), "imatrix")
    w.add_string("general.type", "imatrix")
    w.add_array("imatrix.datasets", ["calibration.txt"])
    w.add_uint32("imatrix.chunk_size", TOKENS)
    experts = np.array([1.0, 2.0]) * tokens / TOKENS
    every = {**sums, EXPERTS: experts, **{n: [0.0, 0.0] for n in silent}}
    for name, v in every.items():
        w.add_tensor(f"{name}.in_sum2", np.array(v, dtype=np.float32))
        w.add_tensor(f"{name}.in_sum", np.array(v, dtype=np.float32) / 2)
        seen = (counts or {}).get(name, tokens)
        w.add_tensor(f"{name}.counts", np.array([seen], dtype=np.float32))
        w.add_tensor(f"{name}.stats", np.zeros(12, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _pass(d: Path, chunks: list = CHUNKS, ended: bool = True) -> Path:
    """A pass's directory: a copy after every chunk but the last, and the matrix itself where it has ended."""
    total = {n: np.zeros(len(v)) for n, v in chunks[0].items()}
    for k, chunk in enumerate(chunks, 1):
        for n, v in chunk.items():
            total[n] = total[n] + np.array(v)
        last = k == len(chunks)
        if last and not ended:
            break
        name = "matrix.gguf" if last else f"matrix.part.gguf.at_{2 * k}"
        _write(d / name, total, TOKENS * k)
    return d


def _read(path: Path) -> dict:
    return {t.name: np.array(t.data) for t in GGUFReader(str(path)).tensors}


# ── the copies of a pass ────────────────────────────────────────────────────


def test_a_copy_holds_what_its_counts_say_not_what_its_name_says(matrix, tmp_path):
    # llama-imatrix named Kimi's copy after one chunk at_2: the counts are the tokens
    copies = matrix.copies(_pass(tmp_path))
    assert [c.tokens for c in copies] == [100, 200, 300, 400]
    assert [c.path.name for c in copies][-1] == "matrix.gguf"


def test_the_tensor_collected_first_is_a_chunk_ahead_in_a_copy(matrix, tmp_path):
    # llama-imatrix saves a copy as the next chunk's first tensor is collected: Kimi's at_2 held 4,096 tokens of
    # blk.0's and 2,048 of every other tensor
    first = "blk.0.ffn_up.weight"
    rest = [{n: np.array(v) for n, v in c.items()} for c in CHUNKS]
    ahead = [np.array([1.0, 1.0]) * k for k in range(1, 5)]  # its own chunks
    for k in (1, 2, 3):
        held = {n: sum(c[n] for c in rest[:k]) for n in rest[0]}
        _write(tmp_path / f"matrix.part.gguf.at_{k + 1}", {**held, first: sum(ahead[: k + 1])}, TOKENS * k, counts={first: TOKENS * (k + 1)})  # fmt: skip
    _write(tmp_path / "matrix.gguf", {**{n: sum(c[n] for c in rest) for n in rest[0]}, first: sum(ahead)}, TOKENS * 4)  # fmt: skip
    read = matrix.copies(tmp_path)
    assert [c.tokens for c in read] == [100, 200, 300, 400]
    parts = matrix.groups(read)
    assert parts[0].counts[first] == 200 and parts[1].counts[first] == 100
    assert parts[1].sums[first] == pytest.approx(ahead[2])
    assert parts[1].sums[ATTN] == pytest.approx(CHUNKS[1][ATTN])
    # its last group is empty, and it is read where it has text on both sides
    assert parts[3].counts[first] == 0
    steps, added, halves = matrix.trend(tmp_path)
    assert first in steps[0].off and first not in added[2].off and first in halves.off


def test_the_copies_are_read_in_the_order_of_their_tokens(matrix, tmp_path):
    # at_10 sorts before at_2 as text
    d = _pass(tmp_path, CHUNKS * 3, ended=False)
    assert [c.tokens for c in matrix.copies(d)] == [100 * k for k in range(1, 12)]


def test_a_last_copy_as_long_as_the_matrix_is_no_text_of_its_own(matrix, tmp_path):
    d = _pass(tmp_path)
    (d / "matrix.part.gguf.at_8").write_bytes((d / "matrix.gguf").read_bytes())
    assert [c.tokens for c in matrix.copies(d)] == [100, 200, 300, 400]


def test_a_pass_without_copies_is_refused_by_name(matrix, tmp_path):
    _write(tmp_path / "matrix.gguf", CHUNKS[0], TOKENS)
    with pytest.raises(SystemExit) as stop:
        matrix.copies(tmp_path)
    assert "--save-every" in str(stop.value)


def test_the_text_between_two_copies_is_their_difference(matrix, tmp_path):
    groups = matrix.groups(matrix.copies(_pass(tmp_path)))
    assert [g.tokens for g in groups] == [100] * 4
    for g, chunk in zip(groups, CHUNKS):
        assert g.sums[ATTN] == pytest.approx(chunk[ATTN])
        assert g.sums[SHARED] == pytest.approx(chunk[SHARED])
    assert EXPERTS not in groups[0].sums  # the always-on part's alone


# ── trend ───────────────────────────────────────────────────────────────────


def test_a_step_is_a_copy_against_the_next(matrix, tmp_path):
    steps, _, _ = matrix.trend(_pass(tmp_path))
    # 100 tokens against 200: ATTN's columns 1.0 2.0 3.0 against 1.1 1.9 3.0, of a sum of 6.0
    first = steps[0]
    assert (first.tokens, first.against) == (100, 200)
    assert first.off[ATTN] == pytest.approx(0.2 / 6.0)
    # SHARED's 0.1 0.1 against 0.2 0.1, of a sum of 0.3
    assert first.off[SHARED] == pytest.approx(0.1 / 0.3)
    assert [(s.tokens, s.against) for s in steps] == [(100, 200), (200, 300), (300, 400)]  # fmt: skip


def test_the_text_added_is_read_as_a_matrix_of_its_own(matrix, tmp_path):
    _, added, _ = matrix.trend(_pass(tmp_path))
    # the second chunk alone (1.2 1.8 3.0) against the first copy (1.0 2.0 3.0)
    assert added[0].off[ATTN] == pytest.approx(0.4 / 6.0)
    assert (added[0].tokens, added[0].against) == (100, 100)


def test_the_halves_share_no_text(matrix, tmp_path):
    _, _, halves = matrix.trend(_pass(tmp_path))
    # chunks 1 and 3 against chunks 2 and 4, each 200 tokens: ATTN 1.0 2.1 2.9 against 1.0 1.9 3.1
    assert (halves.tokens, halves.against) == (200, 200)
    assert halves.off[ATTN] == pytest.approx(0.4 / 6.0)
    assert halves.off[SHARED] == pytest.approx(0.2 / 0.4)


def test_trend_says_the_worst_tensor_and_each_role(matrix, tmp_path, capsys):
    matrix.main(["trend", str(_pass(tmp_path))])
    said = capsys.readouterr().out
    assert "copies after 100, 200, 300, 400 tokens" in said
    assert "100 ->" in said and "HALVES (200 tokens against 200" in said
    assert f"worst 50.0 % ({SHARED})" in said
    assert "ffn_up_shexp (1): median 50.0 %" in said


def test_one_copy_is_too_few_to_read(matrix, tmp_path):
    with pytest.raises(SystemExit) as stop:
        matrix.trend(_pass(tmp_path, CHUNKS[:2], ended=False))
    assert "two copies" in str(stop.value)


# ── halves, written out for the quantiser ───────────────────────────────────


def test_each_half_is_a_matrix_of_alternate_groups(matrix, tmp_path):
    d = tmp_path / "pass"
    d.mkdir()
    _pass(d)
    a, b = tmp_path / "a.gguf", tmp_path / "b.gguf"
    matrix.main(["halves", str(d), str(a), str(b)])
    one, two = _read(a), _read(b)
    assert one[f"{ATTN}.in_sum2"] == pytest.approx([200.0, 420.0, 580.0])
    assert two[f"{ATTN}.in_sum2"] == pytest.approx([200.0, 380.0, 620.0])
    assert one[f"{ATTN}.in_sum"] == pytest.approx([100.0, 210.0, 290.0])
    assert one[f"{ATTN}.counts"] == pytest.approx([200.0])
    assert two[f"{SHARED}.counts"] == pytest.approx([200.0])
    # the experts' sums are divided as the rest: the quantiser reads what it is given
    assert one[f"{EXPERTS}.counts"] == pytest.approx([200.0])
    keys = GGUFReader(str(a)).fields
    assert keys["imatrix.datasets"].contents() == ["calibration.txt"]
    assert keys["general.type"].contents() == "imatrix"


def test_a_tensor_silent_in_a_half_is_left_out_of_that_half(matrix, tmp_path):
    d = tmp_path / "pass"
    d.mkdir()
    quiet = "blk.2.attn_q.weight"
    # heard in the second chunk only
    chunks = [{**c, quiet: [0.0, 0.0]} for c in CHUNKS]
    chunks[1] = {**chunks[1], quiet: [1.0, 2.0]}
    _pass(d, chunks)
    a, b = tmp_path / "a.gguf", tmp_path / "b.gguf"
    matrix.main(["halves", str(d), str(a), str(b)])
    assert f"{quiet}.in_sum2" not in _read(a) and f"{quiet}.counts" not in _read(a)
    assert _read(b)[f"{quiet}.in_sum2"] == pytest.approx([1.0, 2.0])


# ── regret ──────────────────────────────────────────────────────────────────

W = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])  # three outputs of two inputs


def _weights(path: Path, tensors: dict, kind=GGMLQuantizationType.F32) -> str:
    w = GGUFWriter(str(path), "llama")
    dtype = np.float16 if kind == GGMLQuantizationType.F16 else np.float32
    for name, v in tensors.items():
        w.add_tensor(name, np.array(v, dtype=dtype), raw_dtype=kind)
    w.add_tensor("blk.1.attn_norm.weight", np.ones(2, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return str(path)


def _case(tmp_path: Path, a_error, b_error, none_error=((0.5, 0.5),) * 3) -> list:
    """The files of a check on one tensor: its source in half precision, three ways of writing it, two matrices."""
    name = "blk.1.attn_q.weight"
    files = {
        "source": _weights(tmp_path / "s.gguf", {name: W}, GGMLQuantizationType.F16),
        "none": _weights(tmp_path / "n.gguf", {name: W + np.array(none_error)}),
        "a": _weights(tmp_path / "a.gguf", {name: W + np.array(a_error)}),
        "b": _weights(tmp_path / "b.gguf", {name: W + np.array(b_error)}),
    }
    # half A hears the first input most, half B the second
    _write(tmp_path / "ma.gguf", {name: [300.0, 100.0]}, TOKENS)
    _write(tmp_path / "mb.gguf", {name: [100.0, 300.0]}, TOKENS)
    return [x for k, p in files.items() for x in (f"--{k}", p)] + ["--ma", str(tmp_path / "ma.gguf"), "--mb", str(tmp_path / "mb.gguf")]  # fmt: skip


def test_gain_and_regret_are_weighted_by_the_judging_halfs_importance(matrix, tmp_path):
    # written with A: exact in the first input, 0.5 off in the second; with B the other way round
    args = _case(tmp_path, a_error=((0.0, 0.5),) * 3, b_error=((0.5, 0.0),) * 3)
    rows = matrix.regret(matrix.parser().parse_args(["regret", *args]))
    (row,) = rows
    # a column's squared error: none (0.75, 0.75), a (0, 0.75), b (0.75, 0); importance A (3, 1), B (1, 3)
    assert row.gain == pytest.approx((3.0 / 0.75 - 1, 3.0 / 0.75 - 1))
    assert row.regret == pytest.approx((2.25 / 0.75 - 1, 2.25 / 0.75 - 1))
    assert row.same == pytest.approx(0.0)
    assert row.name == "blk.1.attn_q.weight"


def test_a_noisy_matrix_is_told_to_extend_and_ends_in_failure(matrix, tmp_path, capsys):
    args = _case(tmp_path, a_error=((0.0, 0.5),) * 3, b_error=((0.5, 0.0),) * 3)
    with pytest.raises(SystemExit) as stop:
        matrix.main(["regret", *args])
    assert stop.value.code == 1
    said = capsys.readouterr().out
    assert "REGRET  median 200.00 %" in said and "EXTEND THE PASS" in said


def test_two_halves_that_write_the_same_are_settled(matrix, tmp_path, capsys):
    same = ((0.1, 0.1),) * 3
    matrix.main(["regret", *_case(tmp_path, a_error=same, b_error=same)])
    said = capsys.readouterr().out
    assert "SETTLED" in said and "EXTEND" not in said
    assert "REGRET  median 0.00 %" in said
    assert "SAME    median 100.0 %" in said


def test_a_tensor_left_as_it_was_is_not_judged(matrix, tmp_path):
    # the norm is F32 in every file: nothing was requantised there
    same = ((0.1, 0.1),) * 3
    args = _case(tmp_path, a_error=same, b_error=same)
    rows = matrix.regret(matrix.parser().parse_args(["regret", *args]))
    assert [r.name for r in rows] == ["blk.1.attn_q.weight"]


def test_layers_can_be_sampled(matrix, tmp_path):
    same = ((0.1, 0.1),) * 3
    args = _case(tmp_path, a_error=same, b_error=same)
    with pytest.raises(SystemExit) as stop:
        matrix.regret(matrix.parser().parse_args(["regret", *args, "--layers", "2,5"]))
    assert "no requantised tensor" in str(stop.value)


# ── what was there before ───────────────────────────────────────────────────


def test_compare_reads_the_always_on_statistics_of_two_passes(matrix, tmp_path, capsys):
    _write(tmp_path / "one.gguf", CHUNKS[0], TOKENS)
    _write(tmp_path / "two.gguf", CHUNKS[1], TOKENS)
    matrix.main(["compare", str(tmp_path / "one.gguf"), str(tmp_path / "two.gguf")])
    said = capsys.readouterr().out
    assert "2 live tensors of 2" in said and f"at worst ({SHARED})" in said


def test_clean_leaves_out_a_tensor_whose_input_was_zero(matrix, tmp_path, capsys):
    quiet = "blk.2.attn_q.weight"
    _write(tmp_path / "in.gguf", CHUNKS[0], TOKENS, silent=(quiet,))
    matrix.main(["clean", str(tmp_path / "in.gguf"), str(tmp_path / "out.gguf")])
    out = _read(tmp_path / "out.gguf")
    assert f"{quiet}.in_sum2" not in out and f"{ATTN}.in_sum2" in out
    assert quiet in capsys.readouterr().out
