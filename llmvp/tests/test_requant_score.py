"""dev/moe_stream/requant/score.py: which tokens a pass reads together.

A requantised part is scored in micro-batches, as a prompt is read. A routing lean is priced as a turn is written:
what comes before the first scored position in one micro-batch, then a token a pass, since what a lean favours is what
the tokens before left at hand.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCORE = Path(__file__).resolve().parents[2] / "dev/moe_stream/requant/score.py"
#: two chunks of eight tokens scored from position 4 on, and an answer of three tokens to a prompt of two
SEQS = [
    ("code", list(range(100, 108)), 4),
    ("code", list(range(200, 208)), 4),
    ("answers", [1, 2, 31, 32, 33], 1),
]


@pytest.fixture
def score():
    spec = importlib.util.spec_from_file_location("requant_score", SCORE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_chunks_are_read_together_in_micro_batches(score):
    groups = score.groups_of(SEQS, 16 * score.CHUNK // 8, False)
    assert groups == [[0, 1], [2]]
    (one,) = score.passes(SEQS, [0, 1], 2048, False)
    assert [(s, p) for s, p, _ in one] == [(s, p) for s in (0, 1) for p in range(8)]
    assert [len(x) for x in score.passes(SEQS, [0, 1], 6, False)] == [6, 6, 4]


def test_a_written_sequence_is_read_alone(score):
    assert score.groups_of(SEQS, 2048, True) == [[0], [1], [2]]


def test_a_written_chunk_is_a_prompt_and_then_a_token_a_pass(score):
    read = score.passes(SEQS, [0], 2048, True)
    # positions 0 to 4 as a prompt: the last of them is scored, as a prompt's last row chooses the first token
    assert [(p, t) for _, p, t in read[0]] == [(p, 100 + p) for p in range(5)]
    # then 5 and 6 alone; position 7 chooses nothing that is scored
    assert [[(p, t) for _, p, t in x] for x in read[1:]] == [[(5, 105)], [(6, 106)]]


def test_a_written_answer_begins_after_its_prompt(score):
    read = score.passes(SEQS, [2], 2048, True)
    assert [[p for _, p, _ in x] for x in read] == [[0, 1], [2], [3]]


def test_a_prompt_longer_than_the_micro_batch_is_read_in_several(score):
    read = score.passes(SEQS, [0], 2, True)
    assert [[p for _, p, _ in x] for x in read] == [[0, 1], [2, 3], [4], [5], [6]]


def test_every_scored_position_is_the_last_of_some_pass_or_in_the_prompt(score):
    for s, (_, ids, first) in enumerate(SEQS):
        scored = set(range(first, len(ids) - 1))
        read = {p for part in score.passes(SEQS, [s], 2048, True) for _, p, _ in part}
        assert scored <= read and max(read) == len(ids) - 2
