"""dev/effort_line/head_padding_arms.py, without a model: the forms each arm compares are the template's and the other's, and the readings
are what they say. The run itself needs a model that fits the cards."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from conftest import kimi_template, make_config

from formats.registry import get_renderer

SCRIPT = Path(__file__).resolve().parents[2] / "dev/effort_line/head_padding_arms.py"
F = "<|reserved_token_163592|>"


@pytest.fixture
def arms(monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location("head_padding_arms", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pairs(arms, family, ask="Q"):
    r = get_renderer(family).for_config(make_config({"family": family}))
    # what Kimi's vocabulary counts (formats/kimi3.yaml), and the Qwen 3.8 27B's (test_hybrid_head_swap.py)
    need = {"kimi3": {"": 68, "max": 1}, "qwen38": {"": 38, "Reasoning effort is set to low": 12}}  # fmt: skip
    return r, arms.pairs(
        r, ask, lambda p: need.get(family, {}).get(p.line.split(".")[0], 0)
    )


def _messages(arms, *more):
    return [
        {"role": "system", "content": arms.PERSONA},
        *more,
        {"role": "user", "content": "Q"},
    ]


def test_kimis_arms_stand_on_the_templates_bytes(arms):
    _, got = _pairs(arms, "kimi3")
    assert set(got) == set(arms.ARMS)
    assert [a for a, v in got.items() if isinstance(v, str)] == ["low_filler"]
    got.pop("low_filler")  # low has as many tokens as high
    text = {arm: tuple(map(arms.text_of, pair)) for arm, pair in got.items()}
    on, off = {"thinking_effort": "max"}, {"thinking": False}
    assert text["max_filler"][0] == kimi_template(_messages(arms), **on)
    for arm in ("off_fillers", "empty_think", "gate_only"):
        assert text[arm][0] == kimi_template(_messages(arms), **off)
    earlier = [
        {"role": "user", "content": arms.EARLIER[0]},
        {"role": "assistant", "content": arms.EARLIER[1]},
    ]
    assert text["mixed"][0] == kimi_template(_messages(arms, *earlier), **on)


def test_qwens_filler_arms_ask_each_padded_head(arms):
    _, got = _pairs(arms, "qwen38")
    filler = "<|audio_pad|>"
    for arm, n, effort in (("max_filler", 38, "medium"), ("low_filler", 12, "low")):
        template, other = map(arms.text_of, got[arm])
        assert other.count(filler) == n and other.replace(filler, "") == template
        assert ("set to low" in template) is (effort == "low")
        assert "set to xhigh" not in template and got[arm].other.thinks
    template, other = map(arms.text_of, got["off_fillers"])
    assert other.count(filler) == 38 and not got["off_fillers"].other.thinks


def test_kimis_other_forms_differ_by_what_the_arm_names(arms):
    _, got = _pairs(arms, "kimi3")
    got.pop("low_filler")
    text = {arm: tuple(map(arms.text_of, pair)) for arm, pair in got.items()}
    for arm, n in (("max_filler", 1), ("off_fillers", 68)):
        template, other = text[arm]
        assert other.count(F) == n and other.replace(F, "") == template
    empty = "<|open|>think<|sep|><|close|>think<|sep|><|open|>response<|sep|>"
    assert text["empty_think"][1].endswith('role="assistant"<|sep|>' + empty)
    assert text["gate_only"][1].endswith(
        'role="assistant"<|sep|><|open|>response<|sep|>'
    )
    assert (
        "thinking_effort=max" in text["empty_think"][1]
        and "thinking_effort=max" in text["gate_only"][1]
    )
    template, other = text["mixed"]
    assert template.replace("<|open|>think<|sep|><|close|>think<|sep|>", "") == other
    thinks = [got[a].other.thinks for a in arms.ARMS if a in got]
    assert thinks == [True, False, False, False, True]


def test_laguna_can_be_asked_question_two(arms):
    """Its template, too, writes earlier think elements by the current request; its head states no effort, so it needs no filler."""
    _, got = _pairs(arms, "laguna")
    assert (
        "no head filler" in got["max_filler"] and "no head filler" in got["off_fillers"]
    )
    template, other = map(arms.text_of, got["mixed"])
    assert "<assistant><think></think>" + arms.EARLIER[1] in template
    assert "<assistant></think>" + arms.EARLIER[1] in other
    assert arms.text_of(got["empty_think"].other).endswith("<assistant><think></think>")
    assert "today's form is the template's" in got["gate_only"]


def test_a_family_that_drops_reasoning_has_no_such_arms(arms):
    _, got = _pairs(arms, "gemma")
    assert all(isinstance(v, str) for v in got.values())


def test_the_distance_is_kl_over_the_continuation(arms):
    p = np.log(np.array([[0.5, 0.25, 0.25], [0.1, 0.8, 0.1]], np.float32))
    q = np.log(np.array([[0.25, 0.5, 0.25], [0.1, 0.8, 0.1]], np.float32)) + 3
    got = arms.distance(p, q, [0, 1])
    want = 0.5 * np.log(2) + 0.25 * np.log(0.5)
    assert got["kl"] == pytest.approx(want / 2) and got["kl_first"] == pytest.approx(
        want
    )
    assert got["first"] == 50 and got["nats"] == pytest.approx(np.log(0.5) / 2)
    assert arms.distance(p, p, [0, 1])["kl"] == 0


def test_a_broken_tag_is_seen(arms):
    _, got = _pairs(arms, "kimi3")
    thinking, answering = got["max_filler"].other, got["off_fillers"].other
    close = "<|close|>response<|sep|><|close|>message<|sep|>"
    good = "why<|close|>think<|sep|><|open|>response<|sep|>six minutes" + close

    def read(raw, form, ended=True):
        return arms.reading(raw, form, "kimi3", ended, F)

    assert (
        read(good, thinking)["tags_whole"]
        and read(good, thinking)["answer"] == "six minutes"
    )
    cut = read("why should", thinking, ended=False)
    assert cut["tags_whole"] and not cut["ended"]  # --gen cut it: nothing broken so far
    assert not read("why should", thinking)[
        "tags_whole"
    ]  # it ended itself without an answer
    assert not read("why<|close|>think<|sep|>six minutes" + close, thinking)[
        "tags_whole"
    ]
    assert not read("six" + F + " minutes" + close, answering)["tags_whole"]
    assert read("six minutes" + close, answering)["tags_whole"]


class _Model:
    """Greedy, it writes 5, 6, then the end (0), whatever was asked; a filler (9) in the prompt shifts its logits."""

    def token_is_eog(self, t):
        return t == 0


class _Context:
    def __init__(self):
        self.text, self.decodes = [], []

    def memory_clear(self):
        self.text = []

    def decode(self, batch):
        assert any(w for *_, w in batch.rows), "a decode that asks no row"
        assert [p for _, p, _ in batch.rows] == list(
            range(len(self.text), len(self.text) + len(batch.rows))
        )
        self.start = len(self.text)
        self.text += [t for t, _, _ in batch.rows]
        self.decodes.append(len(batch.rows))
        return 0

    def logits_ith(self, j):
        t = self.text[self.start + j]
        out = np.zeros(10, np.float32)
        out[{5: 6, 6: 0}.get(t, 5)] = 4 if 9 in self.text else 8
        return out


def test_the_reader_writes_and_reads_behind_a_prompt(arms, monkeypatch):
    import ouro_llama.core as core

    class Batch:
        def __init__(self, *a):
            self.rows = []

        def reset(self):
            self.rows = []

        def add_token(self, t, pos, seqs, want):
            self.rows.append((t, pos, want))

    monkeypatch.setattr(core, "Batch", Batch)
    c = _Context()
    r = arms.Reader(_Model(), c, 64, 4)
    ids, ended = r.write([1, 2, 3, 1, 2], 10)
    assert (ids, ended) == ([5, 6, 0], True) and c.decodes == [4, 1, 1, 1]
    p = r.behind([1, 2, 3, 1, 2], ids)
    assert p.argmax(1).tolist() == ids  # the rows that chose the continuation
    np.testing.assert_array_equal(p, r.behind([1, 2, 3, 1, 2], ids, cut=2))
    assert arms.distance(p, r.behind([1, 9, 3], ids), ids)["kl"] > 0.01
