"""The session-history gate's CPU side (llmvp.py --session-history-gate, onboarding/session_history_gate.py).

The gate measures, on a config's own model, that a session's history is its lab's template's (2026-12-14). Its
verdict arm runs here for real over every banked template; the GPU arms (stream, state) and the server arm (cost)
are pinned through their pure parts: what is normalised, how an envelope is judged, the record and its comparison,
the arguments, the worker hand-off and the sampler tap.
"""

from __future__ import annotations

import json
import logging
import re
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from conftest import schema_config  # noqa: E402

LLMVP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LLMVP))

from formats.registry import clear_cache, get_renderer  # noqa: E402
from formats.renderer import join_segments  # noqa: E402
from onboarding import session_history_gate as gate  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"

#: Each banked template: its family, the class the three-step rule reads from it (configs/reference.yaml step
#: 3c), what it is rendered with beside the thinking switch (BOS / EOS texts; hy3's effort is a string, which the
#: stream arm takes from --template-kwarg), and the model fields its renderer needs.
BANKED = {
    "qwen35": ("qwen", "drop", {}, {}),
    "qwen36": ("qwen", "drop", {}, {}),
    "qwen38": ("qwen38", "keep", {}, {}),
    "qwen4": ("qwen4", "keep", {}, {}),
    "gemma4": ("gemma", "drop", {"bos_token": "<bos>"}, {}),
    "gpt_oss": ("harmony", "drop", {}, {}),
    "muse_glimmer": ("muse-glimmer", "caller", {"bos_token": ""}, {}),
    "inkling2": ("inkling", "caller", {}, {}),
    "hy3": ("hunyuan3", "drop", {"reasoning_effort": "high"}, {}),
    "deepseek41": ("deepseek41", "drop", {}, {}),
    "mimo2": ("mimo2", "caller", {}, {}),
    "glm5": ("glm5", "keep", {}, {}),
    "glm_dsa": ("glm5", "keep", {}, {}),
    "laguna_s": ("laguna", "keep", {}, {}),
    "laguna_xs": ("laguna", "keep", {}, {}),
    "flint": ("flint", "caller", {}, {}),
    "nemotron35": ("nemotron", "drop", {}, {}),
    "olmo31": ("olmo", "caller", {"eos_token": "<|endoftext|>"}, {}),
    "mistral_medium35": ("tekken", "caller", {}, {"post_system_line": True}),
    "devstral2": ("tekken", "caller", {"bos_token": "<s>", "eos_token": "</s>"},
                  {"thinking_available": False, "post_system_line": False}),
    "qwen3_next": ("chatml", "caller", {}, {"thinking_available": False}),
    "glm47_flash": ("glm4", "drop", {}, {}),
    "paddleocr": ("paddleocr", None, {}, {}),
}  # fmt: skip


def _src(name: str) -> str:
    return (FIXTURES / f"{name}_chat_template.jinja").read_text(encoding="utf-8")


def test_every_banked_template_is_in_this_table():
    """A template banked under tests/fixtures/ without a row here is a verdict nobody checks."""
    banked = {
        p.name.removesuffix("_chat_template.jinja")
        for p in FIXTURES.glob("*_chat_template.jinja")
    }
    assert banked == set(BANKED)


# ── the verdict arm, for real ─────────────────────────────────────────────────


@pytest.mark.parametrize("name", sorted(BANKED))
def test_every_banked_template_gets_its_familys_declared_verdict(name):
    family, kind, tokens, _model = BANKED[name]
    res = gate.verdict_arm(src=_src(name), family=family, tokens=tokens)
    if kind is None:  # no thinking channel: nothing to verdict
        assert res["status"] == gate.NOT_RUN and "no thinking channel" in res["why"]
        return
    assert res["status"] == gate.PASSED, res
    rec = res["record"]
    assert rec["template_class"] == kind
    if kind != "caller":
        assert rec["template_class"] == rec["declared_history"]
    # what the template writes before an earlier answer without reasoning is the family's history form
    for form in rec["forms"]:
        assert form["template_writes"].endswith(form["family_writes"])


def test_a_keep_template_names_the_switch_that_drops_it():
    rec = gate.verdict_arm(src=_src("qwen38"), family="qwen38")["record"]
    assert rec["switch"] == "preserve_thinking=False" and not rec["follows_request"]
    assert (
        gate.verdict_arm(src=_src("glm5"), family="glm5")["record"]["switch"]
        == "clear_thinking=True"
    )


def test_lagunas_history_follows_the_requests_own_switch_and_says_so():
    res = gate.verdict_arm(src=_src("laguna_xs"), family="laguna")
    assert res["status"] == gate.PASSED and res["record"]["follows_request"]
    assert any(line.startswith("NOTE:") and "D1" in line for line in res["lines"])


def test_a_template_with_no_reasoning_field_is_the_callers():
    """olmo writes an earlier answer's content verbatim: reasoning is there only if the caller put it there."""
    reading = gate.classify(_src("olmo31"), kwargs={"eos_token": "<|endoftext|>"})
    assert reading.no_field and reading.kind == "caller" and not reading.lines


def _flipped(tmp_path: Path, family: str, old: str, new: str) -> Path:
    """A copy of formats/<family>.yaml with one line changed: a seeded wrong declaration."""
    text = (LLMVP / "formats" / f"{family}.yaml").read_text(encoding="utf-8")
    assert text.count(old) == 1, old
    (tmp_path / f"{family}.yaml").write_text(text.replace(old, new), encoding="utf-8")
    return tmp_path


def _line_of(path: Path, start: str) -> int:
    return next(
        n
        for n, ln in enumerate(path.read_text().splitlines(), 1)
        if ln.strip().startswith(start)
    )


@pytest.mark.parametrize(
    "name, family, old, new",
    [
        (
            "qwen35",
            "qwen",
            '  history: drop\n  history_empty: ""',
            '  history: keep\n  history_empty: ""',
        ),
        ("qwen38", "qwen38", "  history: keep\n", "  history: drop\n"),
        ("gpt_oss", "harmony", "  history: drop\n", "  history: keep\n"),
    ],
    ids=[
        "a drop template declared keep",
        "a keep template declared drop",
        "a channel family",
    ],
)
def test_a_wrong_history_declaration_fails_naming_the_template_and_spec_lines(
    tmp_path, name, family, old, new
):
    formats = _flipped(tmp_path, family, old, new)
    res = gate.verdict_arm(src=_src(name), family=family, formats_dir=formats)
    assert res["status"] == gate.FAILED
    spec_line = _line_of(formats / f"{family}.yaml", "history:")
    lines = gate.reasoning_lines(_src(name))
    assert f"formats/{family}.yaml:{spec_line}" in res["why"]
    assert f"template lines {gate.span(lines)}" in res["why"] and lines


def test_a_wrong_empty_form_fails_naming_what_the_template_writes(tmp_path):
    formats = _flipped(tmp_path, "qwen38", 'history_empty: "<think>\\n\\n</think>\\n\\n"',
                       'history_empty: "<think></think>"')  # fmt: skip
    res = gate.verdict_arm(src=_src("qwen38"), family="qwen38", formats_dir=formats)
    assert res["status"] == gate.FAILED
    el = _line_of(formats / "qwen38.yaml", "history_empty:")
    assert f"formats/qwen38.yaml:{el}" in res["why"]
    assert (
        '"<think>\\n\\n</think>\\n\\n"' in res["why"]
        and '"<think></think>"' in res["why"]
    )
    assert re.search(r"template lines \d", res["why"])


def test_a_caller_decides_template_never_overrules_the_labs_card(tmp_path):
    """flint's template writes whatever is passed back; its keep is the card's word. Flipped to drop the gate
    still passes it (it cannot read a card) and says whose value it is."""
    formats = _flipped(tmp_path, "flint", "  history: keep\n", "  history: drop\n")
    res = gate.verdict_arm(src=_src("flint"), family="flint", formats_dir=formats)
    assert res["status"] == gate.PASSED and "lab's card" in res["why"]
    assert "declared drop" in res["why"]


def test_a_wrong_answer_frame_on_a_channel_family_fails(tmp_path):
    formats = _flipped(
        tmp_path, "harmony", 'content_channel: "final"', 'content_channel: "commentary"'
    )
    res = gate.verdict_arm(src=_src("gpt_oss"), family="harmony", formats_dir=formats)
    assert res["status"] == gate.FAILED and "history form" in res["why"]
    assert "commentary" in res["why"]


def test_template_lines_and_spans():
    assert gate.span([9, 3, 4, 5]) == "3-5, 9" and gate.span([]) == "none"
    src = (
        "{% for m in messages %}\n{{ m.content }}\n{% if m.reasoning_content %}\n{{ m['thinking'] }}\n"
        "{% endif %}{% endfor %}"
    )
    assert gate.reasoning_lines(src) == [3, 4]
    assert gate.variable_lines(
        "{{ a }}\n{{ preserve_thinking }}", "preserve_thinking"
    ) == [2]
    assert gate.literal_lines("{{ '<think>' }}\n{{ x }}", "<think></think>") == [1]


def test_the_template_is_rendered_sandboxed():
    """A GGUF's template is third-party code: the environment refuses Python's internals."""
    import jinja2

    with pytest.raises(jinja2.exceptions.SecurityError):
        gate.render("{{ ''.__class__.__mro__[1].__subclasses__() }}", [])


def _gguf(path: Path, keys: dict) -> Path:
    """A header-only GGUF holding ``keys`` (strings, ints, a list of strings)."""

    def s(b: str) -> bytes:
        b = b.encode()
        return struct.pack("<Q", len(b)) + b

    kvs = []
    for k, v in keys.items():
        if isinstance(v, str):
            kvs.append(s(k) + struct.pack("<I", 8) + s(v))
        elif isinstance(v, int):
            kvs.append(s(k) + struct.pack("<II", 4, v))
        else:
            kvs.append(
                s(k) + struct.pack("<IIQ", 9, 8, len(v)) + b"".join(s(x) for x in v)
            )
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)) + b"".join(kvs))
    return path


def test_the_template_and_its_bos_eos_come_from_the_header_of_any_part(tmp_path):
    keys = {"general.architecture": "qwen35", "tokenizer.chat_template": _src("qwen35"),
            "tokenizer.ggml.tokens": ["<a>", "<s>", "</s>"], "tokenizer.ggml.bos_token_id": 1,
            "tokenizer.ggml.eos_token_id": 2}  # fmt: skip
    one = _gguf(tmp_path / "m-00001-of-00002.gguf", keys)
    two = _gguf(tmp_path / "m-00002-of-00002.gguf", {"split.no": 1})
    for part in (one, two):
        t = gate.read_chat_template(str(part))
        assert t["source"] == _src("qwen35") and (t["bos_token"], t["eos_token"]) == (
            "<s>",
            "</s>",
        )
    with pytest.raises(ValueError, match="no tokenizer.chat_template"):
        gate.read_chat_template(
            str(_gguf(tmp_path / "bare.gguf", {"general.architecture": "x"}))
        )


def test_the_thinking_switch_follows_the_effort_and_kwargs_win():
    src = _src("qwen35")
    assert gate.switches_for(src, think=True) == {"enable_thinking": True}
    assert gate.switches_for(src, think=False, extra={"x": 1}) == {
        "enable_thinking": False,
        "x": 1,
    }
    assert gate.switches_for(_src("flint"), think=True) == {}


# ── the stream arm's comparison ──────────────────────────────────────────────

#: The special tokens of the banked templates, as one token each (a stand-in for llama.cpp's parse_special).
SPECIAL = re.compile(
    r"<\|[^<>|\n]*\|>|<｜[^<>｜\n]*｜>|<\|[a-z_]+>|<[a-z_]+\|>|</?[a-z_:]+>|\[/?[A-Z_]+\]"
)


class FakeVocab:
    """Specials whole, everything else one character a token; ``detok`` the inverse."""

    def __init__(self):
        self.ids: dict = {}
        self.strs: list = []

    def _id(self, s: str) -> int:
        if s not in self.ids:
            self.ids[s] = len(self.strs)
            self.strs.append(s)
        return self.ids[s]

    def tok(self, text: str) -> list:
        out, pos = [], 0
        for m in SPECIAL.finditer(text):
            out += [self._id(c) for c in text[pos : m.start()]]
            out.append(self._id(m.group()))
            pos = m.end()
        return out + [self._id(c) for c in text[pos:]]

    def detok(self, ids) -> str:
        return "".join(self.strs[i] for i in ids)


EFFORTS = (100, 0, 100)
CONTENTS = ("the first answer", "the second answer", "the third answer")


def _renderer(name: str):
    family, _kind, _tokens, model = BANKED[name]
    m = {
        "thinking": "per_request",
        "thinking_available": True,
        "family": family,
        **model,
    }
    clear_cache()
    return get_renderer(family).for_config(
        schema_config(model=SimpleNamespace(**m)).model
    )


def _session(name: str, vocab: FakeVocab, *, mangle=None) -> tuple:
    """What a session's seat holds after three turns and the fourth's prompt (session_turn's renderer calls; a
    drop family's turns put back to prior_answer_segments, a keep family's the model's own text after our
    generation prompt), as fake tokens, with each kept turn's span; ``mangle`` edits the text first.
    """
    r = _renderer(name)
    keep = r.s.thinking.history == "keep"
    turns, ids = [], []
    for i, (ask, content, effort) in enumerate(
        zip(gate.SESSION_ASKS, CONTENTS, EFFORTS)
    ):
        segs = (
            r.render_turn_transition_segments() if i else []
        ) + r.render_user_segments(ask)
        ids += vocab.tok(join_segments(segs))
        start = len(ids)
        if keep:
            ids += vocab.tok(
                r.render_generation_prompt(effort) + f"model words {i}" + content
            )
        else:
            ids += vocab.tok(join_segments(r.prior_answer_segments(content)))
        turns.append(
            {
                "ask": ask,
                "content": content,
                "effort": effort,
                "span": (start, len(ids)),
            }
        )
    tail = r.render_turn_transition_segments() + r.render_user_segments(gate.PROBE_ASK)
    tail += r.render_generation_prompt_segments(EFFORTS[-1])
    text = vocab.detok(ids) + join_segments(tail)
    if mangle:
        text = mangle(text)
    if mangle or not keep:
        ids = vocab.tok(text)
    else:
        ids += vocab.tok(join_segments(tail))
    return r, keep, turns, ids


def _compare(name: str, vocab: FakeVocab, *, mangle=None, ours=None) -> dict:
    family, _kind, tokens, _model = BANKED[name]
    r, keep, turns, mine = _session(name, vocab, mangle=mangle)
    src = _src(name)
    kwargs = {**tokens, **gate.switches_for(src, think=r.resolve(EFFORTS[-1]).think)}
    text = gate.render(src, gate.history_messages(turns, gate.PROBE_ASK), kwargs)
    user_open = join_segments([s for s in r.render_user_segments("") if s[1]][:1])
    frame, _part = gate.answer_frame(r)
    he = r.s.thinking.history_empty or ""
    header = frame[: len(frame) - len(he)] if he else frame
    ours = mine if ours is None else ours(mine)
    expected = []
    for kind, value in gate.expected_pieces(
        text, turns, user_open=user_open, frame=frame, keep=keep
    ):
        expected += vocab.tok(value) if kind == "text" else ours[value[0] : value[1]]
    return gate.compare_history(
        ours, expected, vocab.detok, family=family, opens=[user_open, header]
    )


#: The templates a session at efforts 100, 0, 100 can match (laguna's follows the current request: D1; flint's
#: off form is the measured prefill its template never writes, formats/flint.yaml).
MATCHABLE = sorted(set(BANKED) - {"paddleocr", "laguna_s", "laguna_xs", "flint"})


@pytest.mark.parametrize("name", MATCHABLE)
def test_a_session_holds_its_templates_conversation_up_to_the_documented_bytes(name):
    res = _compare(name, FakeVocab())
    assert res["equal"], res["differences"]
    family = BANKED[name][0]
    allowed = gate.DOCUMENTED_DEVIATIONS.get(family, set())
    assert {(n["session"], n["template"]) for n in res["normalised"]} <= allowed
    # every documented deviation of a family is still a real difference (fixed, its line goes)
    if allowed:
        assert res["normalised"], family


def test_a_newline_inside_an_answer_is_not_a_documented_deviation():
    """A session's answer that differs from the template's by a newline (here one where the template has a space)
    fails: only the family's documented pairs are ever forgiven."""
    res = _compare(
        "qwen35",
        FakeVocab(),
        mangle=lambda t: t.replace("the second answer", "the second\nanswer"),
    )
    (d,) = res["differences"]
    assert (d["session"], d["template"]) == ("\n", " ")
    assert d["why"] == "not one of the family's documented deviations"


def test_an_undocumented_transition_fails():
    res = _compare(
        "gemma4",
        FakeVocab(),
        mangle=lambda t: t.replace("<turn|>\n<|turn>user", "<turn|><|turn>user"),
    )
    assert (
        not res["equal"]
        and res["differences"][0]["why"]
        == "not one of the family's documented deviations"
    )


def test_a_documented_deviation_away_from_a_message_boundary_fails():
    """glm4's ("<|endoftext|>", "") forgiven after an answer, where the next message opens; the same
    <|endoftext|> after the user role's token, before the ask, is a real difference. (qwen's ("", "\\n") made
    this case until its closer became the template's, 2026-12-15.)"""
    res = _compare(
        "glm47_flash",
        FakeVocab(),
        mangle=lambda t: t.replace(
            "<|user|>" + gate.SESSION_ASKS[1],
            "<|user|><|endoftext|>" + gate.SESSION_ASKS[1],
        ),
    )
    assert not res["equal"]
    (d,) = res["differences"]
    assert (d["session"], d["template"]) == ("<|endoftext|>", "")
    assert d["why"] == "a documented deviation away from a message boundary"


def test_the_same_text_in_another_token_split_fails():
    vocab = FakeVocab()

    def merge(
        ids,
    ):  # "th" of the first answer as one token: the same text, another split
        text = vocab.detok(ids)
        k = text.index("the first answer")
        out, n, merged = [], 0, False
        for i, t in enumerate(ids):
            if n == k and not merged:
                out.append(vocab._id("th"))
                merged = True
            elif merged and n == k + 1:
                pass
            else:
                out.append(t)
            n += len(vocab.strs[t])
        return out

    res = _compare("qwen35", vocab, ours=merge)
    assert not res["equal"] and "another token split" in res["differences"][0]["why"]


def test_a_keep_familys_own_tokens_are_spliced_and_its_framing_compared():
    res = _compare("qwen38", FakeVocab())
    assert res["equal"]
    broken = _compare(
        "qwen38",
        FakeVocab(),
        mangle=lambda t: t.replace(
            "<|im_start|>user\n" + gate.SESSION_ASKS[1],
            "<|im_start|>user " + gate.SESSION_ASKS[1],
        ),
    )
    assert not broken["equal"]


def test_expected_pieces_refuses_a_turn_the_template_does_not_hold():
    with pytest.raises(ValueError):
        gate.expected_pieces("<u>a<x>b", [{"ask": "a", "content": "b", "span": (0, 1)}], user_open="<u>",
                             frame="<y>", keep=True)  # fmt: skip


# ── the state arm's judgement ────────────────────────────────────────────────

VOCAB = 64


def _logits(n=64, vocab=VOCAB, seed=0):
    """Logits with a clear top-1 and a tail far below it, like a model's."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        v = rng.normal(size=vocab).astype(np.float32) - 20.0  # the tail
        top = rng.choice(vocab, size=gate.TOP_K, replace=False)
        v[top] += 20.0
        v[top[0]] += 4.0  # a clear top-1
        out.append(v)
    return out


def _plus(xs, d, where="all"):
    """``xs`` moved by up to ``d``: everywhere, or only in each position's tail (outside its top-k)."""
    out = []
    for x in xs:
        delta = np.float32(d) * np.linspace(-1, 1, len(x), dtype=np.float32)
        if where == "tail":
            delta[np.argpartition(x, -gate.TOP_K)[-gate.TOP_K :]] = 0.0
        out.append(x + delta)
    return out


def test_identity_is_bit_identity_on_a_box_that_reproduces_itself():
    ref = _logits()
    assert gate.judge_identity(ref, ref, ref)["status"] == gate.PASSED
    moved = gate.judge_identity(_plus(ref, 1e-3), ref, ref)
    assert moved["status"] == gate.FAILED and "not exact" in moved["why"]
    noisy = gate.judge_identity(ref, ref, _plus(ref, 1e-3))
    assert noisy["status"] == gate.FAILED and "cannot be observed" in noisy["why"]
    short = gate.judge_identity(ref[:3], ref[:3], ref[:3])
    assert short["status"] == gate.FAILED and "fewer than" in short["why"]


def test_the_statistics_judge_the_top_and_only_report_the_tail():
    ref = _logits()
    tail = gate.logit_stats(ref, _plus(ref, 9.0, where="tail"), eps=0.5)
    assert (
        tail["max_abs"] == pytest.approx(9.0, rel=1e-3) and tail["topk_max_abs"] == 0.0
    )
    assert tail["max_kl"] < 1e-4 and not tail["bit_identical"]
    top = gate.logit_stats(ref, _plus(ref, 0.5), eps=0.5)
    assert top["topk_max_abs"] > 0.1 and top["max_kl"] > tail["max_kl"]
    same = gate.logit_stats(ref, [x.copy() for x in ref], eps=0.5)
    assert same["bit_identical"] and same["max_kl"] == 0.0


def test_b1_wants_bit_identity_where_two_replicas_agree_bit_for_bit():
    """The 2026-12-14 cards: two replicas agreed bit for bit and so did the session. The smallest difference in
    the tail, where the full-vocabulary maximum lives, is a state that differs."""
    ref = _logits()
    assert gate.judge_exact(ref, ref, ref, eps=0.5)["status"] == gate.PASSED
    off = gate.judge_exact(_plus(ref, 1e-4, where="tail"), ref, ref, eps=0.5)
    assert (
        off["status"] == gate.FAILED
        and "not a cold prefill of its own tokens" in off["why"]
    )
    assert "agree bit for bit" in off["why"]
    assert gate.judge_exact(ref[:3], ref[:3], ref[:3], eps=0.5)["status"] == gate.FAILED


def test_b1_on_a_box_that_does_not_reproduce_itself_uses_its_own_noise():
    ref = _logits()
    noise = _plus(ref, 0.02)
    within = gate.judge_exact(_plus(ref, 0.025), ref, noise, eps=0.5)
    assert within["status"] == gate.PASSED and "within 1.5" in within["why"]
    past = gate.judge_exact(_plus(ref, 0.05), ref, noise, eps=0.5)
    assert past["status"] == gate.FAILED and "past 1.5" in past["why"]
    flipped = [x.copy() for x in ref]
    flipped[5][int(np.argmax(ref[5]))] -= 10.0
    assert (
        gate.judge_exact(flipped, ref, _wide(ref, 20), eps=0.5)["status"] == gate.FAILED
    )


def test_b2_judges_the_session_against_cold_pairs_on_the_top_tokens():
    ref = _logits()
    control, chunked = _plus(ref, 0.01), _plus(ref, 0.02)
    ok = gate.judge_envelope(_plus(ref, 0.025), ref, control, chunked, eps=0.5)
    assert ok["status"] == gate.PASSED
    assert ok["envelope"]["topk_max_abs"] == pytest.approx(
        ok["chunking"]["topk_max_abs"]
    )
    assert (
        gate.judge_envelope(_plus(ref, 0.05), ref, control, chunked, eps=0.5)["status"]
        == gate.FAILED
    )
    # the tail alone moving far past the chunking pair's tail is not judged: the top and the KL are
    tail = gate.judge_envelope(
        _plus(ref, 9.0, where="tail"), ref, control, chunked, eps=0.5
    )
    assert tail["status"] == gate.PASSED and tail["subject"]["max_abs"] > 8
    exact = gate.judge_envelope(_plus(ref, 1e-4), ref, ref, ref, eps=0.5)
    assert exact["status"] == gate.FAILED  # an envelope of 0 is bit identity


def test_an_argmax_flip_fails_only_where_the_margin_is_clear():
    ref = _logits()
    flipped = [x.copy() for x in ref]
    flipped[5][int(np.argmax(ref[5]))] -= 10.0  # a clear top-1 moves
    res = gate.judge_envelope(flipped, ref, _wide(ref, 20), _wide(ref, 20), eps=0.5)
    assert res["status"] == gate.FAILED and res["subject"]["flips"][0]["position"] == 5
    ref_tie = [x.copy() for x in ref]
    top2 = np.argpartition(ref_tie[7], -2)[-2:]
    ref_tie[7][top2] = ref_tie[7][top2].max()
    ref_tie[7][top2[0]] += 1e-3  # the reference's top two: a near tie
    tie = [x.copy() for x in ref_tie]
    tie[7][top2[1]] += 2e-3  # the other one wins in the subject
    res = gate.judge_envelope(
        tie, ref_tie, _plus(ref_tie, 1), _plus(ref_tie, 1), eps=0.5
    )
    assert (
        res["status"] == gate.PASSED
        and res["subject"]["near_tie_flips"][0]["position"] == 7
    )


def test_logit_stats_counts_kl_and_positions():
    ref = _logits(n=4)
    s = gate.logit_stats(ref, ref[:3], eps=0.0)
    assert (
        s["positions"] == 3
        and not s["bit_identical"]
        and s["mean_kl"] == pytest.approx(0.0)
    )


# ── the replica: the subject's shapes on a cold seat ───────────────────────────

HEAD = 100


def _turn(kv_base, gen_start, seat_after, checkpoint=None):
    return {"kv_base": HEAD + kv_base, "gen_start": HEAD + gen_start, "seat_after": HEAD + seat_after,
            "checkpoint_pos": None if checkpoint is None else HEAD + checkpoint}  # fmt: skip


def _ids(n, base=1000):
    return list(range(base, base + n))


def _case(kind):
    """A subject of two turns and the fourth's prompt, as Worker.session records it: (turns, prompts, history)."""
    history = _ids(60)
    if (
        kind == "restricted cut"
    ):  # each turn restored to its boundary; the probe split at its own
        turns = [_turn(0, 14, 10, 10), _turn(10, 30, 26, 26)]
    elif (
        kind == "restricted no cut"
    ):  # turn 2 already in the template's form: kept as decoded
        turns = [_turn(0, 14, 10, 10), _turn(10, 30, 33, 27)]
    elif kind == "full cut":  # the prompt prefilled whole, cut back past the header
        turns = [_turn(0, 14, 11), _turn(11, 30, 27)]
    elif kind == "keep":  # nothing put back
        turns = [_turn(0, 14, 18), _turn(18, 30, 35)]
    prompts = []
    for t in turns:
        g = t["gen_start"] - HEAD
        tail = _ids(
            max(0, g - (t["seat_after"] - HEAD)), base=5000
        )  # what the session cut away
        kept = min(g, t["seat_after"] - HEAD)
        prompts.append([0] * HEAD + history[:kept] + tail)
    return turns, prompts, history


@pytest.mark.parametrize("kind, restricted, probe_ck, expected", [
    ("restricted cut", True, 50, [("feed", 0, 10), ("feed", 10, 16), ("feed", 26, 24), ("probe", 50, 10)]),
    ("restricted no cut", True, 50, [("feed", 0, 10), ("feed", 10, 17), ("feed", 27, 3), ("feed", 30, 1),
                                     ("feed", 31, 1), ("feed", 32, 1), ("feed", 33, 17), ("probe", 50, 10)]),
    ("full cut", False, 50, [("feed", 0, 14), ("cut", 11, 0), ("feed", 11, 19), ("cut", 27, 0),
                             ("probe", 27, 33)]),
    ("keep", True, None, [("feed", 0, 14), *[("feed", x, 1) for x in range(14, 18)], ("feed", 18, 12),
                          *[("feed", x, 1) for x in range(30, 35)], ("probe", 35, 25)]),
])  # fmt: skip
def test_the_replica_repeats_how_the_subject_was_decoded(
    kind, restricted, probe_ck, expected
):
    turns, prompts, history = _case(kind)
    start = turns[-1]["seat_after"]
    ops = gate.replica_ops(turns, prompts, history, HEAD, restricted=restricted,
                           probe_checkpoint=None if probe_ck is None else HEAD + probe_ck,
                           probe_start=start)  # fmt: skip
    assert [(k, s, len(p or [])) for k, s, p in ops] == expected
    assert (
        gate.ops_tokens(ops) == history
    )  # the cold seat ends holding exactly the subject's history


def test_a_turn_the_replica_cannot_repeat_is_refused():
    turns, prompts, history = _case("restricted cut")
    args = dict(
        restricted=True, probe_checkpoint=None, probe_start=turns[-1]["seat_after"]
    )
    replayed = [
        turns[0],
        {**turns[1], "kv_base": HEAD},
    ]  # turn 2 replayed from the head
    with pytest.raises(ValueError, match="replayed"):
        gate.replica_ops(replayed, prompts, history, HEAD, **args)
    moved = [
        prompts[0],
        [0] * HEAD + [7] * 30,
    ]  # turn 2's ids are not the final history's
    with pytest.raises(ValueError, match="not the final history"):
        gate.replica_ops(turns, moved, history, HEAD, **args)
    no_ck = [
        turns[0],
        {**turns[1], "checkpoint_pos": None},
    ]  # a restricted seat ended inside its prompt
    with pytest.raises(ValueError, match="without its checkpoint"):
        gate.replica_ops(no_ck, prompts, history, HEAD, **args)
    with pytest.raises(ValueError, match="fourth turn"):
        gate.replica_ops(
            turns,
            prompts,
            history,
            HEAD,
            restricted=True,
            probe_checkpoint=None,
            probe_start=HEAD,
        )
    with pytest.raises(ValueError):
        gate.ops_tokens([("feed", 3, [1])])


def test_the_seeds_change_the_history_the_cold_seat_holds():
    turns, prompts, history = _case("full cut")
    ops = gate.replica_ops(turns, prompts, history, HEAD, restricted=False, probe_checkpoint=None,
                           probe_start=turns[-1]["seat_after"])  # fmt: skip
    at = turns[0]["seat_after"] - HEAD
    token = gate.seed_ops(ops, at, "token", token=7)
    held = gate.ops_tokens(token)
    assert len(held) == len(history) and [
        i for i, (x, y) in enumerate(zip(held, history)) if x != y
    ] == [at + 1]
    kept = gate.seed_ops(ops, at, "kept", span=[8, 9, 9])
    assert (
        gate.ops_tokens(kept) == history[:at] + [8, 9, 9] + history[at:]
    )  # later cuts moved with it
    with pytest.raises(ValueError, match="nowhere"):
        gate.seed_ops(ops, at + 1, "token", token=7)
    with pytest.raises(ValueError, match="replaces"):
        gate.seed_ops(ops, at, "token", token=history[at + 1])
    with pytest.raises(ValueError, match="empty"):
        gate.seed_ops(ops, at, "kept", span=[])


def _model(tokens, forced, vocab=VOCAB):
    """A deterministic stand-in for a model: each teacher-forced position's logits are a function of every token
    before it (a hash of the history seeds them)."""
    import hashlib

    out = []
    for k in range(len(forced)):
        h = int(
            hashlib.sha256(repr(list(tokens) + list(forced[:k])).encode()).hexdigest()[
                :8
            ],
            16,
        )
        out.append(_logits(n=1, vocab=vocab, seed=h)[0])
    return out


@pytest.mark.parametrize(
    "kind", ["restricted cut", "restricted no cut", "full cut", "keep"]
)
def test_the_self_test_passes_a_sound_arm_and_every_seed_fails_it(kind):
    """The --self-test's pure part: the subject's state is its history's (the stand-in model), the replica rebuilds
    that history, each seed changes it, and (b1) must pass the first and fail every seed.
    """
    turns, prompts, history = _case(kind)
    restricted = kind != "full cut"
    ops = gate.replica_ops(turns, prompts, history, HEAD, restricted=restricted,
                           probe_checkpoint=None, probe_start=turns[-1]["seat_after"])  # fmt: skip
    forced = _ids(STATE := gate.STATE_TOKENS, base=9000)
    subject = _model(history, forced)
    replica = _model(gate.ops_tokens(ops), forced)
    clean = gate.judge_exact(
        subject, replica, _model(gate.ops_tokens(ops), forced), eps=0.5
    )
    at = turns[0]["seat_after"] - HEAD
    seeded = {}
    for seed, material in (("token", {"token": 7}), ("kept", {"span": [8, 9]})):
        wrong = _model(
            gate.ops_tokens(gate.seed_ops(ops, at, seed, **material)), forced
        )
        seeded[seed] = gate.judge_exact(subject, wrong, wrong, eps=0.5)
    res = gate.judge_self_test(clean, seeded)
    assert res["status"] == gate.PASSED and len(subject) == STATE
    assert "token:" in res["why"] and "kept:" in res["why"]


def test_the_self_test_fails_an_arm_that_passes_a_seed_or_fails_the_session():
    ok = {"status": gate.PASSED, "why": "bit-identical"}
    bad = {"status": gate.FAILED, "why": "differs"}
    assert (
        gate.judge_self_test(ok, {"token": bad, "kept": bad})["status"] == gate.PASSED
    )
    missed = gate.judge_self_test(ok, {"token": bad, "kept": ok})
    assert (
        missed["status"] == gate.FAILED
        and "PASSED a seeded wrong state (kept)" in missed["why"]
    )
    assert "clean run did not pass" in gate.judge_self_test(bad, {"token": bad})["why"]


def test_the_state_arm_passes_on_b_when_a_cannot_apply():
    na = {"status": gate.NOT_RUN, "why": "no spare"}
    ok = {"status": gate.PASSED, "why": "within"}
    bad = {"status": gate.FAILED, "why": "past"}
    assert gate.combine_state(na, ok)["status"] == gate.PASSED
    assert gate.combine_state(ok, bad)["status"] == gate.FAILED
    assert gate.combine_state(bad, ok)["status"] == gate.FAILED
    assert gate.combine_state(bad, ok)["why"].startswith("(a) FAILED: past")


# ── the tap on the engine's sampler ──────────────────────────────────────────


class _Ctx:
    def __init__(self, rows):
        self.rows = rows

    def logits_ith(self, idx):
        return self.rows[idx]


class _Inner:
    def __init__(self):
        self.accepted = []

    def sample(self, ctx, idx=-1):
        return -1

    def accept(self, tok, grammar):
        self.accepted.append(tok)

    def reset(self):
        return "reset"


def test_the_tap_samples_one_stream_on_the_armed_seat():
    engine = SimpleNamespace(_sampler_factory=lambda req: _Inner())
    tap = gate.Tap(engine)
    seat, other = SimpleNamespace(input_ids=[1, 2, 3]), SimpleNamespace(input_ids=[])
    rec = tap.arm(seat)
    assert isinstance(engine._sampler_factory(SimpleNamespace(slot=other)), _Inner)
    s = engine._sampler_factory(SimpleNamespace(slot=seat))
    assert isinstance(
        engine._sampler_factory(SimpleNamespace(slot=seat)), _Inner
    )  # one stream only
    row = np.array([0.0, 3.0, 1.0], dtype=np.float32)
    assert s.sample(_Ctx({0: row}), idx=0) == 1
    seat.input_ids.append(9)
    row[1] = -5.0  # the engine overwrites its buffer: the record keeps a copy
    assert rec.prompt_ids == [1, 2, 3] and rec.logits[0][1] == 3.0
    assert (
        rec.checkpoint_pos is None
    )  # no checkpoint on the seat: its prefill was not split
    s.accept(1, False)
    assert s._inner.accepted == [1] and s.reset() == "reset"
    seat.checkpoint = SimpleNamespace(
        pos=3
    )  # the turn's boundary, armed during its prefill
    forced = tap.arm(seat, forced=[2])
    t = engine._sampler_factory(SimpleNamespace(slot=seat))
    assert t.sample(
        _Ctx({0: np.array([0.0, 9.0, 1.0], np.float32)}), 0
    ) == 2 and forced.tokens == [2]
    assert forced.checkpoint_pos == 3


# ── the cost arm ─────────────────────────────────────────────────────────────


def _row(turn, gen, ans, fresh, cached, decode_ms, **more):
    return {"turn": turn, "generatedTokens": gen, "answer_tokens": ans, "freshPrefillTokens": fresh,
            "cachedPrefixTokens": cached, "prefillMs": 1.0, "decodeMs": decode_ms, "truncated": False, **more}  # fmt: skip


def _record(label, rows, recall_text="BRASS-41, EXP-7, 06:15"):
    rows[-1]["recall_answer"] = recall_text
    return {
        "summary": gate.summarize(rows, label=label, effort=100, wall_s=10.0),
        "turns": rows,
    }


#: A record in the shape session_cost.py wrote (the coordinator's "before" records): no history fields.
BEFORE = {
    "summary": {"label": "q35_on before", "effort": 100, "turns_done": 2, "errors": 0, "wall_s": 12.0,
                "generated_tokens": 1000, "answer_tokens": 100, "not_answer_tokens": 900,
                "fresh_prefill_tokens": 200, "prefill_ms": 2, "decode_ms": 10000, "decode_tok_s": 100.0,
                "depth_last_turn": 2980, "decode_tok_s_last5": 100.0, "truncated_turns": 0},
    "turns": [_row(1, 600, 60, 120, 1900, 6000), _row(2, 400, 40, 80, 2500, 4000, recall_answer="x")],
}  # fmt: skip


def test_the_summary_keeps_session_costs_keys_and_adds_the_history_and_recall():
    rec = _record(
        "after",
        [
            _row(
                1,
                500,
                50,
                150,
                1900,
                4000,
                historyTokensDropped=450,
                historyReplayTokens=52,
            ),
            _row(
                2,
                300,
                30,
                90,
                2100,
                2000,
                historyTokensDropped=270,
                historyReplayTokens=32,
            ),
        ],
    )
    s = rec["summary"]
    assert set(BEFORE["summary"]) <= set(s)
    assert (s["generated_tokens"], s["answer_tokens"], s["not_answer_tokens"]) == (
        800,
        80,
        720,
    )
    assert s["depth_last_turn"] == 2100 + 90 + 300 and s["decode_tok_s"] == 133.3
    assert (s["history_tokens_dropped"], s["history_replay_tokens"]) == (720, 84)
    assert s["recall"] == {"BRASS-41": True, "EXP-7": True, "06:15": True}
    old = gate.summarize(BEFORE["turns"])
    assert old["history_tokens_dropped"] is None  # not reported, never 0


def test_compare_states_the_differences_in_lines_for_a_config_header():
    after = _record("q35_on after", [_row(1, 500, 50, 150, 1900, 4000, historyTokensDropped=450,
                                          historyReplayTokens=52),
                                     _row(2, 300, 30, 90, 2100, 2000, historyTokensDropped=270,
                                          historyReplayTokens=32)])  # fmt: skip
    cmp = gate.compare_records(BEFORE, after)
    text = "\n".join(cmp["lines"])
    assert "depth at the last turn: 2,980 tokens -> 2,490 tokens (-16 %)" in text
    assert "decode at depth (last 5 turns): 100.0 tok/s -> 133.3 tok/s (+33 %)" in text
    assert (
        "history dropped: not reported -> 720 tokens; replayed: not reported -> 84"
        in text
    )
    assert "recall BRASS-41, EXP-7, 06:15: 0/3 -> 3/3" in text
    assert cmp["turns"][0]["generatedTokens"] == [600, 500]
    assert cmp["turns"][1]["historyTokensDropped"] == [None, 270]
    table = gate.turn_table(cmp)
    assert table[0].split()[:2] == ["turn", "generated"] and "600 > 500" in table[1]
    # a session_cost.py record holds no depth or speed per turn, no early speed, no recall: derived from its turns
    assert cmp["turns"][1]["depth"] == [2500 + 80 + 400, 2100 + 90 + 300]
    assert cmp["turns"][0]["decode_tok_s"] == [100.0, 125.0]
    assert "decode early (first 5 turns): 100.0 tok/s -> 133.3 tok/s" in text
    uneven = gate.compare_records(BEFORE, _record("short", [_row(1, 1, 1, 1, 1, 1)]))
    assert any(
        ln.startswith("NOTE: the two runs did not finish the same turns")
        for ln in uneven["lines"]
    )


def test_a_gate_record_compares_through_its_cost_arm_and_junk_is_refused():
    gate_record = {"gate": gate.FLAG, "arms": {"cost": {"status": "PASSED", **BEFORE}}}
    assert gate.cost_of(gate_record)["summary"] == BEFORE["summary"]
    with pytest.raises(ValueError, match="not a cost record"):
        gate.cost_of({"arms": {"verdict": {}}})


def test_the_cost_arm_fails_on_an_error_or_no_recall_and_notes_a_server_from_before():
    ok = _record(
        "x", [_row(i + 1, 10, 5, 5, 100, 100) for i in range(len(gate.COST_TASKS))]
    )
    ok["server"] = {"history_fields_missing": ["historyTokensDropped", "historyReplayTokens"],
                    "health": {"missing": list(gate.CHECKPOINT_HEALTH)}, "boot_line": None}  # fmt: skip
    res = gate.judge_cost(ok)
    assert res["status"] == gate.PASSED
    assert any(
        "no historyTokensDropped, historyReplayTokens" in ln for ln in res["lines"]
    )
    assert any("no spare-band boot line" in ln for ln in res["lines"])
    forgot = _record(
        "x",
        [_row(i + 1, 10, 5, 5, 100, 100) for i in range(len(gate.COST_TASKS))],
        "no idea",
    )
    assert gate.judge_cost(forgot)["status"] == gate.FAILED
    broke = {"summary": gate.summarize([_row(1, 1, 1, 1, 1, 1), {"turn": 2, "error": "boom"}]),
             "turns": [_row(1, 1, 1, 1, 1, 1), {"turn": 2, "error": "boom"}]}  # fmt: skip
    res = gate.judge_cost(broke)
    assert res["status"] == gate.FAILED and "boom" in res["why"]


def test_the_cost_client_reads_the_history_fields_only_where_the_server_has_them(
    monkeypatch,
):
    calls = []

    def server(history: bool):
        def gql(url, query, variables=None, timeout=1800):
            calls.append(query)
            if "__type" in query:
                name = variables["n"]
                fields = list(gate.COST_FIELDS) + (
                    list(gate.HISTORY_FIELDS) if history else []
                )
                return {
                    "data": {
                        "__type": {
                            "fields": [
                                {"name": f}
                                for f in (
                                    fields
                                    if name == "CompletionResponse"
                                    else ["status"]
                                )
                            ]
                        }
                    }
                }
            if "startSession" in query:
                return {"data": {"startSession": {"sessionId": "s1"}}}
            if "tokenCount" in query:
                return {"data": {"tokenCount": {"counts": [7]}}}
            if "endSession" in query:
                return {"data": {"endSession": True}}
            assert ("historyTokensDropped" in query) == history
            c = {f: 0 for f in gate.COST_FIELDS}
            c.update(generatedTokens=20, decodeMs=200.0, cachedPrefixTokens=10, freshPrefillTokens=5,
                     text="BRASS-41 EXP-7 06:15")  # fmt: skip
            if history:
                c.update(historyTokensDropped=13, historyReplayTokens=7)
            return {"data": {"sessionCompletion": c}}

        return gql

    for history in (False, True):
        calls.clear()
        monkeypatch.setattr(gate, "gql", server(history))
        rec = gate.run_cost(
            "http://x/graphql",
            effort=100,
            turns=2,
            max_tokens=64,
            temperature=None,
            label="t",
        )
        assert rec["summary"]["turns_done"] == 2 and any(
            "endSession" in q for q in calls
        )
        assert rec["turns"][0]["answer_tokens"] == 7 and rec["turns"][0]["depth"] == 35
        assert (rec["summary"]["history_tokens_dropped"] == 26) == history
        assert rec["server"]["history_fields_missing"] == (
            [] if history else list(gate.HISTORY_FIELDS)
        )
        assert rec["server"]["health"]["missing"] == list(gate.CHECKPOINT_HEALTH)


def test_the_boot_line_is_read_from_what_the_backend_logs(tmp_path, caplog):
    """The regex is held to the backend's own boot line (llama_cpp_backend._log_turn_spares), both kinds."""
    from inference.backends.llama_cpp_backend import LlamaCppBackend

    ctx = SimpleNamespace(state_seq_size=lambda seq, flags: 52_690_944)
    primary = SimpleNamespace(_ctx=ctx)
    heads = {"default": SimpleNamespace(seq=1, n_tokens=900)}
    with caplog.at_level(logging.INFO):
        LlamaCppBackend._log_turn_spares(
            SimpleNamespace(_is_hybrid=True), primary, heads, range(5, 9)
        )
        LlamaCppBackend._log_turn_spares(SimpleNamespace(_is_hybrid=False, _swa_window=1024), primary, heads,
                                         range(3, 4))  # fmt: skip
    lines = [
        r.getMessage() for r in caplog.records if "turn checkpoints" in r.getMessage()
    ]
    log = tmp_path / "server.log"
    log.write_text(f"boot\n{lines[0]}\n")
    got = gate.boot_line(log)
    assert got["spares"] == 4 and got["band_mib"] == pytest.approx(
        4 * 52_690_944 / 2**20, abs=0.05
    )
    log.write_text(f"{lines[1]}\n")
    assert gate.boot_line(log)["window_cells"] == 1024
    log.write_text("no band here\n")
    assert gate.boot_line(log) is None
    assert "error" in gate.boot_line(tmp_path / "missing.log")


# ── arguments, the worker hand-off, the report ───────────────────────────────


def _args(*argv):
    return gate.build_parser().parse_args(list(argv))


def test_the_arms_and_efforts_are_parsed_strictly():
    assert _args().arms == gate.ARMS and _args().efforts == (100, 0, 100)
    assert _args("--arms", "verdict,cost").arms == ("verdict", "cost")
    assert _args("--template-kwarg", "reasoning_effort=high", "--template-kwarg", "x=1").template_kwarg == [
        ("reasoning_effort", "high"), ("x", 1)]  # fmt: skip
    for bad in (["--arms", "verdict,speed"], ["--arms", ""], ["--efforts", "100,0"], ["--efforts", "100,0,101"],
                ["--efforts", "a,b,c"], ["--template-kwarg", "novalue"]):  # fmt: skip
        with pytest.raises(SystemExit):
            _args(*bad)


@pytest.mark.parametrize(
    "argv, wrong",
    [
        ([], "--config is required"),
        (["--template", "t.jinja"], "--template needs --family"),
        (
            ["--template", "t.jinja", "--family", "qwen", "--arms", "verdict,state"],
            "state need(s) --config",
        ),
        (["--config", "c", "--url", "http://127.0.0.1:8008/graphql"], "two commands"),
        (
            ["--config", "c", "--arms", "verdict", "--compare", "b.json"],
            "add cost to --arms",
        ),
        (["--compare", "a", "b", "c"], "BEFORE [AFTER]"),
    ],
)
def test_wrong_arguments_are_refused_before_anything_runs(argv, wrong):
    assert wrong in gate.check_args(_args(*argv))


@pytest.mark.parametrize(
    "argv",
    [
        ["--config", "c", "--arms", "verdict"],
        ["--template", "t.jinja", "--family", "qwen", "--arms", "verdict"],
        [
            "--config",
            "c",
            "--arms",
            "cost",
            "--url",
            "http://127.0.0.1:8008/graphql",
            "--compare",
            "b.json",
        ],
        ["--config", "c", "--url", "http://gpu-box:8008/graphql"],
        ["--compare", "a.json", "b.json"],
    ],
)
def test_right_arguments_pass(argv):
    assert gate.check_args(_args(*argv)) is None


def test_the_worker_gets_every_argument_its_arms_read(tmp_path):
    a = _args("--config", "qwen3.5-9b-3060", "--efforts", "100,100,0", "--eps", "0.25", "--bundle", "b",
              "--set", "model.n_ctx=8192", "--template-kwarg", "reasoning_effort=high")  # fmt: skip
    cmd = gate.worker_cmd(a, ["stream", "state"], tmp_path / "w.json")
    assert cmd[2] == gate.__file__ and "--worker" in cmd
    back = gate.build_parser().parse_args(cmd[3:])
    assert (
        back.worker
        and back.arms == ("stream", "state")
        and back.efforts == (100, 100, 0)
    )
    assert (back.eps, back.bundle, back.set, back.template_kwarg) == (0.25, "b", ["model.n_ctx=8192"],
                                                                     [("reasoning_effort", "high")])  # fmt: skip


def test_a_dead_worker_fails_each_of_its_arms_naming_its_log(monkeypatch, tmp_path):
    a = _args("--config", "c")
    monkeypatch.setattr(gate, "run_worker", lambda cmd, log, cwd, env: 1)
    got = gate.run_worker_arms(a, ["stream", "state"], tmp_path / "rec.json")
    assert {k: v["status"] for k, v in got.items()} == {
        "stream": gate.FAILED,
        "state": gate.FAILED,
    }
    assert "rec.worker.log" in got["stream"]["why"]

    def wrote(cmd, log, cwd, env):
        Path(cmd[cmd.index("--out") + 1]).write_text(
            json.dumps({"arms": {"stream": {"status": "PASSED", "why": "equal"}}})
        )
        return 0

    monkeypatch.setattr(gate, "run_worker", wrote)
    got = gate.run_worker_arms(a, ["stream", "state"], tmp_path / "rec.json")
    assert (
        got["stream"]["status"] == gate.PASSED and got["state"]["status"] == gate.FAILED
    )

    def wrote_then_died(
        cmd, log, cwd, env
    ):  # a record on disk is not a worker that finished
        wrote(cmd, log, cwd, env)
        return 1

    monkeypatch.setattr(gate, "run_worker", wrote_then_died)
    got = gate.run_worker_arms(a, ["stream"], tmp_path / "rec2.json")
    assert got["stream"]["status"] == gate.FAILED and "exited 1" in got["stream"]["why"]


def test_the_last_lines_say_each_arm_and_the_exit_status_any_failure():
    results = {
        "verdict": {"status": gate.PASSED, "why": "w"},
        "cost": {"status": gate.NOT_RUN, "why": "no url"},
    }
    lines = gate.summary_lines("cfg", results)
    assert lines[0] == f"{gate.FLAG} cfg" and len(lines) == 1 + len(gate.ARMS)
    assert lines[1].split()[:2] == ["verdict", "PASSED"] and "not asked" in lines[2]
    assert gate.exit_status(results) == 0
    assert (
        gate.exit_status({**results, "state": {"status": gate.FAILED, "why": "x"}}) == 1
    )


def _main(monkeypatch, *argv) -> int:
    monkeypatch.setattr(sys, "argv", [gate.FLAG, *argv])
    return gate.main()


def test_main_runs_the_verdict_on_a_template_and_writes_its_record(
    monkeypatch, tmp_path, capsys
):
    out = tmp_path / "rec.json"
    rc = _main(monkeypatch, "--template", str(FIXTURES / "qwen38_chat_template.jinja"), "--family", "qwen38",
               "--arms", "verdict", "--out", str(out))  # fmt: skip
    assert rc == 0
    rec = json.loads(out.read_text())
    assert (
        rec["arms"]["verdict"]["status"] == gate.PASSED
        and rec["arms"]["verdict"]["record"]["switch"]
    )
    printed = capsys.readouterr().out.splitlines()
    assert printed[-1] == f"record: {out}" and printed[-5].split()[:2] == [
        "verdict",
        "PASSED",
    ]
    tmp = _flipped(tmp_path, "qwen38", "  history: keep\n", "  history: drop\n")
    monkeypatch.setattr(
        gate, "LLMVP", tmp_path
    )  # the specs' directory is LLMVP / "formats"
    (tmp_path / "formats").mkdir()
    (tmp_path / "formats" / "qwen38.yaml").write_text((tmp / "qwen38.yaml").read_text())
    assert _main(monkeypatch, "--template", str(FIXTURES / "qwen38_chat_template.jinja"), "--family", "qwen38",
                 "--arms", "verdict", "--out", str(out)) == 1  # fmt: skip


def test_main_compares_two_records_without_a_model(monkeypatch, tmp_path, capsys):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(BEFORE))
    b.write_text(
        json.dumps(
            _record(
                "after",
                [_row(1, 500, 50, 150, 1900, 4000), _row(2, 300, 30, 90, 2100, 2000)],
            )
        )
    )
    assert _main(monkeypatch, "--compare", str(a), str(b)) == 0
    printed = capsys.readouterr().out
    assert (
        printed.startswith("# session-history cost: q35_on before -> after")
        and "depth at the last turn" in printed
    )


def test_wrong_arguments_exit_2_with_the_reason(monkeypatch, capsys):
    assert _main(monkeypatch, "--arms", "verdict") == 2
    assert "--config is required" in capsys.readouterr().err


def test_the_records_go_beside_the_other_onboarding_records():
    from onboarding import stream_gate

    default = Path(stream_gate.build_parser().parse_args([]).out)
    assert gate.OUT_DIR.parent == default.parent
    assert gate._default_out("cfg").parent == gate.OUT_DIR


def test_the_yaml_kwarg_round_trips():
    assert gate._kv("a=[1, 2]") == ("a", [1, 2]) and gate._kv("b=true") == ("b", True)
    assert yaml.safe_load(json.dumps("high")) == "high"


class _FakeWorker:
    """What compare_run reads of a Worker: its arguments, the renderer, the config's model, llama.cpp's
    tokenizer (here FakeVocab)."""

    def __init__(self, name: str, vocab: FakeVocab):
        family, _kind, _tokens, model = BANKED[name]
        m = {
            "thinking": "per_request",
            "thinking_available": True,
            "family": family,
            **model,
        }
        self.config = schema_config(model=SimpleNamespace(**m))
        self.a = SimpleNamespace(efforts=EFFORTS, template_kwarg=[])
        self.vocab = vocab

    def renderer(self):
        clear_cache()
        return get_renderer(self.config.model.family).for_config(self.config.model)

    def tokenize(self, text):
        return self.vocab.tok(text)

    def detok(self, ids):
        return self.vocab.detok(ids)


@pytest.mark.parametrize("name", ["qwen35", "qwen38", "gemma4"])
def test_the_stream_arm_compares_a_session_run_from_the_seats_own_positions(name):
    """compare_run over a run as Worker.session records it: the head's tokens, each turn's generation start and
    its put-back position (seat_after), and the probe's tokens at its first sample."""
    vocab = FakeVocab()
    w = _FakeWorker(name, vocab)
    r, keep, turns, ids = _session(name, vocab)
    head = vocab.tok("<|head|>persona text")
    for t in turns:
        n_gp = len(vocab.tok(r.render_generation_prompt(t["effort"])))
        t["gen_start"] = len(head) + t["span"][0] + (n_gp if keep else 0)
        t["seat_after"] = len(head) + t["span"][1]
        del t["span"]
    probe = gate.TapRecord(seat=None, prompt_ids=head + ids, tokens=[1])
    run = {
        "head": len(head),
        "turns": turns,
        "probe": probe,
        "health_before": {},
        "health_after": {},
    }
    family, _k, tokens, _m = BANKED[name]
    res = gate.compare_run(w, run, _src(name), tokens)
    assert res["status"] == gate.PASSED, res["why"]
    assert res["keep"] == keep and res["session_tokens"] == len(ids)
    # the head is not compared: a different persona changes nothing
    probe.prompt_ids = vocab.tok("<|other|>head!!") + ids
    run["head"] = len(vocab.tok("<|other|>head!!"))
    for t, n in zip(
        turns, [len(vocab.tok("<|other|>head!!")) - len(head)] * len(turns)
    ):
        t["gen_start"] += n
        t["seat_after"] += n
    assert gate.compare_run(w, run, _src(name), tokens)["status"] == gate.PASSED
    # a session whose turn holds one token more than the template writes fails, naming it
    probe.prompt_ids = (
        probe.prompt_ids[: run["head"] + 3]
        + [vocab._id("!")]
        + probe.prompt_ids[run["head"] + 3 :]
    )
    for t in turns:
        t["gen_start"] += 1
        t["seat_after"] += 1
    bad = gate.compare_run(w, run, _src(name), tokens)
    assert bad["status"] == gate.FAILED and '"!"' in bad["why"]


def test_a_probe_that_sampled_nothing_fails_the_stream_arm():
    w = _FakeWorker("qwen35", FakeVocab())
    run = {
        "head": 0,
        "turns": [],
        "probe": gate.TapRecord(seat=None),
        "health_before": {},
        "health_after": {},
    }
    assert "sampled nothing" in gate.compare_run(w, run, _src("qwen35"), {})["why"]


def test_the_subject_must_have_been_put_back_to_be_measured():
    """A drop family's subject: every turn took its checkpoint and at least one was restored (a turn already in
    the template's form is not cut, so its checkpoint is dropped: not a failure). A failed restore never passes.
    """
    before = {
        "checkpoint_captures": 10,
        "checkpoint_restores": 4,
        "checkpoint_drops": 6,
    }
    after = {"checkpoint_captures": 13, "checkpoint_restores": 6, "checkpoint_drops": 7}
    moved = gate.counter_deltas(before, after)
    assert moved == {"checkpoint_captures": 3, "checkpoint_restores": 2, "checkpoint_restore_failures": 0,
                     "checkpoint_drops": 1}  # fmt: skip
    assert gate.rollback_unmeasured(moved, 3, drops=True) is None
    assert "2 of 3 turns" in gate.rollback_unmeasured(
        {**moved, "checkpoint_captures": 2}, 3, drops=True
    )
    assert "no turn was put back" in gate.rollback_unmeasured(
        {**moved, "checkpoint_restores": 0}, 3, drops=True
    )
    assert "failed" in gate.rollback_unmeasured(
        {**moved, "checkpoint_restore_failures": 1}, 3, drops=False
    )
    assert (
        gate.rollback_unmeasured({}, 3, drops=False) is None
    )  # a keep family takes none


def test_a_server_that_refuses_introspection_fails_the_cost_arm_loudly(
    monkeypatch, tmp_path, capsys
):
    """Without introspection the arm cannot tell a field the server lacks from one it hides: it fails, naming the
    setting, and the record of the other arms is still written."""
    refused = {"data": None, "errors": [{"message": "introspection is disabled"}]}
    monkeypatch.setattr(gate, "gql", lambda *a, **k: refused)
    with pytest.raises(RuntimeError, match="introspection_enabled"):
        gate.type_fields("http://x/graphql", "CompletionResponse")
    out = tmp_path / "rec.json"
    rc = _main(monkeypatch, "--template", str(FIXTURES / "qwen35_chat_template.jinja"), "--family", "qwen",
               "--config", "qwen3.5-9b-3060", "--arms", "verdict,cost", "--url", "http://gpu-box:8008/graphql",
               "--out", str(out))  # fmt: skip
    rec = json.loads(out.read_text())
    assert rc == 1 and rec["arms"]["cost"]["status"] == gate.FAILED
    assert "introspection_enabled" in rec["arms"]["cost"]["why"]
    assert rec["arms"]["verdict"]["status"] == gate.PASSED


class _StateWorker:
    """What state_subject reads of a Worker, over the stand-in model: a subject session recorded as
    Worker.session records it (whose STATE is ``state``'s, its ids ``history``'s), and cold seats that run
    replica operations."""

    def __init__(
        self, kind, *, state=None, restores=2, self_test=False, chunking=0.0, off=0.0
    ):
        self.turns, self.prompts, self.history = _case(kind)
        self.state = list(self.history if state is None else state)
        self.a = SimpleNamespace(efforts=EFFORTS, eps=0.5, self_test=self_test)
        self.restores = restores
        self.vocab = FakeVocab()
        self.forced = _ids(gate.STATE_TOKENS, base=9000)
        self.runs = []
        # chunking: what a one-stream prefill moves (the same every time); off: how far the subject's state is
        # from its tokens' (a state slightly wrong)
        self.chunking, self.off = chunking, off

    def health(self):
        return {"checkpoint_captures": 0, "checkpoint_restores": 0}

    def drafting_off(self):
        import contextlib

        @contextlib.asynccontextmanager
        async def off():
            yield False

        return off()

    async def session(self, efforts, *, probe_tokens, probe_effort, forced=None):
        rec = gate.TapRecord(
            seat=None, prompt_ids=[0] * HEAD + self.history, tokens=list(self.forced)
        )
        rec.logits = _plus(_model(self.state, self.forced), self.off)
        return {"head": HEAD, "turns": self.turns, "prompts": self.prompts,
                "probe_start": self.turns[-1]["seat_after"], "probe": rec,
                "health_after": {"checkpoint_captures": 3, "checkpoint_restores": self.restores}}  # fmt: skip

    async def run_ops(self, ops, forced):
        self.runs.append(ops)
        logits = _model(gate.ops_tokens(ops), forced)
        return _plus(logits, self.chunking) if _one_stream(ops) else logits

    def tokenize(self, text):
        return self.vocab.tok(text)

    def renderer(self):
        clear_cache()
        return get_renderer("qwen")


def _one_stream(ops):
    """Whether ``ops`` prefill in one stream (the one-stream reference, a head graft in front or not)."""
    return sum(k in ("feed", "probe") for k, _s, _p in ops) == 1


#: The stand-in model's token for a grafted head (HEAD_MARK + the effort it was grafted at), and the effort of the
#: persona head a cold seat holds without a graft.
HEAD_MARK, PERSONA_EFFORT = 50_000, 10


class _HeadWorker(_StateWorker):
    """A config that grafts heads in a resident session (gpt-oss-120b-a5): the stand-in model reads the head the
    probe ran under (the last install or splice; the persona head's without one) in front of the tokens.
    """

    def __init__(self, kind, **kw):
        super().__init__(kind, **kw)
        self.backend = SimpleNamespace(_resident_active=True, _reasoning_head_swap=True)
        for t, effort in zip(self.turns, EFFORTS):
            t["effort"] = effort

    async def session(self, efforts, *, probe_tokens, probe_effort, forced=None):
        run = await super().session(
            efforts, probe_tokens=probe_tokens, probe_effort=probe_effort
        )
        head = [HEAD_MARK + probe_effort]
        run["probe"].logits = _plus(_model(head + self.state, self.forced), self.off)
        return run

    async def run_ops(self, ops, forced):
        self.runs.append(ops)
        grafts = [p for k, _s, p in ops if k in ("install", "splice")]
        head = [HEAD_MARK + (grafts[-1] if grafts else PERSONA_EFFORT)]
        logits = _model(head + gate.ops_tokens(ops), forced)
        return _plus(logits, self.chunking) if _one_stream(ops) else logits


def _state(w, drops=True, restricted=True):
    import asyncio

    return asyncio.run(gate.state_subject(w, drops, restricted))


def test_the_state_arm_passes_a_session_whose_state_is_its_history():
    w = _StateWorker("restricted cut")
    out = _state(w)
    assert out["subject_verdict"]["status"] == gate.PASSED, out["subject_verdict"]
    assert (
        out["exact"]["status"] == gate.PASSED
        and out["envelope"]["status"] == gate.PASSED
    )
    assert len(w.runs) == 4  # the replica twice, the one-stream prefill twice


def test_the_state_arm_fails_a_session_whose_state_is_not_its_tokens():
    """The session's ids are the history, its state another's (one answer token): (b1) sees it."""
    w0 = _StateWorker("restricted cut")
    wrong = list(w0.history)
    wrong[12] += 1
    out = _state(_StateWorker("restricted cut", state=wrong))
    assert (
        out["exact"]["status"] == gate.FAILED
        and out["subject_verdict"]["status"] == gate.FAILED
    )
    assert "not a cold prefill of its own tokens" in out["exact"]["why"]


def test_the_state_arm_fails_a_drop_family_that_was_never_put_back():
    out = _state(_StateWorker("restricted cut", restores=0))
    assert out["subject_verdict"]["status"] == gate.FAILED
    assert "no turn was put back" in out["subject_verdict"]["why"]


@pytest.mark.parametrize(
    "kind, restricted", [("restricted cut", True), ("full cut", False), ("keep", True)]
)
def test_the_self_test_on_the_wired_arm(kind, restricted):
    w = _StateWorker(kind, self_test=True)
    w.config = SimpleNamespace(restricted_profile=restricted, model=None)
    out = _state(w, drops=kind != "keep", restricted=restricted)
    assert set(out["seeded"]) == set(gate.SEEDS)
    assert all(v["status"] == gate.FAILED for v in out["seeded"].values())
    res = gate.judge_self_test(out["subject_verdict"], out["seeded"])
    assert res["status"] == gate.PASSED, res["why"]


def test_self_test_mode_runs_b_and_its_seeds_alone_and_says_so():
    import asyncio

    w = _StateWorker("restricted cut", self_test=True)
    w.config = SimpleNamespace(
        restricted_profile=True,
        model=SimpleNamespace(thinking_available=True, family="qwen"),
    )
    out = asyncio.run(gate.state_arm(w))
    assert out["identity"]["status"] == gate.NOT_RUN
    assert out["status"] == gate.PASSED and out["why"].startswith("self-test:")
    w = _StateWorker("restricted cut", self_test=True, restores=0)
    w.config = SimpleNamespace(
        restricted_profile=True,
        model=SimpleNamespace(thinking_available=True, family="qwen"),
    )
    out = asyncio.run(gate.state_arm(w))
    assert out["status"] == gate.FAILED and "clean run did not pass" in out["why"]


def test_self_test_needs_a_config_and_only_the_state_arm():
    assert "--self-test" in gate.check_args(_args("--self-test"))
    assert "--self-test" in gate.check_args(
        _args("--self-test", "--config", "c", "--arms", "verdict")
    )
    assert gate.check_args(_args("--self-test", "--config", "c")) is None
    assert (
        gate.check_args(_args("--self-test", "--config", "c", "--arms", "state"))
        is None
    )
    cmd = gate.worker_cmd(
        _args("--self-test", "--config", "c"), ["state"], Path("w.json")
    )
    assert gate.build_parser().parse_args(cmd[3:]).self_test


def test_main_sends_the_self_test_to_the_worker_as_the_state_arm(
    monkeypatch, tmp_path, capsys
):
    seen = {}

    def worker(cmd, log, cwd, env):
        seen["cmd"] = cmd
        why = "self-test: the session passes (...), and each seeded wrong state fails (...)"
        Path(cmd[cmd.index("--out") + 1]).write_text(
            json.dumps({"arms": {"state": {"status": gate.PASSED, "why": why}}})
        )
        return 0

    monkeypatch.setattr(gate, "run_worker", worker)
    out = tmp_path / "rec.json"
    assert (
        _main(
            monkeypatch, "--config", "qwen3.5-9b-3060", "--self-test", "--out", str(out)
        )
        == 0
    )
    cmd = seen["cmd"]
    assert "--self-test" in cmd and cmd[cmd.index("--arms") + 1] == "state"
    printed = capsys.readouterr().out
    assert "  state    PASSED   self-test:" in printed and "verdict  NOT RUN" in printed


def test_a_state_slightly_wrong_inside_the_chunking_envelope_fails_by_b1():
    """The 2026-12-14 question: (b2), the one-stream comparison, cannot see an error smaller than what chunking
    moves; (b1) decides, so the session fails."""
    out = _state(_StateWorker("restricted cut", chunking=0.05, off=0.002))
    assert out["envelope"]["status"] == gate.PASSED  # blind to it
    assert out["exact"]["status"] == gate.FAILED
    assert out["subject_verdict"]["status"] == gate.FAILED
    sound = _state(_StateWorker("restricted cut", chunking=0.05))
    assert sound["subject_verdict"]["status"] == gate.PASSED


def test_a_replica_that_would_not_rebuild_the_history_fails_the_arm(monkeypatch):
    real = gate.replica_ops

    def short(*args, **kw):
        ops = real(*args, **kw)
        return ops[:-1] + [(ops[-1][0], ops[-1][1], ops[-1][2][:-1])]

    monkeypatch.setattr(gate, "replica_ops", short)
    out = _state(_StateWorker("restricted cut"))
    assert out["subject_verdict"]["status"] == gate.FAILED
    assert "do not rebuild" in out["subject_verdict"]["why"]


def _rank_moved(xs, rank, d):
    """``xs`` with each position's ``rank``-th most likely token moved by ``d``."""
    out = []
    for x in xs:
        y = x.copy()
        y[np.argsort(x)[::-1][rank]] += d
        out.append(y)
    return out


def test_the_top_k_and_the_kl_each_catch_what_the_other_misses():
    """A low top-k token moved: the KL barely moves, the top-k does. The top token moved by no more than the
    noise's top-k: the top-k is within, the KL is not."""
    ref = _logits()
    low = gate.judge_exact(_rank_moved(ref, 19, 0.2), ref, _plus(ref, 0.02), eps=0.5)
    assert (
        low["status"] == gate.FAILED and f"top-{gate.TOP_K} max |dlogit|" in low["why"]
    )
    assert low["subject"]["max_kl"] < 2.25 * low["determinism"]["max_kl"]
    top = gate.judge_exact(
        _rank_moved(ref, 0, 0.3), ref, _rank_moved(ref, 19, 0.3), eps=0.5
    )
    assert top["status"] == gate.FAILED and "max KL" in top["why"]
    assert top["subject"]["topk_max_abs"] <= 1.5 * top["determinism"]["topk_max_abs"]


def test_a_session_that_grafts_heads_is_repeated_with_its_own_head_operations():
    """muse (resident, reasoning_head_swap): the session installs the turn's head at turn 0 and splices it at
    every later turn and at the probe; a replica on the persona head would compare another head's state.
    """
    turns, prompts, history = _case("full cut")
    for t, effort in zip(turns, (100, 0)):
        t["effort"] = effort
    ops = gate.replica_ops(turns, prompts, history, HEAD, restricted=False, probe_checkpoint=None,
                           probe_start=turns[-1]["seat_after"], head_swap=True, probe_effort=100)  # fmt: skip
    heads = [(k, s, p) for k, s, p in ops if k in ("install", "splice")]
    assert heads == [("install", 0, 100), ("splice", 11, 0), ("splice", 27, 100)]
    assert gate.ops_tokens(ops) == history  # head operations hold no tokens
    first = [k for k, _s, _p in ops]
    assert first[0] == "install" and first[first.index("probe") - 1] == "splice"
    plain = gate.replica_ops(turns, prompts, history, HEAD, restricted=False, probe_checkpoint=None,
                             probe_start=turns[-1]["seat_after"])  # fmt: skip
    assert not any(k in ("install", "splice") for k, _s, _p in plain)
    seeded = gate.seed_ops(ops, 11, "token", token=7)
    assert [(k, s) for k, s, _p in seeded if k in ("install", "splice")] == [("install", 0), ("splice", 11),
                                                                            ("splice", 27)]  # fmt: skip


def test_only_a_resident_session_with_head_swap_grafts_heads():
    def worker(resident, swap):
        return SimpleNamespace(
            backend=SimpleNamespace(
                _resident_active=resident, _reasoning_head_swap=swap
            )
        )

    assert gate.grafts_heads(worker(True, True))
    assert not gate.grafts_heads(worker(True, False)) and not gate.grafts_heads(
        worker(False, True)
    )
    assert not gate.grafts_heads(SimpleNamespace())


class _Engine:
    def __init__(self, drafter=True, scheme=(2, 1)):
        self._spec = object() if drafter else None
        self._spec_scheme = tuple(scheme) if scheme is not None else None
        self.calls = []

    def set_draft_scheme(self, scheme):
        self.calls.append(scheme)
        self._spec_scheme = tuple(scheme) if scheme is not None else None


def _worker_with(engine):
    w = gate.Worker(SimpleNamespace(), None)
    w.backend = SimpleNamespace(_engine=engine)
    return w


def test_the_state_arm_holds_drafting_off_and_gives_the_scheme_back():
    import asyncio

    async def run(engine, fail=False):
        async with _worker_with(engine).drafting_off() as drafts:
            seen = engine._spec_scheme
            if fail:
                raise RuntimeError("an arm failed")
        return drafts, seen

    engine = _Engine()
    assert asyncio.run(run(engine)) == (True, (0,))
    assert engine._spec_scheme == (2, 1) and engine.calls == [[0], [2, 1]]
    engine = _Engine(scheme=None)
    with pytest.raises(RuntimeError):
        asyncio.run(run(engine, fail=True))
    assert engine._spec_scheme is None  # given back after a failure too
    plain = _Engine(drafter=False)
    assert asyncio.run(run(plain)) == (False, (2, 1)) and plain.calls == []


def test_the_replica_runs_each_operation_on_its_cold_seat():
    import asyncio

    w = gate.Worker(SimpleNamespace(), None)
    calls = []
    seat = SimpleNamespace(n_tokens=HEAD)

    async def fresh_seat():
        return "sid", seat

    async def stream(seat_, tokens, max_tokens, **kw):
        calls.append(("stream", list(tokens), max_tokens, kw.get("tap", False)))
        return gate.TapRecord(seat=seat_, logits=["L"]) if kw.get("tap") else None

    async def cut(seat_, pos):
        calls.append(("cut", pos))

    async def head_op(seat_, kind, effort):
        calls.append((kind, effort))

    async def end_session(sid):
        calls.append(("end", sid))

    w.fresh_seat, w.stream, w.cut, w.head_op = fresh_seat, stream, cut, head_op
    w.mgr = SimpleNamespace(end_session=end_session)
    ops = [
        ("install", 0, 100),
        ("feed", 0, [1, 2]),
        ("cut", 1, None),
        ("splice", 1, 0),
        ("probe", 1, [3]),
    ]
    assert asyncio.run(w.run_ops(ops, [9])) == ["L"]
    assert calls == [("install", 100), ("stream", [1, 2], 1, False), ("cut", HEAD + 1), ("splice", 0),
                     ("stream", [3], gate.STATE_TOKENS, True), ("end", "sid")]  # fmt: skip


def test_the_wired_arm_records_a_replica_with_head_operations():
    """2026-12-15, muse on the cards: the record's summary of the replica took len() of a head operation's effort."""
    assert gate.describe_ops([("install", 0, 100), ("feed", 0, [1, 2]), ("cut", 1, None), ("probe", 1, [3])]) == [
        ("install", 0, 100), ("feed", 0, 2), ("cut", 1, 0), ("probe", 1, 1)]  # fmt: skip
    w = _StateWorker("full cut")
    for t, effort in zip(w.turns, (100, 0)):
        t["effort"] = effort
    w.backend = SimpleNamespace(_resident_active=True, _reasoning_head_swap=True)
    out = _state(w, drops=True, restricted=False)
    assert out["subject_verdict"]["status"] == gate.PASSED, out["subject_verdict"]
    assert ("install", 0, 100) in [tuple(op) for op in out["replica"]]
    assert all(
        any(k == "splice" for k, _s, _p in ops)
        for ops in w.runs
        if not _one_stream(ops)
    )


def test_the_one_stream_reference_runs_under_the_probes_head_where_heads_are_grafted():
    """gpt-oss-120b-a5 on the Mac, 2026-12-15: the reference ran on the persona head ("Reasoning: low") and the
    session's probe on "high", so (b2) compared two prompts and failed a session (b1) had found bit-identical.
    """
    history = _ids(5)
    assert gate.one_stream_ops(history) == [("probe", 0, history)]
    grafted = gate.one_stream_ops(history, head_swap=True, probe_effort=50)
    assert grafted == [("install", 0, 50), ("probe", 0, history)]
    assert gate.ops_tokens(grafted) == history
    w = _HeadWorker("full cut", chunking=0.01)
    out = _state(w, drops=True, restricted=False)
    assert out["subject_verdict"]["status"] == gate.PASSED, out["subject_verdict"]
    assert out["reference"] == [
        ("install", 0, EFFORTS[-1]),
        ("probe", 0, len(w.history)),
    ]
    refs = [ops for ops in w.runs if _one_stream(ops)]
    assert len(refs) == 2 and all(ops[0] == ("install", 0, EFFORTS[-1]) for ops in refs)
    # the envelope is the chunking the stand-in puts on one stream, not a head's worth
    assert out["envelope"]["envelope"]["topk_max_abs"] < 0.05
    assert not out["envelope"]["shared_flips"]


def test_one_stream_under_the_wrong_head_would_see_no_seed():
    """Why the head matters on (b2) even though (b1) decides: one stream on the persona head differs from the
    replica at every position, so its envelope swallows any wrong state. Under the probe's head each seed fails
    (b2) on its own as well."""
    out = _state(
        _HeadWorker("full cut", chunking=0.01, self_test=True),
        drops=True,
        restricted=False,
    )
    assert out["subject_verdict"]["status"] == gate.PASSED, out["subject_verdict"]
    assert {k: v["one_stream_alone"] for k, v in out["seeded"].items()} == {
        k: gate.FAILED for k in gate.SEEDS
    }
    assert (
        gate.judge_self_test(out["subject_verdict"], out["seeded"])["status"]
        == gate.PASSED
    )


def _flip(xs, at):
    """``xs`` with a clear top-1 moved at each position in ``at``."""
    out = [x.copy() for x in xs]
    for k in at:
        out[k][int(np.argmax(xs[k]))] -= 10.0
    return out


def _wide(xs, d):
    """``xs`` with the top-1 raised by ``d``: a wide difference on the top tokens that keeps every argmax."""
    return [x + np.float32(d) * (np.arange(len(x)) == np.argmax(x)) for x in xs]


def test_a_flip_a_control_pair_shares_is_the_controls():
    """gpt-oss at 100,0,100: the replica's turn 2 was decoded under the low head and the reference's under the high,
    so the replica moves the argmax against one stream at some positions, and a session exact by (b1) moves it at
    the same ones. Only a flip where every control pair held the argmax is the session's.
    """
    ref = _logits()
    chunked = _wide(_flip(ref, [5, 9]), 10.5)
    same = gate.judge_envelope(_flip(ref, [5, 9]), ref, ref, chunked, eps=0.5)
    assert same["status"] == gate.PASSED, same["why"]
    assert same["shared_flips"] == [5, 9] and "at 2 position(s)" in same["why"]
    own = gate.judge_envelope(_flip(ref, [5, 12]), ref, ref, chunked, eps=0.5)
    assert own["status"] == gate.FAILED
    assert "moved at 1 position(s)" in own["why"] and "'position': 12" in own["why"]
    assert "where the control pairs held it" in own["why"]
    assert "against its repeat" in own["why"] and "against the replica" in own["why"]
    # the determinism pair's flips are shared too
    run = gate.judge_envelope(
        _flip(ref, [7]), ref, _wide(_flip(ref, [7]), 10.5), ref, eps=0.5
    )
    assert run["status"] == gate.PASSED and run["shared_flips"] == [7]
    # (b1) on a box that does not reproduce itself: its replicas' own flips
    noisy = _wide(_flip(ref, [5]), 10.5)
    assert (
        gate.judge_exact(_flip(ref, [5]), ref, noisy, eps=0.5)["status"] == gate.PASSED
    )
    moved = gate.judge_exact(_flip(ref, [6]), ref, noisy, eps=0.5)
    assert moved["status"] == gate.FAILED and "'position': 6" in moved["why"]
