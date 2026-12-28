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
    "kimi31": ("kimi3", "caller", {}, {}),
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


def _session(
    name: str,
    vocab: FakeVocab,
    *,
    mangle=None,
    unreasoned_turns="template",
    reasoned=None,
    put_back=None,
) -> tuple:
    """What a session's seat holds after three turns and the fourth's prompt (session_turn's renderer calls; a
    drop family's turns put back to prior_answer_segments, a keep family's the model's own text after our
    generation prompt), as fake tokens, with each kept turn's span; ``mangle`` edits the text first. On a config
    that keeps its unreasoned turns (``unreasoned_turns``), a drop family's turn without reasoning holds our
    generation prompt, the answer and the closer's part the model writes. The fake model reasons where the turn's
    effort opens thinking (``reasoned`` overrides, one value per turn; None: the FSM could not read the turn, which
    the session commits as decoded). ``put_back`` (one bool per turn) overrides what the session did, for a session
    that breaks the rule. Each turn records "reasoned" (as Worker.session does), "kept" (what the rule holds as
    decoded) and "decoded" (what this session held so).
    """
    r = _renderer(name)
    keep = r.s.thinking.history == "keep"
    as_decoded = unreasoned_turns == "as_decoded"
    _frame, part = gate.answer_frame(r)
    turns, ids = [], []
    for i, (ask, content, effort) in enumerate(
        zip(gate.SESSION_ASKS, CONTENTS, EFFORTS)
    ):
        thought = r.resolve(effort).think if reasoned is None else reasoned[i]
        back = not keep and thought is not None and (thought or not as_decoded)
        back = back if put_back is None else put_back[i]
        segs = (
            r.render_turn_transition_segments() if i else []
        ) + r.render_user_segments(ask)
        ids += vocab.tok(join_segments(segs))
        start = len(ids)
        if back:
            ids += vocab.tok(join_segments(r.prior_answer_segments(content)))
        elif keep:
            ids += vocab.tok(
                r.render_generation_prompt(effort) + f"model words {i}" + content
            )
        else:
            ids += vocab.tok(r.render_generation_prompt(effort) + content + part)
        turns.append(
            {
                "ask": ask,
                "content": content,
                "effort": effort,
                "reasoned": thought,
                "kept": keep or (as_decoded and thought is False),
                "decoded": not back,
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


def _compare(name: str, vocab: FakeVocab, *, mangle=None, ours=None, **session) -> dict:
    family, _kind, tokens, _model = BANKED[name]
    r, keep, turns, mine = _session(name, vocab, mangle=mangle, **session)
    src = _src(name)
    kwargs = {**tokens, **gate.switches_for(src, think=r.resolve(EFFORTS[-1]).think)}
    text = gate.render(src, gate.history_messages(turns, gate.PROBE_ASK), kwargs)
    user_open = join_segments([s for s in r.render_user_segments("") if s[1]][:1])
    frame, part = gate.answer_frame(r)
    he = r.s.thinking.history_empty or ""
    header = frame[: len(frame) - len(he)] if he else frame
    ours = mine if ours is None else ours(mine)
    expected = []
    for kind, value in gate.expected_pieces(
        text, turns, user_open=user_open, frame=frame, part=part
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


#: The banked templates whose sessions put turns back (a drop family on a model that can think), on which a config
#: may keep its unreasoned turns.
DROPPING = [
    n
    for n in MATCHABLE
    if BANKED[n][1] != "keep"
    and _renderer(n).s.thinking.history == "drop"
    and BANKED[n][3].get("thinking_available", True)
]


@pytest.mark.parametrize("name", DROPPING)
def test_a_session_that_keeps_its_unreasoned_turns_holds_its_templates_framing(name):
    """On a config that keeps its unreasoned turns, every template a session can match: the turns that reasoned in
    the template's form, the effort-0 turn of a family whose 0 does not think spliced from the seat and its framing
    compared."""
    res = _compare(name, FakeVocab(), unreasoned_turns="as_decoded")
    assert res["equal"], res["differences"]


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
        gate.expected_pieces("<u>a<x>b", [{"ask": "a", "content": "b", "span": (0, 1), "kept": True}],
                             user_open="<u>", frame="<y>", part="")  # fmt: skip


def test_expected_pieces_splices_only_the_turns_kept_as_decoded():
    """A turn put back stays template text; a kept turn's frame, content and closer part become the seat's span."""
    text = "<u>a<m>A<e><n><u>b<m>B<e><n><u>c"
    turns = [{"ask": "a", "content": "A", "span": (2, 6), "kept": False},
             {"ask": "b", "content": "B", "span": (9, 14), "kept": True}]  # fmt: skip
    assert gate.expected_pieces(text, turns, user_open="<u>", frame="<m>", part="<e>") == [
        ("text", "<u>a<m>A<e><n><u>b"), ("seat", (9, 14)), ("text", "<n><u>c")]  # fmt: skip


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
    elif (
        kind == "full mixed"
    ):  # turn 1 cut back, turn 2 kept (a config that keeps its unreasoned turns)
        turns = [_turn(0, 14, 11), _turn(11, 30, 35)]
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
    ("full mixed", False, 50, [("feed", 0, 14), ("cut", 11, 0), ("feed", 11, 19),
                               *[("feed", x, 1) for x in range(30, 35)], ("probe", 35, 25)]),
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
    "kind", ["restricted cut", "restricted no cut", "full cut", "full mixed", "keep"]
)
def test_the_self_test_passes_a_sound_arm_and_every_seed_fails_it(kind):
    """The --self-test's pure part: the subject's state is its history's (the stand-in model), the replica rebuilds
    that history, each seed changes it, and (b1) must pass the first and fail every seed.
    """
    turns, prompts, history = _case(kind)
    restricted = not kind.startswith("full")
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
    # the three kinds of spare the boot line can state
    for boot, said in (
        ({"spares": 4, "band_mib": 201.0, "window_cells": None, "whole_copies": False}, "201.0 MiB for the band"),
        ({"spares": 1, "band_mib": None, "window_cells": 1024, "whole_copies": False}, "one window of 1024 cells each"),
        ({"spares": 1, "band_mib": None, "window_cells": None, "whole_copies": True},
         "each a whole copy of its seat in a stream of its own"),
    ):  # fmt: skip
        ok["server"]["boot_line"] = {**boot, "line": "x"}
        lines = gate.judge_cost(ok)["lines"]
        assert any(f"spares: {boot['spares']}, {said}" in ln for ln in lines), lines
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
    monkeypatch, tmp_path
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

    # A session cut short by --turns never reaches the question that asks for the facts, and a server log
    # that was not given was not read. 2026-12-18: a 12-turn run on DeepSeek-V4.1-Flash-1214 reported three
    # facts "False" and "no spare-band boot line in the server's log", of a log nobody had opened.
    assert rec["summary"]["recall"] == {} and "boot_line" not in rec["server"]
    assert not any("recall_answer" in row for row in rec["turns"])
    res = gate.judge_cost(rec)
    assert res["status"] == gate.PASSED
    asked = f"recall: not asked (2 of {len(gate.COST_TASKS)} turns"
    assert any(ln.startswith(asked) for ln in res["lines"]), res["lines"]
    assert any("boot line was not read (no --server-log" in ln for ln in res["lines"])
    assert not any("no spare-band boot line" in ln for ln in res["lines"])
    # the whole script with the server's log: the last answer is read for the facts, the log for its line
    log = tmp_path / "server.log"
    log.write_text("a server that logged nothing about spares\n")
    full = gate.run_cost(
        "http://x/graphql",
        effort=100,
        turns=len(gate.COST_TASKS),
        max_tokens=64,
        temperature=None,
        label="t",
        server_log=log,
    )
    assert full["summary"]["recall"] == {"BRASS-41": True, "EXP-7": True, "06:15": True}
    assert "recall_answer" in full["turns"][-1] and full["server"]["boot_line"] is None
    lines = gate.judge_cost(full)["lines"]
    assert any(ln.startswith("recall: BRASS-41 True") for ln in lines), lines
    assert any("no spare-band boot line in the server's log" in ln for ln in lines)
    assert not any("was not read" in ln for ln in lines)


def test_the_boot_line_is_read_from_what_the_backend_logs(tmp_path, caplog):
    """The regex is held to the backend's own boot line (llama_cpp_backend._log_turn_spares), all three kinds."""
    from inference.backends.llama_cpp_backend import LlamaCppBackend

    ctx = SimpleNamespace(state_seq_size=lambda seq, flags: 52_690_944)
    primary = SimpleNamespace(_ctx=ctx)
    heads = {"default": SimpleNamespace(seq=1, n_tokens=900)}

    def backend(streams=False, **kw):
        return SimpleNamespace(
            _per_seq_window_streams=lambda: streams,
            _header_arch=lambda: "deepseek41",
            **kw,
        )

    with caplog.at_level(logging.INFO):
        LlamaCppBackend._log_turn_spares(
            backend(_is_hybrid=True), primary, heads, range(5, 9)
        )
        LlamaCppBackend._log_turn_spares(backend(_is_hybrid=False, _swa_window=1024), primary, heads,
                                         range(3, 4))  # fmt: skip
        LlamaCppBackend._log_turn_spares(backend(streams=True, _is_hybrid=False, _swa_window=128), primary, heads,
                                         range(2, 3))  # fmt: skip
    lines = [
        r.getMessage() for r in caplog.records if "turn checkpoints" in r.getMessage()
    ]
    log = tmp_path / "server.log"
    log.write_text(f"boot\n{lines[0]}\n")
    got = gate.boot_line(log)
    assert got["spares"] == 4 and got["band_mib"] == pytest.approx(
        4 * 52_690_944 / 2**20, abs=0.05
    )
    assert got["whole_copies"] is False
    log.write_text(f"{lines[1]}\n")
    assert gate.boot_line(log)["window_cells"] == 1024
    # a cache that keeps a stream per sequence: counted, said to be whole copies, and not priced
    log.write_text(f"{lines[2]}\n")
    got = gate.boot_line(log)
    assert (
        got["spares"],
        got["whole_copies"],
        got["band_mib"],
        got["window_cells"],
    ) == (1, True, None, None)
    log.write_text("no band here\n")
    assert gate.boot_line(log) is None
    assert "error" in gate.boot_line(tmp_path / "missing.log")


# ── arguments, the worker hand-off, the report ───────────────────────────────


def _args(*argv):
    return gate.build_parser().parse_args(list(argv))


def test_the_arms_and_efforts_are_parsed_strictly():
    assert _args().arms == gate.DEFAULT_ARMS and _args().efforts == (100, 0, 100)
    assert _args("--arms", "unreasoned").arms == ("unreasoned",) and _args().runs == 3
    assert _args().seed == gate.UNREASONED_SEED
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
        (["--config", "c", "--arms", "unreasoned", "--runs", "0"], "--runs 0"),
        (["--config", "c", "--arms", "unreasoned", "--seed", "-1"], "--seed -1"),
        (
            [
                "--config",
                "c",
                "--arms",
                "unreasoned",
                "--seed",
                str(2**32 - 2),
                "--runs",
                "2",
            ],
            "a sampler seed",
        ),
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
    a = _args("--config", "c", "--arms", "unreasoned", "--runs", "2", "--effort", "0", "--turns", "6",
              "--cost-max-tokens", "512", "--temperature", "0.6", "--seed", "99")  # fmt: skip
    back = gate.build_parser().parse_args(
        gate.worker_cmd(a, ["unreasoned"], tmp_path / "w.json")[3:]
    )
    assert (back.arms, back.runs, back.effort, back.turns, back.cost_max_tokens, back.temperature, back.seed) == (
        ("unreasoned",), 2, 0, 6, 512, 0.6, 99)  # fmt: skip
    back = gate.build_parser().parse_args(
        gate.worker_cmd(_args("--config", "c"), ["stream"], tmp_path / "w")[3:]
    )
    assert (back.effort, back.temperature) == (None, None)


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
    assert printed[-1] == f"record: {out}" and printed[-1 - len(gate.ARMS)].split()[
        :2
    ] == [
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

    def __init__(self, name: str, vocab: FakeVocab, unreasoned_turns="template"):
        family, _kind, _tokens, model = BANKED[name]
        m = {
            "thinking": "per_request",
            "thinking_available": True,
            "family": family,
            "unreasoned_turns": unreasoned_turns,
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


def _stream_run(name: str, vocab: FakeVocab, **session) -> tuple:
    """A run of ``_session``'s seat as Worker.session records it, behind a persona head: (renderer, keep, run, ids
    past the head). A turn held as decoded starts generating after our generation prompt; a put-back turn's
    generation start is not read."""
    r, keep, turns, ids = _session(name, vocab, **session)
    head = vocab.tok("<|head|>persona text")
    for t in turns:
        n_gp = len(vocab.tok(r.render_generation_prompt(t["effort"])))
        t["gen_start"] = len(head) + t["span"][0] + (n_gp if t.pop("decoded") else 0)
        t["seat_after"] = len(head) + t["span"][1]
        del t["span"], t["kept"]
    probe = gate.TapRecord(seat=None, prompt_ids=head + ids, tokens=[1])
    run = {
        "head": len(head),
        "turns": turns,
        "probe": probe,
        "health_before": {},
        "health_after": {},
    }
    return r, keep, run, ids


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


@pytest.mark.parametrize("name", ["qwen35", "gemma4", "inkling2"])
def test_the_stream_arm_follows_a_config_that_keeps_its_unreasoned_turns(name):
    """compare_run on a config that keeps its unreasoned turns: at efforts 100, 0, 100 a drop family's second turn
    does not reason and is held as decoded (inkling's with the closer's part its model writes), compared by its
    framing; the turns that reasoned in the template's form."""
    vocab = FakeVocab()
    _r, _keep, run, ids = _stream_run(name, vocab, unreasoned_turns="as_decoded")
    w = _FakeWorker(name, vocab, "as_decoded")
    res = gate.compare_run(w, run, _src(name), BANKED[name][2])
    assert res["status"] == gate.PASSED, res["why"]
    assert res["kept_turns"] == [2] and res["put_back"] is None
    assert res["session_tokens"] == len(ids)


@pytest.mark.parametrize("name", ["qwen35", "inkling2"])
def test_the_stream_arm_holds_each_turn_to_the_configs_rule(name):
    """The default: every turn in the template's form, so a session that kept its unreasoned turn fails. A config
    that keeps its unreasoned turns: a session that put that turn back fails, and so does one that kept a turn that
    reasoned. Under either, a turn the FSM could not read, committed raw, fails."""
    tokens = BANKED[name][2]

    def status(config, session="template", **over):
        vocab = FakeVocab()
        _r, _keep, run, _ids = _stream_run(
            name, vocab, unreasoned_turns=session, **over
        )
        res = gate.compare_run(
            _FakeWorker(name, vocab, config), run, _src(name), tokens
        )
        return res["status"]

    assert status("template") == gate.PASSED
    assert status("template", "as_decoded") == gate.FAILED
    assert status("as_decoded", "as_decoded") == gate.PASSED
    assert status("as_decoded", "template") == gate.FAILED
    kept_a_thought = dict(reasoned=(True, True, True), put_back=(True, False, True))
    assert status("as_decoded", "as_decoded", **kept_a_thought) == gate.FAILED
    for config in ("template", "as_decoded"):
        assert status(config, config, reasoned=(True, None, True)) == gate.FAILED


def test_with_no_turn_that_reasoned_the_put_back_is_not_run_and_the_kept_turns_compared():
    """A config that keeps its unreasoned turns, and no answered turn reasoned: nothing was put back, so the
    put-back part is NOT RUN with that reason, and the arm's verdict is the kept turns' comparison alone (a framing
    one token off still fails). Under the default the same model's turns are all put back, as at HEAD.
    """
    no = (False, False, False)
    vocab = FakeVocab()
    _r, _keep, run, ids = _stream_run(
        "qwen35", vocab, unreasoned_turns="as_decoded", reasoned=no
    )
    w = _FakeWorker("qwen35", vocab, "as_decoded")
    res = gate.compare_run(w, run, _src("qwen35"), {})
    assert res["status"] == gate.PASSED and res["kept_turns"] == [1, 2, 3]
    assert res["put_back"]["status"] == gate.NOT_RUN
    assert "no answered turn reasoned" in res["put_back"]["why"]
    assert "put-back NOT RUN" in res["why"]
    probe = run["probe"]
    probe.prompt_ids = (
        probe.prompt_ids[: run["head"] + 3]
        + [vocab._id("!")]
        + probe.prompt_ids[run["head"] + 3 :]
    )
    for t in run["turns"]:
        t["gen_start"] += 1
        t["seat_after"] += 1
    bad = gate.compare_run(w, run, _src("qwen35"), {})
    assert bad["status"] == gate.FAILED and '"!"' in bad["why"]
    vocab = FakeVocab()
    _r, _keep, run, _ids = _stream_run("qwen35", vocab, reasoned=no)
    res = gate.compare_run(_FakeWorker("qwen35", vocab), run, _src("qwen35"), {})
    assert res["status"] == gate.PASSED and res["put_back"] is None
    assert res["kept_turns"] == []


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
    """A drop family's subject: every turn took its checkpoint and at least one was restored (a turn with no
    reasoning is kept as decoded, and a turn already in the template's form is not cut: their checkpoints are
    dropped, not a failure). A failed restore never passes.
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


def _state(w, drops=True, restricted=True, as_decoded=False):
    import asyncio

    return asyncio.run(gate.state_subject(w, drops, restricted, as_decoded))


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
        model=SimpleNamespace(
            thinking_available=True, family="qwen", unreasoned_turns="template"
        ),
    )
    out = asyncio.run(gate.state_arm(w))
    assert out["identity"]["status"] == gate.NOT_RUN
    assert out["status"] == gate.PASSED and out["why"].startswith("self-test:")
    w = _StateWorker("restricted cut", self_test=True, restores=0)
    w.config = SimpleNamespace(
        restricted_profile=True,
        model=SimpleNamespace(
            thinking_available=True, family="qwen", unreasoned_turns="template"
        ),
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


# ── a config that keeps its unreasoned turns: the state arm ─────────────────────


def test_with_no_turn_that_reasoned_the_state_arms_put_back_is_not_run():
    """A config that keeps its unreasoned turns and a subject none of whose turns reasoned: no restore is asked for,
    the put-back part is NOT RUN with that reason, and (b) still judges the subject; a turn that reasoned and was
    never put back still fails, and so do fewer checkpoints than turns. The default keeps HEAD's check.
    """
    w = _StateWorker("restricted no cut", restores=0)
    for t in w.turns:
        t["reasoned"] = False
    out = _state(w, as_decoded=True)
    assert out["subject_verdict"]["status"] == gate.PASSED, out["subject_verdict"]
    assert out["put_back"]["status"] == gate.NOT_RUN
    assert "put-back NOT RUN" in out["subject_verdict"]["why"]
    assert _state(w)["subject_verdict"]["status"] == gate.FAILED
    w.turns[0]["reasoned"] = True
    out = _state(w, as_decoded=True)
    assert out["subject_verdict"]["status"] == gate.FAILED
    assert "no turn was put back" in out["subject_verdict"]["why"]


def test_a_subject_whose_put_back_is_not_run_still_needs_every_checkpoint():
    moved = {"checkpoint_captures": 2, "checkpoint_restores": 0}
    assert gate.rollback_unmeasured(moved, 3, drops=True, expect_restore=False)
    assert (
        gate.rollback_unmeasured(
            {**moved, "checkpoint_captures": 3}, 3, drops=True, expect_restore=False
        )
        is None
    )
    assert gate.rollback_unmeasured(
        {**moved, "checkpoint_restore_failures": 1}, 3, drops=True, expect_restore=False
    )


# ── the unreasoned arm ───────────────────────────────────────────────────────


def _rows(
    n, *, gen=10, reasoned=False, replay=0, fresh=50, prefill_ms=100.0, tag="a"
) -> list:
    """scripted_run's rows for ``n`` turns; ``tag`` stands for the tokens each turn generated (its digest)."""
    return [
        {"turn": i + 1, "generated": gen, "reasoned": reasoned, "cached_prefix": 100 * i, "fresh_prefill": fresh,
         "prefill_ms": prefill_ms, "replay": replay, "dropped": 0, "end_reason": "completed", "digest": f"{tag}{i}"}
        for i in range(n)
    ]  # fmt: skip


def _summary(n=24, *, ended_at=None, **rows) -> dict:
    ended = (
        None
        if ended_at is None
        else {"turn": ended_at, "why": "DegenerateGenerationError: x"}
    )
    done = n if ended_at is None else ended_at - 1
    return gate.summarize_run(_rows(done, **rows), ended, n, "BRASS-41")


def _runs(n, **rows) -> list:
    """``n`` runs that sampled independently: each wrote its own tokens."""
    return [_summary(tag=f"r{k}-", **rows) for k in range(n)]


def test_a_run_counts_its_rereads_and_their_share_of_the_prefill_that_carried_them():
    """Each turn's replay is re-read by the turn after it: 20 of that turn's 50 fresh tokens, so 0.4 of its 100 ms;
    the last turn's replay is read by no turn of the session."""
    s = _summary(4, replay=20)
    assert (s["reread_tokens"], s["reread_s"]) == (60, 0.1)
    assert s["finished"] and s["turns"] == 4 and s["generated"] == 40
    assert s["depth_last_turn"] == 300 + 50 + 10 and s["turns_without_reasoning"] == 4
    assert s["recall"]["BRASS-41"]
    ended = _summary(24, ended_at=11)
    assert not ended["finished"] and ended["turns"] == 10 and ended["recall"] == {}


def test_the_verdict_holds_the_kept_side_to_the_template_sides_endings_and_tokens():
    same = {"template": [_summary(gen=10)] * 3, "as_decoded": [_summary(gen=14)] * 3}
    ok = gate.judge_unreasoned(same, effort=0, tasks=24)
    assert ok["status"] == gate.PASSED and ok["why"].startswith("as_decoded SUPPORTED")
    assert ok["lines"][-2] == f"criterion: {gate.UNREASONED_CRITERION}"
    assert ok["lines"][-1] == ok["why"] and "1.40 x" in ok["why"]
    longer = {"template": [_summary(gen=10)] * 3, "as_decoded": [_summary(gen=16)] * 3}
    bad = gate.judge_unreasoned(longer, effort=0, tasks=24)
    assert bad["status"] == gate.FAILED and bad["why"].startswith(
        "as_decoded NOT SUPPORTED"
    )
    early = {
        "template": [_summary(gen=10)] * 3,
        "as_decoded": [
            _summary(gen=10),
            _summary(ended_at=11, gen=10),
            _summary(gen=10),
        ],
    }
    bad = gate.judge_unreasoned(early, effort=0, tasks=24)
    assert bad["status"] == gate.FAILED and "ended early 1 against 0" in bad["why"]
    assert any("at turn 11: DegenerateGenerationError" in ln for ln in bad["lines"])
    both = {"template": early["as_decoded"], "as_decoded": early["as_decoded"]}
    assert gate.judge_unreasoned(both, effort=0, tasks=24)["status"] == gate.PASSED


class _ArmWorker:
    """What unreasoned_arm reads of a Worker: its arguments, its config, and scripted_session, here handing out
    ``warmup`` first, then ``outcomes[side]`` in order, and recording each call (side, seed, run).
    """

    def __init__(self, family="qwen", outcomes=None, warmup=None, **args):
        from conftest import make_config

        self.config = make_config({"family": family})
        self.a = SimpleNamespace(**{"effort": None, "turns": 24, "cost_max_tokens": 64, "temperature": None,
                                    "runs": 3, "seed": 100, **args})  # fmt: skip
        self.outcomes = outcomes or {}
        self.warmup = warmup or _summary(tag="w")
        self.calls: list = []

    async def scripted_session(self, side, *, seed, **run):
        self.calls.append((side, seed, run))
        got = self.warmup if len(self.calls) == 1 else self.outcomes[side].pop(0)
        return {**got, "side": side, "seed": seed}


def _arm(w) -> dict:
    import asyncio

    return asyncio.run(gate.unreasoned_arm(w))


def test_the_arm_warms_up_then_alternates_the_values_with_paired_seeds():
    """One discarded warm-up (template, run 1's seed), then run i of each value with seed --seed + i: the seeds pair
    the two values' runs and are in the report and the record."""
    w = _ArmWorker(
        outcomes={"template": _runs(3, gen=10), "as_decoded": _runs(3, gen=30)}
    )
    out = _arm(w)
    assert [(side, seed) for side, seed, _ in w.calls] == [("template", 100)] + [
        (side, seed) for seed in (100, 101, 102) for side in ("template", "as_decoded")
    ]
    run = w.calls[0][2]
    assert (run["effort"], run["max_tokens"], run["temperature"]) == (0, 64, 0.7)
    assert run["tasks"] == gate.COST_TASKS
    assert out["status"] == gate.FAILED and out["why"].startswith(
        "as_decoded NOT SUPPORTED"
    )
    assert out["seeds"] == [100, 101, 102] and out["lines"][0].startswith("seeds:")
    assert "100, 101, 102 (--seed 100)" in out["lines"][0]
    assert [r["seed"] for r in out["sides"]["as_decoded"]] == [100, 101, 102]
    assert out["warmup"]["seed"] == 100 and len(out["sides"]["template"]) == 3
    w = _ArmWorker(outcomes={"template": _runs(2), "as_decoded": _runs(2)}, runs=2, effort=10,
                   turns=5, temperature=0.3, seed=7)  # fmt: skip
    out = _arm(w)
    assert out["status"] == gate.PASSED and len(w.calls) == 5 and out["seeds"] == [7, 8]
    assert (w.calls[1][2]["effort"], w.calls[1][2]["temperature"]) == (10, 0.3)
    assert w.calls[1][2]["tasks"] == gate.COST_TASKS[:5]


def test_two_runs_that_wrote_the_same_tokens_stop_the_arm_not_run():
    """Runs of one value with different seeds that wrote the same tokens throughout: the measurement did not sample,
    so the arm says so and stops at once, NOT RUN, rather than count one session twice.
    """
    twice = [_summary(tag="same"), _summary(tag="same"), _summary(tag="x")]
    w = _ArmWorker(outcomes={"template": twice, "as_decoded": _runs(3)})
    out = _arm(w)
    assert out["status"] == gate.NOT_RUN and "did not sample" in out["why"]
    assert "seeds 100 and 101" in out["why"] and out["lines"][-1] == out["why"]
    assert len(w.calls) == 4  # the warm-up, run 1 both ways, run 2 of template
    assert [len(v) for v in out["sides"].values()] == [2, 1]


def test_the_warm_up_says_whether_the_first_session_reproduces_with_its_seed():
    run1 = _summary(tag="r")
    same = gate.warmup_line({**_summary(tag="r"), "side": "template", "seed": 5}, run1)
    assert "seed 5" in same and "reproduces here" in same
    cold = {**gate.summarize_run(_rows(3, tag="r") + _rows(24, tag="c")[3:], None, 24, ""), "side": "template",
            "seed": 5}  # fmt: skip
    differs = gate.warmup_line(cold, run1)
    assert "from turn 4" in differs and "does not reproduce with its seed" in differs
    shorter = {**_summary(24, ended_at=11, tag="r"), "side": "template", "seed": 5}
    assert "from turn 11" in gate.warmup_line(shorter, run1)


def test_the_arm_is_not_run_where_it_has_nothing_to_measure():
    """A keep family's sessions put nothing back; a model that reasons at the effort leaves no turn to keep: the
    arm says so after the first run each way, and runs no more."""
    w = _ArmWorker(family="qwen38")
    out = _arm(w)
    assert (
        out["status"] == gate.NOT_RUN
        and "nothing to act on" in out["why"]
        and w.calls == []
    )
    reasons = {
        "template": _runs(3, reasoned=True),
        "as_decoded": _runs(3, reasoned=True),
    }
    w = _ArmWorker(outcomes=reasons)
    out = _arm(w)
    assert out["status"] == gate.NOT_RUN and "measures nothing" in out["why"]
    assert len(w.calls) == 3  # the warm-up and run 1 both ways


def test_the_worker_forces_the_value_and_the_seed_for_the_run_and_puts_both_back():
    """What the session manager reads at each turn (the backend's config) states the forced value for the run, and
    the seed every stream's sampler falls back to (the engine's loaded model's) is the run's; the config the worker
    loaded and the model's own seed are back after it, also when the run raises."""
    import asyncio

    from conftest import make_config
    from core.config import keeps_unreasoned_turns

    config = make_config({"family": "qwen"})
    model = SimpleNamespace(_seed=12345)
    backend = SimpleNamespace(config=config, _engine=SimpleNamespace(_llama=model))
    seen: list = []

    class _Mgr:
        async def start_session(self, ttl_seconds):
            seen.append((keeps_unreasoned_turns(backend.config.model), model._seed))
            raise RuntimeError("stop here")

    w = gate.Worker(SimpleNamespace(), config)
    w.backend, w.mgr = backend, _Mgr()
    for side, seed in zip(gate.UNREASONED_SIDES, (7, 8)):
        with pytest.raises(RuntimeError, match="stop here"):
            asyncio.run(
                w.scripted_session(
                    side,
                    seed=seed,
                    effort=0,
                    tasks=["t"],
                    max_tokens=8,
                    temperature=0.7,
                )
            )
        assert backend.config is config and model._seed == 12345
    assert (
        seen == [(False, 7), (True, 8)] and config.model.unreasoned_turns == "template"
    )


# A real session manager over a real engine (the full profile, CellCtx), its streams sampled through the engine's own
# sampler factory, with a fake qwen model at effort 0 that sees its own context and its sampler's seed: the arm must
# find a model that degrades as its empty think blocks pile up NOT SUPPORTED, and must sample each run on its own.


class _EngineTok:
    """FakeVocab as llama.cpp's tokenizer surface: specials parsed when asked, one character a token otherwise."""

    def __init__(self):
        self.v = FakeVocab()

    def tokenize(self, b, add_special=False, parse_special=False):
        text = b.decode("utf-8")
        return self.v.tok(text) if parse_special else [self.v._id(c) for c in text]

    def detokenize(self, tokens, special=False, remove_special=False) -> bytes:
        return self.v.detok(tokens).encode()


def _inline(fn):
    import concurrent.futures

    fut: concurrent.futures.Future = concurrent.futures.Future()
    fut.set_result(fn())
    return fut


class _ArmRig:
    """One seat of a real BatchedEngine (full profile) under the real backend's session surface and a real
    SessionManager, its streams sampled through the engine's own sampler factory (_default_sampler_factory and
    build_sampling_params: a stream's seed is resolved as a served stream's is; only the native sampling module is a
    stand-in, the arm_rig fixture's). ``model(n, seed, first)``: what the model writes when its context holds ``n``
    empty think blocks (qwen's thinking-off form; the current turn's generation prompt holds one), sampling with
    ``seed``, in the first session since the rig was built or a later one; None for a degenerate turn.
    """

    def __init__(self, model):
        from conftest import CellCtx, make_engine, seat_backend
        from core.session_manager import SessionManager

        self.tok = _EngineTok()
        self.ctx = CellCtx(recurrent=False)
        self.eng, slots = make_engine(self.ctx, restricted=False, seats=1)
        self.eng.control = _inline
        self.eng._llama._model = self.tok
        self.eng._sampler_factory = self.eng._default_sampler_factory
        self.seat = slots[0]
        b = seat_backend()
        b.config.model.family = "qwen"
        b.config.model.thinking_available = True
        b._engine = self.eng
        b._resident_active = True

        async def acquire(persona=None):
            self.eng.prepare_seat(self.seat, "default")  # a fresh seat every session
            self.sessions += 1
            return self.seat

        async def release(inst):
            pass

        b.acquire_instance = acquire
        b.release_instance = release
        b.generate_stream_async = self.generate
        self.backend = b
        self.mgr = SessionManager(b)
        self.model = model
        self.empty = self.tok.v.tok("<think>\n\n</think>\n\n")
        self.sessions = 0
        self.held = 0  # empty think blocks in the context of the stream being sampled
        self.text = None

    def sampler(self, params):
        """The native sampling context's stand-in: the fake model's text for this stream, at the seed the engine's
        own chain was built with."""
        from conftest import EOG, FakeSampler

        self.text = self.model(self.held, params.seed, self.sessions == 1)
        return FakeSampler(self.tok.v.tok(self.text or "loop loop loop") + [EOG])

    def empties(self, ids: list) -> int:
        k, n, i = len(self.empty), 0, 0
        while i + k <= len(ids):
            if ids[i : i + k] == self.empty:
                n, i = n + 1, i + k
            else:
                i += 1
        return n

    async def generate(
        self, *, instance, prompt_tokens, max_tokens, temperature, options
    ):
        from conftest import FakeBridge
        from inference.batched_engine import StreamRequest
        from inference.repetition import DegenerateGenerationError

        self.held = self.empties(
            list(instance.input_ids[: instance.n_tokens]) + list(prompt_tokens)
        )
        req = StreamRequest(prompt_tokens=list(prompt_tokens), max_tokens=max_tokens, sampling_kwargs={"temp": 0.7},
                            out=FakeBridge(), slot=instance, stop_texts=list(options.stop_texts or ()),
                            session_mode=True, request_id="turn", checkpoint_at=options.checkpoint_at)  # fmt: skip
        self.eng._admit(req)
        while self.eng._has_active_streams():
            self.eng._step()
        if req.out.error is not None:
            raise req.out.error
        if self.text is None:
            raise DegenerateGenerationError("test: the empty think blocks piled up")
        for chunk in req.out.chunks:
            yield chunk


@pytest.fixture
def arm_rig(monkeypatch):
    import core.session_manager as sm
    import inference.llama_compat as compat
    from conftest import make_config
    from core.config import get_config, set_config

    prev = getattr(get_config, "_config", None)
    set_config(make_config({"family": "qwen"}))
    monkeypatch.setattr(gate, "COST_TASKS", tuple(f"Task {i}?" for i in range(24)))
    rigs: list = []

    def params(**kw):
        return SimpleNamespace(custom_samplers=[], samplers=[], **kw)

    native = SimpleNamespace(
        SamplingParams=params, SamplingContext=lambda p, model: rigs[-1].sampler(p)
    )
    # the native library's sampling module (it initialises the cards as it loads): the chain's parameters as
    # build_sampling_params gives them, and the rig's fake model as the sampling context
    monkeypatch.setattr(compat, "sampling", lambda: native)

    def build(model):
        rig = _ArmRig(model)
        rigs.append(rig)
        monkeypatch.setattr(sm, "get_cached_tokenizer", lambda: rig.tok)
        return rig

    yield build
    if prev is not None:
        set_config(prev)
    else:
        get_config._config = None


def _arm_on(rig, runs=2, turns=6, seed=40) -> dict:
    a = SimpleNamespace(
        effort=None,
        turns=turns,
        cost_max_tokens=64,
        temperature=None,
        runs=runs,
        seed=seed,
    )
    w = gate.Worker(a, rig.backend.config)
    w.backend, w.mgr = rig.backend, rig.mgr
    return _arm(w)


def _degrades(n: int, seed: int, first: bool):
    """Fine with one or two empty blocks in view, rambling with three or four, degenerate past that; what it writes
    follows its seed."""
    if n <= 2:
        return f"Fine {seed}."
    return f"Rambling on {seed}. " * 4 * n if n <= 4 else None


def test_the_arm_finds_a_model_that_degrades_on_its_empty_form_not_supported(arm_rig):
    out = _arm_on(arm_rig(_degrades))
    assert out["status"] == gate.FAILED, out["why"]
    assert out["why"].startswith("as_decoded NOT SUPPORTED")
    template, kept = out["sides"]["template"], out["sides"]["as_decoded"]
    assert all(r["finished"] and r["turns_without_reasoning"] == 6 for r in template)
    # each answer prefilled again by the next turn
    assert all(r["reread_tokens"] > 0 for r in template)
    assert all(not r["finished"] and r["ended"]["turn"] == 5 for r in kept)
    assert all(r["reread_tokens"] == 0 for r in kept)
    assert "DegenerateGenerationError" in kept[0]["ended"]["why"]
    assert any(
        "ended early: at turn 5: DegenerateGenerationError" in ln for ln in out["lines"]
    )


def test_the_arm_finds_a_model_that_tolerates_its_empty_form_supported(arm_rig):
    out = _arm_on(arm_rig(lambda n, seed, first: f"Fine {seed}."))
    assert out["status"] == gate.PASSED, out["why"]
    assert out["why"].startswith("as_decoded SUPPORTED")
    assert all(r["finished"] for side in out["sides"].values() for r in side)


def test_the_arm_finds_a_model_that_reasons_at_the_effort_measures_nothing(arm_rig):
    rig = arm_rig(lambda n, seed, first: f"<think>Hmm {seed}.</think>\n\nFine.")
    out = _arm_on(rig, runs=3)
    assert out["status"] == gate.NOT_RUN and "measures nothing" in out["why"]
    assert [len(v) for v in out["sides"].values()] == [1, 1]


def test_each_run_samples_with_its_own_seed_and_the_values_pair(arm_rig):
    """Through the engine's own sampler factory: run i of both values samples with --seed + i, so a model whose
    output follows its seed writes other tokens in each run, and run i's first turn (the same context on both
    values) is the same on both: the runs pair."""
    out = _arm_on(
        arm_rig(lambda n, seed, first: f"Fine {seed}." * (1 + seed % 3)), runs=3
    )
    assert out["status"] == gate.PASSED, out["why"]
    template, kept = out["sides"]["template"], out["sides"]["as_decoded"]
    assert [r["seed"] for r in template] == [r["seed"] for r in kept] == [40, 41, 42]
    assert (
        len({r["digest"] for r in template}) == 3
        and len({r["digest"] for r in kept}) == 3
    )
    assert all(
        t["rows"][0]["digest"] == k["rows"][0]["digest"] for t, k in zip(template, kept)
    )
    assert (
        out["lines"][0]
        == "seeds: run i of both values samples with seed 40 + i: 40, 41, 42 (--seed 40)"
    )
    assert "reproduces here" in next(
        ln for ln in out["lines"] if ln.startswith("warm-up")
    )
    assert out["seeds"] == [40, 41, 42] and out["warmup"]["seed"] == 40


def test_a_model_that_ignores_its_seed_stops_the_arm_not_run(arm_rig):
    out = _arm_on(arm_rig(lambda n, seed, first: "Fine."), runs=3)
    assert out["status"] == gate.NOT_RUN and "did not sample" in out["why"]
    assert "seeds 40 and 41" in out["why"]
    assert [len(v) for v in out["sides"].values()] == [2, 1]


def test_a_first_session_that_does_not_reproduce_is_the_discarded_warm_up(arm_rig):
    """A model whose first session after boot differs (as the rig's gemma did, 2026-12-15): that session is the
    warm-up, the report says it did not reproduce with its seed, and run 1 is a later session like every other.
    """
    out = _arm_on(
        arm_rig(lambda n, seed, first: f"Cold {seed}." if first else f"Fine {seed}.")
    )
    assert out["status"] == gate.PASSED, out["why"]
    line = next(ln for ln in out["lines"] if ln.startswith("warm-up"))
    assert "from turn 1" in line and "does not reproduce with its seed" in line
    assert out["warmup"]["seed"] == 40 and out["warmup"]["side"] == "template"
    assert all(
        r["rows"][0]["digest"] != out["warmup"]["rows"][0]["digest"]
        for r in out["sides"]["template"]
    )


# ── a drafter beside the turn checkpoints (DRAFTED, DRAFTED_TOKENS; lane d-draft, 2026-12-15) ──

_MIRROR = {
    "target_end": 4999,
    "drafter_start": 2900,
    "drafter_end": 4999,
    "resume": None,
    "window": 2048,
}


def test_the_drafters_copy_of_a_seat_ends_where_the_seat_does_and_holds_its_window():
    """The next position (5000) attends to the drafter's window from 2953: a copy from 2900 holds it."""
    assert gate.mirror_fault(_MIRROR) is None
    assert "ends at 4998" in gate.mirror_fault({**_MIRROR, "drafter_end": 4998})
    assert "starts at 2960" in gate.mirror_fault({**_MIRROR, "drafter_start": 2960})
    assert "lost the seat" in gate.mirror_fault({**_MIRROR, "resume": 5000})
    short = {**_MIRROR, "target_end": 99, "drafter_end": 99, "drafter_start": 0}
    assert gate.mirror_fault(short) is None
    assert gate.mirror_fault(None) == "no drafter to read"


def test_a_drafted_subject_must_have_cut_while_armed_refused_none_and_kept_its_mirror():
    moved = {"checkpoint_draft_cuts": 5, "checkpoint_copy_cuts": 1, "draft_cut_refusals": 0,
             "drafter_failures": 0}  # fmt: skip
    turns = [{"mirror": _MIRROR}, {"mirror": _MIRROR}]
    assert gate.drafted_fault(moved, turns) is None
    assert "checkpoint_draft_cuts 0" in gate.drafted_fault(
        {**moved, "checkpoint_draft_cuts": 0}, turns
    )
    assert "refused" in gate.drafted_fault({**moved, "draft_cut_refusals": 1}, turns)
    assert "drafter failure" in gate.drafted_fault(
        {**moved, "drafter_failures": 2}, turns
    )
    bad = [{"mirror": _MIRROR}, {"mirror": {**_MIRROR, "drafter_end": 1}}]
    assert gate.drafted_fault(moved, bad).startswith("after turn 2's put-back")


def _drow(tok, margin, other, *, at=None, n=64, shift=0.0):
    """A compact row (compact_row) of a vocabulary of ``n`` whose argmax is ``tok`` by ``margin`` over ``other``,
    every logit moved by ``shift``, read at ``at`` (another row's top ids) when given.
    """
    x = np.linspace(-5.0, 0.0, n).astype(np.float32)
    x[tok], x[other] = 10.0, 10.0 - margin
    return gate.compact_row(x + np.float32(shift), at)


def _dturns(spec):
    """Tapped-session turns from ``spec``: per turn a list of (token, margin, other, shift)."""
    return [{"tokens": [t for t, _m, _o, _s in turn],
             "rows": [_drow(t, m, o, shift=s) for t, m, o, s in turn]} for turn in spec]  # fmt: skip


def _dforced(undrafted, spec):
    """The drafted run forced to ``undrafted``'s tokens: its rows from ``spec``, read at the undrafted top ids."""
    out = []
    for u, turn in zip(undrafted, spec):
        rows = [
            _drow(t, m, o, at=r["top_ids"], shift=s)
            for (t, m, o, s), r in zip(turn, u["rows"])
        ]
        out.append({"tokens": list(u["tokens"]), "rows": rows})
    return out


def _dsession(n=20, margin=2.0):
    return [
        [(3 + (k % 5), margin, 40, 0.0) for k in range(n)],
        [(7, margin, 41, 0.0)] * 4,
    ]


def test_drafted_against_undrafted_passes_the_same_tokens_and_reports_the_shapes():
    spec = _dsession()
    u = _dturns(spec)
    shifted = [[(t, m, o, 0.01) for t, m, o, _s in turn] for turn in spec]
    res = gate.judge_drafted(
        u, _dturns(spec), _dforced(u, shifted), _dturns(spec), eps=0.5
    )
    assert res["status"] == gate.PASSED, res["why"]
    assert res["floor"]["bit_identical"] and res["forced"]["identical_rows"] == 0
    assert res["forced"]["agree"] == res["forced"]["compared"] == 24
    assert "same tokens in every turn" in res["why"] and "bit-identical" in res["why"]


def test_drafted_against_undrafted_fails_a_clear_margin_flip_and_passes_a_near_tie():
    spec = _dsession()
    u = _dturns(spec)
    flipped = [list(turn) for turn in spec]
    flipped[0][5] = (
        40,
        2.0,
        3 + 5 % 5,
        0.0,
    )  # the drafted argmax moves to 40 where the margin was 2.0
    res = gate.judge_drafted(
        u, _dturns(spec), _dforced(u, flipped), _dturns(spec), eps=0.5
    )
    assert (
        res["status"] == gate.FAILED
        and "left the undrafted token at 1 position" in res["why"]
    )
    near = [list(turn) for turn in spec]
    near[0][5] = (3, 0.1, 40, 0.0)
    nu = _dturns(near)
    nflip = [list(turn) for turn in near]
    nflip[0][5] = (40, 0.1, 3, 0.0)
    free = _dturns(nflip)  # the free run parts there too
    res = gate.judge_drafted(nu, _dturns(near), _dforced(nu, nflip), free, eps=0.5)
    assert res["status"] == gate.PASSED, res["why"]
    assert (
        len(res["forced"]["near_tie_flips"]) == 1
        and res["free_parted"]["position"] == 5
    )
    assert "parted at a near tie" in res["why"]


def test_drafted_against_undrafted_needs_a_reproducible_floor_and_a_near_tie_where_the_free_run_parts():
    spec = _dsession()
    u = _dturns(spec)
    other = [list(turn) for turn in spec]
    other[1][2] = (9, 2.0, 41, 0.0)
    res = gate.judge_drafted(
        u, _dturns(other), _dforced(u, spec), _dturns(spec), eps=0.5
    )
    assert res["status"] == gate.FAILED and "does not reproduce a session" in res["why"]
    res = gate.judge_drafted(
        u, _dturns(spec), _dforced(u, spec), _dturns(other), eps=0.5
    )
    assert res["status"] == gate.FAILED and "not a near tie" in res["why"]
    few = _dsession(n=4)
    fu = _dturns(few)
    res = gate.judge_drafted(fu, _dturns(few), _dforced(fu, few), _dturns(few), eps=0.5)
    assert res["status"] == gate.FAILED and "fewer than" in res["why"]


class _DraftedWorker(_StateWorker):
    """A config whose engine drafts beside turn-checkpoint spares: the drafted subject's turns carry the drafter's
    copy of the seat, and its health the drafted counters (``cuts`` drafted cuts while armed).
    """

    def __init__(self, kind, *, cuts=4, **kw):
        super().__init__(kind, **kw)
        spec = SimpleNamespace(enabled=True)
        self.backend = SimpleNamespace(
            _engine=SimpleNamespace(_spec=spec, _seats=[SimpleNamespace(spare_seq=3)])
        )
        self.cuts = cuts
        self.undrafted_probes = 0

    async def session(self, efforts, *, probe_tokens, probe_effort, forced=None, probe_undrafted=False):  # fmt: skip
        run = await super().session(
            efforts, probe_tokens=probe_tokens, probe_effort=probe_effort
        )
        if probe_undrafted:
            self.undrafted_probes += 1
            run["turns"] = [{**t, "mirror": _MIRROR} for t in run["turns"]]
            run["health_after"] = {**run["health_after"], "checkpoint_draft_cuts": self.cuts,
                                   "checkpoint_copy_cuts": 1}  # fmt: skip
        return run


def _drafted_config(w):
    w.config = SimpleNamespace(
        restricted_profile=True,
        model=SimpleNamespace(
            thinking_available=True, family="qwen", unreasoned_turns="template"
        ),
    )
    return w


def test_the_self_test_seeds_the_drafted_subject_too():
    import asyncio

    w = _drafted_config(_DraftedWorker("restricted cut", self_test=True))
    out = asyncio.run(gate.state_arm(w))
    assert w.undrafted_probes == 1, "the drafted subject's probe ran undrafted"
    assert out["drafted"]["identity"]["status"] == gate.NOT_RUN
    assert set(out["drafted"]["seeded"]) == set(gate.SEEDS)
    assert all(v["status"] == gate.FAILED for v in out["drafted"]["seeded"].values())
    assert out["status"] == gate.PASSED, out["why"]
    assert f"drafted ({gate.DRAFTED_NAME}): self-test:" in out["why"]


def test_a_drafted_subject_that_cut_nothing_while_armed_fails_the_self_test():
    import asyncio

    w = _drafted_config(_DraftedWorker("restricted cut", self_test=True, cuts=0))
    out = asyncio.run(gate.state_arm(w))
    assert out["status"] == gate.FAILED
    assert out["why"].startswith("drafted:") and "checkpoint_draft_cuts 0" in out["why"]


def test_a_config_that_drafts_beside_spares_is_the_one_the_drafted_part_runs_on():
    def worker(enabled=True, spare=3):
        seats = [SimpleNamespace(spare_seq=spare)]
        spec = SimpleNamespace(enabled=enabled)
        return SimpleNamespace(
            backend=SimpleNamespace(_engine=SimpleNamespace(_spec=spec, _seats=seats))
        )

    assert gate.drafts_beside_spares(worker())
    assert not gate.drafts_beside_spares(worker(enabled=False))
    assert not gate.drafts_beside_spares(worker(spare=None))
    w = worker()
    w.backend._engine._spec = None
    assert not gate.drafts_beside_spares(w)


class _IdentityWorker:
    """What state_identity_drafted reads of a Worker: seats that prefill, generate the forced gap (counting
    ``cuts`` cuts right after the copy), roll back, read the drafter's copy (``mirror``) and continue; each
    continuation's logits depend only on whether it drafts (``drafted_off``: how far a drafted continuation after
    the rollback lands from one that never took the checkpoint)."""

    def __init__(self, *, cuts=1, mirror=None, drafted_off=0.0):
        self.cuts, self.drafted_off = cuts, drafted_off
        self.mirror_reading = dict(mirror or _MIRROR)
        self.counts = {"checkpoint_copy_cuts": 0, "checkpoint_draft_cuts": 0}
        self.drafting = True
        self.after_rollback = False
        self.mgr = SimpleNamespace(end_session=self._end)

    async def _end(self, sid):
        self.after_rollback = False

    def tokenize(self, text):
        return list(range(500, 500 + len(text.split())))

    async def fresh_seat(self):
        return "s", SimpleNamespace(n_tokens=HEAD, seq=0)

    def health(self):
        return dict(self.counts)

    async def mirror(self, seat):
        return dict(self.mirror_reading)

    def drafting_off(self):
        import contextlib

        @contextlib.asynccontextmanager
        async def off():
            self.drafting = False
            try:
                yield True
            finally:
                self.drafting = True

        return off()

    async def rollback(self, seat, pos):
        self.after_rollback = True
        return True

    async def stream(self, seat, tokens, max_tokens, *, checkpoint_at=None, tap=False, forced=None):  # fmt: skip
        if checkpoint_at is not None and forced is not None:
            self.counts["checkpoint_copy_cuts"] += self.cuts
            self.counts["checkpoint_draft_cuts"] += len(forced) // 4
        if not tap:
            return None
        shift = self.drafted_off if (self.drafting and self.after_rollback) else 0.0
        base = 1.0 if self.drafting else 0.0
        rec = gate.TapRecord(seat=seat)
        rec.logits = [
            np.full(8, base + k + shift, dtype=np.float32)
            for k in range(gate.STATE_TOKENS)
        ]
        return rec


def _controls():
    control = [np.full(8, float(k), dtype=np.float32) for k in range(gate.STATE_TOKENS)]
    return {
        "probe": list(range(40)),
        "boundary": 30,
        "control": control,
        "control2": list(control),
    }


def _identity(w):
    import asyncio

    return asyncio.run(gate.state_identity_drafted(w, _controls()))


def test_the_drafted_identity_passes_a_rollback_both_continuations_hold():
    out = _identity(_IdentityWorker())
    assert out["status"] == gate.PASSED, out["why"]
    assert "64 greedy logits bit-identical undrafted and 64 drafted" in out["why"]
    assert all(r["moved"]["checkpoint_copy_cuts"] == 1 for r in out["runs"].values())


def test_the_drafted_identity_fails_without_a_cut_right_after_the_copy():
    out = _identity(_IdentityWorker(cuts=0))
    assert out["status"] == gate.FAILED and "checkpoint_copy_cuts 0" in out["why"]


def test_the_drafted_identity_fails_a_drafter_whose_copy_was_lost_or_a_drafted_continuation_that_moved():
    out = _identity(_IdentityWorker(mirror={**_MIRROR, "drafter_end": 4990}))
    assert (
        out["status"] == gate.FAILED
        and "after the rollback the drafter's copy ends at 4990" in out["why"]
    )
    out = _identity(_IdentityWorker(drafted_off=0.25))
    assert out["status"] == gate.FAILED and out["why"].startswith("continued drafted:")


# ── a config that swaps reasoning heads (SESSION_HEAD, 2026-12-16) ──


class _SwapWorker(_StateWorker):
    """A restricted config that swaps reasoning heads (Inkling, reasoning_head_swap): the session's turn 0
    installed the level-100 head (line "L100") and kept it; the stand-in model reads the head a seat ran on in
    front of its tokens, the persona head's (PERSONA_EFFORT) unless a "head" op put the line's on. ``moves``: what
    the swap's counters moved by over the session (splices, replays, kept_copy_failed).
    """

    def __init__(self, kind, *, moves=None, restore_failures=0, **kw):
        super().__init__(kind, **kw)
        self.moves = dict(moves or {})
        self.restore_failures = restore_failures

    async def session(self, efforts, *, probe_tokens, probe_effort, forced=None, probe_undrafted=False):  # fmt: skip
        run = await super().session(
            efforts, probe_tokens=probe_tokens, probe_effort=probe_effort
        )
        run["session_head"] = "L100"
        run["probe"].logits = _plus(
            _model([HEAD_MARK + 100] + self.state, self.forced), self.off
        )
        run["health_after"] = {
            **run["health_after"],
            "checkpoint_restore_failures": self.restore_failures,
            "reasoning_head_installs": 1,
            **{f"reasoning_head_{k}": v for k, v in self.moves.items()},
        }
        return run

    async def run_ops(self, ops, forced):
        self.runs.append(ops)
        lines = [p for k, _s, p in ops if k == "head"]
        head = [HEAD_MARK + (100 if lines == ["L100"] else PERSONA_EFFORT)]
        logits = _model(head + gate.ops_tokens(ops), forced)
        return _plus(logits, self.chunking) if _one_stream(ops) else logits


def test_the_cold_seats_run_on_the_head_the_session_ran_on():
    """The session ran on the level-100 head its turn 0 installed: the replica and the one-stream reference take that
    head first, so (b) compares like with like (on the rig the default head made (b) fail, top-20 ~8).
    """
    w = _SwapWorker("restricted cut")
    out = _state(w)
    assert out["subject_verdict"]["status"] == gate.PASSED, out["subject_verdict"]
    assert all(ops[0] == ("head", 0, "L100") for ops in w.runs) and len(w.runs) == 4
    assert out["heads"]["session_head"] == "L100"
    assert out["heads"]["reasoning_head_installs"] == 1
    assert ("head", 0, "L100") in [tuple(op) for op in out["replica"]]


@pytest.mark.parametrize(
    "moves, said",
    [
        ({"splices": 1}, "1 splice(s), 0 replay(s), 0 failed"),
        ({"replays": 2}, "0 splice(s), 2 replay(s)"),
        ({"kept_copy_failed": 1}, "1 failed splice copy"),
    ],
    ids=["spliced", "replayed", "copy failed"],
)
def test_a_session_whose_head_moved_is_not_judged_and_the_arm_says_why(moves, said):
    w = _SwapWorker("restricted cut", moves=moves)
    out = _state(w)
    v = out["subject_verdict"]
    assert (
        v["status"] == gate.NOT_RUN
        and "head moved mid-way" in v["why"]
        and said in v["why"]
    )
    assert w.runs == [], "no cold seat was run for a session (b) does not judge"
    assert out["seeded"] == {}


def test_a_failed_restore_still_fails_a_session_whose_head_moved():
    out = _state(
        _SwapWorker("restricted cut", moves={"splices": 1}, restore_failures=1)
    )
    assert out["subject_verdict"]["status"] == gate.FAILED
    assert "restore(s) failed" in out["subject_verdict"]["why"]


def test_not_run_outranks_passed_and_failed_outranks_both():
    ok = {"status": gate.PASSED, "why": "fine"}
    nr = {"status": gate.NOT_RUN, "why": "the head moved"}
    bad = {"status": gate.FAILED, "why": "wrong"}
    assert gate.combine_state(ok, nr)["status"] == gate.NOT_RUN
    assert gate.combine_state(ok, ok, nr)["status"] == gate.NOT_RUN
    assert gate.combine_state(bad, nr)["status"] == gate.FAILED
    assert gate.combine_state(ok, ok, ok)["status"] == gate.PASSED
    assert gate.judge_self_test(nr, {})["status"] == gate.NOT_RUN


def test_the_self_test_on_a_session_whose_head_moved_is_not_run():
    import asyncio

    w = _SwapWorker("restricted cut", self_test=True, moves={"splices": 1})
    w.config = SimpleNamespace(
        restricted_profile=True,
        model=SimpleNamespace(
            thinking_available=True, family="qwen", unreasoned_turns="template"
        ),
    )
    out = asyncio.run(gate.state_arm(w))
    assert out["status"] == gate.NOT_RUN and "head moved mid-way" in out["why"]


# ── what the stream gate's session arm replays (stream_gate.replay_child) ────────────────────────────────────


class _Script:
    """The engine's own sampler for one stream: the turn's scripted tokens, in order."""

    def __init__(self, tokens):
        self.tokens = list(tokens)

    def sample(self, ctx, idx=-1):
        return self.tokens.pop(0)

    def accept(self, tok, grammar):
        pass


class _ScriptedMgr:
    """A SessionManager that decodes each turn through the engine's sampler factory (so the Tap sees it): the
    sampler writes the turn's scripted tokens, the seat holds the conversation it decoded, and each turn's
    stream starts from the seat as it was."""

    def __init__(self, engine, turns):
        self.engine, self.turns = engine, [list(t) for t in turns]
        self.seat = SimpleNamespace(input_ids=[7, 7], n_tokens=2, seq=0)
        self._sessions = {
            "s": SimpleNamespace(instance=self.seat, last_extraction=None)
        }

    async def start_session(self, ttl_seconds):
        return SimpleNamespace(session_id="s")

    async def end_session(self, sid):
        pass

    async def session_turn_complete(self, sid, ask, max_tokens, temperature, effort):
        seat = self.seat
        script = self.turns.pop(0)
        self.engine._script = _Script(script)
        sampler = self.engine._sampler_factory(SimpleNamespace(slot=seat))
        seat._last_kv_base = seat._last_gen_start_pos = len(seat.input_ids)
        seat.input_ids.append(100 + len(self.turns))  # the turn's prompt
        for _ in script[:max_tokens]:
            row = np.zeros(400, dtype=np.float32)
            row[script[0]] = 1.0
            seat.input_ids.append(sampler.sample(_Ctx({0: row}), 0))
        seat.n_tokens = len(seat.input_ids)
        return "text", len(script), {"end_reason": "completed"}


def _scripted_worker(turns):
    engine = SimpleNamespace(_spec=None)
    engine._sampler_factory = lambda req: engine._script
    w = gate.Worker(SimpleNamespace(max_tokens=64), None)
    w.backend = SimpleNamespace(
        _engine=engine,
        get_health_status=lambda: {},
        reasoning_head_point=lambda seat: None,
        _session_head=lambda seat: None,
    )
    w.tap = gate.Tap(engine)
    w.mgr = _ScriptedMgr(engine, turns)
    return w


def test_a_session_keeps_each_turns_tokens_for_a_replay_and_out_of_its_record():
    """The stream gate's margin reading rebuilds the arm's session by forcing each answered turn to the tokens it
    sampled: Worker.session hands them over (turn_tokens), and a record written from the run leaves them out as
    it leaves out the prompts."""
    import asyncio

    turns = [[11, 12, 13], [21], [31, 32], [41, 42]]
    w = _scripted_worker(turns)
    run = asyncio.run(w.session(EFFORTS, probe_tokens=2, probe_effort=EFFORTS[-1]))
    assert run["turn_tokens"] == turns[:3]
    assert "turn_tokens" not in gate._plain(run) and "prompts" not in gate._plain(run)


def test_a_tapped_session_reports_the_seat_each_turn_started_from():
    """Worker.tapped_session forced turn by turn reports the seat's ids at each turn's first sample, which the
    margin reading checks against the arm's own probe prompt (the replay rebuilt the same conversation).
    """
    import asyncio

    turns = [[11, 12], [21], [31, 32], [41, 42]]
    w = _scripted_worker(
        [[0] * len(t) for t in turns]
    )  # the engine would write other tokens
    out = asyncio.run(w.tapped_session(EFFORTS, probe_tokens=2, forced=turns))
    assert [t["tokens"] for t in out] == turns
    assert out[0]["prompt_ids"] == [7, 7, 103]
    assert out[3]["prompt_ids"] == [7, 7, 103, 11, 12, 102, 21, 101, 31, 32, 100]
