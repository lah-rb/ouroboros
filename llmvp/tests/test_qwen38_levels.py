"""Qwen 3.8's thinking levels: the official medium at 50, heads of one length, and a session that follows each turn (2026-12-31).

The operator, 2026-12-31: "I would just pad them to equal lengths", and "Qwen 3.8 does support a proper medium that could fill
50 and a no think for 0". The official medium writes NO sentence (tests/fixtures/qwen38_chat_template.jinja:66-70 has a sentence
for xhigh and low alone), so its head is the thinking-off head: three heads, not four.
"""

from __future__ import annotations

import pytest
from test_hybrid_head_swap import SwapRig, swap_backend

import core.session_manager as sm
from conftest import make_config
from core.config import get_config, set_config
from formats.effort import resolve_effort
from formats.registry import get_renderer, load_schema
from formats.renderer import join_segments

FILLER = "<|audio_pad|>"
EFFORTS = (0, 10, 50, 75, 100)

#: The two sentences in the 27B's own vocabulary (qwen35's pre-tokenizer and merges, read from the header of
#: Qwen3.8-27B-UD-IQ4_XS.gguf, 2026-12-31), the blank line after each included: 26 tokens and 38. HEAD_SWAP.md §4's whole
#: heads of 18 / 44 / 56 tokens differ by the same.
LOW = (
    "Reason|ing| effort| is| set| to| low|.| Keep| your| thinking| brief| and| focused|,| moving| directly| to| the"
    "| conclusion| without| unnecessary| elabor|ation|.|\n\n"
).split("|")
XHIGH = (
    "Reason|ing| effort| is| set| to| x|high|.| Please| think| carefully| through| the| task|,| validate| key"
    "| assumptions|,| consider| plausible| alternatives|,| and| prioritize| correctness|,| consistency|,| and| clarity"
    "| in| the| final| answer|.|\n\n"
).split("|")


class RealSentences:
    """The family's sentences cut as the model's vocabulary cuts them, the filler and the frame whole, every other character a
    token of its own."""

    def tokenize(self, b, add_special=False, parse_special=False):
        text, out = b.decode(), []
        whole = {"".join(LOW): LOW, "".join(XHIGH): XHIGH}
        for mark in (FILLER, "<|im_start|>", "<|im_end|>") if parse_special else ():
            whole[mark] = [mark]
        while text:
            for known, pieces in whole.items():
                if text.startswith(known):
                    out += pieces
                    text = text[len(known) :]
                    break
            else:
                out.append(text[0])
                text = text[1:]
        return out

    def token_is_eog(self, t):
        return t == "<|im_end|>"


@pytest.fixture
def heads(monkeypatch, tmp_path):
    """padding -> {effort: the head as the builder makes it, in RealSentences' tokens}."""
    import inference.metadata as metadata
    import inference.tokenizer as tokenizer
    import preprocessing.builder as builder

    (tmp_path / "SOUL.md").write_text("You help in a kitchen garden.")
    nothing = {f: None for f in metadata.ModelMetadata.__dataclass_fields__}
    monkeypatch.setattr(
        metadata, "read_metadata", lambda t: metadata.ModelMetadata(**nothing)
    )
    for quiet in ("log_metadata", "log_metadata_vs_config"):
        monkeypatch.setattr(metadata, quiet, lambda m: None)
    monkeypatch.setattr(builder, "maybe_generate_tools_txt", lambda *a: None)
    monkeypatch.setattr(tokenizer, "create_tokenizer", lambda c: RealSentences())

    def build(padding: bool) -> dict:
        config = make_config(
            {
                "family": "qwen38",
                "default_effort": 100,
                "reasoning_head_swap": True,
                "reasoning_head_padding": padding,
            }
        )
        config.prompt.persona_file = str(tmp_path / "SOUL.md")
        return {e: builder.build_static_tokens(config, effort=e) for e in EFFORTS}

    return build


# ── the points ────────────────────────────────────────────────────────


def test_fifty_is_the_official_medium_and_thinks_under_no_sentence():
    schema = load_schema("qwen38")
    got = {e: resolve_effort(schema, e, model_cfg=None) for e in EFFORTS}
    assert [got[e].think for e in EFFORTS] == [False, True, True, True, True]
    assert got[50].line == got[0].line == ""
    assert got[10].line.startswith("Reasoning effort is set to low.")
    assert got[75].line == got[100].line
    assert got[100].line.startswith("Reasoning effort is set to xhigh.")


# ── the padding, token by token ───────────────────────────────────────


def test_every_levels_head_has_one_length_and_differs_by_fillers_alone(heads):
    """38 fillers where no sentence stands, 12 after the brief one, none after the top one, which is the template's own."""
    plain, padded = heads(False), heads(True)
    assert {e: h.count(FILLER) for e, h in padded.items()} == {
        0: 38,
        10: 12,
        50: 38,
        75: 0,
        100: 0,
    }
    assert len({len(h) for h in padded.values()}) == 1
    assert len({len(h) for h in plain.values()}) == 3
    for e in EFFORTS:
        assert [t for t in padded[e] if t != FILLER] == plain[e]


def test_the_fillers_stand_where_the_sentence_does():
    """Inside the system message, after the sentence and its blank line or in their place, before the identity line."""
    r = get_renderer("qwen38").for_config(make_config({"family": "qwen38"}))
    opened, body = "<|im_start|>system\n", "You are a helpful assistant.\nP<|im_end|>\n"

    def text(effort, n):
        return join_segments(
            r.render_system_segments(persona="P", effort=effort, fillers=n)
        )

    low = "".join(LOW)
    assert text(10, 2) == opened + low + FILLER * 2 + body
    assert text(50, 3) == opened + FILLER * 3 + body
    assert text(0, 3) == text(50, 3)
    segments = r.render_system_segments(persona=FILLER, effort=50, fillers=1)
    assert (FILLER, True) in segments  # parsed as the control token
    assert not [s for s, framing in segments if framing and "helpful" in s]


# ── a session follows each turn ───────────────────────────────────────


@pytest.fixture
def session(monkeypatch, heads):
    """padding -> a SwapRig on qwen38, resting at 100, whose pinned heads are the builder's."""
    prev = getattr(get_config, "_config", None)

    def build(padding=True, arch="qwen35"):
        ids: dict = {}
        built = {
            e: [ids.setdefault(t, 1 + len(ids)) for t in h]
            for e, h in heads(padding).items()
        }
        set_config(make_config({"family": "qwen38", "default_effort": 100}))
        made = SwapRig(
            family="qwen38",
            default_effort=100,
            level_heads=built,
            prepare=lambda b: monkeypatch.setattr(b, "_header_arch", lambda: arch),
        )
        monkeypatch.setattr(sm, "get_cached_tokenizer", lambda: made.tok)
        made.built = built
        return made

    yield build
    if prev is not None:
        set_config(prev)
    else:
        get_config._config = None


def _walk(r, efforts) -> list:
    """The effort whose head each turn of one session ran on (the first that renders it)."""
    sid = r.start()
    for effort in efforts:
        said = "Yes." if effort == 0 else "I look.\n</think>\n\nYes."
        r.turn(sid, "Well?", said, effort=effort)
    by_head = {tuple(h): e for e, h in reversed(r.built.items())}
    return [by_head[tuple(head)] for head, _line in r.heads_seen]


#: What the sessions of the flows ask, turn by turn, and the head each turn must run on. A turn at 0 has no head of its own: its
#: gate closes it under whichever head stands. 50's head is found as 0's, the same tokens; 100's as 75's.
SESSIONS = {
    "run_session, then the verdict": ([10, 10, 75], [10, 10, 75]),
    "run_session, then the UX verdict": ([10, 10, 50], [10, 10, 0]),
    "diagnose_issue": ([50, 10, 50, 75, 75], [0, 10, 0, 75, 75]),
    "deep_search": ([10, 10], [10, 10]),
    "escalate": ([50, 50, 10], [0, 0, 10]),
    "classify": ([0, 0, 50], [75, 75, 0]),
    "consumer_session, then the polish questions": ([0, 10, 50], [75, 10, 0]),
    "patch": ([75, 75, 0], [75, 75, 75]),
    "a turn that names no effort": ([10, None], [10, 75]),
}


@pytest.mark.parametrize("asked, ran_on", SESSIONS.values(), ids=list(SESSIONS))
def test_every_turn_of_a_session_is_served_at_its_level(session, asked, ran_on):
    r = session()
    assert _walk(r, asked) == ran_on
    counts = r.counts()
    assert counts["reasoning_head_kept_unequal_length"] == 0
    kept = {k: v for k, v in counts.items() if "_kept_" in k and v}
    assert set(kept) <= {"reasoning_head_kept_not_thinking"}
    assert r.restores() == 0  # the seat's body stays: no history read again


def test_without_the_padding_the_session_keeps_its_first_head(session):
    r = session(padding=False)
    assert _walk(r, [10, 10, 75]) == [10, 10, 10]
    assert r.counts()["reasoning_head_kept_unequal_length"] == 1


def test_a_cache_that_copies_whole_sequences_keeps_it_whatever_the_length(session):
    """Flash-Next's memory (qwen4exp): equal heads do not help there, so its config does not pad."""
    r = session(arch="qwen4exp")
    assert _walk(r, [10, 10, 75]) == [10, 10, 10]
    assert r.counts()["reasoning_head_kept_no_splice"] == 1


def test_the_medium_costs_no_sequence():
    """Medium and thinking-off render one line, so one pinned head serves both: two pinned heads and the splice's scratch."""
    b = swap_backend(family="qwen38", default_effort=100, swa_full=True)
    assert len(b._reasoning_pin_levels) == 2 and "" in b._reasoning_pin_levels
    m = b._batched_seq_map()
    assert len(m.reasoning_seqs) == 2 and m.splice_scratch is not None
