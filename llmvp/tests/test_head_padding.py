"""Heads of one length, by construction (formats/head_padding.py, 2026-12-28).

A session's level change puts another head under its body, which is sound only where the two heads have as many tokens
(HeadKept.UNEQUAL_LENGTH otherwise, and the session keeps the head it has). The operator: "We do have padding, but it has to
be built into the template and is not explicit. Building it into a formal strategy is probably a good direction to take."
A family declares a filler (system_block.head_filler); a config that states model.reasoning_head_padding gets every effort
point's head as long as the longest. Off, nothing changes.
"""

from __future__ import annotations

import re

import pytest
from conftest import make_config

import preprocessing.builder as builder
from formats.head_padding import PaddingRefused
from formats.registry import available_families, get_renderer, load_schema
from formats.renderer import join_segments
from formats.schema import FormatSchema

FILLER = "<|reserved_token_163592|>"


class Tok:
    """Control tokens whole where framing is parsed, words otherwise. ``eog``: ids that end a generation."""

    def __init__(self, eog=()):
        self.ids: dict = {}
        self.eog = {self._id(t) for t in eog}

    def _id(self, piece: str) -> int:
        return self.ids.setdefault(piece, len(self.ids) + 1)

    def tokenize(self, b, add_special=False, parse_special=False):
        text = b.decode()
        pattern = r"<\|\w+\|>|\w+|\s+|[^\w\s]" if parse_special else r"\w+|\s+|[^\w\s]"
        return [self._id(p) for p in re.findall(pattern, text)]

    def token_is_eog(self, t):
        return t in self.eog


def _config(padding=True, **model):
    base = {"family": "kimi3", "reasoning_head_swap": True, "reasoning_head_padding": padding}  # fmt: skip
    return make_config({**base, **model})


@pytest.fixture
def heads(monkeypatch, tmp_path):
    """(config, efforts) -> each effort's head as token ids, by the builder every head comes from."""
    import inference.metadata as metadata
    import inference.tokenizer as tokenizer

    (tmp_path / "SOUL.md").write_text("You help in a kitchen garden.")
    monkeypatch.setattr(metadata, "read_metadata", lambda t: metadata.ModelMetadata(**{f: None for f in metadata.ModelMetadata.__dataclass_fields__}))  # fmt: skip
    for quiet in ("log_metadata", "log_metadata_vs_config"):
        monkeypatch.setattr(metadata, quiet, lambda m: None)
    monkeypatch.setattr(builder, "maybe_generate_tools_txt", lambda *a: None)

    def build(config, efforts, tok=None):
        tok = tok or Tok()
        monkeypatch.setattr(tokenizer, "create_tokenizer", lambda c: tok)
        config.prompt.persona_file = str(tmp_path / "SOUL.md")
        return tok, {e: builder.build_static_tokens(config, effort=e) for e in efforts}

    return build


def _points(family):
    return [p.at for p in load_schema(family).effort.points]


@pytest.mark.parametrize(
    "family", [f for f in available_families() if load_schema(f).system_block.head_filler]
)  # fmt: skip
def test_every_head_of_a_family_with_a_filler_is_one_length(family, heads):
    tok, got = heads(_config(family=family), _points(family))
    assert len({len(ids) for ids in got.values()}) == 1
    _, plain = heads(_config(padding=False, family=family), _points(family), tok)
    filler = tok.ids[load_schema(family).system_block.head_filler]
    for e, ids in got.items():
        assert [t for t in ids if t != filler] == plain[e]  # fillers and nothing else
    # the longest is untouched
    longest = max(plain, key=lambda e: len(plain[e]))
    assert got[longest] == plain[longest]


def test_kimi_declares_one():
    assert load_schema("kimi3").system_block.head_filler == FILLER


def test_off_is_the_default_and_changes_nothing(heads):
    assert make_config({"family": "kimi3"}).model.reasoning_head_padding is False
    tok, got = heads(_config(padding=False), _points("kimi3"))
    assert FILLER not in tok.ids and len({len(i) for i in got.values()}) > 1


def test_the_fillers_stand_where_the_efforts_text_does():
    """After the effort's own message, and in its place where there is none."""
    r = get_renderer("kimi3").for_config(_config())
    on = join_segments(r.render_system_segments(persona="P", effort=100, fillers=2))
    assert "`thinking_effort=max`.<|close|>message<|sep|><|end_of_msg|>" + FILLER * 2 + "<|open|>message" in on  # fmt: skip
    off = r.render_system_segments(persona="P", effort=0, fillers=3)
    assert off[0] == (FILLER * 3, True)
    assert r.render_system_segments(persona="P", effort=0, fillers=0) == r.render_system_segments(persona="P", effort=0)  # fmt: skip


def test_a_filler_that_ends_a_generation_or_is_not_one_token_is_refused(heads):
    with pytest.raises(PaddingRefused, match="ends a generation"):
        heads(_config(), [0], Tok(eog=[FILLER]))

    class Pieces(Tok):
        def tokenize(self, b, add_special=False, parse_special=False):
            return super().tokenize(b, add_special, False)

    with pytest.raises(PaddingRefused, match="one token"):
        heads(_config(), [0], Pieces())


def test_the_serving_backends_tokenizer_can_be_asked_too(monkeypatch):
    """At warmup the heads are built through the wrapper over the loaded model, not the vocabulary alone."""
    from types import SimpleNamespace

    import inference.backends.factory as factory
    from inference.tokenizer import _BackendTokenizerWrapper

    model = SimpleNamespace(token_is_eog=lambda t: t == 7)
    backend = SimpleNamespace(_primary_instance=SimpleNamespace(_model=model))
    monkeypatch.setattr(factory, "get_backend", lambda: backend)
    asked = _BackendTokenizerWrapper()
    assert asked.token_is_eog(7) is True and asked.token_is_eog(8) is False


@pytest.mark.parametrize(
    "model,says",
    [
        ({"family": "muse-glimmer"}, "head_filler"),
        ({"reasoning_head_swap": False}, "reasoning_head_swap"),
        ({"thinking": "off"}, "one head"),
    ],
)
def test_padding_nobody_could_use_is_refused_at_load(model, says):
    with pytest.raises(ValueError, match=says):
        _config(**model)


@pytest.mark.parametrize(
    "family,why", [("glm4", "no effort slot"), ("harmony", "inside"), ("deepseek41", "range")]
)  # fmt: skip
def test_a_filler_needs_a_place_and_points(family, why):
    raw = load_schema(family).model_dump(exclude_none=True)
    raw["system_block"]["head_filler"] = "<|x|>"
    with pytest.raises(ValueError, match=why):
        FormatSchema(**raw)
