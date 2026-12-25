"""Images in the static head: the <!-- vision --> tag (knowledge.images).

The tag is parsed into an image slot in the head's token list, and the
batched pin evaluates the image into the KV in the slot's place. A model
that cannot see gets the head without the tags, caption and all.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from preprocessing.head_images import (
    IMAGE_CHAR,
    IMAGE_SLOT,
    find_tags,
    image_paths,
    mark_tags,
    strip_tags,
    tokenize_with_images,
)
from conftest import make_config
from conftest import (
    FakeCtx,
    FakeSampler,
    EOG,
    engine_with as _engine_with,
    make_slot as _slot,
)

RULES = (
    "The arrows show the bonus.\n"
    "\n"
    "![motive diagram](./images/motives.jxl)<!-- vision: figures/motives.png -->\n"
    "\n"
    "Next section."
)


def _png(tmp_path: Path, name: str) -> Path:
    p = tmp_path / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"\x89PNG\r\n\x1a\n")
    return p


# -- the tag ------------------------------------------------------------------


class TestTheTag:
    def test_a_bare_tag_names_the_markdown_image_it_follows(self):
        (tag,) = find_tags('![a frog](images/frog.png "Hilbert") <!-- vision -->\n')
        assert tag.src == "images/frog.png"
        assert tag.caption == ""

    def test_a_tag_names_its_own_image_and_takes_a_caption(self):
        text = "Top\n<!-- vision: me.png\nThis is you, on the chat button.\n-->\nEnd"
        (tag,) = find_tags(text)
        assert tag.src == "me.png"
        assert tag.caption == "This is you, on the chat button."
        assert tag.line_span is not None  # alone on its lines

    def test_a_bare_tag_after_no_image_names_nothing(self):
        with pytest.raises(ValueError, match="must follow a Markdown image"):
            find_tags("Some words <!-- vision -->")

    def test_other_comments_are_not_tags(self):
        text = "<!-- pagebreak --> <!-- visionary --> <!-- vision-image: x -->"
        assert find_tags(text) == []

    def test_without_images_the_tags_go_and_the_text_is_what_it_was(self):
        # Inline: the tag goes, the line stays.
        assert strip_tags(RULES) == RULES.replace(
            "<!-- vision: figures/motives.png -->", ""
        )
        # Alone on its lines: the lines go with it, caption and all.
        persona = (
            "--YOU ARE A HELPER--\n<!-- vision: me.png\nThis is you.\n-->\n--RULES--\n"
        )
        assert strip_tags(persona) == "--YOU ARE A HELPER--\n--RULES--\n"
        assert strip_tags("no tags here") == "no tags here"

    def test_with_images_a_tag_becomes_its_caption_and_a_placeholder(self, tmp_path):
        _png(tmp_path, "figures/motives.png")
        me = _png(tmp_path, "me.png")
        text, images = mark_tags(RULES, tmp_path)
        assert text == RULES.replace("<!-- vision: figures/motives.png -->", IMAGE_CHAR)
        assert images == [(tmp_path / "figures/motives.png").resolve()]
        text, images = mark_tags(
            "A\n<!-- vision: me.png\nThis is you.\n-->\nB", tmp_path
        )
        assert text == f"A\nThis is you.\n{IMAGE_CHAR}\nB"
        assert images == [me.resolve()]

    def test_a_missing_image_is_an_error_only_for_a_model_that_sees(self, tmp_path):
        with pytest.raises(ValueError, match="image not found"):
            mark_tags(RULES, tmp_path)
        assert strip_tags(RULES)  # no file needed

    def test_paths_are_relative_to_the_file_and_feed_the_staleness_check(
        self, tmp_path
    ):
        assert image_paths(RULES, tmp_path) == [
            (tmp_path / "figures/motives.png").resolve()
        ]


# -- tokenizing ---------------------------------------------------------------


def _fake_tokenize_segments(calls):
    def tok(tokenizer, segments, add_bos=False):
        calls.append((list(segments), add_bos))
        ids = [1] if add_bos else []
        for text, framing in segments:
            ids.extend((100 if framing else 10) + len(word) for word in text.split())
        return ids

    return tok


class TestTokenizing:
    SEGMENTS = [("<sys>", True), (f"rules here {IMAGE_CHAR} more rules", False)]

    def test_no_placeholder_is_one_call_exactly_as_before(self):
        calls = []
        segs = [("<sys>", True), ("rules here", False), ("</sys>", True)]
        ids = tokenize_with_images(_fake_tokenize_segments(calls), None, segs, True)
        assert calls == [(segs, True)]
        assert ids == _fake_tokenize_segments([])(None, segs, add_bos=True)

    def test_an_image_is_one_slot_between_the_text_on_each_side(self):
        calls = []
        segs = self.SEGMENTS + [("</sys>", True)]
        ids = tokenize_with_images(_fake_tokenize_segments(calls), None, segs, True)
        assert ids.count(IMAGE_SLOT) == 1
        assert ids == [1, 105, 15, 14, IMAGE_SLOT, 14, 15, 106]
        # BOS once, on the first run; the text after the image is a run of its own.
        assert [bos for _, bos in calls] == [True, False]

    def test_a_placeholder_in_framing_text_is_refused(self):
        with pytest.raises(ValueError, match="framing"):
            tokenize_with_images(
                _fake_tokenize_segments([]), None, [(IMAGE_CHAR, True)], False
            )


def test_a_token_file_with_image_slots_reads_back(tmp_path):
    from preprocessing.builder import write_token_file
    from preprocessing.static_tokens import StaticTokensManager

    out = tmp_path / "head.bin"
    write_token_file([5, 6, IMAGE_SLOT, 7], out, n_vocab=100)
    mm, view, ids = StaticTokensManager._read_token_file(out)
    try:
        assert ids == [5, 6, IMAGE_SLOT, 7]
    finally:
        view.release()
        mm.close()
    # Any other id past the vocab is still refused.
    write_token_file([5, 100], out, n_vocab=100)
    with pytest.raises(ValueError, match="outside the stamped vocab"):
        StaticTokensManager._read_token_file(out)


# -- config -------------------------------------------------------------------


class TestConfig:
    def _cfg(self, mmproj="/m/mmproj.gguf"):
        from core.config import Config

        base = make_config().model_dump()
        base["knowledge"]["images"] = True
        # an image ahead of every prompt: such a config states it (2026-12-25)
        base["generation"]["token_record"] = False
        base["model"]["mmproj_path"] = mmproj
        return Config.model_validate(base)

    def test_a_batched_model_with_a_projector_takes_them(self):
        assert self._cfg().knowledge.images is True

    def test_off_by_default(self):
        assert make_config().knowledge.images is False

    def test_images_need_a_projector(self):
        with pytest.raises(ValueError, match="needs model.mmproj_path"):
            self._cfg(mmproj=None)


# -- the engine ---------------------------------------------------------------


class TestTheEngineCountsAHeadsImageCells:
    """Under M-RoPE an image takes more cells than positions; the head's
    cell_debt is what admission adds for the cells its positions hide."""

    def _eng(self, shared):
        from inference.batched_engine import PersonaHead

        eng = _engine_with(FakeCtx(), samplers={"x": FakeSampler([1, EOG])}, seats=2)
        eng._persona_heads = {
            "default": PersonaHead(
                name="default", seq=2, tokens=[1] * 100, cell_debt=700
            )
        }
        eng._seats = [_slot(0), _slot(1)]
        eng.options.count_shared_head_once = shared
        return eng

    def test_counted_once_the_debt_is_the_heads(self):
        eng = self._eng(shared=True)
        assert eng._head_cells() == 800
        eng.prepare_seat(eng._seats[0], "default")
        assert eng._seats[0].cell_debt == 0
        assert eng._seats[0].has_media is False  # nothing above the head

    def test_counted_per_seat_each_fork_carries_it(self):
        eng = self._eng(shared=False)
        assert eng._head_cells() == 0
        eng.prepare_seat(eng._seats[0], "default")
        assert eng._seats[0].cell_debt == 700
        assert eng._seats[0].static_len == 100


# -- the pin ------------------------------------------------------------------


class _FakeModel:
    def int(self, key):
        return {"n_embd_inp": 4}[key]


class _FakeLlamaCtx:
    def __init__(self, n_ubatch):
        self._n_ubatch = n_ubatch

    def int(self, key):
        return {"n_ubatch": self._n_ubatch}[key]


class _FakeLlama:
    def __init__(self, n_ubatch=512, n_batch=512):
        import numpy as np

        self._model = _FakeModel()
        self._ctx = _FakeLlamaCtx(n_ubatch)
        self.n_batch = n_batch
        self.n_tokens = 0
        self.input_ids = np.zeros(4096, dtype=np.intc)
        self.evals = []

    def eval(self, tokens):
        tokens = list(tokens)
        assert all(t >= 0 and t != IMAGE_SLOT for t in tokens)
        self.evals.append(tokens)
        self.input_ids[self.n_tokens : self.n_tokens + len(tokens)] = tokens
        self.n_tokens += len(tokens)


class _FakeEncoder:
    """An image is <img> [chunk] </img>; the chunk is `cells` cells over
    `positions` positions (M-RoPE when fewer)."""

    marker = "<__media__>"

    def __init__(self, cells=50, positions=10, non_causal=False):
        self.cells, self.positions, self._non_causal = cells, positions, non_causal
        self.read, self.decoded, self.freed = [], [], 0

    def ensure(self, model):
        pass

    def tokenize_chunks(self, text, images, add_special):
        from inference.vision_batched import MediaChunk

        assert text == self.marker and not add_special
        self.read.append(images[0])
        enc = self

        class Chunk(MediaChunk):
            def free(self):
                enc.freed += 1

        return [[900], Chunk(ptr=None, n_tokens=self.cells, needs_atomic=True), [901]]

    def non_causal(self, chunk):
        return self._non_causal

    def encode(self, chunk, n_embd_inp):
        return [0.0] * (chunk.n_tokens * n_embd_inp)

    def decode_image_atomic(self, lctx, chunk, embd, n_past, seq_id, n_batch):
        self.decoded.append((n_past, seq_id))
        return n_past + self.positions


class TestThePin:
    def test_each_slot_becomes_the_image_in_the_kv(self, tmp_path):
        from inference.vision_head import eval_head_with_images

        img = _png(tmp_path, "a.png")
        llama, enc = _FakeLlama(), _FakeEncoder(cells=50, positions=10)
        pinned, debt, info = eval_head_with_images(
            llama, [1, 2, IMAGE_SLOT, 3, 4], [img], enc, -101
        )
        assert pinned == [1, 2, 900] + [-101] * 10 + [901, 3, 4]
        assert llama.n_tokens == len(pinned)  # position-dense
        assert list(llama.input_ids[: llama.n_tokens]) == pinned
        assert debt == 40  # 50 cells over 10 positions
        assert enc.decoded == [(3, 0)]  # after <img>, on seq 0
        assert enc.read == [img.read_bytes()]
        assert enc.freed == 1
        assert info[0]["cells"] == 50 and info[0]["positions"] == 10

    def test_the_drafter_is_bridged_over_the_image(self, tmp_path):
        """decode_image_atomic writes the image's rows past the drafter's
        decode hook: seq 0 is bridged over them (DFlashDrafter.bridge), or
        the drafter's own KV has a hole where the image sits (speed only)."""
        from types import SimpleNamespace

        from inference.vision_head import eval_head_with_images

        llama, bridged = _FakeLlama(), []
        llama._ctx._dflash = SimpleNamespace(
            bridge=lambda seq, before, new_past: bridged.append((seq, before, new_past))
        )
        eval_head_with_images(
            llama,
            [1, 2, IMAGE_SLOT, 3, 4],
            [_png(tmp_path, "a.png")],
            _FakeEncoder(cells=50, positions=10),
            -101,
        )
        assert bridged == [(0, 3, 13)]  # after <img>, over its 10 positions

    def test_a_head_and_its_persona_must_agree(self, tmp_path):
        from inference.vision_head import HeadImageError, eval_head_with_images

        with pytest.raises(HeadImageError, match="rebuild"):
            eval_head_with_images(
                _FakeLlama(), [1, IMAGE_SLOT, 2], [], _FakeEncoder(), -101
            )

    def test_text_must_follow_the_last_image(self, tmp_path):
        from inference.vision_head import HeadImageError, eval_head_with_images

        with pytest.raises(HeadImageError, match="ends on an image"):
            eval_head_with_images(
                _FakeLlama(),
                [1, IMAGE_SLOT],
                [_png(tmp_path, "a.png")],
                _FakeEncoder(),
                -101,
            )

    def test_a_non_causal_image_too_big_for_a_micro_batch_is_refused(self, tmp_path):
        # llama.cpp ABORTS on this (GGML_ASSERT), so it is checked first.
        from inference.vision_head import HeadImageError, eval_head_with_images

        enc = _FakeEncoder(cells=600, positions=600, non_causal=True)
        with pytest.raises(HeadImageError, match="n_ubatch is 512"):
            eval_head_with_images(
                _FakeLlama(n_ubatch=512),
                [1, IMAGE_SLOT, 2],
                [_png(tmp_path, "a.png")],
                enc,
                -101,
            )
        assert enc.decoded == [] and enc.freed == 1


def test_requests_are_built_on_the_head_as_pinned(tmp_path, monkeypatch):
    """The core builds static + question from get_static_tokens(); after an
    image pin that must be the expanded head (its length is the seats'
    static_len), while a re-pin starts again from the bin's slots."""
    from preprocessing.static_tokens import StaticTokensManager

    mgr = StaticTokensManager()
    monkeypatch.setattr(
        StaticTokensManager, "_key", staticmethod(lambda p, c=None: "k")
    )
    mgr._tokens["k"] = [1, IMAGE_SLOT, 2]
    mgr.set_expanded("default", None, [1, -101, -101, 2])
    assert mgr.get_static_tokens() == [1, -101, -101, 2]
    assert mgr.get_static_tokens(raw=True) == [1, IMAGE_SLOT, 2]
