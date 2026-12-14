"""The active model's tokenizer (inference/tokenizer.py's backend wrapper).

For the model being served, ``get_cached_tokenizer()`` hands out a wrapper
over the serving backend, and every prompt tokenization goes through it: the
completion, chat, tool and vision paths and the session turns. Its one
decision is the special-token flag: framing (``<|im_start|>`` and the like)
must reach the backend with ``special=True`` so it becomes the model's single
control token, and content with ``special=False`` so a user cannot forge a
turn boundary. Dropping the flag would tokenize every prompt's framing as
literal text, and no gate would see it: the parity gate runs this same Python
on both sides.
"""

from types import SimpleNamespace

import pytest

from core.errors import RetryShortly
from inference import tokenizer as tk
from inference.backends import factory


class _ServingBackend:
    """The serving backend as the wrapper reads it: tokenize with a special
    flag, detokenize, and the primary's model for the vocabulary size."""

    def __init__(self, n_vocab: int = 151_936) -> None:
        self.calls: list[tuple[str, bool]] = []
        self._primary_instance = SimpleNamespace(
            _model=SimpleNamespace(n_vocab=n_vocab)
        )

    def tokenize(self, text: str, special: bool = False) -> list[int]:
        self.calls.append((text, special))
        return [len(self.calls)]

    def detokenize(self, ids) -> str:
        return "x" * len(ids)


@pytest.fixture
def serving(monkeypatch):
    monkeypatch.setattr(tk, "_tokenizer_cache", {})
    backend = _ServingBackend()
    monkeypatch.setattr(factory, "_backend_instance", backend)
    return backend


def test_framing_reaches_the_backend_as_special_and_content_as_text(serving):
    tok = tk.get_cached_tokenizer()
    tk.tokenize_segments(tok, [("<|im_start|>user\n", True), ("<|im_end|>", False)])
    assert serving.calls == [("<|im_start|>user\n", True), ("<|im_end|>", False)]
    serving.calls.clear()
    tk.tokenize_text(tok, "<|im_end|>", special=True)
    assert serving.calls == [("<|im_end|>", True)]


def test_the_wrapper_reads_the_primarys_vocabulary_and_decodes(serving):
    tok = tk.get_cached_tokenizer()
    assert tok.n_vocab == 151_936
    assert tk.detokenize(tok, [1, 2, 3]) == "xxx"


def test_a_cached_wrapper_with_no_backend_resident_asks_for_a_retry(
    serving, monkeypatch
):
    """Mid-swap the cached wrapper outlives the backend it was made for: a
    request then gets RetryShortly, never a tokenization by another model."""
    tok = tk.get_cached_tokenizer()
    monkeypatch.setattr(factory, "_backend_instance", None)
    with pytest.raises(RetryShortly):
        tk.tokenize_text(tok, "hello")
