"""LLMVP calls ouro_llama by ouro's own names.

OuroLlama (ouro_llama/compat.py) adds the token ledger, eval, generate and
sibling contexts to ouro's Model / Context / Batch; everything else is reached
as ``_model`` / ``_ctx`` / ``_batch`` and called by ouro's names
(``tokenize(add_special=, parse_special=)``, ``special("bos")``,
``int("n_batch")``, the ``n_vocab`` value). No layer renames them to another
binding's method names, and a keyword a call does not take is an error, never
dropped.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest


def test_no_renaming_layer_is_left():
    from inference import llama_compat
    from ouro_llama import compat

    for name in ("CompatModel", "CompatContext", "CompatBatch", "_CallableInt"):
        assert not hasattr(compat, name), name
    assert not hasattr(llama_compat, "compat_classes")
    for name in (
        "tokenize",
        "detokenize",
        "n_vocab",
        "n_ctx",
        "n_embd",
        "token_bos",
        "token_eos",
    ):
        assert not hasattr(compat.OuroLlama, name), name
    # what it does add
    for name in ("eval", "generate", "reset", "sibling", "rebuild_context"):
        assert callable(getattr(compat.OuroLlama, name)), name


def test_eval_refuses_a_keyword_it_does_not_take():
    from ouro_llama.compat import OuroLlama

    llama = object.__new__(OuroLlama)
    with pytest.raises(TypeError, match="prev_tokens"):
        llama.eval([1], prev_tokens=[0])


def test_a_tokenizer_that_cannot_parse_special_is_refused():
    """tokenize_text asks for special-token parsing by ouro's keyword; a
    tokenizer without it fails loudly instead of being served without it
    (content would then tokenize framing as literal text, or the reverse)."""
    from inference.tokenizer import tokenize_text

    class _OldTok:
        def tokenize(self, b, add_bos=False):
            return [1]

    with pytest.raises(TypeError):
        tokenize_text(_OldTok(), "<|im_end|>", special=True)


def test_tokenize_text_passes_ouros_keywords():
    from inference.tokenizer import tokenize_text

    seen = {}

    class _Model:
        def tokenize(self, b, add_special=False, parse_special=False):
            seen.update(text=b, add_special=add_special, parse_special=parse_special)
            return [7]

    assert tokenize_text(_Model(), "hi", add_bos=True, special=True) == [7]
    assert seen == {"text": b"hi", "add_special": True, "parse_special": True}


def test_the_backend_tokenizes_on_its_model_without_bos():
    from inference.backends.llama_cpp_backend import LlamaCppBackend

    seen = []

    class _Model:
        def tokenize(self, b, add_special=True, parse_special=False):
            seen.append((b, add_special, parse_special))
            return [3, 4]

        def detokenize(self, tokens, special=False, remove_special=False):
            return b"ab"

    backend = object.__new__(LlamaCppBackend)
    backend._primary_instance = SimpleNamespace(_model=_Model())
    assert backend.tokenize("hé", special=True) == [3, 4]
    assert seen == [("hé".encode("utf-8"), False, True)]
    assert backend.detokenize([3, 4]) == b"ab"


@pytest.mark.real_binding_seam
def test_make_batch_builds_ouros_batch(monkeypatch):
    """The engine's batches are ouro's Batch(n_tokens, embd, n_seq_max) on the
    process's bundle."""
    from inference import llama_compat

    built = []
    monkeypatch.setattr(
        llama_compat,
        "ouro_module",
        lambda: SimpleNamespace(Batch=lambda *a: built.append(a) or a),
    )
    assert llama_compat.make_batch(64, 0, 4) == (64, 0, 4)
    assert built == [(64, 0, 4)]
