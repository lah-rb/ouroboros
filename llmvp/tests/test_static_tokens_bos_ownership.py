"""The static-token builder applies BOS ownership: one <bos>, never two (2026-10-01).

The renderer emits a spec-declared BOS as its first framing segment; the
builder then tokenized with add_bos from the GGUF alone, so Google's
gemma-4-12b QAT (spec <bos>, GGUF add_bos=true) served every request on
[2, 2, 105, ...]. core/lifecycle.py's bare path had the rule since 2026-08-03.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from preprocessing.builder import tokenizer_adds_bos

LLMVP = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "add_bos, spec_bos, template_bos, expected",
    [
        (True, "<bos>", None, False),  # google gemma QAT: the renderer owns it
        (False, "<bos>", None, False),  # unsloth gemma: the renderer still owns it
        (True, "", None, True),  # no spec BOS: the GGUF governs
        (False, "", None, False),
        (True, "<s>", False, True),  # template_bos off: the renderer emitted none
        (True, "<s>", True, False),
    ],
)
def test_ownership(add_bos, spec_bos, template_bos, expected):
    assert tokenizer_adds_bos(add_bos, spec_bos, template_bos) is expected


def _gemma_weights() -> str:
    """Where the gemma-4-12b-3060 config loads its weights on THIS machine
    (the loader re-roots an absent path onto $LLMVP_MODELS_ROOT), "" when the
    config cannot be read."""
    try:
        from core.config import load_named_config

        return str(load_named_config("gemma-4-12b-3060").model.path)
    except Exception:  # noqa: BLE001 — no config: the test skips
        return ""


GEMMA = _gemma_weights()


def _bundle_ok() -> bool:
    try:
        from ouro_llama._lib import resolve_bundle

        resolve_bundle(os.environ.get("OURO_LLAMA_TEST_BUNDLE"))
        return True
    except Exception:
        return False


# The suite runs no binding in-process (tests/conftest.py), so the real
# tokenizer is the config's own binding (ouro) in a fresh process, vocab only,
# on the machine's bundle ($OURO_LLAMA_TEST_BUNDLE names another).
BOS = textwrap.dedent("""
    import sys
    from core.config import load_named_config, set_config
    from preprocessing.builder import build_static_tokens
    cfg = load_named_config("gemma-4-12b-3060")
    set_config(cfg)
    ids = build_static_tokens(cfg)
    assert ids[0] == 2 and ids[1] != 2, ids[:4]
    assert "llama_cpp" not in sys.modules
    print("BOS OK")
    """)


@pytest.mark.skipif(
    not os.path.exists(GEMMA) or not _bundle_ok(),
    reason="gemma-4-12b weights or an ouro bundle absent",
)
def test_the_gemma_static_prefix_starts_with_one_bos():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    if os.environ.get("OURO_LLAMA_TEST_BUNDLE"):
        env["OURO_LLAMA_BUNDLE"] = os.environ["OURO_LLAMA_TEST_BUNDLE"]
    r = subprocess.run(
        [sys.executable, "-c", BOS],
        cwd=str(LLMVP),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert r.returncode == 0 and "BOS OK" in r.stdout, (
        r.stdout[-2000:] + r.stderr[-4000:]
    )
