"""core/config.py drops_prior_reasoning: the one resolver a session's turn rollback reads (2026-12-14).

True when the model can think (``thinking_available``) and its family's template writes an earlier answer without
its reasoning (formats/<family>.yaml ``thinking.history: drop``). The template rules: there is no config key that
overrides the family (the owner, 2026-12-14), and pool mode's strip keys point at the family's spec.
"""

from __future__ import annotations

import logging

import pytest
from pydantic import ValidationError

from core import config as C
from conftest import make_config  # noqa: E402
from core.config import drops_prior_reasoning
from formats.registry import load_schema


def _model(name: str):
    raw, _base, _ovr = C._resolve_raw_config(
        C.CONFIGS_DIR / name, logging.getLogger("test"), apply_n_ctx=False
    )
    return C._build_config(raw).model


@pytest.mark.parametrize(
    "name,drops",
    [
        # muse-glimmer: the template writes reasoning only when passed back
        ("muse-glimmer-30b/muse-glimmer-30b-cuda.yaml", True),
        # qwen 3.5, thinking OFF: its closed pair is not the template's history
        ("qwen3.5-9b-3060/qwen3.5-9b-3060.yaml", True),
        ("gemma-4-12b-3060/gemma-4-12b-3060.yaml", True),
        ("hy3-reap-200b-a21.yaml", True),
        ("gpt-oss-120b-a5/gpt-oss-120b-a5.yaml", True),
        # keep families: qwen3.8 (flash-next too: no override), mimo2, glm5
        ("qwen3.8-27b/qwen3.8-27b.yaml", False),
        ("qwen3.8-flash-next-177b-a6-apex/qwen3.8-flash-next-177b-a6-apex.yaml", False),
        ("mimo-v2.6-pro/mimo-v2.6-pro.yaml", False),
        ("glm-5.3/glm-5.3.yaml", False),
        # flint: its template leaves it to the caller, and its cards say keep
        ("flint-40b-a2.5/flint-40b-a2.5.yaml", False),
        # drop families whose model cannot think: nothing to put back
        ("qwen3-next-80b-a3/qwen3-next-80b-a3.yaml", False),
        ("devstral-2-small-24b.yaml", False),
        # no thinking channel at all
        ("paddle-ocr-vl/paddle-ocr-vl.yaml", False),
    ],
)
def test_the_resolver_reads_the_familys_verdict_and_the_models_availability(
    name, drops
):
    assert drops_prior_reasoning(_model(name)) is drops


def test_every_loadable_config_resolves_from_its_family_and_availability():
    """The whole catalog: no config answers anything but its family's verdict
    under its own thinking_available, so nothing in a config can move it."""
    seen = set()
    for path in sorted(C.CONFIGS_DIR.rglob("*.yaml")):
        try:
            raw, _b, _o = C._resolve_raw_config(
                path, logging.getLogger("test"), apply_n_ctx=False
            )
            if "provider" in raw:
                continue
            model = C._build_config(raw).model
        except (ValueError, FileNotFoundError):
            continue  # a refused record: test_config_strict's business
        want = (
            model.thinking_available
            and load_schema(model.family).thinking.history == "drop"
        )
        assert drops_prior_reasoning(model) is want, path
        seen.add((model.family, want))
    assert ("muse-glimmer", True) in seen and ("qwen38", False) in seen


def test_there_is_no_config_override():
    """The template rules (owner, 2026-12-14): design s-rollback 3.3's
    model.prior_reasoning was not built, and a config stating it is refused."""
    with pytest.raises(ValidationError, match="prior_reasoning") as err:
        make_config({"family": "qwen38", "prior_reasoning": "drop"})
    assert "Extra inputs are not permitted" in str(err.value)


@pytest.mark.parametrize("key", ["strip_prior_reasoning", "resident_strip_reasoning"])
def test_the_strip_keys_point_at_the_familys_spec(key):
    """Pool mode's strip keys are refused naming what states the fact now."""
    message = C.removed_key_message(f"model.{key}", C.REMOVED_POOL_KEYS[("model", key)])
    assert "thinking.history" in message and "formats/<family>.yaml" in message
    assert "no config key" in message
