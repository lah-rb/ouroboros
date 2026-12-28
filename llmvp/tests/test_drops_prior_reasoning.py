"""core/config.py drops_prior_reasoning: the one resolver a session's turn rollback reads (2026-12-14).

True when the model can think (``thinking_available``) and its family's template writes an earlier answer without
its reasoning (formats/<family>.yaml ``thinking.history: drop``). The template rules: there is no config key that
overrides the family (the owner, 2026-12-14), and pool mode's strip keys point at the family's spec.

Beside it, keeps_unreasoned_turns (2026-12-15): a model config's ``unreasoned_turns: as_decoded`` keeps a turn with no
reasoning as decoded; refused where drops_prior_reasoning is false, and read nowhere else.
"""

from __future__ import annotations

import ast
import logging
from pathlib import Path

import pytest
from pydantic import ValidationError

from core import config as C
from conftest import make_config  # noqa: E402
from core.config import (
    drops_prior_reasoning,
    keeps_unreasoned_turns,
    with_unreasoned_turns,
)
from formats.registry import load_schema


def _model(name: str):
    raw, _base, _ovr = C._resolve_raw_config(
        C.CONFIGS_DIR / name, logging.getLogger("test")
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
        # kimi3: kept by its template, and its card asks for it
        ("kimi-k3.1-pro/kimi-k3.1-pro.yaml", False),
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
            raw, _b, _o = C._resolve_raw_config(path, logging.getLogger("test"))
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


# ── unreasoned_turns: a turn with no reasoning kept as decoded (2026-12-15) ──


def test_unreasoned_turns_default_to_the_templates_form():
    model = make_config({"family": "qwen"}).model
    assert model.unreasoned_turns == "template"
    assert keeps_unreasoned_turns(model) is False


def test_as_decoded_is_read_on_a_model_whose_turns_are_put_back():
    model = make_config({"family": "qwen", "unreasoned_turns": "as_decoded"}).model
    assert drops_prior_reasoning(model) and keeps_unreasoned_turns(model)


@pytest.mark.parametrize(
    "extra, why",
    [
        ({"family": "qwen38"}, "thinking.history: keep"),
        (
            {"family": "qwen", "thinking_available": False, "thinking": "off"},
            "cannot think",
        ),
    ],
    ids=["a-keep-family", "a-model-that-cannot-think"],
)
def test_as_decoded_is_refused_where_no_turn_is_put_back(extra, why):
    with pytest.raises(ValidationError, match="nothing for it to act on") as err:
        make_config({**extra, "unreasoned_turns": "as_decoded"})
    assert why in str(err.value)


def test_an_unknown_value_is_refused():
    with pytest.raises(ValidationError, match="'template' or 'as_decoded'"):
        make_config({"family": "qwen", "unreasoned_turns": "decoded"})


def test_the_forced_copy_is_refused_as_load_refuses_it_and_leaves_the_config():
    """with_unreasoned_turns, the gate's unreasoned arm's way to measure both values on one loaded model: a copy,
    the original untouched, the same refusal as at load."""
    config = make_config({"family": "qwen"})
    forced = with_unreasoned_turns(config, "as_decoded")
    assert keeps_unreasoned_turns(forced.model)
    assert not keeps_unreasoned_turns(config.model)
    assert forced.generation is config.generation and forced.model.family == "qwen"
    with pytest.raises(ValueError, match="nothing for it to act on"):
        with_unreasoned_turns(make_config({"family": "qwen38"}), "as_decoded")


#: The one module that may name the key (the schema, the resolver, its refusal and the forced copy).
KEY = "unreasoned_turns"
LLMVP = Path(__file__).resolve().parents[1]
SKIP = {".venv", "__pycache__", "node_modules", "tests"}


def _key_uses(tree: ast.AST) -> list:
    """Lines that read or write the key: an attribute of that name, or the name as a string (a dict key, a
    getattr's name, a model_copy update)."""
    return [
        node.lineno
        for node in ast.walk(tree)
        if (isinstance(node, ast.Attribute) and node.attr == KEY)
        or (isinstance(node, ast.Constant) and node.value == KEY)
    ]


@pytest.mark.parametrize(
    "source, found",
    [
        ("cfg.model.unreasoned_turns", True),
        ("getattr(m, 'unreasoned_turns')", True),
        ("m.model_copy(update={'unreasoned_turns': v})", True),
        ("log.info('keeps its unreasoned_turns')", False),
        ("keeps_unreasoned_turns(m)", False),
    ],
    ids=["attribute", "getattr", "update-key", "prose", "the-resolver"],
)
def test_the_scan_reads_attributes_and_names(source, found):
    assert bool(_key_uses(ast.parse(source))) is found


def test_the_resolver_is_the_only_reader_of_the_key():
    """Moving the declaration (the model's config today; the family's, if the operator rules so) is a change to
    core/config.py alone: nothing outside it reads or writes the key (tests excepted).
    """
    hits = []
    for path in sorted(LLMVP.rglob("*.py")):
        rel = path.relative_to(LLMVP)
        if SKIP & set(rel.parts[:-1]) or any(p.startswith(".") for p in rel.parts):
            continue
        if rel == Path("core/config.py"):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        hits += [f"{rel}:{line}" for line in _key_uses(tree)]
    assert hits == [], "the key read outside core/config.py: " + "; ".join(hits)
