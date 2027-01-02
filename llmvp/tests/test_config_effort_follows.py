"""A live config serves the effort a request asks for, unless it is listed here with its reason (2026-12-31).

The operator, 2026-12-31, of qwen3.8-27b-cuda-tensor, which served every request at the top thinking level whatever
the step asked: "Good finding, that config likely predates session thinking changes during sessions. Please update
it and any other's where the feature is now avaliable."

A request's effort reaches a model by two roads, and a config can close either:

  * the GATE, the turn's own generation prompt: it follows the request under ``thinking: per_request``;
  * the HEAD, the cached system block, where a family writes its depth line (formats.effort.head_carries_level): it
    follows only with ``reasoning_head_swap`` as well. Without that key a config says per_request, reports the
    point it was asked for, and serves every depth on the default head's line.

No schema rule can hold this, since a fixed level is a legal choice. The list below is the whole of the choices.
"""

from __future__ import annotations

import logging

import pytest

import core.config as C
from core.catalog_rules import live_configs
from formats.effort import effective_spec, head_carries_level, resolve_effort
from formats.registry import load_schema
from inference.backends.llama_cpp_backend import LlamaCppBackend

_OCR = "an OCR reader: it transcribes, and every caller asks for no thinking"
_DRAIN = (
    "the 3060's drain translator and packer, thinking off by its bench of 2026-10-04 (a chunk's cost must be "
    "predictable)"
)
_LAGUNA_PROBE = (
    "an arm of the Laguna termination probes: its thinking policy is what it measured"
)
_TEMPLATE = (
    "the template writes earlier reasoning by the CURRENT request's switch, so a session of mixed efforts is no "
    "conversation of its template (test_strip_template_golden.py ONE_EFFORT: the owner's to rule, 2026-12-14)"
)
_FLINT = (
    "the model's template has no thinking-off form; ours is one probe (formats/flint.yaml), to be treated as an "
    "experiment"
)
_GLM = (
    "dropped and its weights deleted (December 2026): a head swap on its memory cannot be gated, and its record is "
    "of one depth"
)
_KIMI = "a measurement or a candidate not chosen, on the heads it was read with (kimi-k3.1-pro-mix-d is served)"
_GEMMA_WINDOWED = (
    'the operator, 2026-12-31: "gemma-4-12b-3060 is correct for how it is used in the scraper flow"; and the engine '
    "refuses the swap there (a sliding-window model on windowed caches, no recurrent state)"
)

_QWEN38 = (
    'the top level for every request, as every stored measurement was made (the operator, 2026-12-31: "Serving Qwen 3.8 27B at '
    "max on the rig with dflash and ideally swarm is fine, just not as economical as it could be. It still represents a strong "
    "fast model well like this\"); by request it would serve a session's first turn and not its later ones "
    "(dev/effort_line/HYBRID_CHECK.md section 9)"
)

#: Live configs that serve one level, or one depth, whatever is asked: each with its reason.
ONE_LEVEL = {
    "gemma-4-12b-3060": _GEMMA_WINDOWED,
    "gemma-4-12b-3060-vl": _GEMMA_WINDOWED,
    "glm-5.3": _GLM,
    "glm-5.3-lean05": _GLM,
    "glm-5.3-flash": _GLM,
    "glm-5.3-flash-lean05": _GLM,
    "glm-5.3-flash-lean05-max": _GLM,
    "glm-5.3-flash-lean1": _GLM,
    "flint-40b-a2.5": _FLINT,
    "flint-40b-a2.5-batched": _FLINT,
    "hy3-reap-200b-a21": (
        "its gate follows the request, its depth does not: it runs 3 GB under the refusal that stands between "
        "this model and a hard reboot (kv_preflight_gb), and more sequences there need a context probe first"
    ),
    "kimi-k3.1-pro": "the exact parent of the variants, on the published types; never booted as a server",
    "kimi-k3.1-pro-alloc-mla-q6k": _KIMI,
    "kimi-k3.1-pro-candidates": _KIMI,
    "kimi-k3.1-pro-mix-a": _KIMI,
    "kimi-k3.1-pro-mix-b": _KIMI,
    "kimi-k3.1-pro-mix-c": _KIMI,
    "kimi-k3.1-pro-mix-d-check-plain": _KIMI,
    "laguna-s-2.1": _TEMPLATE,
    "laguna-s-2.1-apex": "the thinking-off score record of laguna-s-2.1's file",
    "laguna-s-2.1-apex-maxctx-think": _LAGUNA_PROBE,
    "laguna-s-2.1-apex-nothinkban": _LAGUNA_PROBE,
    "laguna-s-2.1-apex-tempfloor": _LAGUNA_PROBE,
    "laguna-s-2.1-apex-think": _LAGUNA_PROBE,
    "laguna-s-2.1-apex-think-yarn1": _LAGUNA_PROBE,
    "laguna-s-2.1-apex-think-yarn8x": _LAGUNA_PROBE,
    "ovis-ocr2": _OCR,
    "ovis-ocr2-3060": _OCR,
    "qwen3.5-9b-3060": _DRAIN,
    "qwen3.5-9b-3060-batched": _DRAIN,
    "qwen3.5-9b-3060-pool2": _DRAIN,
    "qwen3.5-9b-3060-pool3": _DRAIN,
    "qwen3.5-9b-3060-vl": _DRAIN,
    "qwen3.5-9b-3060-think": "the thinking arm of the bench of 2026-10-04",
    "qwen3.8-27b": _QWEN38,
    "qwen3.8-27b-vision": _QWEN38,
    "qwen3.8-27b-cuda": _QWEN38,
    "qwen3.8-27b-cuda-tensor": _QWEN38,
    "qwen3.8-27b-cuda-parallel": _QWEN38,
    "qwen3.8-flash-next-177b-a6-apex": _QWEN38,
    "qwen3.8-27b-batched": (
        "as the Mac serves it: 0 closes the thought, and every request that thinks does so under the low sentence, whatever "
        "depth it asks and effortPoint reports"
    ),
    "qwen3.8-27b-cuda-translate": (
        "the rig's translator, thinking off: with it on, chunks were spent inside an unclosed thought (2026-09-18)"
    ),
}


def _config(path):
    raw, _base, _overrides = C._resolve_raw_config(path, logging.getLogger("t"))
    return None if "provider" in raw else C._build_config(raw)


def _live() -> dict:
    """Every live config that serves a model of its own (a boss entry's provider takes the effort per request)."""
    found = {p.stem: _config(p) for p in live_configs()}
    return {name: cfg for name, cfg in found.items() if cfg is not None}


LIVE = _live()


def _has_a_choice(cfg) -> bool:
    """Whether the family offers this model more than one setting."""
    m = cfg.model
    if not m.thinking_available:
        return False
    asked = m.model_copy(update={"thinking": "per_request"})
    schema = load_schema(m.family)
    spec = effective_spec(schema, asked)
    at = [p.at for p in spec.points] + ([1, 100] if spec.range else [])
    served = {(r.think, r.line) for r in (resolve_effort(schema, a, model_cfg=asked) for a in at)}  # fmt: skip
    return len(served) > 1


def _follows(cfg) -> bool:
    m = cfg.model
    if m.thinking != "per_request":
        return False
    return m.reasoning_head_swap or not head_carries_level(load_schema(m.family), m)


@pytest.mark.parametrize("name", [n for n, c in LIVE.items() if _has_a_choice(c)])
def test_a_live_config_serves_the_effort_asked_or_is_listed(name):
    m = LIVE[name].model
    follows = _follows(LIVE[name])
    if name in ONE_LEVEL:
        assert not follows, f"{name} follows the request now: take it off ONE_LEVEL"
        return
    assert follows, (
        f"{name} serves one level or one depth to every request (thinking {m.thinking!r}, reasoning_head_swap "
        f"{m.reasoning_head_swap}, default_effort {m.default_effort}): a step's effort is ignored. Let it follow "
        "the request, or list it in ONE_LEVEL with the reason"
    )


def test_the_list_names_live_configs_that_have_a_choice():
    assert not [n for n in ONE_LEVEL if n not in LIVE or not _has_a_choice(LIVE[n])]


#: What a request without an effort was served before 2026-12-31, and still is.
RESTS_AT = {
    "qwen3.8-27b": 100,
    "qwen3.8-27b-vision": 100,
    "qwen3.8-27b-cuda": 100,
    "qwen3.8-27b-cuda-tensor": 100,
    "qwen3.8-27b-cuda-parallel": 100,
    "qwen3.8-flash-next-177b-a6-apex": 100,
    "qwen3.8-27b-batched": 10,
    "inkling-2-mini-26b-a3": 75,
    "inkling-2-mini-26b-a3-batched": 75,
}


@pytest.mark.parametrize("name, at", RESTS_AT.items())
def test_a_request_without_an_effort_is_served_as_before(name, at):
    m = LIVE[name].model
    assert resolve_effort(load_schema(m.family), None, model_cfg=m).at == at


@pytest.mark.parametrize("name", [n for n, why in ONE_LEVEL.items() if why is _QWEN38])
def test_qwen38_serves_the_top_level_to_every_request(name):
    cfg = LIVE[name]
    schema = load_schema("qwen38")
    got = {resolve_effort(schema, e, model_cfg=cfg.model) for e in (None, 0, 10, 50, 75, 100)}  # fmt: skip
    (one,) = {(r.think, r.line.split(".")[0]) for r in got}
    assert one == (True, "Reasoning effort is set to xhigh")
    assert not LlamaCppBackend(cfg)._reasoning_head_swap


def test_the_sixteen_seats_rest_at_the_low_sentence_as_the_mac_serves_them():
    m = LIVE["qwen3.8-27b-batched"].model
    got = {e: resolve_effort(load_schema("qwen38"), e, model_cfg=m).think for e in (0, 10, 50, 100)}  # fmt: skip
    assert got == {0: False, 10: True, 50: True, 100: True}
    assert (m.thinking, m.default_effort, m.reasoning_head_swap) == ("per_request", 10, False)  # fmt: skip


def test_no_live_config_states_a_head_key_that_nothing_serves():
    """Padded heads are for putting another head under a session's body, which no served config does: Qwen 3.8's family has no
    filler, and the one config that states the padding is the record of Kimi's level check.
    """
    padded = {n for n, c in LIVE.items() if c.model.reasoning_head_padding}
    assert padded == {"kimi-k3.1-pro-mix-d-check-levels"}
    assert not load_schema("qwen38").system_block.head_filler


@pytest.mark.parametrize("name", RESTS_AT)
def test_a_config_changed_here_shares_its_head_cache_with_no_other_head(name):
    """knowledge.tokens_bin is rebuilt by file times, not by what the head says: a config whose resting line differs
    from that of another config on the same file loads the other's head without a word (glm-5.3-flash-lean05-max,
    2026-12-07), and the swap then takes that head for the resting point's."""

    def head(cfg):
        m = cfg.model
        return resolve_effort(load_schema(m.family), None, model_cfg=m).line

    mine = LIVE[name]
    others = {
        n: head(c)
        for n, c in LIVE.items()
        if c.knowledge.tokens_bin == mine.knowledge.tokens_bin
        and c.model.path == mine.model.path
    }
    assert set(others.values()) == {head(mine)}, others


def test_the_older_qwens_have_one_head_at_every_effort():
    """Nothing to pad and nothing to swap: the template has no depth line, and the turn's own prompt opens or closes the
    thought. 0 to 49 none, 50 to 100 thinking. The two configs that followed the request so are archived (below); the
    family's live ones serve one level each, so the bench's thinking arm is asked as if it followed.
    """
    m = LIVE["qwen3.5-9b-3060-think"].model.model_copy(update={"thinking": "per_request"})  # fmt: skip
    schema = load_schema(m.family)
    got = {e: resolve_effort(schema, e, model_cfg=m) for e in (0, 10, 49, 50, 75, 100)}
    assert {r.line for r in got.values()} == {""}
    assert [r.think for r in got.values()] == [False, False, False, True, True, True]


@pytest.mark.parametrize(
    "name", ["qwen3.5-122b-a10", "qwen3.6-35b-a3", "muse-glimmer-30b-swarm"]
)
def test_a_config_whose_weights_are_gone_is_archived(name):
    """The operator, 2027-01-01, of the configs whose weights are on no machine: "They can be archived"; and of the
    Mac's Muse, whose file only the rig has: "I see no need to copy back." Each answers to no name any more and says in
    its first lines when, why, and what would bring it back."""
    assert name not in LIVE and C.resolve_config_path(name) is None
    head = (C.CONFIGS_DIR / "archive" / f"{name}.yaml").read_text()[:1200]
    assert head.startswith("# ── ARCHIVED 2027-01-01 ──")
    assert "weights" in head and "TO BRING IT BACK" in head
