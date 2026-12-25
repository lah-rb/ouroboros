"""Strict configs and the effort settings checked at load (2026-12-04).

The operator's rulings on dev/effort_line/QUESTIONS.md:

  * D15 — "Unknown fields should be generally refused if possible": every
    config section and every format-schema model refuses a key it does not
    declare (pydantic dropped them silently before: `prompt.system_prompt`
    sat in six config files that nothing read). Documentation keys, the
    loader's own keys and free-form maps are the stated exceptions.
  * #33 — an `effort_points` override with a point inside the family's
    native range is refused when the config LOADS, not at boot.
  * D4 — policy "on" serves the config's `default_effort` point to every
    request; that point must think (refused at load otherwise); unset keeps
    the family's top point.
"""

from __future__ import annotations

import copy
import logging
import re

import pytest
import yaml
from pydantic import ValidationError

import core.config as C
from core.config import Config, ModelConfig, RemoteModelConfig
from formats.registry import _FORMATS_DIR, available_families
from formats.schema import FormatSchema

_RAW = {
    "cache_strategy": "batched",
    "app": {"host": "0.0.0.0", "port": 8008, "log_level": "info"},
    "model": {
        "name": "t",
        "family": "chatml",
        "path": "/tmp/t.gguf",
        "n_ctx": 4096,
        "n_gpu_layers": -1,
        "seed": -1,
        "verbose": False,
        # what cache_strategy batched needs on the model
        "swa_full": True,
    },
    "prompt": {},
    "generation": {"token_record": False, "max_tokens_default": 512},
    "knowledge": {"tokens_bin": "./data/t.tokens.bin", "token_limit": 1024},
    "resources": {"cpu_threads": 2},
    "logging": {"enabled": False},
}


def _raw(**sections):
    raw = copy.deepcopy(_RAW)
    for key, val in sections.items():
        if isinstance(val, dict) and isinstance(raw.get(key), dict):
            raw[key].update(val)
        else:
            raw[key] = val
    return raw


def _model(**overrides):
    base = dict(_RAW["model"])
    base.update(overrides)
    return ModelConfig(**base)


# ── D15: unknown keys are refused ──────────────────────────────────────


def _all_configs():
    """Every yaml under configs/ (root, boss/, experiments/, archive/).
    The two annotated references (reference.yaml, boss/boss_reference.yaml)
    are included: they are never loaded as models (model_registry excludes
    their stems by name), but their example values must validate, so the
    documentation cannot drift into keys the schema refuses."""
    root = C.CONFIGS_DIR
    out = []
    for p in sorted(root.rglob("*.yaml")):
        rel = p.relative_to(root)
        if any(part.startswith(".") for part in rel.parts):
            continue
        out.append(p)
    return out


def _model_configs():
    """_all_configs minus the two documentation files."""
    return [p for p in _all_configs() if p.stem not in ("reference", "boss_reference")]


def _archived(path) -> bool:
    return (C.CONFIGS_DIR / "archive") in path.parents


#: How a pool-mode removal reads (core/config.py: removed_refusals,
#: removed_key_message, REMOVED_CACHE_STRATEGIES), 2026-12-11.
_POOL_REFUSAL = re.compile(r"went with pool mode on 2026-12-11")
#: How a removal that went with the llama-cpp-python fork reads (2026-12-11).
_FORK_REFUSAL = re.compile(r"went with the llama-cpp-python fork on 2026-12-11")
#: How a removal that went with the private vision path reads (2026-12-21).
_VISION_REFUSAL = re.compile(r"went with the private vision path on 2026-12-21")


def _load(path):
    """The loader's own steps, then the strict models (a remote config: its
    own model)."""
    raw, _base, _ovr = C._resolve_raw_config(
        path, logging.getLogger("test"), root=C.CONFIGS_DIR
    )
    if "provider" in raw:
        RemoteModelConfig(**raw)
        return
    C._build_config(raw)
    # the tools that validate a resolved raw dict directly (onboarding/
    # parity.py, slot_sweep.py, the dev probes) see the same answer
    Config(**raw)


@pytest.mark.parametrize(
    "path", _all_configs(), ids=lambda p: str(p.relative_to(C.CONFIGS_DIR))
)
def test_every_config_loads_strictly_through_the_real_loader(path):
    """The whole catalog through the loader's own steps (the extends chain,
    the redirect) and the strict models. A
    stale key anywhere fails here, naming the config. archive/ holds records
    kept as they ran: one either loads, or is refused BY NAME for what was
    removed on 2026-12-11 (pool mode: a pool-only key or a pool strategy; the
    fork: a key that went with it) or on 2026-12-21 (the private vision path:
    its window, its count, its first-request figure)."""
    if not _archived(path):
        _load(path)
        return
    try:
        _load(path)
    except ValueError as exc:
        refusals = (_POOL_REFUSAL, _FORK_REFUSAL, _VISION_REFUSAL)
        assert any(r.search(str(exc)) for r in refusals), str(exc)


def _was_pool(path) -> bool:
    """What the schema resolved to before 2026-12-11: pool was the default,
    so a config that names neither batched nor a batched strategy ran pool.
    A record that extends a live config inherits batched (every live config
    is batched, and since decode_mode was retired none states it)."""
    raw, _base, _ovr = C._load_raw_with_inheritance(path, C.CONFIGS_DIR)
    if "provider" in raw:
        return False
    strategy = raw.get("cache_strategy")
    mode = (raw.get("resources") or {}).get("decode_mode")
    chain = C.config_chain(path, C.CONFIGS_DIR)
    inherits_live = any(not _archived(p) for p, _raw in chain[1:])
    return (
        strategy in ("replay", "resident")
        or mode == "pool"
        or (strategy is None and mode is None and not inherits_live)
    )


_ARCHIVED_POOL = [p for p in _model_configs() if _archived(p) and _was_pool(p)]


@pytest.mark.parametrize(
    "path", _ARCHIVED_POOL, ids=lambda p: str(p.relative_to(C.CONFIGS_DIR))
)
def test_the_archived_pool_configs_are_refused_by_name(path):
    """The pool configs in archive/ stay untouched as records of what was
    measured in pool (owner, 2026-12-11); none may load as something else."""
    with pytest.raises(ValueError, match=_POOL_REFUSAL):
        _load(path)


def test_there_are_archived_pool_records_to_refuse():
    assert _ARCHIVED_POOL, "the derivation above found no pool configs at all"


@pytest.mark.parametrize("section,key", sorted(C.REMOVED_POOL_KEYS))
def test_each_removed_pool_key_is_refused_with_its_line(section, key):
    """One table (REMOVED_POOL_KEYS), one validator: a config still stating a
    pool-only key fails at load with one line naming it, the day it went,
    and its batched equivalent where there is one."""
    persona = {"persona_file": "./p.md", "tokens_bin": "./data/p.tokens.bin"}
    if section == "personas.*":
        raw = _raw(personas={"sim": {**persona, key: 4096}})
        where = f"personas.sim.{key}"
    else:
        raw = _raw(**{section: {key: None}})
        where = f"{section}.{key}"
    equivalent = C.REMOVED_POOL_KEYS[(section, key)]
    expected = C.removed_key_message(where, equivalent)
    with pytest.raises(ValidationError) as err:
        Config(**raw)
    assert expected in str(err.value)
    assert "went with pool mode on 2026-12-11" in expected
    if equivalent:
        assert f"the batched equivalent is {equivalent}" in expected


@pytest.mark.parametrize(
    "where",
    [
        (),  # the top level
        ("app",),
        ("graphql",),
        ("model",),
        ("prompt",),
        ("generation",),
        ("knowledge",),
        ("resources",),
        ("tools",),
        ("logging",),
        ("personas", "sim"),
    ],
    ids=lambda w: ".".join(w) or "top",
)
def test_an_unknown_key_is_refused_in_every_section(where):
    raw = _raw(
        personas={
            "sim": {"persona_file": "./p.md", "tokens_bin": "./data/p.tokens.bin"}
        }
    )
    node = raw
    for part in where:
        node = node.setdefault(part, {})
    node["system_promt"] = "a typo"
    with pytest.raises(ValidationError, match="system_promt") as err:
        Config(**raw)
    assert "Extra inputs are not permitted" in str(err.value)


def test_graphql_max_tokens_is_refused_at_load_naming_the_key(tmp_path):
    """graphql.max_tokens fed strawberry's MaxTokensLimiter, which the async
    path the server runs never applied; it was removed on 2026-12-20 (the
    public face's document limit is app.public_query_tokens). No removed-key
    line: the strict section refuses it as an unknown key, by name. The
    stated values are the public site's config (Kippa)."""
    from conftest import BASE_CONFIG_YAML

    (tmp_path / "kippa-like.yaml").write_text(
        BASE_CONFIG_YAML
        + "graphql: {max_query_depth: 10, max_tokens: 8192, max_aliases: 0}\n"
    )
    with pytest.raises(ValidationError) as err:
        C.load_named_config("kippa-like", root=tmp_path)
    assert "graphql.max_tokens" in str(err.value)
    assert "Extra inputs are not permitted" in str(err.value)
    # The two limits that stay load as stated.
    (tmp_path / "kippa-after.yaml").write_text(
        BASE_CONFIG_YAML + "graphql: {max_query_depth: 10, max_aliases: 0}\n"
    )
    after = C.load_named_config("kippa-after", root=tmp_path)
    assert (after.graphql.max_query_depth, after.graphql.max_aliases) == (10, 0)


def test_the_retired_system_prompt_key_is_refused():
    """The key six config files carried while no code read it."""
    with pytest.raises(ValidationError, match="system_prompt"):
        Config(**_raw(prompt={"system_prompt": "You are a helpful assistant."}))


@pytest.mark.parametrize("section,key", sorted(C.REMOVED_FORK_KEYS))
def test_each_key_that_went_with_the_fork_is_refused_with_its_line(section, key):
    """The same mechanism for the llama-cpp-python fork (removed 2026-12-11):
    each key that went with it, one line each."""
    equivalent = C.REMOVED_FORK_KEYS[(section, key)]
    expected = C.removed_key_message(f"{section}.{key}", equivalent, "fork")
    with pytest.raises(ValidationError) as err:
        Config(**_raw(**{section: {key: None}}))
    assert expected in str(err.value)
    assert "went with the llama-cpp-python fork on 2026-12-11" in expected
    if equivalent:
        assert f"the ouro_llama equivalent is {equivalent}" in expected


@pytest.mark.parametrize("section,key", sorted(C.REMOVED_VISION_KEYS))
def test_each_key_that_went_with_the_private_vision_path_is_refused(section, key):
    """The same mechanism for the private vision path (removed 2026-12-21):
    its contexts' window and count, and its member of the first-request
    figure (a key inside a map: the section names the map), one line each,
    with the batched equivalent. No migration: the config is refused."""
    equivalent = C.REMOVED_VISION_KEYS[(section, key)]
    where = f"{section}.{key}"
    if "." in section:
        top, inner = section.split(".", 1)
        raw = _raw(**{top: {inner: {key: {0: 1}}}})
    else:
        raw = _raw(**{section: {key: 1}})
    expected = C.removed_key_message(where, equivalent, "vision")
    with pytest.raises(ValidationError) as err:
        Config(**raw)
    assert expected in str(err.value)
    assert "went with the private vision path on 2026-12-21" in expected
    assert f"the batched vision equivalent is {equivalent}" in expected


@pytest.mark.parametrize("value", [True, False])
def test_vision_batched_is_refused_naming_the_projector(value):
    """vision_batched went with the private path (2026-12-21): its one useful
    value was true, and the projector says it. Either value is refused by
    name, pointing at mmproj_path; nothing is migrated."""
    with pytest.raises(ValidationError) as err:
        Config(**_raw(model={"vision_batched": value}))
    assert (
        "model.vision_batched went with the private vision path on 2026-12-21; "
        "the batched vision equivalent is model.mmproj_path"
    ) in str(err.value)


def test_a_batched_first_request_figure_is_no_removed_key():
    """The figure's surviving member loads; only the private one is refused."""
    raw = _raw(
        model={
            "mmproj_path": "/p.gguf",
            "vision_first_request_bytes": {"batched": {0: 1}},
        }
    )
    assert C.removed_refusals(raw) == []
    assert Config(**raw).model.vision_paths == ("batched",)


def test_the_archive_holds_a_record_refused_for_the_fork():
    """archive/mimo-v2.6-flash states ctx_checkpoints: 0 (a batched record):
    the fork's refusal, not a pool one, and not a load."""
    path = C.CONFIGS_DIR / "archive" / "mimo-v2.6-flash" / "mimo-v2.6-flash.yaml"
    with pytest.raises(ValueError, match=_FORK_REFUSAL):
        _load(path)


def test_every_config_a_name_reaches_has_its_familys_format():
    """A format family is retired by deleting its yaml (deepseek4, 2026-12-14)
    and archiving its configs. The loader lets a family with no format through
    (the boot names it: "No format schema for family ..."), so a config left
    behind would read as servable until a boot. archive/ never resolves by name,
    and its records may keep a retired family."""
    families = set(available_families())
    orphans = []
    for path in _model_configs():
        if _archived(path):
            continue
        raw, _base, _ovr = C._resolve_raw_config(
            path, logging.getLogger("test"), root=C.CONFIGS_DIR
        )
        if "provider" in raw:
            continue
        if raw["model"]["family"] not in families:
            orphans.append(
                f"{path.relative_to(C.CONFIGS_DIR)}: {raw['model']['family']}"
            )
    assert not orphans, orphans


def test_documentation_keys_are_not_configuration():
    raw = _raw(
        tier={"status": "provisional", "stars": 3},
        notes="why this config exists",
        results={"arm": "passed"},
        probe_verified_cache={"n_ctx": 4096},
    )
    assert Config(**raw).model.name == "t"
    assert C._build_config(raw).model.name == "t"


def test_a_raw_dict_that_skipped_the_loader_is_refused():
    """The loader consumes `extends:`; a dict that still carries it would
    validate without its parent's settings, so it is refused rather than
    served."""
    with pytest.raises(ValidationError, match="extends"):
        Config(**_raw(extends="base-model"))


def test_free_form_maps_stay_open():
    """Maps are values, not sections: their keys are the user's."""
    c = Config(
        **_raw(
            generation={"logit_bias": {19: -100.0, "25": -50.0}},
            personas={
                "any-name": {
                    "persona_file": "./p.md",
                    "tokens_bin": "./data/p.tokens.bin",
                }
            },
        )
    )
    assert set(c.personas) == {"any-name"}
    m = _model(ouro_env={"LLAMA_MOE_STREAM_ANYTHING": "1", "GGML_X": "y"})
    assert m.ouro_env["GGML_X"] == "y"


def test_remote_entries_refuse_unknown_keys_and_drop_documentation():
    base = {"provider": "claude_cli", "model": "claude-x"}
    assert RemoteModelConfig(**base, tier={"stars": 2}, notes="n").model == "claude-x"
    with pytest.raises(ValidationError, match="temprature_default"):
        RemoteModelConfig(**base, temprature_default=0.3)


# ── A remote entry's default_effort (A7; moved from model_registry.BossConfig)


def test_remote_default_effort_is_a_strict_int():
    base = {"provider": "claude_cli", "model": "claude-x"}
    assert RemoteModelConfig(**base).default_effort is None
    assert RemoteModelConfig(**base, default_effort=0).default_effort == 0
    assert RemoteModelConfig(**base, default_effort=90).default_effort == 90
    for bad in (-1, 101, "50", "medium", True, 7.5):
        with pytest.raises(ValidationError, match="default_effort"):
            RemoteModelConfig(**base, default_effort=bad)


def test_remote_default_effort_is_taken_on_openai_compat():
    """openai_compat sends the effort as `reasoning_effort` (operator 2026-12-04),
    so default_effort is no longer refused there; its levels' rules
    (reasoning_efforts) are pinned in test_boss_effort.py."""
    base = {"provider": "openai_compat", "model": "m", "base_url": "http://h/v1"}
    assert RemoteModelConfig(**base).default_effort is None
    assert RemoteModelConfig(**base, default_effort=50).default_effort == 50
    with pytest.raises(ValidationError, match="default_effort"):
        RemoteModelConfig(**base, default_effort="50")


def test_the_deprecated_remote_effort_name_still_loads():
    """`effort: <name>` is DEPRECATED but still read (native_effort, through
    LEGACY_NAMES with a warning), so an old entry keeps loading."""
    m = RemoteModelConfig(provider="claude_cli", model="claude-x", effort="high")
    assert (m.effort, m.default_effort) == ("high", None)


def test_the_registry_validates_boss_entries_with_the_effort_field():
    """remote_config (the registry's door) carries default_effort through
    the extends chain: boss-sonnet-reader extends boss-sonnet."""
    import core.model_registry as reg

    reader = reg.remote_config("boss-sonnet-reader")
    assert reader is not None and isinstance(reader, RemoteModelConfig)
    assert isinstance(reader.default_effort, int)


@pytest.mark.parametrize("family", available_families())
def test_every_format_yaml_is_strict_clean(family):
    raw = yaml.safe_load((_FORMATS_DIR / f"{family}.yaml").read_text())
    FormatSchema.model_validate(raw)


def _family_raw(family: str) -> dict:
    return yaml.safe_load((_FORMATS_DIR / f"{family}.yaml").read_text())


_THINKING_FAMILIES = [
    f for f in available_families() if _family_raw(f)["thinking"]["style"] != "none"
]


@pytest.mark.parametrize("family", _THINKING_FAMILIES)
def test_a_family_that_can_reason_states_its_history_verdict(family):
    """thinking.history (2026-12-14): what the family's template does with an
    earlier turn's reasoning has no default; a yaml without it is refused,
    naming the field and the family."""
    raw = _family_raw(family)
    del raw["thinking"]["history"]
    with pytest.raises(ValidationError, match=rf"{family}: thinking\.history is"):
        FormatSchema.model_validate(raw)


@pytest.mark.parametrize(
    "family",
    [
        f
        for f in _THINKING_FAMILIES
        if _family_raw(f)["thinking"]["style"] == "inline_tags"
    ],
)
def test_an_inline_tag_family_states_its_empty_form(family):
    raw = _family_raw(family)
    del raw["thinking"]["history_empty"]
    with pytest.raises(ValidationError, match=r"thinking\.history_empty is required"):
        FormatSchema.model_validate(raw)


@pytest.mark.parametrize("family", ["harmony", "muse-glimmer", "inkling"])
def test_a_channel_family_refuses_an_empty_form(family):
    """A channel family's earlier answer opens with its answer channel's
    header: there is no text between header and answer to state."""
    raw = _family_raw(family)
    raw["thinking"]["history_empty"] = ""
    with pytest.raises(ValidationError, match=r"history_empty is for inline_tags"):
        FormatSchema.model_validate(raw)


@pytest.mark.parametrize("key", ["history", "history_empty"])
def test_a_family_with_no_thinking_channel_refuses_a_verdict(key):
    raw = _family_raw("paddleocr")
    raw["thinking"][key] = "drop" if key == "history" else ""
    with pytest.raises(ValidationError, match=rf"paddleocr: thinking\.{key} stated"):
        FormatSchema.model_validate(raw)


@pytest.mark.parametrize("old", ["history_always_think", "history_close_only"])
def test_the_flags_the_verdict_replaced_are_unknown_keys(old):
    """No reader for the old spelling (2026-12-14): a stale yaml fails as an
    unknown key."""
    raw = _family_raw("mimo2")
    raw["thinking"][old] = True
    with pytest.raises(ValidationError, match=old):
        FormatSchema.model_validate(raw)


@pytest.mark.parametrize(
    "where",
    [
        (),
        ("tokens",),
        ("thinking",),
        ("system_block",),
        ("traits",),
        ("turn_transition",),
        ("effort",),
    ],
    ids=lambda w: ".".join(w) or "top",
)
def test_a_format_yaml_refuses_an_unknown_key(where):
    raw = yaml.safe_load((_FORMATS_DIR / "qwen.yaml").read_text())
    node = raw
    for part in where:
        node = node.setdefault(part, {})
    node["open_tagg"] = "<think>"
    with pytest.raises(ValidationError, match="open_tagg"):
        FormatSchema.model_validate(raw)


# ── #33: an effort_points override inside the family's range ───────────


def test_effort_points_inside_the_familys_range_are_refused_at_load():
    """deepseek41's native range is 1-100: a point at 50 could never be
    served (the range renders 50 natively). Refused by ModelConfig, so a
    config load fails — not the boot's head build."""
    pts = [
        {"at": 0, "think": False, "line": ""},
        {"at": 50, "think": True, "line": "half"},
    ]
    with pytest.raises(ValidationError, match=r"\[50\] lie inside") as err:
        _model(family="deepseek41", effort_points=pts)
    assert "[1, 100]" in str(err.value)
    with pytest.raises(ValidationError, match="inside"):
        Config(**_raw(model={"family": "deepseek41", "effort_points": pts}))


def test_effort_points_outside_the_range_or_without_one_load():
    m = _model(
        family="deepseek41", effort_points=[{"at": 0, "think": False, "line": "X"}]
    )
    assert [p.at for p in m.effort_points] == [0]
    # a family with no range takes any points
    h = _model(
        family="harmony",
        effort_points=[
            {"at": 0, "think": True, "line": "low"},
            {"at": 50, "think": True, "line": "high"},
        ],
    )
    assert [p.at for p in h.effort_points] == [0, 50]


def test_the_load_check_matches_the_boot_check():
    """The boot's head build (effective_spec) refuses the same override."""
    from formats.effort import effective_spec
    from formats.registry import load_schema
    from types import SimpleNamespace

    pts = [{"at": 30, "think": True, "line": "x"}]
    with pytest.raises(Exception, match="inside effort.range"):
        effective_spec(load_schema("deepseek41"), SimpleNamespace(effort_points=pts))
    with pytest.raises(ValidationError, match="inside"):
        _model(family="deepseek41", effort_points=pts)


# ── D4: policy "on" is set in the config ───────────────────────────────


def test_policy_on_refuses_a_default_effort_that_does_not_think():
    """qwen: 0 off / 100 on. "on" at 0 would serve the closed block to every
    request — the config says two things; refuse it."""
    with pytest.raises(ValidationError, match="does not") as err:
        _model(family="qwen", thinking="on", default_effort=0)
    assert "default_effort 0" in str(err.value)
    # 30 resolves to the nearest point, 0 — still not thinking
    with pytest.raises(ValidationError, match="does not"):
        _model(family="qwen", thinking="on", default_effort=30)
    # deepseek41's 0 is chat mode (outside the 1-100 range)
    with pytest.raises(ValidationError, match="does not"):
        _model(family="deepseek41", thinking="on", default_effort=0)
    # the legacy bool spelling is the same policy
    with pytest.raises(ValidationError, match="does not"):
        Config(**_raw(model={"family": "qwen", "thinking": True, "default_effort": 0}))


def test_policy_on_accepts_a_thinking_point_and_back_compat_unset():
    assert (
        _model(family="qwen", thinking="on", default_effort=100).default_effort == 100
    )
    assert (
        _model(family="qwen", thinking="on", default_effort=50).thinking == "on"
    )  # tie -> 100
    assert (
        _model(family="deepseek41", thinking="on", default_effort=37).thinking == "on"
    )
    assert _model(family="harmony", thinking="on", default_effort=10).thinking == "on"
    # unset: the family's top point, which thinks
    assert _model(family="qwen", thinking="on").default_effort is None


def test_policy_on_check_sees_the_thinking_mode_alias_and_the_override():
    """The check runs after the deprecated alias fills default_effort, and
    against the config's own effort_points."""
    with pytest.raises(ValidationError, match="does not"):
        _model(family="qwen", thinking="on", thinking_mode="none")
    with pytest.raises(ValidationError, match="does not"):
        _model(
            family="harmony",
            thinking="on",
            effort_points=[
                {"at": 0, "think": False, "line": "low"},
                {"at": 100, "think": True, "line": "high"},
            ],
            default_effort=0,
        )


def test_policy_on_check_stands_down_where_it_cannot_apply():
    # an unavailable model is forced "off" first: no "on" point to check
    m = _model(family="qwen", thinking="on", thinking_available=False, default_effort=0)
    assert m.thinking == "off"
    # a family with no format yaml is the boot's error to name
    assert _model(family="no-such-family", thinking="on", default_effort=0)
    # policy off / per_request keep any default
    assert _model(family="qwen", thinking="off", default_effort=0).default_effort == 0
    assert _model(family="qwen", default_effort=0).default_effort == 0


def _policy_on_configs():
    out = []
    for path in _model_configs():
        if _archived(path):
            continue  # records: refused or loaded by the sweep above
        raw, _b, _o = C._resolve_raw_config(
            path, logging.getLogger("test"), root=C.CONFIGS_DIR
        )
        if "provider" in raw or "model" not in raw:
            continue
        if C._build_config(raw).model.thinking == "on":
            out.append((path, raw))
    return out


@pytest.mark.parametrize(
    "path,raw",
    _policy_on_configs(),
    ids=lambda v: (
        str(v.relative_to(C.CONFIGS_DIR)) if hasattr(v, "relative_to") else ""
    ),
)
def test_every_policy_on_config_states_its_point(path, raw):
    """The operator: "on would be best set in the config itself". Unset
    still means the top point (back-compat), but no config in this repo
    leaves its "on" implicit: each states default_effort (2026-12-04 audit:
    100, the top, in every one — what "on" served before)."""
    assert raw["model"].get("default_effort") is not None, path
