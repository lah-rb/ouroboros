"""The catalog rules over every live config (core/catalog_rules.py; operator, 2026-12-20).

The schema refuses a config that is wrong on its own; these rules read the RESOLVED catalog for what spans
files or comes from the new-model guide:

  * R1, the output default is the window: every config states its trained context (model_max_context), states
    no max_tokens_default at or above it, and states one below it only with generation.below_window beside it
    (operator, 2026-12-20: "Windowed default makes the most sense. If more agents running a smaller context is
    desired, that should be set and specified.").
  * R2, stream settings survive a variant: a variant that restates model.ouro_env keeps every knob its
    parent resolves (`extends` replaces the map whole; the first lean configs lost all 19 knobs, 056f8f2f).
  * R4, the streamed-model checklist: the facts reference.yaml S3/S5 states for every moe_stream config.
  * R5, the split-model checklist: what reference.yaml states at model.moe_stream_split for every split config
    that one config's schema cannot see (the base it extends, the placement file, the members' addresses, the
    folder a measurement's mode belongs in). tests/fixtures/mimo-v2.6-pro-split.yaml, the
    example with documentation addresses, takes the served one's place in a copy of the catalog.

  * R6, each config states its own accepted attention error: model.attention_error_accepted never arrives through
    `extends` alone (2026-12-25; the coordinating agent's decision, not the operator's).

  * R7, a head cache holds one head: two live configs on one knowledge.tokens_bin render the same one (the operator
    approved it on 2026-12-31).
  * R8, many sequences are counted and priced: every config states its seats, and a config on the Mac whose cache is
    gathered by sequence fits that machine (the coordinating agent's decision, 2026-12-31, not the operator's).

The live catalog must break none. Each rule is shown catching a config built or mutated to break it, on a
copy of the catalog in a temporary folder (the real loader reads it: `check_catalog(root)`). archive/ is
exempt. `llmvp.py --check-configs` runs the same function.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import sys
from pathlib import Path

import pytest
import yaml

import core.config as C
from core.catalog_rules import (
    PACKED_ITEM,
    RULE_RECORDS,
    SPLIT_CHECKLIST,
    STREAMED_CHECKLIST,
    SWEEP_ITEM,
    WINDOW_RULING,
    Rule,
    check_catalog,
    live_configs,
    main,
)

REFERENCE = C.CONFIGS_DIR / "reference.yaml"


# ── the live catalog ─────────────────────────────────────────────────────────


def test_the_live_catalog_breaks_no_catalog_rule():
    findings = check_catalog()
    assert not findings, "\n" + "\n".join(f.line() for f in findings)


def test_the_live_catalog_is_what_the_strict_test_loads_less_archive():
    """tests/test_config_strict.py loads every yaml under configs/ but the two annotated references (hidden
    paths skipped); archive/ is exempt here. The catalog rules read the same set less archive/.
    """
    root = C.CONFIGS_DIR
    strict = [
        p
        for p in sorted(root.rglob("*.yaml"))
        if not any(part.startswith(".") for part in p.relative_to(root).parts)
        and p.stem not in ("reference", "boss_reference")
        and (root / "archive") not in p.parents
    ]
    assert live_configs() == strict
    assert any(C.config_chain(p)[1:] for p in strict), "no variant to read R2 on"
    assert any((root / "boss") in p.parents for p in strict)


def test_live_configs_skips_archive_the_references_and_hidden_paths(tmp_path):
    for rel in (
        "a.yaml",
        "fam/fam.yaml",
        "fam/fam-v.yaml",
        "boss/b.yaml",
        "experiments/e.yaml",
        "experiments/fam/fam-e.yaml",
        "archive/old.yaml",
        "archive/fam/fam-old.yaml",
        "reference.yaml",
        "boss/boss_reference.yaml",
        ".hidden/h.yaml",
        "fam/.scratch/s.yaml",
    ):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("{}\n")
    got = {p.relative_to(tmp_path).as_posix() for p in live_configs(tmp_path)}
    assert got == {
        "a.yaml",
        "fam/fam.yaml",
        "fam/fam-v.yaml",
        "boss/b.yaml",
        "experiments/e.yaml",
        "experiments/fam/fam-e.yaml",
    }


# ── building catalogs to break ───────────────────────────────────────────────


def _local(name: str, **sections) -> dict:
    """A minimal valid local config (test_config_strict's shape), sections merged over it."""
    raw = {
        "cache_strategy": "batched",
        "model": {
            "name": name,
            "family": "chatml",
            "path": f"/nonexistent/{name}.gguf",
            "n_ctx": 4096,
            "model_max_context": 8192,
            "n_gpu_layers": -1,
            "seed": -1,
            "verbose": False,
            "swa_full": True,
        },
        "prompt": {},
        "generation": {"temperature_default": 0.7},
        "knowledge": {"tokens_bin": f"./data/{name}.tokens.bin", "token_limit": 1024},
        "resources": {"cpu_threads": 2, "max_concurrent_requests": 1},
    }
    for key, val in sections.items():
        if isinstance(val, dict) and isinstance(raw.get(key), dict):
            raw[key] = {**raw[key], **val}
        else:
            raw[key] = val
    return raw


def _write(root: Path, rel: str, data: dict) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def _copy_live(tmp_path: Path, *folders: str) -> Path:
    """A catalog of live family folders, copied as they are."""
    root = tmp_path / "configs"
    for folder in folders:
        shutil.copytree(C.CONFIGS_DIR / folder, root / folder)
    return root


def _edit(path: Path, change) -> None:
    data = yaml.safe_load(path.read_text())
    change(data)
    path.write_text(yaml.safe_dump(data, sort_keys=False))


def _found(findings) -> set:
    return {(f.rule, f.config, f.item, f.keys) for f in findings}


# ── R1: the output default is the window ─────────────────────────────────────

#: an allowance as R1 wants it beside a value below the window
ALLOW = {"protects": "a shared pool", "costs": "answers past the value"}


def _r1(findings) -> set:
    return {(f.config, f.item) for f in findings if f.rule is Rule.R1}


#: what each kind of R1 finding says, by a phrase only its message has
R1_SAYS = {
    "equal": "the window: unstated, it is the window",
    "above": "above the window",
    "unexplained": "with no generation.below_window",
    "stale": "no max_tokens_default below the window to allow",
    "apart": "the reason sits beside its value",
    "untrained": "states no model.model_max_context",
}


def _r1_said(findings) -> set:
    """(config, kind) for each R1 finding, the kind read from its message."""
    out = set()
    for f in findings:
        if f.rule is Rule.R1:
            kinds = [k for k, phrase in R1_SAYS.items() if phrase in f.message]
            assert len(kinds) == 1, f.message
            out.add((f.config, kinds[0]))
    return out


def test_r1_holds_the_output_default_to_the_window(tmp_path):
    """The window is model_max_context (8192 in _local; n_ctx 4096 is the per-stream ceiling). Unstated is
    clean; at or above it says nothing; below it needs its allowance, even between n_ctx and the window; an
    allowance with nothing below the window to allow is stale."""
    cases = {
        "unstated.yaml": {},
        "equal.yaml": {"max_tokens_default": 8192},
        "above.yaml": {"max_tokens_default": 65536},
        "at-n-ctx.yaml": {"max_tokens_default": 4096},
        "allowed.yaml": {"max_tokens_default": 2048, "below_window": ALLOW},
        "allowed-past-n-ctx.yaml": {"max_tokens_default": 6144, "below_window": ALLOW},
        "stale.yaml": {"below_window": ALLOW},
        "stale-equal.yaml": {"max_tokens_default": 8192, "below_window": ALLOW},
    }
    for rel, generation in cases.items():
        _write(tmp_path, rel, _local(Path(rel).stem, generation=generation))
    assert _r1_said(check_catalog(tmp_path)) == {
        ("equal.yaml", "equal"),
        ("above.yaml", "above"),
        # n_ctx is the per-stream ceiling, not the window the default follows
        ("at-n-ctx.yaml", "unexplained"),
        ("stale.yaml", "stale"),
        ("stale-equal.yaml", "equal"),
        ("stale-equal.yaml", "stale"),
    }


def test_r1_catches_a_config_that_states_no_trained_window(tmp_path):
    """Without model_max_context the window falls back to n_ctx, and R1 says so; the value checks then read
    that window."""
    raw = _local("bare")
    del raw["model"]["model_max_context"]
    _write(tmp_path, "bare.yaml", raw)
    raw = _local("bare-equal", generation={"max_tokens_default": 4096})
    del raw["model"]["model_max_context"]
    _write(tmp_path, "bare-equal.yaml", raw)
    findings = check_catalog(tmp_path)
    assert _r1_said(findings) == {
        ("bare.yaml", "untrained"),
        ("bare-equal.yaml", "untrained"),
        ("bare-equal.yaml", "equal"),
    }
    assert all(
        "llmvp.py --gguf-geometry" in f.message
        for f in findings
        if f.item == "model_max_context"
    )


def test_r1_holds_the_reason_beside_its_value(tmp_path):
    """A variant that inherits value and allowance together is clean; one that restates the value restates
    why; one that takes the value back (null) takes the allowance back too; a variant may restate both.
    """
    _write(
        tmp_path,
        "fam/fam.yaml",
        _local("fam", generation={"max_tokens_default": 2048, "below_window": ALLOW}),
    )

    def variant(name, generation=None):
        data = {"extends": "fam", "model": {"name": name}}
        if generation is not None:
            data["generation"] = generation
        _write(tmp_path, f"fam/{name}.yaml", data)

    variant("fam-inherits")
    variant("fam-restates-value", {"max_tokens_default": 1024})
    variant("fam-restates-both", {"max_tokens_default": 1024, "below_window": ALLOW})
    variant("fam-restates-reason", {"below_window": {**ALLOW, "costs": "more"}})
    variant("fam-resets-value", {"max_tokens_default": None})
    variant("fam-resets-both", {"max_tokens_default": None, "below_window": None})
    assert _r1_said(check_catalog(tmp_path)) == {
        ("fam/fam-restates-value.yaml", "apart"),
        ("fam/fam-restates-reason.yaml", "apart"),
        ("fam/fam-resets-value.yaml", "stale"),
    }


def test_r1_gives_experiments_no_exemption(tmp_path):
    """The operator, 2026-12-20: "Good practice going forward states a reason." The folder is not an
    allowance."""
    _write(
        tmp_path,
        "experiments/exp.yaml",
        _local("exp", generation={"max_tokens_default": 2048}),
    )
    assert _r1_said(check_catalog(tmp_path)) == {
        ("experiments/exp.yaml", "unexplained")
    }


def test_r1_catches_the_record_a_swarm_choke_with_no_reason(tmp_path):
    """The swarm configs held their workers to 32,768 in the server's default, which also capped the mission's
    own unbudgeted turns; the choke is the flow's worker_max_tokens now. Put back without its allowance, R1
    names it; the live family is clean."""
    root = _copy_live(tmp_path, "muse-glimmer-30b")
    swarm = "muse-glimmer-30b/muse-glimmer-30b-swarm.yaml"
    assert _r1(check_catalog(root)) == set()
    _edit(root / swarm, _set("generation", "max_tokens_default", value=32768))
    findings = [f for f in check_catalog(root) if f.rule is Rule.R1]
    assert _r1(findings) == {(swarm, "max_tokens_default")}
    assert "below the window 131072" in findings[0].message


def test_r1_reads_the_live_allowances_whole(tmp_path):
    """paddle-ocr-vl states 4,096 with its allowance; the batched experiment inherits both (the
    reason sits in the file that states the value). Dropping the allowance flags every config of the chain.
    """
    root = _copy_live(tmp_path, "paddle-ocr-vl")
    shutil.copytree(
        C.CONFIGS_DIR / "experiments/paddle-ocr-vl", root / "experiments/paddle-ocr-vl"
    )
    assert _r1(check_catalog(root)) == set()
    _edit(
        root / "paddle-ocr-vl/paddle-ocr-vl.yaml", _drop("generation", "below_window")
    )
    assert {c for c, _ in _r1(check_catalog(root))} == {
        "paddle-ocr-vl/paddle-ocr-vl.yaml",
        "paddle-ocr-vl/paddle-ocr-vl-3060.yaml",
        "paddle-ocr-vl/paddle-ocr-vl-mac.yaml",
        "experiments/paddle-ocr-vl/paddle-ocr-batched.yaml",
    }


# ── R2: stream settings survive a variant ────────────────────────────────────


def test_r2_catches_a_variant_that_restates_ouro_env_and_drops_a_knob(tmp_path):
    """Exactly the variants that restate the map and lose a knob their PARENT resolves are flagged. A
    variant that inherits the map, keeps every knob, or restates another replaced map (the laguna case:
    logit_bias drops a ban on purpose) is not; neither is a base, nor anything R4 reads on a model that is
    not streamed."""
    env = {"LLAMA_A": "1", "LLAMA_B": "2"}
    fam = "fam"
    _write(
        tmp_path,
        "fam/fam.yaml",
        _local(
            fam,
            model={"ouro_env": env},
            generation={"logit_bias": {25: -100.0, 19: -100.0}},
        ),
    )

    def variant(rel, **model):
        data = {"extends": fam, "model": {"name": Path(rel).stem, **model}}
        _write(tmp_path, rel, data)

    variant("fam/fam-inherits.yaml")
    variant(
        "fam/fam-keeps.yaml", ouro_env={"LLAMA_A": "9", "LLAMA_B": "2", "LLAMA_C": "3"}
    )
    variant("fam/fam-drops.yaml", ouro_env={"LLAMA_A": "1"})
    variant("fam/fam-empty.yaml", ouro_env={})
    variant("fam/fam-mid.yaml", ouro_env={**env, "LLAMA_C": "3"})
    _write(
        tmp_path,
        "fam/fam-leaf.yaml",
        {"extends": "fam-mid", "model": {"name": "fam-leaf", "ouro_env": env}},
    )
    _write(
        tmp_path,
        "fam/fam-bias.yaml",
        {"extends": fam, "generation": {"logit_bias": {25: -100.0}}},
    )
    assert _found(check_catalog(tmp_path)) == {
        (Rule.R2, "fam/fam-drops.yaml", "model.ouro_env", ("LLAMA_B",)),
        (Rule.R2, "fam/fam-empty.yaml", "model.ouro_env", ("LLAMA_A", "LLAMA_B")),
        (Rule.R2, "fam/fam-leaf.yaml", "model.ouro_env", ("LLAMA_C",)),
    }


def test_r2_catches_the_record_a_lean_that_restates_ouro_env(tmp_path):
    """The failure on record: a lean variant of MiMo-V2.6-Pro writing an ouro_env entry of its own (the
    first lean configs, before model.moe_stream_lean existed) loses every knob of the base. R2 names all 19;
    R4 sees the one it checks on every streamed config, the RAM cache the preflight counts.
    """
    root = _copy_live(tmp_path, "mimo-v2.6-pro")
    lean1 = "mimo-v2.6-pro/mimo-v2.6-pro-lean1.yaml"
    base_env = yaml.safe_load((root / PRO).read_text())["model"]["ouro_env"]
    _edit(
        root / lean1,
        lambda d: d["model"].update(ouro_env={"LLAMA_MOE_STREAM_ROUTE_LEAN": "1"}),
    )
    findings = check_catalog(root)
    assert len(base_env) == 19
    assert _found(f for f in findings if f.rule is Rule.R2) == {
        (Rule.R2, lean1, "model.ouro_env", tuple(sorted(base_env)))
    }
    assert {(f.rule, f.config, f.item) for f in findings if f.rule is Rule.R4} == {
        (Rule.R4, lean1, "ram_cache"),
        (Rule.R4, lean1, "waves"),
    }


# ── R4: the streamed-model checklist ─────────────────────────────────────────

#: MiMo-V2.6-Pro's box configs: the base and the two leans that inherit from it (the Mac configs in the same
#: folder are a chain of their own; the split variant is R5's, and refuses some of the bases these tests break).
PRO = "mimo-v2.6-pro/mimo-v2.6-pro.yaml"
PRO_CHAIN = {
    PRO,
    "mimo-v2.6-pro/mimo-v2.6-pro-lean05.yaml",
    "mimo-v2.6-pro/mimo-v2.6-pro-lean1.yaml",
}
#: configs that extend the base but state their own bundle, slots and window (the rig alone for the replays of
#: 2026-12-24/25: the 4-bit always-on part, which also states its weights, and the published part at a longer
#: window): a base broken in one of those items does not break them, so they are not of the chain these tests count
PRO_OWN = (
    "mimo-v2.6-pro/mimo-v2.6-pro-iq4xs-lean1-196k.yaml",
    "mimo-v2.6-pro/mimo-v2.6-pro-lean1-164k.yaml",
)


def _unlink(root, *configs) -> None:
    for config in configs:
        (root / config).unlink()


def _pro_family(tmp_path) -> Path:
    """A copy of the live family without its split variants and PRO_OWN: PRO_CHAIN and the Mac's configs."""
    root = _copy_live(tmp_path, "mimo-v2.6-pro")
    _unlink(root, SPLIT, *SPLIT_VARIANTS, *PRO_OWN)
    return root


def _drop(*path):
    def change(data):
        block = data
        for key in path[:-1]:
            block = block[key]
        del block[path[-1]]

    return change


def _set(*path, value):
    def change(data):
        block = data
        for key in path[:-1]:
            block = block[key]
        block[path[-1]] = value

    return change


R4_MUTANTS = [
    ("ouro_bundle", _drop("model", "ouro_bundle")),
    ("moe_stream_slots", _drop("model", "moe_stream_slots")),
    ("moe_stream_io_threads", _set("model", "moe_stream_io_threads", value=16)),
    ("flash_attn_type", _set("model", "flash_attn_type", value="auto")),
    ("n_batch", _set("model", "n_batch", value=2048)),
    ("waves", _drop("model", "ouro_env", "LLAMA_MOE_STREAM_SKIP_WAVES")),
    ("waves", _set("model", "ouro_env", "LLAMA_MOE_STREAM_WAVE_SUMK", value="0")),
    ("waves", _drop("model", "ouro_env", "LLAMA_MOE_STREAM_WAVE_DEFER")),
    ("ram_cache", _drop("model", "ouro_env", "LLAMA_MOE_STREAM_RAM_CACHE_GB")),
    ("swa_full_stated", _drop("model", "swa_full")),
    ("windowed_swa_full", _set("model", "swa_full", value=True)),
    ("flow_kv_cache", _set("model", "flow_kv_cache", value=True)),
    ("max_concurrent_requests", _set("resources", "max_concurrent_requests", value=4)),
    ("max_concurrent_requests", _drop("resources", "max_concurrent_requests")),
    ("backend_timeout", _set("app", "backend_timeout", value=1799)),
]


def test_the_copied_streamed_family_is_clean(tmp_path):
    assert check_catalog(_copy_live(tmp_path, "mimo-v2.6-pro")) == []


def test_every_checklist_item_has_a_mutant():
    assert {key for key, _ in R4_MUTANTS} == {i.key for i in STREAMED_CHECKLIST}


@pytest.mark.parametrize(
    "item, change", R4_MUTANTS, ids=[f"{k}-{n}" for n, (k, _) in enumerate(R4_MUTANTS)]
)
def test_r4_catches_a_streamed_base_that_breaks_one_item(tmp_path, item, change):
    """MiMo-V2.6-Pro's base, mutated to break one checklist item: that item, and only it, is flagged on the
    base and on the two leans that inherit it."""
    root = _pro_family(tmp_path)
    _edit(root / PRO, change)
    findings = check_catalog(root)
    assert {(f.rule, f.item) for f in findings} == {(Rule.R4, item)}
    assert {f.config for f in findings} == PRO_CHAIN


def test_r4_holds_the_timeout_floor_inclusive(tmp_path):
    root = _copy_live(tmp_path, "mimo-v2.6-pro")
    _edit(root / PRO, _set("app", "backend_timeout", value=1800))
    assert check_catalog(root) == []


def test_r4_catches_two_models_naming_one_pack(tmp_path):
    """A config started as a copy of MiMo-V2.6-Pro's that keeps its pack: v2.6-Flash naming Pro's pack. The
    rule cannot tell which is wrong, so both models' configs are flagged; the leans that share their base's
    weights and pack are not a finding on their own (the clean copy above)."""
    root = _copy_live(tmp_path, "mimo-v2.6-pro", "mimo-v2.6-flash")
    _unlink(root, SPLIT, *SPLIT_VARIANTS, *PRO_OWN)  # as _pro_family
    pro_pack = yaml.safe_load((root / PRO).read_text())["model"]["ouro_env"][
        "LLAMA_MOE_STREAM_PACKED"
    ]
    _edit(
        root / "mimo-v2.6-flash/mimo-v2.6-flash.yaml",
        lambda d: d["model"]["ouro_env"].update(LLAMA_MOE_STREAM_PACKED=pro_pack),
    )
    findings = check_catalog(root)
    assert {(f.rule, f.item) for f in findings} == {(Rule.R4, PACKED_ITEM.key)}
    assert {f.config for f in findings} == PRO_CHAIN | {
        "mimo-v2.6-flash/mimo-v2.6-flash.yaml",
        "mimo-v2.6-flash/mimo-v2.6-flash-lean1.yaml",
    }


# ── R5: the split-model checklist ────────────────────────────────────────────

SPLIT_FIXTURE = (
    Path(__file__).resolve().parent / "fixtures" / "mimo-v2.6-pro-split.yaml"
)
SPLIT = "mimo-v2.6-pro/mimo-v2.6-pro-split.yaml"
#: the live split's variants: they extend SPLIT, so what breaks SPLIT would be flagged on them too
SPLIT_VARIANTS = (
    "mimo-v2.6-pro/mimo-v2.6-pro-split-fixed.yaml",
    "mimo-v2.6-pro/mimo-v2.6-pro-split-lean05.yaml",
    "mimo-v2.6-pro/mimo-v2.6-pro-split-iq4xs-lean05.yaml",
    "mimo-v2.6-pro/mimo-v2.6-pro-split-iq4xs-lean1.yaml",
    "mimo-v2.6-pro/mimo-v2.6-pro-split-lean1.yaml",
    "mimo-v2.6-pro/mimo-v2.6-pro-split-iq4xs-lean1-196k.yaml",
    "mimo-v2.6-pro/mimo-v2.6-pro-split-tiers.yaml",
    "mimo-v2.6-pro/mimo-v2.6-pro-split-lean1-164k.yaml",
)
#: the example's placement file, relative to the LLMVP directory (core.config.BASE_DIR): both machines' checkouts
#: hold it there. The tests point BASE_DIR at a temporary folder.
PLACEMENT = "split_placements/mimo-v2.6-pro-rl.b17072674360.96g.json"


#: a table that serves the example's member: layer 3, of which it holds nothing, needs no list
FOLLOW = {"misses": {"1": [0.5, 0, 1, 2], "2": [0, 0, 0.25, 0]}}


def _placement(mode="activations", members=1, **keys) -> str:
    """A placement file as R5 reads it: its mode, one entry a member and the follow table
    (dev/moe_stream/split/placement.py writes the rest, which the boot's handshake compares). A key given as None
    is left out."""
    layers = {"1": [0, 2], "2": [3], "3": []}
    doc = {
        "format": "moe-split-placement/1",
        "mode": mode,
        "model": {"n_expert": 4},
        "members": [{"member": i, "layers": layers} for i in range(members)],
        "follow": FOLLOW,
        **keys,
    }
    return json.dumps({k: v for k, v in doc.items() if v is not None})


def _split_catalog(tmp_path, monkeypatch) -> Path:
    """A copy of MiMo-V2.6-Pro's live family with the example split config beside the base it extends, and its
    placement file in a temporary LLMVP directory."""
    root = _copy_live(tmp_path, "mimo-v2.6-pro")
    _unlink(root, *SPLIT_VARIANTS)
    shutil.copy(SPLIT_FIXTURE, root / SPLIT)
    llmvp = tmp_path / "llmvp"
    monkeypatch.setattr(C, "BASE_DIR", llmvp)
    (llmvp / PLACEMENT).parent.mkdir(parents=True)
    (llmvp / PLACEMENT).write_text(_placement())
    return root


def test_the_example_split_config_beside_its_base_is_clean(tmp_path, monkeypatch):
    """Every rule, not R5 only: the split variant keeps its base's ouro_env (R2) and checklist (R4)."""
    root = _split_catalog(tmp_path, monkeypatch)
    assert check_catalog(root) == []


def _flatten(root, llmvp, monkeypatch):
    """The split config written whole (its chain resolved into one file), extending nothing."""
    raw, _base, _ovr = C._resolve_raw_config(
        root / SPLIT, logging.getLogger("t"), root=root
    )
    _write(root, SPLIT, raw)


def _placement_text(text):
    return lambda root, llmvp, monkeypatch: (llmvp / PLACEMENT).write_text(text)


def _no_placement(root, llmvp, monkeypatch):
    (llmvp / PLACEMENT).unlink()


def _members(*members):
    def change(root, llmvp, monkeypatch):
        _edit(
            root / SPLIT, _set("model", "moe_stream_split_members", value=list(members))
        )

    return change


def _listen(endpoint):
    return lambda root, llmvp, monkeypatch: _edit(
        root / SPLIT, _set("model", C.SPLIT_LISTEN, value=endpoint)
    )


def _weights_outside_experiments(root, llmvp, monkeypatch):
    """weights is declared and not built (the schema refuses it until its loader is); built, R5 holds it to
    configs/experiments/."""
    monkeypatch.setattr(C, "SPLIT_MODES_BUILT", ("activations", "weights"))
    _edit(root / SPLIT, _set("model", "moe_stream_split", value="weights"))
    (llmvp / PLACEMENT).write_text(_placement(mode="weights"))


def _from_a_member_file(root, llmvp, monkeypatch):
    _edit(
        root / SPLIT,
        _set(
            "model",
            "moe_stream_split_member_models",
            value=["/models/mimo.b17072674360.0123456789ab.member.gguf"],
        ),
    )


def _follows(**keys):
    """The set follows, as a split's does unless told not to, on a placement with ``keys`` over the example's."""
    return lambda root, llmvp, monkeypatch: (llmvp / PLACEMENT).write_text(
        _placement(**keys)
    )


R5_MUTANTS = [
    (
        "base",
        _flatten,
        "it extends nothing: a split config is a variant of the streamed base it splits",
    ),
    # the path as stated, then where it resolves: under the LLMVP directory
    (
        "placement",
        _no_placement,
        f"model.moe_stream_split_placement {PLACEMENT} ({{llmvp}}/{PLACEMENT}) does not exist",
    ),
    ("placement", _placement_text("{not json"), "does not parse"),
    (
        "placement",
        _placement_text("[]"),
        "is no placement file: a JSON object with mode and members",
    ),
    (
        "placement",
        _placement_text(_placement(mode="weights")),
        "was made for 'weights'",
    ),
    (
        "placement",
        _placement_text(_placement(members=2)),
        "names 2 member(s), model.moe_stream_split_members 1",
    ),
    (
        "follow",
        _follows(follow=None),
        f"the placement file {PLACEMENT} does not serve it: it has no follow table",
    ),
    (
        "follow",
        _follows(follow={"misses": {"1": [0.5, 0, 1, 2]}}),
        "its follow table has no list for layer(s) 2",
    ),
    (
        "follow",
        _follows(model={"n_expert": 5}),
        "its follow table has 4 numbers for layer 1: the model has 5 experts",
    ),
    (
        "follow",
        _follows(model={}),
        "it does not read as a placement (KeyError: 'n_expert')",
    ),
    (
        "addresses",
        _members("1.1.1.1"),
        "model.moe_stream_split_members names 1.1.1.1, neither private nor link-local",
    ),
    (
        "addresses",
        _listen("1.1.1.1:9900"),
        f"model.{C.SPLIT_LISTEN} names 1.1.1.1, neither private nor link-local",
    ),
    # the shared address space (RFC 6598) is no private network either
    (
        "addresses",
        _members("100.64.0.1"),
        "names 100.64.0.1, neither private nor link-local",
    ),
    (
        "member_file",
        _from_a_member_file,
        f"a member runs from the member file mimo.b17072674360.0123456789ab.member.gguf, and the placement file {PLACEMENT} has no files",
    ),
    (
        "weights_mode",
        _weights_outside_experiments,
        f"model.moe_stream_split is 'weights', a measurement, in {SPLIT}",
    ),
]


def test_every_split_checklist_item_has_a_mutant():
    assert {key for key, _, _ in R5_MUTANTS} == {i.key for i in SPLIT_CHECKLIST}


@pytest.mark.parametrize(
    "item, change, says",
    R5_MUTANTS,
    ids=[f"{k}-{n}" for n, (k, _, _) in enumerate(R5_MUTANTS)],
)
def test_r5_catches_a_split_config_that_breaks_one_item(
    tmp_path, monkeypatch, item, change, says
):
    """The example split config, changed to break one checklist item: that item, and only it, is flagged, on the
    split config alone (its base and the base's leans have no switch)."""
    root = _split_catalog(tmp_path, monkeypatch)
    change(root, tmp_path / "llmvp", monkeypatch)
    findings = check_catalog(root)
    assert [(f.rule, f.config, f.item) for f in findings] == [(Rule.R5, SPLIT, item)]
    assert says.replace("{llmvp}", str(tmp_path / "llmvp")) in findings[0].message
    quote = next(i.quote for i in SPLIT_CHECKLIST if i.key == item)
    assert findings[0].message.endswith(
        f'reference.yaml model.moe_stream_split: "{quote}"'
    )


def test_r5_asks_a_fixed_set_for_no_table(tmp_path, monkeypatch):
    root = _split_catalog(tmp_path, monkeypatch)
    _follows(follow=None)(root, tmp_path / "llmvp", monkeypatch)
    _edit(root / SPLIT, _set("model", "moe_stream_split_follow", value=False))
    assert check_catalog(root) == []


def test_r5_takes_a_member_file_whose_placement_says_what_it_holds(
    tmp_path, monkeypatch
):
    root = _split_catalog(tmp_path, monkeypatch)
    _from_a_member_file(root, tmp_path / "llmvp", monkeypatch)
    (tmp_path / "llmvp" / PLACEMENT).write_text(
        _placement(files=[{"member": 0, "layers": {"3": [1]}}])
    )
    assert check_catalog(root) == []


def test_r5_leaves_an_unread_placement_to_its_own_item(tmp_path, monkeypatch):
    root = _split_catalog(tmp_path, monkeypatch)
    _no_placement(root, tmp_path / "llmvp", monkeypatch)
    assert [f.item for f in check_catalog(root)] == ["placement"]


def test_r5_catches_the_switch_put_in_the_base(tmp_path, monkeypatch):
    """The split's fields moved into the streamed base: then nothing in any chain is the base without the switch
    (the switch-off gate and the exact reference have no config), and every config of the chain is flagged.
    """
    root = _split_catalog(tmp_path, monkeypatch)
    fields = yaml.safe_load((root / SPLIT).read_text())["model"]
    split_keys = [k for k in fields if k.startswith("moe_stream_split")]
    _edit(root / PRO, lambda d: d["model"].update({k: fields[k] for k in split_keys}))
    _edit(root / SPLIT, lambda d: [d["model"].pop(k) for k in split_keys])
    findings = check_catalog(root)
    assert {(f.rule, f.item) for f in findings} == {(Rule.R5, "base")}
    # PRO_OWN extends the base too, so it inherits the switch with everything else of the chain
    assert {f.config for f in findings} == PRO_CHAIN | {SPLIT} | set(PRO_OWN)


def test_r5_catches_a_split_over_a_base_that_is_not_streamed(tmp_path):
    """The base is what the switch-off gate (a stream gate) and the exact reference run on: a variant that turns
    streaming on together with the switch has no such base."""
    _write(tmp_path, "fam/fam.yaml", _local("fam"))
    _write(
        tmp_path,
        "fam/fam-split.yaml",
        {
            "extends": "fam",
            "cache_strategy": "windowed_batched",
            "model": {
                "name": "fam-split",
                "swa_full": False,
                "ouro_bundle": "moe-stream-ds41",
                "moe_stream": True,
                "moe_stream_split": "activations",
                C.SPLIT_LISTEN: "192.0.2.10:9900",
                "moe_stream_split_members": ["192.0.2.20"],
                "moe_stream_split_member_models": ["/models/fam.gguf"],
                "moe_stream_split_placement": str(tmp_path / "placement.json"),
            },
            "resources": {"max_concurrent_requests": 1},
        },
    )
    (tmp_path / "placement.json").write_text(_placement())
    findings = [f for f in check_catalog(tmp_path) if f.rule is Rule.R5]
    assert [(f.config, f.item) for f in findings] == [("fam/fam-split.yaml", "base")]
    assert (
        "nothing it extends (fam) resolves as a streamed model without"
        in findings[0].message
    )


@pytest.mark.parametrize("member", ["169.254.10.2", "fe80::2", "2001:db8::20"])
def test_r5_takes_a_link_local_or_private_member(tmp_path, monkeypatch, member):
    root = _split_catalog(tmp_path, monkeypatch)
    _members(member)(root, tmp_path / "llmvp", monkeypatch)
    assert check_catalog(root) == []


def test_r5_takes_weights_under_experiments(tmp_path, monkeypatch):
    root = _split_catalog(tmp_path, monkeypatch)
    _weights_outside_experiments(root, tmp_path / "llmvp", monkeypatch)
    moved = root / "experiments" / SPLIT
    moved.parent.mkdir(parents=True)
    (root / SPLIT).rename(moved)
    assert check_catalog(root) == []


def test_r5_exempts_an_archived_split_config(tmp_path, monkeypatch):
    """archive/ is not in service: a split config there with no base and no placement file is not read."""
    root = _split_catalog(tmp_path, monkeypatch)
    raw = yaml.safe_load(SPLIT_FIXTURE.read_text())
    raw["model"]["moe_stream_split_placement"] = "./data/gone.json"
    _write(root, "archive/mimo-v2.6-pro-split-old.yaml", raw)
    assert check_catalog(root) == []


def test_the_flag_prints_r5_under_its_title(tmp_path, monkeypatch, capsys):
    root = _split_catalog(tmp_path, monkeypatch)
    _no_placement(root, tmp_path / "llmvp", monkeypatch)
    assert main(["--root", str(root)]) == 1
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == f"R5: {RULE_RECORDS[Rule.R5][0]}"
    assert lines[1].startswith(
        f"  {SPLIT}: R5 (the split-model checklist, placement): "
    )
    assert lines[-1] == f"1 finding(s) in 1 of {len(live_configs(root))} live configs"


def _quotable(text: str) -> str:
    """reference.yaml's comment text as one line: comment markers, indentation and line breaks removed."""
    lines = [re.sub(r"^\s*#\s?", "", line) for line in text.splitlines()]
    return re.sub(r"\s+", " ", " ".join(lines))


def test_every_rule_quotes_reference_yaml():
    """Each R4 item quotes the checklist line it comes from, and R2 its record: a changed checklist fails
    here until the rule moves with it."""
    text = _quotable(REFERENCE.read_text())
    for item in STREAMED_CHECKLIST + (PACKED_ITEM, SWEEP_ITEM) + SPLIT_CHECKLIST:
        assert _quotable(item.quote) in text, (item.key, item.quote)
    assert "the first lean configs silently lost all 19 knobs" in text
    assert "lost all 19 knobs" in RULE_RECORDS[Rule.R2][1]
    assert _quotable(WINDOW_RULING) in text
    assert WINDOW_RULING in RULE_RECORDS[Rule.R1][1]


# ── what the rules do not read ───────────────────────────────────────────────


# ── R6: an accepted attention error is each config's own ─────────────────────


def test_r6_catches_an_accepted_error_that_arrives_through_extends(tmp_path):
    root = tmp_path / "configs"
    accepts = {"attention_error_accepted": 0.34}
    base = _local("fam")
    base["model"] |= accepts
    _write(root, "fam/fam.yaml", base)
    _write(root, "fam/fam-inherits.yaml", {"extends": "fam", "model": {"name": "x"}})
    _write(root, "fam/fam-states.yaml", {"extends": "fam", "model": {"attention_error_accepted": 0.03}})  # fmt: skip
    _write(root, "fam/fam-repeats.yaml", {"extends": "fam", "model": accepts})
    _write(root, "fam/fam-none.yaml", {"extends": "fam", "model": {"attention_error_accepted": None}})  # fmt: skip
    _write(root, "fam/fam-leaf.yaml", {"extends": "fam-states", "generation": {}})
    _write(root, "experiments/e.yaml", {"extends": "fam", "generation": {}})
    _write(root, "archive/old.yaml", {"extends": "fam", "generation": {}})
    _write(root, "plain.yaml", _local("plain"))
    findings = [f for f in check_catalog(root) if f.rule is Rule.R6]
    key = "model.attention_error_accepted"
    assert _found(findings) == {
        (Rule.R6, rel, key, (key,))
        for rel in ("fam/fam-inherits.yaml", "fam/fam-leaf.yaml", "experiments/e.yaml")
    }
    said = {f.config: f.message for f in findings}
    assert "0.34" in said["fam/fam-inherits.yaml"] and "from fam" in said["fam/fam-inherits.yaml"]  # fmt: skip
    assert "from fam-states" in said["fam/fam-leaf.yaml"]


def test_r6_catches_the_live_vision_config_without_its_own(tmp_path):
    root = _copy_live(tmp_path, "gemma-4-12b-3060")
    assert not [f for f in check_catalog(root) if f.rule is Rule.R6]
    rel = "gemma-4-12b-3060/gemma-4-12b-3060-vl.yaml"
    _edit(root / rel, lambda d: d["model"].pop("attention_error_accepted"))
    assert [f.config for f in check_catalog(root) if f.rule is Rule.R6] == [rel]


def test_r6_is_documented_with_whose_decision_it_is():
    text = " ".join(REFERENCE.read_text().replace("#", " ").split())
    at = text.index("(rule R6")
    assert "not the operator's" in text[at : at + 300]


# ── R7: a head cache holds one head ──────────────────────────────────────────


def _r7(root) -> dict:
    return {f.config: f for f in check_catalog(root) if f.rule is Rule.R7}


PADDED = {"reasoning_head_swap": True, "reasoning_head_padding": True}


@pytest.mark.parametrize(
    "what, family, change",
    [
        ("resting effort", "harmony", {"model": {"default_effort": 50}}),
        ("resting effort", "qwen38", {"model": {"thinking": "off"}}),
        ("persona", "harmony", {"prompt": {"persona_file": "./knowledge/OTHER.md"}}),
        ("tools", "harmony", {"prompt": {"tools_file": "./knowledge/t.txt"}}),
        ("template", "harmony", {"model": {"family": "glm5"}}),
        ("BOS", "harmony", {"model": {"template_bos": False}}),
        ("padding", "kimi3", {"model": PADDED}),
    ],
)
def test_r7_catches_two_configs_that_could_write_two_heads_into_one_cache(
    tmp_path, what, family, change
):
    root = tmp_path / "configs"
    base = _local("fam")
    base["model"] |= {"family": family, "default_effort": 10}
    _write(root, "fam/fam.yaml", base)
    _write(root, "fam/fam-again.yaml", {"extends": "fam", "model": {"name": "s"}})
    assert _r7(root) == {}
    _write(root, "fam/fam-other.yaml", {"extends": "fam", **change})
    found = _r7(root)
    assert set(found) == {"fam/fam-other.yaml"}
    said = found["fam/fam-other.yaml"]
    assert said.keys == ("knowledge.tokens_bin",)
    assert what in said.message and "fam/fam-again.yaml" in said.message
    own = {"tokens_bin": "./data/fam-other.tokens.bin"}
    _edit(root / "fam/fam-other.yaml", lambda d: d.update(knowledge=own))
    assert _r7(root) == {}


def test_r7_lets_one_head_be_shared(tmp_path):
    """Two efforts that render one line (gemma's 0 and 10), and a family with no line in its head, thinking on or off."""
    root = tmp_path / "configs"
    for family in ("gemma", "qwen"):
        base = _local(family)
        base["model"] |= {"family": family, "default_effort": 0}
        _write(root, f"{family}/{family}.yaml", base)
        change = {"default_effort": 10} if family == "gemma" else {"thinking": "off"}
        _write(root, f"{family}/{family}-b.yaml", {"extends": family, "model": change})
    assert _r7(root) == {}


def test_r7_reads_a_personas_cache_too(tmp_path):
    root = tmp_path / "configs"
    _write(root, "fam.yaml", _local("fam"))
    other = _local("two")
    other["personas"] = {
        "user": {
            "persona_file": "./knowledge/USER.md",
            "tokens_bin": _local("fam")["knowledge"]["tokens_bin"],
        }
    }
    _write(root, "two.yaml", other)
    assert set(_r7(root)) == {"two.yaml"}


def test_r7_exempts_the_archive(tmp_path):
    root = tmp_path / "configs"
    _write(root, "fam.yaml", _local("fam"))
    old = _local("old", prompt={"persona_file": "./knowledge/OTHER.md"})
    old["knowledge"] = _local("fam")["knowledge"]
    _write(root, "archive/old.yaml", old)
    assert _r7(root) == {}


# ── R8: many sequences are counted and priced ────────────────────────────────


def _r8(root) -> dict:
    return {
        (f.config, f.item): f.message for f in check_catalog(root) if f.rule is Rule.R8
    }


SEATS, GATHER = "resources.max_concurrent_requests", "model.kv_rows"

#: config -> what it asked for with the row gather on, GB: its sequences' gather, and all (gather, weights, KV). By hand:
#: hy3 4,096 B x 32,768 cells x 139 sequences + 108.3 + 81 layers x 4,096 x 32,768; the others likewise.
ASKED = {
    "hy3-reap-200b-a21.yaml": (18.7, 137.8),
    "laguna-s-2.1/laguna-s-2.1.yaml": (125.8, 245.9),
    "laguna-s-2.1/laguna-s-2.1-apex.yaml": (125.8, 245.9),
    "mistral-medium-3.5-128b.yaml": (7.9, 128.1),
    "gpt-oss-120b-a5/gpt-oss-120b-a5-swarm-524k.yaml": (170.3, 279.2),
    "muse-glimmer-30b/muse-glimmer-30b-swarm.yaml": (197.8, 294.3),
}


def _copy_config(tmp_path, rel) -> Path:
    """A catalog of one live config, and its path in it."""
    root = tmp_path / "configs"
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(C.CONFIGS_DIR / rel, root / rel)
    return root


@pytest.mark.parametrize("rel, asked", ASKED.items())
def test_r8_catches_each_mac_config_the_row_gather_would_overrun(tmp_path, rel, asked):
    root = _copy_config(tmp_path, rel)
    assert _r8(root) == {}
    _edit(root / rel, lambda d: d["model"].pop("kv_rows"))
    found = _r8(root)
    assert set(found) == {(rel, GATHER)}
    gather, total = asked
    assert f"{gather:.1f} GB" in found[(rel, GATHER)]
    assert f"{total:.1f} GB" in found[(rel, GATHER)]
    assert "119.6 GB" in found[(rel, GATHER)]


@pytest.mark.parametrize(
    "rel", ["laguna-xs-2.1.yaml", "muse-glimmer-30b/muse-glimmer-30b-mac.yaml"]
)
def test_r8_counts_the_seats_nobody_stated(tmp_path, rel):
    """These two fit with the gather (115 and 45 GB); what hid it was a seat count left out, which is 128."""
    root = _copy_config(tmp_path, rel)
    assert _r8(root) == {}
    _edit(root / rel, lambda d: d["resources"].pop("max_concurrent_requests"))
    found = _r8(root)
    assert set(found) == {(rel, SEATS)} and "128" in found[(rel, SEATS)]


def test_r8_asks_every_machine_for_its_seats_and_the_mac_alone_for_the_price(tmp_path):
    root = tmp_path / "configs"
    rig = _local("rig")
    rig["resources"].pop("max_concurrent_requests")
    _write(root, "rig.yaml", rig)
    mac = _local("mac", resources={"max_concurrent_requests": 4})
    mac["model"]["path"] = "/Users/someone/mac.gguf"
    _write(root, "mac.yaml", mac)
    _write(root, "archive/old.yaml", rig)
    found = _r8(root)
    assert set(found) == {("rig.yaml", SEATS), ("mac.yaml", "model.kv_geometry")}
    facts = {"layers": 10, "layer_bytes": 4096}
    _edit(root / "mac.yaml", lambda d: d["model"].update(kv_geometry=facts))
    assert "weights" in _r8(root)[("mac.yaml", "model.kv_geometry")]
    facts["weights_bytes"] = 118 * 10**9
    _edit(root / "mac.yaml", lambda d: d["model"].update(kv_geometry=facts))
    assert set(_r8(root)) == {("rig.yaml", SEATS)}
    _edit(root / "mac.yaml", lambda d: d["model"].update(n_ctx=65536))
    assert ("mac.yaml", GATHER) in _r8(root)
    _edit(root / "mac.yaml", lambda d: d["model"].update(kv_rows=False))
    assert set(_r8(root)) == {("rig.yaml", SEATS)}


def test_every_mac_configs_stated_geometry_agrees_with_its_measured_kv():
    """layers x the largest layer is the whole KV where the layers are alike, and no less than it where they are not."""
    seen = 0
    for path in live_configs():
        raw, _b, _o = C._resolve_raw_config(path, logging.getLogger("t"))
        if "provider" in raw:
            continue
        model = raw["model"]
        facts, measured = model.get("kv_geometry"), model.get("kv_bytes_per_token_measured")  # fmt: skip
        if not facts or not measured:
            continue
        seen += 1
        # an indexer's cache beside the attention (Flash-Next) is in the measured figure alone
        assert facts["layers"] * facts["layer_bytes"] >= 0.88 * measured, path.stem
    assert seen > 10


def test_archive_is_exempt(tmp_path):
    """archive/ is not in service: a config there that breaks a rule, or does not load, is not read."""
    root = _copy_live(tmp_path, "mimo-v2.6-pro")
    old = yaml.safe_load((root / PRO).read_text())
    old["model"]["flow_kv_cache"] = True
    _write(root, "archive/mimo-old.yaml", old)
    _write(root, "archive/broken.yaml", {"retired_key": 1})
    _write(
        root,
        "archive/below.yaml",
        _local("below", generation={"max_tokens_default": 16}),
    )
    assert check_catalog(root) == []


def test_a_config_that_does_not_load_stops_the_check_naming_it(tmp_path):
    _write(tmp_path, "good.yaml", _local("good"))
    _write(tmp_path, "bad.yaml", _local("bad", model={"no_such_key": 1}))
    with pytest.raises(ValueError, match=r"^bad\.yaml does not load"):
        check_catalog(tmp_path)


def test_the_check_refuses_an_unstated_token_record_where_none_can_be_kept(tmp_path):
    """2026-12-25: the record is on by default, and images in the pinned head (knowledge.images) put rows with no token
    id ahead of every prompt of the config. Such a config is neither recorded in part nor silently not: it states
    token_record: false, or the check refuses it, the setting and the reason named."""
    head = {"model": {"mmproj_path": "/nonexistent/mm.gguf"}}
    knowledge = {**_local("x")["knowledge"], "images": True}
    off = {"generation": {"token_record": False}}
    _write(tmp_path, "off.yaml", _local("off", knowledge=knowledge, **head, **off))
    _write(tmp_path, "v.yaml", {"extends": "off", "model": {"name": "v"}})
    assert check_catalog(tmp_path) == []
    _write(tmp_path, "unstated.yaml", _local("unstated", knowledge=knowledge, **head))
    with pytest.raises(ValueError, match=r"^unstated\.yaml does not load") as refused:
        check_catalog(tmp_path)
    for word in ("knowledge.images", "generation.token_record: false", "no token id"):
        assert word in str(refused.value)


@pytest.mark.parametrize(
    "sections",
    [
        {"model": {"mmproj_path": "/nonexistent/mm.gguf"}},
        {"tools": {"enabled": True}},
        {"model": {"speculative_type": "dflash", "speculative_draft_model": "/n/d.gguf"}},
    ],
    ids=["vision", "tools", "drafter"],
)  # fmt: skip
def test_a_vision_a_tools_or_a_drafting_config_keeps_the_default(tmp_path, sections):
    """A vision config's text requests are recorded whole and an image's says it is not; each round of a tool reply is a
    generation with a record of its own; a drafted token is sampled at a row of its own.
    """
    _write(tmp_path, "c.yaml", _local("c", **sections))
    assert check_catalog(tmp_path) == []
    raw, _base, _over = C._resolve_raw_config(
        tmp_path / "c.yaml", logging.getLogger("t"), root=tmp_path
    )
    assert C._build_config(raw).generation.token_record is True


def test_a_config_that_keeps_no_interaction_log_states_its_token_record(tmp_path):
    """The operator, 2026-12-25 ("Yes"): logging.enabled: false opted out of keeping prompts, and a token record keeps
    them. On by default, it would be kept there unasked: such a config says which it wants, true or false, and is
    refused by name when it says nothing. A variant inherits the statement with the switch.
    """
    quiet = {"logging": {"enabled": False}}
    _write(tmp_path, "fam/fam.yaml", _local("fam", generation={"token_record": False}, **quiet))  # fmt: skip
    _write(tmp_path, "fam/fam-v.yaml", {"extends": "fam", "model": {"name": "fam-v"}})
    _write(tmp_path, "on.yaml", _local("on", generation={"token_record": True}, **quiet))  # fmt: skip
    _write(tmp_path, "loud.yaml", _local("loud"))
    assert check_catalog(tmp_path) == []
    _write(
        tmp_path,
        "loud-v.yaml",
        {"extends": "loud", "model": {"name": "loud-v"}, **quiet},
    )
    with pytest.raises(ValueError, match=r"^loud-v\.yaml does not load") as refused:
        check_catalog(tmp_path)
    for word in ("logging.enabled", "generation.token_record", "prompt"):
        assert word in str(refused.value)


def test_the_live_configs_without_an_interaction_log_keep_no_token_record():
    quiet = {}
    for path in live_configs():
        raw, _base, _over = C._resolve_raw_config(path, logging.getLogger("t"))
        if "provider" not in raw:
            cfg = C._build_config(raw)
            if not cfg.logging.enabled:
                quiet[path.stem] = cfg.generation.token_record
    assert len(quiet) > 3 and set(quiet.values()) == {False}, quiet


def test_no_live_config_restates_the_token_records_default():
    """A stated true says nothing (R1's rule for the output default, for this one): what is stated is false."""
    stated = {
        p.name: raw["generation"]["token_record"]
        for p in live_configs()
        for raw in [yaml.safe_load(p.read_text()) or {}]
        if "token_record" in (raw.get("generation") or {})
    }
    assert True not in stated.values(), stated


# ── the flag: llmvp.py --check-configs ───────────────────────────────────────


def test_the_flag_prints_findings_grouped_by_rule_and_exits_nonzero(tmp_path, capsys):
    root = _pro_family(tmp_path)
    base_env = yaml.safe_load((root / PRO).read_text())["model"]["ouro_env"]
    _edit(root / PRO, _set("model", "flow_kv_cache", value=True))
    _edit(  # one knob short of its parent: R2 only (R4 reads the RAM cache knob, kept here)
        root / "mimo-v2.6-pro/mimo-v2.6-pro-lean1.yaml",
        lambda d: d["model"].update(
            ouro_env={
                k: v for k, v in base_env.items() if k != "LLAMA_MOE_STREAM_PINNED"
            }
        ),
    )
    assert main(["--root", str(root)]) == 1
    lines = capsys.readouterr().out.splitlines()
    heads = [i for i, line in enumerate(lines) if not line.startswith("  ")]
    assert [lines[i] for i in heads[:-1]] == [
        f"{rule.value}: {RULE_RECORDS[rule][0]}" for rule in (Rule.R2, Rule.R4)
    ]
    r2 = lines[heads[0] + 1 : heads[1]]
    r4 = lines[heads[1] + 1 : heads[2]]
    assert len(r2) == 1
    assert r2[0].startswith("  mimo-v2.6-pro/mimo-v2.6-pro-lean1.yaml: R2 (")
    assert len(r4) == 3 and all(": R4 (" in line for line in r4)
    assert lines[-1] == f"4 finding(s) in 3 of {len(live_configs(root))} live configs"


def test_the_flag_exits_zero_on_a_clean_catalog(tmp_path, capsys):
    root = _copy_live(tmp_path, "mimo-v2.6-pro")
    assert main(["--root", str(root)]) == 0
    out = capsys.readouterr().out.strip()
    assert out == f"no findings in {len(live_configs(root))} live configs"


def test_the_launcher_runs_the_check(tmp_path, monkeypatch, capsys):
    import llmvp

    root = _copy_live(tmp_path, "mimo-v2.6-pro")
    _edit(root / PRO, _set("app", "backend_timeout", value=600))
    monkeypatch.setattr(
        sys, "argv", ["llmvp.py", "--check-configs", "--root", str(root)]
    )
    assert llmvp.main() == 1
    assert "  mimo-v2.6-pro/mimo-v2.6-pro.yaml: R4 (" in capsys.readouterr().out
