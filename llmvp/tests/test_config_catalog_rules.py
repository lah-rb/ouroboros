"""The catalog rules over every live config (core/catalog_rules.py; operator, 2026-12-20).

The schema refuses a config that is wrong on its own; these rules read the RESOLVED catalog for what spans
files or comes from the new-model guide:

  * R2, stream settings survive a variant: a variant that restates model.ouro_env keeps every knob its
    parent resolves (`extends` replaces the map whole; the first lean configs lost all 19 knobs, 056f8f2f).
  * R4, the streamed-model checklist: the facts reference.yaml S3/S5 states for every moe_stream config.

The live catalog must break neither. Each rule is shown catching a config built or mutated to break it, on a
copy of the catalog in a temporary folder (the real loader reads it: `check_catalog(root)`). archive/ is
exempt. `llmvp.py --check-configs` runs the same function.
"""

from __future__ import annotations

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
    STREAMED_CHECKLIST,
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
            "n_gpu_layers": -1,
            "seed": -1,
            "verbose": False,
            "swa_full": True,
        },
        "prompt": {},
        "generation": {"max_tokens_default": 4096},
        "knowledge": {"tokens_bin": f"./data/{name}.tokens.bin", "token_limit": 1024},
        "resources": {"cpu_threads": 2},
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
        (Rule.R4, lean1, "ram_cache")
    }


# ── R4: the streamed-model checklist ─────────────────────────────────────────

#: MiMo-V2.6-Pro's box configs: the base and the two leans that inherit from it (the Mac configs in the same
#: folder are a chain of their own).
PRO = "mimo-v2.6-pro/mimo-v2.6-pro.yaml"
PRO_CHAIN = {
    PRO,
    "mimo-v2.6-pro/mimo-v2.6-pro-lean05.yaml",
    "mimo-v2.6-pro/mimo-v2.6-pro-lean1.yaml",
}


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
    root = _copy_live(tmp_path, "mimo-v2.6-pro")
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


def _quotable(text: str) -> str:
    """reference.yaml's comment text as one line: comment markers, indentation and line breaks removed."""
    lines = [re.sub(r"^\s*#\s?", "", line) for line in text.splitlines()]
    return re.sub(r"\s+", " ", " ".join(lines))


def test_every_rule_quotes_reference_yaml():
    """Each R4 item quotes the checklist line it comes from, and R2 its record: a changed checklist fails
    here until the rule moves with it."""
    text = _quotable(REFERENCE.read_text())
    for item in STREAMED_CHECKLIST + (PACKED_ITEM,):
        assert _quotable(item.quote) in text, (item.key, item.quote)
    assert "the first lean configs silently lost all 19 knobs" in text
    assert "lost all 19 knobs" in RULE_RECORDS[Rule.R2][1]


# ── what the rules do not read ───────────────────────────────────────────────


def test_archive_is_exempt(tmp_path):
    """archive/ is not in service: a config there that breaks a rule, or does not load, is not read."""
    root = _copy_live(tmp_path, "mimo-v2.6-pro")
    old = yaml.safe_load((root / PRO).read_text())
    old["model"]["flow_kv_cache"] = True
    _write(root, "archive/mimo-old.yaml", old)
    _write(root, "archive/broken.yaml", {"retired_key": 1})
    assert check_catalog(root) == []


def test_a_config_that_does_not_load_stops_the_check_naming_it(tmp_path):
    _write(tmp_path, "good.yaml", _local("good"))
    _write(tmp_path, "bad.yaml", _local("bad", model={"no_such_key": 1}))
    with pytest.raises(ValueError, match=r"^bad\.yaml does not load"):
        check_catalog(tmp_path)


# ── the flag: llmvp.py --check-configs ───────────────────────────────────────


def test_the_flag_prints_findings_grouped_by_rule_and_exits_nonzero(tmp_path, capsys):
    root = _copy_live(tmp_path, "mimo-v2.6-pro")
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
