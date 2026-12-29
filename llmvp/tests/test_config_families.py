"""Family folders, chains, explain and export (operator, 2026-10-15).

A model with many variants is ONE FOLDER, `<family>/<family>.yaml` its base. File names stay the full names
they always had and stay unique, so a folder is pure organisation and every name in use keeps resolving:
`qwen3-next-80b-a3-batched` (a stem, wherever it lives), `qwen3-next-80b-a3/qwen3-next-80b-a3-batched` (a
path), `qwen3-next-80b-a3` (the family: the stem of its base by convention). boss/, experiments/ and archive/
stay kinds, and may hold folders too.
"""

from __future__ import annotations

import textwrap

import pytest
import yaml

from conftest import BASE_CONFIG_YAML


@pytest.fixture
def configs(tmp_path, monkeypatch):
    import core.config as cfg
    import core.model_registry as reg

    root = tmp_path / "configs"
    for d in ("", "boss", "experiments", "archive"):
        (root / d).mkdir(parents=True, exist_ok=True)
    fam = root / "fam"
    fam.mkdir()
    (fam / "fam.yaml").write_text(BASE_CONFIG_YAML.replace("base-model", "fam"))
    (fam / "fam-big.yaml").write_text(
        "extends: fam\nmodel: {name: fam-big, n_ctx: 131072}\n"
    )
    (fam / "fam-big-wide.yaml").write_text(
        "extends: fam-big\ngeneration: {max_tokens_default: 2048}\n"
    )
    monkeypatch.setattr(cfg, "CONFIGS_DIR", root)
    monkeypatch.setattr(reg, "CONFIGS_DIR", root)
    return root


def _write(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(body))


class TestFolderResolution:
    def test_a_stem_resolves_wherever_its_folder_is(self, configs):
        from core.config import resolve_config_path

        assert (
            resolve_config_path("fam-big")
            == (configs / "fam" / "fam-big.yaml").resolve()
        )

    def test_a_family_name_is_its_base_by_convention(self, configs):
        from core.config import resolve_config_path

        base = (configs / "fam" / "fam.yaml").resolve()
        assert resolve_config_path("fam") == base
        assert resolve_config_path("fam/fam") == base
        assert resolve_config_path("fam/fam.yaml") == base

    def test_a_path_inside_the_kind_resolves(self, configs):
        from core.config import resolve_config_path

        assert (
            resolve_config_path("fam/fam-big-wide")
            == (configs / "fam" / "fam-big-wide.yaml").resolve()
        )
        assert resolve_config_path("fam/nope") is None

    def test_two_configs_with_one_stem_are_an_error(self, configs):
        from core.config import resolve_config_path

        _write(configs / "other" / "fam-big.yaml", "extends: fam\n")
        with pytest.raises(ValueError, match="ambiguous"):
            resolve_config_path("fam-big")

    def test_kinds_hold_folders_too(self, configs):
        from core.config import resolve_config_path

        _write(configs / "experiments" / "fam" / "fam-probe.yaml", "extends: fam-big\n")
        _write(
            configs / "boss" / "cloud" / "sonnet.yaml",
            "provider: claude_cli\nmodel: x\n",
        )
        assert resolve_config_path("fam-probe").parent.name == "fam"
        assert resolve_config_path("experiments/fam/fam-probe") == resolve_config_path(
            "fam-probe"
        )
        assert resolve_config_path("sonnet").parts[-3:] == (
            "boss",
            "cloud",
            "sonnet.yaml",
        )

    def test_archive_folders_never_resolve(self, configs):
        """Retiring a config must mean it stops answering to its name;
        otherwise archive/ is just another namespace."""
        from core.config import resolve_config_path

        _write(configs / "archive" / "fam" / "fam-old.yaml", "extends: fam\n")
        assert resolve_config_path("fam-old") is None

    def test_the_root_kind_does_not_reach_into_kind_dirs(self, configs):
        from core.config import kind_configs

        _write(configs / "experiments" / "fam" / "fam-probe.yaml", "extends: fam-big\n")
        roots = {p.stem for p in kind_configs("", configs)}
        assert roots == {"fam", "fam-big", "fam-big-wide"}


class TestChainsInFamilies:
    def test_a_three_level_chain_inside_a_folder(self, configs):
        from core.config import _load_raw_with_inheritance

        raw, base, _ = _load_raw_with_inheritance(
            configs / "fam" / "fam-big-wide.yaml", configs
        )
        assert raw["generation"]["max_tokens_default"] == 2048
        assert (
            raw["model"]["n_ctx"] == 131072 and raw["model"]["path"] == "/tmp/base.gguf"
        )
        assert base == "fam-big"

    def test_extends_looks_in_its_own_folder_first(self, configs):
        """A family is self-contained: a sibling wins over a same-named config in another kind."""
        from core.config import _load_raw_with_inheritance

        _write(
            configs / "experiments" / "fam-big.yaml",
            "extends: fam\nmodel: {n_ctx: 999}\n",
        )
        raw, _, _ = _load_raw_with_inheritance(
            configs / "fam" / "fam-big-wide.yaml", configs
        )
        assert raw["model"]["n_ctx"] == 131072


class TestExplainExport:
    def test_explain_names_the_chain_and_who_set_each_key(self, configs):
        from core.config import explain_config

        text = explain_config("fam-big-wide")
        assert "chain: fam-big-wide -> fam-big -> fam" in text
        line = next(x for x in text.splitlines() if x.strip().startswith("model.n_ctx"))
        assert line.rstrip().endswith("<- fam-big")
        line = next(
            x
            for x in text.splitlines()
            if x.strip().startswith("generation.max_tokens_default")
        )
        assert line.rstrip().endswith("<- fam-big-wide")

    def test_export_is_the_compiled_config(self, configs):
        from core.config import export_config

        out = export_config("fam-big-wide")
        assert "extends" not in out
        assert (
            out["model"]["n_ctx"] == 131072
            and out["generation"]["max_tokens_default"] == 2048
        )
        assert (
            yaml.safe_load(yaml.safe_dump(out)) == out
        ), "round-trips as a standalone config"

    def test_full_export_is_validated_with_every_default(self, configs):
        from core.config import export_config

        full = export_config("fam-big-wide", full=True)
        assert full["model"]["n_ctx"] == 131072
        assert (
            "vision_encoders" in full["model"]
        ), "defaults the files never set are filled in"


class TestRegistry:
    def test_listing_includes_family_folders(self, configs):
        from core.model_registry import list_models

        assert {"fam", "fam-big", "fam-big-wide"} <= {e.name for e in list_models()}

    def test_the_active_name_is_the_file_stem_whatever_the_pointer_says(
        self, configs, monkeypatch
    ):
        import core.model_registry as reg

        pointer = configs.parent / "active_config.txt"
        monkeypatch.setattr("core.config.POINTER_FILE", pointer)
        for text, want in (
            ("fam/fam-big", "fam-big"),
            ("fam", "fam"),
            ("fam-big-wide.yaml", "fam-big-wide"),
        ):
            pointer.write_text(text + "\n")
            assert reg.active_name() == want
