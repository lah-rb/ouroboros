"""`cache_strategy:` — the one field for the cache choice (batched,
hybrid_batched, windowed_batched; the pool shapes replay and resident went
with pool mode on 2026-12-11 and are refused by name).

Standing up a strategy once meant getting interacting flags right across two
config sections, and every way of getting it wrong was SILENT. The 2026-07-30
audit found, in a 20-config fleet: a flow cache enabled with nothing to pin
onto, a head-swap declared on a model that cannot host it, and a stock band
dividing a per-seq window by twelve. The strategy is now the only statement of
the choice: the flags it used to stand for (resident_seq_cache, kv_unified,
hybrid_batched) are no fields, and a config that states one is refused.

The design decision worth protecting: the strategy does NOT set `swa_full`.
That is architecture-determined: SWA/iSWA models (gemma, gpt-oss) need it TRUE
or their pinned prefixes corrupt at the window boundary, a sliding-window model
that cannot afford it runs windowed_batched with it FALSE. The full profile
refuses a config that does not state it.

See dev/caching/FEATURE_MATRIX.md §1.
"""

from __future__ import annotations

import typing

import pytest

from core.config import CacheStrategy, Config
from tests.test_batched_engine import _cfg

STRATEGIES = typing.get_args(CacheStrategy)


def _named(strategy, model_extra=None) -> dict:
    """A raw config naming ``strategy`` (swa_full only as ``model_extra`` says)."""
    return {**_cfg(model_extra, stack=False), "cache_strategy": strategy}


class TestTheField:
    def test_the_three_strategies(self):
        assert STRATEGIES == ("batched", "hybrid_batched", "windowed_batched")

    @pytest.mark.parametrize("name", STRATEGIES)
    def test_each_strategy_is_the_field_itself(self, name):
        """The raw dict carries the name to validation (no loader expansion):
        the strategy is read back as written, and the profile follows it."""
        c = Config.model_validate(_named(name, {"swa_full": True}))
        assert c.cache_strategy == name
        assert c.restricted_profile is (name != "batched")

    def test_an_absent_strategy_is_refused_naming_the_field(self):
        with pytest.raises(ValueError, match=r"cache_strategy\n  Field required"):
            Config.model_validate(_cfg(stack=False))

    def test_an_unknown_strategy_is_refused_with_the_names(self):
        with pytest.raises(
            ValueError,
            match=r"cache_strategy\n  Input should be 'batched', 'hybrid_batched' "
            r"or 'windowed_batched'",
        ):
            Config.model_validate(_named("s2"))

    @pytest.mark.parametrize(
        "name,equivalent",
        [("resident", "batched"), ("replay", "hybrid_batched")],
    )
    def test_the_pool_strategies_are_refused_by_name(self, name, equivalent):
        with pytest.raises(
            ValueError,
            match=f"cache_strategy '{name}' went with pool mode on 2026-12-11; "
            f"the batched equivalent is cache_strategy {equivalent}",
        ):
            Config.model_validate(_named(name))

    @pytest.mark.parametrize(
        "flag", ["resident_seq_cache", "kv_unified", "hybrid_batched"]
    )
    @pytest.mark.parametrize("value", [True, False])
    def test_a_flag_the_strategy_stood_for_is_refused(self, flag, value):
        """One statement of the choice: a config that still states one of the
        three flags, agreeing with its strategy or not, is refused by the strict
        schema, the line named."""
        with pytest.raises(
            ValueError, match=rf"model\.{flag}\n  Extra inputs are not permitted"
        ):
            Config.model_validate(_cfg({flag: value}))


class TestSwaFullIsNotStrategyDetermined:
    """The subtlety that decides the whole design."""

    def test_the_full_profile_needs_it_stated(self):
        with pytest.raises(ValueError, match="requires model.swa_full: true"):
            Config.model_validate(_named("batched"))
        assert Config.model_validate(_named("batched", {"swa_full": True}))

    @pytest.mark.parametrize("name", ["hybrid_batched", "windowed_batched"])
    def test_no_strategy_supplies_it(self, name):
        """The restricted profile loads with whatever the model states: the
        schema's default when nothing is stated."""
        assert Config.model_validate(_named(name)).model.swa_full is False
        stated = Config.model_validate(_named(name, {"swa_full": True}))
        assert stated.model.swa_full is True


class TestEndToEnd:
    BASE = """
cache_strategy: %s
app: {host: 0.0.0.0, port: 8008, log_level: info, cors_origins: ['*'], backend_timeout: 180}
model:
  name: t
  family: chatml
  path: /tmp/t.gguf
  n_ctx: 4096
  n_gpu_layers: -1
  seed: -1
  verbose: false
  thinking: false
  swa_full: true
%s
prompt: {}
generation: {max_tokens_default: 512, temperature_default: 1.0}
knowledge: {tokens_bin: ./data/t.tokens.bin, token_limit: 1024}
resources: {cpu_threads: 2}
logging: {enabled: true, directory: ./logs}
"""

    def _load(self, tmp_path, monkeypatch, name, model_line=""):
        import core.config as cfgmod
        from core.config import load_config

        p = tmp_path / "t.yaml"
        p.write_text(self.BASE % (name, model_line))
        monkeypatch.setattr(cfgmod, "CONFIGS_DIR", tmp_path)
        return load_config(p)

    def test_batched_loads(self, tmp_path, monkeypatch):
        c = self._load(tmp_path, monkeypatch, "batched")
        assert c.cache_strategy == "batched" and not c.restricted_profile

    def test_hybrid_batched_loads(self, tmp_path, monkeypatch):
        c = self._load(tmp_path, monkeypatch, "hybrid_batched")
        assert c.cache_strategy == "hybrid_batched" and c.restricted_profile

    def test_a_pool_strategy_is_refused_at_load(self, tmp_path, monkeypatch):
        with pytest.raises(ValueError, match="went with pool mode on 2026-12-11"):
            self._load(tmp_path, monkeypatch, "resident")

    def test_a_stale_flag_line_is_refused_at_load(self, tmp_path, monkeypatch):
        with pytest.raises(ValueError, match=r"model\.resident_seq_cache\n  Extra"):
            self._load(tmp_path, monkeypatch, "batched", "  resident_seq_cache: true")
