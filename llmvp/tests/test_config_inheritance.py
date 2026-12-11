"""Config layout + `extends:` inheritance.

WHY THIS SHAPE. 37 configs lived in one flat directory, most of them one-question
variants of a handful of base models, each a full ~120-line copy. The split is
root (one servable config per model) / boss (remote provider entries) /
experiments (variants), and a variant now carries only its DIFF.

The dangerous part is not the directories, it is the merge, because this schema
encodes meaning in ``None`` and the meaning is not uniform:

    temperature_floor: null        -> disabled
    repetition_guard_enabled: null -> ENABLED
    rope/yarn fields: null         -> not passed to llama.cpp at all
    kv_preflight_gb: null          -> 100

So a value-based merge could never let a child take a field BACK to its default,
and what it got instead would differ per field. Key PRESENCE is therefore the
override signal, which makes ``null`` mean "reset to this field's default"
everywhere and uniformly.

The second trap is dict-valued FIELDS. ``laguna-s-2.1-apex`` bans token 19
(``</think>``) via ``generation.logit_bias`` because thinking is off there; a
thinking variant that inherited that mapping key-by-key would silently ban the
token it depends on. Sections merge, values replace.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest
import yaml

from core.config import (
    Config,
    _load_raw_with_inheritance,
    _merge_over,
    resolve_config_path,
    section_fields,
)

BASE = """
app: {host: 0.0.0.0, port: 8008, log_level: info, cors_origins: ['*'], backend_timeout: 180}
model:
  name: base-model
  family: chatml
  path: /tmp/base.gguf
  n_ctx: 65536
  n_gpu_layers: -1
  seed: -1
  verbose: false
  thinking: false
  context_refresh_drain_s: 300
  # cache_strategy batched's flags (no strategy is implied since 2026-12-11)
  resident_seq_cache: true
  swa_full: true
  kv_unified: true
prompt: {}
generation:
  max_tokens_default: 4096
  temperature_default: 1.0
  logit_bias: {19: -100.0, 25: -100.0}
knowledge: {tokens_bin: ./data/base.tokens.bin, token_limit: 32768}
resources: {cpu_threads: 8}
logging: {enabled: true, directory: ./logs}
"""


@pytest.fixture
def configs(tmp_path, monkeypatch):
    """A catalog rooted at tmp_path with root/, boss/ and experiments/."""
    import core.config as cfg

    root = tmp_path / "configs"
    for d in ("", "boss", "experiments"):
        (root / d).mkdir(parents=True, exist_ok=True)
    (root / "base-model.yaml").write_text(BASE)
    monkeypatch.setattr(cfg, "CONFIGS_DIR", root)
    return root


def write(path, body: str):
    path.write_text(textwrap.dedent(body))


class TestResolution:
    def test_finds_configs_in_every_search_dir(self, configs):
        write(configs / "boss" / "b.yaml", "provider: claude_cli\nmodel: x\n")
        write(configs / "experiments" / "e.yaml", "extends: base-model\n")
        assert resolve_config_path("base-model").parent == configs
        assert resolve_config_path("b").parent.name == "boss"
        assert resolve_config_path("e").parent.name == "experiments"

    def test_archive_is_never_resolved(self, configs):
        """Retiring a config must mean it stops answering to its name —
        otherwise archive/ is just another namespace."""
        (configs / "archive").mkdir()
        write(configs / "archive" / "old.yaml", "model: {}\n")
        assert resolve_config_path("old") is None

    def test_root_shadows_a_variant_of_the_same_name(self, configs):
        write(configs / "experiments" / "base-model.yaml", "extends: base-model\n")
        assert resolve_config_path("base-model").parent == configs

    def test_a_name_in_two_subdirs_is_an_error_not_a_guess(self, configs):
        """boss/ and experiments/ mean different things. Silently picking one
        is how a run measures a config nobody chose."""
        write(configs / "boss" / "dup.yaml", "provider: claude_cli\nmodel: x\n")
        write(configs / "experiments" / "dup.yaml", "extends: base-model\n")
        with pytest.raises(ValueError, match="ambiguous"):
            resolve_config_path("dup")

    def test_an_unknown_name_resolves_to_nothing(self, configs):
        assert resolve_config_path("nope") is None


class TestMergeSemantics:
    def _resolved(self, configs, body: str) -> dict:
        p = configs / "experiments" / "child.yaml"
        write(p, body)
        raw, base, overridden = _load_raw_with_inheritance(p, configs)
        return raw

    def test_an_omitted_key_is_inherited(self, configs):
        raw = self._resolved(configs, "extends: base-model\nmodel: {name: child}\n")
        assert raw["model"]["n_ctx"] == 65536
        assert raw["model"]["name"] == "child"

    def test_an_explicit_null_resets_to_the_field_default(self, configs):
        """The escape hatch. Under a value-based merge this is indistinguishable
        from 'not mentioned', and a child could never undo a base's setting."""
        raw = self._resolved(
            configs, "extends: base-model\nmodel: {context_refresh_drain_s: null}\n"
        )
        assert raw["model"]["context_refresh_drain_s"] is None

    def test_a_falsy_override_is_honoured(self, configs):
        """0 and false are values, not absence."""
        raw = self._resolved(configs, "extends: base-model\nmodel: {seed: 0}\n")
        assert raw["model"]["seed"] == 0

    def test_a_value_dict_REPLACES_rather_than_merging(self, configs):
        """The logit_bias trap, and the reason this file exists. The base bans
        19 (</think>) because thinking is off; a thinking child that inherited
        the mapping per-key would ban the token it needs."""
        raw = self._resolved(
            configs,
            "extends: base-model\nmodel: {thinking: true}\ngeneration: {logit_bias: {25: -100.0}}\n",
        )
        assert raw["generation"]["logit_bias"] == {25: -100.0}
        assert 19 not in raw["generation"]["logit_bias"]

    def test_a_section_merges_key_by_key(self, configs):
        """Sections are the one thing that DOES merge — otherwise every child
        would restate the whole model block and we are back to copies."""
        raw = self._resolved(
            configs, "extends: base-model\ngeneration: {temperature_default: 0.4}\n"
        )
        assert raw["generation"]["temperature_default"] == 0.4
        assert raw["generation"]["max_tokens_default"] == 4096

    def test_a_list_replaces(self, configs):
        raw = self._resolved(
            configs, "extends: base-model\napp: {cors_origins: ['a']}\n"
        )
        assert raw["app"]["cors_origins"] == ["a"]

    def test_the_overridden_paths_are_reported(self, configs):
        """Boot logs these. A config used to be self-contained and greppable;
        inheritance trades that away, and the resolved diff is what buys it
        back — an unlogged override is an undebuggable one."""
        p = configs / "experiments" / "c.yaml"
        write(p, "extends: base-model\nmodel: {name: kid, n_ctx: 4096}\n")
        _raw, base, overridden = _load_raw_with_inheritance(p, configs)
        assert base == "base-model"
        assert set(overridden) == {"model.name", "model.n_ctx"}


class TestGuardrails:
    def test_a_chain_merges_root_first(self, configs):
        """Chains are allowed (2026-10-15): a model's flavours share a base that itself extends nothing,
        and `--explain-config` answers 'what is this config' key by key."""
        write(
            configs / "experiments" / "mid.yaml",
            "extends: base-model\nmodel: {n_ctx: 32768, seed: 7}\n",
        )
        write(
            configs / "experiments" / "leaf.yaml",
            "extends: mid\nmodel: {n_ctx: 16384}\n",
        )
        raw, base, overridden = _load_raw_with_inheritance(
            configs / "experiments" / "leaf.yaml", configs
        )
        assert raw["model"]["n_ctx"] == 16384, "the leaf wins"
        assert raw["model"]["seed"] == 7, "the middle layer's override survives"
        assert raw["model"]["path"] == "/tmp/base.gguf", "the root fills the rest"
        assert base == "mid" and overridden == [
            "model.n_ctx"
        ], "overrides are reported against the parent"
        assert "extends" not in raw

    def test_a_cycle_is_an_error(self, configs):
        write(configs / "experiments" / "a.yaml", "extends: b\n")
        write(configs / "experiments" / "b.yaml", "extends: a\n")
        with pytest.raises(ValueError, match="cycle"):
            _load_raw_with_inheritance(configs / "experiments" / "a.yaml", configs)

    def test_a_chain_deeper_than_the_cap_is_an_error(self, configs):
        from core.config import MAX_EXTENDS_DEPTH

        prev = "base-model"
        for i in range(MAX_EXTENDS_DEPTH + 1):
            write(configs / "experiments" / f"c{i}.yaml", f"extends: {prev}\n")
            prev = f"c{i}"
        with pytest.raises(ValueError, match="deeper than"):
            _load_raw_with_inheritance(
                configs / "experiments" / f"{prev}.yaml", configs
            )
        # exactly at the cap is fine
        _load_raw_with_inheritance(
            configs / "experiments" / f"c{MAX_EXTENDS_DEPTH - 1}.yaml", configs
        )

    def test_extending_something_unresolvable_fails_loudly(self, configs):
        write(configs / "experiments" / "x.yaml", "extends: ghost\n")
        with pytest.raises(FileNotFoundError, match="ghost"):
            _load_raw_with_inheritance(configs / "experiments" / "x.yaml", configs)

    def test_a_config_without_extends_is_untouched(self, configs):
        """The safety property for every root config: inheritance must be
        strictly opt-in."""
        raw, base, overridden = _load_raw_with_inheritance(
            configs / "base-model.yaml", configs
        )
        assert base is None and overridden == []
        assert raw == yaml.safe_load(BASE)


class TestSectionDetection:
    def test_nested_models_are_sections(self):
        s = section_fields(Config)
        assert "model" in s and "generation" in s

    def test_a_mapping_of_models_is_a_value_not_a_section(self):
        """Dict[str, PersonaConfig]. Merging per-key would let a child ADD a
        persona but never remove one; 'declare the set you want' is the more
        predictable rule and matches how lists behave."""
        assert "personas" not in section_fields(Config)

    def test_merging_without_a_model_treats_everything_as_a_value(self):
        merged, _ = _merge_over({"a": {"x": 1}}, {"a": {"y": 2}}, None)
        assert merged["a"] == {"y": 2}


class TestDocOnlyKeys:
    def test_results_and_notes_do_not_reach_validation(self, configs):
        """Config is extra='forbid', which is right. The experiment's question
        and what it answered still belong WITH the experiment, so they are
        stripped explicitly rather than by loosening the model."""
        from core.config import DOC_ONLY_KEYS, load_config

        p = configs / "experiments" / "documented.yaml"
        write(
            p,
            """
            extends: base-model
            results: |
              3 degenerations, 0 after the change.
            notes: superseded by the balanced arm
            model: {name: documented}
            """,
        )
        assert "results" in DOC_ONLY_KEYS and "notes" in DOC_ONLY_KEYS
        cfg = load_config(p)
        assert cfg.model.name == "documented"

    def test_tier_record_does_not_reach_validation(self, configs):
        """A tier record lives in the config because comments cannot be read
        back: the star and the run's character are data the next scheduler
        wants, and the 2026-07-29 batch had to reconstruct every arm's
        behaviour by grepping run logs."""
        from core.config import DOC_ONLY_KEYS, load_config

        assert "tier" in DOC_ONLY_KEYS
        p = configs / "experiments" / "tiered.yaml"
        write(
            p,
            """
            extends: base-model
            tier:
              status: awaiting_blind_judgement
              stars: null
              judged: null
              observed:
                goals: 6/37
                degeneration: 1 long-cycle abort at ~48min
            model: {name: tiered}
            """,
        )
        cfg = load_config(p)
        assert cfg.model.name == "tiered"
        assert not hasattr(cfg, "tier"), "tier must be stripped before validation"

    def test_judged_and_observed_stay_separate(self, configs):
        """TIER_RUBRIC §7 forbids a judge from seeing the observed half.
        They are sibling keys, never one blob, so a packet builder can hand over
        `judged` without dragging the run telemetry along.

        This test used to ALSO assert `judged is None` and
        `status == "awaiting_blind_judgement"` — true when it was written, and
        obsolete the moment the artifact was scored (2026-07-31, 48/100). That
        pinned a transient state beside a durable invariant.

        It then hardcoded ONE config (laguna-xs-2.1) as its scored example, and
        broke again on 2026-08-03 when that base was repointed to the BF16
        weights and its APEX-measured record moved to configs/archive/ — the
        example moved, the invariant did not. It now sweeps EVERY config,
        archive included, and checks the invariant on each that actually
        carries a judgement. Strictly stronger, and immune to the next repoint.
        """
        import glob

        root = Path(__file__).resolve().parents[1] / "configs"
        scored = []
        for f in sorted(glob.glob(str(root / "**" / "*.yaml"), recursive=True)):
            raw = yaml.safe_load(Path(f).read_text()) or {}
            tier = raw.get("tier")
            if not isinstance(tier, dict) or not tier.get("judged"):
                continue
            scored.append(f)
            name = Path(f).name

            # THE INVARIANT: the operator half is a SIBLING of `judged`, never
            # nested inside it — that nesting is exactly how run telemetry would
            # leak into a judge packet. The key NAME is not the invariant: the
            # sweep found devstral recording its half under `attempted` (a run
            # that failed its tier-3 gate, so "attempted" reads truer than
            # "observed"), which the old single-config test could never see.
            # Both spellings are accepted; nesting is not.
            # Sibling PRESENCE is not the invariant and never was fleet-wide
            # (mistral-medium records a judgement with no telemetry half at
            # all; devstral spells its half `attempted`). The old test asserted
            # presence only because it looked at exactly one config. What §7
            # actually protects is NON-NESTING: the operator half must not live
            # inside `judged`, where a packet builder handing over the
            # judgement would carry the run telemetry with it.
            telemetry = [k for k in ("observed", "attempted") if k in tier]
            for k in telemetry:
                assert not isinstance(tier[k], str), f"{name}.{k} must be a blob"
                assert k not in (
                    tier.get("judged") or {}
                ), f"{name}: {k} is NESTED inside judged — §7 leak"

            # A scored record must carry what §5 and METHODS step 8 require:
            # a rubric version, the judge model, a score, and a star band —
            # a `judged` blob missing these is how a verdict becomes
            # unciteable later. SPELLINGS VARY across the fleet and that is
            # tolerated (the sweep surfaced it; normalising 18 historical
            # records would rewrite verdicts to satisfy a test): the score is
            # `total` or `score`, `stars` and `rubric` sit at either level.
            judged = tier["judged"]
            assert isinstance(judged, dict), f"{name}: judged must be a blob"
            rubric = tier.get("rubric") or judged.get("rubric") or ""
            assert rubric.startswith("TIER_RUBRIC v"), f"{name}: rubric version"
            assert judged.get("judge_model"), f"{name}: §5 judge model"
            # A TIER-3 GATE FAILURE is scored by not being scored: §2/§9.2
            # terminate judgement at the gate, so `scored: false` with a null
            # star band is the correct record, not a missing one.
            gate_failed = (
                judged.get("scored") is False or judged.get("tier3_gate") == "failed"
            )
            if not gate_failed:
                score = judged.get("total", judged.get("score"))
                assert isinstance(score, int), f"{name}: no citable score"
                stars = tier.get("stars", judged.get("stars"))
                assert stars is not None, f"{name}: no star band"

        assert scored, "no scored config found — the sweep is not exercising"


class TestTheDiffIsActuallyVisible:
    """load_config runs at MODULE IMPORT, before the server calls
    logging.basicConfig — so a log call inside it reaches a handlerless logger
    at WARNING and vanishes. The first live boot on an inherited config found
    exactly that: the config resolved correctly and the run aborted anyway,
    because the evidence it resolved was nowhere in the server log.

    Recording the resolution and re-emitting it from the startup path is what
    makes the mitigation real, so it needs a test that does not depend on log
    capture at import time."""

    def test_an_inherited_config_reports_its_base_and_overrides(self, configs):
        from core.config import describe_resolution, load_config

        p = configs / "experiments" / "kid.yaml"
        write(p, "extends: base-model\nmodel: {name: kid, n_ctx: 4096}\n")
        load_config(p)
        line = describe_resolution()
        assert "kid extends base-model" in line
        assert "model.name" in line and "model.n_ctx" in line

    def test_a_self_contained_config_reports_nothing(self, configs):
        """Silence is correct here — a root config has nothing to disclose, and
        a line saying so on every boot is noise."""
        from core.config import describe_resolution, load_config

        load_config(configs / "base-model.yaml")
        assert describe_resolution() is None


class TestSessionStrategyValidation:
    """The session FALLBACK must always be armed (OPEN_TASKS §4).

    `session_turn` picks resident -> full_replay -> legacy save_state. Whether
    resident is granted depends on `memory_can_shift()`, which can only be asked
    of a LOADED model — so at config time a resident request is never a guarantee.
    A config that disarms full_replay is therefore one refused gate away from the
    retired legacy path, and validation must refuse it rather than pass and land
    there silently.
    """

    def test_disarming_the_fallback_is_refused(self, configs):
        from core.config import load_config

        p = configs / "experiments" / "legacy.yaml"
        write(
            p,
            """
            extends: base-model
            model: {name: legacy, session_full_replay: false}
        """,
        )
        with pytest.raises(ValueError, match="retired legacy save_state"):
            load_config(p)

    def test_requesting_resident_does_not_excuse_disarming_it(self, configs):
        """THE THIRD BRANCH. This is the dangerous config: resident is requested,
        the gate refuses it (iSWA without swa_full, or recurrent), and there is
        no full_replay left to catch the turn. It must not pass validation."""
        from core.config import load_config

        p = configs / "experiments" / "resident_no_fallback.yaml"
        write(
            p,
            """
            extends: base-model
            model:
              name: resident-no-fallback
              resident_seq_cache: true
              session_full_replay: false
        """,
        )
        with pytest.raises(ValueError, match="can_shift gate may"):
            load_config(p)

    def test_the_refusal_names_the_fix(self, configs):
        from core.config import load_config

        p = configs / "experiments" / "legacy2.yaml"
        write(
            p,
            """
            extends: base-model
            model: {name: legacy2, session_full_replay: false}
        """,
        )
        with pytest.raises(ValueError, match="Set session_full_replay: true"):
            load_config(p)

    def test_the_default_is_already_safe(self, configs):
        """Nothing needs to be written for a config to be safe — which is why no
        shipped config was refused when this validator landed."""
        from core.config import load_config

        p = configs / "experiments" / "quiet.yaml"
        write(
            p,
            """
            extends: base-model
            model: {name: quiet}
        """,
        )
        assert load_config(p).model.session_full_replay is True

    def test_resident_plus_armed_fallback_is_the_target_shape(self, configs):
        from core.config import load_config

        p = configs / "experiments" / "good.yaml"
        write(
            p,
            """
            extends: base-model
            model:
              name: good
              resident_seq_cache: true
              session_full_replay: true
              swa_full: true
              kv_unified: true
        """,
        )
        cfg = load_config(p)
        assert cfg.model.resident_seq_cache and cfg.model.session_full_replay
