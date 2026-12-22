"""A split streamed model's config: the switch and its fields (core/config.py THE SPLIT; 2026-12-22).

The operator, 2026-12-22: "if a config defines a multiple machines, we need to make all members be present to run
the config. Design wise, I don't want to see a departure from normal LLMvp handling. An optional config field turns
on the logic in python and flip other fields to required when on. The config knows what the user wants, python
know how to make it happen."

So ``model.moe_stream_split`` is the switch: unset, none of its fields may be stated; set, members, member models
and placement are required, and every value is checked when the config loads (Config._validate_the_split), each
refusal naming its field. ``ModelConfig.split`` is the one reader of the five fields: the loader's options
(inference/load_options.py), a member finding its own entry in the config every machine reads
(``Split.member_here``), and the catalog (R5, tests/test_config_catalog_rules.py). The backend refuses a split
config on a bundle without the split (capability moe_split) before the model loads: no bundle has it yet, so the
test runs against the suite's fake bundle. The example config is tests/fixtures/mimo-v2.6-pro-split.yaml.
"""

from __future__ import annotations

import copy
import ipaddress
import logging
import shutil
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

import core.config as C
from core.config import Config

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "mimo-v2.6-pro-split.yaml"

MEMBER = "192.0.2.20:9900"  # a documentation address (RFC 5737)
MEMBER_MODEL = "/models/mimo/MiMo-00001-of-00007.gguf"
SPLIT = {
    "moe_stream_split": "activations",
    "moe_stream_split_members": [MEMBER],
    "moe_stream_split_member_models": [MEMBER_MODEL],
    "moe_stream_split_placement": "./data/mimo.split-96g.json",
}

#: a streamed model as the split needs it (a named bundle, one stream), without the switch
_STREAMED = {
    "cache_strategy": "windowed_batched",
    "model": {
        "name": "t",
        "family": "chatml",
        "path": "/tmp/t.gguf",
        "n_ctx": 4096,
        "n_gpu_layers": -1,
        "seed": -1,
        "verbose": False,
        "swa_full": False,
        "ouro_bundle": "moe-stream-ds41",
        "moe_stream": True,
        "moe_stream_slots": 12,
    },
    "prompt": {},
    "generation": {},
    "knowledge": {"tokens_bin": "./data/t.tokens.bin", "token_limit": 1024},
    "resources": {"cpu_threads": 2, "max_concurrent_requests": 1},
    "logging": {"enabled": False},
}


def _raw(drop=(), resources=None, **model) -> dict:
    """The streamed config with the split's fields (SPLIT) less the keys in ``drop``, and ``model`` over them."""
    raw = copy.deepcopy(_STREAMED)
    raw["model"].update(SPLIT)
    for key in drop:
        raw["model"].pop(key, None)
    raw["model"].update(model)
    raw["resources"].update(resources or {})
    return raw


def _refused(raw) -> str:
    with pytest.raises(ValidationError) as err:
        Config(**raw)
    return str(err.value)


# ── what loads ───────────────────────────────────────────────────────────────


def test_a_split_config_loads_and_reads_as_one_split():
    split = Config(**_raw()).model.split
    assert split.mode == "activations"
    assert [(m.index, str(m.address), m.port, m.model) for m in split.members] == [
        (0, "192.0.2.20", 9900, Path(MEMBER_MODEL))
    ]
    assert split.members[0].endpoint == MEMBER
    # relative to the LLMVP directory, as both machines' checkouts hold it
    assert split.placement == C.BASE_DIR / "data" / "mimo.split-96g.json"
    assert split.deadline_ms == C.SPLIT_DEADLINE_MS == 2000


def test_the_stated_deadline_and_an_absolute_placement_are_read_as_stated():
    split = Config(
        **_raw(
            moe_stream_split_deadline_ms=C.SPLIT_DEADLINE_MS_FLOOR,
            moe_stream_split_placement="/srv/placements/mimo.json",
        )
    ).model.split
    assert split.deadline_ms == 100
    assert split.placement == Path("/srv/placements/mimo.json")


def test_an_ipv6_member_is_written_in_brackets():
    split = Config(**_raw(moe_stream_split_members=["[2001:db8::20]:9900"])).model.split
    assert split.members[0].address == ipaddress.ip_address("2001:db8::20")
    assert split.members[0].endpoint == "[2001:db8::20]:9900"


def test_without_the_switch_there_is_no_split():
    raw = _raw(drop=C.SPLIT_FIELDS + ("moe_stream_split",))
    assert Config(**raw).model.split is None
    # what a config dump carries (every field, None for each unset one) loads again
    dumped = Config(**raw).model_dump(mode="json")
    assert Config.model_validate(dumped).model.split is None


# ── the switch: its fields need it ───────────────────────────────────────────


@pytest.mark.parametrize(
    "field, value",
    [
        ("moe_stream_split_members", [MEMBER]),
        ("moe_stream_split_member_models", [MEMBER_MODEL]),
        ("moe_stream_split_placement", "./data/mimo.split-96g.json"),
        ("moe_stream_split_deadline_ms", 2000),
    ],
)
def test_a_split_field_without_the_switch_is_refused_naming_it(field, value):
    raw = _raw(drop=C.SPLIT_FIELDS + ("moe_stream_split",), **{field: value})
    said = _refused(raw)
    assert (
        f"model.{field} needs model.moe_stream_split, the switch: unset, the model runs on this machine "
        "alone and no moe_stream_split_* field is read. Set the switch, or remove it"
    ) in said


def test_every_split_field_without_the_switch_is_named_at_once():
    said = _refused(_raw(drop=("moe_stream_split",), moe_stream_split_deadline_ms=2000))
    assert (
        "model.moe_stream_split_members, model.moe_stream_split_member_models, "
        "model.moe_stream_split_placement, model.moe_stream_split_deadline_ms need model.moe_stream_split"
    ) in said
    assert "or remove them" in said


def test_a_stated_null_is_no_field():
    """A null is the field's default: a variant may state one, as for any key that takes null."""
    raw = _raw(
        drop=C.SPLIT_FIELDS, moe_stream_split=None, **dict.fromkeys(C.SPLIT_FIELDS)
    )
    assert Config(**raw).model.split is None


# ── the switch: what it needs ────────────────────────────────────────────────


def test_the_switch_needs_a_streamed_model():
    said = _refused(_raw(moe_stream=False))
    assert (
        "model.moe_stream_split 'activations' needs model.moe_stream: true: a split serves a streamed "
        "model's routed experts from a second machine"
    ) in said


def test_weights_is_declared_and_refused_until_its_loader_is_built():
    assert "weights" in C.SplitMode.__args__ and "weights" not in C.SPLIT_MODES_BUILT
    said = _refused(_raw(moe_stream_split="weights"))
    assert "model.moe_stream_split 'weights' is not built yet" in said
    assert "activations is what a split runs" in said


def test_a_mode_that_is_not_declared_is_refused_naming_the_field():
    said = _refused(_raw(moe_stream_split="layers"))
    assert "model.moe_stream_split" in said
    assert "'activations' or 'weights'" in said


@pytest.mark.parametrize("field", C.SPLIT_REQUIRED)
def test_the_switch_without_a_required_field_is_refused_naming_it(field):
    said = _refused(_raw(drop=(field,)))
    assert (
        f"model.moe_stream_split 'activations' needs model.{field}: required once the switch is set"
        in said
    )


def test_the_switch_without_its_fields_names_each():
    said = _refused(_raw(drop=C.SPLIT_REQUIRED))
    assert (
        "needs model.moe_stream_split_members, model.moe_stream_split_member_models, "
        "model.moe_stream_split_placement: required once the switch is set"
    ) in said


def test_the_switch_needs_its_bundle_named():
    said = _refused(_raw(ouro_bundle=None))
    assert (
        "model.moe_stream_split 'activations' needs model.ouro_bundle: the bundle with the split "
        "(capability moe_split) named, not left to the machine's default"
    ) in said


@pytest.mark.parametrize(
    "streams, shown", [(2, "not 2"), (None, "not None (unset: 128 seats)")]
)
def test_the_switch_needs_one_stream(streams, shown):
    said = _refused(_raw(resources={"max_concurrent_requests": streams}))
    assert (
        f"needs resources.max_concurrent_requests: 1, {shown}: a split serves one stream"
        in said
    )


# ── the members ──────────────────────────────────────────────────────────────


def test_an_empty_member_list_is_refused():
    assert (
        "model.moe_stream_split_members is empty: name each member machine"
        in _refused(_raw(moe_stream_split_members=[]))
    )


@pytest.mark.parametrize(
    "member, says",
    [
        ("mac.local:9900", "names 'mac.local', which is not an IP address"),
        ("192.0.2.20", "is not <IP address>:<port>"),
        (":9900", "is not <IP address>:<port>"),
        ("192.0.2.20:0", "has port '0': a port is 1-65535"),
        ("192.0.2.20:65536", "has port '65536': a port is 1-65535"),
        ("192.0.2.20:http", "has port 'http': a port is 1-65535"),
        ("2001:db8::20:9900", "is an IPv6 address without brackets"),
        ("[192.0.2.20]:9900", "puts an IPv4 address in brackets"),
        ("0.0.0.0:9900", "is the wildcard address"),
        ("[::]:9900", "is the wildcard address"),
    ],
)
def test_a_member_that_is_not_an_address_and_port_is_refused_naming_it(member, says):
    said = _refused(_raw(moe_stream_split_members=[member]))
    assert f"model.moe_stream_split_members[0]: {member!r} {says}" in said


def test_an_address_named_twice_is_refused():
    """A member finds its entry by its address: two entries with one address could not be told apart."""
    said = _refused(
        _raw(
            moe_stream_split_members=[MEMBER, "192.0.2.20:9901"],
            moe_stream_split_member_models=[MEMBER_MODEL, MEMBER_MODEL],
        )
    )
    assert (
        "model.moe_stream_split_members names 192.0.2.20 twice ('192.0.2.20:9900', '192.0.2.20:9901')"
        in said
    )


def test_more_than_one_member_is_refused_as_not_built():
    said = _refused(
        _raw(
            moe_stream_split_members=[MEMBER, "192.0.2.21:9900"],
            moe_stream_split_member_models=[MEMBER_MODEL, MEMBER_MODEL],
        )
    )
    assert (
        "model.moe_stream_split_members names 2 members: more than 1 is not built yet"
        in said
    )


@pytest.mark.parametrize("models", [[], [MEMBER_MODEL, MEMBER_MODEL]])
def test_member_models_are_one_a_member(models):
    said = _refused(_raw(moe_stream_split_member_models=models))
    assert (
        f"model.moe_stream_split_member_models has {len(models)} entries for 1 member(s)"
        in said
    )


@pytest.mark.parametrize("path", ["models/mimo.gguf", "~/models/mimo.gguf"])
def test_a_member_model_is_an_absolute_path_on_that_member(path):
    said = _refused(_raw(moe_stream_split_member_models=[path]))
    assert (
        f"model.moe_stream_split_member_models[0] {path!r} is not an absolute path: it is read on that "
        "member, not here"
    ) in said


@pytest.mark.parametrize("deadline", [99, 0, -1])
def test_a_deadline_below_the_floor_is_refused(deadline):
    said = _refused(_raw(moe_stream_split_deadline_ms=deadline))
    assert f"model.moe_stream_split_deadline_ms {deadline} is below 100" in said


# ── one config, every machine: a member finds its entry ──────────────────────


def test_a_member_finds_its_entry_by_its_own_address():
    split = Config(**_raw()).model.split
    assert split.member_here(["127.0.0.1", "192.0.2.20", "fe80::1"]) == split.members[0]


def test_a_machine_that_holds_no_members_address_is_refused():
    """The primary reads the same config and is in no entry; a member started on the wrong machine is refused."""
    split = Config(**_raw()).model.split
    with pytest.raises(
        C.SplitMembershipError,
        match=r"this machine is no member of the split: .*192\.0\.2\.20:9900",
    ):
        split.member_here(["127.0.0.1", "198.51.100.7"])


def test_a_machine_that_holds_two_members_addresses_is_refused():
    """More than one member is not built; once it is, one machine is still one member."""
    one = Config(**_raw()).model.split
    two = C.Split(
        one.mode,
        (
            one.members[0],
            C.SplitMember(
                1, ipaddress.ip_address("192.0.2.21"), 9900, Path(MEMBER_MODEL)
            ),
        ),
        one.placement,
        one.deadline_ms,
    )
    with pytest.raises(C.SplitMembershipError, match="a member is one machine"):
        two.member_here(["192.0.2.20", "192.0.2.21"])


# ── the loader's options ─────────────────────────────────────────────────────


def test_the_split_reaches_the_model_options():
    from inference.load_options import model_options

    mo = model_options(Config(**_raw(moe_stream_split_deadline_ms=500)).model)
    assert {k: v for k, v in mo.items() if k.startswith("moe_stream_split")} == {
        "moe_stream_split": "activations",
        "moe_stream_split_members": MEMBER,
        "moe_stream_split_placement": str(C.BASE_DIR / "data" / "mimo.split-96g.json"),
        "moe_stream_split_deadline_ms": 500,
    }
    # each member loads its own weights: not this machine's loader's business
    assert MEMBER_MODEL not in map(str, mo.values())


def test_an_unstated_deadline_reaches_the_loader_as_the_default():
    """The loader gets the deadline in force, never a None (an option set to None is not passed at all, and the
    loader would fall back to a default of its own)."""
    from inference.load_options import model_options

    mo = model_options(Config(**_raw()).model)
    assert mo["moe_stream_split_deadline_ms"] == C.SPLIT_DEADLINE_MS == 2000


def test_a_config_without_the_switch_passes_no_split_option():
    from inference.load_options import model_options

    mo = model_options(
        Config(**_raw(drop=C.SPLIT_FIELDS + ("moe_stream_split",))).model
    )
    assert mo["moe_stream"] is True
    assert not [k for k in mo if k.startswith("moe_stream_split")]


@pytest.mark.parametrize("streamed", [True, False])
def test_a_settings_table_cannot_state_the_switch(streamed):
    """The gate tables (onboarding/gate_models.py) are mappings, unvalidated; a split is a config's, read by
    ModelConfig.split. A table that states the switch is refused, streamed or not, never served unsplit.
    """
    from inference.load_options import model_options

    table = {
        "n_gpu_layers": -1,
        "moe_stream": streamed,
        "moe_stream_split": "activations",
    }
    with pytest.raises(ValueError, match="read from a config's model section"):
        model_options(table)


# ── the boot: a bundle without the split refuses the config ──────────────────


def _load(monkeypatch, raw) -> dict:
    """The backend's primary load on ``raw``; what reached the model (nothing when refused)."""
    from inference import llama_compat
    from inference.backends.llama_cpp_backend import LlamaCppBackend

    seen: dict = {}

    def recording(path, model_options, context_options=None, **kw):
        seen.update(path=path, model_options=model_options)

    monkeypatch.setattr(llama_compat, "llama_class", lambda: recording)
    LlamaCppBackend(Config(**raw))._create_primary_instance()
    return seen


def test_a_split_config_is_refused_on_a_bundle_without_the_split(
    monkeypatch, ouro_test_binding
):
    """No bundle has the split yet (2026-12-22), so this is every split config's boot today: refused before the
    model loads, naming the capability, and never served unsplit."""
    from ouro_llama import UnsupportedOption

    asked: list = []
    ouro_test_binding.bundle.has = lambda cap: asked.append(cap) or False
    monkeypatch.delenv("LLAMA_TEST_KNOB", raising=False)
    raw = _raw(ouro_env={"LLAMA_TEST_KNOB": "7"})
    with pytest.raises(UnsupportedOption) as err:
        _load(monkeypatch, raw)
    said = str(err.value)
    assert asked == ["moe_split"]
    assert said.startswith(
        "t: model.moe_stream_split 'activations' needs a bundle with the split (capability moe_split, the shim's "
        "OURO_CAP_MOE_SPLIT), and this process's bundle test-binding (test-binding @ -) does not have it."
    )
    assert "A split config never runs unsplit" in said
    # refused before the loader's environment was set
    import os

    assert "LLAMA_TEST_KNOB" not in os.environ


def test_a_split_config_loads_with_its_options_on_a_bundle_with_the_split(
    monkeypatch, ouro_test_binding
):
    ouro_test_binding.bundle.has = lambda cap: cap == "moe_split"
    seen = _load(monkeypatch, _raw())
    assert seen["path"] == "/tmp/t.gguf"
    assert seen["model_options"]["moe_stream_split"] == "activations"
    assert seen["model_options"]["moe_stream_split_members"] == MEMBER


def test_a_config_without_the_switch_never_asks_for_the_split(
    monkeypatch, ouro_test_binding
):
    """The fake bundle answers no capability: a config without the switch boots without asking."""
    assert not hasattr(ouro_test_binding.bundle, "has")
    seen = _load(monkeypatch, _raw(drop=C.SPLIT_FIELDS + ("moe_stream_split",)))
    assert seen["model_options"]["moe_stream"] is True


def test_the_split_capability_is_a_bit_of_the_shims():
    """The capability is the shim's (ouro_llama.h, beside OURO_CAP_MOE_STREAM): reserved, set by no shim yet;
    tests/test_ouro_llama.py holds the Python table to the header."""
    from ouro_llama._lib import CAPS

    assert CAPS["moe_split"] == 1 << 16
    header = (C.BASE_DIR / "ouro_llama" / "shim" / "ouro_llama.h").read_text()
    assert "#define OURO_CAP_MOE_SPLIT      (1ull << 16)" in header
    shim = (C.BASE_DIR / "ouro_llama" / "shim" / "ouro_llama.cpp").read_text()
    assert (
        "OURO_CAP_MOE_SPLIT" not in shim
    ), "a shim that sets it serves the split: these tests move with it"


# ── the example config ───────────────────────────────────────────────────────


def test_the_example_loads_through_the_real_loader_beside_its_base(tmp_path):
    """tests/fixtures/mimo-v2.6-pro-split.yaml, placed beside the live MiMo-V2.6-Pro family it extends: the
    loader's own chain and merge, then the schema. It keeps everything of the base and adds the split.
    """
    root = tmp_path / "configs"
    shutil.copytree(C.CONFIGS_DIR / "mimo-v2.6-pro", root / "mimo-v2.6-pro")
    shutil.copy(FIXTURE, root / "mimo-v2.6-pro" / FIXTURE.name)
    cfg = C.load_named_config("mimo-v2.6-pro-split", root=root)
    base = C.load_named_config("mimo-v2.6-pro", root=root)
    assert cfg.model.split.members[0].endpoint == MEMBER
    assert (
        cfg.model.split.placement
        == C.BASE_DIR / "data" / "mimo-v2.6-pro.split-96g.json"
    )
    assert base.model.split is None
    assert (
        cfg.model.path == base.model.path and cfg.model.ouro_env == base.model.ouro_env
    )
    raw, _base, _ovr = C._resolve_raw_config(
        root / "mimo-v2.6-pro" / FIXTURE.name, logging.getLogger("t"), root=root
    )
    assert set(raw["model"]) - set(
        yaml.safe_load((root / "mimo-v2.6-pro" / "mimo-v2.6-pro.yaml").read_text())[
            "model"
        ]
    ) == {
        "moe_stream_split",
        *C.SPLIT_REQUIRED,
    }


def test_no_shipped_config_is_the_example():
    """The example is a fixture: no bundle serves a split, so no config with the switch is in the catalog."""
    assert not list(C.CONFIGS_DIR.rglob(FIXTURE.name))
