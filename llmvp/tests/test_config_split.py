"""A split streamed model's config: the switch and its fields (core/config.py THE SPLIT; 2026-12-22).

The operator, 2026-12-22: "if a config defines a multiple machines, we need to make all members be present to run
the config. Design wise, I don't want to see a departure from normal LLMvp handling. An optional config field turns
on the logic in python and flip other fields to required when on. The config knows what the user wants, python
know how to make it happen."

So ``model.moe_stream_split`` is the switch: unset, none of its fields may be stated; set, the listen address,
members, member models and placement are required, and every value is checked when the config loads (Config._validate_the_split), each
refusal naming its field. ``ModelConfig.split`` is the one reader of the fields: the loader's options
(inference/load_options.py), a member finding its own entry in the config every machine reads
(``Split.member_here``), and the catalog (R5, tests/test_config_catalog_rules.py). The backend refuses a split
config on a bundle without the split (capability moe_split) before the model loads, here on the suite's fake
bundle; with the capability it asks every member first (tests/test_split_link.py). The example config is tests/fixtures/mimo-v2.6-pro-split.yaml.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import re
import shutil
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

import core.config as C
from conftest import SPLIT_LISTEN_AT as LISTEN
from conftest import SPLIT_MEMBER as MEMBER
from conftest import SPLIT_MEMBER_MODEL as MEMBER_MODEL
from conftest import split_raw as _raw
from core.config import Config

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "mimo-v2.6-pro-split.yaml"


def _refused(raw) -> str:
    with pytest.raises(ValidationError) as err:
        Config(**raw)
    return str(err.value)


# ── what loads ───────────────────────────────────────────────────────────────


def test_a_split_config_loads_and_reads_as_one_split():
    split = Config(**_raw()).model.split
    assert split.mode == "activations"
    assert [(m.index, str(m.address), m.model) for m in split.members] == [
        (0, MEMBER, Path(MEMBER_MODEL))
    ]
    assert (str(split.listen_address), split.listen_port) == ("192.0.2.10", 9900)
    assert split.listen == LISTEN
    # relative to the LLMVP directory, as both machines' checkouts hold it
    assert split.placement == C.BASE_DIR / "split_placements" / "mimo.json"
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


def test_an_ipv6_split_keeps_its_brackets_where_a_port_follows():
    from inference.load_options import model_options

    model = Config(
        **_raw(
            moe_stream_split_members=["2001:db8::20"],
            **{C.SPLIT_LISTEN: "[2001:db8::10]:9900"},
        )
    ).model
    assert model.split.members[0].address == ipaddress.ip_address("2001:db8::20")
    assert model.split.listen == "[2001:db8::10]:9900"
    assert model_options(model)["moe_stream_split_members"] == "[2001:db8::20]:9900"


def test_the_listen_fields_name_is_a_field_of_the_schema():
    """Every reader takes the name from SPLIT_LISTEN; the declaration must follow a rename."""
    assert C.SPLIT_LISTEN in C.ModelConfig.model_fields
    assert C.SPLIT_LISTEN in C.SPLIT_REQUIRED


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
        (C.SPLIT_LISTEN, LISTEN),
        ("moe_stream_split_members", [MEMBER]),
        ("moe_stream_split_member_models", [MEMBER_MODEL]),
        ("moe_stream_split_placement", "./split_placements/mimo.json"),
        ("moe_stream_split_deadline_ms", 2000),
        ("moe_stream_split_follow", True),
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
        f"model.{C.SPLIT_LISTEN}, model.moe_stream_split_members, model.moe_stream_split_member_models, "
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
        f"needs model.{C.SPLIT_LISTEN}, model.moe_stream_split_members, model.moe_stream_split_member_models, "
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


# ── the member's set follows the session: a switch of its own ────────────────


@pytest.mark.parametrize("stated, on", [(None, True), (True, True), (False, False)])
def test_the_members_set_follows_unless_the_config_says_false(stated, on):
    from inference.load_options import model_options

    model = Config(**_raw(moe_stream_split_follow=stated)).model
    assert model.split.follow is on
    # off, no option at all: a bundle with the split may not know it
    assert model_options(model).get("moe_stream_split_follow") is (True if on else None)


def test_a_set_that_follows_needs_the_member_to_evaluate(monkeypatch):
    """weights is not built; once it is, its member evaluates nothing and has no set to move."""
    monkeypatch.setattr(C, "SPLIT_MODES_BUILT", ("activations", "weights"))
    assert Config(**_raw(moe_stream_split="weights")).model.split.follow is False
    said = _refused(_raw(moe_stream_split="weights", moe_stream_split_follow=True))
    assert (
        "model.moe_stream_split_follow: true needs model.moe_stream_split: activations, not 'weights'"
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
        ("mac.local", "is not an IP address"),
        # the shape before the ruling that the member dials: the port is the primary's
        ("192.0.2.20:9900", "is not an IP address"),
        ("[2001:db8::20]", "is not an IP address"),
        ("0.0.0.0", "is the wildcard address: a member connects from one address"),
        ("::", "is the wildcard address"),
    ],
)
def test_a_member_that_is_not_an_address_is_refused_naming_it(member, says):
    said = _refused(_raw(moe_stream_split_members=[member]))
    assert f"model.moe_stream_split_members[0]: {member!r} {says}" in said
    if ":9900" in member:
        assert (
            f"the port is the one the primary listens on, model.{C.SPLIT_LISTEN}"
            in said
        )


@pytest.mark.parametrize(
    "listen, says",
    [
        ("rig.local:9900", "names 'rig.local', which is not an IP address"),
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
def test_a_listen_address_that_is_not_one_is_refused_naming_it(listen, says):
    said = _refused(_raw(**{C.SPLIT_LISTEN: listen}))
    assert f"model.{C.SPLIT_LISTEN}: {listen!r} {says}" in said


def test_an_address_named_twice_is_refused():
    """A member finds its entry by its address: two entries with one address could not be told apart."""
    said = _refused(
        _raw(
            moe_stream_split_members=[MEMBER, MEMBER],
            moe_stream_split_member_models=[MEMBER_MODEL, MEMBER_MODEL],
        )
    )
    assert (
        "model.moe_stream_split_members names 192.0.2.20 twice ('192.0.2.20', '192.0.2.20')"
        in said
    )


def test_more_than_one_member_is_refused_as_not_built():
    said = _refused(
        _raw(
            moe_stream_split_members=[MEMBER, "192.0.2.21"],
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
        match=r"this machine is no member of the split: .*192\.0\.2\.20",
    ):
        split.member_here(["127.0.0.1", "198.51.100.7"])


def test_a_machine_that_holds_two_members_addresses_is_refused():
    """More than one member is not built; once it is, one machine is still one member."""
    one = Config(**_raw()).model.split
    two = C.Split(
        one.mode,
        one.listen_address,
        one.listen_port,
        (
            one.members[0],
            C.SplitMember(1, ipaddress.ip_address("192.0.2.21"), Path(MEMBER_MODEL)),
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
        # the tree's form: the address the member connects from, the port listened on here
        "moe_stream_split_members": "192.0.2.20:9900",
        "moe_stream_split_placement": str(
            C.BASE_DIR / "split_placements" / "mimo.json"
        ),
        "moe_stream_split_deadline_ms": 500,
        "moe_stream_split_follow": True,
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
    """A bundle built before the split: refused before the model loads and before any member is asked, naming the
    capability, and never served unsplit."""
    from ouro_llama import UnsupportedOption

    monkeypatch.delenv("LLAMA_TEST_KNOB", raising=False)
    raw = _raw(ouro_env={"LLAMA_TEST_KNOB": "7"})
    with pytest.raises(UnsupportedOption) as err:
        _load(monkeypatch, raw)
    said = str(err.value)
    assert ouro_test_binding.bundle.asked == ["moe_split"]
    assert said.startswith(
        "t: model.moe_stream_split 'activations' needs a bundle with the split (capability moe_split, the shim's "
        "OURO_CAP_MOE_SPLIT), and this process's bundle test-binding (test-binding @ -) does not have it."
    )
    assert "A split config never runs unsplit" in said
    # refused before the loader's environment was set
    import os

    assert "LLAMA_TEST_KNOB" not in os.environ


def test_a_set_that_follows_is_refused_on_a_bundle_whose_split_cannot_move_it(
    monkeypatch, ouro_test_binding
):
    """A bundle with the split and without its newer capability: refused naming that one, never served on a fixed set."""
    from inference import split_link
    from ouro_llama import UnsupportedOption

    monkeypatch.setattr(split_link, "preflight", lambda *a: pytest.fail("asked"))
    bundle = ouro_test_binding.bundle
    bundle.caps = {"moe_split"}
    with pytest.raises(UnsupportedOption) as err:
        _load(monkeypatch, _raw())
    said = str(err.value)
    assert said.startswith(
        f"t: {C.SPLIT_FOLLOWS}, which needs a bundle whose split can move the member's set "
        "(capability moe_split_follow, the shim's OURO_CAP_MOE_SPLIT_FOLLOW), and this process's bundle "
        "test-binding (test-binding @ -) does not have it."
    )
    assert said.endswith(C.SPLIT_FIXED_REMEDY)
    model = Config(**_raw()).model
    bundle.caps = {"moe_split", "moe_split_follow"}
    assert split_link.bundle_with_the_split(model) is bundle
    # a fixed set asks for the split alone
    bundle.caps, bundle.asked = {"moe_split"}, []
    fixed = Config(**_raw(moe_stream_split_follow=False)).model
    assert split_link.bundle_with_the_split(fixed) is bundle
    assert bundle.asked == ["moe_split"]


def test_a_split_config_loads_with_its_options_once_the_members_answered(
    monkeypatch, ouro_test_binding
):
    from inference import split_link

    asked: list = []
    answer = split_link.MemberAnswer(
        Config(**_raw()).model.split.members[0],
        split_link.split_wire.Ready(1, 8, 7, 1, 1 << 30, "a build", "a device"),
        1.0,
        1.0,
    )
    monkeypatch.setattr(
        split_link, "preflight", lambda cfg, bundle: asked.append(bundle) or answer
    )
    ouro_test_binding.bundle.caps = {"moe_split", "moe_split_follow"}
    seen = _load(monkeypatch, _raw())
    assert asked == [ouro_test_binding.bundle]
    assert seen["path"] == "/tmp/t.gguf"
    assert seen["model_options"]["moe_stream_split"] == "activations"


def test_a_config_without_the_switch_never_asks_for_the_split(
    monkeypatch, ouro_test_binding
):
    seen = _load(monkeypatch, _raw(drop=C.SPLIT_FIELDS + ("moe_stream_split",)))
    assert seen["model_options"]["moe_stream"] is True
    assert ouro_test_binding.bundle.asked == []


def test_the_split_capability_is_a_bit_of_the_shims():
    """The capability is the shim's (ouro_llama.h, beside OURO_CAP_MOE_STREAM), set where the tree has both the
    options and the functions; tests/test_ouro_llama.py holds the Python table to the header.
    """
    from ouro_llama._lib import CAPS

    assert CAPS["moe_split"] == 1 << 16
    header = (C.BASE_DIR / "ouro_llama" / "shim" / "ouro_llama.h").read_text()
    assert "#define OURO_CAP_MOE_SPLIT      (1ull << 16)" in header
    shim = (C.BASE_DIR / "ouro_llama" / "shim" / "ouro_llama.cpp").read_text()
    assert (
        "#if OURO_HAVE_LLAMA_EXT && OURO_HAVE_FN_llama_moe_split_report\n"
        "    if constexpr (has_moe_stream_split<llama_model_params>) c |= OURO_CAP_MOE_SPLIT;"
    ) in shim
    cmake = (C.BASE_DIR / "ouro_llama" / "shim" / "CMakeLists.txt").read_text()
    assert "llama_moe_split_report" in cmake, "the function check the #if reads"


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
    assert str(cfg.model.split.members[0].address) == MEMBER
    assert cfg.model.split.listen == LISTEN
    assert (
        cfg.model.split.placement
        == C.BASE_DIR / "split_placements" / "mimo-v2.6-pro-rl.b17072674360.96g.json"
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


def test_the_shipped_split_config_names_its_committed_placement():
    """configs/mimo-v2.6-pro/mimo-v2.6-pro-split.yaml: the base unchanged but for the split, one stream, and a placement
    file whose content is what its hash names (the boot refuses an edited one). Until 2026-12-26 the split had a bundle
    of its own; since the one streaming bundle the base names it too.
    """
    from inference.split_placement import read_placement

    cfg = C.load_named_config("mimo-v2.6-pro-split")
    base = C.load_named_config("mimo-v2.6-pro")
    assert base.model.split is None
    assert cfg.model.ouro_bundle == base.model.ouro_bundle == "moe-stream-split"
    assert cfg.model.ouro_env == base.model.ouro_env
    assert (
        Path(cfg.model.path).name == Path(base.model.path).name
    )  # one model, wherever its copy is
    assert cfg.resources.max_concurrent_requests == 1
    placement = read_placement(cfg.model.split.placement)
    assert placement.mode == cfg.model.split.mode
    assert len(placement.member_experts) == len(cfg.model.split.members)


def test_the_shipped_splits_variants_change_one_thing_each():
    """The split follows without saying so; -fixed is it with the field false, -lean05 (the served one) with the lean, both on
    the split's own bundle. That the placement has the table is the catalog's (R5), on the live files.
    """
    split = C.load_named_config("mimo-v2.6-pro-split")
    assert split.model.moe_stream_split_follow is None and split.model.split.follow
    for name, key, value in (
        ("mimo-v2.6-pro-split-fixed", "moe_stream_split_follow", False),
        ("mimo-v2.6-pro-split-lean05", "moe_stream_lean", 0.5),
    ):
        variant = C.load_named_config(name).model_dump()
        whole = split.model_dump()
        assert variant["model"].pop(key) == value and whole["model"].pop(key) is None
        assert variant["model"].pop("name") == name
        whole["model"].pop("name")
        assert variant == whole


def test_the_follow_option_is_of_the_type_the_shim_takes():
    """The shim refuses an option set through another type's function (OURO_ERR_BAD_VALUE), and the binding picks the
    function by the Python value's type: a mismatch is a boot that fails on the real bundle only.
    """
    from inference.load_options import model_options

    shim = (C.BASE_DIR / "ouro_llama" / "shim" / "ouro_llama.cpp").read_text()
    declared = re.findall(r'F_(\w+)\("moe_stream_split_follow"', shim)
    sent = model_options(Config(**_raw(moe_stream_split_follow=True)).model)
    assert declared == [type(sent["moe_stream_split_follow"]).__name__.upper()]


# ── the placement files ──────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "path", sorted((C.BASE_DIR / "split_placements").iterdir()), ids=lambda p: p.name
)
def test_a_placement_file_is_named_by_its_model(path):
    """<the model's name>.<its fingerprint's start>.<the budget>g.json: two models of one shape, a model and the same one with
    another always-on part, are not confused by a glance at a config. The boot compares the whole fingerprint.
    """
    from inference.split_placement import read_placement

    placement = read_placement(path)
    _name, fp, budget, end = path.name.rsplit(".", 3)
    assert placement.model_fingerprint.startswith(f"sha256:{fp}") and len(fp) == 12
    budget_bytes = json.loads(path.read_text())["budget"]["bytes"]
    assert (budget, end) == (f"{budget_bytes >> 30}g", "json")
