"""The roles block (agent/roles.py): which model, and which host, serves each
corpus role that is not a lane; defaults reproduce the code's former literals,
the fleet's `roles` block overrides them, live through a fleet patch."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent.roles import ROLE_DEFAULTS, role, validate
from agent.scheduler import fleet as F

_HOSTS = {"local": {"model": "m", "models": {"m": {"drains": ["curate"]}}},
          "box2": {"endpoint": "http://box2:8008/graphql", "model": "o",
                   "models": {"o": {"drains": ["ocr"]}}}}  # fmt: skip


def test_the_defaults_are_the_former_literals():
    assert role("corpus_judge")["model"] == "boss-sonnet"
    assert role("reader")["model"] == "boss-sonnet-reader"
    assert role("ocr_restore") == {"model": "boss-opus", "daily_cap": 150}
    assert role("ocr_arbiter") == {"model": "boss-opus", "daily_cap": 60}
    assert role("ocr_loop_reader") == {
        "host": "box",
        "model": "ovis-ocr2-3060",
        "endpoint": "",
    }
    assert role("vl_ocr") == {"backend": "llmvp", "model": "paddle-ocr-vl"}
    assert role("figure_reader") == {"backend": "llmvp", "mlx_model": ""}


def test_the_fleet_block_overrides_a_role_key_by_key():
    fleet = {"hosts": _HOSTS, "lanes": {}, "roles": {"ocr_restore": {"daily_cap": 10}}}
    fx = SimpleNamespace(_fleet=fleet)
    assert role("ocr_restore", fx) == {"model": "boss-opus", "daily_cap": 10}
    assert (
        role("ocr_restore", SimpleNamespace(config=SimpleNamespace(fleet=fleet)))[
            "daily_cap"
        ]
        == 10
    )
    assert role("ocr_restore", fleet)["daily_cap"] == 10


def test_an_invalid_roles_block_is_named():
    errs = validate({"judge": {}, "vl_ocr": {"backend": "onnx", "colour": "red"},
                     "ocr_arbiter": {"daily_cap": "many"}, "ocr_loop_reader": {"host": "mac"}},
                    _HOSTS)  # fmt: skip
    assert len(errs) == 5, errs
    fleet = {"hosts": _HOSTS, "lanes": {}, "roles": {"reader": {"model": 3}}}
    assert any("roles.reader.model" in e for e in F.validate(fleet))


def test_a_live_set_role_patch_changes_one_key():
    fleet = {"hosts": _HOSTS, "lanes": {}}
    new, swap = F.apply_patch(
        fleet, {"op": "set_role", "role": "ocr_loop_reader", "set": {"host": "box2"}}
    )
    assert swap == "" and new["roles"] == {"ocr_loop_reader": {"host": "box2"}}
    with pytest.raises(F.FleetError, match="unknown host"):
        F.apply_patch(
            fleet,
            {"op": "set_role", "role": "ocr_loop_reader", "set": {"host": "nope"}},
        )


def test_the_ocr_loop_reader_follows_its_role():
    from agent.actions import ocr_loop_actions as M

    fleet = {
        "hosts": _HOSTS,
        "lanes": {},
        "roles": {"ocr_loop_reader": {"host": "box2", "model": "ovis-x"}},
    }
    fx = SimpleNamespace(_fleet=fleet)
    assert (
        M.reader_endpoint(fx) == "http://box2:8008/graphql"
        and M.reader_model(fx) == "ovis-x"
    )
    fleet["roles"]["ocr_loop_reader"]["endpoint"] = "http://direct:8008/graphql"
    assert M.reader_endpoint(fx) == "http://direct:8008/graphql"
    assert M.reader_endpoint(None) == M.DEFAULT_ENDPOINT
    assert M.reader_model(None) == ROLE_DEFAULTS["ocr_loop_reader"]["model"]


def test_a_mission_naming_another_vl_model_passes_it_to_the_ocr_tool():
    from agent.actions import extraction_actions as ea

    assert ea._ocr_vl_argv(SimpleNamespace(_fleet={})) == []
    fx = SimpleNamespace(_fleet={"roles": {"vl_ocr": {"model": "paddle-ocr-vl-mac"}}})
    assert ea._ocr_vl_argv(fx) == ["--model", "paddle-ocr-vl-mac"]
