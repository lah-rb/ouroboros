"""model.kv_rows reaches llama.cpp through the environment (2026-12-03).

llama.cpp has no context parameter for it: it reads LLAMA_KV_ROWS_DISABLE
when a context is made. So the setting must land in the environment, must
leave an operator's own setting alone when the config says nothing, and must
be read before the primary context is created.
"""

from __future__ import annotations

import os

import pytest

import core.config as C
from conftest import split_raw
from inference.llama_compat import KV_ROWS_DISABLE, apply_kv_rows


def test_the_default_says_nothing():
    assert C.ModelConfig.model_fields["kv_rows"].default is None


def test_false_sets_the_switch():
    env: dict = {}
    assert apply_kv_rows(False, env) is False
    assert env == {KV_ROWS_DISABLE: "1"}


def test_true_clears_a_switch_the_environment_had():
    env = {KV_ROWS_DISABLE: "1", "OTHER": "x"}
    assert apply_kv_rows(True, env) is True
    assert env == {"OTHER": "x"}


def test_none_leaves_the_environment_as_it_was():
    env = {KV_ROWS_DISABLE: "1"}
    assert apply_kv_rows(None, env) is False
    assert env == {KV_ROWS_DISABLE: "1"}
    env = {}
    assert apply_kv_rows(None, env) is True
    assert env == {}


LEAN_KEYS = ("LLAMA_MOE_STREAM_ROUTE_LEAN", "LLAMA_MOE_STREAM_LOOKAHEAD_LEAN")


def _environment_at_load(monkeypatch, keys, had=None, **model_extra) -> dict:
    """Run the backend's primary load with ``model_extra`` on the config and
    return ``keys`` as the environment held them when the model was
    constructed (None = unset). Each key starts as ``had`` gives it (unset when
    absent) and is restored after the test."""
    import os

    from inference import llama_compat
    from inference.backends.llama_cpp_backend import LlamaCppBackend
    from conftest import make_config

    for key in keys:
        monkeypatch.setenv(key, "before")  # recorded, so teardown restores
        if (had or {}).get(key) is None:
            monkeypatch.delenv(key)
        else:
            monkeypatch.setenv(key, had[key])
    seen: dict = {}

    def recording(path, model_options, context_options=None, **kw):
        seen.update({k: os.environ.get(k) for k in keys})

    monkeypatch.setattr(llama_compat, "llama_class", lambda: recording)
    LlamaCppBackend(make_config(model_extra=model_extra))._create_primary_instance()
    return seen


@pytest.mark.parametrize(
    "kv_rows, had, at_load",
    [(False, None, "1"), (True, "1", None), (None, "1", "1"), (None, None, None)],
    ids=["false-sets", "true-clears", "unset-keeps-set", "unset-keeps-unset"],
)
def test_the_primary_context_is_made_under_the_configs_switch(
    monkeypatch, kv_rows, had, at_load
):
    seen = _environment_at_load(
        monkeypatch, (KV_ROWS_DISABLE,), {KV_ROWS_DISABLE: had}, kv_rows=kv_rows
    )
    assert seen == {KV_ROWS_DISABLE: at_load}


# ── the bundle loader's environment (model.ouro_env, model.moe_stream_lean) ──


def test_ouro_env_and_the_lean_are_in_place_when_the_model_loads(monkeypatch):
    """The streaming bundle reads its LLAMA_MOE_STREAM_* knobs at load. The
    MiMo lean configs (lean 0.5 / lean 1) run on these two variables: lost,
    they load exact and unprimed with no error."""
    seen = _environment_at_load(
        monkeypatch,
        ("LLAMA_TEST_KNOB", "LLAMA_MOE_STREAM_SPLIT_LEAN", *LEAN_KEYS),
        moe_stream=True,
        moe_stream_lean=0.5,
        ouro_env={"LLAMA_TEST_KNOB": "7"},
    )
    assert seen == {
        "LLAMA_MOE_STREAM_SPLIT_LEAN": None,  # one machine has no member to favour
        "LLAMA_TEST_KNOB": "7",
        "LLAMA_MOE_STREAM_ROUTE_LEAN": "0.5",
        "LLAMA_MOE_STREAM_LOOKAHEAD_LEAN": "0.5",
    }


@pytest.mark.parametrize("stated", [None, "0"])
def test_a_lean_on_a_split_favours_the_member(monkeypatch, stated):
    """Unless ouro_env says otherwise, which only a measurement of the other arm does."""
    from inference.backends.llama_cpp_backend import LlamaCppBackend

    key = "LLAMA_MOE_STREAM_SPLIT_LEAN"
    for name in (key, *LEAN_KEYS):
        monkeypatch.setenv(name, "before")  # recorded, so teardown restores
    env = {key: stated} if stated else {}
    cfg = C.Config(**split_raw(moe_stream_lean=0.5, ouro_env=env))
    LlamaCppBackend(cfg)._apply_bundle_env()
    assert [os.environ[k] for k in (key, *LEAN_KEYS)] == [stated or "1", "0.5", "0.5"]


def test_no_lean_is_exact(monkeypatch):
    seen = _environment_at_load(
        monkeypatch, ("LLAMA_TEST_KNOB", *LEAN_KEYS), moe_stream=True
    )
    assert seen == dict.fromkeys(("LLAMA_TEST_KNOB", *LEAN_KEYS))


def test_kv_rows_known_reads_the_bundles_own_library(tmp_path):
    """model.kv_rows reaches llama.cpp through an environment switch, and a tree
    older than kv_rows ignores it without a word (2026-12-11: fork-b11372, the
    box's default bundle, measured with muse). LLMVP tells the two apart by
    the bundle's own libllama."""
    from inference.llama_compat import KV_ROWS_DISABLE, kv_rows_known

    assert kv_rows_known(None) is None
    assert kv_rows_known(tmp_path) is None, "no library: cannot be told"
    (tmp_path / "libllama.so.1.1.0").write_bytes(b"\x7fELF..llama_decode..")
    (tmp_path / "libggml.so").write_bytes(KV_ROWS_DISABLE.encode())  # not libllama
    assert kv_rows_known(tmp_path) is False
    (tmp_path / "libllama.so.1.1.0").write_bytes(
        b"\x7fELF.." + KV_ROWS_DISABLE.encode() + b"\x00set, disabling kv_rows"
    )
    assert kv_rows_known(tmp_path) is True
    assert kv_rows_known(tmp_path / "missing") is None
