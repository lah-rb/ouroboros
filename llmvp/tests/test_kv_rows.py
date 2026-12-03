"""model.kv_rows reaches llama.cpp through the environment (2026-12-03).

llama.cpp has no context parameter for it: it reads LLAMA_KV_ROWS_DISABLE
when a context is made. So the setting must land in the environment, must
leave an operator's own setting alone when the config says nothing, and must
be read before the primary context is created.
"""

from __future__ import annotations

import inspect

import core.config as C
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


def test_the_switch_is_set_before_the_primary_context_is_made():
    from inference.backends.llama_cpp_backend import LlamaCppBackend

    src = inspect.getsource(LlamaCppBackend._create_primary_instance)
    assert "apply_kv_rows(" in src
    assert src.index("apply_kv_rows(") < src.index("return Llama(")
