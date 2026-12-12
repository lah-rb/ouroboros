"""The API modules read the config being served, not the one installed when
they were imported: swapModel replaces it (core/model_swap.py set_config),
and the request-time reads -- runawayCapture's log directory and family,
the OpenAI shim's streaming default and model name -- must follow."""

from __future__ import annotations

import pytest

import api.graphql_api as gql  # imported BEFORE the swap below, as at boot
import api.rest_api as rest
from conftest import make_config
from core.config import get_config, set_config


@pytest.fixture
def swapped():
    prev = getattr(get_config, "_config", None)
    cfg = make_config(
        model_extra={"name": "after-the-swap", "family": "chatml"},
        generation_extra={"streaming_default": True},
    )
    set_config(cfg)
    yield cfg
    if prev is not None:
        set_config(prev)
    else:
        get_config._config = None


def test_graphql_reads_the_served_config(swapped):
    assert gql.config.model.name == "after-the-swap"
    assert gql.config.model.family == "chatml"


def test_the_rest_shim_reads_the_served_config(swapped):
    assert rest.config.model.name == "after-the-swap"
    assert rest.config.generation.streaming_default is True
