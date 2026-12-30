"""Record what the test suite's flows merge (README.md):

pytest -p dev.output_contract.pytest_plugin --output-contract FILE
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent import runtime
from agent.paths import compiled_flows_path
from dev.output_contract.observer import Recorder


def pytest_addoption(parser):
    parser.addoption("--output-contract", metavar="FILE", required=True)


def pytest_configure(config):
    flows = json.loads(Path(compiled_flows_path()).read_text())
    config._output_contract = Recorder(flows)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item, nextitem):
    """Reinstalled for each test: the observer's own tests remove it."""
    recorder = item.config._output_contract
    recorder.during = item.nodeid
    runtime.observe_merges(None if "test_output_contract" in item.nodeid else recorder)
    try:
        return (yield)
    finally:
        runtime.observe_merges(None)


def pytest_sessionfinish(session):
    recorder = session.config._output_contract
    recorder.write(session.config.getoption("--output-contract"))
