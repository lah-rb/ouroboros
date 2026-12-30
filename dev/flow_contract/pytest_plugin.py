"""Record what the actions the tests run read and write (README.md):

pytest -p dev.flow_contract.pytest_plugin --flow-contract FILE
"""

from __future__ import annotations

import pytest

from dev.flow_contract.recorder import Recorder, all_units


def pytest_addoption(parser):
    parser.addoption("--flow-contract", metavar="FILE", required=True)


def pytest_configure(config):
    config._flow_contract = Recorder(all_units())


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    """The recorder's own tests install one themselves."""
    if "test_flow_contract_scan" in item.nodeid:
        return (yield)
    with item.config._flow_contract.installed():
        return (yield)


def pytest_sessionfinish(session):
    recorder = session.config._flow_contract
    recorder.write_file(session.config.getoption("--flow-contract"))
