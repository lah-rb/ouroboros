"""Record what the actions the tests run read and write (README.md):

pytest -p dev.flow_contract.pytest_plugin --flow-contract FILE
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dev.flow_contract.recorder import ChangeWatch, Recorder, all_units


def pytest_addoption(parser):
    parser.addoption("--flow-contract", metavar="FILE", required=True)


def pytest_configure(config):
    config._flow_contract = Recorder(all_units())
    config._flow_changes = ChangeWatch(all_units())


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    """The recorder's own tests install one themselves."""
    if "test_flow_contract_scan" in item.nodeid:
        return (yield)
    changes = item.config._flow_changes
    with item.config._flow_contract.installed(), changes.installed():
        return (yield)


def pytest_sessionfinish(session):
    recorder = session.config._flow_contract
    file = Path(session.config.getoption("--flow-contract"))
    recorder.write_file(file)
    watch = session.config._flow_changes
    found = {unit: sorted(watch.changes.get(unit, ())) for unit in watch.ran}
    beside = file.with_name(f"changes_{file.name}")
    beside.write_text(json.dumps(found, indent=1, sort_keys=True) + "\n")
