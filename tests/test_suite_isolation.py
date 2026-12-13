"""The suite's own guards (tests/conftest.py): what a test may not see or reach.

Found by the 2026-12-13 test-suite audit. Each of these was happening on every
run and no test noticed: the operator's contact address in a request to a real
website, a request to the LLMVP server running on the machine, the operator's
shell history and runs directory.
"""

from __future__ import annotations

import os
import socket

import pytest

from agent import credentials
from agent.paths import DEFAULT_LLMVP_ENDPOINT


def test_a_test_is_an_unconfigured_client():
    assert credentials.contact_email() == credentials.PLACEHOLDER_CONTACT
    assert "mailto" not in credentials.user_agent()
    assert credentials.s2_key() == "" and credentials.core_key() == ""


def test_a_test_that_points_home_at_its_own_directory_gets_what_it_wrote(
    tmp_path, monkeypatch
):
    (tmp_path / ".ouroboros_contact").write_text("someone@example.org\n")
    monkeypatch.setenv("HOME", str(tmp_path))
    credentials.contact_email.cache_clear()
    assert credentials.contact_email() == "someone@example.org"


@pytest.mark.parametrize(
    "address",
    [("192.0.2.1", 443), ("2001:db8::1", 443, 0, 0), ("127.0.0.1", 8008)],
    ids=["another machine", "another machine (IPv6)", "the LLMVP server's port"],
)
def test_reaching_outside_is_refused_and_recorded(address, request):
    """The connection is refused as a network error, and the guard holds the
    record that fails the test at teardown (taken back here, where the
    refusal itself is what is under test)."""
    family = socket.AF_INET6 if len(address) == 4 else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        with pytest.raises(ConnectionRefusedError):
            sock.connect(address)
    reached = request.getfixturevalue("_no_reach_outside")
    assert len(reached) == 1 and str(address[1]) in reached[0]
    reached.clear()


def test_a_name_lookup_outside_is_refused_and_recorded(request):
    with pytest.raises(socket.gaierror):
        socket.getaddrinfo("example.org", 443)
    reached = request.getfixturevalue("_no_reach_outside")
    assert reached == ["example.org (a name lookup)"]
    reached.clear()


def test_this_machine_is_reachable():
    """Tests that start their own local servers keep working."""
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        with socket.socket() as client:
            client.connect(server.getsockname())
    assert socket.getaddrinfo("localhost", 0)


def test_the_guarded_port_is_the_agents_default_server():
    assert ":8008/" in DEFAULT_LLMVP_ENDPOINT


def test_a_shell_keeps_no_history_and_tier_arms_work_under_tmp(tmp_path_factory):
    from agent.tier import runner

    assert os.environ["HISTFILE"] == "/dev/null"
    base = tmp_path_factory.getbasetemp()
    assert runner.tier_work_dir("arm", for_create=True).is_relative_to(base)
    assert runner._LEGACY_TIER_WORK_ROOT.is_relative_to(base)
