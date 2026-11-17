"""The part-3 talk's in-page chain (candle_demo/talk/chain.js): it rebuilds every prompt of the r61 rehearsal byte for
byte from the rehearsal's own outputs, and its parsers read them as the Python chain did (test_talk_chain.js, run in node)."""

from __future__ import annotations

import os
import shutil
import subprocess

import pytest

TALK = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "candle_demo", "talk")


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_page_chain_matches_the_rehearsal():
    r = subprocess.run(["node", "test_talk_chain.js"], cwd=TALK, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.strip().endswith("0 failed")
