"""The judge packet's rubric and checklist reach a judge with no model named in them.

`dev/blind_panel/make_judge_packet.py` rewrites the rubric's citations of real arms to stable pseudonyms
(`redact`, over `MODEL_TOKENS`). The list is kept by hand, and on 2026-12-15 the packets of flights 9 and 10 shipped
a rubric that named MiMo three times: the 2026-12-12 ruling quotes the operator on it and cites its build turns, and
`mimo` was not on the list. Harmless in those flights (both artifacts were another model's), a leak in the next
flight that has a MiMo artifact in it.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "dev" / "blind_panel"


def _packet():
    # by path, as the script loads stage.py: dev/ is not a package
    spec = importlib.util.spec_from_file_location(
        "make_judge_packet", PANEL / "make_judge_packet.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_shipped_rubric_and_checklist_name_no_mimo():
    packet = _packet()
    assigned: dict[str, str] = {}
    for doc in ("TIER_RUBRIC_v2.md", "CHALLENGE_v2_CHECKLIST.md"):
        text = packet.redact((PANEL / doc).read_text(), assigned)
        hits = [
            line.strip()[:120]
            for line in text.splitlines()
            if re.search(r"mimo|xiaomi", line, re.I)
        ]
        assert hits == [], f"{doc} still names the model after redaction: {hits}"


def test_every_spelling_of_the_name_becomes_one_arm():
    packet = _packet()
    out = packet.redact(
        "This was extended for Mimo pro. It cut three of MiMo-V2.6-Pro's build "
        "turns. The December MiMo arms were off-protocol.",
        {},
    )
    assert not re.search(r"mimo", out, re.I)
    assert len(set(re.findall(r"Arm [A-Z]", out))) == 1
