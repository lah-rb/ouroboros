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


def _build(packet, monkeypatch, src: Path, out: Path) -> int:
    monkeypatch.setattr(
        "sys.argv", ["make_judge_packet.py", str(src), "--out", str(out)]
    )
    return packet.main()


def test_a_package_run_with_python_m_is_an_artifact(tmp_path, monkeypatch, capsys):
    """An artifact whose only entry point is `pkg/__main__.py` (run with
    `python -m pkg`): no top-level script, no pyproject. The packet tool found
    "no artifact" under it on 2026-12-20, building the first flight against
    the Claude Code build `frontier-candidate-cc-haiku55-20261219`, whose tree
    is a README, an `adventure/` package and its tests."""
    art = tmp_path / "anchor" / "alpha"
    (art / "adventure").mkdir(parents=True)
    (art / "adventure" / "__main__.py").write_text("print('title screen')\n")
    (art / "adventure" / "game.py").write_text("ROOMS = 8\n")
    (art / "README.md").write_text("# A game\n\nRun `python -m adventure`.\n")
    out = tmp_path / "packet" / "A"

    assert _build(_packet(), monkeypatch, tmp_path / "anchor", out) == 0
    capsys.readouterr()
    assert (out / "artifact" / "adventure" / "__main__.py").read_text() == (
        "print('title screen')\n"
    )
    assert sorted(p.name for p in (out / "artifact").iterdir()) == [
        "README.md",
        "adventure",
    ]


def test_a_directory_with_no_program_in_it_is_still_refused(tmp_path, monkeypatch):
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "README.md").write_text("# nothing to run\n")
    try:
        _build(_packet(), monkeypatch, tmp_path / "notes", tmp_path / "out")
    except SystemExit as stop:
        assert "no artifact found" in str(stop)
    else:
        raise AssertionError("a tree with no program was packed as an artifact")
