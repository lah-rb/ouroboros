"""`mission status` shows the operator's warnings.

A reply cut at its token limit writes a mission note tagged `token_limit`
(runtime._warn_capped_empty_reply): a fault only the operator can fix. The
status command printed no notes at all, so the operator never saw it. It now
has a "Warnings" section: the newest notes carrying an operator-warning tag
(persistence.models.OPERATOR_WARNING_TAGS), each with its time, where it
happened and its first line. Working notes for the agent stay out of it.
"""

from __future__ import annotations

import argparse
import asyncio

import ouroboros
from agent.persistence.manager import PersistenceManager
from agent.persistence.models import (
    OPERATOR_WARNING_TAGS,
    MissionConfig,
    MissionState,
    NoteRecord,
)


def _mission(tmp_path, notes) -> argparse.Namespace:
    pm = PersistenceManager(str(tmp_path))
    pm.save_mission(
        MissionState(
            objective="build the inventory tool",
            status="active",
            config=MissionConfig(working_directory=str(tmp_path)),
            goals=[],
            notes=notes,
        )
    )
    return argparse.Namespace(working_dir=str(tmp_path))


def _status(capsys, args) -> str:
    ouroboros.cmd_mission_status(args)
    return capsys.readouterr().out


def _cut(step: str, minute: int) -> NoteRecord:
    return NoteRecord(
        content=f"Turn file_ops/{step}: empty reply, generation stopped at the "
        f"token limit (max_tokens 4096) after 4096 tokens.\nsecond line",
        category="general",
        tags=["token_limit", "file_ops", step],
        source_flow="file_ops",
        timestamp=f"2026-12-12T14:{minute:02d}:00+00:00",
    )


def test_the_warnings_are_listed_newest_first_a_handful_at_most(tmp_path, capsys):
    notes = [_cut(f"step{m}", m) for m in (5, 1, 7, 3, 6, 2, 4)] + [
        NoteRecord(
            content="lint: feature.py:3: E402",
            category="lint_warning",
            tags=["lint", "non_blocking", "feature.py"],
        ),
        NoteRecord(content="Intake lanes: ocr 4->2", tags=["intake"]),
        NoteRecord(content="seam gate: attempt 1/3", tags=["seam_gate", "a.py"]),
    ]
    out = _status(capsys, _mission(tmp_path, notes))
    assert "\n  Warnings (5 newest of 7):\n" in out
    section = out.split("Warnings (5 newest of 7):\n", 1)[1].splitlines()[:5]
    assert section == [
        f"    2026-12-12 14:{m:02d}:00  file_ops/step{m}  Turn file_ops/step{m}: "
        "empty reply, generation stopped at the token limit (max_tokens 4096) "
        "after 4096 tokens."
        for m in (7, 6, 5, 4, 3)
    ]
    for working in ("E402", "Intake lanes", "seam gate", "second line"):
        assert working not in out


def test_no_warning_no_section(tmp_path, capsys):
    out = _status(
        capsys, _mission(tmp_path, [NoteRecord(content="x", tags=["intake"])])
    )
    assert "Warnings" not in out


def test_a_reply_cut_at_its_limit_reaches_the_status(tmp_path, capsys):
    """The runtime's own note, through the effects that write it, as the
    operator reads it."""
    from agent.effects.local import LocalEffects
    from agent.runtime import _warn_capped_empty_reply

    args = _mission(tmp_path, [])
    effects = LocalEffects(working_directory=str(tmp_path))
    asyncio.run(
        _warn_capped_empty_reply(
            effects,
            flow="patch",
            step="rewrite_symbol",
            max_tokens=2048,
            generated=2048,
        )
    )
    out = _status(capsys, args)
    assert "\n  Warnings (1):\n" in out
    assert "  patch/rewrite_symbol  Turn patch/rewrite_symbol: empty reply" in out


def test_the_set_is_typed():
    assert OPERATOR_WARNING_TAGS == ("token_limit",)
