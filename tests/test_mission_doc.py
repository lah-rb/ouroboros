"""Mission state on Loro: round-trip fidelity and op semantics — the contract
the call sites that save through ops rely on.
"""

from __future__ import annotations

import json
import os

import pytest

from agent.persistence.manager import PersistenceManager
from agent.persistence.mission_doc import LoroMissionDoc
from agent.persistence.models import (
    AspectSpec,
    CounterIncOp,
    DirectiveReport,
    DispatchAppendOp,
    DispatchRecord,
    FailedAttempt,
    FieldSetOp,
    GoalRecord,
    LedgerAppendOp,
    MissionConfig,
    MissionState,
    MissionStatusOp,
    NoteAppendOp,
    NoteRecord,
    PlanReplaceOp,
    ResearchPlanState,
    WarningAppendOp,
    WarningRecord,
    WorkspaceLedgerEntry,
)


def _mission(tmp_path) -> MissionState:
    return MissionState(
        objective="test the doc",
        config=MissionConfig(working_directory=str(tmp_path)),
        principles=["p1"],
        goals=[
            GoalRecord(id="g1", description="first", status="incomplete"),
            GoalRecord(id="g2", description="second", status="complete"),
        ],
        notes=[NoteRecord(content="n1")],
        research_plan=ResearchPlanState(aspects=[AspectSpec(name="gb")]),
        cycles_consumed=7,
    )


# ── round-trip fidelity ───────────────────────────────────────────────


def test_bootstrap_round_trip(tmp_path):
    state = _mission(tmp_path)
    doc = LoroMissionDoc.bootstrap(state)
    view = doc.to_mission_state()
    assert view.model_dump(mode="json") == state.model_dump(mode="json")


def test_replace_from_is_delta_shaped(tmp_path):
    """An unchanged save emits no new ops (oplog stays lean under the ~70
    legacy save_mission sites)."""
    state = _mission(tmp_path)
    doc = LoroMissionDoc.bootstrap(state)
    before = doc._doc.len_ops
    doc.replace_from(state)
    assert doc._doc.len_ops == before


def _corpus_mission(tmp_path) -> MissionState:
    """A corpus mission holding every kind of record a running corpus
    mission does: goals of each type (a milestone, reports, failed attempts,
    a reopened one), notes at the archive's cap, warnings, the dispatch tail,
    the ledger, a research plan, the fleet block, knobs and lane domains in
    the config, counters past their archived records, and the meta flags."""
    goals = []
    for i, kind in enumerate(("discovery", "extraction", "functional", "milestone")):
        g = GoalRecord(description=f"{kind} goal", type=kind, origin="design",
                       status="complete" if i % 2 else "incomplete",
                       finding_signature=f"sig-{i}", reports_archived=i)  # fmt: skip
        if kind == "milestone":
            g.milestone = {"metric": "papers_packed", "target": 4000, "charter": "libs"}
        g.reports = [
            DirectiveReport(flow="curate_drain", status="success", summary="s")
        ]
        g.failed_attempts = [FailedAttempt(target_file="a.py", flow="file_ops",
                                           reason="r", diagnosis_summary="d")]  # fmt: skip
        goals.append(g)
    return MissionState(
        objective="Papers that teach a small model to read measured spectra.",
        status="active",
        config=MissionConfig(
            working_directory=str(tmp_path),
            flow_set="scraper_v3",
            corpus_languages=["en", "ru", "es"],
            fleet={"hosts": {"box": {"model": "muse-glimmer-30b-cuda", "lanes": {"ocr": 2}},
                             "mac": {"model": "qwen3-next-80b", "lanes": {"curate": 1}}},
                   "version": 3},
            knobs={"OUROBOROS_TRANSLATE_CHUNKS": 8},
            llmvp_domains={"curate_remote": {"endpoint": "http://mac:8008/graphql",
                                             "seat_tokens": 262144, "seats": 1}},
        ),  # fmt: skip
        principles=["one source of truth"],
        goals=goals,
        notes=[NoteRecord(content=f"note {i}", category="general", tags=["lane", f"t{i % 3}"],
                          source_flow="curate_drain") for i in range(100)],
        pending_warnings=[WarningRecord(kind="unaccounted_runtime_file", subject="save.json")],
        dispatch_history=[DispatchRecord(cycle=i, flow="curate_drain", goal_id=goals[0].id)
                          for i in range(50)],
        workspace_ledger=[WorkspaceLedgerEntry(cycle=1, kind="check", status="success")],
        observed_transient_files=["save.json"],
        research_plan=ResearchPlanState(abstract="a", notes="n",
                                        aspects=[AspectSpec(name="libs", seed_queries=["q"])]),
        cycles_consumed=1641, notes_archived=15160, dispatch_archived=3481,
        completed_at_phase="milestone", regression_dirty=True, last_edit_cycle=108,
        last_regression_cycle=-1, reopen_count=2, pending_return={"last_goal_id": "g"},
    )  # fmt: skip


def test_a_corpus_mission_round_trips_through_the_journal(tmp_path):
    """Every kind of record a corpus mission holds survives bootstrap -> view,
    and a save -> another process's op -> load. (Replaced a test that read the
    operator's live mission from the real home directory, 2026-12-13.)"""
    state = _corpus_mission(tmp_path)
    view = LoroMissionDoc.bootstrap(state).to_mission_state()
    assert view.model_dump(mode="json") == state.model_dump(mode="json")

    _manager(tmp_path).save_mission(state)
    out = PersistenceManager(str(tmp_path)).apply_ops([])
    want = state.model_dump(mode="json")
    got = out.model_dump(mode="json")
    assert got.pop("updated_at") >= want.pop("updated_at")
    assert got == want


# ── op semantics ──────────────────────────────────────────────────────


def test_ops_apply_on_doc(tmp_path):
    doc = LoroMissionDoc.bootstrap(_mission(tmp_path))
    doc.apply(
        [
            CounterIncOp(field="cycles_consumed", n=3),
            NoteAppendOp(entry=NoteRecord(content="n2").model_dump()),
            FieldSetOp(key="pending_directive", value="next"),
        ]
    )
    view = doc.to_mission_state()
    assert view.cycles_consumed == 10
    assert [n.content for n in view.notes] == ["n1", "n2"]
    assert [g.status for g in view.goals] == ["incomplete", "complete"]
    assert view.pending_directive == "next"


# ── manager integration ───────────────────────────────────────────────


def _manager(tmp_path) -> PersistenceManager:
    pm = PersistenceManager(str(tmp_path))
    pm.init_agent_dir()
    return pm


def test_manager_apply_ops_end_to_end(tmp_path):
    pm = _manager(tmp_path)
    pm.save_mission(_mission(tmp_path))
    out = pm.apply_ops([CounterIncOp(field="cycles_consumed", n=1)])
    assert out.cycles_consumed == 8
    # Durable in the view AND the journal exists beside it.
    assert pm.load_mission().cycles_consumed == 8
    assert os.path.isfile(tmp_path / ".agent" / "mission.loro")
    # A fresh manager (new process) reads the same state.
    assert PersistenceManager(str(tmp_path)).load_mission().cycles_consumed == 8


def test_a_plain_json_edit_survives_the_next_op(tmp_path):
    """A writer that edits mission.json without the journal (tools/fleet.py's
    edit_mission_config writes the fleet as plain JSON while the mission is
    stopped) must make the next op re-bootstrap the journal from the view, not
    rebuild the view from the stale journal and undo the edit. The test this
    replaces used a second PersistenceManager as the "outside" writer, which
    journals too, so it passed with the guard removed (2026-12-13 audit)."""
    from agent.fsio import atomic_write_json

    pm = _manager(tmp_path)
    pm.save_mission(_mission(tmp_path))
    pm.apply_ops([CounterIncOp(field="cycles_consumed", n=1)])  # journal in use

    path = tmp_path / ".agent" / "mission.json"
    data = json.loads(path.read_text())
    data["config"]["fleet"] = {"hosts": {"box": {"model": "the new model"}}}
    atomic_write_json(str(path), data, indent=1, ensure_ascii=False)

    for manager in (pm, PersistenceManager(str(tmp_path))):  # this process, the next
        out = manager.apply_ops([CounterIncOp(field="cycles_consumed", n=1)])
        assert out.config.fleet == data["config"]["fleet"]
    assert PersistenceManager(str(tmp_path)).load_mission().cycles_consumed == 10


class _WriteLog(PersistenceManager):
    """A manager whose file writes are logged by name, with a stop on demand
    at the n-th write: the state a crash between two of them leaves."""

    def __init__(self, root, crash_at: int | None = None):
        super().__init__(root)
        self.wrote: list[str] = []
        self.crash_at = crash_at

    def _log(self, path: str) -> None:
        self.wrote.append(os.path.basename(path))
        if len(self.wrote) == self.crash_at:
            raise OSError(f"staged stop at write {self.crash_at}")

    def _atomic_write(self, path, data):
        self._log(path)
        PersistenceManager._atomic_write(path, data)

    def _atomic_write_bytes(self, path, data):
        self._log(path)
        PersistenceManager._atomic_write_bytes(path, data)


def test_a_save_writes_the_view_then_the_journal_then_its_stamp(tmp_path):
    """The stamp (mission.loro.stat) vouches that the journal matches the view,
    so it is written last. Written before the snapshot, a stop between them
    leaves a stamp vouching for a stale journal, and the next op rebuilds
    mission.json from it, undoing the save (2026-12-13 audit: reversing it
    left the suite green)."""
    _manager(tmp_path).save_mission(_mission(tmp_path))
    pm = _WriteLog(str(tmp_path))
    st = pm.load_mission()
    st.pending_directive = "the last save"
    pm.save_mission(st)
    assert pm.wrote == ["mission.json", "mission.loro", "mission.loro.stat"]


def test_a_stop_before_the_stamp_keeps_the_save(tmp_path):
    _manager(tmp_path).save_mission(_mission(tmp_path))
    pm = _WriteLog(str(tmp_path), crash_at=3)
    st = pm.load_mission()
    st.pending_directive = "the last save"
    pm.save_mission(st)
    out = PersistenceManager(str(tmp_path)).apply_ops([CounterIncOp(field="cycles_consumed", n=1)])  # fmt: skip
    assert out.pending_directive == "the last save"


def test_corrupt_journal_falls_back_to_view(tmp_path):
    pm = _manager(tmp_path)
    pm.save_mission(_mission(tmp_path))
    (tmp_path / ".agent" / "mission.loro").write_bytes(b"garbage")
    out = pm.apply_ops([CounterIncOp(field="cycles_consumed", n=2)])
    assert out.cycles_consumed == 9
    assert pm.load_mission().cycles_consumed == 9


#: Every kind of op, and the ops both interpreters refuse: a counter moves only
#: by counter_inc, a plan section only by plan_replace, the logs only by their
#: own ops, the goals by no op at all, and field_set is for the mission's other
#: fields.
#: (case, ops, whether the mission changes)
PARITY = [
    ("note_append", [NoteAppendOp(entry=NoteRecord(content="n2").model_dump())], True),
    ("dispatch_append", [DispatchAppendOp(entry=DispatchRecord(cycle=3).model_dump())], True),
    ("ledger_append", [LedgerAppendOp(entry=WorkspaceLedgerEntry(kind="check").model_dump())], True),
    ("warning_append", [WarningAppendOp(entry=WarningRecord(kind="k").model_dump())], True),
    ("counter_inc", [CounterIncOp(field="cycles_consumed", n=3)], True),
    ("mission_status", [MissionStatusOp(status="paused")], True),
    ("field_set", [FieldSetOp(key="pending_directive", value="next")], True),
    ("plan_replace", [PlanReplaceOp(section="architecture", value={"run_command": "go"})], True),
    ("the budget park", [MissionStatusOp(status="paused"),
                         FieldSetOp(key="pending_return", value={"last_goal_id": "g1"}),
                         CounterIncOp(field="cycles_consumed", n=2)], True),
    ("counter_inc, an int that is not a counter", [CounterIncOp(field="polish_entries")], False),
    ("counter_inc, a text field", [CounterIncOp(field="objective")], False),
    ("field_set, a counter", [FieldSetOp(key="cycles_consumed", value=5)], False),
    ("field_set, a log", [FieldSetOp(key="principles", value=["x"])], False),
    ("field_set, a plan section", [FieldSetOp(key="research_plan", value=None)], False),
    ("field_set, the goals", [FieldSetOp(key="goals", value=[])], False),
    ("field_set, no such field", [FieldSetOp(key="bogus", value=1)], False),
    ("plan_replace, not a plan section", [PlanReplaceOp(section="objective", value="x")], False),
]  # fmt: skip


@pytest.mark.parametrize(
    "ops, changes", [c[1:] for c in PARITY], ids=[c[0] for c in PARITY]
)
def test_the_two_op_interpreters_agree(tmp_path, ops, changes):
    """The engine-down fallback (PersistenceManager._apply_ops_direct, which
    is also what MockEffects.mission_apply runs, so every park test through
    MockEffects exercises it) must give the mission the Loro document gives
    the real run. Found by the 2026-12-13 audit: this test compared the
    fallback with literals only, and the two disagreed on four kinds of op."""
    base = _mission(tmp_path)
    direct = base.model_copy(deep=True)
    PersistenceManager._apply_ops_direct(direct, list(ops))
    doc = LoroMissionDoc.bootstrap(base.model_copy(deep=True))
    doc.apply(list(ops))
    view = doc.to_mission_state().model_dump(mode="json")
    assert direct.model_dump(mode="json") == view
    assert (view != base.model_dump(mode="json")) is changes


REFUSED_VALUES = [
    ("mission_status", [MissionStatusOp(status="finished")]),
    ("field_set", [FieldSetOp(key="environment_verified", value="maybe")]),
    ("plan_replace", [PlanReplaceOp(section="architecture", value="a sketch")]),
]  # fmt: skip


@pytest.mark.parametrize(
    "ops", [c[1] for c in REFUSED_VALUES], ids=[c[0] for c in REFUSED_VALUES]
)
def test_a_value_its_field_refuses_is_refused_by_both_interpreters(tmp_path, ops):
    """The document's view validates every field, so a value its field cannot
    hold fails there; the fallback used to store it unvalidated, and the
    mission.json it then saved was one the next load refuses."""
    from pydantic import ValidationError

    base = _mission(tmp_path)
    with pytest.raises(ValidationError):
        PersistenceManager._apply_ops_direct(base.model_copy(deep=True), list(ops))
    doc = LoroMissionDoc.bootstrap(base.model_copy(deep=True))
    doc.apply(list(ops))
    with pytest.raises(ValidationError):
        doc.to_mission_state()


# ── the engine-down fallback and refusals, through the manager ─────────


def test_ops_still_apply_when_the_journal_engine_is_missing(tmp_path, monkeypatch):
    """apply_ops degrades to the direct interpreter when the Loro engine
    cannot load ("a binding failure degrades to today's semantics instead of
    blocking the mission"). It raised instead: only the import of the
    mission_doc module was guarded, and that module imports loro lazily
    (2026-12-13 audit)."""
    import sys

    pm = _manager(tmp_path)
    pm.save_mission(_mission(tmp_path))
    monkeypatch.setitem(sys.modules, "loro", None)  # the engine will not import
    out = PersistenceManager(str(tmp_path)).apply_ops(
        [
            CounterIncOp(field="cycles_consumed", n=1),
            NoteAppendOp(entry={"content": "n2"}),
        ]
    )
    assert out.cycles_consumed == 8
    saved = PersistenceManager(str(tmp_path)).load_mission()
    assert saved.cycles_consumed == 8 and [n.content for n in saved.notes] == [
        "n1",
        "n2",
    ]


def test_an_op_the_mission_refuses_leaves_mission_json_as_it_was(tmp_path):
    """Before both interpreters validated, the document refused the value and
    the fallback stored it, so apply_ops saved a mission.json that the next
    load refuses."""
    from pydantic import ValidationError

    pm = _manager(tmp_path)
    pm.save_mission(_mission(tmp_path))
    before = (tmp_path / ".agent" / "mission.json").read_text()
    with pytest.raises(ValidationError):
        PersistenceManager(str(tmp_path)).apply_ops(
            [MissionStatusOp(status="finished")]
        )
    assert (tmp_path / ".agent" / "mission.json").read_text() == before
    assert PersistenceManager(str(tmp_path)).load_mission().status == "active"


def test_a_refused_op_leaves_no_trace_in_the_processs_journal(tmp_path, monkeypatch):
    """The document had already taken the refused op in memory, so the same
    process's next op failed in the document and went through the direct
    interpreter (the 2026-12-13 audit). A refused op is rolled back."""
    from pydantic import ValidationError

    pm = _manager(tmp_path)
    pm.save_mission(_mission(tmp_path))
    with pytest.raises(ValidationError):
        pm.apply_ops([MissionStatusOp(status="finished")])

    direct: list = []
    monkeypatch.setattr(
        PersistenceManager,
        "_apply_ops_direct",
        staticmethod(lambda s, o: direct.append(o)),
    )
    out = pm.apply_ops([CounterIncOp(field="cycles_consumed", n=1)])
    assert direct == [], "the next op went through the fallback"
    assert (out.status, out.cycles_consumed) == ("active", 8)
    assert PersistenceManager(str(tmp_path)).load_mission().cycles_consumed == 8


def test_a_corrupt_mission_json_is_refused_by_name(tmp_path):
    from agent.persistence.manager import PersistenceError

    _manager(tmp_path)
    (tmp_path / ".agent" / "mission.json").write_text("{not json")
    with pytest.raises(PersistenceError, match="Failed to load mission"):
        PersistenceManager(str(tmp_path)).load_mission()
