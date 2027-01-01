"""The cross-file patch walk must hand data files to the data machinery.

Found live on the hy3 run. A diagnosis named `world.json:monsters` in
related_symbols (its change_spec: lower the Stone Guard's health so the
defeat-marking branch is reachable). The walk did everything right up to the
last step — partitioned the file-qualified ref into cross_file_queue,
advanced to world.json, read it — then built a symbol table, which for JSON
is EMPTY, resolved nothing, pushed `world.json:monsters` into
unresolved_symbols, and reported the patch a success. The prescription
evaporated into an INFO line.

The machinery for this already existed: the data_patch flow edits a data
file whole or walks it path-by-path (file_ops routes single-target data
fixes there). The walk just never branched to it. Now load_next_file flags
data files instead of force-resolving symbols, patch.cue routes the flag to
a data_patch hop, and finalize merges the hop's ALIASED returns — aliased
because the sub-flow's own `files_changed` return would REPLACE the walk's
accumulated list on publish.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from agent.actions.ast_actions import (
    action_finalize_edit_session,
    action_load_next_file,
)
from agent.effects.mock import MockEffects
from agent.models import FlowMeta, StepInput
from tests.conftest import gives, reads

ROOT = Path(__file__).resolve().parents[1]

WORLD = '{"monsters": [{"id": "guardian", "health": 25}]}'
CODE = "class GameEngine:\n    def _do_attack(self):\n        pass\n"


def _edit(file: str, outcome: str, detail: str) -> dict:
    """A data hop's record, as the data_patch steps publish it."""
    return {"file": file, "outcome": outcome, "detail": detail}


def _advance(files, queue, unresolved=None):
    fx = MockEffects(files=files)
    out = asyncio.run(
        action_load_next_file(
            StepInput(
                context={
                    "cross_file_queue": queue,
                    "unresolved_symbols": list(unresolved or []),
                },
                params={},
                meta=FlowMeta(flow_name="patch", step_id="advance_file"),
                effects=fx,
            )
        )
    )
    return out


class TestDataFilesRouteToTheDataPath:
    def test_the_world_json_case(self):
        """The exact live failure: a data file with requested sections must
        flag is_data_file and publish the file, NOT bleed into unresolved."""
        out = _advance(
            {"world.json": WORLD},
            [{"file": "world.json", "symbols": ["monsters"]}],
        )
        assert out.result["has_next"] is True
        assert out.result["is_data_file"] is True
        cu = out.context_updates
        assert cu["file_path"] == "world.json"
        assert cu["file_content"] == WORLD
        assert cu["data_sections"] == ["monsters"]
        assert (
            cu["unresolved_symbols"] == []
        ), "the prescription must not evaporate into unresolved"

    def test_no_symbol_machinery_on_a_data_hop(self):
        out = _advance(
            {"world.json": WORLD},
            [{"file": "world.json", "symbols": ["monsters"]}],
        )
        assert out.context_updates["current_symbol"] is None
        assert out.context_updates["rewrite_queue"] == []

    def test_code_files_still_take_the_symbol_path(self):
        out = _advance(
            {"engine.py": CODE},
            [{"file": "engine.py", "symbols": ["GameEngine._do_attack"]}],
        )
        assert out.result["has_next"] is True
        assert out.result.get("is_data_file") is not True
        assert out.context_updates["current_symbol"] is not None

    def test_a_mixed_queue_preserves_order_and_the_remainder(self):
        """Data hop first; the code entry must survive in the queue so the
        walk rejoins it after the data_patch sub-flow."""
        out = _advance(
            {"world.json": WORLD, "engine.py": CODE},
            [
                {"file": "world.json", "symbols": ["monsters"]},
                {"file": "engine.py", "symbols": ["GameEngine._do_attack"]},
            ],
        )
        assert out.result["is_data_file"] is True
        assert out.context_updates["cross_file_queue"] == [
            {"file": "engine.py", "symbols": ["GameEngine._do_attack"]}
        ]

    def test_an_unreadable_data_file_still_goes_to_unresolved(self):
        """The data branch must not swallow genuinely-missing files."""
        out = _advance(
            {},  # nothing on disk
            [{"file": "world.json", "symbols": ["monsters"]}],
        )
        assert out.result["has_next"] is False
        assert "world.json:monsters" in out.context_updates["unresolved_symbols"]


class TestFinalizeMergesTheDataHop:
    @staticmethod
    def _finalize(ctx):
        return asyncio.run(
            action_finalize_edit_session(
                StepInput(
                    context={"edit_session_id": "s1", **ctx},
                    params={},
                    meta=FlowMeta(flow_name="patch", step_id="finalize"),
                    effects=MockEffects(),
                )
            )
        )

    def test_data_files_changed_merges_into_files_changed(self):
        out = self._finalize(
            {
                "files_changed": ["engine.py"],
                "edit_summary_parts": ["GameEngine._do_attack"],
                "data_files_changed": ["world.json"],
                "data_edit": _edit("world.json", "changed", "guardian.health 25 -> 8"),
            }
        )
        assert out.context_updates["files_changed"] == ["engine.py", "world.json"]
        assert "guardian.health" in out.context_updates["edit_summary"]

    def test_a_data_only_patch_counts_as_success(self):
        """Before the merge, a walk whose only real change was the data file
        would report status=failed (files_changed empty)."""
        out = self._finalize(
            {
                "data_files_changed": ["world.json"],
                "data_edit": _edit("world.json", "changed", "guardian.health 25 -> 8"),
            }
        )
        assert out.result["status"] == "success"
        assert out.context_updates["files_changed"] == ["world.json"]

    def test_no_data_hop_changes_nothing(self):
        out = self._finalize(
            {"files_changed": ["engine.py"], "edit_summary_parts": ["x"]}
        )
        assert out.context_updates["files_changed"] == ["engine.py"]
        assert out.result["status"] == "success"


class TestTheFlowGraphRoutesTheHop:
    """Pinned off compiled.json so a CUE refactor cannot silently undo it."""

    @pytest.fixture(scope="class")
    def patch_flow(self):
        return json.loads((ROOT / "flows" / "compiled.json").read_text())["patch"]

    def test_advance_file_branches_on_the_flag(self, patch_flow):
        rules = patch_flow["steps"]["advance_file"]["resolver"]["rules"]
        data = [r for r in rules if "is_data_file" in r["condition"]]
        assert data and data[0]["transition"] == "patch_data_file"
        assert rules.index(data[0]) == 0, "the flag must be checked before has_next"

    def test_the_hop_invokes_data_patch_and_rejoins_the_walk(self, patch_flow):
        step = patch_flow["steps"]["patch_data_file"]
        assert step["flow"] == "data_patch"
        assert step["resolver"]["rules"][-1]["transition"] == "advance_file"
        assert gives(step) == {"data_files_changed", "data_edit"}, (
            "the hop's own keys only — the sub-flow's files_changed would "
            "replace the walk's accumulated list"
        )

    def test_finalize_declares_the_data_keys(self, patch_flow):
        """LOAD-BEARING: _build_step_input filters to declared context; an
        undeclared key silently vanishes before the merge."""
        opt = patch_flow["steps"]["finalize"]["context"]["optional"]
        assert "data_files_changed" in opt and "data_edit" in opt

    def test_data_patch_publishes_the_hop_keys_itself(self):
        """They were ALIASES of files_changed / edit_summary, and an alias
        exists only under the sub-flow's `_returns` — a parent step receives
        keys found in the sub-flow's context. So the hop's actions put them in
        its context under their own names, and the returns read from those
        (the real flow: TestTheWalkLearnsWhatTheHopDid)."""
        compiled = json.loads((ROOT / "flows" / "compiled.json").read_text())
        flow = compiled["data_patch"]
        rets = flow["returns"]
        assert rets["data_files_changed"]["from"] == "context.data_files_changed"
        assert rets["data_edit"]["from"] == "context.data_edit"

    def test_the_walk_keeps_every_hop(self, patch_flow):
        """Each hop replaces data_files_changed / data_edit, so
        advance_file folds them and finalize reads the fold."""
        advance = patch_flow["steps"]["advance_file"]
        for key in (
            "data_files_changed",
            "data_edit",
            "data_hop_files",
            "data_hop_edits",
        ):
            assert key in advance["context"]["optional"], key
        opt = patch_flow["steps"]["finalize"]["context"]["optional"]
        assert "data_hop_files" in opt and "data_hop_edits" in opt

    def test_a_no_change_hop_has_its_own_status_and_file_ops_still_rewrites(self):
        compiled = json.loads((ROOT / "flows" / "compiled.json").read_text())
        rules = compiled["data_patch"]["steps"]["translate_ops"]["resolver"]["rules"]
        no_change = next(r for r in rules if "no_change" in r["condition"])
        assert no_change["transition"] == "no_change"
        assert compiled["data_patch"]["steps"]["no_change"]["status"] == "no_change"
        # In file_ops the data file IS the diagnosed target: the rewrite decides.
        rules = compiled["file_ops"]["steps"]["run_data_patch"]["resolver"]["rules"]
        routed = next(r for r in rules if "no_change" in r["condition"])
        assert routed["transition"] == "run_rewrite"


# ── the hop's outcome reaches the walk (FIX_LIST tier_20260924 §9.1 / §9.3) ──
#
# Conclusion 29748 fixed combat.py and listed two world.json entries as related
# context. The walk sent world.json to data_patch with a change spec that had
# nothing to do with data; the translation's only empty answer was "needs full
# rewrite"; the walk rejoined and nothing ran the rewrite or said so. And when
# these tests were written it turned out the walk had never received ANY hop
# outcome — not even a written file — because the returns it published were
# aliases the runtime does not unpack. The proof that was missing is the first
# test here: the real data_patch flow, run under a parent step.

CODE_ONLY_SPEC = (
    "In CombatEngine.handle_command, move the weakness-item check ahead of the "
    "heal check."
)


def _run_hop(inference: str, *, world: str = WORLD, effects_cls=MockEffects):
    from agent.actions.registry import build_action_registry
    from agent.models import FlowDefinition
    from agent.runtime import execute_flow
    from tests.conftest import load_compiled_flow

    patch_step = json.loads((ROOT / "flows" / "compiled.json").read_text())["patch"][
        "steps"
    ]["patch_data_file"]
    parent = FlowDefinition.model_validate(
        {
            "flow": "walk_probe",
            "version": 1,
            "description": "the walk's data hop, alone",
            "input": {"required": [], "optional": []},
            "steps": {
                "hop": {
                    "action": "flow",
                    "flow": "data_patch",
                    "description": "data hop",
                    "input_map": {
                        "target_file_path": "world.json",
                        "file_content": world,
                        "change_spec": CODE_ONLY_SPEC,
                        "flow_directive": CODE_ONLY_SPEC,
                    },
                    "resolver": {
                        "type": "rule",
                        "rules": [{"condition": "true", "transition": "end"}],
                    },
                    # Exactly what the walk's step publishes.
                    "publishes": patch_step["publishes"],
                    "may_publish": patch_step["may_publish"],
                },
                "end": {
                    "action": "noop",
                    "description": "end",
                    "terminal": True,
                    "status": "success",
                },
            },
            "entry": "hop",
        }
    )
    fx = effects_cls(files={"world.json": world}, inference_responses=[inference])
    result = asyncio.run(
        execute_flow(
            flow_def=parent,
            inputs={},
            action_registry=build_action_registry(),
            effects=fx,
            flow_registry={"data_patch": load_compiled_flow("data_patch")},
        )
    )
    return result, fx


class BusyEffects(MockEffects):
    """The edit session holds the only seat: the stateless translation is
    refused (the §9.2 case)."""

    async def run_inference(self, *a, **kw):
        from agent.effects.inference import InferenceResult
        from agent.effects.protocol import FailureKind

        return InferenceResult(
            text="",
            tokens_generated=0,
            finished=False,
            error="All inference instances are busy (active=1, limit=1)",
            failure=FailureKind.BUSY,
        )


class TestTheWalkLearnsWhatTheHopDid:
    def test_a_hop_that_wrote_the_file_reaches_the_walk(self):
        result, fx = _run_hop(
            '{"ops": [{"op": "set", "path": "/monsters/0/health", "value": 8}],'
            ' "reason": "lower it"}'
        )
        assert result.context["data_files_changed"] == ["world.json"]
        assert result.context["data_edit"] == _edit("world.json", "changed", "1 op(s)")
        assert '"health": 8' in asyncio.run(fx.read_file("world.json")).content

    def test_a_file_named_as_context_is_booked_as_no_change_needed(self):
        """29748's shape: the change is code-only; world.json was context."""
        result, fx = _run_hop(
            '{"ops": [], "no_change": true, "reason": "the fix reorders two '
            'checks in combat.py; no entry here changes"}'
        )
        assert "data_files_changed" not in result.context
        assert result.context["data_edit"] == _edit(
            "world.json",
            "no_change",
            "the fix reorders two checks in combat.py; no entry here changes",
        )
        assert asyncio.run(fx.read_file("world.json")).content == WORLD

    @pytest.mark.parametrize(
        "inference, effects_cls, said",
        [
            (
                '{"ops": [], "reason": "needs full rewrite"}',
                MockEffects,
                None,
            ),
            ("", BusyEffects, "instances are busy"),
        ],
        ids=["needs-a-rewrite-the-walk-does-not-run", "translation-never-served"],
    )
    def test_an_edit_that_was_not_made_says_so(self, inference, effects_cls, said):
        result, _fx = _run_hop(inference, effects_cls=effects_cls)
        edit = result.context["data_edit"]
        assert (edit["file"], edit["outcome"]) == ("world.json", "not_done")
        if said:  # the effect's own error reaches the record (§9.2)
            assert said in edit["detail"]
        assert "data_files_changed" not in result.context

    def test_ops_outrank_a_no_change_flag(self):
        """Both at once is a contradiction; the edit the model spelled out is
        the one it meant."""
        result, _fx = _run_hop(
            '{"ops": [{"op": "set", "path": "/monsters/0/health", "value": 8}],'
            ' "no_change": true, "reason": "x"}'
        )
        assert result.context["data_files_changed"] == ["world.json"]


class TestEveryHopIsKept:
    def _advance_after_hop(self, ctx):
        return asyncio.run(
            action_load_next_file(
                StepInput(
                    context={"cross_file_queue": [], "unresolved_symbols": [], **ctx},
                    params={},
                    meta=FlowMeta(flow_name="patch", step_id="advance_file"),
                    effects=MockEffects(),
                )
            )
        )

    def test_advance_file_folds_the_hop_and_clears_its_keys(self):
        changed = _edit("world.json", "changed", "1 op(s)")
        out = self._advance_after_hop(
            {"data_files_changed": ["world.json"], "data_edit": changed}
        )
        cu = out.context_updates
        assert cu["data_hop_files"] == ["world.json"]
        assert cu["data_hop_edits"] == [changed]
        assert cu["data_files_changed"] == [] and cu["data_edit"] == {}

    def test_a_second_hop_does_not_replace_the_first(self):
        changed = _edit("world.json", "changed", "1 op(s)")
        not_done = _edit("items.yaml", "not_done", "no valid data ops produced")
        out = self._advance_after_hop(
            {
                "data_hop_files": ["world.json"],
                "data_hop_edits": [changed],
                "data_edit": not_done,
            }
        )
        cu = out.context_updates
        assert cu["data_hop_files"] == ["world.json"]
        assert cu["data_hop_edits"] == [changed, not_done]

    def test_finalize_reports_every_hop(self):
        """§9.3's done-when: every hop is in the summary, each as its own
        outcome says it (DataEdit.text)."""
        from agent.actions.data_ops_actions import DataEdit

        edits = [
            _edit("world.json", "changed", "1 op(s)"),
            _edit("items.yaml", "no_change", "context only"),
            _edit("npcs.json", "not_done", "needs full rewrite"),
        ]
        out = TestFinalizeMergesTheDataHop._finalize(
            {
                "files_changed": ["combat.py"],
                "edit_summary_parts": ["CombatEngine.handle_command"],
                "data_hop_files": ["world.json"],
                "data_hop_edits": edits[:2],
                "data_edit": edits[2],
            }
        )
        assert out.context_updates["files_changed"] == ["combat.py", "world.json"]
        summary = out.context_updates["edit_summary"]
        assert summary.endswith(
            "; data: " + "; ".join(DataEdit(**e).text() for e in edits)
        )


class TestUnresolvedTargetsRaiseWarnings:
    """Warning-queue producer #2 (operator-approved 2026-08-06). A batch that
    succeeded while part of the prescription went unresolved used to record
    the drop in an INFO line and return success — the `world.json:monsters`
    evaporation. Now each leftover ref is raised on the evidenced-warning
    queue, where the director's rank-25 divert routes it to diagnosis with
    the evidence quoted."""

    @staticmethod
    def _mission():
        from agent.persistence.models import MissionConfig, MissionState

        return MissionState(
            objective="t", config=MissionConfig(working_directory="/tmp/x")
        )

    def _finalize(self, ctx, mission):
        return asyncio.run(
            action_finalize_edit_session(
                StepInput(
                    context={"edit_session_id": "s1", **ctx},
                    params={},
                    meta=FlowMeta(flow_name="patch", step_id="finalize"),
                    effects=MockEffects(mission=mission),
                )
            )
        )

    def test_a_successful_batch_with_leftovers_raises(self):
        m = self._mission()
        self._finalize(
            {
                "files_changed": ["engine.py"],
                "unresolved_symbols": ["world.json:monsters"],
                "change_spec": "In world.json, set guardian health <= 10",
            },
            m,
        )
        assert len(m.pending_warnings) == 1
        w = m.pending_warnings[0]
        assert w.kind == "unresolved_edit_target"
        assert w.subject == "world.json:monsters"
        assert "NEVER APPLIED" in w.evidence
        assert "guardian health" in w.evidence, "the change_spec must ride along"

    def test_a_failed_batch_does_not_double_drive(self):
        """No files changed -> the goal's own diagnose loop already owns the
        failure; a warning on top would dispatch the same defect twice."""
        m = self._mission()
        self._finalize(
            {"files_changed": [], "unresolved_symbols": ["world.json:monsters"]}, m
        )
        assert m.pending_warnings == []

    def test_a_clean_batch_raises_nothing(self):
        m = self._mission()
        self._finalize({"files_changed": ["engine.py"]}, m)
        assert m.pending_warnings == []

    def test_repeat_finalizes_do_not_duplicate(self):
        m = self._mission()
        ctx = {
            "files_changed": ["engine.py"],
            "unresolved_symbols": ["world.json:monsters"],
        }
        self._finalize(ctx, m)
        self._finalize(ctx, m)
        assert len(m.pending_warnings) == 1
        assert m.pending_warnings[0].status == "pending"

    def test_the_flow_declares_change_spec_for_the_evidence(self):
        compiled = json.loads((ROOT / "flows" / "compiled.json").read_text())
        opt = reads(compiled["patch"]["steps"]["finalize"])
        assert (
            "change_spec" in opt
        ), "LOAD-BEARING: undeclared, the spec never reaches the warning"


class TestDroppedRewritesAreAlsoRaised:
    """A symbol that RESOLVED and then produced no body is lost exactly as
    completely as one that never resolved — and it is harder to notice,
    because nothing in the summary changes.

    Live on hy3 (2026-08-09): the server's TTL monitor reaped an inference
    session mid-generation, so the four symbols queued behind the running
    turn each came back "Session not found" with an empty body. A 5-symbol
    patch became a 1-symbol patch and finalize returned SUCCESS with
    files_changed=['engine.py']. The TTL bug is fixed in llmvp; this is what
    makes the next such loss visible instead of silent."""

    _mission = staticmethod(TestUnresolvedTargetsRaiseWarnings._mission)
    _finalize = TestUnresolvedTargetsRaiseWarnings._finalize

    def test_a_dropped_symbol_raises_an_evidenced_warning(self):
        m = self._mission()
        self._finalize(
            {
                "files_changed": ["engine.py"],
                "dropped_rewrites": ["CombatHandler (empty response)"],
                "change_spec": "CombatHandler must save before exit",
            },
            m,
        )
        assert len(m.pending_warnings) == 1
        w = m.pending_warnings[0]
        assert w.kind == "dropped_edit_target"
        assert w.subject == "CombatHandler", "the bare symbol, not the reason clause"
        assert "reported success" in w.evidence
        assert "save before exit" in w.evidence

    def test_the_summary_says_what_was_dropped(self):
        m = self._mission()
        out = self._finalize(
            {
                "files_changed": ["engine.py"],
                "edit_summary_parts": ["engine.py:save"],
                "dropped_rewrites": ["Player (empty response)"],
            },
            m,
        )
        assert "Player" in out.context_updates["edit_summary"]

    def test_a_failed_batch_does_not_double_drive(self):
        """Same rule as unresolved: no files changed -> the goal's own
        diagnose loop already owns it."""
        m = self._mission()
        self._finalize(
            {"files_changed": [], "dropped_rewrites": ["Player (empty response)"]}, m
        )
        assert m.pending_warnings == []

    def test_the_whole_batch_is_reported_when_both_kinds_occur(self):
        m = self._mission()
        self._finalize(
            {
                "files_changed": ["engine.py"],
                "unresolved_symbols": ["world.json:monsters"],
                "dropped_rewrites": ["Player (empty response)"],
            },
            m,
        )
        kinds = sorted(w.kind for w in m.pending_warnings)
        assert kinds == ["dropped_edit_target", "unresolved_edit_target"]

    def test_the_flow_wires_dropped_rewrites_end_to_end(self):
        """rewrite_symbol must read it back to accumulate, and finalize must
        declare it, or the list is filtered out before the warning."""
        compiled = json.loads((ROOT / "flows" / "compiled.json").read_text())
        rewrite = compiled["patch"]["steps"]["rewrite_symbol"]
        assert "dropped_rewrites" in rewrite["context"]["optional"]
        finalize = compiled["patch"]["steps"]["finalize"]["context"]["optional"]
        assert "dropped_rewrites" in finalize
