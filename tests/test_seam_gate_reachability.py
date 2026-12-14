"""The seam gate stops burning its budget on code that cannot run.

THE EVIDENCE (2026-07-30): the gate's fail-open WARNING fired 8 times across
the run corpus. Five were ONE devstral run re-reporting
``GameEngine._handle_flee`` — a real AttributeError sitting inside
``_handle_command``, a second dispatcher the model wrote while migrating to
helper style and then never wired up (``run()`` still called the original,
which handled flee inline). The seam could not execute; the fix loop spent
all three attempts on it; the phase exited claiming unresolved seams.

Three behaviours are pinned here:
  * a seam reachable only from dead code is REPORTED, never blocking
  * a missing DEFINITION is dispatched as "add it", not as "fix the caller" —
    the old directive pointed at the call site, which is why three identical
    attempts re-edited the caller and never wrote the method
  * dead duplicates and orphaned module-level methods are surfaced, since no
    other check sees them (an orphan is a definition, not an attribute
    access, so the typecheck half is structurally blind to it)

The reachability analysis is deliberately biased toward calling things LIVE:
a false "dead" suppresses a real seam.
"""

from __future__ import annotations

import pytest

from agent.actions.batch_structural_actions import _symbol_reachability

# ── the real artifact's shape, reduced ────────────────────────────────

DEVSTRAL = {
    "engine.py": '''
class GameEngine:
    def __init__(self):
        self.player = None

    def run(self):
        while True:
            response = self.handle_command({"command": "flee"})

    def handle_command(self, command):
        """Handle a parsed command."""
        cmd = command["command"]
        if cmd == "flee":
            return "You flee!"
        elif cmd == "talk":
            return self._talk_to_npc(command["npc"])

    def _talk_to_npc(self, npc):
        return "hi"

    def _use_item(self, item_name):
        return "used"

    def _handle_command(self, command):
        """Handle a parsed command."""
        cmd = command.get("command")
        if cmd == "flee":
            return self._handle_flee()
        elif cmd == "use":
            return self._use_item(command.get("item", ""))
        return ""


def _use_item(self, item_name):
    return "used"
''',
    "main.py": """
from engine import GameEngine

def main():
    GameEngine().run()
""",
}


class TestReachability:
    def test_finds_only_the_dead_dispatcher(self):
        r = _symbol_reachability(DEVSTRAL)
        assert r["dead"] == {"engine.py::GameEngine._handle_command"}, (
            "handle_command/run/_talk_to_npc are all reached; only the "
            "unwired second dispatcher is dead"
        )

    def test_the_seam_is_reachable_from_dead_code_only(self):
        r = _symbol_reachability(DEVSTRAL)
        assert r["access_sites"]["_handle_flee"] == {
            "engine.py::GameEngine._handle_command"
        }
        assert r["access_sites"]["_handle_flee"] <= r["dead"]

    def test_orphaned_module_level_method(self):
        """`def _use_item(self, ...)` at module level fell out of its class on
        a splice. No other check sees it — it is a definition, not an
        attribute access."""
        assert _symbol_reachability(DEVSTRAL)["orphans"] == ["engine.py::_use_item"]

    def test_dead_duplicate_pair(self):
        assert _symbol_reachability(DEVSTRAL)["dead_dupes"] == [
            (
                "engine.py::GameEngine._handle_command",
                "engine.py::GameEngine.handle_command",
            )
        ]

    def test_reachability_is_single_level_by_design(self):
        """`_use_item` is referenced ONLY from the dead dispatcher, and is
        still counted live. Transitive elimination would be more thorough and
        much riskier — one wrong 'dead' silences a real seam. The orphan check
        is what catches the module-level `_use_item` regardless, which is
        exactly how it was found in the real artifact."""
        r = _symbol_reachability(DEVSTRAL)
        assert "engine.py::GameEngine._use_item" not in r["dead"]
        assert "engine.py::_use_item" in r["orphans"]


class TestBiasTowardLive:
    """A false 'dead' silences a real seam, so each of these must stay live."""

    def test_dunders_are_live(self):
        r = _symbol_reachability(
            {"a.py": "class C:\n    def __init__(self):\n        pass\n"}
        )
        assert r["dead"] == set()

    def test_string_reference_counts_as_live(self):
        """getattr / dynamic dispatch — the name only ever appears in a string."""
        src = {
            "a.py": (
                "class C:\n"
                "    def handler(self):\n"
                "        return 1\n"
                "    def go(self, n):\n"
                "        return getattr(self, 'handler')()\n"
                "c = C()\n"
                "c.go(1)\n"
            )
        }
        assert "a.py::C.handler" not in _symbol_reachability(src)["dead"]

    def test_decorated_is_live(self):
        src = {
            "a.py": "import functools\n@functools.cache\ndef helper():\n    return 1\n"
        }
        assert _symbol_reachability(src)["dead"] == set()

    def test_recursion_alone_is_not_reachability(self):
        """A function that only calls itself is still unreachable."""
        src = {"a.py": "def loop(n):\n    return loop(n - 1)\n"}
        assert _symbol_reachability(src)["dead"] == {"a.py::loop"}

    def test_main_is_implicitly_live(self):
        assert (
            _symbol_reachability({"a.py": "def main():\n    return 1\n"})["dead"]
            == set()
        )

    def test_syntax_error_file_is_skipped_not_crashed(self):
        r = _symbol_reachability(
            {"bad.py": "def (:\n", "ok.py": "def main():\n    pass\n"}
        )
        assert r["dead"] == set()


# ── the gate's use of it ──────────────────────────────────────────────
#
# Through the structural sweep's phase exit, as the gate runs in a mission.
# (Until 2026-12-13 these were source-text pins; with them in place, making
# dead-code seams block again passed every seam-gate test.)


def _sweep_input(tmp_path, sources: dict[str, str]):
    from agent.effects.mock import MockEffects
    from agent.models import FlowMeta, StepInput
    from agent.persistence.models import (
        ArchitectureState,
        GoalRecord,
        MissionConfig,
        MissionState,
        ModuleSpec,
    )

    for name in sources:
        (tmp_path / name).write_text("# on disk\n")
    mission = MissionState(
        objective="t",
        status="active",
        config=MissionConfig(working_directory=str(tmp_path), structural_mode="serial"),
        architecture=ArchitectureState(
            run_command="python main.py",
            creation_order=list(sources),
            modules=[ModuleSpec(file=f, responsibility=f) for f in sources],
        ),
        goals=[
            GoalRecord(
                description=f,
                type="structural",
                associated_files=[f],
                status="complete",
            )
            for f in sources
        ],
    )
    return mission, StepInput(
        context={"mission": mission},
        effects=MockEffects(mission=mission, files=dict(sources)),
        meta=FlowMeta(flow_name="mission_control", step_id="structural_sweep_next"),
    )


def _tagged(mission, tag: str) -> list:
    return [n for n in mission.notes if tag in (n.tags or [])]


@pytest.mark.asyncio
async def test_a_seam_reachable_only_from_dead_code_is_reported_not_dispatched(
    tmp_path,
):
    """The devstral run: `_handle_flee` is missing, but only the unwired
    second dispatcher calls it. The phase exits; the seam, the dead duplicate
    and the orphan are one advisory note, and no fix attempt is booked."""
    from agent.actions.mission_actions import action_structural_sweep_next

    mission, si = _sweep_input(tmp_path, DEVSTRAL)
    out = await action_structural_sweep_next(si)
    assert out.result.get("sweep_complete") is True
    assert "dispatch_config" not in (out.context_updates or {})
    (advisory,) = _tagged(mission, "seam_gate_advisory")
    assert "_handle_flee" in advisory.content
    assert (
        "dead duplicate: engine.py::GameEngine._handle_command duplicates live "
        "engine.py::GameEngine.handle_command" in advisory.content
    )
    assert "engine.py::_use_item" in advisory.content
    assert _tagged(mission, "seam_gate") == []
    assert all(g.status == "complete" for g in mission.goals)


@pytest.mark.asyncio
async def test_a_seam_with_one_live_caller_blocks_though_a_dead_one_shares_it(
    tmp_path,
):
    """A seam is suppressed only when EVERY access site is dead: here the live
    dispatcher calls `_handle_flee` too, so it is a real defect."""
    from agent.actions.mission_actions import action_structural_sweep_next

    live = dict(DEVSTRAL)
    live["engine.py"] = live["engine.py"].replace(
        'return "You flee!"', "return self._handle_flee()"
    )
    mission, si = _sweep_input(tmp_path, live)
    out = await action_structural_sweep_next(si)
    assert out.result.get("sweep_complete") is False
    dc = out.context_updates["dispatch_config"]
    assert dc["target_file_path"] == "engine.py"
    assert "_handle_flee" in dc["error_output"]


@pytest.mark.asyncio
async def test_a_dead_use_does_not_hide_a_live_one_in_the_same_file(tmp_path):
    """Each missing member is decided on its own. Until 2026-12-14 the gate
    took a file's whole typecheck output as one seam and read the FIRST
    member in it: a dead function's use, listed first, sent the whole file
    (with the live `main`'s use) to the advisory note, and the phase closed
    over a reachable AttributeError."""
    from agent.actions.mission_actions import action_structural_sweep_next

    mission, si = _sweep_input(
        tmp_path,
        {
            "foo.py": (
                "class Foo:\n    def __init__(self):\n        self.x = 1\n\n"
                "    def real(self):\n        return self.x\n"
            ),
            "user.py": (
                "from foo import Foo\n\n\n"
                "def old_handler():\n    f = Foo()\n    return f.gone\n\n\n"
                "def main():\n    f = Foo()\n    return f.missing\n"
            ),
        },
    )
    out = await action_structural_sweep_next(si)
    assert out.result.get("sweep_complete") is False
    dc = out.context_updates["dispatch_config"]
    assert dc["target_file_path"] == "user.py"
    assert "Foo.missing" in dc["error_output"]
    assert "Foo.gone" not in dc["error_output"]
    (advisory,) = _tagged(mission, "seam_gate_advisory")
    assert "Foo.gone" in advisory.content
    assert "Foo.missing" not in advisory.content
