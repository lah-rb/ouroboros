"""Multi-run test sessions: launch capture + the close question.

THE HISTORY THESE PIN, in order:

1. Charters can require state that spans program runs (save → relaunch →
   load → verify). ``process_exited`` used to force-close the session,
   making those arcs structurally impossible — and the trigger itself was
   DEAD: true 0 times in 5,162 interactions across the hy3 run (a
   settle/exit race, fixed in pty_session and pinned there).

2. The first fix (68e8035) confirmed every model-chosen close through a
   SECOND menu (ask_resume: resume/conclude) — and reproduced the 779
   menu-confusion class within an hour of first firing: 2 of 3 turns came
   back in PLAN vocabulary ({"choice": "send_input", ...}), unparseable,
   vs 0 of 66 at plan_interaction. Perversely, a plan-shape answer means
   "keep testing" but fell through no_answer → close_session.

3. Current design (owner's ruling): ONE menu, and ONE question per close
   or program exit — injected into the next plan_interaction turn via
   session_injections, zero extra inference: end the session, or keep
   going? The model answers with the plan menu. A close on that turn ends
   the session at once and does not count; any other action clears the
   pending flag and the session goes on (relaunching with its ordinary
   shell_command when the program has exited: the question names the
   captured launch command verbatim). At most _MAX_CLOSE_QUESTIONS
   questions per session, never reset; past them a close is honoured
   without one.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.actions.interactive_actions import (
    _MAX_CLOSE_QUESTIONS,
    _last_child_running,
    action_confirm_close_gate,
    action_send_interaction,
)
from agent.effects.mock import MockEffects
from agent.models import AMBIENT_CONTEXT_KEYS, FlowMeta, StepInput
from agent.resolvers.rule import resolve_rule

ROOT = Path(__file__).resolve().parents[1]


def _si(effects, context) -> StepInput:
    return StepInput(
        context=dict(context),
        params={},
        meta=FlowMeta(flow_name="run_session", step_id="x"),
        effects=effects,
    )


# ══════════════════════════════════════════════════════════════════════
# Launch capture — the close question and quality_gate's probes consume it
# ══════════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
async def test_first_shell_command_captured_as_launch_command():
    effects = MockEffects()
    out = await action_send_interaction(
        _si(
            effects,
            {
                "mcp_connection_id": "c1",
                "mcp_session_id": "s1",
                "session_history": [],
                "planned_action": "shell_command",
                "planned_action_arg": "python main.py world.yaml",
            },
        )
    )
    assert out.result["command_sent"] is True
    assert out.context_updates["launch_command"] == "python main.py world.yaml"

    # A later shell command (e.g. cat save.json) must NOT overwrite it.
    out2 = await action_send_interaction(
        _si(
            effects,
            {
                "mcp_connection_id": "c1",
                "mcp_session_id": "s1",
                "session_history": out.context_updates["session_history"],
                "launch_command": "python main.py world.yaml",
                "planned_action": "shell_command",
                "planned_action_arg": "cat save.json",
            },
        )
    )
    assert "launch_command" not in out2.context_updates


@pytest.mark.asyncio
async def test_send_interaction_records_liveness_per_turn():
    """The gate reads this field; if the recorder stops writing it the gate
    silently falls back to guessing from status."""
    effects = MockEffects()
    out = await action_send_interaction(
        _si(
            effects,
            {
                "mcp_connection_id": "c1",
                "mcp_session_id": "s1",
                "session_history": [],
                "planned_action": "send_input",
                "planned_action_arg": "look\n",
            },
        )
    )
    assert "child_running" in out.context_updates["session_history"][-1]


def test_liveness_is_read_from_the_last_turn_that_recorded_it():
    assert _last_child_running([{"status": "settled", "child_running": True}]) is True
    assert (
        _last_child_running(
            [
                {"status": "settled", "child_running": True},
                {"status": "process_exited", "child_running": False},
            ]
        )
        is False
    )
    # A history with no liveness recorded at all (pre-existing entries)
    # falls back to process_exited status, then to "running".
    assert _last_child_running([{"status": "process_exited"}]) is False
    assert _last_child_running([{"status": "settled"}]) is True
    assert _last_child_running([]) is False


# ══════════════════════════════════════════════════════════════════════
# The close question — asked once per close; a close answers it
# ══════════════════════════════════════════════════════════════════════


_EXITED_HISTORY = [
    {"turn": 0, "status": "settled", "child_running": True},
    {"turn": 1, "status": "process_exited", "child_running": False},
]
_RUNNING_HISTORY = [{"turn": 0, "status": "settled", "child_running": True}]


def _gate_ctx(history, **kw):
    ctx = {
        "mcp_session_id": "s1",
        "inference_session_id": "inf1",
        "session_history": history,
        "launch_command": "python main.py",
    }
    ctx.update(kw)
    return ctx


@pytest.mark.asyncio
async def test_a_close_queues_the_question_and_returns_to_the_plan_menu():
    out = await action_confirm_close_gate(
        _si(
            MockEffects(),
            _gate_ctx(
                _EXITED_HISTORY,
                planned_action="close",
                planned_action_arg="all done",
            ),
        )
    )
    assert out.result["question_asked"] is True
    assert out.context_updates["close_questions"] == 1
    assert out.context_updates["close_question_pending"] is True

    injections = out.context_updates.get("session_injections") or []
    assert len(injections) == 1
    question = injections[0]
    # LEADS by contradicting the runtime's automatic
    # "[Your previous selection of 'close' ... was accepted and executed.]"
    assert question.lstrip().startswith("[The session has NOT closed yet.")
    assert "Do you want to end the session" in question
    # Names the relaunch option and the literal command it runs — the model
    # must not have to remember its own launch command at the exit boundary.
    assert "relaunch, which runs `python main.py` again" in question
    # Echoes the model's own stated reason.
    assert "all done" in question
    assert "EXITED" in question


@pytest.mark.asyncio
async def test_the_question_reads_differently_while_the_program_still_runs():
    """Telling the model to relaunch a program that is ALIVE would have it
    type `python main.py` into the game's own stdin."""
    out = await action_confirm_close_gate(
        _si(MockEffects(), _gate_ctx(_RUNNING_HISTORY))
    )
    question = (out.context_updates.get("session_injections") or [""])[0]
    assert "RUNNING" in question
    assert "send_input" in question
    assert "Start it again" not in question


@pytest.mark.asyncio
async def test_a_close_that_answers_the_question_ends_the_session_and_is_free():
    out = await action_confirm_close_gate(
        _si(
            MockEffects(),
            _gate_ctx(
                _RUNNING_HISTORY,
                planned_action="close",
                close_questions=1,
                close_question_pending=True,
            ),
        )
    )
    assert out.result["question_asked"] is False
    assert out.result["answered"] is True
    assert "close_questions" not in out.context_updates
    assert not out.context_updates.get("session_injections")


@pytest.mark.asyncio
async def test_past_the_backstop_a_close_is_honoured_without_a_question():
    out = await action_confirm_close_gate(
        _si(
            MockEffects(),
            _gate_ctx(_EXITED_HISTORY, close_questions=_MAX_CLOSE_QUESTIONS),
        )
    )
    assert out.result["question_asked"] is False
    assert out.result["answered"] is False
    assert not (out.context_updates or {}).get("session_injections")


@pytest.mark.asyncio
async def test_a_session_that_was_asked_once_is_asked_again():
    """A save → quit → relaunch → load arc needs two questions: one at the
    exit, one at the final close."""
    assert _MAX_CLOSE_QUESTIONS >= 2
    out = await action_confirm_close_gate(
        _si(MockEffects(), _gate_ctx(_EXITED_HISTORY, close_questions=1))
    )
    assert out.result["question_asked"] is True
    assert out.context_updates["close_questions"] == 2


# ── The pending flag: cleared by any action but close ──────────────────


_CHILD_UP = {
    "output": "You are in a cave.\n> ",
    "status": "settled",
    "interactive_child": True,
}
_CHILD_GONE = {
    "output": "Goodbye.\n$ ",
    "status": "process_exited",
    "interactive_child": False,
}


def _send_ctx(planned_action, arg, **kw):
    ctx = {
        "mcp_connection_id": "c1",
        "mcp_session_id": "s1",
        "session_history": list(_RUNNING_HISTORY),
        "launch_command": "python main.py",
        "planned_action": planned_action,
        "planned_action_arg": arg,
    }
    ctx.update(kw)
    return ctx


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "planned_action, arg",
    [
        ("send_input", "look\n"),
        ("shell_command", "ls"),
        ("read_output", None),
    ],
)
async def test_any_action_but_close_clears_the_pending_question(planned_action, arg):
    effects = MockEffects()
    effects._state["mcp_tool_responses"] = {
        "send_input": dict(_CHILD_UP),
        "read_output": dict(_CHILD_UP),
    }
    out = await action_send_interaction(
        _si(effects, _send_ctx(planned_action, arg, close_question_pending=True))
    )
    assert out.result["command_sent"] is True
    assert out.context_updates["close_question_pending"] is False


# ── Whole sessions through the compiled flow ───────────────────────────


_ACTIONS = {
    "confirm_close_gate": action_confirm_close_gate,
    "send_interaction": action_send_interaction,
}
_PLAN_ENDS = ("plan_interaction", "close_session", "close_failure")


class _Session:
    """Drives a session flow's plan → execute_interaction / confirm_close
    loop the way the runtime does: each step sees only the keys it declares
    (plus the ambient ones), its context_updates merge into the accumulator,
    and its compiled rule resolver picks the next step. The test scripts the
    plan turns; ``questions`` collects every question the model was shown."""

    def __init__(self, flow_name="run_session"):
        compiled = json.loads((ROOT / "flows" / "compiled.json").read_text())
        self.flow = compiled[flow_name]
        self.effects = MockEffects()
        self.effects._state["mcp_tool_responses"] = {"send_input": dict(_CHILD_UP)}
        self.acc = {
            "mcp_connection_id": "c1",
            "mcp_session_id": "s1",
            "inference_session_id": "inf1",
            "inference_response": "",
            "launch_command": "python main.py",
            "session_history": list(_RUNNING_HISTORY),
        }
        self.questions: list[str] = []

    async def _step(self, name):
        step = self.flow["steps"][name]
        declared = set(step["context"]["required"]) | set(step["context"]["optional"])
        ctx = {k: self.acc[k] for k in declared | AMBIENT_CONTEXT_KEYS if k in self.acc}
        out = await _ACTIONS[step["action"]](_si(self.effects, ctx))
        self.acc.update(out.context_updates or {})
        return resolve_rule(step["resolver"], out, self.acc, {})

    async def choose(self, choice, arg="", program=None):
        """One plan turn: the model reads what was queued for it, then picks
        ``choice``; ``program`` is how the program answers a send. Returns
        where the session lands: plan_interaction (it goes on) or
        close_session (it ended)."""
        self.questions += self.acc.pop("session_injections", None) or []
        if program is not None:
            self.effects._state["mcp_tool_responses"] = {"send_input": dict(program)}
        self.acc["planned_action"] = choice
        self.acc["planned_action_arg"] = arg
        step = self.flow["steps"]["plan_interaction"]["turn"]["transitions"]["options"][
            choice
        ]
        while step not in _PLAN_ENDS:
            step = await self._step(step)
        return step

    def queued(self):
        return list(self.acc.get("session_injections") or [])


@pytest.mark.asyncio
@pytest.mark.parametrize("flow_name", ["run_session", "consumer_session"])
async def test_a_finished_session_costs_one_extra_turn(flow_name):
    """close → question → close: ended. The second close is the answer, so
    it is honoured at once and does not count."""
    s = _Session(flow_name)
    assert await s.choose("close", "every item exercised") == "plan_interaction"
    assert len(s.queued()) == 1
    assert await s.choose("close", "yes, done") == "close_session"
    assert len(s.questions) == 1
    assert s.acc["close_questions"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("flow_name", ["run_session", "consumer_session"])
async def test_a_bare_close_is_asked_about_and_a_second_bare_close_ends_it(flow_name):
    """{"choice": "close"} with no reason: the plan turn accepts it (the
    reason is optional) and reads the reason as "", the question says no
    reason was given, and a second bare close ends the session."""
    from agent.models import TurnDefinition
    from agent.runtime import _extract_menu_arg, _missing_menu_arg
    from tests.conftest import compiled_flow

    turn = TurnDefinition.model_validate(
        compiled_flow(flow_name)["steps"]["plan_interaction"]["turn"]
    )
    bare = json.dumps({"choice": "close"})
    assert _missing_menu_arg(turn, "close", bare, {}) is None
    reason = _extract_menu_arg(turn, "close", bare, {})
    assert reason == ""
    s = _Session(flow_name)
    assert await s.choose("send_input", "look\n") == "plan_interaction"
    assert await s.choose("close", reason) == "plan_interaction"
    (question,) = s.queued()
    assert "You gave no reason." in question
    assert "look" not in question
    assert await s.choose("close", reason) == "close_session"
    assert len(s.questions) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("flow_name", ["run_session", "consumer_session"])
async def test_keeping_going_is_not_asked_again_until_the_next_close(flow_name):
    s = _Session(flow_name)
    assert await s.choose("close", "done") == "plan_interaction"
    # Keep going: the send runs, nothing new is asked, the question is answered.
    assert await s.choose("send_input", "inventory\n") == "plan_interaction"
    assert s.queued() == []
    assert s.acc["close_question_pending"] is False
    assert await s.choose("send_input", "look\n") == "plan_interaction"
    assert s.queued() == []
    # The next close is a new close, and is asked about.
    assert await s.choose("close", "now done") == "plan_interaction"
    assert len(s.queued()) == 1
    assert await s.choose("close", "yes") == "close_session"
    assert len(s.questions) == 2


@pytest.mark.asyncio
async def test_after_the_backstop_a_close_ends_the_session_without_a_question():
    """Close (question 1), keep going until the program ends (question 2),
    relaunch: the next close is honoured at once, relaunch or not."""
    assert _MAX_CLOSE_QUESTIONS == 2
    s = _Session()
    assert await s.choose("close", "done") == "plan_interaction"
    assert await s.choose("send_input", "quit\n", _CHILD_GONE) == "plan_interaction"
    assert await s.choose("shell_command", "python main.py", _CHILD_UP) == (
        "plan_interaction"
    )
    assert await s.choose("close", "done") == "close_session"
    assert len(s.questions) == 2
    assert s.queued() == []


@pytest.mark.asyncio
async def test_a_relaunch_does_not_refill_the_backstop():
    """Exit (question 1), relaunch, close (question 2), keep going, exit
    again: the session ends there, because the count is the session's."""
    assert _MAX_CLOSE_QUESTIONS == 2
    s = _Session()
    assert await s.choose("send_input", "quit\n", _CHILD_GONE) == "plan_interaction"
    assert await s.choose("shell_command", "python main.py", _CHILD_UP) == (
        "plan_interaction"
    )
    assert await s.choose("close", "done") == "plan_interaction"
    assert await s.choose("send_input", "quit\n", _CHILD_GONE) == "close_session"
    assert len(s.questions) == 2


@pytest.mark.asyncio
async def test_the_exit_path_asks_the_same_question_and_a_relaunch_brings_it_back():
    s = _Session()
    # The program run ends: the gate asks, the session stays open.
    assert await s.choose("send_input", "quit\n", _CHILD_GONE) == "plan_interaction"
    (question,) = s.queued()
    assert "Do you want to end the session" in question
    assert "EXITED" in question
    assert "relaunch, which runs `python main.py` again" in question
    assert "quit" not in question  # the stale arg is not a close reason
    # Keep going: the launch command typed as a shell_command still brings it
    # back (relaunch, which the question names, is tested below).
    assert await s.choose("shell_command", "python main.py", _CHILD_UP) == (
        "plan_interaction"
    )
    assert s.acc["session_history"][-1]["child_running"] is True
    assert s.acc["close_question_pending"] is False
    assert s.queued() == []


@pytest.mark.asyncio
async def test_a_close_that_answers_the_exit_question_ends_the_session():
    s = _Session()
    assert await s.choose("send_input", "quit\n", _CHILD_GONE) == "plan_interaction"
    assert await s.choose("close", "brief done") == "close_session"
    assert len(s.questions) == 1


@pytest.mark.asyncio
async def test_the_queue_is_appended_to_not_replaced():
    """Another producer's pending injection must survive the question."""
    out = await action_confirm_close_gate(
        _si(
            MockEffects(),
            _gate_ctx(_EXITED_HISTORY, session_injections=["earlier message"]),
        )
    )
    injections = out.context_updates.get("session_injections") or []
    assert injections[0] == "earlier message"
    assert len(injections) == 2


def test_the_rendered_question_has_no_unsubstituted_tokens():
    """THE DEAD-PLACEHOLDER REGRESSION: v1's prompt used a bare
    {close_state_line}, the interpolation regex only substitutes
    {context.*} forms, and a live model read the literal placeholder for a
    full run. The question is rendered by the action, so every token must be
    gone by the time it is queued."""
    import re

    from agent.actions.interactive_actions import _render_close_question

    for child_running in (True, False):
        for voluntary in (True, False):
            text = _render_close_question(
                child_running, "python main.py", "why not", voluntary
            )
            leftover = re.findall(r"\{[a-z_]+\}", text)
            assert not leftover, f"unsubstituted tokens reached the model: {leftover}"


def test_the_question_spells_out_both_answers_and_the_second_run():
    from agent.loader import load_prompt_text

    text = load_prompt_text("run_in_terminal/close_notice")
    assert text.lstrip().startswith("[The session has NOT closed yet.")
    assert "choose close" in text
    assert "any other action" in text
    assert "second run" in text, "the save→relaunch→load arc must be named"


# ══════════════════════════════════════════════════════════════════════
# Graph pins — one menu shape per session is the invariant
# ══════════════════════════════════════════════════════════════════════


class TestOneMenuPerSession:
    @staticmethod
    def _flow():
        return json.loads((ROOT / "flows" / "compiled.json").read_text())["run_session"]

    def test_the_second_menu_is_gone(self):
        """The 779 lesson, learned twice now: two menu shapes in one session
        KV and the model reverts to the dominant one. ask_resume ran 2/3
        unparseable within an hour of first firing."""
        steps = self._flow()["steps"]
        for dead in ("ask_resume", "resume_session", "do_relaunch"):
            assert dead not in steps, f"{dead} reintroduces the second menu"
        menus = [
            name
            for name, s in steps.items()
            if (s.get("turn") or {}).get("response_shape") == "menu_compound"
        ]
        assert menus == [
            "plan_interaction"
        ], f"run_session must have exactly ONE menu step, found {menus}"

    def test_a_voluntary_close_routes_through_the_gate(self):
        opts = self._flow()["steps"]["plan_interaction"]["turn"]["transitions"][
            "options"
        ]
        assert opts["close"] == "confirm_close"

    def test_the_gate_loops_back_to_the_one_menu_or_closes(self):
        rules = self._flow()["steps"]["confirm_close"]["resolver"]["rules"]
        targets = [r["transition"] for r in rules]
        assert targets == ["plan_interaction", "close_session"]
        assert "question_asked" in rules[0]["condition"]

    def test_session_done_and_process_exited_still_enter_the_gate(self):
        rules = self._flow()["steps"]["execute_interaction"]["resolver"]["rules"]
        for cond in ("session_done", "process_exited"):
            hit = [r for r in rules if cond in r["condition"]]
            assert hit and hit[0]["transition"] == "confirm_close", cond

    def test_the_safeguards_still_close_immediately(self):
        """stuck_detected / no_answer fire when the model is ALREADY
        malfunctioning — a question turn spends budget to fail the same way."""
        steps = self._flow()["steps"]
        rules = steps["execute_interaction"]["resolver"]["rules"]
        stuck = [r for r in rules if "stuck_detected" in r["condition"]]
        assert stuck and stuck[0]["transition"] == "close_session"
        plan = steps["plan_interaction"]["turn"]["transitions"]
        assert plan["no_answer"] == "close_session"

    def test_relaunch_program_is_fully_retired(self):
        """Dead machinery left registered is how the next confusion starts."""
        from agent.actions.registry import build_action_registry

        assert not build_action_registry().has("relaunch_program")
        compiled = json.loads((ROOT / "flows" / "compiled.json").read_text())
        assert "relaunch_program" not in json.dumps(compiled)


@pytest.mark.asyncio
async def test_a_stale_arg_is_never_echoed_as_a_close_reason():
    """FOUND LIVE on the first exited-path firing: the session entered the
    gate via process_exited right after a send_input, so planned_action_arg
    still held the previous turn's text — and the gate told the model
    'Your stated reason for closing was: "attack"'. Only the model's own
    `close` carries a real reason."""
    out = await action_confirm_close_gate(
        _si(
            MockEffects(),
            _gate_ctx(
                _EXITED_HISTORY,
                planned_action="send_input",
                planned_action_arg="attack\n",
            ),
        )
    )
    question = (out.context_updates.get("session_injections") or [""])[0]
    assert "attack" not in question
    assert "stated reason" not in question
    assert "The program run ended" in question


@pytest.mark.parametrize("flow_name", ["run_session", "consumer_session"])
class TestCloseQuestionWiring:
    """The step context is a FILTER: an undeclared key reads as its default,
    not as an error (a relaunch reset once shipped twice as a silent no-op
    for that reason). Both session flows run the same gate, so both must
    declare its keys; the compiled flow is the only place to pin that."""

    @staticmethod
    def _steps(flow_name):
        return json.loads((ROOT / "flows" / "compiled.json").read_text())[flow_name][
            "steps"
        ]

    def test_the_send_step_reads_and_clears_the_pending_flag(self, flow_name):
        step = self._steps(flow_name)["execute_interaction"]
        assert "close_question_pending" in step["context"]["optional"]
        assert "close_question_pending" in step["publishes"]

    def test_the_gate_reads_and_publishes_its_state(self, flow_name):
        step = self._steps(flow_name)["confirm_close"]
        for key in ("close_questions", "close_question_pending"):
            assert key in step["context"]["optional"]
            assert key in step["publishes"]

    def test_the_close_option_says_a_close_is_confirmed_once(self, flow_name):
        plan = self._steps(flow_name)["plan_interaction"]
        close = plan["turn"]["response"]["options"]["close"]
        assert "confirmed once" in close["description"]


# ── The relaunch option: the framework runs the saved launch command ───


def _sent(s):
    """What the session typed into the terminal, in order."""
    return [
        c.args.get("text")
        for c in s.effects.calls_to("mcp_call_tool")
        if c.args.get("tool") == "send_input"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("flow_name", ["run_session", "consumer_session"])
async def test_after_an_exit_relaunch_brings_the_program_back(flow_name):
    """quit -> the question names relaunch -> relaunch runs the saved launch
    command, the program is back, the question is answered and the session
    goes on. Before: consumer_session had no way to start it again."""
    s = _Session(flow_name)
    assert await s.choose("send_input", "quit\n", _CHILD_GONE) == "plan_interaction"
    (question,) = s.queued()
    assert "relaunch, which runs `python main.py` again" in question
    assert await s.choose("relaunch", "", _CHILD_UP) == "plan_interaction"
    last = s.acc["session_history"][-1]
    assert (last["action"], last["input"], last["child_running"]) == (
        "relaunch",
        "python main.py",
        True,
    )
    assert _sent(s)[-1] == "python main.py\n"
    assert s.acc["close_question_pending"] is False
    assert await s.choose("send_input", "look\n", _CHILD_UP) == "plan_interaction"
    assert _sent(s)[-1] == "look\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("flow_name", ["run_session", "consumer_session"])
async def test_relaunch_while_the_program_runs_is_refused_not_run(flow_name):
    """The command would be typed into the running program's input: nothing
    is sent, the reason is the turn's output, and the session goes on."""
    s = _Session(flow_name)
    sent = len(_sent(s))
    assert await s.choose("relaunch", "") == "plan_interaction"
    assert len(_sent(s)) == sent
    last = s.acc["session_history"][-1]
    assert last["status"] == "refused"
    assert last["input"] == "relaunch"
    assert "still running" in last["output"]
    assert last["child_running"] is True


@pytest.mark.asyncio
async def test_relaunch_before_anything_was_launched_is_refused():
    s = _Session()
    s.acc["launch_command"] = ""
    assert await s.choose("relaunch", "") == "plan_interaction"
    assert "nothing to run" in s.acc["session_history"][-1]["output"]
    assert _sent(s) == []


@pytest.mark.asyncio
async def test_a_refusal_chosen_again_and_again_meets_the_stuck_detector():
    """A refused choice is a recorded turn like any other: the fifth identical
    one closes the session as a repetition."""
    s = _Session()
    ends = [await s.choose("relaunch", "") for _ in range(5)]
    assert ends == ["plan_interaction"] * 4 + ["close_session"]


@pytest.mark.parametrize("flow_name", ["run_session", "consumer_session"])
def test_the_relaunch_option_takes_no_argument_and_says_what_it_does(flow_name):
    compiled = json.loads((ROOT / "flows" / "compiled.json").read_text())
    turn = compiled[flow_name]["steps"]["plan_interaction"]["turn"]
    option = turn["response"]["options"]["relaunch"]
    assert "arg" not in option
    assert "start it again" in option["description"].lower()
    assert turn["transitions"]["options"]["relaunch"] == "execute_interaction"


# ── An apply_patch attempt does not end the session ────────────────────


@pytest.mark.asyncio
async def test_an_apply_patch_attempt_is_refused_and_the_session_goes_on():
    """Its message tells the model to keep exercising the behaviour, so the
    session goes on: the message is the turn's output. Before: the attempt
    ended the session as a failure (close_failure) and the message reached
    nobody."""
    s = _Session()
    patch = "apply_patch <<'EOF'\n*** Begin Patch\n*** End Patch\nEOF"
    assert await s.choose("shell_command", patch) == "plan_interaction"
    last = s.acc["session_history"][-1]
    assert last["status"] == "refused"
    assert last["input"] == patch
    assert "the file was NOT changed" in last["output"]
    assert _sent(s) == []
    assert await s.choose("send_input", "look\n", _CHILD_UP) == "plan_interaction"
