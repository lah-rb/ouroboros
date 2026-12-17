"""The stream gate's session arm (onboarding/stream_gate.py, THE SESSION ARM): its verdict when LLMVP's greedy text
and llama-completion's part, read by margin over a replay that teacher-forces llama-completion's tokens through
LLMVP's session (2026-12-17: on the rig's Inkling configs the texts parted at a 0.08-logit word, and the same
effort-100 head without the swap parted at the same word, roles reversed)."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sg = importlib.import_module("onboarding.stream_gate")

EPS = sg.NEAR_TIE_EPS
LLMVP_TEXT = "The user asks to count. This is a simple task. Need answer."
REF_TEXT = "The user asks to count. This is a straightforward task. Need answer."
#: llama-completion's run as session_main records it: the generated text, then the tool's END_OF_RUN
REF_RUN = {"text": REF_TEXT + sg.END_OF_RUN, "rc": 0}


def _ouro(text=LLMVP_TEXT) -> dict:
    """The LLMVP side's record (session_child) with its preconditions met."""
    return {"g1": {"status": "PASSED"}, "prompt_tokens_equal": True, "text": text, "n_gen": 12,
            "turn_tokens": [[1, 2], [3], [4, 5]], "prompt_ids": [9, 9, 9]}  # fmt: skip


def _row(argmax, ref, gap=0.0, margin=3.0) -> dict:
    """One replay position (replay_child): LLMVP's top token, the top-two margin and the logit of
    llama-completion's token ``gap`` under the top."""
    return {"argmax": argmax, "top1": 10.0, "at_ref": 10.0 - gap, "margin": margin,
            "argmax_piece": f"<{argmax}>", "ref_piece": f"<{ref}>"}  # fmt: skip


def _replay(rows_spec) -> dict:
    """A replay over (reference token, LLMVP's top token, gap, margin) per position."""
    ids = [ref for ref, _top, _gap, _margin in rows_spec]
    rows = [_row(top, ref, gap, margin) for ref, top, gap, margin in rows_spec]
    return {"reference_ids": ids, "round_trip": True, "tokenized_back": None, "turns_taken": [True] * 4,
            "prompt_equal": True, "rows": rows}  # fmt: skip


def _judge(ouro=None, ref=None, replay=None) -> dict:
    return sg.judge_session(ouro or _ouro(), ref or REF_RUN, replay, eps=EPS)


def test_identical_texts_pass_as_identical_without_a_margin_reading():
    got = _judge(_ouro(REF_TEXT), replay=None)
    assert got["status"] == "PASSED" and got["match"] == sg.SessionMatch.IDENTICAL.value
    assert "identical" in got["why"]


def test_a_parting_at_a_near_tie_passes_and_says_where_and_by_how_much():
    """Every reference token is LLMVP's top token or within eps of it: PASSED, typed as a near tie, with the
    character and token position where the texts part, the margin there and the near-tie count.
    """
    spec = [
        (10, 10, 0.0, 4.0),
        (11, 11, 0.0, 0.2),
        (12, 13, 0.08, 0.08),
        (14, 14, 0.0, 2.0),
    ]
    got = _judge(replay=_replay(spec))
    assert got["status"] == "PASSED" and got["match"] == sg.SessionMatch.NEAR_TIE.value
    # the first differing character: "s" is common to "simple" and "straightforward"
    assert got["parted"] == LLMVP_TEXT.index("simple") + 1
    assert got["parting"] == {
        "position": 2,
        "llmvp": "<13>",
        "reference": "<12>",
        "gap": 0.08,
        "margin": 0.08,
    }
    assert got["near_tie_positions"] == 2 and got["eps"] == EPS
    why = got["why"]
    assert (
        f"character {got['parted']}" in why
        and "position 2" in why
        and "0.080 logits" in why
    )
    assert f"eps {EPS}" in why and "2 of the 4 positions are near ties" in why


def test_a_clear_margin_disagreement_fails_naming_both_tokens_and_the_margin():
    spec = [(10, 10, 0.0, 4.0), (12, 13, 3.25, 3.25), (14, 14, 0.0, 2.0)]
    got = _judge(replay=_replay(spec))
    assert got["status"] == "FAILED" and "match" not in got
    assert got["clear"]["position"] == 1
    assert "'<12>' is a clear-margin disagreement" in got["why"]
    assert "'<13>' leads it by 3.250 logits" in got["why"]


def test_a_near_tie_followed_by_a_clear_disagreement_fails_at_the_clear_one():
    spec = [(10, 11, 0.1, 0.1), (12, 12, 0.0, 1.0), (14, 15, 1.5, 1.5)]
    got = _judge(replay=_replay(spec))
    assert got["status"] == "FAILED"
    assert got["clear"]["position"] == 2
    assert "after near-tie flip(s) at [0]" in got["why"]


def test_reference_tokens_that_do_not_tokenize_back_fail():
    """A text that does not tokenize back to itself (a token cut mid-character at the budget, say) cannot be
    teacher-forced: the parting is not read by margin, and the arm fails."""
    replay = {
        "reference_ids": [1, 2],
        "round_trip": False,
        "tokenized_back": "The user asks �",
    }
    got = _judge(replay=replay)
    assert got["status"] == "FAILED"
    assert "does not tokenize back to itself" in got["why"]


def test_a_replay_that_did_not_rebuild_the_session_fails():
    replay = {**_replay([(10, 10, 0.0, 1.0)]), "prompt_equal": False}
    got = _judge(replay=replay)
    assert got["status"] == "FAILED" and "did not rebuild the session" in got["why"]
    replay = {**_replay([(10, 10, 0.0, 1.0)]), "turns_taken": [True, False, True, True]}
    assert _judge(replay=replay)["status"] == "FAILED"


def test_a_replay_that_failed_or_read_too_few_positions_fails():
    assert "margin reading failed" in _judge(replay={"error": "boom"})["why"]
    short = {**_replay([(10, 10, 0.0, 1.0), (11, 11, 0.0, 1.0)])}
    short["rows"] = short["rows"][:1]
    assert "read 1 of llama-completion's 2 positions" in _judge(replay=short)["why"]


def test_parted_texts_without_a_margin_reading_are_a_wiring_error():
    with pytest.raises(ValueError, match="no margin reading"):
        _judge(replay=None)


def test_the_preconditions_still_fail_before_any_text_is_compared():
    assert (
        "not the template's"
        in _judge({**_ouro(), "g1": {"status": "FAILED", "why": "x"}})["why"]
    )
    assert "other tokens" in _judge({**_ouro(), "prompt_tokens_equal": False})["why"]
    assert (
        "llama-completion failed"
        in _judge(ref={"text": "", "rc": 1, "stderr_tail": "x"})["why"]
    )
    got = _judge(ref={"text": REF_TEXT, "rc": 0})
    assert (
        got["status"] == "FAILED"
        and "does not end as the tool ends a run" in got["why"]
    )


@pytest.mark.parametrize(
    "stdout, text",
    [
        ("abc" + sg.END_OF_RUN, "abc"),
        ("abc" + sg.END_OF_TEXT + sg.END_OF_RUN, "abc"),
        (" a\n\nb\n" + sg.END_OF_RUN, " a\n\nb\n"),
        ("abc", None),
    ],
)
def test_the_generated_text_is_read_off_llama_completions_stdout(stdout, text):
    assert sg.reference_generated(stdout) == text


def test_one_eps_for_the_margin_reading_and_for_drafted():
    """One constant and one flag: --eps's default is NEAR_TIE_EPS, and both LLMVP sides (the drafted comparison
    reads Worker.a.eps) get the flag's value."""
    a = sg.build_parser().parse_args(["--session-config", "x"])
    assert a.eps == sg.NEAR_TIE_EPS
    a = sg.build_parser().parse_args(["--session-config", "x", "--eps", "0.25"])
    assert (
        sg._session_ns(a).eps == 0.25
        and sg._session_ns(a).efforts == sg.SESSION_EFFORTS
    )


def test_llama_completion_prints_the_special_tokens_the_replay_forces():
    """inkling opens its reasoning with a special token: printed as nothing, llama-completion's text would lack
    it and the replay would teacher-force the wrong first token (on the rig, 2026-12-17: '<|content_thinking|>'
    against 'The', 36.8 logits)."""
    from types import SimpleNamespace

    a = SimpleNamespace(
        bin_dir="/bin", model="m.gguf", split="layer", ctx=4096, ub=512, n=64
    )
    assert "-sp" in sg.session_tool_cmd(a, Path("p.txt"))
