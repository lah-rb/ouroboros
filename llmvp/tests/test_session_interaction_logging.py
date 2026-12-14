"""A session turn must log its thinking, like every other path does.

2026-09-22: the stateless path attached the FSM-extracted CoT to its
interaction record; the session path logged `raw_text` and dropped it. Both
run the same FSM — `_strip_delimiter` forwards thinking to the
GenerationTracker — so the split was by CODE PATH, not by model behaviour.

It reads exactly like a model that stopped emitting a thinking channel. A
qwen4exp walk turn carrying 151,595 chars of CoT in `raw_text` was analysed
as "the model reasons in the open content channel" on the strength of a
`thinking` field that was only ever empty because nobody wrote it.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent.parent))

import core.interaction_logger as il  # noqa: E402
from conftest import SessionTurnRenderer, session_turn_stubs  # noqa: E402
from core.config import GenerationConfig  # noqa: E402


class _Renderer(SessionTurnRenderer):
    """A family's renderer as session_turn_complete reads it: its thinking
    channel's closer (``delimiter``, "" for a family without one)."""

    def __init__(self, delimiter="<channel|>"):
        super().__init__(think=True)
        self.delimiter = delimiter

    def delimiter_pattern(self):
        return self.delimiter


class _Backend:
    def __init__(self, chunks):
        self.chunks = chunks
        self.config = SimpleNamespace(
            model=SimpleNamespace(family="gemma"),
            generation=GenerationConfig.model_construct(),
        )

    def restore_session_static(self, instance):
        pass

    def generate_stream_async(self, **kwargs):
        async def gen():
            for c in self.chunks:
                yield c

        return gen()


def _logged_turn(
    monkeypatch, chunks, max_tokens=64, delimiter="<channel|>"
) -> tuple[str, dict]:
    """Run one session_turn_complete over ``chunks`` (a gemma-style delimiter
    family unless ``delimiter`` is "") and return the content and the record
    handed to log_interaction."""
    import core.inference as ci
    import core.session_manager as sm
    from core.session_manager import SessionManager, SessionState

    session_turn_stubs(monkeypatch, [1, 2, 3], _Renderer(delimiter))
    monkeypatch.setattr(ci, "_get_fsm_family", lambda *a, **k: "gemma")
    monkeypatch.setattr(ci, "_get_delimiter", lambda *a, **k: "<channel|>")
    records = []
    monkeypatch.setattr(
        sm,
        "log_interaction",
        lambda prompt, response, mode, extra=None: records.append(
            dict(extra or {}, mode=mode, response=response)
        ),
    )
    mgr = SessionManager(_Backend(chunks))
    mgr._sessions["s1"] = SessionState(instance=SimpleNamespace(cells_lost=None))
    text, _n, _cache = asyncio.run(
        mgr.session_turn_complete("s1", "which one?", max_tokens, 0.7)
    )
    (record,) = records
    return text, record


def test_a_session_turn_logs_its_thinking_beside_the_content(monkeypatch):
    """raw == thinking + content: a closed phase is legible from the log."""
    text, rec = _logged_turn(
        monkeypatch,
        ["<|channel>thought\nweigh the two ", "options<channel|>", "Take the first."],
    )
    assert text == rec["response"] == "Take the first."
    assert rec["thinking"].endswith("weigh the two options")
    assert rec["mode"] == "session:s1:turn1"
    assert rec["raw_length"] == len(rec["raw_text"])
    assert rec["extracted_length"] == len(text)
    assert rec["truncated"] is False


def test_a_thought_the_budget_cut_is_logged_as_thinking_and_truncated(monkeypatch):
    """A turn whose budget ran out inside its thought: the thought is logged
    as thinking, the content is empty, and truncated says why, so an empty
    answer is not read as a model that chose to say nothing."""
    chunks = ["<|channel>thought\n"] + ["deliberation "] * 7
    text, rec = _logged_turn(monkeypatch, chunks, max_tokens=8)
    assert text == "" and rec["extracted_length"] == 0
    assert rec["thinking"] == "deliberation " * 6 + "deliberation"
    assert rec["raw_length"] == len("".join(chunks))
    assert rec["truncated"] is True and rec["generated_tokens"] == 8


def test_a_family_without_a_thinking_channel_is_logged_too(monkeypatch):
    """Found 2026-12-13 (test-suite audit): a family with no delimiter
    returned before the log, so its session turns never reached
    interactions.jsonl while its stateless completions did: the same split by
    code path this file exists for. Its record carries no thinking, not even
    the tracker's last one, which belongs to some other request."""
    from core.generation_tracker import get_tracker

    get_tracker().promote_thinking("another request's thought")
    text, rec = _logged_turn(monkeypatch, ["The answer", " is 4."], delimiter="")
    assert text == rec["response"] == "The answer is 4."
    assert rec["delimiter_configured"] is False and "thinking" not in rec
    assert rec["raw_length"] == rec["extracted_length"] == len(text)


def test_logger_merges_extra_into_the_record(tmp_path, monkeypatch):
    """Guard the mechanism the fix relies on: `extra` reaches the JSONL."""

    class _Cfg:
        class logging:  # noqa: N801
            enabled = True
            directory = tmp_path

    monkeypatch.setattr("core.config.get_config", lambda: _Cfg)
    il.log_interaction(
        prompt="p",
        response="r",
        mode="session:x:turn1",
        extra={"thinking": "abc", "raw_length": 3},
    )
    rec = json.loads((tmp_path / "interactions.jsonl").read_text().strip())
    assert rec["thinking"] == "abc" and rec["mode"] == "session:x:turn1"
