"""`llmvp.py --collect-training` writes what `--log-training` writes: one
JSON object a line in logs/captured_raw.jsonl, each tagged with the model's
format family (config.model.family, the name the FSM and the annotated
corpus use), built by the one entry builder (core/interaction_logger.py
capture_entry)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from conftest import make_config

LLMVP = Path(__file__).resolve().parents[1]


class _Response:
    def __init__(self, payload):
        self._payload = payload

    def json(self):
        return self._payload


class _Client:
    """httpx.AsyncClient double: health, then one rawCompletion a prompt."""

    def __init__(self, *a, **k):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def post(self, endpoint, json):
        if "health" in json["query"]:
            return _Response({"data": {"health": {"status": "ok"}}})
        return _Response(
            {
                "data": {
                    "rawCompletion": {
                        "rawText": "<think>t</think>answer",
                        "tokensGenerated": 7,
                        "finished": True,
                    }
                }
            }
        )


@pytest.mark.parametrize("name", ["gpt-oss-120b-a5", "qwen3.8-27b", "olmo-3.1-32b"])
def test_collected_captures_are_jsonl_tagged_with_the_family(
    tmp_path, monkeypatch, name
):
    import httpx

    import core.config as C
    import training.prompts as tp

    monkeypatch.syspath_prepend(str(LLMVP))
    import llmvp as cli

    cfg = make_config(model_extra={"name": name, "family": "chatml"})
    cfg.logging.directory = tmp_path
    monkeypatch.setattr(C, "init_config", lambda: cfg)
    monkeypatch.setattr(httpx, "AsyncClient", _Client)
    monkeypatch.setattr(tp, "TRAINING_PROMPTS", tp.TRAINING_PROMPTS[:2])

    assert cli.run_collect_training() is True
    lines = (tmp_path / "captured_raw.jsonl").read_text().splitlines()
    entries = [json.loads(line) for line in lines]
    assert len(entries) == 2
    assert {e["family"] for e in entries} == {"chatml"}
    assert {e["model"] for e in entries} == {name}
    assert entries[0]["method"] == "collect-training"
    assert entries[0]["raw"] == "<think>t</think>answer"
    assert entries[0]["source"] == f"collect-{tp.TRAINING_PROMPTS[0].id}"
    assert sys.modules["llmvp"] is cli
