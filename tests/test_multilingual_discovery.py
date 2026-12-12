"""Multilingual discovery: a mission flag, off by default.

Extra languages are a real cost multiplier — each one is another full pass over
every query — so the corpus that wants them says so, and a corpus that does not
pays nothing. English is never listed: a mission that named it would run the
English pass twice and, downstream, queue English papers for translation into
English.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.actions.refinement_actions import action_extract_search_queries
from agent.actions.scholarly_actions import action_scholarly_search, corpus_languages
from agent.effects.mock import MockEffects
from agent.effects.protocol import HttpResult
from agent.loader import resolve_mapping
from agent.models import FlowMeta, StepInput
from agent.persistence.models import MissionConfig, MissionState


def _mission(langs):
    return MissionState(
        objective="corpus",
        status="active",
        config=MissionConfig(
            working_directory="/tmp/x", flow_set="scraper", corpus_languages=langs
        ),
    )


def _si(mission=None, params=None, context=None):
    return StepInput(
        context={**({"mission": mission} if mission else {}), **(context or {})},
        inputs={},
        params=params or {},
        meta=FlowMeta(flow_name="discover", step_id="t"),
        effects=None,
    )


def test_default_is_english_only():
    assert corpus_languages(_si(_mission([]))) == []
    assert corpus_languages(_si()) == []


def test_languages_come_from_the_mission_flag():
    assert corpus_languages(_si(_mission(["zh", "es"]))) == ["zh", "es"]


@pytest.mark.parametrize("spelling", ["en", "EN", "eng", "English"])
def test_english_is_always_stripped(spelling):
    """Listing English would run that pass twice and ask for English papers to
    be translated into English."""
    assert corpus_languages(_si(_mission([spelling, "de"]))) == ["de"]


def test_codes_are_normalized_and_deduped():
    got = corpus_languages(_si(_mission([" ZH ", "zh", "Pt"])))
    assert got == ["zh", "pt"]


def test_a_string_is_accepted_as_well_as_a_list():
    """Mission YAML and CLI both hand this through as free text."""
    assert corpus_languages(
        _si(_mission([]), params={"corpus_languages": "zh, es"})
    ) == [
        "zh",
        "es",
    ]


def test_params_override_the_mission():
    """So one flow step can scope a pass without changing the mission."""
    si = _si(_mission(["zh"]), params={"corpus_languages": ["fr"]})
    assert corpus_languages(si) == ["fr"]


# ── the cap has to scale, or it defeats the feature ───────────────────


_RESPONSE = """```json
["english one", "english two", "english three", "english four",
 "espectroscopia raman pigmentos", "espectros infrarrojos minerales"]
```"""


@pytest.mark.asyncio
async def test_query_cap_scales_with_languages():
    """Models emit the English queries FIRST, so a fixed cap truncates exactly
    the native-language phrasings the language pass exists to produce — and
    silently, leaving a multilingual mission running English-only queries while
    reporting success."""
    si = _si(
        context={"inference_response": _RESPONSE},
        params={"max_queries": 4, "corpus_languages": ["es"]},
    )
    out = await action_extract_search_queries(si)
    queries = out.context_updates["search_queries"]
    # The cap rises to 8, so all six survive — the point is that the Spanish
    # pair is NOT cut, which a fixed cap of 4 would have done silently.
    assert len(queries) == 6
    assert "espectroscopia raman pigmentos" in queries
    assert "espectros infrarrojos minerales" in queries


@pytest.mark.asyncio
async def test_query_cap_unchanged_without_languages():
    si = _si(
        context={"inference_response": _RESPONSE},
        params={"max_queries": 4},
    )
    out = await action_extract_search_queries(si)
    assert len(out.context_updates["search_queries"]) == 4


# ── the languages reach the search, not only the query writer ─────────

_COMPILED = Path(__file__).resolve().parents[1] / "flows" / "compiled.json"


def _search_steps():
    compiled = json.loads(_COMPILED.read_text())
    return [
        (name, step)
        for name, flow in compiled.items()
        if isinstance(flow, dict)
        for step in (flow.get("steps") or {}).values()
        if step.get("action") == "scholarly_search"
    ]


def test_every_discover_search_step_is_found():
    names = {name for name, _ in _search_steps()}
    assert {"discover_round", "discover_v2", "discover_work"} <= names


@pytest.mark.parametrize("flow,step", _search_steps())
@pytest.mark.asyncio
async def test_the_search_step_runs_one_openalex_pass_per_language(flow, step):
    """No discover flow has the mission in its context, so the languages reach
    scholarly_search only through the step's params: one unfiltered OpenAlex
    pass per query, then one per configured language."""
    params = resolve_mapping(
        step["params"],
        {"input": {"aspect_name": "gb", "corpus_languages": ["es"]}, "context": {}},
    )
    ok = {"json_data": {"results": []}, "status": 200}
    fx = MockEffects(
        http_responses={
            "https://api.semanticscholar.org/graph/v1/paper/search": HttpResult(
                url="s2", status=200, json_data={"data": []}
            ),
            "https://api.openalex.org/works": HttpResult(url="oa", **ok),
            "https://api.core.ac.uk/v3/search/works": HttpResult(url="core", **ok),
        }
    )
    await action_scholarly_search(
        StepInput(
            context={"search_queries": ["raman pigments"]},
            params=params,
            meta=FlowMeta(flow_name=flow, step_id="search"),
            effects=fx,
        )
    )
    openalex = [
        c.args["params"].get("filter", "")
        for c in fx.calls_to("http_request")
        if c.args["url"].startswith("https://api.openalex.org/works")
    ]
    assert len(openalex) == 2, openalex
    assert "language:es" not in openalex[0]
    assert "language:es" in openalex[1]
