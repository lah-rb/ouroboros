"""dev/content_brief/authored.py: the data files an author writes from each arrangement.

The endpoint is a fake; no model and no network. What these hold: the author is asked
what a mission asks, no first-stage call is made again, the framed arrangement differs
from route B in the frame alone and never falls back to it, and the pack says neither
which arrangement a file came from nor hides what it leaves out.
"""

from __future__ import annotations

import asyncio
import json
import re

import pytest
import yaml

from agent import paths, runtime
from agent.actions.mission_actions import (
    action_derive_project_goals,
    data_file_directive,
)
from agent.loader import load_compiled
from agent.effects.protocol import InferenceResult
from agent.models import FlowMeta, StepInput
from agent.projections import project_file_context
from dev.content_brief import authored, authored_pack, measures, routes, texts
from dev.content_brief.authored import Arrangement, AuthoredStore, FileKey
from dev.content_brief.routes import Cell, NotAskable, RouteError, Step, Store
from tests._content_brief_world import (
    BRIEF,
    CONCEPT,
    DECISIONS,
    DESIGN,
    OBJECTIVE,
    RECONCILED,
    Capture,
    FakeEndpoint,
    fake_reply,
)

CELL = Cell("m", "tea", 1)
TEAS = (
    "teas:\n  - id: night_shift\n    name: Night Shift\n    steep_seconds: 240\n"
    "  - id: silver_leaf\n    name: Silver Needle\n    steep_seconds: 300\n"
)
SHOP = {
    "file": "shop.yaml",
    "consumed_by": "timer.py",
    "structure": "shop: {name: str, best_tea_id: str}",
    "example": "shop:\n  name: The Shelf\n  best_tea_id: night_shift\n",
}
TWO_FILES = {**DESIGN, "data_shapes": [*DESIGN["data_shapes"], SHOP]}


def _first_stage(prompt: str) -> str:
    out = fake_reply(prompt)
    if out.startswith('{"execution"'):
        return json.dumps({**json.loads(out), "data_shapes": TWO_FILES["data_shapes"]})
    if out.startswith("{"):
        data = json.loads(out)
        briefs = data.get("briefs", data)
        briefs["shop.yaml"] = "The shop smells of rain."
    return json.dumps(data) if out.startswith("{") else out


def _author(prompt: str) -> str:
    target = re.search(r"## Target file\n(\S+)", prompt).group(1)
    body = TEAS if target == "teas.yaml" else SHOP["example"]
    return f"```yaml\n# === FILE: {target} ===\n{body}```"


@pytest.fixture
def source(tmp_path):
    store = Store(tmp_path / "first")
    asyncio.run(
        routes.run(store, FakeEndpoint(_first_stage), "m", {"tea": OBJECTIVE}, 2)
    )
    return store


def _run(source, tmp_path, endpoint=None, arrangements=tuple(Arrangement), **kw):
    store = AuthoredStore(tmp_path / "files")
    endpoint = endpoint or FakeEndpoint(_author)
    asyncio.run(authored.run(source, store, endpoint, "m", arrangements, **kw))
    return store, endpoint


def _prompt(source, arrangement, file="teas.yaml", workspace="/nonexistent-x") -> str:
    arranged = asyncio.run(authored.arrange(source, CELL, arrangement))
    return authored.author_request(arranged, file, workspace).prompt


# ── the author is asked what a mission asks ───────────────────────────


def test_the_directive_of_a_data_file_is_the_one_goal_derivation_wrote():
    mission = asyncio.run(routes.planned_mission(OBJECTIVE, json.dumps(TWO_FILES)))
    fx = Capture(
        mission=mission,
        inference_responses=[
            json.dumps({"teas.yaml": BRIEF}),
            json.dumps({"goals": [{"headline": "A tea is timed"}]}),
        ],
    )
    asyncio.run(
        action_derive_project_goals(
            StepInput(
                context={"mission": mission, "architecture": mission.architecture},
                params={},
                effects=fx,
                meta=FlowMeta(flow_name=routes.FLOW, step_id="derive_goals"),
            )
        )
    )
    said = {
        f: g.description for g in mission.goals for f in g.associated_files or [] if f
    }
    assert said["teas.yaml"] == f"Create teas.yaml with content: {BRIEF}"
    assert said["shop.yaml"] == "Create data file shop.yaml (consumed by timer.py)"
    assert said["teas.yaml"] == data_file_directive("teas.yaml", "timer.py", BRIEF)
    assert said["shop.yaml"] == data_file_directive("shop.yaml", "timer.py", "")


def test_the_author_request_is_the_one_the_runtime_sends(source, tmp_path):
    """The create flow's own step, run by the runtime on the mission as goal derivation
    left it, with an earlier data file already written."""
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "teas.yaml").write_text(TEAS)
    arranged = asyncio.run(authored.arrange(source, CELL, Arrangement.TODAY))
    ours = authored.author_request(arranged, "shop.yaml", str(tmp_path / "work"))

    mission = asyncio.run(routes.planned_mission(OBJECTIVE, json.dumps(TWO_FILES)))
    mission.config.working_directory = str(tmp_path / "work")
    briefs = {"teas.yaml": BRIEF, "shop.yaml": "The shop smells of rain."}
    for shape in mission.architecture.data_shapes:
        shape.content_brief = briefs[shape.file]
    flow = load_compiled(paths.flows_dir())["create"]
    step = flow.steps["generate_content"]
    inputs = {
        "mission_id": "x",
        "goal_id": "y",
        "target_file_path": "shop.yaml",
        "flow_directive": f"Create shop.yaml with content: {briefs['shop.yaml']}",
        "file_context": project_file_context(mission, {"target_file": "shop.yaml"}),
    }
    fx = Capture()
    asyncio.run(
        runtime._execute_inference_action(
            step_def=step,
            step_input=runtime._build_step_input(
                step, "generate_content", flow, {}, inputs, fx
            ),
            flow_def=flow,
            inputs=inputs,
            effects=fx,
            _step_name="generate_content",
        )
    )
    assert fx.requests[0] == {
        "prompt": ours.prompt,
        "config_overrides": ours.config_overrides,
    }
    assert "silver_leaf" in ours.prompt, "the earlier file is shown"
    assert ours.config_overrides["effort"] == 75


def test_each_arrangement_puts_its_own_content_where_the_brief_stands(source):
    for arrangement, content in (
        (Arrangement.TODAY, BRIEF),
        (Arrangement.ROUTE_A, BRIEF + " It suits bakers."),
        (Arrangement.ROUTE_B, CONCEPT),
        (Arrangement.ROUTE_C, RECONCILED),
    ):
        prompt = _prompt(source, arrangement)
        assert f"Create teas.yaml with content: {content}" in prompt
        assert "Content canon for teas.yaml (read by timer.py)" in prompt
        assert prompt.count(CONCEPT) == (2 if content == CONCEPT else 0)


# ── the frame ─────────────────────────────────────────────────────────


def test_the_frame_replaces_the_canon_and_shows_the_concept_once(source):
    framed = _prompt(source, Arrangement.ROUTE_B_FRAMED)
    assert framed.count(CONCEPT) == 1
    assert "Create data file teas.yaml (consumed by timer.py)" in framed
    assert "Content canon for" not in framed and "<<" not in framed
    assert "Architecture notes (the architect's decisions" in framed
    # Take out what the frame owns on each side: the rest is production's, unchanged.
    plain = _prompt(source, Arrangement.ROUTE_B)
    canon = plain[plain.index("Content canon for teas.yaml") :].split(CONCEPT)[0]
    plain = plain.replace(canon + CONCEPT, "@").replace(
        f"Create teas.yaml with content: {CONCEPT}", "#"
    )
    arranged = asyncio.run(authored.arrange(source, CELL, Arrangement.ROUTE_B_FRAMED))
    framed = framed.replace(authored.frame(arranged, "teas.yaml"), "@").replace(
        "Create data file teas.yaml (consumed by timer.py)", "#"
    )
    assert framed == plain


def test_a_declined_idea_is_listed_by_code_and_a_kept_one_is_not(source):
    arranged = asyncio.run(authored.arrange(source, CELL, Arrangement.ROUTE_B_FRAMED))
    frame = authored.frame(arranged, "teas.yaml")
    assert "NOT PART OF THIS DESIGN" in frame
    assert "- Bitter warnings (no clock)" in frame
    assert "- Silver Needle" not in frame
    none_declined = [d for d in arranged.decisions if d.idea == "Silver Needle"]
    text = authored.framed_canon(CONCEPT, none_declined, "teas.yaml")
    assert "NOT PART OF THIS DESIGN" not in text and CONCEPT in text


def test_a_design_with_no_readable_list_is_left_out_and_never_becomes_route_b(
    tmp_path, capsys
):
    def reply(prompt: str) -> str:
        out = _first_stage(prompt)
        if "concept_decisions" in out:
            return json.dumps({**json.loads(out), "concept_decisions": "all of it"})
        return out

    source = Store(tmp_path / "first")
    asyncio.run(routes.run(source, FakeEndpoint(reply), "m", {"tea": OBJECTIVE}, 1))
    with pytest.raises(NotAskable, match="no readable concept_decisions"):
        asyncio.run(authored.arrange(source, CELL, Arrangement.ROUTE_B_FRAMED))
    store, _ = _run(source, tmp_path)
    assert "route_b_framed: not asked: the design has no readable" in (
        capsys.readouterr().out
    )
    assert store.call(CELL, FileKey(Arrangement.ROUTE_B, "teas.yaml"))
    assert store.call(CELL, FileKey(Arrangement.ROUTE_B_FRAMED, "teas.yaml")) is None
    _, key, _ = _pack(source, store, tmp_path)
    framed = [x for x in key["left_out"] if x["arm"] == "route_b_framed"]
    assert len(framed) == 1 and "concept_decisions" in framed[0]["why"]


# ── run ───────────────────────────────────────────────────────────────


def test_a_run_writes_every_file_once_and_makes_no_first_stage_call(source, tmp_path):
    before = {p: p.read_bytes() for p in source.root.rglob("*") if p.is_file()}
    store, endpoint = _run(source, tmp_path)
    assert len(endpoint.calls) == 2 * 6 * 2, "samples x arrangements x files"
    assert all("=== CODE EDITOR ===" in c["prompt"] for c in endpoint.calls)
    second = [
        c["prompt"] for c in endpoint.calls if "## Target file\nshop" in c["prompt"]
    ]
    assert all("silver_leaf" in p for p in second), "written in order, seen by the next"
    assert before == {p: p.read_bytes() for p in source.root.rglob("*") if p.is_file()}
    _, again = _run(source, tmp_path)
    assert again.calls == []


def test_another_serving_of_the_model_writes_only_when_it_is_named(source, tmp_path):
    """The designs' model under another served name (another machine, another
    quantisation) may write the files only when the run names that serving, and the
    files then say who wrote them."""
    with pytest.raises(RouteError, match="a-third"):
        _run(
            source, tmp_path, FakeEndpoint(_author, served="another"), author="a-third"
        )
    store, endpoint = _run(
        source, tmp_path, FakeEndpoint(_author, served="another"), author="another"
    )
    assert endpoint.calls
    assert store.served_model("m") == "another"
    assert source.served_model("m") == "fake-model", "the first stage's record stands"
    said = asyncio.run(authored.show(source, store))
    assert "m: designs by fake-model, files by another (ANOTHER SERVING)" in said
    with pytest.raises(RouteError, match="differs from the one saved"):
        _run(source, tmp_path)  # one label's files come from one serving


def test_the_author_must_be_the_model_of_the_first_stage(source, tmp_path):
    with pytest.raises(RouteError, match="another"):
        _run(source, tmp_path, FakeEndpoint(_author, served="another"))
    with pytest.raises(RouteError, match="no saved calls of"):
        asyncio.run(
            authored.run(
                source,
                AuthoredStore(tmp_path / "files"),
                FakeEndpoint(_author),
                "other",
                tuple(Arrangement),
            )
        )


def test_a_run_may_bound_each_reply_and_one_that_reaches_the_bound_stops_it(
    source, tmp_path
):
    """Seats that share one pool each reserve what a reply may write, so a run may
    bound its replies. The bound is no part of what was asked; a reply it cut is no
    reply."""
    one = (Arrangement.TODAY,)
    store, endpoint = _run(source, tmp_path, arrangements=one, bound=500)
    assert endpoint.calls
    assert all(c["config"]["max_tokens"] == 500 for c in endpoint.calls)
    saved = store.call(CELL, FileKey(Arrangement.TODAY, "teas.yaml"))
    assert (
        saved["bound"] == 500
        and "max_tokens" not in saved["request"]["config_overrides"]
    )
    _, again = _run(source, tmp_path, arrangements=one)
    assert again.calls == [], "a file written under a bound is the file"

    def cut(_):
        return InferenceResult(
            text="teas:",
            tokens_generated=500,
            generated_tokens=500,
            reasoning_tokens=0,
            truncated=True,
            request_id="r",
        )

    with pytest.raises(RouteError, match="bound of 500"):
        asyncio.run(
            authored.run(
                source,
                AuthoredStore(tmp_path / "cut"),
                FakeEndpoint(cut),
                "m",
                one,
                bound=500,
            )
        )
    assert (
        AuthoredStore(tmp_path / "cut").call(
            CELL, FileKey(Arrangement.TODAY, "teas.yaml")
        )
        is None
    ), "a cut reply is not saved"


def test_an_empty_reply_is_asked_again_as_the_turn_asks_and_a_missing_file_is_said(
    source, tmp_path
):
    one = (Arrangement.TODAY,)
    store, _ = _run(
        source, tmp_path, FakeEndpoint(lambda _: "I would rather not."), one
    )
    reading = asyncio.run(authored.read_files(source, store, CELL, Arrangement.TODAY))
    assert reading.files == {}
    assert reading.missing == {
        "teas.yaml": "the reply holds no such file",
        "shop.yaml": "the reply holds no such file",
    }
    empty = FakeEndpoint(lambda _: "  ")
    store = AuthoredStore(tmp_path / "empty")
    asyncio.run(authored.run(source, store, empty, "m", one))
    assert len(empty.calls) == 2 * 2 * 4, "the turn's three retries"
    assert store.call(CELL, FileKey(Arrangement.TODAY, "teas.yaml"))["outcome"] == (
        "barren"
    )


# ── the measures ──────────────────────────────────────────────────────


def _shape(data: str):
    example = DESIGN["data_shapes"][0]["example"]
    return measures.shape_differences(yaml.safe_load(example), yaml.safe_load(data))


def test_the_shape_is_compared_key_by_key_at_every_level():
    assert _shape(TEAS) == measures.ShapeDifferences({}, {}, {})
    got = _shape(
        "teas:\n  - {id: a, name: A, steep_seconds: long, mood: calm}\n"
        "  - {id: b, name: B}\n"
    )
    assert got.lacking == {"teas[].steep_seconds": (1, 2)}
    assert got.added == {"teas[].mood": 1}
    assert got.kinds == {"teas[].steep_seconds": ("number", "text")}
    assert _shape("[1]").kinds == {"top level": ("map", "list")}


def test_a_map_whose_keys_vary_between_entries_is_open():
    example = {"teas": [{"id": "a", "pairs": {"morning": "toast"}}]}
    data = {
        "teas": [
            {"id": "a", "pairs": {"noon": "cake"}},
            {"id": "b", "pairs": {"evening": "figs", "noon": "nuts"}},
        ]
    }
    assert measures.shape_differences(example, data) == measures.ShapeDifferences(
        {}, {}, {}
    )
    keyed = measures.shape_differences(
        {"teas": {"a": {"name": "A"}}},
        {"teas": {"x": {"name": "X"}, "y": {"nme": "Y"}}},
    )
    assert keyed.lacking == {"teas.*.name": (1, 2)} and keyed.added == {"teas.*.nme": 1}


def test_the_identifiers_of_the_example_are_kept_respelt_or_absent():
    example = yaml.safe_load(DESIGN["data_shapes"][0]["example"])
    got = measures.identifier_use(example, yaml.safe_load(TEAS))
    assert got.kept == ["night_shift"], "the display name Silver Needle is no id"
    assert got.renamed == [("silver_needle", "silver_leaf")]
    assert measures.identifier_use(example, {"teas": []}).dropped == [
        "night_shift",
        "silver_needle",
    ]


def test_a_declined_idea_is_looked_for_by_the_names_only_it_has():
    kept = ["Silver Needle"]
    look = measures.declined_in
    assert look(["Moon Kettle sings"], kept, "a Moon Kettle on the hob") == (
        {"Moon Kettle sings": ["Moon Kettle"]},
        [],
    )
    assert look(["Silver Needle has moods"], kept, "Silver Needle") == (
        {},
        ["Silver Needle has moods"],
    )


def test_show_measures_every_file_and_says_what_it_cannot_see(source, tmp_path):
    store, _ = _run(source, tmp_path)
    out = asyncio.run(authored.show(source, store))
    assert out.startswith(authored.BLIND_SPOTS)
    assert all(a.value in out for a in Arrangement)
    assert "silver_needle -> silver_leaf" in out
    assert "cannot be looked for" in out


# ── the pack ──────────────────────────────────────────────────────────


def _pack(source, store, tmp_path, name="pack", whole=False):
    pack, key = tmp_path / name, tmp_path / f"{name}_key.json"
    asyncio.run(authored_pack.write_pack(source, store, pack, key, 3, whole))
    return pack, json.loads(key.read_text()), key


def test_the_pack_audits_each_file_and_pairs_whole_cells(source, tmp_path):
    store, _ = _run(source, tmp_path)
    pack, key, _ = _pack(source, store, tmp_path)
    kinds = [e["kind"] for e in key["items"]]
    assert kinds.count("audit") == 2 * 6 * 2
    assert kinds.count("richness") == 2 * 7
    assert kinds.count("audit") + kinds.count("richness") == len(kinds)
    pairs = {frozenset(e["sides"].values()) for e in key["items"] if "sides" in e}
    assert pairs == {
        *(frozenset({a.value, "today"}) for a in Arrangement if a.value != "today"),
        frozenset({"route_b_framed", "route_b"}),
        frozenset({"route_b_framed", "route_a"}),
    }
    for path in pack.rglob("*.md"):
        text = path.read_text()
        assert "<<" not in text and "route_" not in text
        assert CONCEPT not in text and BRIEF not in text and "no clock" not in text
    whole = _pack(source, store, tmp_path, "whole", True)[1]["items"]
    assert sum(e["kind"] == "audit" for e in whole) == 2 * 6


def test_an_unfinished_run_is_refused_and_a_missing_file_is_listed(source, tmp_path):
    store, _ = _run(source, tmp_path)
    paired = [
        e for e in _pack(source, store, tmp_path, "all")[1]["items"] if "sides" in e
    ]
    path = store.call_path(CELL, FileKey(Arrangement.TODAY, "shop.yaml"))
    call = json.loads(path.read_text())
    path.write_text(json.dumps({**call, "reply": "nothing"}))
    _, key, _ = _pack(source, store, tmp_path)
    assert [(x["arm"], x["why"]) for x in key["left_out"]] == [
        ("today", "shop.yaml: the reply holds no such file")
    ]
    # The five pairs of that sample against today are not asked.
    assert len([e for e in key["items"] if "sides" in e]) == len(paired) - 5
    path.unlink()
    with pytest.raises(RouteError, match="finish `run`"):
        _pack(source, store, tmp_path, "again")


def _answer(pack, key) -> None:
    for e in key["items"]:
        if e["kind"] == "audit":
            found = ["identifier", "name"] if e["arm"] == "today" else []
            places = [{"kind": k, "design": "a", "file": "b"} for k in found]
            verdict = {"id": e["id"], "count": len(places), "places": places}
        else:
            side = [n for n, a in e["sides"].items() if a == "route_b_framed"]
            verdict = {"id": e["id"], "verdict": (side or ["level"])[0], "reason": ""}
        (pack / "verdicts" / f"{e['id']}.json").write_text(json.dumps(verdict))


def test_the_tally_prints_both_tables_with_their_direction(source, tmp_path, capsys):
    store, _ = _run(source, tmp_path)
    pack, key, key_path = _pack(source, store, tmp_path)
    _answer(pack, key)
    argv = ["tally", "--key", str(key_path), "--verdicts", str(pack / "verdicts")]
    assert authored.main(argv) == 0
    out = capsys.readouterr().out
    first, second = out.split("\n\n")[:2]
    assert "lower is better" in first and "higher is better" in second
    # Two files a sample with two places each.
    assert re.search(r"m  today +4\.00 .*2 samples, 4 files", first)
    assert re.search(r"m  route_b_framed +0\.00", first)
    assert "minus today, same samples: -4.00" in first
    assert re.search(r"route_b_framed over today: 100% \(2 of 2 decided", second)
    assert re.search(r"route_a over today: no pair decided \(0 of 0.*2 level", second)


# ── plan ──────────────────────────────────────────────────────────────


def test_the_plan_counts_the_calls_a_run_lacks_at_measured_speeds(
    source, tmp_path, capsys
):
    for path in source.root.glob("calls/m/*/*/*.json"):
        call = json.loads(path.read_text())
        call["attempts"][0].update(prefill_ms=100.0, decode_ms=1000.0)
        path.write_text(json.dumps(call))
    argv = ["plan", "--from", str(source.root), "--out", str(tmp_path / "files")]
    argv += ["--label", "m"]
    assert authored.main(argv) == 0
    out = capsys.readouterr().out
    assert "24 calls" in out and "30.0 tok/s" in out, "30 tokens in one second"
    assert "one seat" in out and "two seats: not measured" in out
    assert not (tmp_path / "files").exists(), "a plan writes nothing"
    _run(source, tmp_path, arrangements=(Arrangement.TODAY,))
    assert authored.main(argv) == 0
    assert "20 calls" in capsys.readouterr().out
    assert authored.main([*argv, "--arrangement", "today"]) == 0
    assert "0 calls" in capsys.readouterr().out
    pack = ["pairs", *argv[1:5], "--pack", str(tmp_path / "p"), "--seed", "1"]
    pack += ["--key", str(tmp_path / "k.json"), "--arrangement", "today"]
    assert authored.main(pack) == 0, "a run of some arrangements can be judged"
    assert "4 items: 4 audit" in capsys.readouterr().out


def test_the_frame_has_no_slot_left_and_names_no_arrangement():
    text = texts.fill(texts.ROUTE_B_FRAME, FILE="a", DECLINED="", CONCEPT="c")
    assert "<<" not in text and "route" not in text.lower()
    assert Step.CONCEPT.value in text.lower()
    assert DECISIONS[1]["idea"] not in texts.ROUTE_B_FRAME
