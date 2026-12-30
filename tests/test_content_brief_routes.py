"""dev/content_brief: the content brief's two repairs, measured against production.

The endpoint is a fake that answers by the kind of prompt it is given; no model and no
network. What these hold: the baseline arm sends what a mission sends, a finished call
is never made twice, the pack does not say which route a text came from, and a verdict
that answers no question is refused.
"""

from __future__ import annotations

import asyncio
import hashlib
import json

import pytest

from agent import paths, runtime
from agent.actions.mission_actions import (
    CONTENT_BRIEF_CONFIG,
    action_derive_project_goals,
    content_brief_prompt,
)
from agent.effects.mock import MockEffects
from agent.effects.protocol import FailureKind, InferenceResult
from agent.loader import load_compiled
from agent.models import FlowMeta, StepInput
from agent.persistence.models import (
    ArchitectureState,
    DataShapeContract,
    ModuleSpec,
)
from dev.content_brief import judge_pack, measures, routes, texts
from dev.content_brief.routes import Arm, Cell, RouteError, Step, Store

OBJECTIVE = "Build a tea guide with at least five teas."

DESIGN = {
    "execution": {"run_command": "python main.py", "import_scheme": "flat"},
    "modules": [
        {
            "file": "timer.py",
            "responsibility": "Steeps a tea; warns after 4 minutes. Knows Night Shift.",
            "defines": ["SteepTimer"],
            "imports_from": {},
        }
    ],
    "interfaces": [],
    "data_shapes": [
        {
            "file": "teas.yaml",
            "consumed_by": "timer.py",
            "structure": "teas: list of {id: str, name: str, steep_seconds: int}",
            "example": "teas:\n  - id: night_shift\n    name: Night Shift\n"
            "    steep_seconds: 240\n  - id: silver_needle\n    name: Silver Needle\n"
            "    steep_seconds: 300\n",
        }
    ],
    "state_shapes": [
        {"name": "Shelf.opened", "owner": "timer.py", "structure": "{tea_id: int}"}
    ],
    "notes": "Small.",
}
DECISIONS = [
    {"idea": "Silver Needle", "decision": "kept", "owner": "teas.yaml"},
    {"idea": "Bitter warnings", "decision": "declined", "reason": "no clock"},
]
BRIEF = "Night Shift steeps for 180 seconds. The guide adds Harbour Fog."
CONCEPT = "The guide sells Silver Needle and Harbour Fog."


def _reply(prompt: str) -> str:
    """The fake model: told apart by the texts the calls are built from."""
    if "## Content Concept" in prompt:
        return json.dumps({**DESIGN, "concept_decisions": DECISIONS})
    if '"proposals"' in prompt:
        return json.dumps(
            {
                "briefs": {"teas.yaml": BRIEF + " It suits bakers."},
                "proposals": [{"idea": "Hard water", "needs": "a water setting"}],
            }
        )
    if "CONTENT CONCEPT" in prompt:
        return CONCEPT
    if "CONTENT BRIEF" in prompt:
        return json.dumps({"teas.yaml": BRIEF})
    return json.dumps(DESIGN)


class FakeEndpoint:
    """InferenceEffect's surface as the tool uses it."""

    def __init__(self, reply=_reply, served: str = "fake-model") -> None:
        self.calls: list[dict] = []
        self._reply = reply
        self._served = served

    async def active_model(self) -> str:
        return self._served

    async def run_inference(
        self, prompt, config_overrides=None, static_prefix=None, flow_key=None
    ) -> InferenceResult:
        whole = (static_prefix or "") + prompt
        self.calls.append({"prompt": whole, "config": config_overrides})
        out = self._reply(whole)
        if isinstance(out, InferenceResult):
            return out
        return InferenceResult(
            text=out,
            tokens_generated=30,
            generated_tokens=30,
            reasoning_tokens=10,
            request_id=f"r{len(self.calls)}",
        )


def _run(store: Store, endpoint: FakeEndpoint, samples: int = 2, label="m") -> None:
    asyncio.run(routes.run(store, endpoint, label, {"tea": OBJECTIVE}, samples))


@pytest.fixture
def finished(tmp_path):
    store = Store(tmp_path / "out")
    _run(store, FakeEndpoint())
    return store


# ── the baseline is production's ──────────────────────────────────────


def _arch() -> ArchitectureState:
    """Two files to brief, one that is runtime state, one with no path."""
    return ArchitectureState(
        modules=[ModuleSpec(file="loader.py", responsibility="Loads teas")],
        data_shapes=[
            DataShapeContract(
                file="teas.yaml",
                consumed_by="loader.py",
                structure="teas: list of {id: str, steep_seconds: int}",
            ),
            DataShapeContract(file="./orders.json", structure="orders: list"),
            DataShapeContract(file="", structure="unnamed"),
            DataShapeContract(
                file="shop.json", consumed_by="main.py", structure="name: str"
            ),
        ],
        transient_files=["orders.json"],
    )


class _Capture(MockEffects):
    """Keeps whole requests (MockEffects shortens the prompts it records)."""

    def __init__(self, **kw) -> None:
        super().__init__(**kw)
        self.requests: list[dict] = []

    async def run_inference(self, prompt, config_overrides=None, **kw):
        self.requests.append(
            {"prompt": prompt, "config_overrides": config_overrides, **kw}
        )
        return await super().run_inference(prompt, config_overrides)


def test_the_extracted_brief_prompt_is_the_one_goal_derivation_sent():
    """The digest was taken from the inline text at 759c0e76, before the prompt became a
    function. A reworded production prompt moves the baseline of every measurement made
    with this tool, so it fails here on purpose: start a new run directory and take the
    new digest."""
    arch = _arch()
    mission = routes.new_mission(OBJECTIVE)
    mission.architecture = arch
    fx = _Capture(mission=mission)
    asyncio.run(
        action_derive_project_goals(
            StepInput(
                context={"mission": mission, "architecture": arch},
                params={},
                effects=fx,
                meta=FlowMeta(flow_name=routes.FLOW, step_id="derive_goals"),
            )
        )
    )
    sent = fx.requests[0]
    digest = hashlib.sha256(sent["prompt"].encode()).hexdigest()
    assert digest == "e85984eb2cfc159459c06b5a3369c08d7a7b1f292218423f6e0e3aebb56e41f8"
    assert sent["config_overrides"] == {"temperature": "t*1.0", "effort": 10}

    request = routes.brief_request(OBJECTIVE, arch)
    assert request.prompt == sent["prompt"], "the tool lists the files as the pass does"
    assert request.prompt == content_brief_prompt(OBJECTIVE, routes.data_files_of(arch))
    assert request.config_overrides == CONTENT_BRIEF_CONFIG


def test_the_design_request_is_the_one_the_runtime_sends():
    flow = load_compiled(paths.flows_dir())[routes.FLOW]
    step = flow.steps[routes.DESIGN_STEP]

    async def by_the_runtime() -> dict:
        fx = _Capture()
        context = await routes.design_context(OBJECTIVE)
        await runtime._execute_inference_action(
            step_def=step,
            step_input=runtime._build_step_input(
                step, routes.DESIGN_STEP, flow, context, {}, fx
            ),
            flow_def=flow,
            inputs={},
            effects=fx,
            _step_name=routes.DESIGN_STEP,
        )
        return fx.requests[0]

    # MockEffects takes no static head; the capture above keeps it.
    sent = asyncio.run(by_the_runtime())
    ours = asyncio.run(routes.design_request(OBJECTIVE))
    assert sent == {
        "prompt": ours.prompt,
        "config_overrides": ours.config_overrides,
        "static_prefix": ours.static_prefix,
        "flow_key": ours.flow_key,
    }
    assert ours.config_overrides["effort"] == 100


def test_route_b_adds_one_section_and_changes_nothing_else():
    plain = asyncio.run(routes.design_request(OBJECTIVE))
    built = asyncio.run(routes.design_request(OBJECTIVE, CONCEPT))
    section = texts.ROUTE_B_DESIGN_ADDITION.replace(
        "{context.content_concept}", CONCEPT
    )
    assert section in built.prompt
    assert built.prompt.replace(section + "\n\n", "") == plain.prompt
    assert built.static_prefix == plain.static_prefix
    assert built.config_overrides == plain.config_overrides


def test_route_a_shows_the_design_without_any_earlier_brief():
    arch = _arch()
    arch.data_shapes[0].content_brief = "an earlier brief"
    prompt = routes.qualified_brief_request(OBJECTIVE, arch).prompt
    assert routes.design_text(arch) in prompt
    assert "an earlier brief" not in prompt and "<<" not in prompt


def test_fill_refuses_a_slot_without_a_value_and_leaves_values_alone():
    assert texts.fill("<<A>> <<B>>", A="<<B>>", B="x") == "<<B>> x"
    with pytest.raises(KeyError):
        texts.fill("<<A>>", B="x")


# ── run ───────────────────────────────────────────────────────────────


def test_a_run_makes_five_calls_a_cell_and_pairs_the_first_two_arms(finished):
    cell = Cell("m", "tea", 1)
    assert finished.cells() == [cell, Cell("m", "tea", 2)]
    assert all(finished.call(cell, s) for s in Step)
    today = asyncio.run(routes.read_arm(finished, cell, Arm.TODAY))
    route_a = asyncio.run(routes.read_arm(finished, cell, Arm.ROUTE_A))
    assert today.arch == route_a.arch and today.content != route_a.content
    call = finished.call(cell, Step.DESIGN)
    assert call["request"]["static_prefix"] and call["reply"]
    attempt = call["attempts"][0]
    assert (attempt["reasoning_tokens"], attempt["answer_tokens"]) == (10, 20)
    assert attempt["seed"] is None and attempt["request_id"]


def test_a_finished_call_is_never_repeated(finished):
    again = FakeEndpoint()
    _run(finished, again)
    assert again.calls == []
    finished.call_path(Cell("m", "tea", 2), Step.CONCEPT_DESIGN).unlink()
    _run(finished, again)
    assert len(again.calls) == 1


def test_saved_calls_of_another_prompt_model_or_objective_are_refused(finished):
    with pytest.raises(RouteError, match="served"):
        _run(finished, FakeEndpoint(served="another"))
    with pytest.raises(RouteError, match="objective"):
        finished.put_objective("tea", "Something else.")
    path = finished.call_path(Cell("m", "tea", 1), Step.DESIGN)
    path.write_text(json.dumps({**json.loads(path.read_text()), "digest": "old"}))
    with pytest.raises(RouteError, match="another prompt"):
        _run(finished, FakeEndpoint())


def test_a_failed_endpoint_stops_the_run_and_saves_nothing(tmp_path):
    down = InferenceResult(
        text="", tokens_generated=0, error="no route", failure=FailureKind.TRANSPORT
    )
    store = Store(tmp_path / "out")
    endpoint = FakeEndpoint(lambda _: down)
    with pytest.raises(RouteError, match="no route"):
        _run(store, endpoint)
    assert len(endpoint.calls) == 1, "no other cell starts"
    assert store.call(Cell("m", "tea", 1), Step.DESIGN) is None


def test_a_barren_design_is_asked_again_as_production_asks(tmp_path):
    loop = InferenceResult(
        text="",
        tokens_generated=0,
        error="loop",
        failure=FailureKind.DEGENERATE,
        degenerate_tokens=900,
    )

    def reply(prompt: str):
        design = "## Design a Project Architecture" in prompt
        return loop if design and "Content Concept" not in prompt else _reply(prompt)

    store = Store(tmp_path / "out")
    _run(store, FakeEndpoint(reply), samples=1)
    cell = Cell("m", "tea", 1)
    call = store.call(cell, Step.DESIGN)
    assert call["outcome"] == "barren"
    assert [a["generated_tokens"] for a in call["attempts"]] == [900] * 3
    assert store.call(cell, Step.BRIEF) is None
    assert asyncio.run(routes.read_arm(store, cell, Arm.TODAY)).unusable
    assert not asyncio.run(routes.read_arm(store, cell, Arm.ROUTE_B)).unusable


def test_the_run_directory_stays_outside_the_repository():
    with pytest.raises(RouteError, match="inside the repository"):
        Store(routes.ROOT / "dev" / "content_brief" / "out")


def test_the_efforts_must_be_sendable(tmp_path, monkeypatch):
    monkeypatch.setenv("OURO_REASONING_OFF", "1")
    with pytest.raises(RouteError, match="OURO_REASONING_OFF"):
        _run(Store(tmp_path / "out"), FakeEndpoint())


# ── reading the replies ───────────────────────────────────────────────

FILES = [{"file_path": "teas.yaml", "consumed_by": "", "structure": ""}]


def test_a_brief_that_cannot_be_read_says_why():
    read = routes.read_briefs
    assert read(Step.BRIEF, '{"teas.yaml": "x"}', FILES).briefs == {"teas.yaml": "x"}
    assert read(Step.BRIEF, '{"other.yaml": "x"}', FILES).problems
    assert read(Step.BRIEF, "prose", FILES).problems
    # Route A's reply in production's shape is not route A's reply.
    flat = read(Step.QUALIFIED_BRIEF, '{"teas.yaml": "x"}', FILES)
    assert flat.briefs == {} and len(flat.problems) == 2


def test_the_decisions_are_read_whole_or_not_at_all():
    good = json.dumps({"concept_decisions": DECISIONS})
    assert [d.decision.value for d in routes.read_decisions(good)] == [
        "kept",
        "declined",
    ]
    odd = [{"idea": "x", "decision": "perhaps"}]
    assert routes.read_decisions(json.dumps({"concept_decisions": odd})) is None
    assert routes.read_decisions(json.dumps(DESIGN)) is None


# ── the measures ──────────────────────────────────────────────────────


def _view() -> dict:
    arch = asyncio.run(routes.stored_design(OBJECTIVE, json.dumps(DESIGN)))
    return routes.design_view(arch)


def test_the_design_fixes_its_entries_and_not_its_code():
    names = measures.design_names(_view()).names
    assert {"night_shift", "Night Shift", "silver_needle"} <= names
    assert not {"SteepTimer", "steep_seconds", "tea_id"} & names


@pytest.mark.parametrize(
    "text,seen",
    [
        ("The guide praises Silver Needle.", {"Silver Needle"}),
        ("Steep it well. Pour slowly.", set()),
        ("The Harbour Fog blend is new.", {"Harbour Fog"}),
        ("Its id is night_shift in teas_list.yaml.", {"night_shift"}),
    ],
)
def test_names_are_found_by_their_spelling(text, seen):
    assert measures.names_in(text) == seen


def test_names_are_kept_renamed_or_dropped():
    source = {"night_shift", "Night Shift", "silver_needle", "Harbour Fog"}
    text = "The bakers buy Night Shift and Silver Willow."
    got = measures.compare_names(source, text, measures.names_in(text))
    assert [measures.normal(n) for n in got.kept] == ["night shift"]
    assert got.renamed == [("silver_needle", "Silver Willow")]
    assert got.dropped == ["Harbour Fog"]


def test_a_number_both_state_differently_is_listed_once():
    brief = "Night Shift steeps for 180 seconds. Silver Needle takes 300 seconds."
    [found] = measures.number_differences(_view(), brief)
    assert (found.design, found.brief) == ([240.0], [180.0])
    prose = measures.number_differences(_view(), "It warns after six minutes.")
    assert [(d.about, d.brief) for d in prose] == [("minute", [6.0])]


def test_show_says_its_matching_is_lexical_and_reports_every_arm(finished):
    out = asyncio.run(routes.show(finished))
    assert out.startswith(routes.LEXICAL_NOTE)
    assert all(f"[{arm.value}]" in out for arm in Arm)
    assert "Harbour Fog" in out and "Hard water" in out and "no clock" in out


# ── the pack ──────────────────────────────────────────────────────────


def _pack(store: Store, tmp_path, seed: int = 7, name: str = "pack"):
    pack, key = tmp_path / name, tmp_path / f"{name}_key.json"
    asyncio.run(judge_pack.write_pack(store, pack, key, seed))
    return pack, json.loads(key.read_text()), key


def test_the_pack_holds_every_question_and_names_no_route(finished, tmp_path):
    pack, key, _ = _pack(finished, tmp_path)
    kinds = [e["kind"] for e in key["items"]]
    assert {k: kinds.count(k) for k in kinds} == {
        "richness": 6,
        "design": 2,
        "audit": 6,
    }
    assert {p.stem for p in (pack / "items").iterdir()} == {
        e["id"] for e in key["items"]
    }
    tells = [a.value for a in Arm] + [s.value for s in Step if "_" in s.value]
    tells += ["concept_decisions", "Hard water", "Content Concept", str(finished.root)]
    for path in pack.rglob("*.md"):
        text = path.read_text()
        assert not [t for t in tells if t in text], path.name
        assert "<<" not in text


def test_the_order_comes_from_the_seed(finished, tmp_path):
    first = _pack(finished, tmp_path, 7, "a")[1]
    assert first == _pack(finished, tmp_path, 7, "b")[1]
    assert first["items"] != _pack(finished, tmp_path, 8, "c")[1]["items"]
    assert first["seed"] == 7


def test_a_declined_idea_is_shown_in_the_audit_of_its_design(finished, tmp_path):
    pack, key, _ = _pack(finished, tmp_path)
    for e in key["items"]:
        if e["kind"] == "audit":
            text = (pack / "items" / f"{e['id']}.md").read_text()
            assert ("no clock" in text) is (e["arm"] == "route_b")


def test_the_key_is_kept_out_of_the_pack_and_an_unfinished_run_is_refused(
    finished, tmp_path
):
    with pytest.raises(RouteError, match="inside the pack"):
        asyncio.run(
            judge_pack.write_pack(
                finished, tmp_path / "p", tmp_path / "p" / "key.json", 1
            )
        )
    finished.call_path(Cell("m", "tea", 1), Step.BRIEF).unlink()
    with pytest.raises(RouteError, match="finish `run`"):
        _pack(finished, tmp_path)


# ── tally ─────────────────────────────────────────────────────────────


def _answer(pack, key, preferred: Arm) -> None:
    """Every pair goes to ``preferred`` where it stands, else level; every audit finds
    one contradiction and one second display name in today's arm."""
    for e in key["items"]:
        if e["kind"] == "audit":
            found = ["contradiction", "display_name"] if e["arm"] == "today" else []
            places = [{"kind": k, "design": "a", "brief": "b"} for k in found]
            verdict = {"id": e["id"], "count": len(places), "places": places}
        else:
            side = [n for n, arm in e["sides"].items() if arm == preferred.value]
            verdict = {"id": e["id"], "verdict": (side or ["level"])[0], "reason": ""}
        (pack / "verdicts" / f"{e['id']}.json").write_text(json.dumps(verdict))


def test_the_tally_undoes_the_blind_order(finished, tmp_path):
    pack, key, key_path = _pack(finished, tmp_path)
    _answer(pack, key, Arm.ROUTE_B)
    out = judge_pack.tally(key_path, pack / "verdicts")
    assert "richness: route_b against today: 2 won, 0 lost, 0 level" in out
    assert "richness: route_a against route_b: 0 won, 2 lost, 0 level" in out
    assert "richness: route_a against today: 0 won, 0 lost, 2 level" in out
    assert "design: route_b against today: 2 won, 0 lost, 0 level" in out
    assert "today: 1.00 inconsistencies a sample" in out
    assert "route_a: 0.00 inconsistencies a sample" in out


@pytest.mark.parametrize(
    "spoil",
    [
        lambda d, i: (d / f"{i}.json").unlink(),
        lambda d, i: (d / "q999.json").write_text("{}"),
        lambda d, i: (d / f"{i}.json").write_text("not json"),
        lambda d, i: (d / f"{i}.json").write_text(json.dumps({"id": "q999"})),
        lambda d, i: (d / f"{i}.json").write_text(json.dumps({"id": i, "verdict": 3})),
    ],
    ids=["missing", "of-no-item", "not-json", "of-another-item", "unknown-verdict"],
)
def test_the_tally_refuses_what_it_cannot_count(finished, tmp_path, spoil):
    pack, key, key_path = _pack(finished, tmp_path)
    _answer(pack, key, Arm.TODAY)
    pair = next(e["id"] for e in key["items"] if e["kind"] == "richness")
    spoil(pack / "verdicts", pair)
    with pytest.raises(RouteError):
        judge_pack.tally(key_path, pack / "verdicts")


@pytest.mark.parametrize(
    "places,count", [([{"kind": "odd"}], 1), ([], 2)], ids=["kind", "count"]
)
def test_an_audit_must_add_up(finished, tmp_path, places, count):
    pack, key, key_path = _pack(finished, tmp_path)
    _answer(pack, key, Arm.TODAY)
    audit = next(e["id"] for e in key["items"] if e["kind"] == "audit")
    (pack / "verdicts" / f"{audit}.json").write_text(
        json.dumps({"id": audit, "count": count, "places": places})
    )
    with pytest.raises(RouteError):
        judge_pack.tally(key_path, pack / "verdicts")


def test_the_statistics():
    assert judge_pack.sign_test(5, 0) == pytest.approx(0.0625)
    assert judge_pack.sign_test(0, 0) == judge_pack.sign_test(3, 3) == 1.0
    assert judge_pack.wilson(8, 10) == pytest.approx((0.490, 0.943), abs=1e-3)
    assert judge_pack.mean_interval([1, 2, 3]) == pytest.approx(
        (2.0, -0.484, 4.484), abs=1e-3
    )


# ── plan and the command line ─────────────────────────────────────────


def test_the_plan_counts_calls_and_scales_with_speed(capsys):
    shipped = routes.ROOT / "dev" / "content_brief" / "objectives"
    files = sorted(shipped.glob("*.txt"))
    assert len(files) == 2
    argv = ["plan", "--write-tps", "50", "--samples", "3"]
    for f in files:
        argv += ["--objective", str(f), "--name", f.stem]
    assert routes.main(argv) == 0
    out = capsys.readouterr().out
    assert "30 calls" in out and "NOT counted" in out
    assert routes.main(argv[:-2]) == 1, "an objective without a name"
