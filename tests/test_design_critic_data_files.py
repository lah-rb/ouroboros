"""The design critic sees the design's data files and how each comes to exist.

Tier arm of 2026-12-24: the design declared world.json as a data file read by
loader.py. The critic was shown modules only, asked "Who authors world.json?",
and rejected the design until a module generated the world in code. The build
writes a declared data file itself, so nothing had been missing.

The design these tests render is a notes app's, not the arm's: a rendered
blueprint gets quoted in reports and reviews, and the benchmark's own files
should not be what stands there (2026-12-25).
"""

from __future__ import annotations

import pytest

from agent.formatters import PRE_COMPUTE_FORMATTERS
from agent.loader import PromptRenderer
from agent.persistence.models import (
    ArchitectureState,
    DataShapeContract,
    ModuleSpec,
)
from tests.conftest import REPO_ROOT, compiled_flow

STRUCTURE = "notebooks: list of {id, title}; notes: list of {id, notebook, text, tags}"
DESIGN = {
    "execution": {"import_scheme": "flat", "run_command": "python main.py"},
    "modules": [
        {"file": "store.py", "responsibility": "reads notes.yaml"},
        {"file": "main.py", "responsibility": "entry point"},
    ],
    "data_shapes": [
        {"file": "notes.yaml", "consumed_by": "store.py", "structure": STRUCTURE}
    ],
    "transient_files": ["exports/*.json"],
}


def _stored(design: dict) -> ArchitectureState:
    return ArchitectureState(
        **design["execution"],
        modules=[ModuleSpec(**m) for m in design["modules"]],
        data_shapes=[DataShapeContract(**d) for d in design["data_shapes"]],
        transient_files=design["transient_files"],
    )


def _blueprint(source) -> str:
    """The blueprint as the critique step's own pre_compute builds it."""
    step = compiled_flow("design_and_plan")["steps"]["design_gate_critique"]
    (pre,) = [p for p in step["pre_compute"] if p["output_key"] == "blueprint_summary"]
    return PRE_COMPUTE_FORMATTERS[pre["formatter"]]({"source": source}, {})


def _sections(blueprint: str) -> tuple[str, str]:
    """The data-file section and the run-time section."""
    for title in ("\nData files", "\nRun-time files"):
        assert title in blueprint, f"the critic is not shown: {title.strip()}"
    build, run = blueprint.split("\nData files", 1)[1].split("\nRun-time files", 1)
    return build, run


@pytest.mark.parametrize("form", ["stored", "design dict"])
def test_the_critic_is_shown_both_kinds_of_file(form):
    source = _stored(DESIGN) if form == "stored" else DESIGN
    blueprint = _blueprint(source)
    static, dynamic = PromptRenderer(REPO_ROOT / "prompts").render_with_cache_split(
        "design_and_plan/critique_coherence",
        {"context": {"blueprint_summary": blueprint}, "input": {}, "meta": {}},
    )
    assert blueprint in static + dynamic

    build, run = _sections(blueprint)
    assert "notes.yaml, read by store.py" in build and STRUCTURE in build
    assert "the build writes each one" in build
    assert "exports/*.json" in run and "exports/*.json" not in build
    assert "the program writes them" in run
    # What it was shown before is still there, ahead of the new parts.
    listing = PRE_COMPUTE_FORMATTERS["format_architecture_listing"](
        {"source": source}, {}
    )
    assert blueprint.startswith(listing)


@pytest.mark.parametrize("form", ["stored", "design dict"])
def test_a_file_declared_both_ways_is_a_run_time_file(form):
    """Goal derivation and the sweep leave it out of the build
    (transient_exact_names), so the critic is not told the build writes it."""
    design = {**DESIGN, "transient_files": ["./notes.yaml"]}
    build, run = _sections(_blueprint(_stored(design) if form == "stored" else design))
    assert "notes.yaml" not in build
    assert "notes.yaml, read by store.py" in run


def test_a_design_with_neither_says_so():
    """Nothing declared is told apart from not shown, and an empty run-time
    list is normal: those are recorded once the code exists."""
    design = {**DESIGN, "data_shapes": [], "transient_files": []}
    build, run = _sections(_blueprint(_stored(design)))
    assert "none declared" in build
    assert "none declared" in run and "not a gap" in run


@pytest.mark.parametrize("consumer", ["design_and_plan", "replan", "polish_gate"])
def test_the_other_prompts_keep_the_plain_listing(consumer):
    listing = PRE_COMPUTE_FORMATTERS["format_architecture_listing"]
    assert PRE_COMPUTE_FORMATTERS["format_existing_architecture"] is listing
    assert "exports/*.json" not in listing({"source": _stored(DESIGN)}, {})
    names = [
        p["formatter"]
        for s in compiled_flow(consumer)["steps"].values()
        for p in s.get("pre_compute") or []
        if p["output_key"] == "existing_architecture"
    ]
    assert names and set(names) == {"format_existing_architecture"}
