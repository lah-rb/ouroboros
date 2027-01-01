"""project_ops/plan_setup sees the program, not just its file names (2026-12-03).

plan_setup writes the README alongside the config files, at the environment
rung, after the build. It used to be shown `format_project_file_list` (bare
names), so it documented the TASK instead of the program. MiMo-V2.6-Pro's
arm shipped a README for "Crown of Embers … a dying keep" with saves in
`saves/`. The game was Gullmourne Light, a lighthouse coast that writes
`save.json`, and three blind judges charged B10 for it. declare_artifacts in
the same flow had already been moved onto `format_project_listing` for the
same reason: "Bare names cannot answer this question".
"""

from __future__ import annotations

import pytest

from agent.formatters import format_project_listing
from tests.conftest import load_compiled_flow

pytestmark = pytest.mark.usefixtures("real_schema_registry")

MANIFEST = {
    "main.py": '"""Entry point and outer loop for Gullmourne Light."""\n\ndef main() -> None:',
    "save.py": '"""Pure JSON persistence for Gullmourne Light."""\n\nSAVE_PATH = "save.json"\n\ndef write_save(data:',
}


def _plan_setup():
    return load_compiled_flow("project_ops").steps["plan_setup"]


def test_plan_setup_reads_the_listing_not_bare_names():
    step = _plan_setup()
    refs = [getattr(s.ref, "ref", None) for s in step.turn.sections]
    assert "context.project_listing" in refs
    assert "context.project_file_list" not in refs
    formatters = {p.formatter: p for p in step.pre_compute}
    assert "format_project_file_list" not in formatters
    listing = formatters["format_project_listing"]
    assert listing.output_key == "project_listing"
    assert listing.params["source"] == {"$ref": "context.project_manifest"}


def test_the_rendered_prompt_carries_the_programs_name_and_save_path(
    real_turn_renderer,
):
    listing = format_project_listing({"source": MANIFEST}, {})
    prompt = real_turn_renderer.render(
        _plan_setup().turn,
        namespaces={
            "input": {
                "setup_focus": "",
                "working_directory": "/w",
                "flow_directive": "",
            },
            "context": {
                "project_listing": listing,
                "setup_brief": "Run: python main.py",
            },
            "meta": {},
        },
    )
    assert "Gullmourne Light" in prompt
    assert 'SAVE_PATH = "save.json"' in prompt


def test_markdown_files_get_the_four_backtick_fence(real_turn_renderer):
    """A ```-fenced README ends at its first interior bare fence, and the
    re-stitch backstop only fires on ODD parity: MiMo lean 1's second arm
    (2026-12-03) shipped 228 bytes of README, cut at `## Running`, because its
    first interior block was a bare ``` opener. The build prompt has carried
    this rule since §20; plan_setup writes READMEs too."""
    prompt = real_turn_renderer.render(
        _plan_setup().turn,
        namespaces={
            "input": {
                "setup_focus": "",
                "working_directory": "/w",
                "flow_directive": "",
            },
            "context": {"project_listing": "- main.py", "setup_brief": "Project: x"},
            "meta": {},
        },
    )
    assert "````markdown" in prompt
