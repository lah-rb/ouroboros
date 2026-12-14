"""The prompt text store: agent/loader.load_prompt_text, the reader that the
action modules call at import time for their whole prompts (flat `content:`
files under prompts/).

Prompt text lived as Python string constants once (19,975 chars, ~10% of the
project's prompt text): invisible to review, unparseable by the linter,
undiffable. It moved to prompts/; the module constants kept their names and
became loads. These tests keep it that way, and keep the reader strict.

A changed prompt needs no test change here: a site that pins a prompt as a
static_prefix KV-cache head keys it on md5 of the CURRENT text
(agent/trace.py prefix_digest), so new text takes a new key.
"""

from __future__ import annotations

import ast
import importlib.util
import re
from pathlib import Path

import pytest

from agent.errors import FlowRuntimeError
from agent.loader import load_prompt_text, set_prompt_text_dir

ROOT = Path(__file__).resolve().parent.parent

# The module constants that hold a whole prompt read from the store.
BOUND = [
    ("agent.actions.diagnosis_session_actions", "SYSTEM_PROMPT"),
    ("agent.actions.diagnosis_session_actions", "CONCLUDE_PROMPT"),
    ("agent.actions.diagnosis_session_actions", "SCAN_PROMPT"),
    ("agent.actions.router_actions", "SYSTEM_PROMPT"),
    ("agent.actions.router_actions", "CONCLUDE_ROUTE_PROMPT"),
    ("agent.actions.escalation_actions", "SYSTEM_PROMPT"),
    ("agent.actions.escalation_actions", "CONCLUDE_PROMPT"),
    ("agent.actions.interactive_actions", "OPERATOR_PERSONA"),
    ("agent.actions.deep_search_actions", "SEARCH_SYSTEM_PROMPT"),
    ("agent.actions.deep_search_actions", "CONDENSE_PROMPT"),
    ("agent.actions.deep_search_actions", "CONCLUDE_SEARCH_PROMPT"),
    ("agent.actions.deep_research_actions", "DECOMPOSE_PROMPT"),
    ("agent.actions.deep_research_actions", "PROPOSE_PROMPT"),
    ("agent.actions.deep_research_actions", "VOTE_PROMPT"),
    ("agent.actions.deep_research_actions", "EXTRACT_PROMPT"),
    ("agent.actions.deep_research_actions", "VERIFY_PROMPT"),
    ("agent.actions.deep_research_actions", "MERGE_REFLECT_PROMPT"),
    ("agent.actions.deep_research_actions", "SYNTHESIZE_PROMPT"),
    ("agent.actions.frame_actions", "_FRAME_INSTRUCTION"),
    ("agent.actions.frame_actions", "LOCALIZE_PROMPT"),
    ("agent.actions.data_ops_actions", "DATA_OPS_PROMPT"),
    ("agent.actions.contract_swarm_actions", "_DIAGNOSE_WORKER_PROMPT"),
    # The corpus lanes' prompts.
    ("agent.actions.oversize_cut", "BRIEF"),
    ("agent.actions.long_doc_screen", "SCREEN_PROMPT"),
    ("agent.actions.pdf_slice", "SLICE_PROMPT"),
    ("agent.actions.ocr_loop_quarantine", "RESTORE_BRIEF"),
    ("agent.actions.ocr_loop_quarantine", "ARBITER_BRIEF"),
    ("agent.actions.ocr_loop_quarantine", "DENIAL_BRIEF"),
    ("agent.ocr_loops", "JUDGE_BRIEF"),
    ("agent.actions.preocr_triage", "_VL_PROMPT"),
    ("agent.table_triage", "TRIAGE_PROMPT"),
    ("agent.actions.curation_actions", "_AMBIGUITY_PROMPT"),
    ("agent.actions.ocr_loop_actions", "PROMPT"),
    ("agent.actions.scholarly_actions", "_NAV_PROMPT"),
]


@pytest.mark.parametrize("module, const", BOUND, ids=[f"{m}.{c}" for m, c in BOUND])
def test_the_constant_is_a_load_not_a_literal(module, const):
    """A regression here means someone pasted prompt text back into a
    module, which is how the drift started. The linter's
    prompt_text_in_python rule says the same for any module, but only as a
    WARNING."""
    tree = ast.parse(Path(importlib.util.find_spec(module).origin).read_text())
    values = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        and any(
            isinstance(t, ast.Name) and t.id == const
            for t in (node.targets if isinstance(node, ast.Assign) else [node.target])
        )
    ]
    assert len(values) == 1, f"{module}.{const}: {len(values)} assignments"
    value = values[0]
    assert (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Name)
        and value.func.id == "load_prompt_text"
        and [type(a) for a in value.args] == [ast.Constant]
    ), f"{module}.{const} = {ast.unparse(value)[:80]}"


def test_the_ovis_prompt_keeps_its_leading_newline():
    """The OCR reader's prompt starts with exactly one newline and ends
    without one; the YAML store must not strip or add either."""
    from agent.actions.ocr_loop_actions import PROMPT

    assert PROMPT.startswith("\n") and not PROMPT.startswith("\n\n")
    assert not PROMPT.endswith("\n")


class TestEveryReferencedIdResolves:
    """Implements PRM-001: a prompt template id must name a file on disk.
    The CUE rule catalogue declared it as an ERROR and nothing implemented
    it."""

    def test_every_load_prompt_text_id_exists(self):
        pattern = re.compile(r"""load_prompt_text\(\s*["']([^"']+)["']""")
        missing = []
        for path in sorted((ROOT / "agent").rglob("*.py")):
            if "__pycache__" in str(path):
                continue
            for tid in pattern.findall(path.read_text()):
                if not (ROOT / "prompts" / f"{tid}.yaml").exists():
                    missing.append(f"{path.name}: {tid}")
        assert not missing, f"load_prompt_text ids with no file: {missing}"


class TestItFailsLoud:
    """The loader this replaces (contract_swarm_actions._load_prompt)
    swallowed every error and returned "" — a typo'd id silently produced
    an EMPTY prompt, which no test could catch."""

    def test_missing_id_raises_and_names_it(self):
        with pytest.raises(FlowRuntimeError) as exc:
            load_prompt_text("no_such/prompt_xyz")
        assert "no_such/prompt_xyz" in str(exc.value)

    def test_a_sections_format_file_is_rejected(self):
        """These must be the flat turn format. A `sections:` file would
        render as "" through this path — fail instead."""
        with pytest.raises(FlowRuntimeError):
            load_prompt_text("design_and_plan/design_architecture")

    def test_empty_content_raises(self, tmp_path):
        (tmp_path / "x").mkdir()
        (tmp_path / "x" / "empty.yaml").write_text('id: x/empty\ncontent: "  "\n')
        try:
            set_prompt_text_dir(tmp_path)
            with pytest.raises(FlowRuntimeError):
                load_prompt_text("x/empty")
        finally:
            set_prompt_text_dir(None)


class TestTheSeedPersonasAreNotTheTurnRolePersonas:
    """A near-miss worth pinning.

    `personas/deep_search` and `personas/escalation` ALREADY existed in the
    store — rendered as the per-turn role section by
    flows/shared/deep_search.cue:81 and escalate.cue:82 — while the Python
    constants held DIFFERENT text for the same personas, used as the session
    seed and static prefix. The first migration pass wrote the constants
    straight over those files, which would have silently changed what every
    per-turn menu renders.

    The two texts are both live and have drifted. Reconciling them changes
    model input, so it is a measured decision, not a tidy-up. These tests
    keep them apart until someone makes that decision deliberately.
    """

    PAIRS = [
        ("personas/deep_search", "personas/deep_search_seed"),
        ("personas/escalation", "personas/escalation_seed"),
    ]

    @pytest.mark.parametrize("turn_id,seed_id", PAIRS)
    def test_both_exist_and_differ(self, turn_id, seed_id):
        assert load_prompt_text(turn_id) != load_prompt_text(seed_id), (
            f"{turn_id} and {seed_id} converged — if that was deliberate, "
            f"delete one and repoint its reader; if not, a migration just "
            f"overwrote a live file"
        )

    @pytest.mark.parametrize("turn_id,seed_id", PAIRS)
    def test_the_turn_role_file_is_still_referenced_by_a_flow(self, turn_id, seed_id):
        """The reason overwriting it would have mattered."""
        cues = list((ROOT / "flows").rglob("*.cue"))
        assert any(
            f'"{turn_id}"' in c.read_text() for c in cues
        ), f"{turn_id} is no longer referenced by any flow"
