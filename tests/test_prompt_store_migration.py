"""The prompt store is the auditable surface — these keep it that way.

19,975 chars of prompt text (~10% of the project's total) lived as Python
string constants: invisible to review, unparseable by
check_prompt_parser_contracts, undiffable. They were there for a real
reason — all 22 sites are plain `action:` steps driving an inference
effect directly, and several pin their text as a static_prefix KV-cache
head keyed on md5(text)[:10] — so the move had to be byte-exact.

THE MD5 IS A CORRECTNESS DEVICE, not a checksum for its own sake: a cache
HIT means the pinned KV corresponds to the prefix being sent (the same
discipline the runtime states at runtime.py:1034-1039). One byte of drift
in a migrated prompt silently repins a stale KV against new text. That is
what the frozen hashes below defend.
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import re
from pathlib import Path

import pytest

from agent.errors import FlowRuntimeError
from agent.loader import load_prompt_text, set_prompt_text_dir

ROOT = Path(__file__).resolve().parent.parent

# (template_id, module, constant, chars, md5[:10]) — frozen at migration.
#
# TWO ENTRIES RE-FROZEN 2026-08-11, deliberately. diagnose/conclude and
# classify/conclude_route carried HARD NUMERIC CONSTRAINTS ("at most 6
# symbols", "2-4 sentences") and those were replaced with intent. A trace
# showed why: a charter step budget of "2-4 steps" met a game whose win is
# seven steps away, and the model spent its whole reasoning trying to comply
# — "rule says 2-4 steps ... Must adhere" — then looked for a shortcut, in
# its own word, to "cheat". The number outranked the qualifying sentence
# directly beneath it. A count the task can contradict is a defect.
#
# Re-freezing is safe BY CONSTRUCTION: the KV head is keyed on md5(text), so
# changed text takes a new key and cannot hit a stale pin. This list guards
# UNINTENDED drift, which is why these two are updated in the same commit
# that changes the prompts rather than quietly relaxed.
MIGRATED = [
    (
        "personas/diagnosis",
        "diagnosis_session_actions",
        "SYSTEM_PROMPT",
        979,
        "3e34525acf",
    ),
    # Re-frozen 2026-08-06 (twice): gained the `retest` verdict +
    # test_guidance field (the Stone Guard case), then a top-of-prompt
    # code-vs-test fork + the scripted-demo prohibition after hy3's Boss Nyx
    # round showed zero retest uptake — the model instead kept extending a
    # self-playing command script inside main.py (charter choreography
    # accreting into the product).
    # Re-frozen 2026-08-10: DOMAIN NEUTRALITY. The example named the tier
    # benchmark's own artifact, and the rubric scores ambition and
    # imagination — a prompt that hands the model those nouns marks its own
    # exam. Text change only; the pinned KV must follow it.
    # Re-frozen 2026-10-23: test_guidance is optional with a fix verdict (it
    # said "omit otherwise"). A fix verdict's guidance is the post-fix
    # retest's route, and the conclude step no longer zeroes it (FIX_LIST
    # tier_20260924 §12.5). Text change only.
    # Re-frozen 2026-11-18: the guidance definition says the framework runs
    # the project's tests itself (FIX_LIST tier_20260924 §18.1) — a tester
    # told to run `pytest … -v` retyped the declared command, and its
    # import error was counted against the product. Text change only.
    # Re-frozen 2026-12-12: gained module_operation (remove | replace), the
    # typed way to say a TOP-LEVEL line must come out (only such a line;
    # most fixes leave it out); file_ops sends it to the whole-file rewrite.
    (
        "diagnose/conclude",
        "diagnosis_session_actions",
        "CONCLUDE_PROMPT",
        9245,
        "73a04ca978",
    ),
    (
        "diagnose/systemic_scan",
        "diagnosis_session_actions",
        "SCAN_PROMPT",
        1621,
        "699e31463e",
    ),
    ("personas/router", "router_actions", "SYSTEM_PROMPT", 580, "2ea8a46ce8"),
    (
        "classify/conclude_route",
        "router_actions",
        "CONCLUDE_ROUTE_PROMPT",
        1481,
        "8e73508214",
    ),
    # Re-frozen 2026-12-05 (both): ESCALATION IS READ-ONLY. The seed still
    # offered "write a file" and the conclude prompt asked about "your applied
    # change", four months after the 08-11 ruling retired the write. In
    # tier_20261204-233840 the model chose the retired write_file four times a
    # session and then concluded "resolved" for a file it never changed. Text
    # change only; the seed's KV head takes a new key with it.
    (
        "personas/escalation_seed",
        "escalation_actions",
        "SYSTEM_PROMPT",
        1007,
        "b4035d1c6b",
    ),
    ("escalate/conclude", "escalation_actions", "CONCLUDE_PROMPT", 651, "56c0c7fff3"),
    # Re-frozen 2026-08-16: PREFILL POSITION. The standing session conduct
    # (PTY vs shell, the worked example, PERSISTENCE, COMPLETENESS) moved here
    # from run_in_terminal/plan_interaction_rules. That template is re-sent on
    # every session turn and lands at the TAIL of the appended turn, where a
    # prefix cache can never reach it — 538 invariant tokens × 874 turns on one
    # 10h arm, ~33 min of pure prefill, while that same flow already showed a
    # 100% cache hit rate on its head. Here it rides the pinned static_prefix
    # and is prefilled once per flow_key. Text MOVED, not reworded; the pinned
    # KV must follow it.
    (
        "personas/operator",
        "interactive_actions",
        "OPERATOR_PERSONA",
        3167,
        "3ca9956304",
    ),
    # Re-frozen 2026-08-07: gained the project-fiction guard (never query
    # invented nouns; generalize to the pattern — the Persona 3 safari).
    # Re-frozen 2026-08-10: DOMAIN NEUTRALITY. The example named the tier
    # benchmark's own artifact, and the rubric scores ambition and
    # imagination — a prompt that hands the model those nouns marks its own
    # exam. Text change only; the pinned KV must follow it.
    (
        "personas/deep_search_seed",
        "deep_search_actions",
        "SEARCH_SYSTEM_PROMPT",
        1033,
        "cf2c13f887",
    ),
    (
        "deep_search/condense",
        "deep_search_actions",
        "CONDENSE_PROMPT",
        503,
        "bb764a3b5c",
    ),
    (
        "deep_search/conclude",
        "deep_search_actions",
        "CONCLUDE_SEARCH_PROMPT",
        477,
        "9b4ae455f1",
    ),
    (
        "deep_research/decompose",
        "deep_research_actions",
        "DECOMPOSE_PROMPT",
        471,
        "4742abf9fe",
    ),
    (
        "deep_research/propose",
        "deep_research_actions",
        "PROPOSE_PROMPT",
        365,
        "f4e3eb6220",
    ),
    ("deep_research/vote", "deep_research_actions", "VOTE_PROMPT", 456, "12099e604b"),
    (
        "deep_research/extract",
        "deep_research_actions",
        "EXTRACT_PROMPT",
        459,
        "57b2ee2d85",
    ),
    (
        "deep_research/verify",
        "deep_research_actions",
        "VERIFY_PROMPT",
        598,
        "b5d0a2508b",
    ),
    (
        "deep_research/merge_reflect",
        "deep_research_actions",
        "MERGE_REFLECT_PROMPT",
        667,
        "1afb189cc7",
    ),
    (
        "deep_research/synthesize",
        "deep_research_actions",
        "SYNTHESIZE_PROMPT",
        553,
        "6a95ba6633",
    ),
    # Re-frozen 2026-08-05: gained an {evidence} slot so the frame editor
    # finally sees the change_spec + root_cause file_ops had always passed
    # into patch_module. A DELIBERATE edit — the guard fired on it, which
    # is the guard working. Was 563 chars / 0775a613d8. This prompt is not
    # a static_prefix site (run_inference, no flow_key), so the hash is
    # drift protection only and no KV pin moved.
    (
        "patch_module/frame_instruction",
        "frame_actions",
        "_FRAME_INSTRUCTION",
        573,
        "c12f0099b7",
    ),
    # Re-frozen 2026-12-12: the rung also takes a diagnosed target that is not
    # a symbol name (`<module>`, a module-level line), so its first line no
    # longer says the dispatch named no target. Re-frozen again 2026-12-12:
    # gained module_operation (remove | replace) for a top-level line.
    ("file_ops/localize", "frame_actions", "LOCALIZE_PROMPT", 1165, "5224399d02"),
    # Re-frozen 2026-11-18: gained the `no_change` answer (FIX_LIST
    # tier_20260924 §9.1). The only empty answer used to be "needs full
    # rewrite", so a data file named as CONTEXT for a code change had no
    # honest reply.
    ("data_patch/translate", "data_ops_actions", "DATA_OPS_PROMPT", 1425, "63e04bbce5"),
    # Re-frozen 2026-12-12: gained module_operation (remove | replace), for a
    # top-level line only.
    (
        "diagnose_batch/worker",
        "contract_swarm_actions",
        "_DIAGNOSE_WORKER_PROMPT",
        1153,
        "e7f16d89c8",
    ),
]


class TestTheBytesDidNotMove:
    @pytest.mark.parametrize(
        "tid,module,const,chars,md5_10",
        MIGRATED,
        ids=[m[0] for m in MIGRATED],
    )
    def test_store_text_matches_the_frozen_hash(
        self, tid, module, const, chars, md5_10
    ):
        text = load_prompt_text(tid)
        assert len(text) == chars, f"{tid} length drifted"
        assert hashlib.md5(text.encode("utf-8")).hexdigest()[:10] == md5_10, (
            f"{tid} content drifted — any site pinning this as a "
            f"static_prefix would repin a STALE KV against new text"
        )

    @pytest.mark.parametrize(
        "tid,module,const,chars,md5_10",
        MIGRATED,
        ids=[m[0] for m in MIGRATED],
    )
    def test_the_constant_still_binds_that_exact_text(
        self, tid, module, const, chars, md5_10
    ):
        """The action modules keep module-level constants with the same
        names, so every downstream use — md5 keying, static_prefix, seed
        lists, .format() — is unchanged. This pins that equivalence."""
        mod = importlib.import_module(f"agent.actions.{module}")
        assert getattr(mod, const) == load_prompt_text(tid)


class TestNoPromptTextCreptBackIntoPython:
    def test_the_migrated_constants_are_loads_not_literals(self):
        """A regression here means someone pasted prompt text back into a
        module, which is how the drift started."""
        offenders = []
        for tid, module, const, _chars, _md5 in MIGRATED:
            src = (ROOT / "agent" / "actions" / f"{module}.py").read_text()
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Assign)
                    and isinstance(node.value, ast.Constant)
                    and isinstance(node.value.value, str)
                    and any(
                        isinstance(t, ast.Name) and t.id == const for t in node.targets
                    )
                ):
                    offenders.append(f"{module}.{const}")
        assert not offenders, f"prompt text back in Python: {offenders}"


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
